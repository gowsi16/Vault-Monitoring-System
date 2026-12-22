"""Analytics & Reporting aggregation service backed strictly by actual SQLite records."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from vault_monitor.models.schemas import (
    EventStatus,
    EventType,
    SessionStatus,
)


def format_hms(seconds: float | None) -> str:
    if seconds is None:
        return "--"
    sec = max(0, int(round(float(seconds))))
    hh, rem = divmod(sec, 3600)
    mm, ss = divmod(rem, 60)
    return f"{hh:02d}:{mm:02d}:{ss:02d}"


def format_dt(dt: datetime | None, empty: str = "--") -> str:
    if dt is None:
        return empty
    return dt.strftime("%Y-%m-%d %H:%M:%S")


@dataclass
class ReportFilter:
    date_preset: str = "Last 7 Days"  # Today | Yesterday | Last 7 Days | Last 30 Days | This Month | Custom Date Range | All Dates
    date_from: str | None = None
    date_to: str | None = None
    session_scope: str = "All Sessions"  # All Sessions | Specific Session | Selected Date Range
    run_id: int | None = None
    session_status: str | None = None
    camera_id: int | None = None
    person_id: int | None = None
    person_search: str = ""
    tampering_type: str | None = None
    severity: str | None = None
    event_status: str | None = None
    activity_type: str | None = None
    report_category: str = "All"


def resolve_filter_dates(flt: ReportFilter, now_dt: datetime | None = None) -> tuple[str | None, str | None]:
    now = now_dt or datetime.utcnow()
    preset = (flt.date_preset or "All Dates").strip()
    today = now.date()
    if flt.session_scope == "Specific Session" and flt.run_id is not None:
        return None, None
    if preset == "All Dates":
        return None, None
    if preset == "Today":
        s = today.strftime("%Y-%m-%d")
        return s, s
    if preset == "Yesterday":
        s = (today - timedelta(days=1)).strftime("%Y-%m-%d")
        return s, s
    if preset == "Last 7 Days":
        return (today - timedelta(days=6)).strftime("%Y-%m-%d"), today.strftime("%Y-%m-%d")
    if preset == "Last 30 Days":
        return (today - timedelta(days=29)).strftime("%Y-%m-%d"), today.strftime("%Y-%m-%d")
    if preset == "This Month":
        return today.replace(day=1).strftime("%Y-%m-%d"), today.strftime("%Y-%m-%d")
    return flt.date_from, flt.date_to


class ReportsAnalyticsService:
    """Computes filtered KPIs, session history, entry/exit, occupancy, person activity, camera health, tampering & charts."""

    def __init__(self, coordinator) -> None:
        self.coordinator = coordinator
        self.db = coordinator.db
        self.person_db = getattr(coordinator, "person_db", None)
        self.camera_manager = coordinator.camera_manager

    def _effective_run_and_dates(self, flt: ReportFilter) -> tuple[int | None, str | None, str | None]:
        eff_run = flt.run_id if flt.session_scope != "Selected Date Range" else None
        d_from, d_to = resolve_filter_dates(flt)
        if flt.session_scope == "Specific Session" and eff_run is not None:
            return eff_run, None, None
        return eff_run, d_from, d_to

    def _camera_names(self) -> dict[int, str]:
        return {c.id: c.name for c in self.db.get_cameras(only_configured=False)}

    def _person_label_match(self, flt: ReportFilter, pid: int | None, plabel: str | None) -> bool:
        if flt.person_id is not None and pid != flt.person_id:
            return False
        q = (flt.person_search or "").strip().lower()
        if not q:
            return True
        txt = (plabel or (f"Person {pid}" if pid else "Unknown")).lower()
        return q in txt or (pid is not None and q == str(pid))

    def _filter_runs(self, flt: ReportFilter) -> list[Any]:
        eff_run, d_from, d_to = self._effective_run_and_dates(flt)
        runs = self.db.list_monitoring_runs(
            date_from=d_from,
            date_to=d_to,
            status=flt.session_status or None,
            session_id=eff_run,
            limit=500,
        )
        return runs

    def get_summary_kpis(self, flt: ReportFilter) -> dict[str, Any]:
        eff_run, d_from, d_to = self._effective_run_and_dates(flt)
        runs = self._filter_runs(flt)
        visits = self._raw_filtered_visits(flt)
        tampering = self.get_camera_tampering_report(flt)
        suspicious = self.get_suspicious_activity_report(flt)

        # Prefer visit/confirmed entry-exit counts when filtered by camera or person, or runs when broader
        if eff_run is not None or d_from or d_to or flt.session_status or flt.camera_id or flt.person_id or flt.person_search:
            allowed_run_ids = {r.id for r in runs} if (flt.session_status or d_from or d_to) else None
            entries_cnt = sum(1 for v in visits if allowed_run_ids is None or v.run_id in allowed_run_ids)
            exits_cnt = sum(1 for v in visits if v.exit_time is not None and (allowed_run_ids is None or v.run_id in allowed_run_ids))
        else:
            entries_cnt = sum(r.vault_entries_count for r in runs)
            exits_cnt = sum(r.vault_exits_count for r in runs)

        # Current occupancy from active engine if no run filter or filtered to active run
        occ_now = int(self.coordinator.occupancy_engine.get_summary().get("people_currently_inside", 0) or 0)
        if eff_run is not None:
            run_obj = self.db.get_monitoring_run(eff_run)
            occ_now = run_obj.inside_count if run_obj else 0

        completed_durs = [v.duration_seconds for v in visits if v.exit_time is not None and v.duration_seconds >= 0]
        avg_dwell = (sum(completed_durs) / len(completed_durs)) if completed_durs else None

        return {
            "total_entries": entries_cnt,
            "total_exits": exits_cnt,
            "current_occupancy": occ_now,
            "average_dwell_seconds": round(avg_dwell, 1) if avg_dwell is not None else None,
            "average_dwell_hms": format_hms(avg_dwell),
            "total_tampering_events": len(tampering),
            "total_suspicious_events": len(suspicious),
            "total_sessions": len(runs),
        }

    def get_session_history_rows(self, flt: ReportFilter) -> list[dict[str, Any]]:
        runs = self._filter_runs(flt)
        rows: list[dict[str, Any]] = []
        for r in runs:
            rows.append(
                {
                    "run_id": r.id,
                    "session_code": r.session_code or f"SESS-{r.id:04d}",
                    "Session ID": r.session_code or f"SESS-{r.id:04d}",
                    "Start Time": format_dt(r.started_at),
                    "End Time": format_dt(r.stopped_at, "--") if r.stopped_at else "ACTIVE",
                    "Duration": format_hms(r.duration_seconds),
                    "Total Entries": r.vault_entries_count,
                    "Total Exits": r.vault_exits_count,
                    "Final Occupancy Status": f"{r.final_occupancy_count} Inside ({r.occupancy_verification_status})",
                    "Session Status": r.display_status,
                    "notes": r.notes,
                    "tampering_count": r.tampering_events_count,
                    "suspicious_count": r.suspicious_events_count,
                    "total_people_observed": r.total_people_observed,
                }
            )
        return rows

    def get_session_detail(self, run_id: int) -> dict[str, Any] | None:
        run = self.db.get_monitoring_run(run_id)
        if not run:
            return None
        flt = ReportFilter(date_preset="All Dates", session_scope="Specific Session", run_id=run_id)
        return {
            "run": run,
            "entry_exit_rows": self.get_entry_exit_rows(flt),
            "occupancy": self.get_occupancy_report(flt),
            "camera_health": self.get_camera_health_report(flt),
            "tampering_events": self.get_camera_tampering_report(flt),
            "suspicious_events": self.get_suspicious_activity_report(flt),
            "snapshots": self.db.list_snapshots(run_id=run_id, limit=200),
            "alerts": self.db.list_alerts(run_id=run_id, limit=200),
        }

    def _raw_filtered_visits(self, flt: ReportFilter) -> list[Any]:
        eff_run, d_from, d_to = self._effective_run_and_dates(flt)
        sessions = self.db.list_sessions(date_from=d_from, date_to=d_to, run_id=eff_run, limit=1000)
        allowed_runs = (
            {r.id for r in self.db.list_monitoring_runs(date_from=d_from, date_to=d_to, status=flt.session_status, session_id=eff_run, limit=500)}
            if flt.session_status
            else None
        )
        out = []
        for s in sessions:
            if allowed_runs is not None and s.run_id not in allowed_runs:
                continue
            if flt.camera_id is not None and s.camera_id != flt.camera_id:
                continue
            if not self._person_label_match(flt, s.permanent_person_id, s.person_label):
                continue
            out.append(s)
        return out

    def get_entry_exit_rows(self, flt: ReportFilter) -> list[dict[str, Any]]:
        cam_names = self._camera_names()
        visits = self._raw_filtered_visits(flt)
        rows: list[dict[str, Any]] = []
        for idx, v in enumerate(visits, start=1):
            entry_dt = v.original_entry_time or v.entry_time
            exit_dt = v.exit_time
            dwell = (
                (exit_dt - entry_dt).total_seconds()
                if exit_dt is not None
                else max(0.0, (datetime.utcnow() - entry_dt).total_seconds())
            )
            if not exit_dt and v.run_id:
                run = self.db.get_monitoring_run(v.run_id)
                if run and run.stopped_at:
                    dwell = max(0., (run.stopped_at-entry_dt).total_seconds())
            sess_code = f"SESS-{v.run_id:04d}" if v.run_id else f"Visit-{v.id}"
            cam_label = cam_names.get(v.camera_id, f"Camera {v.camera_id:02d}")
            p_label = v.person_label or (f"Person {v.permanent_person_id}" if v.permanent_person_id else "Unknown")
            if v.run_id and v.permanent_person_id:
                p_label = self.coordinator.session_labels.label(v.run_id, v.permanent_person_id, p_label)
            rows.append(
                {
                    "S.No": idx,
                    "Session ID": sess_code,
                    "Person ID": p_label,
                    "Entry Camera": cam_label,
                    "Exit Camera": cam_label if exit_dt is not None else "--",
                    "Entry Snapshot": v.entry_snapshot_path or "",
                    "Exit Snapshot": v.exit_snapshot_path or "",
                    "Entry Date & Time": format_dt(entry_dt),
                    "Exit Date & Time": format_dt(exit_dt, "--"),
                    "Dwell Time": format_hms(dwell),
                    "Visit Status": v.status,
                    "visit_id": v.id,
                    "run_id": v.run_id,
                    "person_id": v.permanent_person_id,
                    "dwell_seconds": round(dwell, 1),
                    "notes": v.notes,
                }
            )
        return rows

    def get_occupancy_report(self, flt: ReportFilter) -> dict[str, Any]:
        eff_run, d_from, d_to = self._effective_run_and_dates(flt)
        events = self.db.list_events(
            camera_id=flt.camera_id,
            event_status=EventStatus.CONFIRMED.value,
            date_from=d_from,
            date_to=d_to,
            run_id=eff_run,
            limit=2000,
        )
        visits = self._raw_filtered_visits(flt)
        allowed_runs = (
            {r.id for r in self.db.list_monitoring_runs(date_from=d_from, date_to=d_to, status=flt.session_status, session_id=eff_run, limit=500)}
            if flt.session_status
            else None
        )
        entry_exit_evs = [
            e
            for e in events
            if e.event_type in (EventType.VAULT_ENTRY, EventType.VAULT_EXIT)
            and (allowed_runs is None or e.run_id in allowed_runs)
        ]
        entry_exit_evs.sort(key=lambda x: (x.timestamp, x.id))

        occ_running = 0
        timeline: list[tuple[datetime, int]] = []
        hourly_occ: dict[str, list[int]] = defaultdict(list)
        daily_occ: dict[str, list[int]] = defaultdict(list)
        daily_in_out: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        weekly_occ: dict[str, list[int]] = defaultdict(list)
        monthly_occ: dict[str, list[int]] = defaultdict(list)

        previous_run = None
        for ev in entry_exit_evs:
            if ev.run_id != previous_run:
                occ_running = 0
                previous_run = ev.run_id
            if ev.event_type == EventType.VAULT_ENTRY:
                occ_running += 1
                daily_in_out[ev.timestamp.strftime("%Y-%m-%d")][0] += 1
            elif ev.event_type == EventType.VAULT_EXIT:
                occ_running = max(0, occ_running - 1)
                daily_in_out[ev.timestamp.strftime("%Y-%m-%d")][1] += 1
            timeline.append((ev.timestamp, occ_running))
            hourly_occ[ev.timestamp.strftime("%Y-%m-%d %H:00")].append(occ_running)
            daily_occ[ev.timestamp.strftime("%Y-%m-%d")].append(occ_running)
            iso = ev.timestamp.isocalendar()
            weekly_occ[f"{iso.year}-W{iso.week:02d}"].append(occ_running)
            monthly_occ[ev.timestamp.strftime("%Y-%m")].append(occ_running)

        all_vals = [val for _, val in timeline]
        kpis = self.get_summary_kpis(flt)
        cur_occ = kpis["current_occupancy"]
        if not all_vals and visits:
            all_vals = [sum(1 for v in visits if v.exit_time is None)]

        def _agg_rows(bucket: dict[str, list[int]], period_col: str) -> list[dict[str, Any]]:
            res = []
            for key in sorted(bucket.keys()):
                vals = bucket[key]
                res.append(
                    {
                        period_col: key,
                        "Samples": len(vals),
                        "Average Occupancy": round(sum(vals) / len(vals), 2),
                        "Maximum Occupancy": max(vals),
                    }
                )
            return res

        return {
            "current_occupancy": cur_occ,
            "maximum_occupancy": max(all_vals) if all_vals else cur_occ,
            "average_occupancy": round(sum(all_vals) / len(all_vals), 2) if all_vals else float(cur_occ),
            "total_entries": sum(v[0] for v in daily_in_out.values()),
            "total_exits": sum(v[1] for v in daily_in_out.values()),
            "timeline": timeline,
            "hourly_rows": _agg_rows(hourly_occ, "Hour"),
            "daily_rows": _agg_rows(daily_occ, "Date"),
            "weekly_rows": _agg_rows(weekly_occ, "Week"),
            "monthly_rows": _agg_rows(monthly_occ, "Month"),
            "daily_entry_exit": sorted(
                [(d, cnts[0], cnts[1]) for d, cnts in daily_in_out.items()],
                key=lambda x: x[0],
            ),
        }

    def get_person_activity_report(self, flt: ReportFilter) -> dict[str, Any]:
        persons_raw = self.person_db.list_persons(include_embeddings=False) if self.person_db is not None else []
        visits = self._raw_filtered_visits(flt)
        visits_by_pid: dict[int, list[Any]] = defaultdict(list)
        unknown_visits: list[Any] = []
        for v in visits:
            if v.permanent_person_id is not None:
                visits_by_pid[int(v.permanent_person_id)].append(v)
            else:
                unknown_visits.append(v)

        summary_rows: list[dict[str, Any]] = []
        for p in persons_raw:
            pid = int(p["person_id"])
            if not self._person_label_match(flt, pid, p["person_label"]):
                continue
            p_visits = visits_by_pid.get(pid, [])
            if (flt.run_id is not None or flt.session_scope == "Specific Session" or flt.camera_id is not None) and not p_visits:
                continue
            completed = [v.duration_seconds for v in p_visits if v.exit_time is not None]
            first_entry = min((v.original_entry_time or v.entry_time for v in p_visits), default=p.get("last_entry_at"))
            latest_entry = max((v.original_entry_time or v.entry_time for v in p_visits), default=p.get("last_entry_at"))
            latest_exit = max((v.exit_time for v in p_visits if v.exit_time is not None), default=p.get("last_exit_at"))
            total_inside = sum(completed) if p_visits else float(p.get("total_dwell_seconds") or 0.0)
            avg_dwell = (sum(completed) / len(completed)) if completed else None
            total_visits = len(p_visits) if (p_visits or flt.run_id is not None) else int(p.get("total_visits") or 0)
            summary_rows.append(
                {
                    "person_id": pid,
                    "Person ID": p["person_label"],
                    "Reference Snapshot": p.get("reference_snapshot") or p.get("original_snapshot_path") or "",
                    "Total Visits": total_visits,
                    "First Entry": format_dt(first_entry),
                    "Latest Entry": format_dt(latest_entry),
                    "Latest Exit": format_dt(latest_exit),
                    "Average Dwell Time": format_hms(avg_dwell),
                    "Total Time Inside": format_hms(total_inside if total_inside > 0 else None),
                    "avg_dwell_seconds": round(avg_dwell, 1) if avg_dwell else 0.0,
                }
            )

        if unknown_visits and self._person_label_match(flt, None, "Unknown"):
            comp = [v.duration_seconds for v in unknown_visits if v.exit_time is not None]
            summary_rows.append(
                {
                    "person_id": None,
                    "Person ID": "Unknown",
                    "Reference Snapshot": unknown_visits[0].entry_snapshot_path or "",
                    "Total Visits": len(unknown_visits),
                    "First Entry": format_dt(min(v.entry_time for v in unknown_visits)),
                    "Latest Entry": format_dt(max(v.entry_time for v in unknown_visits)),
                    "Latest Exit": format_dt(max((v.exit_time for v in unknown_visits if v.exit_time), default=None)),
                    "Average Dwell Time": format_hms(sum(comp) / len(comp) if comp else None),
                    "Total Time Inside": format_hms(sum(comp) if comp else None),
                    "avg_dwell_seconds": round(sum(comp) / len(comp), 1) if comp else 0.0,
                }
            )

        history_rows = self.get_entry_exit_rows(flt)
        return {"persons": summary_rows, "visits": history_rows}

    def get_camera_health_report(self, flt: ReportFilter) -> list[dict[str, Any]]:
        eff_run, d_from, d_to = self._effective_run_and_dates(flt)
        logs = self.db.list_camera_connection_logs(
            camera_id=flt.camera_id,
            run_id=eff_run,
            date_from=d_from,
            date_to=d_to,
            limit=2000,
        )
        cams = {c.id: c for c in self.camera_manager.get_all_camera_statuses(only_configured=True)}
        for c in self.db.get_cameras(only_configured=False):
            cams.setdefault(c.id, c)

        logs_by_cam: dict[int, list[Any]] = defaultdict(list)
        for lg in logs:
            logs_by_cam[lg.camera_id].append(lg)

        runs = self._filter_runs(flt)
        total_window_sec = sum(max(1.0, r.duration_seconds) for r in runs) if runs else 0.0
        if total_window_sec <= 0.0 and logs:
            ts_all = [l.timestamp for l in logs]
            total_window_sec = max(60.0, (max(ts_all) - min(ts_all)).total_seconds())

        sess_label = f"SESS-{eff_run:04d}" if eff_run is not None else "All Sessions"
        rows: list[dict[str, Any]] = []
        selected = self.db.get_monitoring_run(eff_run) if eff_run else None
        init = {c["camera_id"]: c for c in selected.camera_init_summary if "camera_id" in c} if selected else {}
        cam_ids = sorted(set(init if selected else cams) | set(logs_by_cam))
        for cid in cam_ids:
            if flt.camera_id is not None and cid != flt.camera_id:
                continue
            cam = cams.get(cid)
            clogs = logs_by_cam.get(cid, [])
            disconn_events = [l for l in clogs if l.event_type in ("DISCONNECTED", "RECONNECTING", "ERROR")]
            reconn_events = [l for l in clogs if l.event_type == "CONNECTED"]
            downtime_sec = 0.0
            open_down_ts: datetime | None = None
            for lg in clogs:
                if lg.event_type == "INITIALIZED" and lg.new_status != "CONNECTED":
                    open_down_ts = lg.timestamp
                elif lg.event_type in ("DISCONNECTED", "RECONNECTING", "ERROR") and open_down_ts is None:
                    open_down_ts = lg.timestamp
                elif lg.event_type in ("CONNECTED", "SESSION_END") and open_down_ts is not None:
                    downtime_sec += max(0.0, (lg.timestamp - open_down_ts).total_seconds())
                    open_down_ts = None
            if open_down_ts is not None:
                end = selected.stopped_at if selected and selected.stopped_at else datetime.utcnow()
                downtime_sec += max(0.0, (end - open_down_ts).total_seconds())
            # Also honor explicit duration_seconds recorded when outage ended before filter window
            if downtime_sec == 0.0:
                downtime_sec = sum(l.duration_seconds for l in reconn_events if l.duration_seconds > 0)

            avail_pct: float | None = None
            if total_window_sec > 0.0:
                avail_pct = max(0.0, min(100.0, 100.0 * (1.0 - min(downtime_sec, total_window_sec) / total_window_sec)))
            elif clogs:
                avail_pct = 100.0 if (cam and cam.connection_status.value == "CONNECTED") else 0.0

            rows.append(
                {
                    "Camera ID": f"CAM-{cid:02d}",
                    "Camera Name": init.get(cid, {}).get("name") or (cam.name if cam else f"Camera {cid:02d}"),
                    "Session ID": sess_label,
                    "Connection Status": (clogs[-1].new_status if clogs else init.get(cid, {}).get("status", "UNKNOWN"))
                    if selected else (cam.connection_status.value if cam else "UNKNOWN"),
                    "Total Downtime": format_hms(downtime_sec) if clogs else "00:00:00",
                    "Number of Disconnections": len(disconn_events),
                    "Last Disconnection": format_dt(disconn_events[-1].timestamp) if disconn_events else "--",
                    "Last Reconnection": format_dt(reconn_events[-1].timestamp) if reconn_events else "--",
                    "Availability Percentage": f"{avail_pct:.1f}%" if avail_pct is not None else "--",
                    "camera_id": cid,
                    "downtime_seconds": round(downtime_sec, 1),
                    "availability_pct": round(avail_pct, 1) if avail_pct is not None else 0.0,
                }
            )
        return rows

    def get_camera_tampering_report(self, flt: ReportFilter) -> list[dict[str, Any]]:
        eff_run, d_from, d_to = self._effective_run_and_dates(flt)
        items = self.db.list_tampering_events(
            run_id=eff_run,
            camera_id=flt.camera_id,
            tampering_type=flt.tampering_type,
            severity=flt.severity,
            event_status=flt.event_status,
            date_from=d_from,
            date_to=d_to,
            limit=500,
        )
        rows: list[dict[str, Any]] = []
        for ev in items:
            dur = ev.duration_seconds
            if ev.recovery_time is None and ev.event_status != "Recovered":
                dur = max(0.0, (datetime.utcnow() - ev.detection_time).total_seconds())
            rows.append(
                {
                    "Event ID": ev.id,
                    "Session ID": ev.session_code or (f"SESS-{ev.run_id:04d}" if ev.run_id else "--"),
                    "Camera ID": f"CAM-{ev.camera_id:02d}",
                    "Camera Name": ev.camera_name,
                    "Tampering Type": ev.tampering_type,
                    "Detection Time": format_dt(ev.detection_time),
                    "Confirmation Time": format_dt(ev.confirmation_time),
                    "Duration": format_hms(dur),
                    "Severity": ev.severity,
                    "Recovery Time": format_dt(ev.recovery_time),
                    "Event Status": ev.event_status,
                    "Evidence Snapshot": ev.evidence_snapshot_path or "",
                    "detail": ev.detail,
                }
            )
        return rows

    def get_suspicious_activity_report(self, flt: ReportFilter) -> list[dict[str, Any]]:
        eff_run, d_from, d_to = self._effective_run_and_dates(flt)
        items = self.db.list_security_events(
            run_id=eff_run,
            camera_id=flt.camera_id,
            person_id=flt.person_id,
            activity_type=flt.activity_type,
            severity=flt.severity,
            event_status=flt.event_status,
            date_from=d_from,
            date_to=d_to,
            limit=500,
        )
        rows: list[dict[str, Any]] = []
        for ev in items:
            if not self._person_label_match(flt, ev.person_id, ev.person_label):
                continue
            rows.append(
                {
                    "Event ID": ev.id,
                    "Session ID": ev.session_code or (f"SESS-{ev.run_id:04d}" if ev.run_id else "--"),
                    "Rule ID": ev.rule_id,
                    "Rule Name": ev.rule_name,
                    "Activity Type": ev.activity_type,
                    "Person ID": ev.person_label or (f"Person {ev.person_id}" if ev.person_id else "Unknown"),
                    "Camera ID": f"CAM-{ev.camera_id:02d}" if ev.camera_id else "--",
                    "Detection Time": format_dt(ev.detection_time),
                    "Severity": ev.severity,
                    "Description": ev.description,
                    "Evidence": ev.evidence_path or "",
                    "Event Status": ev.event_status,
                    "event_id": ev.id,
                }
            )
        return rows

    def get_all_chart_datasets(self, flt: ReportFilter) -> dict[str, dict[str, Any]]:
        occ = self.get_occupancy_report(flt)
        person_rep = self.get_person_activity_report(flt)
        health_rows = self.get_camera_health_report(flt)
        tamper_rows = self.get_camera_tampering_report(flt)
        susp_rows = self.get_suspicious_activity_report(flt)
        runs = self._filter_runs(flt)

        # 1. Daily Entry and Exit Trend
        d_ee = occ["daily_entry_exit"]
        c1 = {
            "title": "1. Daily Entry and Exit Trend",
            "labels": [d for d, _, _ in d_ee],
            "entries": [en for _, en, _ in d_ee],
            "exits": [ex for _, _, ex in d_ee],
        }

        # 2. Hourly Occupancy Trend
        h_rows = occ["hourly_rows"]
        c2 = {
            "title": "2. Hourly Occupancy Trend",
            "labels": [r["Hour"] for r in h_rows],
            "values": [r["Maximum Occupancy"] for r in h_rows],
        }

        # 3. Daily Occupancy Comparison
        d_rows = occ["daily_rows"]
        c3 = {
            "title": "3. Daily Occupancy Comparison",
            "labels": [r["Date"] for r in d_rows],
            "avg": [r["Average Occupancy"] for r in d_rows],
            "peak": [r["Maximum Occupancy"] for r in d_rows],
        }

        # 4. Person Visit Frequency
        p_sorted = sorted(person_rep["persons"], key=lambda x: x["Total Visits"], reverse=True)[:12]
        c4 = {
            "title": "4. Person Visit Frequency",
            "labels": [p["Person ID"] for p in p_sorted],
            "values": [p["Total Visits"] for p in p_sorted],
        }

        # 5. Average Dwell Time (minutes per Person ID)
        c5 = {
            "title": "5. Average Dwell Time (Seconds)",
            "labels": [p["Person ID"] for p in p_sorted if p["avg_dwell_seconds"] > 0],
            "values": [p["avg_dwell_seconds"] for p in p_sorted if p["avg_dwell_seconds"] > 0],
        }

        # 6. Camera Uptime vs Downtime
        c6 = {
            "title": "6. Camera Uptime vs Downtime (%)",
            "labels": [r["Camera ID"] for r in health_rows],
            "uptime": [r["availability_pct"] for r in health_rows],
            "downtime": [round(100.0 - r["availability_pct"], 1) if r["Availability Percentage"] != "--" else 0.0 for r in health_rows],
        }

        # 7. Tampering Event Distribution
        t_counts = Counter(r["Tampering Type"] for r in tamper_rows)
        c7 = {
            "title": "7. Tampering Event Distribution",
            "labels": list(t_counts.keys()),
            "values": list(t_counts.values()),
        }

        # 8. Suspicious Activity by Severity
        sev_counts = Counter(r["Severity"] for r in susp_rows)
        c8 = {
            "title": "8. Suspicious Activity by Severity",
            "labels": list(sev_counts.keys()),
            "values": list(sev_counts.values()),
        }

        # 9. Security Events Over Time
        sec_day: Counter[str] = Counter()
        for r in tamper_rows:
            sec_day[str(r["Detection Time"])[:10]] += 1
        for r in susp_rows:
            sec_day[str(r["Detection Time"])[:10]] += 1
        sec_days_sorted = sorted(sec_day.keys())
        c9 = {
            "title": "9. Security Events Over Time",
            "labels": sec_days_sorted,
            "values": [sec_day[d] for d in sec_days_sorted],
        }

        # 10. Session-wise Activity Comparison
        runs_sorted = list(reversed(runs[-12:]))
        c10 = {
            "title": "10. Session-wise Activity Comparison",
            "labels": [r.session_code or f"S#{r.id}" for r in runs_sorted],
            "entries": [r.vault_entries_count for r in runs_sorted],
            "exits": [r.vault_exits_count for r in runs_sorted],
            "alerts": [r.suspicious_events_count + r.tampering_events_count for r in runs_sorted],
        }

        return {
            "daily_entry_exit": c1,
            "hourly_occupancy": c2,
            "daily_occupancy": c3,
            "person_visit_frequency": c4,
            "avg_dwell_time": c5,
            "camera_uptime_downtime": c6,
            "tampering_distribution": c7,
            "suspicious_by_severity": c8,
            "security_events_over_time": c9,
            "session_activity_comparison": c10,
        }
