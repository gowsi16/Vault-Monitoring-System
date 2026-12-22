"""Live Person Monitoring Table widget, thread-safe data builder, sorting, and filtering."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PySide6.QtCore import QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from vault_monitor.models.schemas import ActivityStatus, CrossingState, SessionStatus, TrackedPerson
from vault_monitor.pipeline.coordinator import VaultSystemCoordinator
from vault_monitor.ui.widgets.video_canvas import identity_box_color, parse_person_number

PERSON_TABLE_COLUMNS = (
    "S.No",
    "Person ID",
    "Reference Snap",
    "Status",
    "Entry Time",
    "Exit Time",
    "Dwell Time",
    "Matching",
)

STATUS_CHOICES = (
    "Approaching",
    "Waiting",
    "Entering",
    "Inside",
    "Exiting",
    "Exited",
    "Unknown",
)

_STATUS_COLORS: dict[str, tuple[str, str]] = {
    "Inside": ("#132E24", "#4ADE80"),
    "Entering": ("#172A46", "#60A5FA"),
    "Exiting": ("#2E2412", "#FBBF24"),
    "Waiting": ("#2E2412", "#F59E0B"),
    "Approaching": ("#172A46", "#38BDF8"),
    "Exited": ("#1E293B", "#CBD5E1"),
    "Unknown": ("#33171D", "#F87171"),
}

_TABLE_PERSON_COLORS = (
    "#4ADE80",  # Person 1
    "#60A5FA",  # Person 2
    "#C084FC",  # Person 3
    "#FB923C",  # Person 4
    "#22D3EE",  # Person 5
    "#F87171",  # Person 6
    "#34D399",  # Person 7
    "#93C5FD",  # Person 8
    "#FBBF24",  # Person 9
    "#F472B6",  # Person 10
)


def _table_person_color(person_id: int | None) -> QColor:
    if person_id is not None and person_id > 0:
        return QColor(_TABLE_PERSON_COLORS[(person_id - 1) % len(_TABLE_PERSON_COLORS)])
    return QColor("#FBBF24")

_ACTIVE_STATUS_ORDER = {
    "Inside": 0,
    "Exiting": 0,
    "Entering": 1,
    "Waiting": 2,
    "Approaching": 3,
    "Unknown": 4,
    "Exited": 5,
}


@dataclass
class PersonMonitoringRow:
    """Single rendered row in the live Person Monitoring Table."""

    row_key: str
    person_id: int | None
    person_label: str
    ref_snap_path: str | None
    live_snap_cam_tid: tuple[int, int] | None
    status: str
    entry_time: datetime | None
    exit_time: datetime | None
    dwell_seconds: float | None
    matching: str
    is_active: bool
    sort_ts: datetime
    tooltip_info: str = ""
    camera: int | None = None
    entry_path: str | None = None
    exit_path: str | None = None


def format_dwell_hms(seconds: float | None) -> str:
    """Format dwell duration in HH:MM:SS or '--' when unavailable."""
    if seconds is None:
        return "--"
    sec = max(0, int(seconds))
    hh, rem = divmod(sec, 3600)
    mm, ss = divmod(rem, 60)
    return f"{hh:02d}:{mm:02d}:{ss:02d}"


def format_matching_text(status_key: str, similarity: float | None = None) -> str:
    """Format matching column text without displaying false confidence percentages."""
    if status_key == "Matched":
        if similarity is not None and 0.0 < similarity <= 1.0:
            return f"Matched ({round(similarity * 100)}%)"
        return "Matched"
    if status_key == "Low Confidence":
        if similarity is not None and 0.0 < similarity < 1.0:
            return f"Low Confidence ({round(similarity * 100)}%)"
        return "Low Confidence"
    if status_key in ("Matching...", "Manual Review Required", "Unknown"):
        return status_key
    return "Unknown"


def _existing_file(path_str: str | None) -> str | None:
    if path_str and Path(path_str).is_file():
        return str(path_str)
    return None


def _pick_person_reference(person: dict[str, Any] | None, fallbacks: tuple[str | None, ...] = ()) -> str | None:
    if person:
        orig = _existing_file(person.get("original_snapshot_path"))
        if orig and "person_refs" in orig.replace("\\", "/"):
            return orig
        for key in ("reference_snapshot", "best_snapshot_path", "original_snapshot_path", "isolated_image_path", "latest_snapshot_path"):
            p = _existing_file(person.get(key))
            if p:
                return p
    for fb in fallbacks:
        p = _existing_file(fb)
        if p:
            return p
    return None


def _map_live_track_status(person: TrackedPerson, camera_id: int) -> str:
    cs = person.crossing_state.value if hasattr(person.crossing_state, "value") else str(person.crossing_state)
    act = str(person.activity_status or "")
    if cs in (CrossingState.ENTERING_DOORWAY.value, CrossingState.ENTERING_POLYGON.value) or act == ActivityStatus.ENTERING_VAULT.value:
        return "Entering"
    if cs in (CrossingState.EXITING_DOORWAY.value, CrossingState.EXIT_ENTERING_POLYGON.value) or act == ActivityStatus.EXITING_VAULT.value:
        return "Exiting"
    if cs in (CrossingState.EXIT_CONFIRMED.value, CrossingState.EXIT_EVENT_REGISTERED.value) or act == ActivityStatus.EXITED_VAULT.value:
        return "Exited"
    if (
        cs in (CrossingState.INSIDE.value, CrossingState.FULL_BODY_INSIDE.value, CrossingState.APPROACHING_EXIT.value)
        or act in (ActivityStatus.ENTERED_VAULT.value, ActivityStatus.INSIDE_VAULT.value, ActivityStatus.APPROACHING_EXIT.value, ActivityStatus.NEAR_EXIT.value)
        or (camera_id == 2 and cs in (CrossingState.INSIDE_ZONE.value, CrossingState.EVENT_REGISTERED.value))
    ):
        return "Inside"
    if act == ActivityStatus.NEAR_ENTRANCE.value or (
        camera_id == 1 and cs in (CrossingState.INSIDE_ZONE.value, CrossingState.EVENT_REGISTERED.value)
    ):
        return "Waiting"
    if cs in (CrossingState.APPROACHING_ENTRY.value, CrossingState.APPROACHING.value) or act in (
        ActivityStatus.APPROACHING_VAULT.value,
        ActivityStatus.PERSON_DETECTED.value,
        ActivityStatus.OUTSIDE_VAULT.value,
    ):
        return "Approaching"
    if cs == CrossingState.UNCERTAIN.value or act == ActivityStatus.PENDING_VERIFICATION.value:
        return "Unknown"
    return "Approaching"


def _resolve_track_identity(coordinator: VaultSystemCoordinator, camera_id: int, person: TrackedPerson) -> dict[str, Any]:
    if hasattr(coordinator, "person_reid") and coordinator.person_reid is not None:
        info = coordinator.person_reid.get_live_track_identity(camera_id, person.track_id, person)
        if info.get("person_id") is not None or info.get("matching_status") != "Unknown":
            return info
    pnum = parse_person_number(person.identity_label)
    if pnum is not None:
        return {
            "person_id": pnum,
            "person_label": f"Person {pnum}",
            "matching_status": "Matched",
            "similarity": float(person.identity_score) if person.identity_score is not None else None,
            "snapshot_path": None,
        }
    return {
        "person_id": None,
        "person_label": "Unknown",
        "matching_status": "Matching..." if person is not None else "Unknown",
        "similarity": None,
        "snapshot_path": None,
    }


def _matching_for_session(
    session: Any,
    pid: int | None,
    person: dict[str, Any] | None,
    entry_rep: dict[str, Any] | None,
    exit_rep: dict[str, Any] | None,
    bound_live: dict[str, Any] | None,
    session_is_active: bool,
) -> str:
    if pid is not None:
        if bound_live and bound_live.get("person_id") == pid and bound_live.get("matching_status") == "Matched":
            return format_matching_text("Matched", bound_live.get("similarity"))
        for rep in (exit_rep, entry_rep):
            if rep and rep.get("permanent_person_id") == pid:
                verif = str(rep.get("identity_verification_status") or "")
                sim = rep.get("similarity_score") if rep.get("similarity_score") is not None else rep.get("appearance_similarity")
                if verif == "MATCHED_EXISTING" and isinstance(sim, (int, float)) and 0.0 < float(sim) <= 1.0:
                    return format_matching_text("Matched", float(sim))
                if verif in ("NEW_PERSON_REGISTERED", "MANUALLY_VERIFIED", "MATCHED_EXISTING"):
                    return "Matched"
        if person is not None:
            last_sim = person.get("last_similarity")
            has_match_history = (
                int(person.get("exit_count") or 0) > 0
                or int(person.get("entry_count") or 0) > 1
                or int(person.get("total_observations") or 0) > 0
            )
            if has_match_history and isinstance(last_sim, (int, float)) and 0.0 < float(last_sim) < 0.9999:
                return format_matching_text("Matched", float(last_sim))
        return "Matched"

    if bound_live is not None:
        m_stat = str(bound_live.get("matching_status") or "Matching...")
        if m_stat == "Matching..." and session_is_active:
            return "Matching..."
        if m_stat == "Low Confidence":
            return format_matching_text("Low Confidence", bound_live.get("similarity"))

    notes_upper = str(getattr(session, "notes", "") or "").upper()
    if (
        session.status in (SessionStatus.INCOMPLETE.value, SessionStatus.FLAGGED.value)
        or "REVIEW" in notes_upper
        or any(rep and rep.get("identity_verification_status") == "UNCERTAIN" for rep in (exit_rep, entry_rep))
    ):
        return "Manual Review Required"

    return "Unknown"


def build_person_monitoring_rows(
    coordinator: VaultSystemCoordinator,
    now_dt: datetime | None = None,
) -> list[PersonMonitoringRow]:
    """Assemble live and historical person monitoring rows from DB and worker state without blocking inference."""
    now_dt = now_dt or datetime.utcnow()
    occ = coordinator.occupancy_engine.get_summary()
    active_run_id = occ.get("active_run_id")
    display_run_id = occ.get("display_run_id")
    disp_run = occ.get("display_run")
    session_running = bool(occ.get("session_running"))
    require_manual = bool(getattr(getattr(coordinator, "config", None), "require_manual_session", False))

    # When operating with manual Start/End sessions, start completely blank before a session starts
    if require_manual and display_run_id is None:
        return []

    persons = coordinator.person_db.list_persons(include_embeddings=False) if hasattr(coordinator, "person_db") else []
    persons_by_id: dict[int, dict[str, Any]] = {int(p["person_id"]): p for p in persons}

    # Scope table visits cleanly to the active/displayed session whenever a session run is active/selected
    sessions = coordinator.db.list_sessions(run_id=display_run_id, limit=500) if display_run_id is not None else coordinator.db.list_sessions(limit=500)
    runs_by_id = {r.id: r for r in coordinator.db.list_monitoring_runs(limit=200)}

    ev_ids = sorted({eid for s in sessions for eid in (s.entry_event_id, s.exit_event_id) if eid})
    reports_by_event: dict[int, dict[str, Any]] = {}
    if ev_ids and hasattr(coordinator, "person_db"):
        for rep in coordinator.person_db.list_identity_reports(event_ids=ev_ids, limit=len(ev_ids) * 2):
            reports_by_event.setdefault(int(rep["event_id"]), rep)

    # Read latest live tracks non-blockingly from workers
    live_tracks: list[dict[str, Any]] = []
    workers = getattr(coordinator, "workers", {}) or {}
    vault_ids = getattr(coordinator, "vault_ids", {2})
    for cam_id in sorted(vault_ids | getattr(coordinator, "outside_ids", {1})):
        worker = workers.get(cam_id)
        if worker is None:
            continue
        view = worker.get_latest_view()
        if view is None:
            continue
        for p in view.tracked_persons:
            id_info = _resolve_track_identity(coordinator, cam_id, p)
            live_tracks.append(
                {
                    "cam_id": cam_id,
                    "track_id": int(p.track_id),
                    "person": p,
                    "status": _map_live_track_status(p, 2 if cam_id in vault_ids else 1),
                    "person_id": id_info["person_id"],
                    "person_label": id_info["person_label"],
                    "matching_status": id_info["matching_status"],
                    "similarity": id_info["similarity"],
                    "snapshot_path": id_info["snapshot_path"],
                    "bound": False,
                }
            )

    rows: list[PersonMonitoringRow] = []
    active_session_pids: set[int] = set()
    session_pids: set[int] = set()
    latest_exit_by_pid: dict[int, datetime] = {}

    for sess in sessions:
        run = runs_by_id.get(sess.run_id) if sess.run_id is not None else None
        is_active_sess = sess.status in (
            SessionStatus.INSIDE.value,
            SessionStatus.INCOMPLETE.value,
            SessionStatus.FLAGGED.value,
        ) and (
            sess.run_id is None
            or sess.run_id == active_run_id
            or (run is not None and run.status == "RUNNING")
        )

        entry_rep = reports_by_event.get(sess.entry_event_id) if sess.entry_event_id else None
        exit_rep = reports_by_event.get(sess.exit_event_id) if sess.exit_event_id else None

        pid = sess.permanent_person_id
        if pid is None:
            for rep in (exit_rep, entry_rep):
                if rep and rep.get("permanent_person_id"):
                    pid = int(rep["permanent_person_id"])
                    break
        if pid is None and is_active_sess and hasattr(coordinator, "person_reid"):
            mapped = coordinator.person_reid.get_person_label_for_session(sess.id)
            if mapped and mapped.get("person_id"):
                pid = int(mapped["person_id"])

        # Bind any matching live tracks to this active visit so we never duplicate rows
        bound_live: dict[str, Any] | None = None
        if is_active_sess:
            for lt in live_tracks:
                if lt["bound"]:
                    continue
                if pid is not None and lt["person_id"] == pid:
                    lt["bound"] = True
                    if bound_live is None or lt["cam_id"] in vault_ids:
                        bound_live = lt
                elif lt["cam_id"] == sess.camera_id and lt["track_id"] == sess.track_id:
                    lt["bound"] = True
                    bound_live = lt
                    if pid is None and lt["person_id"] is not None:
                        pid = int(lt["person_id"])

        if pid is not None:
            session_pids.add(pid)
            if is_active_sess:
                active_session_pids.add(pid)
            if sess.exit_time is not None:
                prev_ex = latest_exit_by_pid.get(pid)
                if prev_ex is None or sess.exit_time > prev_ex:
                    latest_exit_by_pid[pid] = sess.exit_time

        person = persons_by_id.get(pid) if pid is not None else None
        person_label = f"Person {pid}" if pid is not None else "Unknown"

        if sess.status in (SessionStatus.EXITED.value, SessionStatus.RECONCILED.value):
            status = "Exited"
            entry_dt = sess.entry_time
            exit_dt = sess.exit_time
            dwell_sec = (
                max(0.0, (exit_dt - entry_dt).total_seconds())
                if (exit_dt is not None and entry_dt is not None)
                else max(0.0, float(sess.duration_seconds or 0.0))
            )
            is_row_active = False
            sort_ts = exit_dt or entry_dt
        elif is_active_sess:
            if bound_live and bound_live["cam_id"] in vault_ids and bound_live["status"] == "Exiting":
                status = "Exiting"
            elif sess.status == SessionStatus.INSIDE.value or (bound_live and bound_live["cam_id"] in vault_ids):
                status = "Inside"
            else:
                status = "Unknown"
            entry_dt = sess.entry_time
            exit_dt = None
            dwell_sec = max(0.0, (now_dt - entry_dt).total_seconds())
            is_row_active = True
            sort_ts = entry_dt
        else:
            # Stopped run whose visit never recorded a confirmed exit
            status = "Unknown"
            entry_dt = sess.entry_time
            exit_dt = None
            dwell_sec = None
            is_row_active = False
            sort_ts = entry_dt

        ref_snap = _pick_person_reference(
            person,
            fallbacks=(
                coordinator.event_manager.get_person_reference_path(sess.id) if hasattr(coordinator, "event_manager") else None,
                sess.entry_snapshot_path,
                sess.outside_snapshot_path,
                sess.exit_snapshot_path,
                bound_live["snapshot_path"] if bound_live else None,
            ),
        )
        live_cam_tid = (bound_live["cam_id"], bound_live["track_id"]) if (ref_snap is None and bound_live is not None) else None
        matching = _matching_for_session(sess, pid, person, entry_rep, exit_rep, bound_live, is_active_sess)

        tip_parts = [f"Visit #{sess.id}"]
        if pid is not None:
            tip_parts.append(person_label)
        if bound_live is not None:
            tip_parts.append(f"Cam {bound_live['cam_id']} Track {bound_live['track_id']}")
        elif sess.track_id:
            tip_parts.append(f"Track {sess.track_id}")
        if entry_dt is not None:
            tip_parts.append(f"Entry: {entry_dt:%Y-%m-%d %H:%M:%S}")
        if exit_dt is not None:
            tip_parts.append(f"Exit: {exit_dt:%Y-%m-%d %H:%M:%S}")

        rows.append(
            PersonMonitoringRow(
                row_key=f"session_{sess.id}",
                camera=bound_live["cam_id"] if bound_live else sess.camera_id,
                entry_path=sess.entry_snapshot_path,
                exit_path=sess.exit_snapshot_path,
                person_id=pid,
                person_label=person_label,
                ref_snap_path=ref_snap,
                live_snap_cam_tid=live_cam_tid,
                status=status,
                entry_time=entry_dt,
                exit_time=exit_dt,
                dwell_seconds=dwell_sec,
                matching=matching,
                is_active=is_row_active,
                sort_ts=sort_ts,
                tooltip_info=" | ".join(tip_parts),
            )
        )

    # Merge remaining unbound live tracks (grouped by permanent person_id when confirmed)
    live_by_pid: dict[int, PersonMonitoringRow] = {}
    for lt in live_tracks:
        if lt["bound"]:
            continue
        if lt["status"] == "Exited":
            continue
        pid = lt["person_id"]
        cam_id = lt["cam_id"]
        tid = lt["track_id"]

        if pid is not None:
            if pid in active_session_pids:
                continue
            last_ex = latest_exit_by_pid.get(pid)
            if last_ex is not None and (now_dt - last_ex).total_seconds() <= 4.0 and lt["status"] not in ("Entering", "Approaching"):
                continue

            person = persons_by_id.get(pid)
            ref_snap = _pick_person_reference(person, fallbacks=(lt["snapshot_path"],))
            matching = format_matching_text(lt["matching_status"], lt["similarity"])
            existing = live_by_pid.get(pid)
            if existing is not None:
                # Keep higher-priority live movement stage (Entering > Waiting > Approaching)
                if _ACTIVE_STATUS_ORDER.get(lt["status"], 9) < _ACTIVE_STATUS_ORDER.get(existing.status, 9):
                    existing.status = lt["status"]
                if lt["similarity"] is not None:
                    existing.matching = matching
                if not existing.ref_snap_path and ref_snap:
                    existing.ref_snap_path = ref_snap
                existing.tooltip_info += f" | Cam {cam_id} Track {tid}"
            else:
                live_by_pid[pid] = PersonMonitoringRow(
                    row_key=f"live_person_{pid}",
                    person_id=pid,
                    person_label=f"Person {pid}",
                    ref_snap_path=ref_snap,
                    camera=cam_id,
                    live_snap_cam_tid=(cam_id, tid) if ref_snap is None else None,
                    status=lt["status"],
                    entry_time=None,
                    exit_time=None,
                    dwell_seconds=None,
                    matching=matching,
                    is_active=True,
                    sort_ts=now_dt,
                    tooltip_info=f"Person {pid} | Cam {cam_id} Track {tid}",
                )
        else:
            ref_snap = _existing_file(lt["snapshot_path"])
            rows.append(
                PersonMonitoringRow(
                    row_key=f"live_track_{cam_id}_{tid}",
                    person_id=None,
                    person_label="Unknown",
                    ref_snap_path=ref_snap,
                    camera=cam_id,
                    live_snap_cam_tid=(cam_id, tid) if ref_snap is None else None,
                    status=lt["status"],
                    entry_time=None,
                    exit_time=None,
                    dwell_seconds=None,
                    matching=format_matching_text(lt["matching_status"], lt["similarity"]),
                    is_active=True,
                    sort_ts=now_dt,
                    tooltip_info=f"Cam {cam_id} Track {tid} (Temporary)",
                )
            )

    rows.extend(live_by_pid.values())

    # Include registered persons from person_db who have no session rows yet,
    # ONLY when running in continuous non-session mode without a specific run filter,
    # OR if they were freshly observed within the current active session!
    allow_dormant_profiles = (display_run_id is None and not require_manual)
    for pid, person in persons_by_id.items():
        if pid in active_session_pids or pid in live_by_pid:
            continue
        last_seen = person.get("last_activity_at") or person.get("last_detected_at") or now_dt
        in_current_run = (
            display_run_id is not None
            and session_running
            and disp_run is not None
            and last_seen >= disp_run.started_at
        )
        if not allow_dormant_profiles and not in_current_run:
            continue
        recently_seen = (now_dt - last_seen).total_seconds() <= 12.0 if session_running else False
        if pid in session_pids:
            last_ex = latest_exit_by_pid.get(pid)
            if not (recently_seen and last_ex is not None and (last_seen - last_ex).total_seconds() > 4.0):
                continue

        act = str(person.get("activity_status") or "")
        cur_st = str(person.get("current_status") or "OUTSIDE")
        if cur_st == "INSIDE" and session_running:
            status = "Inside"
            entry_dt = person.get("last_entry_at")
            dwell_sec = max(0.0, (now_dt - entry_dt).total_seconds()) if entry_dt else None
            is_act = True
        else:
            entry_dt = None
            dwell_sec = None
            if act == ActivityStatus.ENTERING_VAULT.value:
                status = "Entering"
            elif act == ActivityStatus.NEAR_ENTRANCE.value:
                status = "Waiting"
            elif act == ActivityStatus.APPROACHING_VAULT.value:
                status = "Approaching"
            elif act == ActivityStatus.EXITED_VAULT.value:
                status = "Exited"
            elif recently_seen:
                status = "Waiting"
            else:
                status = "Approaching" if act == ActivityStatus.PERSON_DETECTED.value else "Waiting"
            is_act = recently_seen

        last_sim = person.get("last_similarity")
        has_match = int(person.get("total_observations") or 0) > 1 or int(person.get("entry_count") or 0) > 0
        sim_val = float(last_sim) if (has_match and isinstance(last_sim, (int, float)) and 0.0 < float(last_sim) < 0.9999) else None

        rows.append(
            PersonMonitoringRow(
                row_key=f"person_{pid}",
                person_id=pid,
                person_label=person.get("person_label") or f"Person {pid}",
                ref_snap_path=_pick_person_reference(person),
                live_snap_cam_tid=None,
                status=status,
                entry_time=entry_dt,
                exit_time=None,
                dwell_seconds=dwell_sec,
                matching=format_matching_text("Matched", sim_val),
                is_active=is_act,
                sort_ts=last_seen,
                tooltip_info=f"{person.get('person_label', f'Person {pid}')} | Registered profile",
            )
        )

    if display_run_id and hasattr(coordinator, "session_labels"):
        labels = coordinator.session_labels
        for row in sorted(rows, key=lambda row: row.sort_ts):
            if row.person_id:
                row.person_label = labels.label(display_run_id, row.person_id, row.person_label)
    return rows


def filter_and_sort_rows(
    rows: list[PersonMonitoringRow],
    person_query: str = "",
    status_filter: str = "",
    sort_mode: str = "default",
) -> list[PersonMonitoringRow]:
    """Filter rows by Person ID & Status and apply default or column-based sorting."""
    q = person_query.strip().lower()
    filtered = rows
    if q:
        filtered = [r for r in filtered if q in r.person_label.lower()]
    if status_filter == "__ACTIVE__":
        filtered = [r for r in filtered if r.is_active]
    elif status_filter:
        filtered = [r for r in filtered if r.status == status_filter]

    if sort_mode == "entry_desc":
        return sorted(
            filtered,
            key=lambda r: (r.entry_time is None, -(r.entry_time.timestamp()) if r.entry_time else 0.0, not r.is_active),
        )
    if sort_mode == "entry_asc":
        return sorted(
            filtered,
            key=lambda r: (r.entry_time is None, r.entry_time.timestamp() if r.entry_time else 0.0, not r.is_active),
        )
    if sort_mode == "exit_desc":
        return sorted(
            filtered,
            key=lambda r: (r.exit_time is None, -(r.exit_time.timestamp()) if r.exit_time else 0.0, not r.is_active),
        )
    if sort_mode == "exit_asc":
        return sorted(
            filtered,
            key=lambda r: (r.exit_time is None, r.exit_time.timestamp() if r.exit_time else 0.0, not r.is_active),
        )
    if sort_mode == "dwell_desc":
        return sorted(
            filtered,
            key=lambda r: (r.dwell_seconds is None, -(r.dwell_seconds or 0.0), not r.is_active),
        )
    if sort_mode == "dwell_asc":
        return sorted(
            filtered,
            key=lambda r: (r.dwell_seconds is None, r.dwell_seconds or 0.0, not r.is_active),
        )

    # Default: active people first (Inside/Exiting/Entering/Waiting/Approaching), then recently exited afterward
    def _default_key(r: PersonMonitoringRow) -> tuple:
        if r.is_active:
            return (0, _ACTIVE_STATUS_ORDER.get(r.status, 9), -r.sort_ts.timestamp(), r.person_id or 999999)
        if r.status == "Exited":
            return (1, 0, -(r.exit_time or r.sort_ts).timestamp(), r.person_id or 999999)
        return (2, _ACTIVE_STATUS_ORDER.get(r.status, 9), -r.sort_ts.timestamp(), r.person_id or 999999)

    return sorted(filtered, key=_default_key)


class _SnapThumbnailDelegate(QStyledItemDelegate):
    """Paints centered rounded reference thumbnails inside the Reference Snap table column."""

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:  # noqa: N802
        self.initStyleOption(option, index)
        painter.save()
        if option.state & QStyle.State_Selected:
            painter.fillRect(option.rect, option.palette.highlight())
        elif option.backgroundBrush.style() != Qt.NoBrush:
            painter.fillRect(option.rect, option.backgroundBrush)

        pix = index.data(Qt.UserRole + 2)
        if isinstance(pix, QPixmap) and not pix.isNull():
            avail = option.rect.adjusted(6, 4, -6, -4)
            scaled = pix.scaled(avail.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            x = avail.left() + (avail.width() - scaled.width()) // 2
            y = avail.top() + (avail.height() - scaled.height()) // 2
            target = QRect(x, y, scaled.width(), scaled.height())
            path = QPainterPath()
            path.addRoundedRect(target, 4.0, 4.0)
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setClipPath(path)
            painter.drawPixmap(target, scaled)
            painter.setClipping(False)
            painter.setPen(QPen(QColor("#CBD5E1"), 1.0))
            painter.drawRoundedRect(target, 4.0, 4.0)
        else:
            painter.setPen(QColor("#94A3B8"))
            painter.drawText(option.rect, Qt.AlignCenter, "—")
        painter.restore()


class _StatusPillDelegate(QStyledItemDelegate):
    """Renders crisp status pill badges for live movement and occupancy states."""

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:  # noqa: N802
        self.initStyleOption(option, index)
        text = str(index.data(Qt.DisplayRole) or "")
        bg_hex, fg_hex = _STATUS_COLORS.get(text, ("#1E293B", "#94A3B8"))
        painter.save()
        if option.state & QStyle.State_Selected:
            painter.fillRect(option.rect, option.palette.highlight())
        elif option.backgroundBrush.style() != Qt.NoBrush:
            painter.fillRect(option.rect, option.backgroundBrush)

        painter.setRenderHint(QPainter.Antialiasing)
        pill_w = min(option.rect.width() - 14, 108)
        pill_h = 24
        px = option.rect.left() + (option.rect.width() - pill_w) // 2
        py = option.rect.top() + (option.rect.height() - pill_h) // 2
        pill_rect = QRect(px, py, max(48, pill_w), pill_h)

        painter.setBrush(QColor(bg_hex))
        painter.setPen(QPen(QColor(fg_hex), 1.0))
        painter.drawRoundedRect(pill_rect, 11.0, 11.0)

        painter.setFont(QFont("Segoe UI", 9, QFont.Bold))
        painter.setPen(QColor(fg_hex))
        painter.drawText(pill_rect, Qt.AlignCenter, text)
        painter.restore()


class PersonMonitoringTableWidget(QFrame):
    """Live auto-updating Person Monitoring Table with filtering, sorting, and reference snap preview."""

    preview_requested = Signal(str, object, str)  # path, QPixmap|None, metadata_text

    def __init__(
        self,
        coordinator: VaultSystemCoordinator,
        on_preview: Callable[[str, QPixmap | None, str], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.coordinator = coordinator
        self._on_preview = on_preview
        self._rows_cache: list[PersonMonitoringRow] = []
        self._pix_cache: dict[str, QPixmap] = {}
        self._live_crop_cache: dict[tuple[int, int], tuple[float, QPixmap]] = {}
        self._last_struct_sig: tuple | None = None
        self._last_render_rows: list[PersonMonitoringRow] = []
        self.setObjectName("Card")
        self._build_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)

        hdr = QHBoxLayout()
        hdr.setSpacing(8)
        title = QLabel("PERSON MONITORING TABLE")
        title.setStyleSheet("font-weight: 700; font-size: 13px; color: #F8FAFC;")
        self.summary_lbl = QLabel("Active: 0 | Exited: 0 | Total: 0")
        self.summary_lbl.setStyleSheet("color: #94A3B8; font-size: 11px; font-weight: 600;")

        self.person_filter_edit = QLineEdit()
        self.person_filter_edit.setPlaceholderText("Filter Person ID...")
        self.person_filter_edit.setClearButtonEnabled(True)
        self.person_filter_edit.setMaximumWidth(175)
        self.person_filter_edit.textChanged.connect(self._reapply_filters_and_sort)

        self.status_filter_combo = QComboBox()
        self.status_filter_combo.addItem("All Statuses", "")
        self.status_filter_combo.addItem("Active Only", "__ACTIVE__")
        for st in STATUS_CHOICES:
            self.status_filter_combo.addItem(st, st)
        self.status_filter_combo.currentIndexChanged.connect(self._reapply_filters_and_sort)

        self.sort_combo = QComboBox()
        self.sort_combo.addItem("Sort: Active First", "default")
        self.sort_combo.addItem("Sort: Entry Time (Newest)", "entry_desc")
        self.sort_combo.addItem("Sort: Entry Time (Oldest)", "entry_asc")
        self.sort_combo.addItem("Sort: Exit Time (Newest)", "exit_desc")
        self.sort_combo.addItem("Sort: Exit Time (Oldest)", "exit_asc")
        self.sort_combo.addItem("Sort: Dwell Time (Longest)", "dwell_desc")
        self.sort_combo.addItem("Sort: Dwell Time (Shortest)", "dwell_asc")
        self.sort_combo.currentIndexChanged.connect(self._reapply_filters_and_sort)

        hdr.addWidget(title)
        hdr.addSpacing(8)
        hdr.addWidget(self.summary_lbl)
        hdr.addStretch()
        hdr.addWidget(self.person_filter_edit)
        hdr.addWidget(self.status_filter_combo)
        hdr.addWidget(self.sort_combo)
        lay.addLayout(hdr)

        self.table = QTableWidget(0, len(PERSON_TABLE_COLUMNS))
        self.table.setHorizontalHeaderLabels(list(PERSON_TABLE_COLUMNS))
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(52)
        self.table.setIconSize(QSize(56, 44))
        self.table.setItemDelegateForColumn(2, _SnapThumbnailDelegate(self.table))
        self.table.setItemDelegateForColumn(3, _StatusPillDelegate(self.table))

        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.Fixed)
        self.table.setColumnWidth(0, 62)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        hh.setSectionResizeMode(2, QHeaderView.Fixed)
        self.table.setColumnWidth(2, 136)
        hh.setSectionResizeMode(3, QHeaderView.Fixed)
        self.table.setColumnWidth(3, 136)
        hh.setSectionResizeMode(4, QHeaderView.Stretch)
        hh.setSectionResizeMode(5, QHeaderView.Stretch)
        hh.setSectionResizeMode(6, QHeaderView.Stretch)
        hh.setSectionResizeMode(7, QHeaderView.Stretch)
        hh.sectionClicked.connect(self._on_header_clicked)

        self.table.cellClicked.connect(self._on_cell_clicked)
        self.table.cellDoubleClicked.connect(self._on_cell_double_clicked)
        lay.addWidget(self.table, 1)

    def _on_header_clicked(self, col: int) -> None:
        cycle_map = {
            4: ("entry_desc", "entry_asc", "default"),
            5: ("exit_desc", "exit_asc", "default"),
            6: ("dwell_desc", "dwell_asc", "default"),
        }
        if col not in cycle_map:
            return
        cur = str(self.sort_combo.currentData() or "default")
        opts = cycle_map[col]
        nxt = opts[0] if cur not in opts else opts[(opts.index(cur) + 1) % len(opts)]
        idx = self.sort_combo.findData(nxt)
        if idx >= 0:
            self.sort_combo.setCurrentIndex(idx)

    def _get_file_pixmap(self, path_str: str | None) -> QPixmap | None:
        if not path_str:
            return None
        cached = self._pix_cache.get(path_str)
        if cached is not None:
            return cached
        if Path(path_str).is_file():
            pix = QPixmap(path_str)
            if not pix.isNull():
                if len(self._pix_cache) > 250:
                    self._pix_cache.pop(next(iter(self._pix_cache)))
                self._pix_cache[path_str] = pix
                return pix
        return None

    def _get_live_crop_pixmap(self, cam_id: int, track_id: int) -> QPixmap | None:
        import time

        now_m = time.monotonic()
        cached = self._live_crop_cache.get((cam_id, track_id))
        if cached is not None and (now_m - cached[0]) < 2.0:
            return cached[1]
        worker = (getattr(self.coordinator, "workers", {}) or {}).get(cam_id)
        if worker is None:
            return cached[1] if cached else None
        view = worker.get_latest_view()
        if view is None or view.raw_frame is None or view.raw_frame.size == 0:
            return cached[1] if cached else None
        tp = next((p for p in view.tracked_persons if p.track_id == track_id), None)
        if tp is None:
            return cached[1] if cached else None
        h, w = view.raw_frame.shape[:2]
        x1 = max(0, min(w - 1, int(round(tp.bbox[0]))))
        y1 = max(0, min(h - 1, int(round(tp.bbox[1]))))
        x2 = max(x1 + 1, min(w, int(round(tp.bbox[2]))))
        y2 = max(y1 + 1, min(h, int(round(tp.bbox[3]))))
        crop = np.ascontiguousarray(view.raw_frame[y1:y2, x1:x2])
        if crop.size == 0:
            return cached[1] if cached else None
        qimg = QImage(crop.data, crop.shape[1], crop.shape[0], int(crop.strides[0]), QImage.Format_BGR888)
        pix = QPixmap.fromImage(qimg).copy()
        if len(self._live_crop_cache) > 64:
            self._live_crop_cache.pop(next(iter(self._live_crop_cache)))
        self._live_crop_cache[(cam_id, track_id)] = (now_m, pix)
        return pix

    def _resolve_pixmap(self, row: PersonMonitoringRow) -> QPixmap | None:
        if row.ref_snap_path:
            pix = self._get_file_pixmap(row.ref_snap_path)
            if pix is not None:
                return pix
        if row.live_snap_cam_tid is not None:
            return self._get_live_crop_pixmap(*row.live_snap_cam_tid)
        return None

    def _open_preview_for_row(self, row_idx: int) -> None:
        if not (0 <= row_idx < len(self._last_render_rows)):
            return
        row = self._last_render_rows[row_idx]
        pix = self._resolve_pixmap(row)
        path = row.ref_snap_path or ""
        if not path and pix is None:
            return
        meta = (
            f"{row.person_label} | Status: {row.status} | Matching: {row.matching}\n"
            f"Entry: {row.entry_time.strftime('%Y-%m-%d %H:%M:%S') if row.entry_time else '--'} | "
            f"Exit: {row.exit_time.strftime('%Y-%m-%d %H:%M:%S') if row.exit_time else '--'} | "
            f"Dwell: {format_dwell_hms(row.dwell_seconds)}"
        )
        if self._on_preview is not None:
            self._on_preview(path, pix, meta)
        else:
            self.preview_requested.emit(path, pix, meta)

    def _on_cell_clicked(self, row_idx: int, col: int) -> None:
        if col == 2:
            self._open_preview_for_row(row_idx)
        elif col in (4, 5) and 0 <= row_idx < len(self._last_render_rows):
            row = self._last_render_rows[row_idx]
            if not (row.entry_path or row.exit_path):
                return
            from PySide6.QtWidgets import QDialog
            dialog = QDialog(self)
            dialog.setWindowTitle(f"{row.person_label} | Camera {row.camera}")
            layout = QHBoxLayout(dialog)
            for label, path, stamp in (("Entry", row.entry_path, row.entry_time),
                                       ("Exit", row.exit_path, row.exit_time)):
                column = QVBoxLayout()
                column.addWidget(QLabel(f"{label} | {stamp or '--'}"))
                image = QLabel("No snapshot")
                pix = self._get_file_pixmap(path)
                if pix and not pix.isNull():
                    image.setPixmap(pix.scaled(480, 360, Qt.KeepAspectRatio, Qt.SmoothTransformation))
                column.addWidget(image)
                layout.addLayout(column)
            dialog.exec()
            dialog.deleteLater()

    def _on_cell_double_clicked(self, row_idx: int, _col: int) -> None:
        self._open_preview_for_row(row_idx)

    def refresh(self, now_dt: datetime | None = None) -> None:
        """Fetch latest data from coordinator/DB and refresh the table smoothly."""
        self._rows_cache = build_person_monitoring_rows(self.coordinator, now_dt=now_dt)
        # Prune stale live crops for confirmed or vanished tracks
        active_cam_tids = {r.live_snap_cam_tid for r in self._rows_cache if r.live_snap_cam_tid is not None}
        for key in list(self._live_crop_cache):
            if key not in active_cam_tids:
                self._live_crop_cache.pop(key, None)
        self._reapply_filters_and_sort()

    def _reapply_filters_and_sort(self) -> None:
        all_rows = self._rows_cache
        active_cnt = sum(1 for r in all_rows if r.is_active)
        exited_cnt = sum(1 for r in all_rows if r.status == "Exited")
        self.summary_lbl.setText(f"Active: {active_cnt} | Exited: {exited_cnt} | Total: {len(all_rows)}")

        ordered = filter_and_sort_rows(
            all_rows,
            person_query=self.person_filter_edit.text(),
            status_filter=str(self.status_filter_combo.currentData() or ""),
            sort_mode=str(self.sort_combo.currentData() or "default"),
        )

        # Signature excluding live dwell_seconds so live elapsed ticking updates in place cleanly
        struct_sig = tuple(
            (
                r.row_key, r.camera, r.entry_path, r.exit_path,
                r.person_label,
                r.ref_snap_path,
                r.live_snap_cam_tid,
                r.status,
                r.entry_time,
                r.exit_time,
                None if r.is_active else r.dwell_seconds,
                r.matching,
            )
            for r in ordered
        )
        if struct_sig == self._last_struct_sig and len(ordered) == self.table.rowCount():
            for idx, r in enumerate(ordered):
                if r.is_active:
                    item = self.table.item(idx, 6)
                    dwell_txt = format_dwell_hms(r.dwell_seconds)
                    if item is not None and item.text() != dwell_txt:
                        item.setText(dwell_txt)
                    if r.live_snap_cam_tid is not None:
                        snap_cell = self.table.item(idx, 2)
                        if snap_cell is not None and snap_cell.data(Qt.UserRole + 2) is None:
                            pix = self._resolve_pixmap(r)
                            if pix is not None:
                                snap_cell.setData(Qt.UserRole + 2, pix)
                                snap_cell.setToolTip("Click to enlarge reference snapshot")
            self._last_render_rows = ordered
            return

        selected_key = None
        cur_row = self.table.currentRow()
        if 0 <= cur_row < len(self._last_render_rows):
            selected_key = self._last_render_rows[cur_row].row_key
        v_scroll = self.table.verticalScrollBar().value()

        self._last_struct_sig = struct_sig
        self._last_render_rows = ordered
        self.table.setRowCount(len(ordered))

        restore_row = -1
        for r_idx, row in enumerate(ordered):
            if selected_key and row.row_key == selected_key:
                restore_row = r_idx

            sno_item = QTableWidgetItem(str(r_idx + 1))
            sno_item.setTextAlignment(Qt.AlignCenter)
            sno_item.setForeground(QColor("#94A3B8"))

            pid_item = QTableWidgetItem(row.person_label)
            if row.camera:
                pid_item.setToolTip(f"Camera {row.camera}")
            pid_item.setTextAlignment(Qt.AlignCenter)
            p_font = QFont("Segoe UI", 9, QFont.Bold)
            pid_item.setFont(p_font)
            pid_item.setForeground(_table_person_color(row.person_id))
            if row.tooltip_info:
                pid_item.setToolTip(row.tooltip_info)

            snap_item = QTableWidgetItem("")
            pix = self._resolve_pixmap(row)
            if pix is not None:
                snap_item.setData(Qt.UserRole + 2, pix)
                snap_item.setToolTip("Click to enlarge reference snapshot")
            else:
                snap_item.setToolTip("No snapshot available yet")

            status_item = QTableWidgetItem(row.status)
            status_item.setTextAlignment(Qt.AlignCenter)

            entry_str = row.entry_time.strftime("%H:%M:%S") if row.entry_time else "--"
            entry_item = QTableWidgetItem(entry_str)
            entry_item.setTextAlignment(Qt.AlignCenter)
            if row.entry_time:
                entry_item.setToolTip(row.entry_time.strftime("%Y-%m-%d %H:%M:%S UTC"))

            exit_str = row.exit_time.strftime("%H:%M:%S") if row.exit_time else "--"
            exit_item = QTableWidgetItem(exit_str)
            exit_item.setTextAlignment(Qt.AlignCenter)
            if row.exit_time:
                exit_item.setToolTip(row.exit_time.strftime("%Y-%m-%d %H:%M:%S UTC"))

            dwell_item = QTableWidgetItem(format_dwell_hms(row.dwell_seconds))
            dwell_item.setTextAlignment(Qt.AlignCenter)

            match_item = QTableWidgetItem(row.matching)
            match_item.setTextAlignment(Qt.AlignCenter)
            m_font = QFont("Segoe UI", 9, QFont.Bold)
            match_item.setFont(m_font)
            if row.matching.startswith("Matched"):
                match_item.setForeground(QColor("#4ADE80"))
            elif row.matching == "Matching...":
                match_item.setForeground(QColor("#60A5FA"))
            elif row.matching.startswith("Low Confidence"):
                match_item.setForeground(QColor("#FBBF24"))
            elif row.matching == "Manual Review Required":
                match_item.setForeground(QColor("#F87171"))
            else:
                match_item.setForeground(QColor("#94A3B8"))

            if self.coordinator.config.require_manual_session:
                if row.camera:
                    sno_item.setText(f"{r_idx + 1}\nCam {row.camera}")
                for cell, path in ((entry_item, row.entry_path), (exit_item, row.exit_path)):
                    if path:
                        from PySide6.QtGui import QIcon
                        cell.setIcon(QIcon(path))
                        cell.setToolTip(f"{cell.toolTip()} | Click to compare entry and exit")
            for c_idx, item in enumerate((sno_item, pid_item, snap_item, status_item, entry_item, exit_item, dwell_item, match_item)):
                item.setData(Qt.UserRole, row.row_key)
                self.table.setItem(r_idx, c_idx, item)

        if restore_row >= 0:
            self.table.selectRow(restore_row)
        self.table.verticalScrollBar().setValue(v_scroll)
