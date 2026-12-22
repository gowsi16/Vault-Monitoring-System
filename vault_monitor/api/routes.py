"""FastAPI REST & streaming routes for Vault Monitoring System."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response

from vault_monitor.config import get_hardware_summary
from vault_monitor.events.analytics_service import ReportFilter, ReportsAnalyticsService
from vault_monitor.events.export_utils import (
    generate_pdf_report_bytes,
    records_to_csv_bytes,
    records_to_excel_xml_bytes,
    records_to_xlsx_bytes,
)
from vault_monitor.models.schemas import (
    Camera2LinesSchema,
    CameraConfigIn,
    CameraConfigOut,
    PolygonROISchema,
    RFIDCardIn,
    RFIDScanIn,
    ROIConfigSchema,
    RTSPTestRequest,
    RTSPTestResponse,
    SettingsUpdate,
)
from vault_monitor.pipeline.coordinator import VaultSystemCoordinator


def _draw_basic_overlay(frame: np.ndarray, view: Any) -> np.ndarray:
    img = frame.copy()
    h, w = img.shape[:2]
    if view and view.roi and len(view.roi.points) >= 3:
        pts = np.array([[[int(p.x * w), int(p.y * h)] for p in view.roi.points]], dtype=np.int32)
        overlay = img.copy()
        color = (0, 210, 120) if view.roi.locked else (0, 180, 255)
        cv2.fillPoly(overlay, pts, color)
        cv2.addWeighted(overlay, 0.18, img, 0.82, 0, img)
        cv2.polylines(img, pts, True, color, 2)
    if view and getattr(view, "lines_cfg", None) is not None:
        for ln, color, lbl in (
            (view.lines_cfg.entry_line, (60, 210, 80), "ENTRY"),
            (view.lines_cfg.exit_line, (70, 110, 245), "EXIT"),
        ):
            if ln and ln.enabled:
                p1 = (int(ln.x1 * w), int(ln.y1 * h))
                p2 = (int(ln.x2 * w), int(ln.y2 * h))
                cv2.line(img, p1, p2, color, 2)
                mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
                end = (int(mid[0] + ln.direction_dx * 36), int(mid[1] + ln.direction_dy * 36))
                cv2.arrowedLine(img, mid, end, color, 2, tipLength=0.35)
                cv2.putText(img, lbl, (mid[0] + 6, mid[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    if view:
        for p in view.tracked_persons:
            x1, y1, x2, y2 = [int(v) for v in p.bbox]
            box_color = (0, 220, 130)
            cv2.rectangle(img, (x1, y1), (x2, y2), box_color, 2)
            label = f"ID:{p.track_id} {p.crossing_state.value}"
            cv2.putText(img, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)
    return img


def create_router(coordinator: VaultSystemCoordinator) -> APIRouter:
    router = APIRouter(prefix="/api")

    @router.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "hardware": get_hardware_summary(),
            "settings": coordinator.get_settings_dict(),
            "startup_recovery": coordinator.occupancy_engine.get_summary().get("startup_recovery", {}),
        }

    # ---------- Cameras ----------

    @router.get("/cameras", response_model=list[CameraConfigOut])
    def list_cameras() -> list[CameraConfigOut]:
        return coordinator.camera_manager.get_all_camera_statuses(only_configured=True)

    @router.put("/cameras/count")
    def set_camera_count(count: int = Query(..., ge=1, le=64)) -> dict[str, int]:
        eff = coordinator.sync_camera_workers(count)
        return {"camera_count": eff}

    @router.get("/tampering")
    def get_tampering_statuses() -> dict[int, dict[str, Any]]:
        out: dict[int, dict[str, Any]] = {}
        for cam in coordinator.camera_manager.get_all_camera_statuses(only_configured=True):
            st = coordinator.tamper_detector.get_state(cam.id)
            out[cam.id] = {
                "status": st.status.value,
                "detail": st.detail,
                "updated_at": st.updated_at.isoformat(),
            }
        return out

    @router.get("/pipeline/stages")
    def list_pipeline_stages() -> list[dict[str, Any]]:
        return [
            {
                "step": s.step,
                "key": s.key,
                "name": s.name,
                "purpose": s.purpose,
                "model_name": s.model_name,
                "model_path": s.model_path,
                "status": s.status,
                "load_state": s.load_state,
                "enabled": s.enabled,
            }
            for s in coordinator.pipeline_controller.get_stage_snapshots()
        ]

    @router.get("/cameras/{camera_id}", response_model=CameraConfigOut)
    def get_camera(camera_id: int) -> CameraConfigOut:
        cam = coordinator.camera_manager.get_camera_status(camera_id)
        if not cam:
            raise HTTPException(status_code=404, detail="Camera not found")
        return cam

    @router.put("/cameras/{camera_id}", response_model=CameraConfigOut)
    def update_camera(camera_id: int, payload: CameraConfigIn) -> CameraConfigOut:
        if payload.id != camera_id:
            payload.id = camera_id
        return coordinator.configure_camera(payload, apply=True)

    @router.post("/cameras/{camera_id}/test", response_model=RTSPTestResponse)
    def test_camera_rtsp(camera_id: int, req: RTSPTestRequest) -> RTSPTestResponse:
        return coordinator.camera_manager.test_rtsp(req, existing_camera_id=camera_id)

    @router.post("/cameras/{camera_id}/reconnect")
    def reconnect_camera(camera_id: int) -> dict[str, str]:
        coordinator.camera_manager.restart_camera(camera_id)
        return {"status": "reconnecting", "camera_id": str(camera_id)}

    @router.post("/cameras/{camera_id}/connect", response_model=CameraConfigOut)
    def connect_camera(camera_id: int) -> CameraConfigOut:
        cam = coordinator.camera_manager.connect_camera(camera_id)
        if not cam:
            raise HTTPException(status_code=404, detail="Camera not found")
        return cam

    @router.post("/cameras/{camera_id}/disconnect", response_model=CameraConfigOut)
    def disconnect_camera(camera_id: int) -> CameraConfigOut:
        cam = coordinator.camera_manager.disconnect_camera(camera_id)
        if not cam:
            raise HTTPException(status_code=404, detail="Camera not found")
        return cam

    @router.get("/cameras/{camera_id}/frame.jpg")
    def get_camera_frame(camera_id: int, annotated: bool = True) -> Response:
        pkt = coordinator.camera_manager.get_latest_frame(camera_id)
        if pkt is None:
            raise HTTPException(status_code=404, detail="No frame available")
        frame = pkt.frame
        if annotated:
            view = coordinator.workers[camera_id].get_latest_view() if camera_id in coordinator.workers else None
            frame = _draw_basic_overlay(frame, view)
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise HTTPException(status_code=500, detail="Frame encoding failed")
        return Response(content=buf.tobytes(), media_type="image/jpeg")

    # ---------- Polygons ----------

    @router.get("/polygons/{camera_id}", response_model=PolygonROISchema)
    def get_polygon(camera_id: int) -> PolygonROISchema:
        return coordinator.polygon_manager.get_polygon(camera_id)

    @router.put("/polygons/{camera_id}", response_model=PolygonROISchema)
    def save_polygon(camera_id: int, roi: PolygonROISchema) -> PolygonROISchema:
        if roi.camera_id != camera_id:
            roi.camera_id = camera_id
        try:
            return coordinator.polygon_manager.save_polygon(roi)
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/polygons/{camera_id}/lock", response_model=PolygonROISchema)
    def lock_polygon(camera_id: int) -> PolygonROISchema:
        try:
            return coordinator.polygon_manager.lock_polygon(camera_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/polygons/{camera_id}/unlock", response_model=PolygonROISchema)
    def unlock_polygon(camera_id: int) -> PolygonROISchema:
        return coordinator.polygon_manager.unlock_polygon(camera_id)

    @router.post("/polygons/{camera_id}/reset", response_model=PolygonROISchema)
    def reset_polygon(camera_id: int) -> PolygonROISchema:
        try:
            return coordinator.polygon_manager.reset_polygon(camera_id)
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.post("/polygons/{camera_id}/flip-direction", response_model=PolygonROISchema)
    def flip_polygon_direction(camera_id: int) -> PolygonROISchema:
        try:
            return coordinator.polygon_manager.flip_entry_direction(camera_id)
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    # ---------- Virtual Lines (Inside Vault Camera) ----------

    @router.get("/lines/{camera_id}", response_model=Camera2LinesSchema)
    def get_lines(camera_id: int) -> Camera2LinesSchema:
        return coordinator.polygon_manager.get_camera_lines(camera_id)

    @router.put("/lines/{camera_id}", response_model=Camera2LinesSchema)
    def save_lines(camera_id: int, lines: Camera2LinesSchema) -> Camera2LinesSchema:
        lines.camera_id = camera_id
        try:
            return coordinator.polygon_manager.save_camera_lines(lines)
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.post("/lines/{camera_id}/reset", response_model=Camera2LinesSchema)
    def reset_lines(camera_id: int) -> Camera2LinesSchema:
        try:
            return coordinator.polygon_manager.reset_camera_lines(camera_id)
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.post("/lines/{camera_id}/lock", response_model=Camera2LinesSchema)
    def lock_lines(camera_id: int) -> Camera2LinesSchema:
        return coordinator.polygon_manager.lock_camera_lines(camera_id)

    @router.post("/lines/{camera_id}/unlock", response_model=Camera2LinesSchema)
    def unlock_lines(camera_id: int) -> Camera2LinesSchema:
        return coordinator.polygon_manager.unlock_camera_lines(camera_id)

    # ---------- Unified Doorway ROI & Regions (Doorway + Inside + Outside + Inner/Outer Lines) ----------

    @router.get("/roi/{camera_id}", response_model=ROIConfigSchema)
    def get_full_roi(camera_id: int) -> ROIConfigSchema:
        return coordinator.polygon_manager.get_roi_config(camera_id)

    @router.put("/roi/{camera_id}", response_model=ROIConfigSchema)
    def save_full_roi(camera_id: int, cfg: ROIConfigSchema) -> ROIConfigSchema:
        cfg.camera_id = camera_id
        try:
            return coordinator.polygon_manager.save_full_roi_config(cfg)
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ---------- Monitoring Runs (Separate Start / Stop Sessions) ----------

    @router.get("/monitoring-runs")
    def list_monitoring_runs(
        date_from: str | None = None,
        date_to: str | None = None,
        limit: int = Query(200, ge=1, le=2000),
    ) -> list[Any]:
        return coordinator.db.list_monitoring_runs(date_from=date_from, date_to=date_to, limit=limit)

    @router.get("/monitoring-runs/status")
    def get_monitoring_run_status() -> dict[str, Any]:
        return coordinator.get_session_run_status()

    @router.post("/monitoring-runs/start")
    def start_monitoring_run(name: str | None = None) -> Any:
        return coordinator.start_monitoring_session(name=name)

    @router.post("/monitoring-runs/stop")
    def stop_monitoring_run() -> dict[str, Any]:
        stopped = coordinator.stop_monitoring_session()
        return {"stopped": stopped is not None, "run": stopped}

    @router.get("/monitoring-runs/{run_id}/detail")
    def get_monitoring_run_detail(run_id: int) -> dict[str, Any]:
        detail = ReportsAnalyticsService(coordinator).get_session_detail(run_id)
        if not detail:
            raise HTTPException(status_code=404, detail="Session not found")
        return detail

    @router.post("/monitoring-runs/{run_id}/verify-occupancy")
    def verify_run_occupancy(
        run_id: int,
        carry_forward_ids: list[int] = Query(default=[]),
        close_ids: list[int] = Query(default=[]),
    ) -> Any:
        updated = coordinator.verify_occupancy_operator(run_id, carry_forward_ids, close_ids)
        if not updated:
            raise HTTPException(status_code=404, detail="Session not found")
        return updated

    @router.post("/monitoring-runs/{run_id}/resolve-interrupted")
    def resolve_interrupted_run(run_id: int, close_as_completed: bool = True) -> Any:
        res = coordinator.db.resolve_interrupted_run(run_id, close_as_completed=close_as_completed)
        if not res:
            raise HTTPException(status_code=404, detail="Session not found")
        return res

    # ---------- Occupancy, Events & Sessions ----------

    @router.get("/occupancy")
    def get_occupancy() -> dict[str, Any]:
        return coordinator.occupancy_engine.get_summary()

    @router.get("/events")
    def list_events(
        camera_id: int | None = None,
        event_type: str | None = None,
        event_status: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        track_id: int | None = None,
        run_id: int | None = None,
        limit: int = Query(200, ge=1, le=2000),
    ) -> list[Any]:
        return coordinator.db.list_events(
            camera_id=camera_id,
            event_type=event_type,
            event_status=event_status,
            date_from=date_from,
            date_to=date_to,
            track_id=track_id,
            run_id=run_id,
            limit=limit,
        )

    @router.get("/sessions")
    def list_sessions(
        status: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        run_id: int | None = None,
        limit: int = Query(200, ge=1, le=2000),
    ) -> list[Any]:
        return coordinator.db.list_sessions(status=status, date_from=date_from, date_to=date_to, run_id=run_id, limit=limit)

    @router.post("/sessions/{session_id}/reconcile")
    def reconcile_session(session_id: int) -> Any:
        sess = coordinator.db.reconcile_session(session_id)
        if not sess:
            raise HTTPException(status_code=404, detail="Session not found")
        return sess

    # ---------- Snapshots ----------

    @router.get("/snapshots")
    def list_snapshots(
        date_str: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        camera_id: int | None = None,
        event_type: str | None = None,
        track_id: int | None = None,
        run_id: int | None = None,
    ) -> list[dict[str, Any]]:
        snaps = coordinator.db.list_snapshots(
            date_from=date_from or date_str,
            date_to=date_to or date_str,
            camera_id=camera_id,
            event_type=event_type,
            track_id=track_id,
            run_id=run_id,
        )
        if snaps:
            return [s.model_dump(mode="json") for s in snaps]
        return coordinator.snapshot_manager.list_snapshot_files(date_str=date_str, camera_id=camera_id)

    @router.get("/snapshots/file")
    def get_snapshot_file(path: str) -> FileResponse:
        root = coordinator.snapshot_manager.snapshots_root.resolve()
        candidate = Path(path).resolve()
        if not str(candidate).startswith(str(root)) or not candidate.is_file():
            raise HTTPException(status_code=404, detail="Snapshot file not found")
        return FileResponse(candidate)

    # ---------- RFID ----------

    @router.post("/rfid/scan")
    def rfid_scan(scan: RFIDScanIn) -> dict[str, Any]:
        return coordinator.rfid_manager.register_rfid_scan(scan)

    @router.get("/rfid/events")
    def list_rfid_events(limit: int = Query(100, ge=1, le=1000)) -> list[dict[str, Any]]:
        return coordinator.rfid_manager.list_rfid_events(limit=limit)

    @router.get("/rfid/cards")
    def list_rfid_cards() -> list[dict[str, Any]]:
        return coordinator.rfid_manager.list_cards()

    @router.post("/rfid/cards")
    def upsert_rfid_card(card: RFIDCardIn) -> dict[str, Any]:
        return coordinator.rfid_manager.upsert_card(card)

    # ---------- Alerts & Settings ----------

    @router.get("/alerts")
    def list_alerts(
        acknowledged: bool | None = None,
        run_id: int | None = None,
        limit: int = Query(200, ge=1, le=1000),
    ) -> list[Any]:
        return coordinator.alert_manager.list_alerts(acknowledged=acknowledged, run_id=run_id, limit=limit)

    @router.post("/alerts/{alert_id}/acknowledge")
    def acknowledge_alert(alert_id: int) -> dict[str, bool]:
        ok = coordinator.alert_manager.acknowledge(alert_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Alert not found")
        return {"acknowledged": True}

    @router.get("/settings")
    def get_settings() -> dict[str, Any]:
        return coordinator.get_settings_dict()

    @router.patch("/settings")
    def update_settings(patch: SettingsUpdate) -> dict[str, Any]:
        return coordinator.update_settings(patch)

    @router.post("/database/vacuum")
    def vacuum_db() -> dict[str, Any]:
        coordinator.db.vacuum_database()
        return coordinator.db.get_db_stats()

    # ---------- Reports & Analytics ----------

    @router.get("/reports/analytics")
    def get_reports_analytics(
        date_preset: str = "All Dates",
        date_from: str | None = None,
        date_to: str | None = None,
        run_id: int | None = None,
        camera_id: int | None = None,
        person_id: int | None = None,
        session_status: str | None = None,
        severity: str | None = None,
    ) -> dict[str, Any]:
        svc = ReportsAnalyticsService(coordinator)
        flt = ReportFilter(
            date_preset=date_preset,
            date_from=date_from,
            date_to=date_to,
            session_scope="Specific Session" if run_id is not None else "All Sessions",
            run_id=run_id,
            camera_id=camera_id,
            person_id=person_id,
            session_status=session_status,
            severity=severity,
        )
        return {
            "kpis": svc.get_summary_kpis(flt),
            "sessions": svc.get_session_history_rows(flt),
            "entry_exit": svc.get_entry_exit_rows(flt),
            "occupancy": svc.get_occupancy_report(flt),
            "person_activity": svc.get_person_activity_report(flt),
            "camera_health": svc.get_camera_health_report(flt),
            "camera_tampering": svc.get_camera_tampering_report(flt),
            "suspicious_activity": svc.get_suspicious_activity_report(flt),
        }

    @router.get("/reports/export")
    def export_report(
        kind: str = Query("sessions", pattern="^(events|sessions|analytics)$"),
        fmt: str = Query("csv", pattern="^(csv|json|excel|xlsx|pdf)$"),
        date_from: str | None = None,
        date_to: str | None = None,
        run_id: int | None = None,
    ) -> Response:
        svc = ReportsAnalyticsService(coordinator)
        flt = ReportFilter(
            date_preset="Custom Date Range" if (date_from or date_to) else "All Dates",
            date_from=date_from,
            date_to=date_to,
            session_scope="Specific Session" if run_id is not None else "All Sessions",
            run_id=run_id,
        )
        if kind == "events":
            items = [e.model_dump(mode="json") for e in coordinator.db.list_events(date_from=date_from, date_to=date_to, run_id=run_id, limit=2000)]
        elif kind == "analytics":
            items = svc.get_entry_exit_rows(flt)
        else:
            items = [s.model_dump(mode="json") for s in coordinator.db.list_sessions(date_from=date_from, date_to=date_to, run_id=run_id, limit=2000)]

        if fmt == "json":
            return JSONResponse(content={"kind": kind, "count": len(items), "records": items})
        if fmt == "excel":
            data = records_to_excel_xml_bytes(items, sheet_name=f"Vault_{kind}")
            return Response(
                content=data,
                media_type="application/vnd.ms-excel",
                headers={"Content-Disposition": f"attachment; filename=vault_{kind}_report.xls"},
            )
        if fmt == "xlsx":
            sheets = {
                "Session_History": svc.get_session_history_rows(flt),
                "Entry_Exit": svc.get_entry_exit_rows(flt),
                "Camera_Health": svc.get_camera_health_report(flt),
                "Tampering": svc.get_camera_tampering_report(flt),
                "Suspicious_Activity": svc.get_suspicious_activity_report(flt),
            }
            data = records_to_xlsx_bytes(sheets, metadata={"Kind": kind, "Session": run_id or "All"})
            return Response(
                content=data,
                media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                headers={"Content-Disposition": f"attachment; filename=vaultguard_{kind}_report.xlsx"},
            )
        if fmt == "pdf":
            data = generate_pdf_report_bytes(
                report_title=f"{kind.title()} Security Report",
                metadata={"Session": f"SESS-{run_id:04d}" if run_id else "All Sessions"},
                kpis=svc.get_summary_kpis(flt),
                sections=[("Records", items)],
            )
            return Response(
                content=data,
                media_type="application/pdf",
                headers={"Content-Disposition": f"attachment; filename=vaultguard_{kind}_report.pdf"},
            )

        data = records_to_csv_bytes(items)
        return Response(
            content=data,
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename=vault_{kind}_report.csv"},
        )

    @router.get("/state")
    def dashboard_state(request: Request) -> dict[str, Any]:
        return {
            "cameras": coordinator.camera_manager.get_all_camera_statuses(),
            "occupancy": coordinator.occupancy_engine.get_summary(),
            "alerts": coordinator.alert_manager.list_alerts(limit=50),
            "events": coordinator.db.list_events(limit=50),
        }

    # ---------- Permanent Person Re-ID & Identity Reports ----------

    @router.get("/persons")
    def list_registered_persons() -> list[dict[str, Any]]:
        return coordinator.person_db.list_persons(include_embeddings=False)

    @router.get("/persons/{person_id}")
    def get_registered_person(person_id: int) -> dict[str, Any]:
        person = coordinator.person_db.get_person(person_id)
        if not person:
            raise HTTPException(status_code=404, detail="Registered person not found")
        embs = person.pop("osnet_embeddings", [])
        person["embedding_samples"] = len(embs)
        person["embedding_dim"] = len(embs[0]) if embs else 0
        person["observations"] = coordinator.person_db.list_person_observations(person_id=person_id, limit=100)
        person["history"] = coordinator.person_db.list_identity_reports(person_id=person_id, limit=100)
        person["activities"] = coordinator.person_db.list_person_activities(person_id=person_id, limit=150)
        return person

    @router.get("/persons/{person_id}/activities")
    def get_person_activities(
        person_id: int,
        limit: int = Query(150, ge=1, le=2000),
    ) -> list[dict[str, Any]]:
        return coordinator.person_db.list_person_activities(person_id=person_id, limit=limit)

    @router.get("/activities")
    def list_activities(
        person_id: int | None = None,
        limit: int = Query(150, ge=1, le=2000),
    ) -> list[dict[str, Any]]:
        return coordinator.person_db.list_person_activities(person_id=person_id, limit=limit)

    @router.get("/observations")
    def list_person_observations(
        person_id: int | None = None,
        camera_id: int | None = None,
        limit: int = Query(200, ge=1, le=2000),
    ) -> list[dict[str, Any]]:
        return coordinator.person_db.list_person_observations(
            person_id=person_id,
            camera_id=camera_id,
            include_embedding=False,
            limit=limit,
        )

    @router.get("/compare")
    def compare_person_observations(
        left_obs_id: int = Query(..., ge=1),
        right_obs_id: int = Query(..., ge=1),
    ) -> dict[str, Any]:
        result = coordinator.person_reid.compare_observations(left_obs_id, right_obs_id)
        if not result:
            raise HTTPException(status_code=404, detail="Observation not found for comparison")
        return result

    @router.get("/identity-reports")
    def list_identity_reports(
        person_id: int | None = None,
        event_type: str | None = None,
        run_id: int | None = None,
        limit: int = Query(300, ge=1, le=2000),
    ) -> list[dict[str, Any]]:
        return coordinator.person_db.list_identity_reports(
            person_id=person_id,
            event_type=event_type,
            run_id=run_id,
            limit=limit,
        )

    @router.post("/identity-reports/{report_id}/resolve")
    def resolve_identity_report(
        report_id: int,
        target_person_id: int = Query(..., ge=1),
    ) -> dict[str, Any]:
        resolved = coordinator.person_db.resolve_pending_report(report_id, target_person_id)
        if not resolved:
            raise HTTPException(status_code=404, detail="Identity report or target person not found")
        return resolved

    return router
