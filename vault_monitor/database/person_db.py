"""Separate SQLite Identity Database: `persons`, `person_observations`, and `person_events`."""

from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import (
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    desc,
    text,
)
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from vault_monitor.ai.appearance import compute_attribute_similarity


class PersonBase(DeclarativeBase):
    pass


class PermanentPersonModel(PersonBase):
    """Registered permanent person profile (`Person 1`, `Person 2`, ...)."""

    __tablename__ = "persons"

    person_id = Column(Integer, primary_key=True, autoincrement=True)
    person_label = Column(String(40), unique=True, nullable=False, index=True)
    first_seen = Column(DateTime, default=datetime.utcnow, nullable=False)
    last_seen = Column(DateTime, default=datetime.utcnow, nullable=False)
    current_status = Column(String(30), default="OUTSIDE", nullable=False, index=True)  # INSIDE | OUTSIDE | UNKNOWN
    activity_status = Column(String(40), default="PERSON_DETECTED", nullable=False)
    activity_message = Column(Text, default="", nullable=False)
    last_activity_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    reference_snapshot = Column(Text, nullable=True)  # Best-quality reference snapshot path
    original_snapshot_path = Column(Text, nullable=True)
    latest_snapshot_path = Column(Text, nullable=True)
    mask_path = Column(Text, nullable=True)
    isolated_image_path = Column(Text, nullable=True)
    best_quality_score = Column(Float, default=0.0, nullable=False)
    last_similarity = Column(Float, default=0.0, nullable=False)
    total_observations = Column(Integer, default=0, nullable=False)
    entry_count = Column(Integer, default=0, nullable=False)
    exit_count = Column(Integer, default=0, nullable=False)
    total_visits = Column(Integer, default=0, nullable=False)
    last_entry_at = Column(DateTime, nullable=True)
    last_exit_at = Column(DateTime, nullable=True)
    total_dwell_seconds = Column(Float, default=0.0, nullable=False)
    entry_snapshot_path = Column(Text, nullable=True)
    exit_snapshot_path = Column(Text, nullable=True)
    osnet_embeddings_json = Column(Text, default="[]", nullable=False)
    appearance_features_json = Column(Text, default="{}", nullable=False)


class PersonActivityModel(PersonBase):
    """Chronological movement activity timeline per person / live track."""

    __tablename__ = "person_activities"
    run_id = Column(Integer, nullable=True, index=True)

    activity_id = Column(Integer, primary_key=True, autoincrement=True)
    person_id = Column(Integer, ForeignKey("persons.person_id"), nullable=True, index=True)
    person_label = Column(String(60), default="UNCERTAIN", nullable=False)
    camera_id = Column(Integer, nullable=False)
    camera_name = Column(String(120), nullable=False)
    track_id = Column(Integer, nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    location_status = Column(String(30), default="UNKNOWN", nullable=False)
    activity_status = Column(String(40), default="PERSON_DETECTED", nullable=False)
    description = Column(Text, default="", nullable=False)


class PersonObservationModel(PersonBase):
    """Individual captured person observations with masks, cutouts, bbox, embedding, and attributes."""

    __tablename__ = "person_observations"
    run_id = Column(Integer, nullable=True, index=True)

    observation_id = Column(Integer, primary_key=True, autoincrement=True)
    person_id = Column(Integer, ForeignKey("persons.person_id"), nullable=True, index=True)
    camera_id = Column(Integer, nullable=False, index=True)
    camera_name = Column(String(120), nullable=False)
    track_id = Column(Integer, nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    original_snapshot = Column(Text, nullable=True)
    segmented_image = Column(Text, nullable=True)
    segmentation_mask = Column(Text, nullable=True)
    bbox_json = Column(Text, default="[]", nullable=False)
    embedding_json = Column(Text, default="[]", nullable=False)
    appearance_attributes_json = Column(Text, default="{}", nullable=False)
    quality_score = Column(Float, default=0.0, nullable=False)
    similarity_score = Column(Float, default=0.0, nullable=False)
    verification_status = Column(String(40), default="PENDING VERIFICATION", nullable=False)


class PersonIdentityEventModel(PersonBase):
    """Linked event & verification records tied to `persons` (kept distinct from main `vault_monitor.db`)."""

    __tablename__ = "person_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    event_id = Column(Integer, nullable=False, index=True)  # Main DB person_events.id (0 for pure detections)
    run_id = Column(Integer, nullable=True, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    camera_id = Column(Integer, nullable=False)
    camera_name = Column(String(120), nullable=False)
    event_type = Column(String(50), nullable=False, index=True)
    person_id = Column(Integer, ForeignKey("persons.person_id"), nullable=True, index=True)
    person_label = Column(String(60), default="UNCERTAIN", nullable=False)
    track_id = Column(Integer, nullable=False)
    snapshot_path = Column(Text, nullable=True)
    mask_path = Column(Text, nullable=True)
    isolated_image_path = Column(Text, nullable=True)
    segmentation_status = Column(String(30), default="BBOX_FALLBACK", nullable=False)
    similarity_score = Column(Float, default=0.0, nullable=False)
    verification_status = Column(String(40), default="PENDING VERIFICATION", nullable=False)
    previous_vault_status = Column(String(30), default="UNKNOWN", nullable=False)
    updated_vault_status = Column(String(30), default="UNKNOWN", nullable=False)
    quality_score = Column(Float, default=0.0, nullable=False)
    quality_warning = Column(Text, default="", nullable=False)
    appearance_summary = Column(Text, default="", nullable=False)
    appearance_features_json = Column(Text, default="{}", nullable=False)


def _cos_sim(vec_a: list[float] | np.ndarray, vec_b: list[float] | np.ndarray) -> float:
    a = np.asarray(vec_a, dtype=np.float32).ravel()
    b = np.asarray(vec_b, dtype=np.float32).ravel()
    if a.size == 0 or b.size == 0 or a.shape != b.shape:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(max(0.0, min(1.0, float(np.dot(a, b) / (na * nb)))))


_NEUTRAL_COLOURS = {"Unknown", "Black", "White", "Grey", "Charcoal", "Dark"}


def compare_observation_dicts(
    obs_a: dict[str, Any],
    obs_b: dict[str, Any],
    match_threshold: float = 0.78,
    uncertain_threshold: float = 0.60,
) -> dict[str, Any]:
    """Compare two stored observations (OSNet cosine + Upper/Lower clothing + visual consistency)."""
    emb_a = obs_a.get("embedding") or []
    emb_b = obs_b.get("embedding") or []
    osnet_sim = _cos_sim(emb_a, emb_b) if (emb_a and emb_b) else 0.0

    feat_a = obs_a.get("appearance_attributes") or {}
    feat_b = obs_b.get("appearance_attributes") or {}
    attr_sim = compute_attribute_similarity(feat_a, feat_b) if (feat_a and feat_b) else 0.0

    up_a = feat_a.get("upper_body") or {}
    up_b = feat_b.get("upper_body") or {}
    lo_a = feat_a.get("lower_body") or {}
    lo_b = feat_b.get("lower_body") or {}
    oth_a = feat_a.get("other") or {}
    oth_b = feat_b.get("other") or {}

    u_col_a = str(up_a.get("shirt_colour", "Unknown")).split()[0]
    u_col_b = str(up_b.get("shirt_colour", "Unknown")).split()[0]
    l_col_a = str(lo_a.get("pant_colour", "Unknown")).split()[0]
    l_col_b = str(lo_b.get("pant_colour", "Unknown")).split()[0]

    upper_match = (
        up_a.get("shirt_colour") == up_b.get("shirt_colour")
        or u_col_a in _NEUTRAL_COLOURS
        or u_col_b in _NEUTRAL_COLOURS
    )
    lower_match = (
        lo_a.get("pant_colour") == lo_b.get("pant_colour")
        or l_col_a in _NEUTRAL_COLOURS
        or l_col_b in _NEUTRAL_COLOURS
    )
    upper_conflict = u_col_a not in _NEUTRAL_COLOURS and u_col_b not in _NEUTRAL_COLOURS and u_col_a != u_col_b
    lower_conflict = l_col_a not in _NEUTRAL_COLOURS and l_col_b not in _NEUTRAL_COLOURS and l_col_a != l_col_b

    if emb_a and emb_b:
        combined = 0.78 * osnet_sim + 0.22 * attr_sim
    else:
        combined = attr_sim
    if upper_conflict or lower_conflict:
        combined *= 0.85

    if combined >= match_threshold and not (upper_conflict and lower_conflict):
        verdict = "MATCH"
    elif combined >= uncertain_threshold or (not emb_a or not emb_b):
        verdict = "PENDING VERIFICATION" if combined >= (uncertain_threshold * 0.75) else "NO MATCH"
    else:
        verdict = "NO MATCH"

    upper_text = (
        f"Left: {up_a.get('shirt_colour', 'Unknown')} {up_a.get('clothing_type', '')} ({up_a.get('pattern', 'Plain')})\n"
        f"Right: {up_b.get('shirt_colour', 'Unknown')} {up_b.get('clothing_type', '')} ({up_b.get('pattern', 'Plain')})\n"
        f"Status: {'Consistent' if not upper_conflict else 'Mismatch'}"
    )
    lower_text = (
        f"Left: {lo_a.get('pant_colour', 'Unknown')} {lo_a.get('clothing_type', '')} ({lo_a.get('pattern', 'Plain')})\n"
        f"Right: {lo_b.get('pant_colour', 'Unknown')} {lo_b.get('clothing_type', '')} ({lo_b.get('pattern', 'Plain')})\n"
        f"Status: {'Consistent' if not lower_conflict else 'Mismatch'}"
    )
    hair_same = oth_a.get("hair_appearance") == oth_b.get("hair_appearance")
    prop_same = str(oth_a.get("body_proportions", "")).split("(")[0].strip() == str(oth_b.get("body_proportions", "")).split("(")[0].strip()

    return {
        "osnet_similarity": round(osnet_sim, 4),
        "attribute_similarity": round(attr_sim, 4),
        "combined_score": round(combined, 4),
        "verdict": verdict,
        "upper_match": upper_match and not upper_conflict,
        "lower_match": lower_match and not lower_conflict,
        "upper_comparison": upper_text,
        "lower_comparison": lower_text,
        "clothing_comparison": f"Clothing similarity {attr_sim * 100:.0f}% (Upper {'OK' if not upper_conflict else 'Diff'}, Lower {'OK' if not lower_conflict else 'Diff'})",
        "visual_consistency": f"Hair: {'Match' if hair_same else 'Varies'} | Proportions: {'Match' if prop_same else 'Varies'} | Overall: {attr_sim * 100:.0f}%",
    }


class PersonIdentityDB:
    """Thread-safe separate identity database persisting `persons`, `person_observations`, and `person_events`."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        engine = create_engine(
            f"sqlite:///{db_path.as_posix()}",
            connect_args={"check_same_thread": False},
            future=True,
        )
        PersonBase.metadata.create_all(engine)
        self._run_migrations(engine)
        self._session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)

    def _run_migrations(self, engine) -> None:
        with engine.begin() as conn:
            for table in ("person_activities", "person_observations"):
                columns = {r[1] for r in conn.execute(text(f"PRAGMA table_info({table})"))}
                if columns and "run_id" not in columns:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN run_id INTEGER"))
            cols = {r[1] for r in conn.execute(text("PRAGMA table_info(persons)")).fetchall()}
            for col_name, ddl in (
                ("latest_snapshot_path", "TEXT"),
                ("total_observations", "INTEGER NOT NULL DEFAULT 0"),
                ("activity_status", "TEXT NOT NULL DEFAULT 'PERSON_DETECTED'"),
                ("activity_message", "TEXT NOT NULL DEFAULT ''"),
                ("last_activity_at", "DATETIME"),
                ("total_visits", "INTEGER NOT NULL DEFAULT 0"),
                ("last_entry_at", "DATETIME"),
                ("last_exit_at", "DATETIME"),
                ("total_dwell_seconds", "REAL NOT NULL DEFAULT 0"),
                ("entry_snapshot_path", "TEXT"),
                ("exit_snapshot_path", "TEXT"),
            ):
                if cols and col_name not in cols:
                    conn.execute(text(f"ALTER TABLE persons ADD COLUMN {col_name} {ddl}"))

    def _person_dict(self, row: PermanentPersonModel, include_embeddings: bool = True) -> dict[str, Any]:
        feats = {}
        try:
            feats = json.loads(row.appearance_features_json or "{}")
        except Exception:
            feats = {}
        embs: list[list[float]] = []
        if include_embeddings:
            try:
                embs = json.loads(row.osnet_embeddings_json or "[]")
            except Exception:
                embs = []
        best_snap = row.reference_snapshot or row.original_snapshot_path
        latest_snap = row.latest_snapshot_path or best_snap
        return {
            "person_id": row.person_id,
            "person_label": row.person_label,
            "first_detected_at": row.first_seen,
            "last_detected_at": row.last_seen,
            "first_seen": row.first_seen,
            "last_seen": row.last_seen,
            "vault_status": row.current_status,
            "current_status": row.current_status,
            "location_status": row.current_status,
            "activity_status": getattr(row, "activity_status", "PERSON_DETECTED") or "PERSON_DETECTED",
            "activity_message": getattr(row, "activity_message", "") or "",
            "last_activity_at": getattr(row, "last_activity_at", None) or row.last_seen,
            "best_quality_score": row.best_quality_score,
            "reference_snapshot": best_snap,
            "original_snapshot_path": row.original_snapshot_path,
            "best_snapshot_path": best_snap,
            "latest_snapshot_path": latest_snap,
            "mask_path": row.mask_path,
            "isolated_image_path": row.isolated_image_path,
            "osnet_embeddings": embs,
            "appearance_features": feats,
            "last_similarity": row.last_similarity,
            "total_observations": int(row.total_observations or 0),
            "entry_count": row.entry_count,
            "exit_count": row.exit_count,
            "total_visits": int(row.total_visits or 0),
            "last_entry_at": row.last_entry_at,
            "last_exit_at": row.last_exit_at,
            "total_dwell_seconds": float(row.total_dwell_seconds or 0.0),
            "entry_snapshot_path": row.entry_snapshot_path,
            "exit_snapshot_path": row.exit_snapshot_path,
        }

    def _observation_dict(self, row: PersonObservationModel, include_embedding: bool = False) -> dict[str, Any]:
        feats = {}
        bbox: list[float] = []
        emb: list[float] = []
        try:
            feats = json.loads(row.appearance_attributes_json or "{}")
        except Exception:
            feats = {}
        try:
            bbox = json.loads(row.bbox_json or "[]")
        except Exception:
            bbox = []
        if include_embedding:
            try:
                emb = json.loads(row.embedding_json or "[]")
            except Exception:
                emb = []
        return {
            "observation_id": row.observation_id,
            "run_id": row.run_id,
            "person_id": row.person_id,
            "camera_id": row.camera_id,
            "camera_name": row.camera_name,
            "track_id": row.track_id,
            "timestamp": row.timestamp,
            "original_snapshot": row.original_snapshot,
            "segmented_image": row.segmented_image,
            "segmentation_mask": row.segmentation_mask,
            "bbox": bbox,
            "embedding": emb,
            "appearance_attributes": feats,
            "quality_score": row.quality_score,
            "similarity_score": row.similarity_score,
            "verification_status": row.verification_status,
        }

    def _report_dict(self, row: PersonIdentityEventModel) -> dict[str, Any]:
        feats = {}
        try:
            feats = json.loads(row.appearance_features_json or "{}")
        except Exception:
            feats = {}
        return {
            "id": row.id,
            "event_id": row.event_id,
            "run_id": row.run_id,
            "timestamp": row.timestamp,
            "camera_id": row.camera_id,
            "camera_name": row.camera_name,
            "event_type": row.event_type,
            "permanent_person_id": row.person_id,
            "person_id": row.person_id,
            "person_label": row.person_label,
            "track_id": row.track_id,
            "snapshot_path": row.snapshot_path,
            "mask_path": row.mask_path,
            "isolated_image_path": row.isolated_image_path,
            "segmentation_status": row.segmentation_status,
            "appearance_similarity": row.similarity_score,
            "similarity_score": row.similarity_score,
            "identity_verification_status": row.verification_status,
            "verification_status": row.verification_status,
            "previous_vault_status": row.previous_vault_status,
            "updated_vault_status": row.updated_vault_status,
            "quality_score": row.quality_score,
            "quality_warning": row.quality_warning,
            "appearance_summary": row.appearance_summary,
            "appearance_features": feats,
        }

    def list_persons(self, include_embeddings: bool = False) -> list[dict[str, Any]]:
        with self._lock, self._session_factory() as db:
            rows = db.query(PermanentPersonModel).order_by(PermanentPersonModel.person_id).all()
            return [self._person_dict(r, include_embeddings=include_embeddings) for r in rows]

    def get_person(self, person_id: int) -> dict[str, Any] | None:
        with self._lock, self._session_factory() as db:
            row = db.get(PermanentPersonModel, person_id)
            return self._person_dict(row, include_embeddings=True) if row else None

    def register_new_person(
        self,
        timestamp: datetime,
        vault_status: str,
        quality_score: float,
        original_snapshot_path: str | None,
        best_snapshot_path: str | None,
        mask_path: str | None,
        isolated_image_path: str | None,
        embedding: list[float] | None,
        appearance_features: dict[str, Any],
        is_vault_entry: bool = False,
        is_vault_exit: bool = False,
    ) -> dict[str, Any]:
        with self._lock, self._session_factory() as db:
            max_id = db.query(PermanentPersonModel.person_id).order_by(desc(PermanentPersonModel.person_id)).first()
            next_num = (int(max_id[0]) + 1) if max_id else 1
            embs = [embedding] if embedding else []
            ref_snap = best_snapshot_path or original_snapshot_path
            row = PermanentPersonModel(
                person_id=next_num,
                person_label=f"Person {next_num}",
                first_seen=timestamp,
                last_seen=timestamp,
                current_status=vault_status,
                activity_status="INSIDE_VAULT" if vault_status == "INSIDE" else ("OUTSIDE_VAULT" if vault_status == "OUTSIDE" else "PERSON_DETECTED"),
                activity_message="",
                last_activity_at=timestamp,
                best_quality_score=quality_score,
                original_snapshot_path=original_snapshot_path,
                reference_snapshot=ref_snap,
                latest_snapshot_path=ref_snap,
                mask_path=mask_path,
                isolated_image_path=isolated_image_path,
                osnet_embeddings_json=json.dumps(embs),
                appearance_features_json=json.dumps(appearance_features),
                last_similarity=1.0,
                total_observations=0,
                entry_count=1 if is_vault_entry else 0,
                exit_count=1 if is_vault_exit else 0,
                total_visits=1 if is_vault_entry else 0,
                last_entry_at=timestamp if is_vault_entry else None,
                last_exit_at=timestamp if is_vault_exit else None,
                entry_snapshot_path=ref_snap if is_vault_entry else None,
                exit_snapshot_path=ref_snap if is_vault_exit else None,
            )
            db.add(row)
            db.commit()
            db.refresh(row)
            return self._person_dict(row)

    def update_person_observation(
        self,
        person_id: int,
        timestamp: datetime,
        updated_vault_status: str,
        similarity: float,
        quality_score: float,
        snapshot_path: str | None,
        mask_path: str | None,
        isolated_image_path: str | None,
        embedding: list[float] | None,
        appearance_features: dict[str, Any],
        is_vault_entry: bool = False,
        is_vault_exit: bool = False,
        exit_dwell_seconds: float | None = None,
    ) -> dict[str, Any] | None:
        with self._lock, self._session_factory() as db:
            row = db.get(PermanentPersonModel, person_id)
            if not row:
                return None
            row.last_seen = max(row.last_seen, timestamp)
            row.current_status = updated_vault_status
            row.last_similarity = round(float(similarity), 4)
            if snapshot_path:
                row.latest_snapshot_path = snapshot_path
            if is_vault_entry:
                row.entry_count += 1
                row.total_visits += 1
                row.last_entry_at = timestamp
                row.entry_snapshot_path = snapshot_path or row.entry_snapshot_path
            if is_vault_exit:
                row.exit_count += 1
                row.last_exit_at = timestamp
                row.exit_snapshot_path = snapshot_path or row.exit_snapshot_path
                if exit_dwell_seconds is not None:
                    row.total_dwell_seconds += exit_dwell_seconds
                elif row.last_entry_at is not None and timestamp >= row.last_entry_at:
                    row.total_dwell_seconds += (timestamp - row.last_entry_at).total_seconds()
            if quality_score >= row.best_quality_score and snapshot_path:
                row.best_quality_score = quality_score
                row.reference_snapshot = snapshot_path
                if mask_path:
                    row.mask_path = mask_path
                if isolated_image_path:
                    row.isolated_image_path = isolated_image_path
                if appearance_features:
                    row.appearance_features_json = json.dumps(appearance_features)
            elif not row.isolated_image_path and isolated_image_path:
                row.mask_path = mask_path or row.mask_path
                row.isolated_image_path = isolated_image_path
            if embedding:
                try:
                    embs = json.loads(row.osnet_embeddings_json or "[]")
                except Exception:
                    embs = []
                embs.append(embedding)
                if len(embs) > 5:
                    embs = embs[-5:]
                row.osnet_embeddings_json = json.dumps(embs)
            db.commit()
            db.refresh(row)
            return self._person_dict(row)

    def record_observation(
        self,
        person_id: int | None,
        camera_id: int,
        camera_name: str,
        track_id: int,
        timestamp: datetime,
        original_snapshot: str | None,
        segmented_image: str | None,
        segmentation_mask: str | None,
        bbox: tuple[float, float, float, float] | list[float],
        embedding: list[float] | None,
        appearance_attributes: dict[str, Any],
        quality_score: float,
        similarity_score: float,
        verification_status: str,
        run_id: int | None = None,
    ) -> dict[str, Any]:
        with self._lock, self._session_factory() as db:
            row = PersonObservationModel(
                run_id=run_id,
                person_id=person_id,
                camera_id=camera_id,
                camera_name=camera_name,
                track_id=int(track_id),
                timestamp=timestamp,
                original_snapshot=original_snapshot,
                segmented_image=segmented_image,
                segmentation_mask=segmentation_mask,
                bbox_json=json.dumps([round(float(v), 2) for v in bbox]),
                embedding_json=json.dumps(embedding or []),
                appearance_attributes_json=json.dumps(appearance_attributes or {}),
                quality_score=round(float(quality_score), 4),
                similarity_score=round(float(similarity_score), 4),
                verification_status=verification_status,
            )
            db.add(row)
            if person_id is not None:
                p = db.get(PermanentPersonModel, person_id)
                if p is not None:
                    p.total_observations = int(p.total_observations or 0) + 1
                    p.last_seen = max(p.last_seen, timestamp)
                    if original_snapshot:
                        p.latest_snapshot_path = original_snapshot
            db.commit()
            db.refresh(row)
            return self._observation_dict(row, include_embedding=False)

    def list_person_observations(
        self,
        person_id: int | None = None,
        camera_id: int | None = None,
        include_embedding: bool = False,
        limit: int = 200,
        run_id: int | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock, self._session_factory() as db:
            q = db.query(PersonObservationModel)
            if run_id is not None:
                q = q.filter(PersonObservationModel.run_id == run_id)
            if person_id is not None:
                q = q.filter(PersonObservationModel.person_id == person_id)
            if camera_id is not None:
                q = q.filter(PersonObservationModel.camera_id == camera_id)
            rows = q.order_by(desc(PersonObservationModel.timestamp), desc(PersonObservationModel.observation_id)).limit(limit).all()
            return [self._observation_dict(r, include_embedding=include_embedding) for r in rows]

    def get_observation(self, observation_id: int, include_embedding: bool = True) -> dict[str, Any] | None:
        with self._lock, self._session_factory() as db:
            row = db.get(PersonObservationModel, observation_id)
            return self._observation_dict(row, include_embedding=include_embedding) if row else None

    def compare_observations_by_id(
        self,
        observation_id_a: int,
        observation_id_b: int,
        match_threshold: float = 0.78,
        uncertain_threshold: float = 0.60,
    ) -> dict[str, Any] | None:
        obs_a = self.get_observation(observation_id_a, include_embedding=True)
        obs_b = self.get_observation(observation_id_b, include_embedding=True)
        if not obs_a or not obs_b:
            return None
        res = compare_observation_dicts(obs_a, obs_b, match_threshold=match_threshold, uncertain_threshold=uncertain_threshold)
        res["left"] = self.get_observation(observation_id_a, include_embedding=False)
        res["right"] = self.get_observation(observation_id_b, include_embedding=False)
        return res

    def record_activity(
        self,
        person_id: int | None,
        person_label: str,
        camera_id: int,
        camera_name: str,
        track_id: int,
        timestamp: datetime,
        location_status: str,
        activity_status: str,
        description: str,
        update_location: bool = False,
        run_id: int | None = None,
    ) -> dict[str, Any] | None:
        """Append a chronological movement activity entry cleanly without flooding duplicate states."""
        with self._lock, self._session_factory() as db:
            last = (
                db.query(PersonActivityModel)
                .filter(
                    PersonActivityModel.person_id == person_id if person_id is not None else PersonActivityModel.person_id.is_(None),
                    PersonActivityModel.run_id == run_id,
                    PersonActivityModel.camera_id == camera_id,
                    PersonActivityModel.track_id == int(track_id),
                )
                .order_by(desc(PersonActivityModel.activity_id))
                .first()
            )
            if last is not None and last.activity_status == activity_status and last.description == description:
                if person_id is not None:
                    p = db.get(PermanentPersonModel, person_id)
                    if p is not None:
                        p.last_activity_at = max(p.last_activity_at or timestamp, timestamp)
                        db.commit()
                return None

            row = PersonActivityModel(
                run_id=run_id,
                person_id=person_id,
                person_label=person_label or "UNCERTAIN",
                camera_id=camera_id,
                camera_name=camera_name,
                track_id=int(track_id),
                timestamp=timestamp,
                location_status=location_status,
                activity_status=activity_status,
                description=description,
            )
            db.add(row)
            if person_id is not None:
                p = db.get(PermanentPersonModel, person_id)
                if p is not None:
                    p.activity_status = activity_status
                    p.activity_message = description
                    p.last_activity_at = max(p.last_activity_at or timestamp, timestamp)
                    if update_location and location_status in ("INSIDE", "OUTSIDE", "UNKNOWN"):
                        p.current_status = location_status
            db.commit()
            db.refresh(row)
            return {
                "activity_id": row.activity_id,
                "person_id": row.person_id,
                "person_label": row.person_label,
                "camera_id": row.camera_id,
                "camera_name": row.camera_name,
                "track_id": row.track_id,
                "timestamp": row.timestamp,
                "location_status": row.location_status,
                "activity_status": row.activity_status,
                "description": row.description,
            }

    def list_person_activities(
        self,
        person_id: int | None = None,
        limit: int = 150,
        run_id: int | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock, self._session_factory() as db:
            q = db.query(PersonActivityModel)
            if run_id is not None:
                q = q.filter(PersonActivityModel.run_id == run_id)
            if person_id is not None:
                q = q.filter(PersonActivityModel.person_id == person_id)
            rows = q.order_by(desc(PersonActivityModel.timestamp), desc(PersonActivityModel.activity_id)).limit(limit).all()
            return [
                {
                    "activity_id": r.activity_id,
                    "run_id": r.run_id,
                    "person_id": r.person_id,
                    "person_label": r.person_label,
                    "camera_id": r.camera_id,
                    "camera_name": r.camera_name,
                    "track_id": r.track_id,
                    "timestamp": r.timestamp,
                    "location_status": r.location_status,
                    "activity_status": r.activity_status,
                    "description": r.description,
                }
                for r in rows
            ]

    def create_identity_report(
        self,
        event_id: int,
        run_id: int | None,
        timestamp: datetime,
        camera_id: int,
        camera_name: str,
        event_type: str,
        permanent_person_id: int | None,
        person_label: str,
        track_id: int,
        snapshot_path: str | None,
        mask_path: str | None,
        isolated_image_path: str | None,
        segmentation_status: str,
        appearance_similarity: float,
        identity_verification_status: str,
        previous_vault_status: str,
        updated_vault_status: str,
        quality_score: float,
        quality_warning: str,
        appearance_summary: str,
        appearance_features: dict[str, Any],
    ) -> dict[str, Any]:
        with self._lock, self._session_factory() as db:
            row = PersonIdentityEventModel(
                event_id=event_id,
                run_id=run_id,
                timestamp=timestamp,
                camera_id=camera_id,
                camera_name=camera_name,
                event_type=event_type,
                person_id=permanent_person_id,
                person_label=person_label,
                track_id=track_id,
                snapshot_path=snapshot_path,
                mask_path=mask_path,
                isolated_image_path=isolated_image_path,
                segmentation_status=segmentation_status,
                similarity_score=round(float(appearance_similarity), 4),
                verification_status=identity_verification_status,
                previous_vault_status=previous_vault_status,
                updated_vault_status=updated_vault_status,
                quality_score=round(float(quality_score), 4),
                quality_warning=quality_warning,
                appearance_summary=appearance_summary,
                appearance_features_json=json.dumps(appearance_features),
            )
            db.add(row)
            db.commit()
            db.refresh(row)
            return self._report_dict(row)

    def upgrade_report_media(
        self,
        event_id: int,
        snapshot_path: str,
        mask_path: str | None,
        isolated_image_path: str | None,
        segmentation_status: str,
        quality_score: float,
        quality_warning: str,
        appearance_summary: str,
        appearance_features: dict[str, Any],
        permanent_person_id: int | None = None,
        person_label: str | None = None,
        similarity: float | None = None,
        verification_status: str | None = None,
        updated_vault_status: str | None = None,
    ) -> dict[str, Any] | None:
        with self._lock, self._session_factory() as db:
            row = db.query(PersonIdentityEventModel).filter(PersonIdentityEventModel.event_id == event_id).first()
            if not row:
                return None
            row.snapshot_path = snapshot_path
            if mask_path:
                row.mask_path = mask_path
            if isolated_image_path:
                row.isolated_image_path = isolated_image_path
            row.segmentation_status = segmentation_status
            row.quality_score = round(float(quality_score), 4)
            row.quality_warning = quality_warning
            row.appearance_summary = appearance_summary
            row.appearance_features_json = json.dumps(appearance_features)
            if permanent_person_id is not None:
                row.person_id = permanent_person_id
            if person_label is not None:
                row.person_label = person_label
            if similarity is not None:
                row.similarity_score = round(float(similarity), 4)
            if verification_status is not None:
                row.verification_status = verification_status
            if updated_vault_status is not None:
                row.updated_vault_status = updated_vault_status
            db.commit()
            db.refresh(row)
            return self._report_dict(row)

    def list_identity_reports(
        self,
        person_id: int | None = None,
        event_type: str | None = None,
        run_id: int | None = None,
        limit: int = 300,
        *,
        event_ids: list[int] | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock, self._session_factory() as db:
            q = db.query(PersonIdentityEventModel)
            if event_ids is not None:
                q = q.filter(PersonIdentityEventModel.event_id.in_(event_ids))
            if person_id is not None:
                q = q.filter(PersonIdentityEventModel.person_id == person_id)
            if event_type:
                q = q.filter(PersonIdentityEventModel.event_type == event_type)
            if run_id is not None:
                q = q.filter(PersonIdentityEventModel.run_id == run_id)
            rows = q.order_by(desc(PersonIdentityEventModel.timestamp), desc(PersonIdentityEventModel.id)).limit(limit).all()
            return [self._report_dict(r) for r in rows]

    def confirm_track_report(self, event_id: int, person_id: int, similarity: float,
                             *, dwell: float = 0.) -> bool:
        """Finish a pending crossing in place, retaining the original timestamp and photo."""
        with self._lock, self._session_factory() as db:
            rep = db.query(PersonIdentityEventModel).filter_by(event_id=event_id, camera_id=2).first()
            person = db.get(PermanentPersonModel, person_id)
            if (not rep or not person or rep.person_id is not None or
                    rep.verification_status != "UNCERTAIN" or rep.event_type not in ("VAULT ENTRY", "VAULT EXIT")):
                return False
            entering = rep.event_type == "VAULT ENTRY"
            rep.person_id = person_id
            rep.person_label = person.person_label
            rep.verification_status = "MATCHED_EXISTING"
            rep.similarity_score = round(float(similarity), 4)
            rep.updated_vault_status = "INSIDE" if entering else "OUTSIDE"
            person.current_status = rep.updated_vault_status
            person.last_seen = max(person.last_seen, rep.timestamp)
            if entering:
                person.entry_count += 1
                person.total_visits += 1
                person.last_entry_at = rep.timestamp
                person.entry_snapshot_path = rep.snapshot_path
            else:
                person.exit_count += 1
                person.last_exit_at = rep.timestamp
                person.exit_snapshot_path = rep.snapshot_path
                person.total_dwell_seconds += max(0., dwell)
            db.commit()
            return True

    def resolve_pending_report(self, report_id: int, target_person_id: int) -> dict[str, Any] | None:
        """Manually associate an UNCERTAIN / PENDING event with a registered Permanent Person."""
        with self._lock, self._session_factory() as db:
            rep = db.get(PersonIdentityEventModel, report_id)
            person = db.get(PermanentPersonModel, target_person_id)
            if not rep or not person:
                return None
            rep.person_id = person.person_id
            rep.person_label = person.person_label
            rep.verification_status = "MANUALLY_VERIFIED"
            if rep.event_type == "VAULT ENTRY":
                rep.updated_vault_status = "INSIDE"
                person.current_status = "INSIDE"
                person.entry_count += 1
            elif rep.event_type == "VAULT EXIT":
                rep.updated_vault_status = "OUTSIDE"
                person.current_status = "OUTSIDE"
                person.exit_count += 1
            person.last_seen = max(person.last_seen, rep.timestamp)
            db.commit()
            db.refresh(rep)
            return self._report_dict(rep)
