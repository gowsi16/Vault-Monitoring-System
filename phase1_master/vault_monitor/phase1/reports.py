"""Background local PDF generation using existing Pillow; no GUI or cloud service."""
from __future__ import annotations

import io
import queue
import threading
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def pdf_from_jpegs(pages):
    """Embed compressed raster pages without retaining every decoded image in RAM."""
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = [0]

    def obj(number, content):
        offsets.append(out.tell())
        out.write(f"{number} 0 obj\n".encode()+content+b"\nendobj\n")

    obj(1, b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{3+i*3} 0 R" for i in range(len(pages)))
    obj(2, f"<< /Type /Pages /Count {len(pages)} /Kids [{kids}] >>".encode())
    for i, page in enumerate(pages):
        n = 3+i*3
        obj(n, f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /XObject << /Im0 {n+1} 0 R >> >> /Contents {n+2} 0 R >>".encode())
        obj(n+1, f"<< /Type /XObject /Subtype /Image /Width 1240 /Height 1754 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length {len(page)} >>\nstream\n".encode()+page+b"\nendstream")
        command = b"q 595 0 0 842 0 0 cm /Im0 Do Q"
        obj(n+2, f"<< /Length {len(command)} >>\nstream\n".encode()+command+b"\nendstream")
    xref = out.tell()
    out.write(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for pos in offsets[1:]:
        out.write(f"{pos:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return out.getvalue()


def company_logo():
    # Existing SVG consists of geometric paths and requires no GUI application.
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtSvg import QSvgRenderer
    path = Path(__file__).parents[1] / "ui/assets/vaultguard_logo.svg"
    image = QImage(80, 80, QImage.Format_RGBA8888)
    image.fill(0)
    painter = QPainter(image)
    QSvgRenderer(str(path)).render(painter, QRectF(0, 0, 80, 80))
    painter.end()
    return Image.frombytes("RGBA", (80,80), bytes(image.bits()))


class ReportGenerator:
    def __init__(self, store):
        self.store = store
        self.jobs = queue.Queue(maxsize=8)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name="Phase1Reports", daemon=True)
        self.thread.start()

    def submit(self, session):
        try:
            self.jobs.put_nowait(session["id"])
        except queue.Full:
            # Durable PENDING status is picked up by the worker, including after restart.
            pass

    def generate(self, session):
        try:
            font = ImageFont.truetype("arial.ttf", 18)
            title_font = ImageFont.truetype("arial.ttf", 30)
        except OSError:
            font = ImageFont.load_default(size=18)
            title_font = ImageFont.load_default(size=30)
        pages = []
        page = draw = None
        y = 0
        logo = company_logo()

        def finish_page():
            if page is not None:
                compressed = io.BytesIO()
                page.save(compressed, format="JPEG", quality=85)
                pages.append(compressed.getvalue())

        def new_page():
            nonlocal page, draw, y
            finish_page()
            page = Image.new("RGB", (1240, 1754), "white")
            draw = ImageDraw.Draw(page)
            draw.rectangle((0,0,1240,100), fill="#142840")
            page.paste(logo, (30,10), logo)
            draw.text((125,28), "VaultGuard | Vault Monitoring System", font=title_font, fill="white")
            draw.text((50,1690), f"{session['id']} | Page {len(pages)+1} | Count-based audit; identity not verified", font=font, fill="#42536b")
            y = 130

        def line(value):
            nonlocal y
            for text in textwrap.wrap(str(value), width=100) or [""]:
                if y > 1610:
                    new_page()
                draw.text((50,y), text, font=font, fill="#142840")
                y += 28

        new_page()
        for key in ("branch_name", "branch_id", "device_id", "id", "start", "end", "state", "compliance", "elapsed",
                    "occupied_seconds", "entries", "exits", "occupancy", "door_status", "timing_uncertain"):
            line(f"{key.replace('_',' ').title()}: {session.get(key)}")
        line(f"Persons detected: {len(session['persons'])} | ID cards: {sum(bool(p['id_card']) for p in session['persons'])} | Faces: {sum(bool(p['face']) for p in session['persons'])}")
        line("SOP CHECKLIST")
        for key, value in session.get("checklist", {}).items():
            line(f"{key}: {value}")
        line("INDIVIDUAL TIMINGS (only continuous camera-local tracks)")
        for visit in session["visits"]:
            line(f"Track {visit['track']}: {visit['entry']} to {visit['exit']}; duration {visit['duration']} sec; reliable {visit['reliable']}")
        line("ALERTS AND VIOLATIONS")
        for alert in session["alerts"]:
            line(f"{alert['timestamp']} {alert['code']}: {alert['message']}")
        line("CHRONOLOGICAL SOP TIMELINE")
        for e in session["events"]:
            line(f"{e['step']}. {e['timestamp']} | {e['status']} | {e['activity']} | {e['reason']}")
        refs = []
        for p in session["persons"]:
            refs.append((p["id"]+" person", p["person_image"]))
            for kind in ("id_card", "face"):
                if p[kind]:
                    refs.append((p["id"]+" "+kind, p[kind]["evidence"]))
        refs.extend((e["activity"], e["evidence"]) for e in session["events"] if e["evidence"])
        used = set()
        for label, ref in refs:
            if not ref or ref in used:
                continue
            used.add(ref)
            new_page()
            line(label)
            line(ref)
            try:
                img = Image.open(io.BytesIO(self.store.read(ref, "report-generator"))).convert("RGB")
                img.thumbnail((1120,1380))
                page.paste(img, (50,240))
            except (OSError, ValueError):
                line("Evidence unavailable")
        finish_page()
        reference = self.store.put(session, "report.pdf", pdf_from_jpegs(pages))
        session["report_status"] = "READY"
        session["report"] = reference
        self.store.save(session)
        self.store.export(session)

    def _run(self):
        while not self.stop_event.is_set():
            try:
                sid = self.jobs.get(timeout=1)
            except queue.Empty:
                pending = [s for s in self.store.history(limit=1000) if s["end"] and s.get("report_status") == "PENDING"]
                if not pending:
                    continue
                sid = pending[-1]["id"]
            session = self.store.get(sid)
            if not session or not session["end"] or session.get("report_status") == "READY":
                continue
            try:
                self.generate(session)
            except Exception:
                session["report_status"] = "FAILED"
                self.store.save(session)

    def close(self):
        self.stop_event.set()
        self.thread.join()
