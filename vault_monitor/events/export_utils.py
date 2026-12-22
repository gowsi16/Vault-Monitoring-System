"""Shared CSV, genuine OOXML (.xlsx), SpreadsheetML (.xls), Chart PNG, and PDF report export helpers."""

from __future__ import annotations

import csv
import io
import zipfile
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any


def records_to_csv_bytes(records: list[dict[str, Any]]) -> bytes:
    buf = io.StringIO()
    if records:
        writer = csv.DictWriter(buf, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    else:
        buf.write("no_records\n")
    return ("\ufeff" + buf.getvalue()).encode("utf-8")


def records_to_excel_xml_bytes(records: list[dict[str, Any]], sheet_name: str = "VaultReport") -> bytes:
    """Generate a valid Microsoft Excel SpreadsheetML (.xls) XML workbook with zero extra dependencies."""
    headers = list(records[0].keys()) if records else ["status"]
    rows_data = records if records else [{"status": "No records"}]

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<?mso-application progid="Excel.Sheet"?>',
        '<Workbook xmlns="urn:schemas-microsoft-com:office:spreadsheet" '
        'xmlns:ss="urn:schemas-microsoft-com:office:spreadsheet">',
        '<DocumentProperties xmlns="urn:schemas-microsoft-com:office:office">'
        "<Title>VaultGuard AI — Intelligent Vault Security System Report</Title>"
        "<Author>VaultGuard AI</Author>"
        "<Company>Embsys Intelligence Private Limited</Company>"
        "</DocumentProperties>",
        f'<Worksheet ss:Name="{escape(sheet_name[:31])}"><Table>',
    ]
    lines.append("<Row>")
    for h in headers:
        lines.append(f'<Cell><Data ss:Type="String">{escape(str(h))}</Data></Cell>')
    lines.append("</Row>")

    for rec in rows_data:
        lines.append("<Row>")
        for h in headers:
            val = rec.get(h, "")
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                lines.append(f'<Cell><Data ss:Type="Number">{val}</Data></Cell>')
            else:
                lines.append(f'<Cell><Data ss:Type="String">{escape("" if val is None else str(val))}</Data></Cell>')
        lines.append("</Row>")

    lines.append("</Table></Worksheet></Workbook>")
    return "\n".join(lines).encode("utf-8")


def _col_letter(idx_1based: int) -> str:
    res = ""
    n = idx_1based
    while n > 0:
        n, rem = divmod(n - 1, 26)
        res = chr(65 + rem) + res
    return res


def _build_xlsx_sheet_xml(records: list[dict[str, Any]]) -> str:
    headers = list(records[0].keys()) if records else ["Status"]
    rows = records if records else [{"Status": "No records"}]

    xml_parts = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>',
    ]
    # Header row (style s="1")
    xml_parts.append('<row r="1">')
    for ci, h in enumerate(headers, start=1):
        ref = f"{_col_letter(ci)}1"
        xml_parts.append(f'<c r="{ref}" t="inlineStr" s="1"><is><t>{escape(str(h))}</t></is></c>')
    xml_parts.append("</row>")

    for ri, rec in enumerate(rows, start=2):
        xml_parts.append(f'<row r="{ri}">')
        for ci, h in enumerate(headers, start=1):
            ref = f"{_col_letter(ci)}{ri}"
            val = rec.get(h, "")
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                xml_parts.append(f'<c r="{ref}"><v>{val}</v></c>')
            else:
                txt = "" if val is None else str(val)
                xml_parts.append(f'<c r="{ref}" t="inlineStr"><is><t>{escape(txt)}</t></is></c>')
        xml_parts.append("</row>")

    xml_parts.append("</sheetData></worksheet>")
    return "".join(xml_parts)


def records_to_xlsx_bytes(
    sheets: dict[str, list[dict[str, Any]]],
    metadata: dict[str, Any] | None = None,
) -> bytes:
    """Create a genuine multi-sheet OpenXML (.xlsx) ZIP archive openable by Excel, LibreOffice & Python."""
    ordered_sheets: list[tuple[str, list[dict[str, Any]]]] = []
    if metadata:
        meta_rows = [{"Field": str(k), "Value": str(v)} for k, v in metadata.items()]
        ordered_sheets.append(("Summary_Filters", meta_rows))
    for name, recs in sheets.items():
        clean_name = "".join(ch if ch not in "[]:*?/\\" else "_" for ch in str(name))[:31] or "Sheet"
        ordered_sheets.append((clean_name, recs))
    if not ordered_sheets:
        ordered_sheets.append(("Report", []))

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # [Content_Types].xml
        ov_sheets = "".join(
            f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            for i in range(1, len(ordered_sheets) + 1)
        )
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/styles.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
            f"{ov_sheets}</Types>",
        )
        zf.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
            'Target="xl/workbook.xml"/></Relationships>',
        )
        wb_sheets = "".join(
            f'<sheet name="{escape(sname)}" sheetId="{i}" r:id="rId{i}"/>'
            for i, (sname, _) in enumerate(ordered_sheets, start=1)
        )
        zf.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f"<sheets>{wb_sheets}</sheets></workbook>",
        )
        rels = "".join(
            f'<Relationship Id="rId{i}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{i}.xml"/>'
            for i in range(1, len(ordered_sheets) + 1)
        ) + (
            f'<Relationship Id="rId{len(ordered_sheets) + 1}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
            'Target="styles.xml"/>'
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{rels}</Relationships>',
        )
        zf.writestr(
            "xl/styles.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font>'
            '<font><b/><color rgb="FFFFFFFF"/><sz val="11"/><name val="Calibri"/></font></fonts>'
            '<fills count="3"><fill><patternFill patternType="none"/></fill>'
            '<fill><patternFill patternType="gray125"/></fill>'
            '<fill><patternFill patternType="solid"><fgColor rgb="FF17243A"/></patternFill></fill></fills>'
            '<borders count="1"><border/></borders>'
            '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
            '<cellXfs count="2">'
            '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
            '<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1"/>'
            "</cellXfs></styleSheet>",
        )
        for i, (_sname, recs) in enumerate(ordered_sheets, start=1):
            zf.writestr(f"xl/worksheets/sheet{i}.xml", _build_xlsx_sheet_xml(recs))
    return buf.getvalue()


def render_chart_to_figure(fig, dataset: dict[str, Any], chart_key: str) -> None:
    """Render any of the 10 analytics chart datasets cleanly onto a Matplotlib Figure with empty-state support."""
    fig.clear()
    fig.patch.set_facecolor("#17243A")
    ax = fig.add_subplot(111)
    ax.set_facecolor("#111C2E")
    ax.tick_params(colors="#CBD5E1", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#2A3F5F")
    ax.grid(True, axis="y", color="#1E304D", linestyle="--", linewidth=0.6, alpha=0.8)

    title = dataset.get("title", chart_key)
    ax.set_title(title, color="#F8FAFC", fontsize=10, fontweight="bold", pad=8)

    labels = list(dataset.get("labels") or [])
    if not labels:
        ax.text(
            0.5,
            0.5,
            "No recorded data for selected filters",
            transform=ax.transAxes,
            ha="center",
            va="center",
            color="#94A3B8",
            fontsize=9,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        fig.tight_layout(pad=1.0)
        return

    x = list(range(len(labels)))
    if chart_key == "daily_entry_exit":
        w = 0.36
        ax.bar([i - w / 2 for i in x], dataset.get("entries", []), width=w, color="#22C55E", label="Entries")
        ax.bar([i + w / 2 for i in x], dataset.get("exits", []), width=w, color="#3B82F6", label="Exits")
        ax.legend(facecolor="#17243A", edgecolor="#2A3F5F", labelcolor="#F8FAFC", fontsize=8)
    elif chart_key == "daily_occupancy":
        w = 0.36
        ax.bar([i - w / 2 for i in x], dataset.get("avg", []), width=w, color="#3B82F6", label="Avg")
        ax.bar([i + w / 2 for i in x], dataset.get("peak", []), width=w, color="#F59E0B", label="Peak")
        ax.legend(facecolor="#17243A", edgecolor="#2A3F5F", labelcolor="#F8FAFC", fontsize=8)
    elif chart_key in ("hourly_occupancy", "security_events_over_time"):
        vals = dataset.get("values", [])
        color = "#3B82F6" if chart_key == "hourly_occupancy" else "#F59E0B"
        ax.plot(x, vals, marker="o", linewidth=2.0, color=color)
        ax.fill_between(x, vals, color=color, alpha=0.18)
    elif chart_key == "camera_uptime_downtime":
        up = dataset.get("uptime", [])
        dn = dataset.get("downtime", [])
        ax.bar(x, up, color="#22C55E", label="Uptime %")
        ax.bar(x, dn, bottom=up, color="#EF4444", label="Downtime %")
        ax.set_ylim(0, 105)
        ax.legend(facecolor="#17243A", edgecolor="#2A3F5F", labelcolor="#F8FAFC", fontsize=8)
    elif chart_key == "session_activity_comparison":
        w = 0.25
        ax.bar([i - w for i in x], dataset.get("entries", []), width=w, color="#22C55E", label="Entries")
        ax.bar(x, dataset.get("exits", []), width=w, color="#3B82F6", label="Exits")
        ax.bar([i + w for i in x], dataset.get("alerts", []), width=w, color="#EF4444", label="Security/Tamper")
        ax.legend(facecolor="#17243A", edgecolor="#2A3F5F", labelcolor="#F8FAFC", fontsize=8)
    elif chart_key == "suspicious_by_severity":
        colors = [{"CRITICAL": "#EF4444", "WARNING": "#F59E0B", "INFO": "#3B82F6"}.get(lbl.upper(), "#60A5FA") for lbl in labels]
        ax.bar(x, dataset.get("values", []), color=colors)
    else:
        ax.bar(x, dataset.get("values", []), color="#3B82F6")

    short_labels = [str(lbl)[-11:] if len(str(lbl)) > 11 else str(lbl) for lbl in labels]
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, rotation=25 if len(labels) > 4 else 0, ha="right" if len(labels) > 4 else "center", fontsize=7)
    fig.tight_layout(pad=1.0)


def generate_pdf_report_bytes(
    *,
    report_title: str,
    metadata: dict[str, Any],
    kpis: dict[str, Any],
    sections: list[tuple[str, list[dict[str, Any]]]],
    chart_pngs: list[tuple[str, bytes]] | None = None,
    snapshot_paths: list[tuple[str, str]] | None = None,
    out_path: Path | None = None,
) -> bytes:
    """Render a branded VaultGuard AI PDF report using Qt QPdfWriter/QPainter with charts, tables, and snapshots."""
    import tempfile
    from PySide6.QtCore import QMarginsF, QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QImage, QPageLayout, QPageSize, QPainter, QPdfWriter, QPen

    tmp_file = None
    target_path = out_path
    if target_path is None:
        tmp_file = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
        tmp_file.close()
        target_path = Path(tmp_file.name)

    try:
        writer = QPdfWriter(str(target_path))
        writer.setPageSize(QPageSize(QPageSize.A4))
        writer.setResolution(150)
        writer.setPageMargins(QMarginsF(12, 12, 12, 12), QPageLayout.Millimeter)
        writer.setTitle(f"VaultGuard AI — {report_title}")
        writer.setCreator("VaultGuard AI — Embsys Intelligence Private Limited")

        painter = QPainter(writer)
        rect = painter.viewport()
        w = float(rect.width())
        h = float(rect.height())
        y = 20.0
        page_num = 1

        def new_page() -> None:
            nonlocal y, page_num
            writer.newPage()
            page_num += 1
            y = 24.0
            painter.setPen(QColor("#64748B"))
            painter.setFont(QFont("Segoe UI", 8))
            painter.drawText(QRectF(0, h - 28, w, 20), Qt.AlignRight, f"VaultGuard AI Report | Page {page_num}")

        # Header Block
        painter.fillRect(QRectF(0, y, w, 92), QColor("#17243A"))
        painter.setPen(QPen(QColor("#3B82F6"), 2))
        painter.drawRect(QRectF(0, y, w, 92))
        painter.setPen(QColor("#FFFFFF"))
        painter.setFont(QFont("Segoe UI", 16, QFont.Bold))
        painter.drawText(QRectF(18, y + 12, w - 36, 32), Qt.AlignLeft, f"VaultGuard AI — {report_title}")
        painter.setPen(QColor("#93C5FD"))
        painter.setFont(QFont("Segoe UI", 9))
        meta_line = "  |  ".join(f"{k}: {v}" for k, v in metadata.items())
        painter.drawText(QRectF(18, y + 48, w - 36, 36), Qt.AlignLeft | Qt.TextWordWrap, f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}  |  {meta_line}")
        y += 108

        # Summary KPI strip
        painter.setPen(QColor("#1E293B"))
        painter.setFont(QFont("Segoe UI", 11, QFont.Bold))
        painter.drawText(QRectF(0, y, w, 24), Qt.AlignLeft, "Summary Statistics")
        y += 26
        kpi_items = list(kpis.items())
        cols = 4
        box_w = (w - (cols - 1) * 10) / cols
        for idx, (k, v) in enumerate(kpi_items):
            r_idx, c_idx = divmod(idx, cols)
            bx = c_idx * (box_w + 10)
            by = y + r_idx * 54
            painter.fillRect(QRectF(bx, by, box_w, 46), QColor("#F1F5F9"))
            painter.setPen(QPen(QColor("#CBD5E1"), 1))
            painter.drawRect(QRectF(bx, by, box_w, 46))
            painter.setPen(QColor("#475569"))
            painter.setFont(QFont("Segoe UI", 8))
            painter.drawText(QRectF(bx + 8, by + 4, box_w - 16, 16), Qt.AlignLeft, str(k))
            painter.setPen(QColor("#0F172A"))
            painter.setFont(QFont("Segoe UI", 11, QFont.Bold))
            painter.drawText(QRectF(bx + 8, by + 20, box_w - 16, 22), Qt.AlignLeft, str(v))
        rows_used = (len(kpi_items) + cols - 1) // cols
        y += max(1, rows_used) * 54 + 14

        # Tables per section
        for sec_title, recs in sections:
            if y > h - 140:
                new_page()
            painter.setPen(QColor("#0F172A"))
            painter.setFont(QFont("Segoe UI", 11, QFont.Bold))
            painter.drawText(QRectF(0, y, w, 24), Qt.AlignLeft, f"{sec_title} ({len(recs)} record(s))")
            y += 26
            if not recs:
                painter.setPen(QColor("#64748B"))
                painter.setFont(QFont("Segoe UI", 9))
                painter.drawText(QRectF(0, y, w, 20), Qt.AlignLeft, "No records match the active filters.")
                y += 26
                continue

            headers = list(recs[0].keys())[:9]  # cap columns for readable A4 layout
            col_w = w / max(1, len(headers))
            painter.fillRect(QRectF(0, y, w, 24), QColor("#17243A"))
            painter.setPen(QColor("#FFFFFF"))
            painter.setFont(QFont("Segoe UI", 7.5, QFont.Bold))
            for ci, hdr in enumerate(headers):
                painter.drawText(QRectF(ci * col_w + 4, y + 4, col_w - 8, 18), Qt.AlignLeft, str(hdr)[:22])
            y += 24

            for r_i, rec in enumerate(recs[:150]):
                if y > h - 50:
                    new_page()
                bg = QColor("#FFFFFF") if r_i % 2 == 0 else QColor("#F8FAFC")
                painter.fillRect(QRectF(0, y, w, 22), bg)
                painter.setPen(QPen(QColor("#E2E8F0"), 0.5))
                painter.drawLine(0, int(y + 22), int(w), int(y + 22))
                painter.setPen(QColor("#1E293B"))
                painter.setFont(QFont("Segoe UI", 7.5))
                for ci, hdr in enumerate(headers):
                    val = str(rec.get(hdr, ""))
                    if len(val) > 26:
                        val = val[:23] + "..."
                    painter.drawText(QRectF(ci * col_w + 4, y + 3, col_w - 8, 16), Qt.AlignLeft, val)
                y += 22
            y += 14

        # Embedded Charts
        for c_title, png_bytes in chart_pngs or []:
            img = QImage.fromData(png_bytes, "PNG")
            if img.isNull():
                continue
            target_h = 260.0
            if y > h - (target_h + 40):
                new_page()
            painter.setPen(QColor("#0F172A"))
            painter.setFont(QFont("Segoe UI", 10, QFont.Bold))
            painter.drawText(QRectF(0, y, w, 22), Qt.AlignLeft, c_title)
            y += 24
            scaled_w = min(w, w * 0.92)
            painter.drawImage(QRectF(0, y, scaled_w, target_h), img)
            y += target_h + 16

        # Evidence Snapshots
        valid_snaps = [(lbl, sp) for (lbl, sp) in (snapshot_paths or []) if sp and Path(sp).is_file()]
        if valid_snaps:
            if y > h - 180:
                new_page()
            painter.setPen(QColor("#0F172A"))
            painter.setFont(QFont("Segoe UI", 11, QFont.Bold))
            painter.drawText(QRectF(0, y, w, 24), Qt.AlignLeft, "Evidence Snapshots")
            y += 28
            for s_lbl, sp in valid_snaps[:12]:
                img = QImage(sp)
                if img.isNull():
                    continue
                if y > h - 150:
                    new_page()
                painter.drawImage(QRectF(0, y, 160, 110), img)
                painter.setPen(QColor("#334155"))
                painter.setFont(QFont("Segoe UI", 8.5))
                painter.drawText(QRectF(172, y + 10, w - 180, 90), Qt.AlignLeft | Qt.TextWordWrap, f"{s_lbl}\n{Path(sp).name}")
                y += 120

        painter.end()
        return target_path.read_bytes()
    finally:
        if tmp_file is not None:
            try:
                target_path.unlink(missing_ok=True)
            except Exception:
                pass
