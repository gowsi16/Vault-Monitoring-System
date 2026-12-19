"""Shared CSV, Excel (SpreadsheetML), and JSON export helpers for reports."""

from __future__ import annotations

import csv
import io
from html import escape
from typing import Any


def records_to_csv_bytes(records: list[dict[str, Any]]) -> bytes:
    buf = io.StringIO()
    if records:
        writer = csv.DictWriter(buf, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    else:
        buf.write("no_records\n")
    # UTF-8 with BOM opens cleanly in Microsoft Excel on Windows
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
        f'<Worksheet ss:Name="{escape(sheet_name[:31])}"><Table>',
    ]
    # Header row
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
