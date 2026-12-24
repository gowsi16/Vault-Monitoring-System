"""Enable built-in tamper checks for the two deployment cameras."""
import json
import os
import sqlite3
from pathlib import Path

if __name__ == "__main__":
    path = Path(os.environ.get("VAULT_DB_PATH", str(Path(__file__).resolve().parents[1] / "data/vault_monitor.db")))
    if not path.is_file():
        raise SystemExit("Configured database does not exist")
    with sqlite3.connect(path) as db:
        row = db.execute("SELECT value_json FROM application_settings WHERE key=?", ("pipeline_stages",)).fetchone()
        stages = json.loads(row[0]) if row else {}
        stages.setdefault("camera_tampering", {})["enabled"] = True
        for key, value in {"pipeline_stages": stages, "camera_rule_mode_1": "Default", "camera_rule_mode_2": "Default"}.items():
            db.execute("INSERT INTO application_settings(key,value_json,updated_at) VALUES(?,?,CURRENT_TIMESTAMP) ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json,updated_at=CURRENT_TIMESTAMP", (key, json.dumps(value)))
    print("Saved: tampering enabled; Cameras 1 and 2 use Default rules. Restart the application to apply.")
