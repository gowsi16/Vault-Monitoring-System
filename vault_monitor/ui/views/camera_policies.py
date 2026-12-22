"""Camera assignments and role-specific policy editor."""
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout,
    QLabel, QLineEdit, QMessageBox, QPushButton, QVBoxLayout,
)

from vault_monitor.events.camera_rules import CameraRule


def combo(items):
    box = QComboBox()
    box.addItems(items)
    return box


def model_assignments(system, parent):
    dialog = QDialog(parent)
    dialog.setWindowTitle("Camera model assignments")
    form = QFormLayout(dialog)
    form.addRow(QLabel("Managed uses the active model bundle when loaded. Original uses the built-in detector."))
    for cid, worker in list(system.workers.items()):
        box = combo(["Managed", "Original", "Disabled"])
        box.setCurrentText(worker.assignment)
        box.currentTextChanged.connect(lambda model, camera=cid: system.assign_model(camera, model))
        form.addRow(f"Camera {cid} · {worker.detection_status}", box)
    dialog.exec()


class PolicyDialog(QDialog):
    def __init__(self, system, tamper, parent):
        super().__init__(parent)
        self.system = system
        self.tamper = tamper
        self.setWindowTitle("Tampering Rules" if tamper else "Suspicious Activity Rules")
        root = QVBoxLayout(self)
        self.selector = QComboBox()
        root.addWidget(self.selector)
        form = QFormLayout()
        root.addLayout(form)
        self.fields = {}
        for key, label, choices in [
            ("name", "Name", None), ("description", "Description", None),
            ("camera", "Camera ID", [str(c) for c in system.workers]),
            ("role", "Required role", ["VAULT_ROOM", "OUTSIDE_ROOM"]),
            ("roi", "Region", ["Frame", "Doorway", "Inside", "Outside"]),
            ("condition", "Condition", ["Darkness", "Overexposure", "Blur"] if tamper
             else ["Crowding", "Restricted presence"]),
            ("threshold", "Intensity / blur baseline" if tamper else "Minimum people", None),
            ("confidence", "Minimum confidence (0–1)", None),
            ("seconds", "Continuous seconds", None),
            ("repetitions", "Consecutive frames", None),
            ("cooldown", "Cooldown seconds", None),
            ("severity", "Severity", ["INFO", "WARNING", "CRITICAL", "UNCERTAIN"]),
            ("snapshot", "Capture evidence", bool), ("enabled", "Enabled", bool),
        ]:
            widget = QCheckBox() if choices is bool else combo(choices) if choices else QLineEdit()
            self.fields[key] = widget
            form.addRow(label, widget)
        root.addWidget(QLabel(
            "Darkness ≤ intensity, exposure ≥ intensity (0–255). Confidence is the affected pixel fraction.\n"
            "Blur confidence is the fractional decrease from the baseline Laplacian variance."
            if tamper else "Confidence filters people before counting. The region uses each person's foot position."))
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Close)
        buttons.accepted.connect(self.save)
        buttons.rejected.connect(self.reject)
        self.remove = buttons.addButton("Delete", QDialogButtonBox.DestructiveRole)
        self.remove.clicked.connect(lambda: self.save(delete=True))
        root.addWidget(buttons)
        self.selector.currentIndexChanged.connect(self.load)
        self.reload()

    def reload(self):
        self.selector.clear()
        self.selector.addItem("Add rule")
        for rule in self.system.policies.rules:
            if rule.tamper == self.tamper:
                self.selector.addItem(f"Camera {rule.camera} · {rule.name}", rule)

    def load(self):
        rule = self.selector.currentData()
        self.remove.setEnabled(rule is not None)
        if not rule:
            rule = CameraRule(name="New rule", camera=1, role="VAULT_ROOM",
                              condition="Darkness" if self.tamper else "Crowding",
                              threshold=25 if self.tamper else 2)
        for key, value in rule.model_dump(mode="json").items():
            field = self.fields.get(key)
            if isinstance(field, QCheckBox):
                field.setChecked(value)
            elif isinstance(field, QComboBox):
                if field.findText(str(value)) < 0:
                    field.addItem(str(value))
                field.setCurrentText(str(value))
            elif field:
                field.setText(str(value))

    def save(self, delete=False):
        old = self.selector.currentData()
        rules = [r for r in self.system.policies.rules if not old or r.id != old.id]
        try:
            if not delete:
                values = {key: w.isChecked() if isinstance(w, QCheckBox) else
                          w.currentText() if isinstance(w, QComboBox) else w.text().strip()
                          for key, w in self.fields.items()}
                if old:
                    values["id"] = old.id
                rules.append(CameraRule(**values))
            self.system.policies.save(rules)
        except Exception as exc:
            QMessageBox.warning(self, "Cannot save rule", str(exc))
            return
        self.reload()


def policy_buttons(system, parent):
    row = QHBoxLayout()
    for tamper, label in ((True, "Tampering Rules"), (False, "Suspicious Activity Rules")):
        button = QPushButton(label)
        button.clicked.connect(lambda checked=False, t=tamper: PolicyDialog(system, t, parent).exec())
        row.addWidget(button)
    return row
