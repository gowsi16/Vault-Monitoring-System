from PySide6.QtWidgets import QFormLayout,QCheckBox,QDoubleSpinBox,QSpinBox,QPushButton,QVBoxLayout,QLabel,QWidget

class RulesView(QWidget):
    def __init__(self, coordinator):
        super().__init__(); self.engine=coordinator.rule_engine
        root=QVBoxLayout(self); root.addWidget(QLabel("Security Rules"))
        form=QFormLayout(); self.crowd=QSpinBox(); self.crowd.setRange(1,100)
        self.duration=QDoubleSpinBox(); self.duration.setRange(1,86400)
        self.maximum=QSpinBox(); self.maximum.setRange(0,10000)
        self.dwell=QDoubleSpinBox(); self.dwell.setRange(1,86400)
        self.unknown_exit=QCheckBox("Alert on unknown exits"); self.camera_offline=QCheckBox("Alert when a camera is offline")
        for label,widget in (("Crowd threshold",self.crowd),("Crowd duration (s)",self.duration),
            ("Maximum occupancy (0 disables)",self.maximum),("Excessive dwell (s)",self.dwell)):
            form.addRow(label,widget)
        form.addRow("",self.unknown_exit); form.addRow("",self.camera_offline); root.addLayout(form)
        save=QPushButton("Save Rules"); save.clicked.connect(self.save); root.addWidget(save); root.addStretch(); self.load()
    def load(self):
        s=self.engine.settings; self.crowd.setValue(s.crowd_threshold); self.duration.setValue(s.crowd_duration_seconds)
        self.maximum.setValue(s.maximum_occupancy); self.dwell.setValue(s.excessive_dwell_seconds)
        self.unknown_exit.setChecked(s.unknown_exit_enabled); self.camera_offline.setChecked(s.camera_offline_enabled)
    def save(self):
        self.engine.save({"crowd_threshold":self.crowd.value(),"crowd_duration_seconds":self.duration.value(),
            "maximum_occupancy":self.maximum.value(),"excessive_dwell_seconds":self.dwell.value(),
            "unknown_exit_enabled":self.unknown_exit.isChecked(),"camera_offline_enabled":self.camera_offline.isChecked()})
