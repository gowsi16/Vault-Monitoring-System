"""Desktop controls for the shared model registry."""
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import threading
import yaml
import psutil
from PySide6.QtCore import Qt,QTimer,Signal
from PySide6.QtGui import QImage,QPixmap
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,QPushButton,
    QPlainTextEdit,QTabWidget,QFileDialog,QTableWidget,QTableWidgetItem,QAbstractItemView)
from vault_monitor.model_manager.testing import preview


class ModelView(QWidget):
    done = Signal(str)
    frame = Signal(object,str)

    def __init__(self, manager):
        super().__init__()
        self.manager = manager
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.cancel = threading.Event()
        self.done.connect(self.finish)
        self.frame.connect(self.show_frame)
        self.path = ""
        root = QVBoxLayout(self)
        root.addWidget(QLabel("Model Manager   /   Shared camera pipeline"))
        bar = QHBoxLayout()
        self.version,self.kind = QComboBox(),QComboBox()
        self.kind.addItems(["detector","reid","ByteTrack","Cosine"])
        bar.addWidget(self.version)
        bar.addWidget(self.kind)
        root.addLayout(bar)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs)
        def page(title):
            widget = QWidget()
            self.tabs.addTab(widget,title)
            return QVBoxLayout(widget)
        self.actions = []
        def button(layout,label,fn):
            btn = QPushButton(label)
            btn.clicked.connect(lambda:fn())
            layout.addWidget(btn)
            self.actions.append(btn)
        registry = page("Registry & versions")
        self.table = QTableWidget(4,9)
        self.table.setHorizontalHeaderLabels(["ID / name","Type","Status","Enabled","Provider","Input","Last load UTC","File","Time ms"])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        registry.addWidget(self.table)
        buttons = QHBoxLayout()
        registry.addLayout(buttons)
        for action in ("Validate","Activate","Deactivate","Rollback"):
            button(buttons,action,lambda a=action:self.run_action(a))
        self.detail = QPlainTextEdit(readOnly=True)
        registry.addWidget(self.detail)
        cfg = page("Upload & configuration")
        cfg.addWidget(QLabel("Select detector or reid above to import ONNX. Save as a new version, validate and activate between sessions."))
        self.editor = QPlainTextEdit()
        cfg.addWidget(self.editor)
        button(cfg,"Choose ONNX file",self.upload)
        button(cfg,"Save version",self.save)
        self.stats = QPlainTextEdit(readOnly=True)
        page("Hardware & performance").addWidget(self.stats)
        test = page("Test & compare")
        tools = QHBoxLayout()
        test.addLayout(tools)
        button(tools,"Open image or video",self.media)
        button(tools,"Run selected version",self.test)
        button(tools,"Compare with active",self.compare)
        stop = QPushButton("Stop")
        stop.clicked.connect(self.cancel.set)
        tools.addWidget(stop)
        self.image = QLabel()
        self.image.setAlignment(Qt.AlignCenter)
        test.addWidget(self.image,1)
        self.results = QPlainTextEdit(readOnly=True)
        self.results.setMaximumBlockCount(100)
        self.results.setMaximumHeight(125)
        test.addWidget(self.results)
        self.logs = QPlainTextEdit(readOnly=True)
        page("Model logs").addWidget(self.logs)
        self.message = QLabel()
        self.message.setWordWrap(True)
        root.addWidget(self.message)
        self.version.currentIndexChanged.connect(self.select)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(1000)
        self.reload()

    def reload(self, selected=None):
        self.version.blockSignals(True)
        self.version.clear()
        for r in self.manager.registry.rows():
            self.version.addItem(f"v{r['id']}  "+("Active" if r["active"] else r["status"]),r["id"])
        if selected:
            self.version.setCurrentIndex(max(0,self.version.findData(selected)))
        self.version.blockSignals(False)
        self.select()

    def select(self):
        self.row = self.manager.registry.row(self.version.currentData())
        self.editor.setPlainText(yaml.safe_dump(json.loads(self.row["config"]),sort_keys=False))
        self.refresh()

    def refresh(self):
        row = self.row
        c = json.loads(row["config"])
        active = self.manager.active
        metrics = active.metrics.copy() if active else {}
        lines = [f"CPU {psutil.cpu_percent()}%   RAM {psutil.virtual_memory().percent}%   Process {psutil.Process().memory_info().rss//1048576} MiB",
                 f"Active v{active.version}  {active.cfg.provider}" if active else "Existing pipeline"]
        for cam in (1,2):
            lines.append(f"\nCamera {cam}")
            for (i,name),(stamp,ms,fps) in metrics.items():
                if i==cam:
                    lines.append(f"{name:30} {ms:7.2f} ms   {fps if time.perf_counter()-stamp<3 else 0} FPS")
        if active and active.last_error:
            lines.append("Last inference error: "+active.last_error)
        self.stats.setPlainText("\n".join(lines))
        for i,(name,kind,size,metric) in enumerate([
            ("YOLO11n-Seg","detector",str(c["resolution"]),"detection + segmentation"),
            ("OSNet x0.5","reid",f"{c['width']}x{c['height']}","OSNet"),
            ("ByteTrack","tracker","boxes","tracking"),("Cosine","matching","512D + descriptors","matching")]):
            enabled = bool(row["active"]) and (i not in (1,3) or c["extract"])
            status = ("Active / Loaded" if enabled else "Disabled") if row["active"] else row["status"]
            path = str(self.manager.registry.file(c[kind])) if kind in c and i<2 else "Built in"
            latency = [str(v[1]) for k,v in metrics.items() if k[1]==metric and enabled]
            for j,val in enumerate([f"{kind}-v{row['id']} {name}",kind,status,"Yes" if enabled else "No",
                                    c["provider"] if i<2 else "CPU",size,row["loaded"] or "-",path," / ".join(latency) or "-"]):
                self.table.setItem(i,j,QTableWidgetItem(val))
        self.table.resizeColumnsToContents()
        self.detail.setPlainText(row["detail"])
        if self.tabs.currentIndex()==4:
            self.logs.setPlainText((self.manager.registry.data/"model_manager.log").read_text(errors="replace")[-16000:])

    def submit(self, fn):
        for b in self.actions:
            b.setEnabled(False)
        self.cancel.clear()
        self.message.setText("Working...")
        def job():
            try:
                self.done.emit(str(fn() or "Finished"))
            except Exception as exc:
                self.manager.registry.log.exception("Operation failed")
                self.done.emit("Error "+str(exc))
        self.pool.submit(job)

    def finish(self, text):
        for b in self.actions:
            b.setEnabled(True)
        self.message.setText(("Saved v"+text) if text.isdigit() else text[:300])
        draft = self.editor.toPlainText()
        self.reload(int(text) if text.isdigit() else self.version.currentData())
        if text.startswith("Error"):
            self.editor.setPlainText(draft)

    def run_action(self, action):
        v = self.version.currentData()
        self.submit(lambda:self.manager.action(v,action))

    def save(self):
        text = self.editor.toPlainText()
        self.submit(lambda:self.manager.registry.save(yaml.safe_load(text)))

    def upload(self):
        key = self.kind.currentText()
        if key not in ("detector","reid"):
            self.message.setText("Select detector or reid first")
            return
        path = QFileDialog.getOpenFileName(self,"Select model","","ONNX (*.onnx)")[0]
        if path:
            try:
                values = yaml.safe_load(self.editor.toPlainText())
                values[key] = path
                self.editor.setPlainText(yaml.safe_dump(values,sort_keys=False))
            except Exception as exc:
                self.message.setText(str(exc))

    def media(self):
        self.path = QFileDialog.getOpenFileName(self,"Image or video")[0]
        self.message.setText(self.path)

    def test(self):
        v,k,path = self.version.currentData(), self.kind.currentText(), self.path
        if path:
            self.submit(lambda:preview(self.manager,v,path,k,self.frame.emit,self.cancel.is_set))

    def compare(self):
        active = self.manager.active
        selected = self.version.currentData()
        path,kind = self.path,self.kind.currentText()
        if not path or not active or active.version == selected:
            self.message.setText("Open media and select a different version from the active version.")
            return
        def compare_frames():
            results = []
            for v in (active.version,selected):
                preview(self.manager,v,path,kind,lambda img,text: results.append((img,text)),
                        lambda: self.cancel.is_set() or len(results) > int(v==selected))
            if len(results)==2:
                import numpy as np
                self.frame.emit(np.hstack([x[0] for x in results]),"Left "+results[0][1]+" | Right "+results[1][1])
        self.submit(compare_frames)

    def show_frame(self,frame,text):
        h,w = frame.shape[:2]
        image = QImage(frame.data,w,h,frame.strides[0],QImage.Format_BGR888)
        self.image.setPixmap(QPixmap.fromImage(image).scaled(600,330,Qt.KeepAspectRatio))
        self.results.appendPlainText(text)

    def shutdown(self):
        self.cancel.set()
        self.pool.shutdown(wait=True,cancel_futures=True)

