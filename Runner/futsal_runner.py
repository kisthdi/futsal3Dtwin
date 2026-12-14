"""Futsal 3D Reconstruction runner: a small desktop window over Runner/pipeline.py.

Pick a match and a quarter, add any missing input files, tick the stages and press Run. Each stage shows its status
and a progress bar; the log of the running stage streams below and is saved to Reconstruction/runs/<M>_<Q>/.
Finished stages are skipped unless "Re-run finished stages" is ticked.

Run:  python3 Runner/futsal_runner.py      (needs PyQt5, which the Anaconda base has)
"""
import os, re, sys, time, subprocess
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P

HEAVY = {'hmr2', 'gvhmr', 'unreal'}
GENERIC = re.compile(r'(?<![\w.])(\d+)\s*/\s*(\d+)(?![\w.])')
COL = dict(run=0, group=1, stage=2, where=3, status=4, progress=5)
COLORS = {'done': '#1D7A5F', 'to do': '#5B6472', 'running': '#1E5AA8', 'failed': '#C8341E', 'blocked': '#C9772A', 'stopped': '#C9772A'}


class Runner(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Futsal 3D Reconstruction')
        self.resize(1180, 980)
        self.proc, self.queue, self.cur, self.t0, self.logf = None, [], None, 0, None
        w = QtWidgets.QWidget(); self.setCentralWidget(w); v = QtWidgets.QVBoxLayout(w)

        # ---- match / quarter ----
        top = QtWidgets.QHBoxLayout(); v.addLayout(top)
        top.addWidget(QtWidgets.QLabel('<b>Match</b>'))
        self.match = QtWidgets.QComboBox(); self.match.setMinimumWidth(140); top.addWidget(self.match)
        b = QtWidgets.QPushButton('New match…'); b.clicked.connect(self.new_match); top.addWidget(b)
        top.addSpacing(20); top.addWidget(QtWidgets.QLabel('<b>Quarter</b>'))
        self.quarter = QtWidgets.QComboBox(); self.quarter.setMinimumWidth(80); top.addWidget(self.quarter)
        b = QtWidgets.QPushButton('Refresh'); b.clicked.connect(self.refresh); top.addWidget(b)
        b = QtWidgets.QPushButton('Check setup…'); b.clicked.connect(self.check_setup); top.addWidget(b)
        top.addStretch(1)
        self.gpu = QtWidgets.QLabel(); self.gpu.setStyleSheet('color:#5B6472'); top.addWidget(self.gpu)

        # ---- inputs ----
        box = QtWidgets.QGroupBox('Inputs for this match'); v.addWidget(box)
        self.inputs = QtWidgets.QGridLayout(box); self.inputs.setColumnStretch(2, 1)

        # ---- stages ----
        box = QtWidgets.QGroupBox('Stages'); v.addWidget(box, 6); sv = QtWidgets.QVBoxLayout(box)
        self.table = QtWidgets.QTableWidget(len(P.STAGES), len(COL))
        self.table.setHorizontalHeaderLabels(['Run', 'Part', 'Stage', 'Runs on', 'Status', 'Progress'])
        self.table.verticalHeader().setVisible(False); self.table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        h = self.table.horizontalHeader()
        for c, mode in enumerate([0, 0, 1, 0, 0, 2]):
            h.setSectionResizeMode(c, [QtWidgets.QHeaderView.ResizeToContents, QtWidgets.QHeaderView.Stretch, QtWidgets.QHeaderView.Fixed][mode])
        self.table.setColumnWidth(COL['progress'], 230)
        self.bars = []
        for r, s in enumerate(P.STAGES):
            chk = QtWidgets.QTableWidgetItem(); chk.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled); chk.setCheckState(Qt.Unchecked)
            self.table.setItem(r, COL['run'], chk)
            for k, t in (('group', s['group']), ('stage', s['title']), ('where', s['where']), ('status', '')):
                self.table.setItem(r, COL[k], QtWidgets.QTableWidgetItem(t))
            bar = QtWidgets.QProgressBar(); bar.setRange(0, 100); bar.setValue(0); bar.setTextVisible(True); bar.setFormat('')
            self.table.setCellWidget(r, COL['progress'], bar); self.bars.append(bar)
        sv.addWidget(self.table)
        row = QtWidgets.QHBoxLayout(); sv.addLayout(row)
        for t, f in (('Tick all to-do', self.tick_todo), ('Tick none', self.tick_none)):
            b = QtWidgets.QPushButton(t); b.clicked.connect(f); row.addWidget(b)
        self.force = QtWidgets.QCheckBox('Re-run finished stages'); row.addWidget(self.force)
        self.note = QtWidgets.QLabel(); self.note.setStyleSheet('color:#C9772A'); sv.insertWidget(1, self.note)
        row.addStretch(1)
        self.run_btn = QtWidgets.QPushButton('▶  Run ticked stages'); self.run_btn.setStyleSheet('font-weight:bold;padding:6px 16px')
        self.run_btn.clicked.connect(self.start); row.addWidget(self.run_btn)
        self.stop_btn = QtWidgets.QPushButton('■  Stop'); self.stop_btn.setEnabled(False); self.stop_btn.clicked.connect(self.stop); row.addWidget(self.stop_btn)

        # ---- overall + log ----
        self.overall = QtWidgets.QProgressBar(); self.overall.setFormat('Idle'); self.overall.setValue(0); v.addWidget(self.overall)
        lrow = QtWidgets.QHBoxLayout(); v.addLayout(lrow)
        lrow.addWidget(QtWidgets.QLabel('<b>Log</b>')); lrow.addStretch(1)
        b = QtWidgets.QPushButton('Open output folder'); b.clicked.connect(self.open_output); lrow.addWidget(b)
        self.log = QtWidgets.QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumBlockCount(5000)
        self.log.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)); self.log.setMinimumHeight(140); v.addWidget(self.log, 2)

        self.match.addItems(P.matches()); self.match.setCurrentText('664481WE')
        self.match.currentTextChanged.connect(self.match_changed); self.quarter.currentTextChanged.connect(self.refresh)
        self.match_changed()
        self.gpu_timer = QtCore.QTimer(self); self.gpu_timer.timeout.connect(self.gpu_status); self.gpu_timer.start(10000); self.gpu_status()
        self.tick = QtCore.QTimer(self); self.tick.timeout.connect(self.update_overall); self.tick.start(1000)

    # ---------------- state ----------------
    M = property(lambda self: self.match.currentText())
    Q = property(lambda self: self.quarter.currentText())

    def match_changed(self):
        self.quarter.blockSignals(True); self.quarter.clear(); self.quarter.addItems(P.quarters(self.M)); self.quarter.blockSignals(False)
        self.refresh()

    def refresh(self):
        # inputs
        while self.inputs.count():
            it = self.inputs.takeAt(0); it.widget() and it.widget().deleteLater()
        for r, (key, title, ok, detail, can_add) in enumerate(P.inputs(self.M)):
            icon = QtWidgets.QLabel('✓' if ok else '✗'); icon.setStyleSheet(f"color:{'#1D7A5F' if ok else '#C8341E'};font-weight:bold")
            self.inputs.addWidget(icon, r, 0); self.inputs.addWidget(QtWidgets.QLabel(title), r, 1)
            d = QtWidgets.QLabel(detail.replace(P.PROJ + '/', '')); d.setStyleSheet('color:#5B6472'); d.setToolTip(detail)
            self.inputs.addWidget(d, r, 2)
            if can_add:
                b = QtWidgets.QPushButton('Change…' if ok else 'Add file…'); b.clicked.connect(lambda _, k=key: self.add_input(k)); self.inputs.addWidget(b, r, 3)
            elif not ok:
                n = QtWidgets.QLabel('from the data partner'); n.setStyleSheet('color:#C9772A'); self.inputs.addWidget(n, r, 3)
        # stages
        if self.proc: return
        notes = sorted({P.check(self.M, self.Q, x['id']) for x in P.STAGES} - {''}) if self.Q else []
        self.note.setText('Blocked: ' + ' · '.join(notes) if notes else ''); self.note.setVisible(bool(notes))
        for r, s in enumerate(P.STAGES):
            if not self.Q: self.set_status(r, 'to do'); continue
            done = P.is_done(self.M, self.Q, s['id']); why = P.check(self.M, self.Q, s['id'])
            self.set_status(r, 'done' if done else ('blocked' if why else 'to do'), why)
            self.bars[r].setRange(0, 100); self.bars[r].setValue(100 if done else 0); self.bars[r].setFormat('')
            self.paint(r, 'done' if done else 'to do')

    def paint(self, r, st):
        c = {'done': '#1D7A5F', 'running': '#1E5AA8', 'failed': '#C8341E'}.get(st, '#1E5AA8')
        self.bars[r].setStyleSheet(f'QProgressBar{{border:1px solid #c9ced6;border-radius:3px;text-align:center;height:14px}}'
                                   f'QProgressBar::chunk{{background:{c}}}')

    def set_status(self, r, st, tip=''):
        it = self.table.item(r, COL['status']); it.setText(st + (' ⓘ' if tip and st in ('blocked', 'failed') else ''))
        it.setForeground(QtGui.QColor(COLORS.get(st.split(':')[0], '#0B2447'))); it.setToolTip(tip); self.paint(r, st)

    def tick_todo(self):
        for r in range(len(P.STAGES)):
            st = self.table.item(r, COL['status']).text()
            self.table.item(r, COL['run']).setCheckState(Qt.Checked if st.startswith(('to do', 'failed', 'stopped')) else Qt.Unchecked)

    def tick_none(self):
        for r in range(len(P.STAGES)): self.table.item(r, COL['run']).setCheckState(Qt.Unchecked)

    # ---------------- inputs ----------------
    def new_match(self):
        m, ok = QtWidgets.QInputDialog.getText(self, 'New match', 'Match ID (as in the data files, e.g. 664481WE):')
        m = m.strip()
        if not ok or not m: return
        P.set_override(m, 'added', time.strftime('%Y-%m-%d'))
        if self.match.findText(m) < 0: self.match.addItem(m)
        self.match.setCurrentText(m)
        QtWidgets.QMessageBox.information(self, 'New match', f'Now add the input files for {m}: video, positions zip, labels zip and SAM 3 masks.')

    def add_input(self, key):
        filt = {'video': 'Video (*.mp4 *.mov *.mkv *.avi)', 'masks': 'Zip (*.zip)'}.get(key, 'Zip (*.zip)')
        f, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Choose file', os.path.expanduser('~'), filt)
        if not f: return
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            P.add_input(self.M, key, f, log=self.append)
            self.append(f'added {key}: {f}')
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, 'Could not add file', str(e))
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.match_changed()

    # ---------------- running ----------------
    def start(self):
        if not self.Q: return
        rows = [r for r in range(len(P.STAGES)) if self.table.item(r, COL['run']).checkState() == Qt.Checked]
        if not rows: QtWidgets.QMessageBox.information(self, 'Nothing ticked', 'Tick the stages to run (or press "Tick all to-do").'); return
        heavy = [P.STAGES[r]['title'] for r in rows if P.STAGES[r]['id'] in HEAVY and (self.force.isChecked() or not P.is_done(self.M, self.Q, P.STAGES[r]['id']))]
        if heavy and QtWidgets.QMessageBox.question(self, 'Long stages', 'These stages take hours or use the GPU / Unreal:\n\n• ' + '\n• '.join(heavy)
                                                    + f'\n\n{self.gpu.text()}\n\nStart?') != QtWidgets.QMessageBox.Yes:
            return
        self.queue = rows; self.n_total = len(rows); self.n_done = 0
        self.run_btn.setEnabled(False); self.stop_btn.setEnabled(True); self.match.setEnabled(False); self.quarter.setEnabled(False)
        self.append(f'==== {self.M} {self.Q}: {len(rows)} stage(s)')
        self.next_stage()

    def next_stage(self):
        if not self.queue: return self.finish('All ticked stages finished.')
        r = self.queue.pop(0); s = P.STAGES[r]; self.cur = r
        if P.is_done(self.M, self.Q, s['id']) and not self.force.isChecked():
            self.append(f'== {s["title"]}: already done, skipped'); self.n_done += 1; return self.next_stage()
        why = P.check(self.M, self.Q, s['id'])
        if why: self.set_status(r, 'blocked', why); return self.finish(f'{s["title"]} cannot run: {why}', ok=False)
        try: cmd = s['run'](self.M, self.Q)
        except Exception as e: self.set_status(r, 'failed', str(e)); return self.finish(f'{s["title"]}: {e}', ok=False)
        d = f'{P.REC}/runs/{self.M}_{self.Q}'; os.makedirs(d, exist_ok=True)
        self.logf = open(f'{d}/{P.STAGES.index(s) + 1:02d}_{s["id"]}.log', 'w')
        self.append(f'== {s["title"]}   ({time.strftime("%H:%M:%S")})'); self.set_status(r, 'running'); P.mark(self.M, self.Q, s['id'], True)
        self.bars[r].setRange(0, 0); self.t0 = time.time(); self.prog_re = re.compile(s['progress']) if s.get('progress') else None
        self.proc = QtCore.QProcess(self); self.proc.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        env = QtCore.QProcessEnvironment.systemEnvironment()
        for k, val in cmd['env'].items(): env.insert(k, str(val))
        self.proc.setProcessEnvironment(env); self.proc.setWorkingDirectory(cmd['cwd'])
        self.proc.readyReadStandardOutput.connect(self.read_output); self.proc.finished.connect(self.stage_finished)
        self.proc.start(cmd['argv'][0], cmd['argv'][1:])

    def read_output(self):
        txt = bytes(self.proc.readAllStandardOutput()).decode('utf-8', 'replace')
        if self.logf: self.logf.write(txt); self.logf.flush()
        for line in txt.replace('\r', '\n').splitlines():
            if not line.strip(): continue
            self.append(line)
            m = (self.prog_re or GENERIC).search(line)
            if m:
                a, b = int(m.group(1)), int(m.group(2))
                if b >= (1 if self.prog_re else 50) and 0 <= a <= b:
                    bar = self.bars[self.cur]; bar.setRange(0, 100); bar.setValue(int(100 * a / b)); bar.setFormat(f'{100 * a // b}%')

    def stage_finished(self, code, status):
        self.read_output(); r = self.cur; s = P.STAGES[r]; dt = time.time() - self.t0
        if self.logf: self.logf.close(); self.logf = None
        self.proc = None
        if self.stopping:
            self.set_status(r, 'stopped'); self.bars[r].setRange(0, 100); self.bars[r].setValue(0); return self.finish('Stopped.', ok=False)
        if code == 0 and status == QtCore.QProcess.NormalExit:
            P.mark(self.M, self.Q, s['id'], False)
            self.set_status(r, 'done'); self.bars[r].setRange(0, 100); self.bars[r].setValue(100); self.bars[r].setFormat(f'{dt:.0f} s' if dt < 120 else f'{dt / 60:.0f} min')
            self.append(f'== {s["title"]} done in {dt:.0f} s'); self.n_done += 1; self.next_stage()
        else:
            self.set_status(r, 'failed'); self.bars[r].setRange(0, 100); self.bars[r].setValue(0)
            self.finish(f'{s["title"]} failed (exit {code}). See the log above.', ok=False)

    stopping = False

    def stop(self):
        if self.proc:
            self.stopping = True; self.queue = []
            self.append('== stopping…'); p = self.proc; p.terminate()
            QtCore.QTimer.singleShot(5000, lambda: p.state() != QtCore.QProcess.NotRunning and p.kill())   # only the stopped stage

    def finish(self, msg, ok=True):
        self.stopping = False; self.cur = None; self.queue = []
        self.run_btn.setEnabled(True); self.stop_btn.setEnabled(False); self.match.setEnabled(True); self.quarter.setEnabled(True)
        self.append('==== ' + msg); self.overall.setFormat(msg); self.overall.setValue(100 if ok else self.overall.value())
        self.refresh()
        if not ok: QtWidgets.QMessageBox.warning(self, 'Run stopped', msg)

    def update_overall(self):
        if self.cur is None: return
        s = P.STAGES[self.cur]; el = time.time() - self.t0
        frac = self.bars[self.cur].value() / 100 if self.bars[self.cur].maximum() else 0
        self.overall.setValue(int(100 * (self.n_done + frac) / max(self.n_total, 1)))
        self.overall.setFormat(f'Stage {self.n_done + 1} of {self.n_total}: {s["title"]}   ·   {int(el // 60)}:{int(el % 60):02d}')

    def check_setup(self):
        """Environments, model files, tools and this match's inputs, in a dialog."""
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try: rows = P.check_setup(self.M)
        finally: QtWidgets.QApplication.restoreOverrideCursor()
        d = QtWidgets.QDialog(self); d.setWindowTitle('Setup check'); d.resize(980, 560); lay = QtWidgets.QVBoxLayout(d)
        bad = sum(ok is False for *_, ok, _ in rows)
        lab = QtWidgets.QLabel('Everything needed is in place.' if not bad else f'{bad} item(s) missing: see the red rows.')
        lab.setStyleSheet(f"font-weight:bold;color:{'#1D7A5F' if not bad else '#C8341E'}"); lay.addWidget(lab)
        t = QtWidgets.QTableWidget(len(rows), 4); t.setHorizontalHeaderLabels(['', 'Group', 'Item', 'Detail'])
        t.verticalHeader().setVisible(False); t.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        for r, (g, item, ok, det) in enumerate(rows):
            for c, txt in enumerate(['✓' if ok else ('–' if ok is None else '✗'), g, item, det.replace(P.PROJ + '/', '')]):
                it = QtWidgets.QTableWidgetItem(txt); it.setToolTip(det)
                if c == 0: it.setForeground(QtGui.QColor('#1D7A5F' if ok else ('#5B6472' if ok is None else '#C8341E')))
                t.setItem(r, c, it)
        h = t.horizontalHeader(); h.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents); h.setStretchLastSection(True)
        lay.addWidget(t); bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close); bb.rejected.connect(d.reject); lay.addWidget(bb)
        d.exec_()

    # ---------------- misc ----------------
    def append(self, line):
        self.log.appendPlainText(line); self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())

    def open_output(self):
        d = f'{P.REC}/export/{self.M}_{self.Q}'
        d = d if os.path.isdir(d) else P.REC
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(d))

    def gpu_status(self):
        try:
            o = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu', '--format=csv,noheader,nounits'],
                               capture_output=True, text=True, timeout=5).stdout.split('\n')[0].split(',')
            used, tot, util = (int(x) for x in o)
            self.gpu.setText(f'GPU: {(tot - used) / 1024:.1f} of {tot / 1024:.0f} GB free · {util}% busy')
        except Exception:
            self.gpu.setText('GPU: not found')

    def closeEvent(self, e):
        if self.proc and QtWidgets.QMessageBox.question(self, 'Stage running', 'A stage is still running. Stop it and quit?') != QtWidgets.QMessageBox.Yes:
            return e.ignore()
        if self.proc: self.stopping = True; self.proc.kill(); self.proc.waitForFinished(3000)
        e.accept()


def main():
    app = QtWidgets.QApplication(sys.argv); app.setStyle('Fusion')
    w = Runner(); w.show()
    if '--screenshot' in sys.argv:          # for docs / checks: save the window and quit
        QtCore.QTimer.singleShot(1500, lambda: (w.grab().save(sys.argv[sys.argv.index('--screenshot') + 1]), app.quit()))
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
