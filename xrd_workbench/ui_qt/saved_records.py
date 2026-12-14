"""Read-only views for session records preserved by older clients."""
from html import escape

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QDialog, QLabel, QVBoxLayout, QWidget
import pyqtgraph as pg

from ..io.session_records import display_curves
from ..localization import tr


class PreservedTab(QWidget):
    title_key = 'session.preserved_tab'

    def __init__(self, record):
        super().__init__()
        self.record = record
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        self.message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        QVBoxLayout(self).addWidget(self.message)
        self.retranslate()

    def retranslate(self):
        self.message.setText(tr('session.preserved_info', kind=self.record['kind']) +
                             '\n' + '  ·  '.join(ref['role'] + ' — ' + ref['uid']
                                             for ref in self.record.get('references', ())))

    def refresh_documents(self):
        pass


def saved_records(project):
    yield from project.session.retained.values()
    for record in [project.session.fields, *project.session.document_fields.values()]:
        yield from record.get('results', ())
    for instance in project.instances.values():
        for record in (instance.session_fields, instance.file_fields, instance.opaque or {}):
            yield from record.get('results', ())


class SavedRecordsDialog(QDialog):
    def __init__(self, project, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr('session.saved_records'))
        self.resize(720, 440)
        layout = QVBoxLayout(self)
        self.choice = QComboBox()
        self.description = QLabel()
        self.description.setTextFormat(Qt.TextFormat.PlainText)
        self.description.setWordWrap(True)
        self.plot = pg.PlotWidget(background=None)
        layout.addWidget(self.choice)
        layout.addWidget(self.description)
        layout.addWidget(self.plot, 1)
        self.records = list(saved_records(project))
        for record in self.records:
            self.choice.addItem(f"{record['kind']} — {record.get('name') or record.get('id') or record['uid']}")
        self.choice.currentIndexChanged.connect(self._display)
        self._display(self.choice.currentIndex())

    def _display(self, index):
        self.plot.clear()
        if index < 0:
            self.plot.hide()
            return
        record = self.records[index]
        self.description.setText(tr('session.preserved_info', kind=record['kind']))
        curves = list(display_curves(record))
        self.plot.setVisible(bool(curves))
        if not curves:
            return
        first = curves[0]
        self.plot.setLabel('bottom', escape(first['axis']), units=escape(first['x_unit']))
        self.plot.setLabel('left', '', units=escape(first['y_unit']))
        self.plot.getPlotItem().addLegend()
        for i, curve in enumerate(curves):
            if all(first[key] == curve[key] for key in ('axis', 'x_unit', 'y_unit')):
                name = str(curve.get('name') or i + 1)
                self.plot.plot(curve['x'], curve['y'], pen=pg.intColor(i), name=escape(name))
        self.plot.autoRange()
