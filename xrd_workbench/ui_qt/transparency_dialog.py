"""Shared transparency controls for Debug and the structure canvas."""

from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QLabel, QVBoxLayout, QWidget,
)

from ..localization import tr


class TransparencyControls(QWidget):
    def __init__(self, when_rotate: bool, always: bool, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.oit_rotate_check = QCheckBox(tr("qt.debug_oit_rotate"))
        self.oit_rotate_check.setChecked(when_rotate)
        self.oit_always_check = QCheckBox(tr("qt.debug_oit_always"))
        self.oit_always_check.setChecked(always)
        note = QLabel(tr("qt.debug_oit_note"))
        note.setWordWrap(True)
        layout.addWidget(self.oit_rotate_check)
        layout.addWidget(self.oit_always_check)
        layout.addWidget(note)

    def selected_render_policy(self) -> dict[str, bool]:
        return {"when_rotate": self.oit_rotate_check.isChecked(),
                "always": self.oit_always_check.isChecked()}


class TransparencyDialog(QDialog):
    def __init__(self, when_rotate: bool, always: bool, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("qt.debug_transparency"))
        self.setMinimumWidth(340)
        root = QVBoxLayout(self)
        self.controls = TransparencyControls(when_rotate, always, self)
        root.addWidget(self.controls)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                   QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(tr("text.ok"))
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(tr("text.cancel"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
