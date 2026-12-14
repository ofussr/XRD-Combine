"""Embed the shared Qt structure viewer beside a calculated pole figure."""

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QSplitter

from ..localization import tr
from .structure_viewer import StructureViewerPage


class PolePlotSplitter(QSplitter):
    """Keep both plots readable when the available width is small."""

    def resizeEvent(self, event):
        super().resizeEvent(event)
        orientation = Qt.Orientation.Horizontal if self.width() >= 600 else Qt.Orientation.Vertical
        if self.orientation() != orientation:
            self.setOrientation(orientation)
            self.setSizes([500, 500])


class PoleStructureView(StructureViewerPage):
    """Reuse the viewer's geometry, painter, camera and display controls."""

    def __init__(self, parent=None, *, on_orientation_changed, on_rotation_finished,
                 scene_preparer=None, state=None):
        self._requested_orientation = np.eye(3)
        super().__init__(parent, scene_preparer=scene_preparer, state=state, export_images=False)
        # The pole page supplies the document and orientation controls. Its
        # Display section hosts this viewer's existing atom/polyhedron controls.
        self.controls_scroll.hide()
        self.canvas.setMinimumSize(240, 240)
        self.canvas.orientation_changed.disconnect(self.orientation_from_canvas)
        self.canvas.interaction_finished.disconnect(self.finish_mouse_rotation)
        self.canvas.orientation_changed.connect(on_orientation_changed)
        self.canvas.interaction_finished.connect(on_rotation_finished)
        # The compact pole preview intentionally contains no polyhedra.
        self.polyhedra_check.setChecked(False)
        self.polyhedra_section.hide()

    def sync_document(self, document, orientation):
        self._requested_orientation = np.array(orientation, dtype=float, copy=True)
        if document is None:
            if self.document is not None:
                self.clear_document()
            return
        if self.document is not document:
            self.load_document(document)
        self.canvas.set_orientation(orientation)

    def _scene_loaded(self):
        # A background result must preserve rotations made while it was pending.
        self.canvas.set_orientation(self._requested_orientation)

    def retranslate(self):
        super().retranslate()
        self.display_section.set_title(tr("qt.structure_display"))
