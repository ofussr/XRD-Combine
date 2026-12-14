"""Measure calculated-pole frame preparation, excluding screen presentation."""
from pathlib import Path
import os
import sys
import time

import numpy as np


def main():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from PySide6.QtWidgets import QApplication
    from xrd_workbench.cell_phase import create_cell_phase_document
    from xrd_workbench.space_groups import SETTINGS
    from xrd_workbench.ui_qt.calculated_pole import CalculatedPolePage

    app = QApplication.instance() or QApplication([])
    page = CalculatedPolePage()
    page.resize(1180, 820)
    page.show()
    cell = (4., 4., 4., 90., 90., 90.)
    page.load_document(create_cell_phase_document("cubic", SETTINGS[0], cell))
    page.show_structure_var.set(False)
    print("phases labels reflections_per_phase median_ms p95_ms")
    for count in (1, 2):
        if count == 2:
            page.load_overlay_document(create_cell_phase_document("overlay", SETTINGS[0], cell))
            page.joint_rotation_var.set(True)
            page.joint_rotation_changed()
        for labels in (False, True):
            page.labels_var.set(labels)
            page.redraw()
            app.processEvents()
            page._pyqtgraph_drag_started(.1, .2)
            elapsed = []
            for i in range(33):
                start = time.perf_counter()
                page._pyqtgraph_drag_moved(.1 + i * .012, .2 - i * .005)
                # Execute one synchronous frame in place of the timer tick.
                page._frames.cancel()
                page.redraw(preview=True)
                elapsed.append((time.perf_counter() - start) * 1000)
            page._pyqtgraph_drag_finished(.49, .04)
            median, p95 = np.percentile(elapsed[3:], [50, 95])
            print(count, labels, len(page.reflections), f"{median:.2f}", f"{p95:.2f}")
    page.close()


if __name__ == "__main__":
    main()
