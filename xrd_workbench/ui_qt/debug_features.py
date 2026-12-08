"""Remember diagnostic feature and application rendering preferences."""

from PySide6.QtCore import QObject, QSettings, Signal

from ..services.timings import TimingRecorder

WBOIT_ROTATE_KEY = "debug/weighted_blended_oit_when_rotate"
WBOIT_ALWAYS_KEY = "debug/weighted_blended_oit"


class DebugFeatures(QObject):
    render_policy_changed = Signal()

    def __init__(self, settings=None, parent=None):
        super().__init__(parent)
        self.timings = TimingRecorder()
        self.settings = settings if settings is not None else QSettings("XRD Combine", "XRD Combine")
        # Indexing is always available since 3.0.3rc1; a value saved under the
        # former "debug/indexation_enabled" key is no longer read.
        self.weighted_blended_oit_when_rotate = self._saved_bool(WBOIT_ROTATE_KEY, False)
        self.weighted_blended_oit = self._saved_bool(WBOIT_ALWAYS_KEY, False)

    def _saved_bool(self, key, default):
        value = self.settings.value(key, default)
        return value is True or str(value).lower() == "true"

    def set_render_policy(self, *, when_rotate: bool, always: bool):
        values = bool(when_rotate), bool(always)
        self.settings.setValue(WBOIT_ROTATE_KEY, values[0])
        self.settings.setValue(WBOIT_ALWAYS_KEY, values[1])
        self.settings.sync()
        if self.settings.status() != QSettings.Status.NoError:
            raise OSError("Could not save the 3D rendering settings.")
        previous = self.weighted_blended_oit_when_rotate, self.weighted_blended_oit
        self.weighted_blended_oit_when_rotate, self.weighted_blended_oit = values
        if values != previous:
            self.render_policy_changed.emit()
