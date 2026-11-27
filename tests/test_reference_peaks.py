"""Per-user reference storage and migration from a read-only installation."""

from pathlib import Path
from unittest.mock import patch

import pytest

from xrd_workbench.services import reference_peaks as storage


def test_legacy_entries_are_read_without_writing_the_installation(tmp_path):
    legacy = tmp_path / 'installation' / 'pivo.json'
    user = tmp_path / 'user' / 'XRD Combine' / 'pivo.json'
    storage.write_reference_peaks(legacy, {'Кремний (111)': 28.442})
    previous = legacy.read_bytes()
    with patch.object(storage.tempfile, 'NamedTemporaryFile', side_effect=AssertionError('read must not write')):
        entries = storage.read_reference_peaks(user, fallback_path=legacy)
    assert entries == {'Кремний (111)': 28.442}
    assert not user.exists()
    entries['New'] = 35.15
    storage.write_reference_peaks(user, entries)
    assert storage.read_reference_peaks(user, fallback_path=legacy) == entries
    assert legacy.read_bytes() == previous
    # Subsequent changes to the installation must not replace user edits.
    storage.write_reference_peaks(legacy, {'Different bundled entries': 40})
    assert storage.read_reference_peaks(user, fallback_path=legacy) == entries


@pytest.mark.parametrize('contents', ['{}', '{broken', '[]', '{"bad": "NaN"}'])
def test_existing_user_database_never_resurrects_fallback_entries(tmp_path, contents):
    legacy, user = tmp_path / 'legacy.json', tmp_path / 'user.json'
    storage.write_reference_peaks(legacy, {'Si': 28.44})
    user.write_text(contents, encoding='utf-8')
    assert storage.read_reference_peaks(user, fallback_path=legacy) == {}
    assert user.read_text(encoding='utf-8') == contents


def test_failed_first_save_keeps_legacy_entries_available(tmp_path):
    legacy, user = tmp_path / 'legacy.json', tmp_path / 'user' / 'pivo.json'
    storage.write_reference_peaks(legacy, {'Si': 28.44})
    previous = legacy.read_bytes()
    with patch.object(storage.os, 'replace', side_effect=PermissionError('read only')):
        with pytest.raises(PermissionError):
            storage.write_reference_peaks(user, {'New': 40})
    assert not user.exists()
    assert not list(user.parent.glob('*.tmp'))
    assert legacy.read_bytes() == previous
    assert storage.read_reference_peaks(user, fallback_path=legacy) == {'Si': 28.44}


def test_frozen_lookup_prefers_adjacent_legacy_database_then_bundle(tmp_path, monkeypatch):
    installation, resources = tmp_path / 'installation', tmp_path / 'resources'
    installation.mkdir()
    resources.mkdir()
    monkeypatch.setattr(storage.sys, 'frozen', True, raising=False)
    monkeypatch.setattr(storage.sys, 'executable', str(installation / 'XRD Combine.exe'))
    monkeypatch.setattr(storage.sys, '_MEIPASS', str(resources), raising=False)
    bundled = resources / 'pivo.json'
    storage.write_reference_peaks(bundled, {'Bundled': 28})
    assert storage.reference_peak_path() == bundled
    adjacent = installation / 'pivo.json'
    storage.write_reference_peaks(adjacent, {'User-edited portable list': 35})
    assert storage.reference_peak_path() == adjacent


@pytest.fixture
def reference_editor(tmp_path, monkeypatch):
    from qt_test_support import PYSIDE_AVAILABLE
    if not PYSIDE_AVAILABLE:
        pytest.skip('PySide6 QtWidgets runtime is unavailable')
    from PySide6.QtWidgets import QApplication
    from xrd_workbench.ui_qt import reference_peaks as editor
    application = QApplication.instance() or QApplication([])
    root = tmp_path / 'user-data'
    legacy = tmp_path / 'installation' / 'pivo.json'
    storage.write_reference_peaks(legacy, {'Si': 28.44})
    monkeypatch.setattr(editor.QStandardPaths, 'writableLocation', lambda _kind: str(root))
    monkeypatch.setattr(editor, 'legacy_reference_peak_path', lambda: legacy)
    yield editor, root / 'XRD Combine' / 'pivo.json', legacy
    application.processEvents()


def test_editor_saves_to_user_storage_and_reopens_it(reference_editor):
    editor, user, legacy = reference_editor
    previous = legacy.read_bytes()
    dialog = editor.ReferencePeaksDialog()
    assert dialog.path == user
    assert dialog.table.topLevelItem(0).text(0) == 'Si'
    dialog.table.topLevelItem(0).setText(0, 'User Si')
    dialog.save_and_close()
    assert dialog.result() == dialog.DialogCode.Accepted
    assert storage.read_reference_peaks(user) == {'User Si': 28.44}
    assert legacy.read_bytes() == previous
    dialog.deleteLater()
    reopened = editor.ReferencePeaksDialog()
    assert reopened.table.topLevelItem(0).text(0) == 'User Si'
    reopened.table.clear()
    reopened.save_and_close()
    reopened.deleteLater()
    empty = editor.ReferencePeaksDialog()
    assert empty.table.topLevelItemCount() == 0
    empty.close()
    empty.deleteLater()


def test_editor_failed_save_keeps_edits_and_reports_error(reference_editor):
    editor, user, legacy = reference_editor
    dialog = editor.ReferencePeaksDialog()
    dialog.table.topLevelItem(0).setText(0, 'Unsaved edit')
    with patch.object(storage.os, 'replace', side_effect=PermissionError('disk unavailable')), \
            patch.object(editor.QMessageBox, 'critical') as warning:
        dialog.save_and_close()
    warning.assert_called_once()
    assert dialog.result() != dialog.DialogCode.Accepted
    assert dialog.table.topLevelItem(0).text(0) == 'Unsaved edit'
    assert not user.exists()
    assert storage.read_reference_peaks(legacy) == {'Si': 28.44}
    dialog.close()
    dialog.deleteLater()


def test_viewer_and_editor_use_the_same_user_destination(reference_editor):
    editor, user, _legacy = reference_editor
    from xrd_workbench.ui_qt.viewer_page import _reference_peak_path
    assert _reference_peak_path() == editor.reference_peak_path() == user


def test_editor_requires_adding_or_clearing_input_before_saving(reference_editor):
    editor, user, _legacy = reference_editor
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    dialog = editor.ReferencePeaksDialog()
    dialog.show()
    save = dialog.buttons.button(editor.QDialogButtonBox.StandardButton.Save)
    assert save.isEnabled()
    for field, value in ((dialog.name_edit, 'Unwanted peak'), (dialog.value_edit, '30')):
        field.setText(value)
        assert not save.isEnabled()
        assert dialog.draft_note.isVisible()
        QTest.keyClick(field, Qt.Key.Key_Return)
        dialog.save_and_close()
        assert not user.exists()
        assert dialog.table.topLevelItemCount() == 1
        dialog.clear_button.click()
        assert save.isEnabled()
    dialog.name_edit.setText('Кремний')
    dialog.value_edit.setText('28.442')
    assert not save.isEnabled()
    dialog.add_button.click()
    assert save.isEnabled()
    save.click()
    assert storage.read_reference_peaks(user) == {'Si': 28.44, 'Кремний': 28.442}
