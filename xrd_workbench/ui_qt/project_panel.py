"""Shared project-object drawer for the PySide6 interface."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QSettings, QSignalBlocker, QTimer, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QCheckBox,
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..cell_phase import create_cell_phase_document
from ..localization import localised, tr
from ..models.cell_phase import CellPhaseDocument
from ..models.project import RIETVELD, CELL_PHASE, CIF, POLE_DATA, RSM_DATA, SCAN, ProjectDocument
from ..space_groups import (BY_HALL_NUMBER, CRYSTAL_SYSTEMS, SETTINGS,
                            cell_parameter_rules, default_indexed_setting,
                            setting_from_user_text)
from ..services.project_files import SUPPORTED_SUFFIXES


class FlexibleDoubleSpinBox(QDoubleSpinBox):
    """A locale-aware spin box accepting both decimal separators."""

    def _normalised_text(self, text: str) -> str:
        separator = self.locale().decimalPoint()
        return text.replace(",", separator).replace(".", separator)

    def validate(self, text: str, position: int):
        state, _normalised, _position = super().validate(
            self._normalised_text(text),
            position,
        )
        return state, text, position

    def valueFromText(self, text: str) -> float:
        return super().valueFromText(self._normalised_text(text))


class CellPhaseDialog(QDialog):
    """Qt editor for an atom-free phase already supported by the core."""

    def __init__(self, parent=None, initial: CellPhaseDocument | None = None, *,
                 initial_cell=None, initial_name: str = "", initial_system: str | None = None,
                 initial_centring: str = "P", initial_setting=None) -> None:
        super().__init__(parent)
        self.result_document: CellPhaseDocument | None = None
        self.setWindowTitle(tr("text.cell_parameter_phase"))
        self.setModal(True)

        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.name_edit = QLineEdit(initial.name if initial else initial_name)
        form.addRow(tr("text.name_2"), self.name_edit)

        defaults = initial.cell if initial else (initial_cell or (5.0, 5.0, 5.0, 90.0, 90.0, 90.0))
        indexed_system = initial_system if initial is None and initial_system in CRYSTAL_SYSTEMS else None
        if initial is not None:
            setting = initial.setting
        elif initial_setting is not None:
            setting = initial_setting
            indexed_system = setting.crystal_system
        elif indexed_system is not None:
            setting = default_indexed_setting(indexed_system, defaults, centring=initial_centring)
            if setting is not None:
                indexed_system = setting.crystal_system
        else:
            setting = BY_HALL_NUMBER[1]

        self.group_combo = QComboBox()
        self.group_combo.setEditable(True)
        self.group_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.group_combo.addItems([setting.label for setting in SETTINGS])
        self.group_combo.setCurrentText(setting.label if setting is not None else "")
        form.addRow(tr("text.space_group"), self.group_combo)

        systems = QWidget()
        systems_layout = QGridLayout(systems)
        systems_layout.setContentsMargins(0, 0, 0, 0)
        names = (
            localised("Triclinic", "Triclinique", "Триклинная"),
            localised("Monoclinic", "Monoclinique", "Моноклинная"),
            localised("Orthorhombic", "Orthorhombique", "Ромбическая"),
            localised("Tetragonal", "Tétragonale", "Тетрагональная"),
            localised("Trigonal", "Trigonale", "Тригональная"),
            localised("Hexagonal", "Hexagonale", "Гексагональная"),
            localised("Cubic", "Cubique", "Кубическая"),
        )
        self.system_checks = {}
        for index, (system, name) in enumerate(zip(CRYSTAL_SYSTEMS, names)):
            check = QCheckBox(name)
            check.toggled.connect(self._filter_groups)
            systems_layout.addWidget(check, index // 4, index % 4)
            self.system_checks[system] = check
        if indexed_system is not None:
            self.system_checks[indexed_system].setChecked(True)
        form.addRow(localised("Filter systems", "Filtrer les systèmes", "Фильтр систем"), systems)
        help_label = QLabel(tr("text.enter_a_number_symbol_or_hall_n"))
        help_label.setWordWrap(True)
        form.addRow("", help_label)
        layout.addLayout(form)

        cell_box = QGroupBox(tr("text.cell"))
        cell_layout = QGridLayout(cell_box)
        self.cell_inputs: list[FlexibleDoubleSpinBox] = []
        for column, (label, value) in enumerate(
            zip(("a, Å", "b, Å", "c, Å", "α, °", "β, °", "γ, °"), defaults)
        ):
            cell_layout.addWidget(QLabel(label), 0, column)
            field = FlexibleDoubleSpinBox()
            field.setDecimals(6)
            field.setKeyboardTracking(False)
            if column < 3:
                field.setRange(0.000001, 1_000_000.0)
            else:
                field.setRange(0.000001, 179.999999)
            field.setValue(float(value))
            self.cell_inputs.append(field)
            cell_layout.addWidget(field, 1, column)
        layout.addWidget(cell_box)

        self._cell_rules = tuple(range(6))
        for field in self.cell_inputs:
            field.valueChanged.connect(self._update_dependent_fields)
        self.group_combo.currentIndexChanged.connect(self._group_changed)
        self.group_combo.activated.connect(self._group_changed)
        self.group_combo.lineEdit().editingFinished.connect(self._group_changed)
        if setting is not None:
            self._apply_setting_constraints(setting)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(tr("text.apply"))
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(tr("text.cancel"))
        layout.addWidget(buttons)

    def _filter_groups(self) -> None:
        selected = {system for system, check in self.system_checks.items() if check.isChecked()}
        text = self.group_combo.currentText()
        with QSignalBlocker(self.group_combo):
            self.group_combo.clear()
            self.group_combo.addItems([item.label for item in SETTINGS
                                      if not selected or item.crystal_system in selected])
            self.group_combo.setCurrentIndex(self.group_combo.findText(text))
            self.group_combo.setEditText(text)

    def _group_changed(self) -> None:
        try:
            setting = setting_from_user_text(self.group_combo.currentText())
        except ValueError:
            return  # A partly typed group remains a local draft until valid.
        self._apply_setting_constraints(setting)

    def _apply_setting_constraints(self, setting) -> None:
        self._cell_rules = cell_parameter_rules(setting)
        for index, (field, rule) in enumerate(zip(self.cell_inputs, self._cell_rules)):
            field.setEnabled(isinstance(rule, int) and rule == index)
        self._update_dependent_fields()

    def _update_dependent_fields(self) -> None:
        for index, (field, rule) in enumerate(zip(self.cell_inputs, self._cell_rules)):
            if isinstance(rule, int) and rule == index:
                continue
            value = self.cell_inputs[rule].value() if isinstance(rule, int) else rule
            with QSignalBlocker(field):
                field.setValue(value)

    def _accept(self) -> None:
        try:
            setting = setting_from_user_text(self.group_combo.currentText())
            for field in self.cell_inputs:
                field.interpretText()
            self._apply_setting_constraints(setting)
            self.result_document = create_cell_phase_document(
                self.name_edit.text(),
                setting,
                tuple(field.value() for field in self.cell_inputs),
            )
        except ValueError as exc:
            QMessageBox.warning(self, tr("qt.invalid_phase"), str(exc))
            return
        self.accept()


class ProjectPanel(QWidget):
    """One document pool whose check marks target the active section."""

    collapse_requested = Signal()
    paths_requested = Signal(object)
    NODE_KEY_ROLE = int(Qt.ItemDataRole.UserRole) + 1
    HEADER_STATE_KEY = "project_data/header_state"

    GROUPS = (
        (SCAN, "text.measurements"),
        (CIF, "text.cif_structures"),
        (CELL_PHASE, "text.cell_parameter_phases"),
        (POLE_DATA, "text.pole_figure_data"),
        (RSM_DATA, "qt.rsm_data"),
    )

    def __init__(
        self,
        store,
        current_workspace: Callable[[], str],
        parent=None,
        settings=None,
    ) -> None:
        super().__init__(parent)
        self.store = store
        self.current_workspace = current_workspace
        self.settings = (
            settings
            if settings is not None
            else QSettings("XRD Combine", "XRD Combine")
        )
        self._expanded_nodes: dict[str, bool] = {}
        self._refreshing = False
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.timeout.connect(self.refresh)
        self.setMinimumWidth(220)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(7)

        header = QHBoxLayout()
        self.heading = QLabel()
        heading_font = self.heading.font()
        heading_font.setBold(True)
        self.heading.setFont(heading_font)
        header.addWidget(self.heading, 1)
        self.collapse_button = QPushButton("<")
        self.collapse_button.setFixedWidth(34)
        self.collapse_button.clicked.connect(self.collapse_requested)
        header.addWidget(self.collapse_button)
        layout.addLayout(header)

        actions = QGridLayout()
        self.open_files_button = QPushButton()
        self.open_folder_button = QPushButton()
        self.new_phase_button = QPushButton()
        self.open_files_button.clicked.connect(self.open_files)
        self.open_folder_button.clicked.connect(self.open_folder)
        self.new_phase_button.clicked.connect(self.new_cell_phase)
        actions.addWidget(self.open_files_button, 0, 0)
        actions.addWidget(self.open_folder_button, 0, 1)
        actions.addWidget(self.new_phase_button, 1, 0, 1, 2)
        layout.addLayout(actions)

        self.tree = QTreeWidget()
        self.tree.setColumnCount(3)
        self.tree.setAlternatingRowColors(True)
        self.tree.setRootIsDecorated(True)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        tree_header = self.tree.header()
        tree_header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        tree_header.setStretchLastSection(False)
        tree_header.setMinimumSectionSize(45)
        saved_header = self.settings.value(self.HEADER_STATE_KEY)
        restored = False
        if saved_header is not None:
            try:
                restored = bool(tree_header.restoreState(saved_header))
            except (TypeError, ValueError):
                restored = False
        if not restored:
            self.tree.setColumnWidth(0, 180)
            self.tree.setColumnWidth(1, 85)
            self.tree.setColumnWidth(2, 75)
        tree_header.sectionResized.connect(self._save_header_state)
        self.tree.itemChanged.connect(self._item_changed)
        self.tree.itemSelectionChanged.connect(self._selection_changed)
        self.tree.itemExpanded.connect(self._remember_expansion)
        self.tree.itemCollapsed.connect(self._remember_expansion)
        layout.addWidget(self.tree, 1)

        self.pdcif_button = QPushButton()
        self.pdcif_button.clicked.connect(self.show_powder_profile)
        self.pdcif_button.hide()
        layout.addWidget(self.pdcif_button)
        self.object_count = QLabel()
        layout.addWidget(self.object_count)
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self._status_timer = QTimer(self)
        self._status_timer.setSingleShot(True)
        self._status_timer.timeout.connect(self._selection_changed)
        self.remove_button = QPushButton()
        self.remove_button.clicked.connect(self.remove_selected)
        layout.addWidget(self.remove_button)

        self.store.subscribe(self._store_event)
        store, listener = self.store, self._store_event
        self.destroyed.connect(lambda: store.unsubscribe(listener))
        self.retranslate()

    def retranslate(self) -> None:
        self.pdcif_button.setText(localised("View pdCIF profile…", "Voir le profil pdCIF…",
                                            "Посмотреть профиль pdCIF…"))
        self.heading.setText(tr("text.project_data"))
        self.open_files_button.setText(tr("text.open_files"))
        self.open_folder_button.setText(tr("text.open_folder"))
        self.new_phase_button.setText(tr("text.new_cell_phase"))
        self.remove_button.setText(tr("text.remove_from_project"))
        self.tree.setHeaderLabels(
            (tr("text.name"), tr("text.in_section"), tr("text.type"))
        )
        self.refresh()

    def selected_uid(self) -> str | None:
        selected = self.tree.selectedItems()
        if not selected:
            return None
        return selected[0].data(0, Qt.ItemDataRole.UserRole)

    def _save_header_state(self, *_args) -> None:
        self.settings.setValue(self.HEADER_STATE_KEY, self.tree.header().saveState())

    def _remember_expansion(self, item: QTreeWidgetItem) -> None:
        key = item.data(0, self.NODE_KEY_ROLE)
        if key:
            self._expanded_nodes[str(key)] = item.isExpanded()

    def _set_node_expansion(
        self,
        item: QTreeWidgetItem,
        key: str,
        *,
        default: bool = True,
    ) -> None:
        item.setData(0, self.NODE_KEY_ROLE, key)
        item.setExpanded(self._expanded_nodes.get(key, default))

    def _document_item(
        self,
        document: ProjectDocument,
        workspace: str,
    ) -> QTreeWidgetItem:
        item = QTreeWidgetItem((document.name, "", self._type_label(document)))
        item.setData(0, Qt.ItemDataRole.UserRole, document.uid)
        item.setToolTip(0, str(document.source))
        compatible = self.store.can_assign(document.uid, workspace)
        if not compatible:
            error = self.store.assignment_error(document.uid, workspace)
            if hasattr(error, 'code'):
                from ..localization import data_error_text
                item.setToolTip(1, data_error_text(error) if error.code.startswith("pdcif_")
                                else tr('scan.' + error.code, **error.context))
        flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        if compatible:
            flags |= Qt.ItemFlag.ItemIsUserCheckable
            item.setCheckState(
                1,
                Qt.CheckState.Checked
                if self.store.is_assigned(document.uid, workspace)
                else Qt.CheckState.Unchecked,
            )
        else:
            item.setText(1, "—")
        item.setFlags(flags)
        return item

    def refresh(self) -> None:
        if self._refresh_timer.isActive():
            self._refresh_timer.stop()
        selected_uid = self.selected_uid()
        self._refreshing = True
        self.tree.blockSignals(True)
        self.tree.clear()
        workspace = self.current_workspace()
        selected_item = None
        for kind, title_key in self.GROUPS:
            group = QTreeWidgetItem((tr(title_key), "", ""))
            group.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.tree.addTopLevelItem(group)
            self._set_node_expansion(group, f"category:{kind}")

            source_groups: dict[str, list[ProjectDocument]] = {}
            for document in self.store.documents.values():
                if document.kind == kind:
                    source_key = str(document.source.resolve())
                    source_groups.setdefault(source_key, []).append(document)

            for source_key, documents in source_groups.items():
                parent = group
                if len(documents) > 1:
                    source = documents[0].source
                    folder = QTreeWidgetItem(
                        (
                            source.name,
                            "",
                            f"{self._type_label(documents[0])} × {len(documents)}",
                        )
                    )
                    folder.setFlags(
                        Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                    )
                    folder.setToolTip(0, str(source))
                    group.addChild(folder)
                    self._set_node_expansion(
                        folder,
                        f"source:{kind}:{source_key}",
                    )
                    parent = folder

                for document in documents:
                    item = self._document_item(document, workspace)
                    parent.addChild(item)
                    if document.uid == selected_uid:
                        selected_item = item
        if selected_item is not None:
            self.tree.setCurrentItem(selected_item)
            self.tree.scrollToItem(selected_item)
        self.tree.blockSignals(False)
        self._refreshing = False
        self._selection_changed()

    @staticmethod
    def _type_label(document: ProjectDocument) -> str:
        if document.kind == SCAN:
            return document.source.suffix.lstrip(".").upper() or "XY"
        if document.kind == CIF:
            return "CIF"
        if document.kind == CELL_PHASE:
            return tr("text.cell")
        if document.kind == RSM_DATA:
            return "RSM"
        return tr("text.pole_figure")

    def _item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        if self._refreshing or column != 1:
            return
        uid = item.data(0, Qt.ItemDataRole.UserRole)
        if uid not in self.store.documents:
            return
        enabled = item.checkState(1) == Qt.CheckState.Checked
        try:
            self.store.assign(uid, self.current_workspace(), enabled,
                              additive=self.store.instance(self.current_workspace()).kind == RIETVELD)
        except ValueError as exc:
            QMessageBox.warning(self, tr("text.project_data"), str(exc))
            self._schedule_refresh()

    def _selection_changed(self) -> None:
        self.object_count.setText(tr("qt.project_objects_count", count=len(self.store.documents)))
        uid = self.selected_uid()
        document = self.store.documents.get(uid) if uid else None
        self.pdcif_button.setVisible(bool(document and getattr(document.payload, "metadata", {}).get("pdcif")))
        protected = document is not None and self.store.referenced_by_saved_data(uid)
        self.remove_button.setEnabled(document is not None and not protected)
        self.remove_button.setToolTip(tr('session.protected') if protected else '')
        if self._status_timer.isActive():
            return
        if document is None:
            details = ""
        elif document.kind == CELL_PHASE:
            phase = document.payload
            suffix = f" [{phase.setting.choice}]" if phase.setting.choice else ""
            details = f"{phase.setting.number}: {phase.setting.international_short}{suffix}"
        else:
            details = str(document.source)
        self._set_status(details)

    def show_status_message(self, message: str) -> None:
        self._status_timer.start(8000)
        self._set_status(message)

    def _set_status(self, message: str) -> None:
        self.status.setText(message)
        self.status.setVisible(bool(message))

    def _store_event(self, _event, _document, _workspace) -> None:
        if not self._refreshing:
            self._schedule_refresh()

    def _schedule_refresh(self) -> None:
        """Rebuild the tree after the current Qt signal has returned.

        Store notifications are synchronous.  In particular, assigning a
        document from ``itemChanged`` emits a store event before that signal
        handler has finished.  Clearing the tree at that point destroys the
        active ``QTreeWidgetItem`` inside Qt's own callback and can cause a
        native access violation.  A zero-delay timer coalesces notifications
        and performs the rebuild on the next event-loop turn.
        """

        if not self._refresh_timer.isActive():
            self._refresh_timer.start(0)

    def show_powder_profile(self):
        doc = self.store.documents.get(self.selected_uid())
        if doc and getattr(doc.payload, "metadata", {}).get("pdcif"):
            from .pdcif_dialog import PowderProfileDialog
            dialog = PowderProfileDialog(self, doc)
            dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            dialog.show()

    def open_files(self) -> None:
        supported = " ".join(f"*{suffix}" for suffix in sorted(SUPPORTED_SUFFIXES))
        paths, _filter = QFileDialog.getOpenFileNames(
            self,
            tr("text.open_files"),
            "",
            f"{tr('text.supported_files')} ({supported});;CIF (*.cif *.pdcif);;{tr('qt.all_files')} (*)",
        )
        if paths:
            self.paths_requested.emit(paths)

    def open_cif(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(
            self,
            tr("text.add_cif_2"),
            "",
            f"CIF (*.cif *.pdcif);;{tr('qt.all_files')} (*)",
        )
        if path:
            self.paths_requested.emit([path])

    def open_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, tr("text.open_folder"))
        if not folder:
            return
        paths = [
            str(path)
            for path in sorted(Path(folder).iterdir())
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
        ]
        if not paths:
            QMessageBox.information(
                self,
                tr("qt.empty_folder"),
                tr("qt.no_supported_files"),
            )
            return
        self.paths_requested.emit(paths)

    def new_cell_phase(self) -> None:
        dialog = CellPhaseDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        if dialog.result_document is None:
            return
        document = self.store.add_cell_phase(dialog.result_document)
        if self.store.can_assign(document.uid, self.current_workspace()):
            self.store.assign(document.uid, self.current_workspace(), True,
                              additive=self.store.instance(self.current_workspace()).kind == RIETVELD)
        self.refresh()

    def remove_selected(self) -> None:
        uid = self.selected_uid()
        document = self.store.documents.get(uid) if uid else None
        if document is None:
            return
        if self.store.referenced_by_saved_data(uid):
            QMessageBox.warning(self, tr("text.project_data"), tr("session.protected"))
            return
        answer = QMessageBox.question(
            self,
            tr("text.remove_from_project"),
            tr("qt.remove_question", name=document.name),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.store.remove(uid)


__all__ = ["CellPhaseDialog", "ProjectPanel", "SUPPORTED_SUFFIXES"]
