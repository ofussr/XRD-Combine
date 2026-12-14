"""Construction and retranslation of the Viewer controls."""

from __future__ import annotations

from ..anomalous_scattering import AnomalousCheckBox
from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QScrollBar,
    QSlider,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from ..pyqtgraph_viewer import PyQtGraphViewerPlot
from ...localization import localised, tr
from ..phase_scan_controls import PhaseScanControls
from ...services.joint_fit import BASE_BEND
from ...services.scan_axes import ASSIGNABLE_AXES
from ..radiation import RadiationSelector
from ..fit_progress import FitProgressBar
from ..collapsible import CollapsibleSection
from .common import BACKGROUND_SCALE_PRESETS, DocumentTree, _allow_horizontal_shrink, _axis_label


class ViewerUiMixin:
    """Construction and retranslation of the Viewer controls.

    Mixed into ``ViewerPage``; relies on attributes it creates.
    """

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter, 1)

        self.controls_scroll = QScrollArea()
        self.controls_scroll.setWidgetResizable(True)
        self.controls_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.controls_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.controls_scroll.setMinimumWidth(275)
        self.controls_scroll.setMaximumWidth(440)
        controls = QWidget()
        controls.setMinimumWidth(0)
        controls.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Preferred,
        )
        self.controls_layout = QVBoxLayout(controls)
        self.controls_layout.setContentsMargins(9, 9, 7, 9)
        self.controls_layout.setSpacing(7)
        self.controls_scroll.setWidget(controls)
        splitter.addWidget(self.controls_scroll)

        self.data_section = CollapsibleSection("")
        self.controls_layout.addWidget(self.data_section)
        self.documents = DocumentTree()
        self.documents.setColumnCount(4)
        self.documents.setRootIsDecorated(False)
        self.documents.setAlternatingRowColors(True)
        self.documents.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self.documents.setMinimumWidth(0)
        self.documents.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.documents.setMinimumHeight(150)
        self.documents.header().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.documents.header().setStretchLastSection(False)
        self.documents.header().setMinimumSectionSize(28)
        for column, width in enumerate(self.viewer_state.column_widths):
            self.documents.setColumnWidth(column, width)
        self.documents.header().sectionResized.connect(self._column_resized)
        self.documents.itemChanged.connect(self._tree_item_changed)
        self.documents.itemSelectionChanged.connect(self._selection_changed)
        self.data_section.content_layout.addWidget(self.documents)

        data_buttons = QGridLayout()
        self.visibility_button = QPushButton()
        self.colour_button = QPushButton()
        self.remove_button = QPushButton()
        self.show_all_button = QPushButton()
        self.rename_button = QPushButton()
        self.clear_button = QPushButton()
        self.table_button = QPushButton()
        self.pole_button = QPushButton()
        self.up_button = QPushButton()
        self.down_button = QPushButton()
        self.structure_button = QPushButton()
        self.comparison_button = QPushButton()
        for button in (
            self.visibility_button,
            self.colour_button,
            self.remove_button,
            self.show_all_button,
            self.rename_button,
            self.clear_button,
            self.table_button,
            self.pole_button,
            self.up_button,
            self.down_button,
            self.structure_button,
            self.comparison_button,
        ):
            _allow_horizontal_shrink(button)
        self.pole_button.clicked.connect(self.open_selected_poles)
        self.structure_button.clicked.connect(self.open_selected_structure)
        self.visibility_button.clicked.connect(self.toggle_selected_visibility)
        self.colour_button.clicked.connect(self.choose_selected_colour)
        self.remove_button.clicked.connect(self.remove_selected)
        self.show_all_button.clicked.connect(self.show_all)
        self.rename_button.clicked.connect(self.rename_selected)
        self.clear_button.clicked.connect(self.clear_all)
        if self.on_open_reflection_table is not None:
            self.table_button.clicked.connect(self.open_selected_reflection_table)
        if self.on_open_comparison is not None:
            self.comparison_button.clicked.connect(self.on_open_comparison)
        self.up_button.clicked.connect(lambda: self.move_selected(-1))
        self.down_button.clicked.connect(lambda: self.move_selected(1))
        data_buttons.addWidget(self.visibility_button, 0, 0)
        data_buttons.addWidget(self.colour_button, 0, 1)
        data_buttons.addWidget(self.remove_button, 0, 2)
        data_buttons.addWidget(self.show_all_button, 0, 3)
        data_buttons.addWidget(self.rename_button, 1, 0, 1, 2)
        data_buttons.addWidget(self.clear_button, 1, 2, 1, 2)
        data_buttons.addWidget(self.table_button, 2, 0, 1, 4)
        data_buttons.addWidget(self.pole_button, 3, 0, 1, 4)
        data_buttons.addWidget(self.up_button, 4, 0, 1, 2)
        data_buttons.addWidget(self.down_button, 4, 2, 1, 2)
        data_buttons.addWidget(self.structure_button, 5, 0, 1, 4)
        data_buttons.addWidget(self.comparison_button, 6, 0, 1, 4)
        self.data_section.content_layout.addLayout(data_buttons)

        self.peak_section = CollapsibleSection("")
        self.controls_layout.addWidget(self.peak_section)
        self._instrument_profiles = {}
        self.instrument_button = QPushButton()
        self.instrument_clear = QPushButton("×")
        self.instrument_clear.setFixedWidth(28)
        self.instrument_button.clicked.connect(self._load_resolution)
        self.instrument_clear.clicked.connect(self._clear_resolution)
        self.full_peak_search_button = QPushButton()
        self.full_peak_search_button.clicked.connect(self.search_peaks_full_scan)
        self.peak_search_button = QPushButton()
        self.peak_search_button.clicked.connect(self.activate_peak_search)
        self.peak_draw_button = QPushButton()
        self.peak_draw_button.clicked.connect(self.activate_drawn_peak)
        self.peak_do_fit_button = QPushButton("Do Fit")
        self.peak_do_fit_button.clicked.connect(self._do_selected_peak_fit)
        self.peak_table_button = QPushButton()
        self.peak_table_button.clicked.connect(self.open_peak_table)
        # Spectral lines of the selected measurement (2θ only): a Kα2 line
        # with every peak, at a fixed area ratio; Kβ positions are marked.
        lines_row = QHBoxLayout()
        self.alpha2_check = QCheckBox("Kα2")
        self.alpha2_check.toggled.connect(self._line_settings_changed)
        self.alpha2_ratio_label = QLabel()
        self.alpha2_ratio_spin = QDoubleSpinBox()
        self.alpha2_ratio_spin.setDecimals(3)
        self.alpha2_ratio_spin.setRange(0.05, 2.0)
        self.alpha2_ratio_spin.setSingleStep(0.05)
        self.alpha2_ratio_spin.setValue(0.5)
        self.alpha2_ratio_spin.setKeyboardTracking(False)
        self.alpha2_ratio_spin.valueChanged.connect(self._line_settings_changed)
        self.beta_check = QCheckBox("Kβ")
        self.beta_check.toggled.connect(self._line_settings_changed)
        lines_row.addWidget(self.alpha2_check)
        lines_row.addWidget(self.alpha2_ratio_label)
        lines_row.addWidget(self.alpha2_ratio_spin)
        lines_row.addWidget(self.beta_check)
        lines_row.addStretch(1)
        self.peak_section.content_layout.addLayout(lines_row)
        profiles = QHBoxLayout()
        profiles.addWidget(self.instrument_button, 1)
        profiles.addWidget(self.instrument_clear)
        self.peak_section.content_layout.addLayout(profiles)
        self.peak_section.content_layout.addWidget(self.full_peak_search_button)
        self.peak_section.content_layout.addWidget(self.peak_search_button)
        self.peak_section.content_layout.addWidget(self.peak_draw_button)
        self.peak_section.content_layout.addWidget(self.peak_do_fit_button)
        self.peak_section.content_layout.addWidget(self.peak_table_button)

        self.background_section = CollapsibleSection("")
        self.controls_layout.addWidget(self.background_section)
        background_row = QHBoxLayout()
        self.background_spacing_label = QLabel()
        # The scale of background change: the narrowest bend the background
        # may form away from peaks (BASE_BEND knot spacings).
        self.background_spacing_spin = QDoubleSpinBox()
        self.background_spacing_spin.setDecimals(2)
        self.background_spacing_spin.setRange(0.05, 2000.0)
        self.background_spacing_spin.setValue(BASE_BEND * self.viewer_state.background_spacing)
        self.background_spacing_spin.setSingleStep(0.5)
        # A new scale refits the background: wait for Enter or focus change.
        self.background_spacing_spin.setKeyboardTracking(False)
        self.background_spacing_spin.valueChanged.connect(self._background_spacing_changed)
        self.background_scale_presets = QToolButton()
        self.background_scale_presets.setText("▾")
        self.background_scale_presets.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        presets = QMenu(self.background_scale_presets)
        for value in BACKGROUND_SCALE_PRESETS:
            presets.addAction(f"{value:g}").triggered.connect(
                lambda _checked=False, value=value: self.background_spacing_spin.setValue(value))
        self.background_scale_presets.setMenu(presets)
        background_row.addWidget(self.background_spacing_label)
        background_row.addWidget(self.background_spacing_spin)
        background_row.addWidget(self.background_scale_presets)
        self.background_section.content_layout.addLayout(background_row)
        self.background_auto_button = QPushButton()
        self.background_auto_button.clicked.connect(self.calculate_background)
        self.background_section.content_layout.addWidget(self.background_auto_button)
        self.background_exclude_button = QPushButton()
        self.background_exclude_button.clicked.connect(self.select_background_gap)
        self.background_section.content_layout.addWidget(self.background_exclude_button)
        self.background_ignore_button = QPushButton()
        self.background_ignore_button.clicked.connect(self.select_ignored_region)
        self.background_section.content_layout.addWidget(self.background_ignore_button)
        self.background_steps_button = QPushButton()
        self.background_steps_button.clicked.connect(self.open_background_steps)
        self.background_section.content_layout.addWidget(self.background_steps_button)
        self.background_reset_button = QPushButton()
        self.background_reset_button.clicked.connect(self.clear_background)
        self.background_section.content_layout.addWidget(self.background_reset_button)

        self.processing_section = CollapsibleSection("")
        self.controls_layout.addWidget(self.processing_section)
        self.processing_name = QLabel()
        self.processing_name.setWordWrap(True)
        self.processing_section.content_layout.addWidget(self.processing_name)

        processing_grid = QGridLayout()
        self.processing_x_label = QLabel()
        self.processing_y_label = QLabel()
        self.processing_factor_label = QLabel()
        self.processing_x_slider = QSlider(Qt.Orientation.Horizontal)
        self.processing_y_slider = QSlider(Qt.Orientation.Horizontal)
        self.processing_factor_slider = QSlider(Qt.Orientation.Horizontal)
        self.processing_x_spin = QDoubleSpinBox()
        self.processing_y_spin = QDoubleSpinBox()
        self.processing_factor_spin = QDoubleSpinBox()
        for spin in (
            self.processing_x_spin,
            self.processing_y_spin,
            self.processing_factor_spin,
        ):
            # The control pane is only about 300 px wide. Letting a spin box
            # ignore its size hint in a three-column grid collapses it to
            # zero width, so the numeric entry is invisible to the user.
            spin.setMinimumWidth(138)
            spin.setMaximumWidth(160)
            spin.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            spin.setDecimals(6)
            spin.setKeyboardTracking(False)
        self.processing_x_spin.setRange(-1.0, 1.0)
        self.processing_y_spin.setRange(-1.0, 1.0)
        self.processing_factor_spin.setRange(0.05, 5.0)
        for slider in (self.processing_x_slider, self.processing_y_slider):
            slider.setRange(-1000, 1000)
        self.processing_factor_slider.setRange(0, 1000)
        for row, (label, slider, spin) in enumerate(
            (
                (
                    self.processing_x_label,
                    self.processing_x_slider,
                    self.processing_x_spin,
                ),
                (
                    self.processing_y_label,
                    self.processing_y_slider,
                    self.processing_y_spin,
                ),
                (
                    self.processing_factor_label,
                    self.processing_factor_slider,
                    self.processing_factor_spin,
                ),
            )
        ):
            label.setWordWrap(True)
            processing_grid.addWidget(label, row * 2, 0)
            processing_grid.addWidget(spin, row * 2, 1)
            processing_grid.addWidget(slider, row * 2 + 1, 0, 1, 2)
        processing_grid.setColumnStretch(0, 1)
        self.processing_section.content_layout.addLayout(processing_grid)
        self.processing_x_slider.valueChanged.connect(
            lambda value: self._processing_slider_changed("x", value)
        )
        self.processing_y_slider.valueChanged.connect(
            lambda value: self._processing_slider_changed("y", value)
        )
        self.processing_factor_slider.valueChanged.connect(
            lambda value: self._processing_slider_changed("factor", value)
        )
        self.processing_x_spin.valueChanged.connect(
            lambda value: self._processing_spin_changed("x", value)
        )
        self.processing_y_spin.valueChanged.connect(
            lambda value: self._processing_spin_changed("y", value)
        )
        self.processing_factor_spin.valueChanged.connect(
            lambda value: self._processing_spin_changed("factor", value)
        )

        self.fit_button = QPushButton()
        _allow_horizontal_shrink(self.fit_button)
        self.fit_button.clicked.connect(self.activate_peak_fit)
        self.processing_section.content_layout.addWidget(self.fit_button)

        smoothing_row = QHBoxLayout()
        self.smooth_button = QPushButton()
        self.fourier_button = QPushButton()
        for button in (self.smooth_button, self.fourier_button):
            _allow_horizontal_shrink(button)
            smoothing_row.addWidget(button)
        self.smooth_button.clicked.connect(self.open_smoothing)
        self.fourier_button.clicked.connect(self.open_fourier_filter)
        self.processing_section.content_layout.addLayout(smoothing_row)
        self.smooth_search_check = QCheckBox()
        self.smooth_fit_check = QCheckBox()
        for check in (self.smooth_search_check, self.smooth_fit_check):
            check.setChecked(check is self.smooth_search_check)
            check.toggled.connect(self._smoothing_flags_changed)
            self.processing_section.content_layout.addWidget(check)
        smoothing_actions = QHBoxLayout()
        self.smooth_remove_button = QPushButton()
        self.smooth_save_button = QPushButton()
        for button in (self.smooth_remove_button, self.smooth_save_button):
            _allow_horizontal_shrink(button)
            smoothing_actions.addWidget(button)
        self.smooth_remove_button.clicked.connect(self.remove_smoothing)
        self.smooth_save_button.clicked.connect(self.save_smoothed_scan)
        self.processing_section.content_layout.addLayout(smoothing_actions)

        self.substrate_correction_button = QPushButton()
        _allow_horizontal_shrink(self.substrate_correction_button)
        self.substrate_correction_button.clicked.connect(
            self.open_substrate_correction
        )
        self.processing_section.content_layout.addWidget(
            self.substrate_correction_button
        )

        mode_row = QHBoxLayout()
        self.add_result_radio = QRadioButton()
        self.replace_result_radio = QRadioButton()
        self.add_result_radio.setChecked(self.viewer_state.result_mode == "add")
        self.replace_result_radio.setChecked(self.viewer_state.result_mode == "replace")
        self.replace_result_radio.toggled.connect(self._result_mode_changed)
        mode_row.addWidget(self.add_result_radio)
        mode_row.addWidget(self.replace_result_radio)
        mode_row.addStretch(1)
        self.processing_section.content_layout.addLayout(mode_row)

        self.shift_omega_check = QCheckBox()
        self.shift_omega_check.setChecked(True)
        self.shift_omega_check.toggled.connect(self._processing_values_changed)
        self.processing_section.content_layout.addWidget(self.shift_omega_check)

        action_row = QGridLayout()
        self.apply_processing_button = QPushButton()
        self.reset_processing_button = QPushButton()
        self.save_processing_button = QPushButton()
        for button in (
            self.apply_processing_button,
            self.reset_processing_button,
            self.save_processing_button,
        ):
            _allow_horizontal_shrink(button)
        self.apply_processing_button.clicked.connect(self.apply_processing_result)
        self.reset_processing_button.clicked.connect(self.reset_processing)
        self.save_processing_button.clicked.connect(self.save_processing_result)
        action_row.addWidget(self.apply_processing_button, 0, 0)
        action_row.addWidget(self.reset_processing_button, 0, 1)
        action_row.addWidget(self.save_processing_button, 1, 0, 1, 2)
        self.processing_section.content_layout.addLayout(action_row)

        self.processing_controls = (
            self.processing_x_slider,
            self.processing_y_slider,
            self.processing_factor_slider,
            self.processing_x_spin,
            self.processing_y_spin,
            self.processing_factor_spin,
            self.fit_button,
            self.substrate_correction_button,
            self.add_result_radio,
            self.replace_result_radio,
            self.shift_omega_check,
            self.apply_processing_button,
            self.reset_processing_button,
            self.save_processing_button,
        )

        self.display_section = CollapsibleSection("")
        self.controls_layout.addWidget(self.display_section)
        display_form = QFormLayout()
        self.axis_label = QLabel()
        self.axis_combo = QComboBox()
        _allow_horizontal_shrink(self.axis_combo)
        self.axis_combo.currentIndexChanged.connect(self._axis_changed)
        # A two-column file has no named abscissa: the user assigns one.
        self.assign_axis_button = QToolButton()
        self.assign_axis_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.assign_axis_menu = QMenu(self.assign_axis_button)
        self.assign_axis_actions = {}
        for name in ASSIGNABLE_AXES:
            action = self.assign_axis_menu.addAction(name)
            action.triggered.connect(
                lambda _checked=False, name=name: self._assign_axis_requested(name))
            self.assign_axis_actions[name] = action
        self.assign_axis_button.setMenu(self.assign_axis_menu)
        axis_row = QHBoxLayout()
        axis_row.addWidget(self.axis_combo, 1)
        axis_row.addWidget(self.assign_axis_button)
        display_form.addRow(self.axis_label, axis_row)

        self.x_display_label = QLabel()
        self.x_display_combo = QComboBox()
        _allow_horizontal_shrink(self.x_display_combo)
        self.x_display_combo.currentIndexChanged.connect(
            self._x_display_mode_changed
        )
        display_form.addRow(self.x_display_label, self.x_display_combo)

        self.display_wavelength_label = QLabel()
        self.display_wavelength_combo = QComboBox()
        _allow_horizontal_shrink(self.display_wavelength_combo)
        self.display_wavelength_combo.currentIndexChanged.connect(
            self._display_wavelength_changed
        )
        display_form.addRow(
            self.display_wavelength_label,
            self.display_wavelength_combo,
        )

        self.scale_label = QLabel()
        self.scale_combo = QComboBox()
        _allow_horizontal_shrink(self.scale_combo)
        self.scale_combo.currentIndexChanged.connect(self._scale_changed)
        display_form.addRow(self.scale_label, self.scale_combo)

        self.offset_label = QLabel()
        self.offset_spin = QDoubleSpinBox()
        _allow_horizontal_shrink(self.offset_spin)
        self.offset_spin.setDecimals(6)
        self.offset_spin.setRange(-1.0e12, 1.0e12)
        self.offset_spin.setValue(self.viewer_state.plot.vertical_offset)
        self.offset_spin.setKeyboardTracking(False)
        self.offset_spin.valueChanged.connect(self._offset_changed)
        # Intentionally retained but hidden for this migration checkpoint, so
        # the experimental Curve offset control can be restored if it is useful.
        # display_form.addRow(self.offset_label, self.offset_spin)
        self.display_section.content_layout.addLayout(display_form)

        self.redraw_button = QPushButton()
        _allow_horizontal_shrink(self.redraw_button)
        self.redraw_button.clicked.connect(lambda: self._draw(preserve_view=True))
        self.display_section.content_layout.addWidget(self.redraw_button)

        self.limits_section = CollapsibleSection("")
        self.controls_layout.addWidget(self.limits_section)
        limits_grid = QGridLayout()
        self.x_min_edit = QLineEdit()
        self.x_max_edit = QLineEdit()
        self.y_min_edit = QLineEdit()
        self.y_max_edit = QLineEdit()
        for edit in (self.x_min_edit, self.x_max_edit, self.y_min_edit, self.y_max_edit):
            edit.setPlaceholderText("auto")
            _allow_horizontal_shrink(edit)
        limits_grid.addWidget(QLabel("X min"), 0, 0)
        limits_grid.addWidget(self.x_min_edit, 0, 1)
        limits_grid.addWidget(QLabel("X max"), 0, 2)
        limits_grid.addWidget(self.x_max_edit, 0, 3)
        limits_grid.addWidget(QLabel("Y min"), 1, 0)
        limits_grid.addWidget(self.y_min_edit, 1, 1)
        limits_grid.addWidget(QLabel("Y max"), 1, 2)
        limits_grid.addWidget(self.y_max_edit, 1, 3)
        self.limits_section.content_layout.addLayout(limits_grid)

        limits_buttons = QHBoxLayout()
        self.apply_limits_button = QPushButton()
        self.auto_limits_button = QPushButton()
        _allow_horizontal_shrink(self.apply_limits_button)
        _allow_horizontal_shrink(self.auto_limits_button)
        self.apply_limits_button.clicked.connect(self.apply_limits)
        self.auto_limits_button.clicked.connect(self.reset_limits)
        limits_buttons.addWidget(self.apply_limits_button)
        limits_buttons.addWidget(self.auto_limits_button)
        self.limits_section.content_layout.addLayout(limits_buttons)

        self.phase_section = CollapsibleSection("")
        self.phase_section.hide()
        self.controls_layout.addWidget(self.phase_section)
        self.radiation_selector = RadiationSelector(self.radiation_settings)
        self.radiation_selector.radiation_changed.connect(self._radiation_changed)
        self.phase_section.content_layout.addWidget(self.radiation_selector)
        self.anomalous_check = AnomalousCheckBox(self.anomalous_setting)
        self.anomalous_setting.changed.connect(lambda _enabled: self._radiation_changed())
        self.phase_section.content_layout.addWidget(self.anomalous_check)
        self.powder_button = QPushButton()
        self.powder_button.clicked.connect(self._open_powder)
        self.phase_section.content_layout.addWidget(self.powder_button)
        self.figure_button = QPushButton()
        self.figure_button.clicked.connect(self._export_graph)
        self.data_section.content_layout.addWidget(self.figure_button)
        self.phase_scan_controls = PhaseScanControls(state=self.viewer_state.phase_scan)
        self.phase_scan_controls.changed.connect(self._phase_geometry_changed)
        self.phase_scan_controls.phi_shift_changed.connect(self._phase_phi_shift_changed)
        self.phase_section.content_layout.addWidget(self.phase_scan_controls)

        phase_form = QFormLayout()
        self.phase_layout_label = QLabel()
        self.phase_layout_combo = QComboBox()
        _allow_horizontal_shrink(self.phase_layout_combo)
        self.phase_layout_combo.currentIndexChanged.connect(self._phase_layout_changed)
        phase_form.addRow(self.phase_layout_label, self.phase_layout_combo)

        self.phase_style_label = QLabel()
        self.phase_style_combo = QComboBox()
        _allow_horizontal_shrink(self.phase_style_combo)
        self.phase_style_combo.currentIndexChanged.connect(self._phase_style_changed)
        phase_form.addRow(self.phase_style_label, self.phase_style_combo)

        self.fwhm_label = QLabel("FWHM, °")
        self.fwhm_spin = QDoubleSpinBox()
        _allow_horizontal_shrink(self.fwhm_spin)
        self.fwhm_spin.setDecimals(4)
        self.fwhm_spin.setRange(0.0001, 30.0)
        self.fwhm_spin.setValue(self.viewer_state.plot.profile_fwhm)
        self.fwhm_spin.setKeyboardTracking(False)
        self.fwhm_spin.valueChanged.connect(self._profile_fwhm_changed)
        phase_form.addRow(self.fwhm_label, self.fwhm_spin)

        self.phase_height_label = QLabel()
        self.phase_height_slider = QSlider(Qt.Orientation.Horizontal)
        self.phase_height_slider.setRange(10, 85)
        self.phase_height_slider.setValue(round(self.viewer_state.plot.phase_height_percent))
        self.phase_height_slider.valueChanged.connect(self._phase_height_changed)
        self.phase_height_value = QLabel()
        height_row = QHBoxLayout()
        height_row.addWidget(self.phase_height_slider, 1)
        height_row.addWidget(self.phase_height_value)
        phase_form.addRow(self.phase_height_label, height_row)
        self.phase_section.content_layout.addLayout(phase_form)

        self.overlay_single_check = QCheckBox()
        self.overlay_single_check.setChecked(self.viewer_state.plot.overlay_single_line)
        self.overlay_single_check.toggled.connect(self._overlay_arrangement_changed)
        self.phase_section.content_layout.addWidget(self.overlay_single_check)

        overlay_height_row = QHBoxLayout()
        self.overlay_height_label = QLabel()
        self.overlay_height_slider = QSlider(Qt.Orientation.Horizontal)
        self.overlay_height_slider.setRange(1, 100)
        self.overlay_height_slider.setValue(
            round(self.viewer_state.plot.overlay_height_percent)
        )
        self.overlay_height_slider.valueChanged.connect(self._overlay_height_changed)
        self.overlay_height_value = QLabel()
        overlay_height_row.addWidget(self.overlay_height_label)
        overlay_height_row.addWidget(self.overlay_height_slider, 1)
        overlay_height_row.addWidget(self.overlay_height_value)
        self.phase_section.content_layout.addLayout(overlay_height_row)

        self.controls_layout.addStretch(1)

        plot_widget = QWidget()
        plot_layout = QGridLayout(plot_widget)
        plot_layout.setContentsMargins(4, 6, 8, 6)
        plot_layout.setSpacing(3)

        self.pyqtgraph_plot = PyQtGraphViewerPlot(
            self, appearance=self.viewer_state.plot.appearance, allow_analysis_theme=True)
        self.plot_stack = QStackedWidget()
        self.plot_stack.addWidget(self.pyqtgraph_plot)
        plot_layout.addWidget(self.plot_stack, 0, 0)
        self.plot_stack.installEventFilter(self)

        self.peak_preview_bar = QFrame(self.plot_stack)
        self.peak_preview_bar.setFrameShape(QFrame.Shape.StyledPanel)
        self.peak_preview_bar.setAutoFillBackground(True)
        preview_layout = QHBoxLayout(self.peak_preview_bar)
        preview_layout.setContentsMargins(8, 4, 8, 4)
        self.peak_preview_count = QLabel()
        preview_layout.addWidget(self.peak_preview_count)
        self.peak_preview_checks: list[QCheckBox] = []
        self.peak_preview_checks_layout = QGridLayout()
        self.peak_preview_checks_layout.setContentsMargins(0, 0, 0, 0)
        preview_layout.addLayout(self.peak_preview_checks_layout)
        preview_layout.addStretch(1)
        self.peak_preview_confirm = QToolButton()
        self.peak_preview_confirm.setText("✓")
        self.peak_preview_confirm.clicked.connect(self._confirm_peak_preview)
        preview_layout.addWidget(self.peak_preview_confirm)
        self.peak_preview_cancel = QToolButton()
        self.peak_preview_cancel.setText("✕")
        self.peak_preview_cancel.clicked.connect(self._discard_peak_preview)
        preview_layout.addWidget(self.peak_preview_cancel)
        self.peak_preview_bar.hide()

        self.y_scrollbar = QScrollBar(Qt.Orientation.Vertical)
        self.y_scrollbar.valueChanged.connect(lambda value: self._scrollbar_changed("y", value))
        plot_layout.addWidget(self.y_scrollbar, 0, 1)

        self.x_scrollbar = QScrollBar(Qt.Orientation.Horizontal)
        self.x_scrollbar.valueChanged.connect(lambda value: self._scrollbar_changed("x", value))
        plot_layout.addWidget(self.x_scrollbar, 2, 0)

        self.selected_group = QGroupBox()
        selected_layout = QVBoxLayout(self.selected_group)
        selected_layout.setContentsMargins(8, 7, 8, 7)
        self.selection_info = QLabel()
        self.selection_info.setWordWrap(True)
        self.selection_info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        selected_layout.addWidget(self.selection_info)
        plot_layout.addWidget(self.selected_group, 3, 0, 1, 2)

        self.status = QLabel()
        self.status.setWordWrap(True)
        self.cursor_position = QLabel()
        self.cursor_position.setWordWrap(False)
        self.cursor_position.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.analysis_busy_label = QLabel()
        self.analysis_busy_label.setWordWrap(True)
        self.analysis_busy_label.setTextFormat(Qt.TextFormat.PlainText)
        self.analysis_cancel_button = QPushButton()
        self.analysis_cancel_button.clicked.connect(lambda: self.cancel_analysis())
        self.analysis_progress_bar = FitProgressBar()
        self._fit_done_timer = QTimer(self)
        self._fit_done_timer.setSingleShot(True)
        self._fit_done_timer.timeout.connect(self._refresh_analysis_status)
        self.analysis_busy_label.hide()
        self.analysis_cancel_button.hide()
        self.analysis_progress_bar.hide()
        status_row = QHBoxLayout()
        status_row.addWidget(self.status,1)
        status_row.addWidget(self.analysis_busy_label)
        status_row.addWidget(self.analysis_cancel_button)
        status_row.addWidget(self.cursor_position)
        plot_layout.addLayout(status_row, 4, 0, 1, 2)
        plot_layout.addWidget(self.analysis_progress_bar, 5, 0, 1, 2)
        plot_layout.setRowStretch(0, 1)
        splitter.addWidget(plot_widget)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes((315, 900))

    def _export_graph(self):
        from ..graph_export import show_viewer
        show_viewer(self)

    def _open_powder(self):
        from ..powder_dialog import open_powder
        open_powder(self)

    def retranslate(self) -> None:
        self.data_section.set_title(tr("text.loaded_datasets"))
        self.peak_section.set_title(localised("Peak search", "Recherche de pics", "Поиск пиков"))
        self.figure_button.setText(localised(
            "Graph export…", "Mise en forme et export…", "Оформление и экспорт графика…"))
        self.instrument_clear.setToolTip(localised("Clear profile", "Retirer le profil", "Снять профиль"))
        self._profile_buttons(self._selected_item())
        self.full_peak_search_button.setText(localised(
            "Search whole scan…", "Rechercher sur tout le balayage…", "Найти пики по всему диапазону…",
        ))
        self.full_peak_search_button.setToolTip(localised(
            "Search the whole measurement, regardless of zoom. Confirm background steps "
            "via Find background first if the scan has steps.",
            "Rechercher sur tout le balayage, quel que soit le zoom. Si le fond présente des sauts, "
            "validez-les d’abord avec Estimer le fond.",
            "Поиск по всему измерению независимо от масштаба. Если на фоне есть ступеньки, "
            "сначала подтвердите их командой «Найти фон».",
        ))
        self.peak_search_button.setText(localised(
            "Search peaks in selection", "Rechercher les pics dans la sélection",
            "Найти пики в выделенной области"
        ))
        self.peak_draw_button.setText(localised(
            "Draw peak…", "Dessiner un pic…", "Нарисовать пик…"
        ))
        self.peak_do_fit_button.setToolTip(localised(
            "Fit accepted peaks against the measured scan",
            "Ajuster les pics validés aux données mesurées",
            "Подогнать принятые пики к измеренному спектру",
        ))
        self.peak_table_button.setText(localised(
            "Detected peaks…", "Pics détectés…", "Найденные пики…"
        ))
        self.alpha2_ratio_label.setText(localised("ratio", "rapport", "доля"))
        self._update_line_controls()
        self.assign_axis_button.setText(localised("Assign…", "Attribuer…", "Назначить…"))
        self.assign_axis_button.setToolTip(localised(
            "Give the X column of this two-column file its meaning. θ and d are "
            "converted to 2θ (d with the first wavelength of the radiation).",
            "Donner un sens à la colonne X de ce fichier à deux colonnes. θ et d sont "
            "convertis en 2θ (d avec la première longueur d'onde du rayonnement).",
            "Указать, что означает столбец X этого двухколоночного файла. θ и d "
            "пересчитываются в 2θ (d — по первой длине волны излучения).",
        ))
        for name, action in self.assign_axis_actions.items():
            action.setText("d (Å)" if name == "d" else _axis_label(name))
        self.background_section.set_title(localised("Background", "Fond", "Фон"))
        self.background_spacing_label.setText(localised(
            "Background change scale", "Échelle de variation du fond",
            "Масштаб изменения фона"))
        scale_tip = localised(
            "The narrowest bend the background may form away from peaks, in units of "
            "the source axis (degrees for 2θ). Larger: stiffer background that does "
            "not follow weak unaccepted peaks. Smaller: needed when a broad drawn peak "
            "sits on a steeply changing background.",
            "Courbure la plus étroite que le fond peut former loin des pics, en unités "
            "de l'axe source (degrés pour 2θ). Plus grand : fond plus rigide qui ne suit "
            "pas les pics faibles non validés. Plus petit : utile pour un pic large dessiné "
            "sur un fond qui varie fortement.",
            "Самый узкий изгиб, который фон может образовать вдали от пиков, в единицах "
            "исходной оси (градусы для 2θ). Больше — фон жёстче и не тянется к слабым "
            "непринятым пикам. Меньше — нужно, если широкий нарисованный пик лежит на "
            "круто меняющемся фоне.")
        self.background_spacing_label.setToolTip(scale_tip)
        self.background_spacing_spin.setToolTip(scale_tip)
        self.background_scale_presets.setToolTip(localised(
            "Typical values", "Valeurs usuelles", "Типичные значения"))
        self.background_auto_button.setText(localised(
            "Find background", "Estimer le fond", "Найти фон"))
        self.background_exclude_button.setText(localised(
            "Straighten background in region…", "Fond droit dans une zone…",
            "Выпрямить фон в области…"))
        self.background_exclude_button.setToolTip(localised(
            "The background is bridged straight across the selected region; its points "
            "still refine the peaks.",
            "Le fond est relié en ligne droite dans la zone ; ses points servent toujours "
            "à ajuster les pics.",
            "Фон проводится прямо через выделенную область; её точки по-прежнему "
            "используются для уточнения пиков."))
        self.background_ignore_button.setText(localised(
            "Ignore region in fit…", "Ignorer une zone…", "Игнорировать область…"))
        self.background_ignore_button.setToolTip(localised(
            "Remove the selected region from the fit altogether, e.g. a saturated "
            "substrate reflection.",
            "Retirer complètement la zone de l'ajustement, p. ex. un pic de substrat saturé.",
            "Полностью исключить область из подгонки, например насыщенный пик подложки."))
        self.background_steps_button.setText(localised(
            "Background steps…", "Marches du fond…", "Ступеньки фона…"))
        self.analysis_cancel_button.setText(localised("Cancel", "Annuler", "Отменить"))
        self.analysis_progress_bar.setAccessibleName(localised(
            "Estimated refinement progress", "Progression estimée de l’ajustement",
            "Оценка выполнения подгонки"))
        self.background_reset_button.setText(localised(
            "Remove background", "Supprimer le fond", "Убрать фон"))
        self.peak_preview_confirm.setToolTip(localised(
            "Confirm selected peaks", "Confirmer les pics sélectionnés", "Добавить выбранные пики"
        ))
        self.peak_preview_cancel.setToolTip(localised(
            "Discard fit", "Ignorer l'ajustement", "Отменить подгонку"
        ))
        if self._pending_peak_fit is not None:
            self._update_peak_preview_bar()
        self.processing_section.set_title(tr("text.selected_measurement_correction"))
        self.display_section.set_title(tr("text.display"))
        self.limits_section.set_title(tr("text.plot_limits"))
        self.documents.setHeaderLabels(
            (tr("text.name"), tr("text.vis"), tr("text.type"), tr("text.colour"))
        )
        self.axis_label.setText(tr("text.x_axis"))
        self.x_display_label.setText(
            localised("Horizontal scale", "Échelle horizontale", "Горизонтальная шкала")
        )
        self.display_wavelength_label.setText("λ, Å")
        self.scale_label.setText(tr("text.y_scale"))
        self.offset_label.setText(tr("text.curve_offset"))
        self.redraw_button.setText(tr("text.redraw"))
        self.colour_button.setText(tr("text.colour"))
        self.remove_button.setText(tr("text.remove"))
        self.show_all_button.setText(tr("text.all"))
        self.rename_button.setText(tr("text.rename"))
        self.clear_button.setText(tr("text.clear"))
        self.table_button.setText(tr("text.reflection_table"))
        self.pole_button.setText(tr("text.calculated_pole_figure"))
        self.up_button.setText(tr("text.move_up"))
        self.down_button.setText(tr("text.move_down"))
        self.structure_button.setText(tr("text.cif_structure"))
        self.processing_x_label.setText(tr("text.x_shift"))
        self.processing_y_label.setText(tr("text.y_zero_shift"))
        self.processing_factor_label.setText(tr("text.y_multiplier"))
        self.fit_button.setText(tr("text.peak_correction"))
        self.smooth_button.setText(localised("Smooth…", "Lisser…", "Сгладить…"))
        self.fourier_button.setText(localised("Fourier filter…", "Filtre de Fourier…",
                                              "Фурье-фильтр…"))
        self.smooth_search_check.setText(localised(
            "Search on smoothed", "Rechercher sur la courbe lissée", "Искать по сглаженной"))
        self.smooth_search_check.setToolTip(localised(
            "Peak search looks for maxima on the smoothed curve; profiles are fitted to the "
            "measured points.",
            "La recherche cherche les maxima sur la courbe lissée ; les profils sont ajustés "
            "aux points mesurés.",
            "Поиск ищет максимумы на сглаженной кривой; профили подгоняются по измеренным "
            "точкам."))
        self.smooth_fit_check.setText(localised(
            "Do Fit on smoothed", "Do Fit sur la courbe lissée", "Do Fit по сглаженной"))
        self.smooth_fit_check.setToolTip(localised(
            "Refine against the smoothed curve. Its points are not independent: the errors "
            "are understated, and the results are marked.",
            "Affiner sur la courbe lissée. Ses points ne sont pas indépendants : les erreurs "
            "sont sous-estimées et les résultats sont marqués.",
            "Уточнять по сглаженной кривой. Её точки не независимы: погрешности занижены, "
            "результаты помечаются."))
        self.smooth_remove_button.setText(localised(
            "Remove smoothing", "Retirer le lissage", "Убрать сглаживание"))
        self.smooth_save_button.setText(localised(
            "Save as new curve…", "Enregistrer comme nouvelle courbe…",
            "Сохранить как новую кривую…"))
        self.substrate_correction_button.setText(
            localised(
                "Substrate peak correction…",
                "Correction par les pics du substrat…",
                "Коррекция по пикам подложки…",
            )
        )
        self.add_result_radio.setText(tr("text.add_new"))
        self.replace_result_radio.setText(tr("text.replace_source"))
        self.shift_omega_check.setText(tr("text.shift_omega_by_1_2"))
        self.apply_processing_button.setText(tr("text.apply_result"))
        self.reset_processing_button.setText(tr("text.reset_transformations"))
        self.save_processing_button.setText(tr("text.save_result"))
        self.comparison_button.setText(
            tr("viewer.send_to_comparison_count", count=self._comparison_count())
        )
        self.apply_limits_button.setText(tr("text.apply"))
        self.auto_limits_button.setText(tr("text.auto"))
        self.selected_group.setTitle(tr("text.selected_point_reflection"))
        self.phase_section.set_title(tr("text.phases"))
        self.powder_button.setText(localised("Open Refinement tab", "Ouvrir l’onglet Affinement",
                                             "Открыть вкладку «Уточнение»"))
        self.phase_layout_label.setText(tr("text.cif_mode"))
        self.phase_style_label.setText(tr("qt.viewer_phase_style"))
        self.phase_height_label.setText(tr("text.cif_height"))
        self.overlay_single_check.setText(tr("text.cif_phases_on_one_line"))
        self.overlay_height_label.setText(tr("text.cif_line_height"))
        self.radiation_selector.retranslate()
        self.anomalous_check.retranslate()
        self.phase_scan_controls.retranslate()
        for dialog in self._peak_table_dialogs.values():
            dialog.retranslate()
        for dialog in self._indexing_dialogs.values():
            dialog.retranslate()
        if self.pyqtgraph_plot is not None:
            self.pyqtgraph_plot.retranslate()

        current_x_display = self.viewer_state.plot.x_display_mode
        self.x_display_combo.blockSignals(True)
        self.x_display_combo.clear()
        self.x_display_combo.addItem("2θ", "angle")
        self.x_display_combo.addItem("d, Å", "d")
        self.x_display_combo.setCurrentIndex(
            max(0, self.x_display_combo.findData(current_x_display))
        )
        self.x_display_combo.blockSignals(False)
        self._populate_display_wavelengths()
        self._update_x_display_controls()

        current_scale = self.viewer_state.plot.intensity_scale
        self.scale_combo.blockSignals(True)
        self.scale_combo.clear()
        for key, code in (
            ("text.linear", "linear"),
            ("text.logarithmic", "log"),
            ("text.square_root", "sqrt"),
            ("text.square", "square"),
        ):
            self.scale_combo.addItem(tr(key), code)
        index = self.scale_combo.findData(current_scale)
        self.scale_combo.setCurrentIndex(max(0, index))
        self.scale_combo.blockSignals(False)
        current_layout = self.viewer_state.plot.phase_layout
        self.phase_layout_combo.blockSignals(True)
        self.phase_layout_combo.clear()
        self.phase_layout_combo.addItem(tr("text.overlay"), "overlay")
        self.phase_layout_combo.addItem(tr("text.separate"), "separate")
        self.phase_layout_combo.setCurrentIndex(
            max(0, self.phase_layout_combo.findData(current_layout))
        )
        self.phase_layout_combo.blockSignals(False)

        current_style = self.viewer_state.plot.phase_style
        self.phase_style_combo.blockSignals(True)
        self.phase_style_combo.clear()
        self.phase_style_combo.addItem(tr("text.sticks"), "sticks")
        self.phase_style_combo.addItem(tr("text.profile"), "profile")
        self.phase_style_combo.setCurrentIndex(
            max(0, self.phase_style_combo.findData(current_style))
        )
        self.phase_style_combo.blockSignals(False)
        for edit in (self.x_min_edit, self.x_max_edit, self.y_min_edit, self.y_max_edit):
            edit.setPlaceholderText(tr("text.auto"))
        self._refresh_tree()
        self._update_phase_controls()
        self._update_x_display_controls()
        self._update_buttons()
        self._load_processing_controls(self._selected_item())
        self._refresh_selection_info()
        self._draw(preserve_view=True)
