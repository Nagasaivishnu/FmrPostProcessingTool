"""
gui/processing_tab.py

Tab 2: Processing Settings.

Groups for:
  A. Background processing method
  B. Signal conditioning (DC offset removal, detrend, Savitzky-Golay)
  C. Signal enhancement (exponential / logarithmic / gamma)
  D. Absorption / derivative calculation method

Plus "Preview Processing" (single dataset, single frequency, quick look)
and "Process All Datasets" (runs the full pipeline over every loaded
experiment and stores results in app_state.processed).
"""

from __future__ import annotations

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QGroupBox, QHBoxLayout, QLabel, QMessageBox, QProgressDialog,
    QPushButton, QRadioButton, QScrollArea, QSpinBox, QVBoxLayout, QWidget,
)

from gui.app_state import FIELD_UNITS, rescale_field_spin
from processing.dataset_processor import (
    _primary_and_background, fit_output, fit_record, process_dataset,
)
from processing.preprocessing import preprocess_trace, validate_savgol
from utils.exporters import export_lorentz_fits

METHOD_STANDARD = "Standard (conditioning + output quantity)"
METHOD_FIT = "Lorentzian-derivative fit (per sweep)"
FIT_RANGES = [
    ("Positive fields only", "positive"),
    ("Negative fields only", "negative"),
    ("Whole sweep", "whole"),
    ("Display field range (section E)", "display"),
]
from plotting.mpl_canvas import MplCanvas


class ProcessingTab(QWidget):

    def __init__(self, app_state, parent=None):
        super().__init__(parent)
        self.app_state = app_state
        self._build_ui()
        self.app_state.display_range_changed.connect(self._apply_ranges_to_preview)
        self.app_state.field_unit_changed.connect(self._on_field_unit_changed)
        self.app_state.datasets_changed.connect(self._refresh_preview_choices)
        self._on_method_changed()

    # ------------------------------------------------------------------ UI

    def _build_ui(self):
        root = QHBoxLayout(self)

        left = QVBoxLayout()
        left.addWidget(self._build_method_group())
        left.addWidget(self._build_background_group())
        left.addWidget(self._build_conditioning_group())
        left.addWidget(self._build_enhancement_group())
        left.addWidget(self._build_quantity_group())
        self.fit_group = self._build_fit_group()
        left.addWidget(self.fit_group)
        left.addWidget(self._build_display_range_group())
        left.addLayout(self._build_action_buttons())
        left.addStretch(1)

        inner = QWidget()
        inner.setLayout(left)
        left_widget = QScrollArea()  # controls are taller than most screens
        left_widget.setWidget(inner)
        left_widget.setWidgetResizable(True)
        left_widget.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        left_widget.setFixedWidth(min(max(inner.minimumSizeHint().width() + 24, 400), 480))

        right = QVBoxLayout()
        pick = QHBoxLayout()
        pick.addWidget(QLabel("Preview dataset:"))
        self.preview_dataset_combo = QComboBox()
        self.preview_dataset_combo.currentIndexChanged.connect(self._refresh_preview_freqs)
        pick.addWidget(self.preview_dataset_combo, stretch=1)
        pick.addWidget(QLabel("Frequency (GHz):"))
        self.preview_freq_combo = QComboBox()
        self.preview_freq_combo.setMinimumWidth(90)
        pick.addWidget(self.preview_freq_combo)
        prev_btn = QPushButton("Preview")
        prev_btn.clicked.connect(self._preview_processing)
        pick.addWidget(prev_btn)
        right.addLayout(pick)
        self.preview_canvas = MplCanvas(figsize=(6, 4.5))
        right.addWidget(self.preview_canvas)
        self.preview_info = QLabel("")
        self.preview_info.setWordWrap(True)
        self.preview_info.setStyleSheet("color: #333;")
        right.addWidget(self.preview_info)

        root.addWidget(left_widget)
        root.addLayout(right, stretch=1)

    def _build_method_group(self) -> QGroupBox:
        group = QGroupBox("Processing Method")
        layout = QVBoxLayout(group)
        self.method_combo = QComboBox()
        self.method_combo.addItems([METHOD_STANDARD, METHOD_FIT])
        self.method_combo.setToolTip(
            "Lorentzian-derivative fit: each sweep is fitted with N derivative "
            "Lorentzians + a straight baseline; plots use the absorption "
            "rebuilt from the fit (or the clean fitted derivative).")
        self.method_combo.currentIndexChanged.connect(self._on_method_changed)
        layout.addWidget(self.method_combo)
        return group

    def _build_fit_group(self) -> QGroupBox:
        group = QGroupBox("F. Lorentzian-Derivative Fit")
        layout = QFormLayout(group)

        formula = QLabel(
            "y = c\u2080 + c\u2081H + \u03a3 A[cos\u03c6\u00b7(\u22122x) + "
            "sin\u03c6\u00b7(1\u2212x\u00b2)] / (1+x\u00b2)\u00b2,  "
            "x = (H\u2212H\u1d63)/\u0393,  FWHM = 2\u0393")
        formula.setWordWrap(True)
        formula.setStyleSheet("color: #333; font-style: italic;")
        layout.addRow(formula)

        self.fit_range_combo = QComboBox()
        for text, mode in FIT_RANGES:
            self.fit_range_combo.addItem(text, mode)
        self.fit_range_combo.setToolTip(
            "Bipolar sweeps (-H..+H) contain every resonance twice; fit one sign. "
            "'Display field range' uses the Min/Max Field set in section E "
            "(e.g. to leave out a background line at high field).")
        self.fit_range_combo.currentIndexChanged.connect(self._sync_settings)
        layout.addRow("Fit field range:", self.fit_range_combo)

        self.fit_peaks_spin = QSpinBox()
        self.fit_peaks_spin.setRange(1, 6)
        self.fit_peaks_spin.setValue(self.app_state.settings.fit_max_peaks)
        self.fit_peaks_spin.setToolTip("Each sweep is fitted with 0..N peaks; the "
                                       "count with the lowest BIC is kept.")
        layout.addRow("Max peaks per sweep:", self.fit_peaks_spin)

        self.fit_phase_checkbox = QCheckBox("Allow absorption/dispersion mixing (phase \u03c6)")
        self.fit_phase_checkbox.setChecked(self.app_state.settings.fit_use_phase)
        layout.addRow(self.fit_phase_checkbox)

        f = self.app_state.field_factor
        self.fit_fwhm_spin = QDoubleSpinBox()
        self.fit_fwhm_spin.setRange(0.0, 10.0 * f)
        self.fit_fwhm_spin.setDecimals(5)
        self.fit_fwhm_spin.setSingleStep(0.005 * f)
        self.fit_fwhm_spin.setValue(self.app_state.settings.fit_max_fwhm_T * f)
        self.fit_fwhm_spin.setToolTip("Peaks wider than this FWHM are rejected "
                                      "(0.06 T = 600 Oe).")
        self.fit_fwhm_label = QLabel()
        layout.addRow(self.fit_fwhm_label, self.fit_fwhm_spin)

        self.fit_snr_spin = QDoubleSpinBox()
        self.fit_snr_spin.setRange(0.5, 100.0)
        self.fit_snr_spin.setDecimals(1)
        self.fit_snr_spin.setValue(self.app_state.settings.fit_min_snr)
        self.fit_snr_spin.setToolTip("Peaks whose peak-to-peak height is below "
                                     "this many times the noise are rejected.")
        layout.addRow("Min peak / noise:", self.fit_snr_spin)

        self.fit_edge_spin = QDoubleSpinBox()
        self.fit_edge_spin.setRange(0.0, 20.0)
        self.fit_edge_spin.setDecimals(1)
        self.fit_edge_spin.setSuffix(" % of sweep")
        self.fit_edge_spin.setValue(self.app_state.settings.fit_edge_frac * 100)
        self.fit_edge_spin.setToolTip("Peaks this close to either end of the "
                                      "sweep are rejected.")
        layout.addRow("Edge margin:", self.fit_edge_spin)

        self.fit_out_abs_radio = QRadioButton("Absorption from fit (phase-corrected Lorentzians)")
        self.fit_out_deriv_radio = QRadioButton("Fitted derivative (baseline removed)")
        self.fit_out_abs_radio.setChecked(True)
        layout.addRow(QLabel("Output for plots:"))
        layout.addRow(self.fit_out_abs_radio)
        layout.addRow(self.fit_out_deriv_radio)

        export_btn = QPushButton("Export Fit Table (Hr, FWHM, ...)...")
        export_btn.setToolTip("Every fitted peak of every processed dataset: "
                              "Hr, FWHM, dH_pp, amplitude, phase, heights, area")
        export_btn.clicked.connect(self._export_fit_table)
        layout.addRow(export_btn)

        for w in (self.fit_peaks_spin, self.fit_fwhm_spin, self.fit_snr_spin,
                  self.fit_edge_spin):
            w.valueChanged.connect(self._sync_settings)
        for w in (self.fit_phase_checkbox, self.fit_out_abs_radio, self.fit_out_deriv_radio):
            w.toggled.connect(self._sync_settings)
        self._update_fit_unit_label()
        return group

    def _update_fit_unit_label(self):
        self.fit_fwhm_label.setText(f"Max FWHM ({self.app_state.field_unit}):")

    def _fit_on(self) -> bool:
        return self.method_combo.currentText() == METHOD_FIT

    def _on_method_changed(self, *_args):
        fit = self._fit_on()
        self.fit_group.setVisible(fit)
        self.quantity_group.setEnabled(not fit)
        # The fit has its own baseline; DC removal / detrend don't apply.
        self.dc_checkbox.setEnabled(not fit)
        self.detrend_checkbox.setEnabled(not fit)
        self._sync_settings()

    def _build_background_group(self) -> QGroupBox:
        group = QGroupBox("A. Background Processing")
        layout = QVBoxLayout(group)
        layout.addWidget(QLabel("Method (used only if Background Subtraction is enabled in Tab 1):"))

        self.bg_direct_radio = QRadioButton("Direct subtraction")
        self.bg_normalized_radio = QRadioButton("Normalized subtraction")
        self.bg_division_radio = QRadioButton("Division")
        self.bg_direct_radio.setChecked(True)

        for rb in (self.bg_direct_radio, self.bg_normalized_radio, self.bg_division_radio):
            rb.toggled.connect(self._sync_settings)
            layout.addWidget(rb)

        return group

    def _build_conditioning_group(self) -> QGroupBox:
        group = QGroupBox("B. Signal Conditioning")
        layout = QVBoxLayout(group)

        self.dc_checkbox = QCheckBox("Remove DC Offset  (signal - mean(signal))")
        self.dc_checkbox.setChecked(True)
        self.dc_checkbox.toggled.connect(self._sync_settings)
        layout.addWidget(self.dc_checkbox)

        self.detrend_checkbox = QCheckBox("Detrend  (scipy.signal.detrend)")
        self.detrend_checkbox.toggled.connect(self._sync_settings)
        layout.addWidget(self.detrend_checkbox)

        self.savgol_checkbox = QCheckBox("Apply Savitzky-Golay Filter")
        self.savgol_checkbox.toggled.connect(self._sync_settings)
        layout.addWidget(self.savgol_checkbox)

        savgol_form = QFormLayout()
        self.savgol_window_spin = QSpinBox()
        self.savgol_window_spin.setRange(3, 9999)
        self.savgol_window_spin.setSingleStep(2)
        self.savgol_window_spin.setValue(11)
        self.savgol_window_spin.valueChanged.connect(self._sync_settings)

        self.savgol_poly_spin = QSpinBox()
        self.savgol_poly_spin.setRange(0, 9998)
        self.savgol_poly_spin.setValue(3)
        self.savgol_poly_spin.valueChanged.connect(self._sync_settings)

        savgol_form.addRow("Window Length:", self.savgol_window_spin)
        savgol_form.addRow("Polynomial Order:", self.savgol_poly_spin)
        layout.addLayout(savgol_form)

        self.savgol_warning_label = QLabel("")
        self.savgol_warning_label.setStyleSheet("color: #b00020;")
        layout.addWidget(self.savgol_warning_label)

        return group

    def _build_enhancement_group(self) -> QGroupBox:
        group = QGroupBox("C. Signal Enhancement")
        layout = QVBoxLayout(group)

        self.enhance_checkbox = QCheckBox("Exponentialize / Enhance Data (for better visibility)")
        self.enhance_checkbox.toggled.connect(self._sync_settings)
        layout.addWidget(self.enhance_checkbox)

        self.enhance_combo = QComboBox()
        self.enhance_combo.addItems(["Exponential", "Logarithmic", "Gamma"])
        self.enhance_combo.currentIndexChanged.connect(self._sync_settings)
        layout.addWidget(self.enhance_combo)

        form = QFormLayout()
        self.enhance_scale_spin = QDoubleSpinBox()
        self.enhance_scale_spin.setRange(0.001, 1000.0)
        self.enhance_scale_spin.setValue(1.0)
        self.enhance_scale_spin.setSingleStep(0.1)
        self.enhance_scale_spin.valueChanged.connect(self._sync_settings)
        form.addRow("Scale Factor:", self.enhance_scale_spin)

        self.gamma_spin = QDoubleSpinBox()
        self.gamma_spin.setRange(0.01, 10.0)
        self.gamma_spin.setValue(0.5)
        self.gamma_spin.setSingleStep(0.05)
        self.gamma_spin.valueChanged.connect(self._sync_settings)
        form.addRow("Gamma Value:", self.gamma_spin)

        layout.addLayout(form)
        return group

    def _build_quantity_group(self) -> QGroupBox:
        group = QGroupBox("D. Output Quantity")
        self.quantity_group = group
        layout = QVBoxLayout(group)

        self.raw_radio = QRadioButton("Raw Signal")
        self.absorption_radio = QRadioButton("Absorption (cumulative integral)")
        self.first_deriv_radio = QRadioButton("First Derivative")
        self.second_deriv_radio = QRadioButton("Second Derivative")
        self.absorption_radio.setChecked(True)

        for rb in (self.raw_radio, self.absorption_radio, self.first_deriv_radio, self.second_deriv_radio):
            rb.toggled.connect(self._sync_settings)
            layout.addWidget(rb)

        return group

    def _build_display_range_group(self) -> QGroupBox:
        """Global frequency/field display ranges applied to the plots in
        every tab (Heatmap, Sections, Peak Analysis, and this preview).
        Each range is independently enabled; when off, that axis auto-scales.
        """
        group = QGroupBox("E. Field Unit && Display Ranges (applied to all tabs)")
        layout = QFormLayout(group)

        self.field_unit_combo = QComboBox()
        self.field_unit_combo.addItems(list(FIELD_UNITS.keys()))
        self.field_unit_combo.setCurrentText(self.app_state.field_unit)
        self.field_unit_combo.setToolTip(
            "Unit for magnetic field in every plot, input and export "
            "(1 T = 1000 mT = 10000 Oe). Raw files are read in tesla.")
        self.field_unit_combo.currentTextChanged.connect(self.app_state.set_field_unit)
        layout.addRow("Field unit:", self.field_unit_combo)

        self.freq_range_checkbox = QCheckBox("Limit frequency range (GHz)")
        self.freq_range_checkbox.toggled.connect(self._on_display_range_changed)
        layout.addRow(self.freq_range_checkbox)

        self.freq_min_spin = QDoubleSpinBox()
        self.freq_min_spin.setRange(0.0, 1000.0)
        self.freq_min_spin.setDecimals(3)
        self.freq_min_spin.setValue(2.0)
        self.freq_min_spin.setEnabled(False)
        self.freq_min_spin.valueChanged.connect(self._on_display_range_changed)
        self.freq_max_spin = QDoubleSpinBox()
        self.freq_max_spin.setRange(0.0, 1000.0)
        self.freq_max_spin.setDecimals(3)
        self.freq_max_spin.setValue(10.0)
        self.freq_max_spin.setEnabled(False)
        self.freq_max_spin.valueChanged.connect(self._on_display_range_changed)
        layout.addRow("Min Frequency:", self.freq_min_spin)
        layout.addRow("Max Frequency:", self.freq_max_spin)

        self.field_range_checkbox = QCheckBox("Limit field range")
        self.field_range_checkbox.toggled.connect(self._on_display_range_changed)
        layout.addRow(self.field_range_checkbox)

        self.field_min_spin = QDoubleSpinBox()
        self.field_min_spin.setRange(-1e6, 1e6)
        self.field_min_spin.setDecimals(6)
        self.field_min_spin.setSingleStep(0.01)
        self.field_min_spin.setValue(0.0)
        self.field_min_spin.setEnabled(False)
        self.field_min_spin.valueChanged.connect(self._on_display_range_changed)
        self.field_max_spin = QDoubleSpinBox()
        self.field_max_spin.setRange(-1e6, 1e6)
        self.field_max_spin.setDecimals(6)
        self.field_max_spin.setSingleStep(0.01)
        self.field_max_spin.setValue(0.3)
        self.field_max_spin.setEnabled(False)
        self.field_max_spin.valueChanged.connect(self._on_display_range_changed)
        self.field_min_label = QLabel()
        self.field_max_label = QLabel()
        self._update_field_labels()
        layout.addRow(self.field_min_label, self.field_min_spin)
        layout.addRow(self.field_max_label, self.field_max_spin)

        return group

    def _update_field_labels(self):
        unit = self.app_state.field_unit
        self.field_min_label.setText(f"Min Field ({unit}):")
        self.field_max_label.setText(f"Max Field ({unit}):")

    def _on_field_unit_changed(self, ratio: float):
        """Convert the field-range numbers to the new unit (app_state has
        already rescaled its stored range) and relabel the preview axis."""
        if self.field_unit_combo.currentText() != self.app_state.field_unit:
            self.field_unit_combo.blockSignals(True)
            self.field_unit_combo.setCurrentText(self.app_state.field_unit)
            self.field_unit_combo.blockSignals(False)
        rescale_field_spin(self.field_min_spin, ratio)
        rescale_field_spin(self.field_max_spin, ratio)
        rescale_field_spin(self.fit_fwhm_spin, ratio)
        self._update_fit_unit_label()
        self._update_field_labels()
        if self.preview_canvas.figure.axes and self.preview_freq_combo.count():
            self._preview_processing()  # redraw in the new unit

    def _on_display_range_changed(self, *_args):
        """Enable/disable the spinboxes to match their checkboxes, push the
        ranges into app_state, and notify all tabs (which re-apply them).
        """
        freq_on = self.freq_range_checkbox.isChecked()
        self.freq_min_spin.setEnabled(freq_on)
        self.freq_max_spin.setEnabled(freq_on)
        field_on = self.field_range_checkbox.isChecked()
        self.field_min_spin.setEnabled(field_on)
        self.field_max_spin.setEnabled(field_on)

        freq_range = None
        if freq_on:
            lo, hi = self.freq_min_spin.value(), self.freq_max_spin.value()
            if hi > lo:
                freq_range = (lo, hi)

        field_range = None
        if field_on:
            lo, hi = self.field_min_spin.value(), self.field_max_spin.value()
            if hi > lo:
                field_range = (lo, hi)

        self.app_state.set_display_ranges(freq_range, field_range)

    def _build_action_buttons(self) -> QHBoxLayout:
        layout = QHBoxLayout()
        process_btn = QPushButton("Process All Datasets")
        process_btn.clicked.connect(self._process_all)
        layout.addWidget(process_btn)
        return layout

    # --------------------------------------------------------- settings sync

    def _sync_settings(self, *_args):
        """Push every widget's current value into app_state.settings, and
        validate the Savitzky-Golay parameters live.
        """
        s = self.app_state.settings

        if self.bg_normalized_radio.isChecked():
            s.background_method = "normalized"
        elif self.bg_division_radio.isChecked():
            s.background_method = "division"
        else:
            s.background_method = "direct"

        s.remove_dc = self.dc_checkbox.isChecked()
        s.detrend = self.detrend_checkbox.isChecked()
        s.apply_savgol = self.savgol_checkbox.isChecked()
        s.savgol_window = self.savgol_window_spin.value()
        s.savgol_polyorder = self.savgol_poly_spin.value()

        if self.enhance_checkbox.isChecked():
            s.enhance_method = self.enhance_combo.currentText().lower()
        else:
            s.enhance_method = "none"
        s.enhance_scale = self.enhance_scale_spin.value()
        s.gamma_value = self.gamma_spin.value()

        if self.raw_radio.isChecked():
            s.output_quantity = "raw"
        elif self.first_deriv_radio.isChecked():
            s.output_quantity = "first_derivative"
        elif self.second_deriv_radio.isChecked():
            s.output_quantity = "second_derivative"
        else:
            s.output_quantity = "absorption"

        if hasattr(self, "method_combo"):
            s.processing_method = "lorentz_fit" if self._fit_on() else "standard"
        if hasattr(self, "fit_peaks_spin"):
            s.fit_max_peaks = self.fit_peaks_spin.value()
            s.fit_use_phase = self.fit_phase_checkbox.isChecked()
            s.fit_max_fwhm_T = self.fit_fwhm_spin.value() / self.app_state.field_factor
            s.fit_min_snr = self.fit_snr_spin.value()
            s.fit_edge_frac = self.fit_edge_spin.value() / 100.0
            s.fit_output = ("fitted_derivative" if self.fit_out_deriv_radio.isChecked()
                            else "absorption")
            mode = self.fit_range_combo.currentData()
            s.fit_hmin_T = s.fit_hmax_T = None
            if mode == "display":
                if self.app_state.field_range is not None:
                    lo, hi = self.app_state.field_range
                    s.fit_hmin_T = lo / self.app_state.field_factor
                    s.fit_hmax_T = hi / self.app_state.field_factor
                    s.fit_range_mode = "custom"
                else:
                    s.fit_range_mode = "whole"
            else:
                s.fit_range_mode = mode

        err = validate_savgol(s.savgol_window, s.savgol_polyorder)
        self.savgol_warning_label.setText(err or "")

    # -------------------------------------------------------------- actions

    def _validated_settings_or_warn(self) -> bool:
        self._sync_settings()
        s = self.app_state.settings
        if s.apply_savgol:
            err = validate_savgol(s.savgol_window, s.savgol_polyorder)
            if err:
                QMessageBox.warning(self, "Invalid Savitzky-Golay settings", err)
                return False
        return True

    # ------------------------------------------------------------- preview

    def _refresh_preview_choices(self):
        prev = self.preview_dataset_combo.currentText()
        self.preview_dataset_combo.blockSignals(True)
        self.preview_dataset_combo.clear()
        for idx, e in enumerate(self.app_state.experiments):
            if e.dataset is not None:
                self.preview_dataset_combo.addItem(e.label, idx)
        k = self.preview_dataset_combo.findText(prev)
        if k >= 0:
            self.preview_dataset_combo.setCurrentIndex(k)
        self.preview_dataset_combo.blockSignals(False)
        self._refresh_preview_freqs()

    def _preview_entry(self):
        idx = self.preview_dataset_combo.currentData()
        if idx is None or not (0 <= idx < len(self.app_state.experiments)):
            return None
        e = self.app_state.experiments[idx]
        return e if e.dataset is not None else None

    def _refresh_preview_freqs(self, *_args):
        prev = self.preview_freq_combo.currentText()
        self.preview_freq_combo.clear()
        entry = self._preview_entry()
        if entry is None:
            return
        freqs = entry.dataset.sorted_frequencies
        self.preview_freq_combo.addItems([f"{f:g}" for f in freqs])
        k = self.preview_freq_combo.findText(prev)
        self.preview_freq_combo.setCurrentIndex(k if k >= 0 else len(freqs) // 2)

    def _preview_processing(self):
        if not self._validated_settings_or_warn():
            return
        if self.preview_dataset_combo.count() == 0:
            self._refresh_preview_choices()
        entry = self._preview_entry()
        if entry is None or self.preview_freq_combo.count() == 0:
            QMessageBox.information(self, "No data", "Load at least one experimental dataset in Tab 1 first.")
            return
        freqs = entry.dataset.sorted_frequencies
        freq = freqs[self.preview_freq_combo.currentIndex()]
        record = entry.dataset.records[freq]
        s = self.app_state.settings
        f = self.app_state.field_factor
        H = np.asarray(record.H_field, float)
        order = np.argsort(H)

        self.preview_canvas.figure.clear()
        ax = self.preview_canvas.figure.add_subplot(111)
        ax.set_xlabel(self.app_state.field_axis_label())
        ax.set_title(f"{entry.label} @ {freq:g} GHz (preview)")
        ax.grid(alpha=0.3)

        try:
            if self._fit_on():
                signal, fit = fit_record(record, s)
                self._draw_fit_preview(ax, H[order], signal[order], fit, f)
            else:
                primary, bg_H, bg_signal = _primary_and_background(record, s)
                out = preprocess_trace(record.H_field, primary, s,
                                       bg_H_field=bg_H, bg_signal=bg_signal)
                ax.plot(H[order] * f, np.asarray(out)[order], color="#3366cc")
                ax.set_ylabel(s.output_quantity.replace("_", " ").title())
                self.preview_info.setText("")
        except Exception as exc:
            QMessageBox.warning(self, "Preview failed", str(exc))
            return

        self.app_state.apply_ranges_to_axes(ax, x_kind="field")
        self.preview_canvas.figure.tight_layout()
        self.preview_canvas.draw()

    def _draw_fit_preview(self, ax, H, signal, fit, f):
        """Data, total fit, each peak, and the absorption rebuilt from it."""
        Hu = H * f
        dense = np.linspace(H.min(), H.max(), 2000)
        ax.plot(Hu, signal, ".", color="0.55", markersize=2.5, label="data")
        if fit.success and getattr(fit, "h_range", None):
            ax.axvspan(fit.h_range[0] * f, fit.h_range[1] * f, color="#ffd54f",
                       alpha=0.12, lw=0, label="fitted range")
            dense = np.linspace(fit.h_range[0], fit.h_range[1], 2000)
        if fit.success:
            ax.plot(dense * f, fit.derivative(dense), color="#d62728", lw=1.6,
                    label=f"fit ({fit.n_peaks} peak{'s' if fit.n_peaks != 1 else ''})")
            colors = ["#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2"]
            for i, p in enumerate(fit.peaks):
                ax.plot(dense * f, fit.baseline(dense) + p.derivative(dense), "--",
                        color=colors[i % len(colors)], lw=1.0, label=f"peak {i + 1}")
                ax.axvline(p.Hr * f, color=colors[i % len(colors)], lw=0.6, alpha=0.6)
            ax2 = ax.twinx()
            ax2.fill_between(dense * f, fit.absorption(dense), color="#1f77b4",
                             alpha=0.12, lw=0)
            ax2.plot(dense * f, fit.absorption(dense), color="#1f77b4", lw=1.0, alpha=0.7)
            ax2.set_ylabel("Absorption from fit", color="#1f77b4")
            ax2.set_ylim(bottom=0)
        ax.set_ylabel("Lock-in signal (derivative)")
        ax.legend(fontsize=8, loc="upper right")

        u = self.app_state.field_unit
        if fit.success and fit.peaks:
            lines = [f"{fit.n_peaks} peak(s) chosen by BIC, R\u00b2 = {fit.r2:.4f}:"]
            for i, p in enumerate(fit.peaks):
                lines.append(f"  Peak {i + 1}: Hr = {p.Hr * f:.5g} {u}, "
                             f"FWHM = {p.fwhm * f:.4g} {u} (dH_pp = {p.dH_pp * f:.4g} {u}), "
                             f"\u03c6 = {np.degrees(p.phi):.1f}\u00b0, "
                             f"pp height = {p.pp_height:.3g}")
            self.preview_info.setText("\n".join(lines))
        else:
            self.preview_info.setText("No peak passed the checks in this sweep "
                                      f"({fit.message}).")

    def _apply_ranges_to_preview(self):
        """Re-apply the global display ranges to the existing preview axes
        (if any) when the ranges change, without reprocessing."""
        axes = self.preview_canvas.figure.axes
        if not axes:
            return
        self.app_state.apply_ranges_to_axes(axes[0], x_kind="field")
        self.preview_canvas.draw()

    def _export_fit_table(self):
        fitted = {k: r for k, r in self.app_state.processed.items()
                  if getattr(r, "lorentz_fits", None)}
        if not fitted:
            QMessageBox.information(
                self, "No fits yet",
                "Choose 'Lorentzian-derivative fit' and press 'Process All Datasets' first.")
            return
        path, _filter = QFileDialog.getSaveFileName(
            self, "Export Lorentzian Fit Table", "lorentz_fits.csv",
            "CSV (*.csv);;Text (*.txt);;Excel (*.xlsx)")
        if not path:
            return
        fmt = "excel" if path.lower().endswith(".xlsx") else (
            "txt" if path.lower().endswith(".txt") else "csv")
        try:
            export_lorentz_fits(fitted, path, fmt=fmt, field_unit=self.app_state.field_unit)
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))
            return
        QMessageBox.information(self, "Export complete", f"Fit table exported to:\n{path}")

    def _process_all(self):
        if not self._validated_settings_or_warn():
            return

        loaded = [e for e in self.app_state.experiments if e.dataset is not None]
        if not loaded:
            QMessageBox.information(self, "No data", "Load at least one experimental dataset in Tab 1 first.")
            return

        self.app_state.processed.clear()
        all_warnings = []
        dlg = None
        if self._fit_on():
            total = sum(len(e.dataset.sorted_frequencies) for e in loaded)
            dlg = QProgressDialog("Fitting sweeps...", "Cancel", 0, total, self)
            dlg.setWindowModality(Qt.WindowModal)
            dlg.setMinimumDuration(300)
            dlg.setWindowTitle("Lorentzian fit")
        done_before = 0
        for entry in loaded:
            def progress(done, _total, base=done_before, label=entry.label):
                if dlg is not None:
                    dlg.setValue(base + done)
                    dlg.setLabelText(f"Fitting {label}: {done}/{_total} sweeps")
                    QApplication.processEvents()
            if dlg is not None and dlg.wasCanceled():
                all_warnings.append("Cancelled: not all datasets were processed.")
                break
            result = self.app_state.apply_field_unit(
                process_dataset(entry.dataset, self.app_state.settings,
                                progress=progress))
            done_before += len(entry.dataset.sorted_frequencies)
            result.label = entry.label
            self.app_state.processed[entry.label] = result
            all_warnings.extend(f"[{entry.label}] {w}" for w in result.warnings)
        if dlg is not None:
            dlg.setValue(dlg.maximum())

        self.app_state.processed_changed.emit()

        msg = f"Processed {len(loaded)} dataset(s)."
        if all_warnings:
            msg += "\n\nWarnings:\n" + "\n".join(all_warnings[:30])
            QMessageBox.warning(self, "Processing complete (with warnings)", msg)
        else:
            QMessageBox.information(self, "Processing complete", msg)
