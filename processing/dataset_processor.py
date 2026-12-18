"""
processing/dataset_processor.py

Ties together loader.Dataset + preprocessing.PreprocessSettings to produce
a fully processed 2D dataset (field x frequency x intensity), ready for
heatmap plotting, slicing, and export.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .loader import Dataset
from .preprocessing import PreprocessSettings, enhance_signal, preprocess_trace


@dataclass
class ProcessedDataset:
    """Result of running the preprocessing pipeline over an entire
    experimental Dataset.

    ``processed`` maps frequency -> 1D processed trace (same length as the
    corresponding H_field array for that frequency).
    """

    label: str
    sorted_frequencies: List[float] = field(default_factory=list)
    H_field_by_freq: Dict[float, np.ndarray] = field(default_factory=dict)
    processed: Dict[float, np.ndarray] = field(default_factory=dict)
    # Lorentzian-derivative fit per frequency (only for the "lorentz_fit"
    # processing method); field-valued parameters are in the current unit.
    lorentz_fits: Dict[float, "object"] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def common_field_grid(self, n_points: Optional[int] = None) -> np.ndarray:
        """Build a common field axis spanning the intersection of all
        per-frequency field ranges, used for the 2D heatmap matrix.
        """
        if not self.sorted_frequencies:
            return np.array([])

        mins, maxs, lengths = [], [], []
        for freq in self.sorted_frequencies:
            H = self.H_field_by_freq[freq]
            mins.append(np.min(H))
            maxs.append(np.max(H))
            lengths.append(len(H))

        common_min = max(mins)
        common_max = min(maxs)
        if n_points is None:
            n_points = int(np.median(lengths))
        if common_min >= common_max:
            # Field ranges don't overlap meaningfully - fall back to the
            # full span of the first trace rather than crashing.
            first = self.H_field_by_freq[self.sorted_frequencies[0]]
            return np.linspace(np.min(first), np.max(first), n_points)
        return np.linspace(common_min, common_max, n_points)

    def as_matrix(self, field_grid: Optional[np.ndarray] = None):
        """Interpolate every frequency's trace onto a common field grid and
        stack into a 2D matrix of shape (n_frequencies, n_field_points).

        Returns (field_grid, freq_array, matrix).
        """
        if field_grid is None:
            field_grid = self.common_field_grid()

        matrix = np.zeros((len(self.sorted_frequencies), len(field_grid)))
        for i, freq in enumerate(self.sorted_frequencies):
            H = self.H_field_by_freq[freq]
            sig = self.processed[freq]
            order = np.argsort(H)
            matrix[i, :] = np.interp(field_grid, H[order], sig[order])

        return field_grid, np.array(self.sorted_frequencies), matrix

    def scale_field(self, factor: float) -> None:
        """Convert every field value (sweeps and fit parameters) to a new
        unit. New arrays are made so raw loaded data are never modified."""
        if factor == 1.0:
            return
        self.H_field_by_freq = {k: np.asarray(v, dtype=float) * factor
                                for k, v in self.H_field_by_freq.items()}
        for fit in self.lorentz_fits.values():
            fit.scale_field(factor)

    def nearest_frequency(self, target: float) -> Optional[float]:
        if not self.sorted_frequencies:
            return None
        arr = np.array(self.sorted_frequencies)
        return float(arr[np.argmin(np.abs(arr - target))])

    def field_slice_at_frequency(self, target_freq: float):
        """Return (H_field, processed_signal, actual_frequency) for the
        frequency nearest to ``target_freq``.
        """
        freq = self.nearest_frequency(target_freq)
        if freq is None:
            return None, None, None
        return self.H_field_by_freq[freq], self.processed[freq], freq

    def frequency_slice_at_field(self, target_field: float):
        """Return (frequencies, signal_at_field, actual_field) by taking,
        for every frequency, the processed value nearest to
        ``target_field`` on that frequency's own field axis.
        """
        if not self.sorted_frequencies:
            return None, None, None

        freqs = np.array(self.sorted_frequencies)
        values = np.zeros_like(freqs, dtype=float)
        actual_fields = np.zeros_like(freqs, dtype=float)

        for i, freq in enumerate(self.sorted_frequencies):
            H = self.H_field_by_freq[freq]
            idx = int(np.argmin(np.abs(H - target_field)))
            values[i] = self.processed[freq][idx]
            actual_fields[i] = H[idx]

        actual_field = float(np.median(actual_fields))
        return freqs, values, actual_field


def process_dataset(dataset: Dataset, settings: PreprocessSettings,
                    progress=None) -> ProcessedDataset:
    """Run :func:`preprocessing.preprocess_trace` over every frequency in a
    loaded :class:`loader.Dataset`, returning a :class:`ProcessedDataset`.

    With ``settings.processing_method == "lorentz_fit"`` each sweep is
    instead fitted with derivative-Lorentzians (see :func:`_process_by_fit`).
    ``progress(done, total)`` is called after each frequency if given.
    """
    if settings.processing_method == "lorentz_fit":
        return _process_by_fit(dataset, settings, progress)

    result = ProcessedDataset(label=dataset.label)
    result.sorted_frequencies = list(dataset.sorted_frequencies)

    for freq in result.sorted_frequencies:
        record = dataset.records[freq]

        # Use whichever channel carries the larger swing as the primary
        # signal. This mirrors the X/Y "transform" idea from the original
        # script without baking in a specific lock-in convention.
        if np.ptp(record.voltage_y) > np.ptp(record.voltage_x):
            primary_signal = record.voltage_y
        else:
            primary_signal = record.voltage_x

        bg_H = None
        bg_signal = None
        if settings.use_background and record.bg_voltage_x is not None:
            bg_H = record.H_field  # background interpolated onto same axis downstream
            bg_signal = (record.bg_voltage_y
                         if np.ptp(record.bg_voltage_y) > np.ptp(record.bg_voltage_x)
                         else record.bg_voltage_x)

        try:
            processed = preprocess_trace(
                record.H_field, primary_signal, settings,
                bg_H_field=bg_H, bg_signal=bg_signal,
            )
        except Exception as exc:
            result.warnings.append(f"Failed to process {freq:g} GHz ({record.filename}): {exc}")
            continue

        result.H_field_by_freq[freq] = record.H_field
        result.processed[freq] = processed

    result.sorted_frequencies = sorted(result.processed.keys())
    return result


def _primary_and_background(record, settings):
    if np.ptp(record.voltage_y) > np.ptp(record.voltage_x):
        primary = record.voltage_y
    else:
        primary = record.voltage_x
    bg_H = bg_signal = None
    if settings.use_background and record.bg_voltage_x is not None:
        bg_H = record.H_field
        bg_signal = (record.bg_voltage_y
                     if np.ptp(record.bg_voltage_y) > np.ptp(record.bg_voltage_x)
                     else record.bg_voltage_x)
    return primary, bg_H, bg_signal


def fit_record(record, settings: PreprocessSettings, init_peaks=None):
    """Background-subtract (and optionally smooth) one sweep, then fit it.
    Returns (signal_used_for_fit, SweepFit). Fields in tesla."""
    from dataclasses import replace

    from .lorentz_fit import fit_sweep

    primary, bg_H, bg_signal = _primary_and_background(record, settings)
    # Same conditioning as the standard path, but no integration or
    # enhancement: the fit needs the raw derivative shape. The baseline is
    # part of the fit model, so DC removal / detrend are not needed.
    pre = replace(settings, output_quantity="raw", enhance_method="none",
                  remove_dc=False, detrend=False)
    signal = preprocess_trace(record.H_field, primary, pre,
                              bg_H_field=bg_H, bg_signal=bg_signal)
    fit = fit_sweep(record.H_field, signal, max_peaks=settings.fit_max_peaks,
                    max_fwhm=settings.fit_max_fwhm_T, min_snr=settings.fit_min_snr,
                    edge_frac=settings.fit_edge_frac, use_phase=settings.fit_use_phase,
                    init_peaks=init_peaks, h_window=settings.fit_window())
    return signal, fit


def fit_output(H, fit, settings: PreprocessSettings) -> np.ndarray:
    """The processed trace produced from a fit."""
    if settings.fit_output == "fitted_derivative":
        out = fit.derivative(H, with_baseline=False)
    else:
        out = fit.absorption(H)
    return enhance_signal(out, settings.enhance_method, settings.enhance_scale,
                          settings.gamma_value)


def _process_by_fit(dataset: Dataset, settings: PreprocessSettings,
                    progress=None) -> ProcessedDataset:
    """Fit every sweep, following peaks across frequency: start from the
    sweep with the clearest signal, then step up and down in frequency,
    using each fit as the starting guess for the next one."""
    result = ProcessedDataset(label=dataset.label)
    freqs = list(dataset.sorted_frequencies)
    if not freqs:
        return result

    # Clearest sweep = largest peak-to-peak / noise.
    def clarity(f):
        rec = dataset.records[f]
        y, _bh, _bs = _primary_and_background(rec, settings)
        y = np.asarray(y, float)
        d = np.diff(y)
        noise = np.median(np.abs(d - np.median(d))) / 0.6745 + 1e-30
        return np.ptp(y) / noise
    try:
        start = int(np.argmax([clarity(f) for f in freqs]))
    except Exception:
        start = len(freqs) // 2

    order = [(start, None)]
    order += [(i, i - 1) for i in range(start + 1, len(freqs))]
    order += [(i, i + 1) for i in range(start - 1, -1, -1)]

    fits = {}
    for done, (i, neighbour) in enumerate(order, start=1):
        freq = freqs[i]
        record = dataset.records[freq]
        init = None
        if neighbour is not None and freqs[neighbour] in fits:
            init = fits[freqs[neighbour]].peaks or None
        try:
            _signal, fit = fit_record(record, settings, init_peaks=init)
        except Exception as exc:
            result.warnings.append(f"Fit failed at {freq:g} GHz ({record.filename}): {exc}")
            fit = None
        if fit is not None and fit.success:
            fits[freq] = fit
            result.H_field_by_freq[freq] = record.H_field
            result.processed[freq] = fit_output(record.H_field, fit, settings)
            result.lorentz_fits[freq] = fit
        elif fit is not None:
            result.warnings.append(f"Fit failed at {freq:g} GHz: {fit.message}")
        if progress is not None:
            progress(done, len(order))

    result.sorted_frequencies = sorted(result.processed.keys())
    return result
