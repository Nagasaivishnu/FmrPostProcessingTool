"""
processing/lorentz_fit.py

Fit each FMR field sweep (lock-in derivative signal) with a sum of
derivative-Lorentzian peaks plus a straight baseline:

    y(H) = c0 + c1*H + sum_k  A_k * [ cos(phi_k) * (-2x) / (1+x^2)^2
                                     + sin(phi_k) * (1 - x^2) / (1+x^2)^2 ],
    x = (H - Hr_k) / G_k

  Hr  resonance field
  G   half width at half maximum (HWHM) of the absorption Lorentzian;
      FWHM = 2G, peak-to-peak width of the derivative dH_pp = 2G/sqrt(3)
  A   amplitude (signal units)
  phi absorption/dispersion mixing phase (0 = pure absorption derivative)

Integrating one term over H gives the absorption line it came from:
    A*G*[cos(phi)/(1+x^2) + sin(phi)*x/(1+x^2)]
The "phase-corrected absorption" used for plotting is |A|*G/(1+x^2): the
pure Lorentzian with the dispersion admixture and the baseline removed.

The number of peaks (0..max_peaks) is chosen per sweep by the Bayesian
Information Criterion (BIC), which rewards a good fit but penalises extra
peaks. Peaks weaker than min_snr x noise, wider than max_fwhm, or sitting
on the edge of the sweep are rejected. Starting values come from the
residual (largest remaining derivative feature) and, when given, from the
fit of the neighbouring frequency, so peaks are followed smoothly.

No Qt dependency: usable from scripts as well as the GUI.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

SQRT3 = math.sqrt(3.0)
# Peak-to-peak height of the unit derivative shape -2x/(1+x^2)^2.
_PP_UNIT = 2 * (2 / SQRT3) / (4 / 3) ** 2   # = 1.299...


@dataclass
class LorentzPeak:
    Hr: float
    G: float            # HWHM
    amp: float
    phi: float = 0.0

    @property
    def fwhm(self) -> float:
        return 2.0 * self.G

    @property
    def dH_pp(self) -> float:
        return 2.0 * self.G / SQRT3

    @property
    def pp_height(self) -> float:
        """Peak-to-peak height of the derivative signal."""
        return abs(self.amp) * _PP_UNIT

    @property
    def abs_height(self) -> float:
        """Height of the phase-corrected absorption Lorentzian."""
        return abs(self.amp) * self.G

    @property
    def area(self) -> float:
        """Area under the phase-corrected absorption Lorentzian."""
        return math.pi * abs(self.amp) * self.G * self.G

    def derivative(self, H):
        x = (np.asarray(H, float) - self.Hr) / self.G
        d = (1 + x * x) ** 2
        return self.amp * (math.cos(self.phi) * (-2 * x) / d
                           + math.sin(self.phi) * (1 - x * x) / d)

    def absorption(self, H):
        x = (np.asarray(H, float) - self.Hr) / self.G
        return abs(self.amp) * self.G / (1 + x * x)


@dataclass
class SweepFit:
    peaks: List[LorentzPeak] = field(default_factory=list)
    c0: float = 0.0
    c1: float = 0.0
    rss: float = float("nan")
    bic: float = float("nan")
    r2: float = float("nan")
    noise: float = float("nan")
    n_points: int = 0
    success: bool = False
    message: str = ""
    h_range: Optional[tuple] = None   # field range that was fitted

    @property
    def n_peaks(self) -> int:
        return len(self.peaks)

    def baseline(self, H):
        return self.c0 + self.c1 * np.asarray(H, float)

    def derivative(self, H, with_baseline=True):
        H = np.asarray(H, float)
        y = self.baseline(H) if with_baseline else np.zeros_like(H)
        for p in self.peaks:
            y = y + p.derivative(H)
        return y

    def absorption(self, H):
        H = np.asarray(H, float)
        y = np.zeros_like(H)
        for p in self.peaks:
            y = y + p.absorption(H)
        return y

    def scale_field(self, factor: float) -> None:
        """Convert field-valued parameters to a new unit (value * factor)."""
        for p in self.peaks:
            p.Hr *= factor
            p.G *= factor
        self.c1 /= factor
        if self.h_range is not None:
            self.h_range = (self.h_range[0] * factor, self.h_range[1] * factor)


# ------------------------------------------------------------------ fitting

def _noise_sigma(y: np.ndarray) -> float:
    """Robust white-noise estimate from point-to-point differences."""
    d = np.diff(y)
    if d.size < 3:
        return float(np.std(y)) or 1.0
    mad = np.median(np.abs(d - np.median(d)))
    s = mad / 0.6745 / math.sqrt(2)
    return float(s) if s > 0 else float(np.std(d)) or 1.0


def _smooth(y: np.ndarray, n: int = 5) -> np.ndarray:
    if y.size < n + 2:
        return y
    k = np.ones(n) / n
    return np.convolve(y, k, mode="same")


def _guess_peak(h, r, g_min, g_max):
    """Starting values for one derivative-Lorentzian from residual ``r``:
    pair the largest extremum with the opposite-sign extremum nearby."""
    rs = _smooth(r)
    i1 = int(np.argmax(np.abs(rs)))
    max_sep = 2 * g_max / SQRT3 * 1.5
    win = np.abs(h - h[i1]) <= max(max_sep, 3 * (h[1] - h[0]))
    idx = np.where(win)[0]
    if rs[i1] > 0:
        i2 = idx[np.argmin(rs[idx])]
    else:
        i2 = idx[np.argmax(rs[idx])]
    i_max, i_min = (i1, i2) if rs[i1] > 0 else (i2, i1)
    pp = rs[i_max] - rs[i_min]
    hr = 0.5 * (h[i_max] + h[i_min])
    g = abs(h[i_max] - h[i_min]) * SQRT3 / 2
    g = float(np.clip(g, g_min * 1.5, g_max * 0.9))
    sign = 1.0 if h[i_max] < h[i_min] else -1.0  # -2x shape: + below Hr
    amp = sign * max(pp, 1e-12) / _PP_UNIT
    return [amp, hr, g, 0.0]


def _model(h, p, n_peaks, use_phase):
    y = p[0] + p[1] * h
    step = 4 if use_phase else 3
    for k in range(n_peaks):
        a, hr, g = p[2 + step * k: 5 + step * k]
        phi = p[5 + step * k] if use_phase else 0.0
        x = (h - hr) / g
        d = (1 + x * x) ** 2
        y = y + a * (np.cos(phi) * (-2 * x) / d + np.sin(phi) * (1 - x * x) / d)
    return y


def _jac(h, p, n_peaks, use_phase):
    """Analytic Jacobian of _model (much faster than finite differences)."""
    step = 4 if use_phase else 3
    J = np.empty((h.size, p.size))
    J[:, 0] = 1.0
    J[:, 1] = h
    for k in range(n_peaks):
        i = 2 + step * k
        a, hr, g = p[i:i + 3]
        phi = p[i + 3] if use_phase else 0.0
        x = (h - hr) / g
        q = 1 + x * x
        f1 = -2 * x / q ** 2
        f2 = (1 - x * x) / q ** 2
        f1p = (6 * x * x - 2) / q ** 3
        f2p = (2 * x ** 3 - 6 * x) / q ** 3
        c, s_ = math.cos(phi), math.sin(phi)
        sp = c * f1p + s_ * f2p
        J[:, i] = c * f1 + s_ * f2
        J[:, i + 1] = a * sp * (-1.0 / g)
        J[:, i + 2] = a * sp * (-x / g)
        if use_phase:
            J[:, i + 3] = a * (-s_ * f1 + c * f2)
    return J


def _pack(c0, c1, peaks, use_phase):
    p = [c0, c1]
    for amp, hr, g, phi in peaks:
        p += [amp, hr, g] + ([phi] if use_phase else [])
    return np.array(p, float)


def _unpack(p, n_peaks, use_phase):
    step = 4 if use_phase else 3
    out = []
    for k in range(n_peaks):
        amp, hr, g = p[2 + step * k: 5 + step * k]
        phi = p[5 + step * k] if use_phase else 0.0
        out.append([float(amp), float(hr), float(g), float(phi)])
    return float(p[0]), float(p[1]), out


def _corr_length(r: np.ndarray, max_lag: int = 200) -> float:
    """Effective number of correlated neighbouring points in residual ``r``
    (1 for white noise; large when the lock-in time constant smooths the
    noise). Used so correlated noise isn't mistaken for extra peaks."""
    r = r - r.mean()
    v = float(np.dot(r, r))
    if v <= 0 or r.size < 8:
        return 1.0
    tot = 1.0
    for lag in range(1, min(max_lag, r.size // 4)):
        rho = float(np.dot(r[:-lag], r[lag:])) / v
        if rho < 0.05:
            break
        tot += 2 * rho
    return max(1.0, tot)


def _robust_std(r: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(r - np.median(r)))) or float(np.std(r)) or 1e-12


def _candidate_peaks(h, r, g_min, g_max, k_max=4):
    """Starting values for a new peak: every clear (max, min) pair of the
    smoothed residual whose spacing fits a derivative Lorentzian, largest
    first. Each candidate is [amp, Hr, G, phi]."""
    from scipy.signal import find_peaks
    rs = _smooth(r, 7)
    noise = _robust_std(r - rs) + 1e-12
    prom = max(3 * noise, 0.05 * np.ptp(rs))
    maxs, _ = find_peaks(rs, prominence=prom)
    mins, _ = find_peaks(-rs, prominence=prom)
    max_sep = 2 * g_max / SQRT3 * 1.6
    min_sep = 2 * g_min / SQRT3
    cands = []
    for i in maxs:
        for j in mins:
            sep = abs(h[i] - h[j])
            if not (min_sep <= sep <= max_sep):
                continue
            # nothing larger of the same sign in between (adjacent extrema)
            lo, hi = min(i, j), max(i, j)
            pp = rs[i] - rs[j]
            g = float(np.clip(sep * SQRT3 / 2, g_min * 1.5, g_max * 0.9))
            sign = 1.0 if h[i] < h[j] else -1.0
            cands.append((pp / (hi - lo + 1) ** 0.1,
                          [sign * pp / _PP_UNIT, 0.5 * (h[i] + h[j]), g, 0.0]))
    cands.sort(key=lambda c: -c[0])
    out, used = [], []
    for _score, c in cands:  # drop near-duplicates
        if any(abs(c[1] - u) < c[2] for u in used):
            continue
        out.append(c)
        used.append(c[1])
        if len(out) >= k_max:
            break
    if not out:
        out.append(_guess_peak(h, r, g_min, g_max))
    return out


def fit_sweep(H, y, max_peaks: int = 3, max_fwhm: Optional[float] = None,
              min_snr: float = 3.0, edge_frac: float = 0.02,
              use_phase: bool = True,
              init_peaks: Optional[List[LorentzPeak]] = None,
              h_window: Optional[tuple] = None) -> SweepFit:
    """Fit one field sweep. ``H`` in any field unit (results in the same
    unit). ``init_peaks`` (e.g. the neighbouring frequency's fit) are tried
    as an extra starting point. ``h_window=(lo, hi)`` restricts the fit to
    that field range (either end may be None)."""
    from scipy.optimize import least_squares

    H = np.asarray(H, float)
    y = np.asarray(y, float)
    ok = np.isfinite(H) & np.isfinite(y)
    H_all_lo, H_all_hi = float(np.nanmin(H)), float(np.nanmax(H))
    if h_window is not None:
        lo_w, hi_w = h_window
        if lo_w is not None:
            ok &= H >= lo_w
        if hi_w is not None:
            ok &= H <= hi_w
    H, y = H[ok], y[ok]
    order = np.argsort(H)
    H, y = H[order], y[order]
    n = H.size
    if n < 10 or np.ptp(H) <= 0:
        return SweepFit(success=False, message="too few points in fit range", n_points=n)

    # Work in normalised units for a well-conditioned fit.
    hc, hs = 0.5 * (H[0] + H[-1]), 0.5 * np.ptp(H)
    ys = float(np.max(np.abs(y - np.median(y)))) or 1.0
    h = (H - hc) / hs
    yn = y / ys
    dh = float(np.median(np.diff(h))) or 1e-3
    g_min = 1.0 * dh
    g_max = (max_fwhm / 2 / hs) if max_fwhm else 0.5
    g_max = max(g_max, 3 * g_min)
    # The edge margin protects the real ends of the sweep. Where the fit
    # range was cut inside the sweep (e.g. at 0 for 'positive fields only')
    # resonances right next to the cut are real, so no margin there.
    cut_lo = H[0] > H_all_lo + 0.5 * abs(H[1] - H[0])
    cut_hi = H[-1] < H_all_hi - 0.5 * abs(H[-1] - H[-2])
    edge_lo = 0.5 * dh if cut_lo else edge_frac * 2.0  # h spans [-1, 1]
    edge_hi = 0.5 * dh if cut_hi else edge_frac * 2.0

    # Linear baseline start from the sweep ends.
    m = max(3, n // 10)
    ends = np.r_[0:m, n - m:n]
    c1_0, c0_0 = np.polyfit(h[ends], yn[ends], 1)

    def bounds(k):
        lo, hi = [-np.inf, -np.inf], [np.inf, np.inf]
        for _ in range(k):
            lo += [-np.inf, -1 + edge_lo, g_min]
            hi += [np.inf, 1 - edge_hi, g_max]
            if use_phase:
                lo.append(-math.pi / 2)
                hi.append(math.pi / 2)
        return lo, hi

    def solve(k, start_peaks, c0, c1):
        p0 = _pack(c0, c1, start_peaks, use_phase)
        lo, hi = bounds(k)
        p0 = np.clip(p0, np.array(lo) + 1e-9, np.array(hi) - 1e-9)
        try:
            return least_squares(lambda p: _model(h, p, k, use_phase) - yn, p0,
                                 jac=lambda p: _jac(h, p, k, use_phase),
                                 bounds=(lo, hi), method="trf", x_scale="jac",
                                 max_nfev=200 * (k + 1))
        except Exception:
            return None

    def score(res, k):
        """BIC with the number of points corrected for correlated noise,
        plus the residual noise level used for the peak checks."""
        r = res.fun
        rss = float(np.dot(r, r))
        n_eff = max(n / _corr_length(r), 5.0)
        n_par = 2 + k * (4 if use_phase else 3)
        bic = n_eff * math.log(max(rss / n, 1e-300)) + n_par * math.log(n_eff)
        return bic, _robust_std(r)

    def valid(peaks_n, noise):
        for i, (amp, hr, g, _phi) in enumerate(peaks_n):
            if abs(amp) * _PP_UNIT < min_snr * noise:
                return False              # too weak compared with the noise
            if g > g_max * 0.98 or g < g_min * 1.01:
                return False              # stuck at the width limits
            if hr < -1 + edge_lo * 1.01 or hr > 1 - edge_hi * 1.01:
                return False              # on the edge of the sweep
            for amp2, hr2, g2, _p2 in peaks_n[i + 1:]:
                if abs(hr - hr2) < 0.8 * max(g, g2):
                    return False          # two peaks on top of each other
        return True

    # Warm-start peaks from the neighbouring frequency (normalised units),
    # only those inside this fit range.
    warm = []
    for p in (init_peaks or []):
        hr = (p.Hr - hc) / hs
        if -1 + edge_lo < hr < 1 - edge_hi:
            warm.append([p.amp / ys, hr,
                         float(np.clip(p.G / hs, g_min * 1.5, g_max * 0.9)), p.phi])

    # Fit 0..max_peaks peaks; choose afterwards with one common effective
    # number of points so the BIC comparison is fair.
    base_r = c0_0 + c1_0 * h - yn
    tried = [(0, np.array([c0_0, c1_0]), base_r, True)]  # (k, params, resid, ok)
    prev_peaks, prev_c = [], (c0_0, c1_0)

    for k in range(1, max(0, int(max_peaks)) + 1):
        starts = []
        resid = yn - _model(h, _pack(prev_c[0], prev_c[1], prev_peaks, use_phase),
                            len(prev_peaks), use_phase)
        for cand in _candidate_peaks(h, resid, g_min, g_max):
            starts.append(prev_peaks + [cand])
        if len(warm) >= k:
            starts.append(sorted(warm, key=lambda q: -abs(q[0]))[:k])

        best_k = None
        for start in starts:
            res = solve(k, start, *prev_c)
            if res is not None and (best_k is None or res.cost < best_k.cost):
                best_k = res
        if best_k is None:
            break
        c0, c1, pk = _unpack(best_k.x, k, use_phase)
        prev_peaks, prev_c = pk, (c0, c1)
        tried.append((k, best_k.x.copy(), best_k.fun.copy(), None))

    # Noise level and correlation from the best-fitting model's residual
    # (closest to pure noise).
    r_best = min(tried, key=lambda t: float(np.dot(t[2], t[2])))[2]
    noise = _robust_std(r_best)
    n_eff = max(n / _corr_length(r_best), 5.0)

    best = None
    for k, x, r, _ok in tried:
        if k:
            _c0, _c1, pk = _unpack(x, k, use_phase)
            if not valid(pk, noise):
                continue
        rss = float(np.dot(r, r))
        n_par = 2 + k * (4 if use_phase else 3)
        bic = n_eff * math.log(max(rss / n, 1e-300)) + n_par * math.log(n_eff)
        if best is None or bic < best[0]:
            best = (bic, k, x)

    bic, k, p = best
    c0, c1, pk = _unpack(p, k, use_phase) if k else (float(p[0]), float(p[1]), [])
    model_n = _model(h, p, k, use_phase)
    resid_n = yn - model_n
    rss_n = float(np.dot(resid_n, resid_n))
    tss_n = float(np.sum((yn - yn.mean()) ** 2))

    # Back to physical units: y = ys*yn, h = (H-hc)/hs
    peaks = []
    for amp, hr, g, phi in pk:
        peaks.append(LorentzPeak(Hr=hc + hr * hs, G=g * hs, amp=amp * ys, phi=phi))
    peaks.sort(key=lambda q: q.Hr)
    c1_phys = c1 * ys / hs
    c0_phys = c0 * ys - c1_phys * hc
    fit = SweepFit(peaks=peaks, c0=c0_phys, c1=c1_phys, rss=rss_n * ys * ys,
                   bic=bic, r2=1 - rss_n / tss_n if tss_n > 0 else float("nan"),
                   noise=_robust_std(resid_n) * ys, n_points=n, success=True,
                   message=f"{k} peak(s)")
    fit.h_range = (float(H[0]), float(H[-1]))
    return fit
