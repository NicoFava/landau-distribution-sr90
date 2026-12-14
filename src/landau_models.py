"""Modelli matematici di Landau pura, Langaus (Landau * Gauss) e due componenti.

Convenzione dei parametri (identica a ROOT TMath::Landau / langaus.C):
- `width` (xi): parametro di scala della Landau nella convenzione CERNLIB/ROOT.
- `mpv`: Most Probable Value (massimo esatto della Landau pura sottostante).
- `area`: integrale totale della componente (normalizzazione).
- `sigma_g`: deviazione standard della Gaussiana convoluta.

Mapping esatto verificato con scipy.stats.landau (SciPy >= 1.15):
    TMath::Landau(x, mpc, width, True) == scipy.stats.landau.pdf(
        x,
        loc = mpc + width * ln(pi / 2),
        scale = width * (pi / 2),
    )
dove `mpc = mpv - MPSHIFT * width` con `MPSHIFT = -0.22278298`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import optimize, signal, stats

ROOT_MPSHIFT = -0.22278298
PI_OVER_2 = np.pi / 2.0
LN_PI_OVER_2 = float(np.log(PI_OVER_2))


def landau_pdf_root(x: np.ndarray | float, mpv: float, width: float) -> np.ndarray:
    """Densita' di probabilita' di Landau normalizzata (integrale = 1), convenzione ROOT.

    Il massimo esatto della PDF cade in x = mpv.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    if width <= 0.0 or not np.isfinite(width):
        return np.zeros_like(x_arr)
    loc_scipy = mpv + width * (-ROOT_MPSHIFT + LN_PI_OVER_2)
    scale_scipy = width * PI_OVER_2
    return np.asarray(stats.landau.pdf(x_arr, loc=loc_scipy, scale=scale_scipy), dtype=np.float64)


def pure_landau_model(x: np.ndarray | float, width: float, mpv: float, area: float) -> np.ndarray:
    """Distribuzione di Landau pura scalata da `area` (convenzione ROOT)."""
    return area * landau_pdf_root(x, mpv=mpv, width=width)


def langaus_model(
    x: np.ndarray | float,
    width: float,
    mpv: float,
    area: float,
    sigma_g: float,
    n_sigma: float = 6.0,
) -> np.ndarray:
    """Convoluzione numerica accurata di Landau (convenzione ROOT) con Gaussiana.

    Valuta la PDF di Landau su una griglia uniforme estesa e la convolver con il
    kernel gaussiano normalizzato tramite FFT (`scipy.signal.fftconvolve`), quindi
    interpola sui punti `x` richiesti.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    scalar_input = x_arr.ndim == 0
    x_1d = np.atleast_1d(x_arr)

    if width <= 0.0 or area <= 0.0 or not (np.isfinite(width) and np.isfinite(mpv) and np.isfinite(area)):
        out = np.zeros_like(x_1d)
        return float(out[0]) if scalar_input else out

    # Limite continuo sigma_g -> 0
    if sigma_g <= 1e-6 * width:
        out = pure_landau_model(x_1d, width=width, mpv=mpv, area=area)
        return float(out[0]) if scalar_input else out

    x_min = float(np.min(x_1d))
    x_max = float(np.max(x_1d))
    span = max(x_max - x_min, 1.0)

    # Passo della griglia fine rispetto sia a width sia a sigma_g
    dx_target = min(0.2 * width, 0.2 * sigma_g, 1.0)
    dx = max(dx_target, span / 25000.0)
    if x_1d.size > 1:
        # Se x e' gia' una griglia a passo intero (es. canali MCA) e dx_target >= 0.5, usa dx=0.5 o 1.0
        diffs = np.diff(x_1d)
        if np.allclose(diffs, diffs[0]) and diffs[0] > 0:
            step_x = float(diffs[0])
            if dx >= step_x:
                dx = step_x
            else:
                sub = int(np.ceil(step_x / dx))
                sub = min(sub, 8)
                dx = step_x / sub

    pad_left = max(n_sigma * sigma_g + 4.0 * width, 20.0 * dx)
    pad_right = max(n_sigma * sigma_g + 4.0 * width, 20.0 * dx)

    g_start = x_min - pad_left
    g_end = x_max + pad_right
    n_grid = int(np.ceil((g_end - g_start) / dx)) + 1
    grid = g_start + np.arange(n_grid, dtype=np.float64) * dx

    landau_vals = landau_pdf_root(grid, mpv=mpv, width=width)

    half_k = max(int(np.ceil(n_sigma * sigma_g / dx)), 3)
    k_axis = np.arange(-half_k, half_k + 1, dtype=np.float64) * dx
    kernel = np.exp(-0.5 * (k_axis / sigma_g) ** 2)
    kernel /= np.sum(kernel)

    conv = signal.fftconvolve(landau_vals, kernel, mode="same")
    conv = np.maximum(conv, 0.0)

    out = area * np.interp(x_1d, grid, conv)
    return float(out[0]) if scalar_input else out


def langaus_plus_gauss_model(
    x: np.ndarray | float,
    width: float,
    mpv: float,
    area: float,
    sigma_g: float,
    g_area: float,
    g_mean: float,
    g_sigma: float,
) -> np.ndarray:
    """Modello bonus a due componenti: Langaus + componente Gaussiana secondaria."""
    x_arr = np.asarray(x, dtype=np.float64)
    base = langaus_model(x_arr, width=width, mpv=mpv, area=area, sigma_g=sigma_g)
    if g_sigma <= 0.0 or g_area <= 0.0:
        return base
    gauss = g_area / (np.sqrt(2.0 * np.pi) * g_sigma) * np.exp(-0.5 * ((x_arr - g_mean) / g_sigma) ** 2)
    return base + gauss


def double_langaus_model(
    x: np.ndarray | float,
    width1: float,
    mpv1: float,
    area1: float,
    sigma_g1: float,
    width2: float,
    mpv2: float,
    area2: float,
    sigma_g2: float,
) -> np.ndarray:
    """Modello bonus a due componenti: somma di due Langaus indipendenti."""
    return langaus_model(x, width=width1, mpv=mpv1, area=area1, sigma_g=sigma_g1) + langaus_model(
        x, width=width2, mpv=mpv2, area=area2, sigma_g=sigma_g2
    )


@dataclass
class FitResult:
    """Risultato strutturato di un fit chi-quadro."""

    model_name: str
    dataset_label: str
    ch_min: float
    ch_max: float
    n_bins: int
    n_params: int
    ndf: int
    chi2: float
    chi2_ndf: float
    p_value: float
    param_names: list[str]
    params: dict[str, float]
    errors: dict[str, float]
    covariance: np.ndarray
    curve_mode_ch: float
    optimizer_used: str
    success: bool
    message: str


def estimate_initial_landau_params(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    """Stima robusta dei parametri iniziali (width, mpv, area, sigma_g) dai dati."""
    y_pos = np.maximum(y, 0.0)
    # Media mobile per trovare il picco senza fluttuazioni di singolo bin
    win = max(5, min(31, len(y_pos) // 15 | 1))
    kernel = np.ones(win) / win
    y_smooth = np.convolve(y_pos, kernel, mode="same")

    peak_idx = int(np.argmax(y_smooth))
    mpv0 = float(x[peak_idx])
    peak_val = float(y_smooth[peak_idx])

    # Stima FWHM approssimata
    half_val = 0.5 * peak_val
    left_idxs = np.where(y_smooth[: peak_idx + 1] <= half_val)[0]
    right_idxs = np.where(y_smooth[peak_idx:] <= half_val)[0]
    x_left = float(x[left_idxs[-1]]) if len(left_idxs) > 0 else float(x[0])
    x_right = float(x[peak_idx + right_idxs[0]]) if len(right_idxs) > 0 else float(x[-1])
    fwhm = max(x_right - x_left, 10.0)

    # Nella Landau pura FWHM ~= 4.018 * width; parte della larghezza viene da sigma_g
    width0 = max(fwhm / 6.0, 5.0)
    sigma_g0 = max((mpv0 - x_left) / 2.2, 5.0)
    area0 = max(float(np.trapezoid(y_pos, x)), peak_val * fwhm)
    return width0, mpv0, area0, sigma_g0


def fit_chi2(
    model_fn: Callable[..., np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    sigma: np.ndarray,
    param_names: list[str],
    p0: list[float],
    bounds: tuple[list[float], list[float]],
    model_name: str,
    dataset_label: str,
    ch_min: float,
    ch_max: float,
) -> FitResult:
    """Minimizza il chi-quadro escludendo bin a varianza nulla/non finita.

    Usa `iminuit` (LeastSquares) se installato nell'ambiente, altrimenti
    `scipy.optimize.curve_fit(..., absolute_sigma=True)`.
    """
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(sigma) & (sigma > 0.0)
    xv = np.asarray(x[valid], dtype=np.float64)
    yv = np.asarray(y[valid], dtype=np.float64)
    sv = np.asarray(sigma[valid], dtype=np.float64)

    n_bins = int(len(xv))
    n_params = len(param_names)
    ndf = n_bins - n_params
    if ndf <= 0:
        raise ValueError(f"Troppi pochi bin validi per il fit '{model_name}': n_bins={n_bins}, n_params={n_params}")

    lower, upper = bounds
    optimizer_used = "scipy.optimize.curve_fit (trf, absolute_sigma=True)"
    success = True
    message = "Converged"

    try:
        from iminuit import Minuit  # type: ignore
        from iminuit.cost import LeastSquares  # type: ignore

        cost = LeastSquares(xv, yv, sv, model_fn)
        m = Minuit(cost, *p0, name=param_names)
        for name, lo, hi in zip(param_names, lower, upper):
            lo_val = None if not np.isfinite(lo) else lo
            hi_val = None if not np.isfinite(hi) else hi
            m.limits[name] = (lo_val, hi_val)
        m.migrad()
        m.hesse()
        popt = np.array([float(m.values[name]) for name in param_names], dtype=np.float64)
        perr = np.array([float(m.errors[name]) for name in param_names], dtype=np.float64)
        pcov = np.array(m.covariance, dtype=np.float64) if m.covariance is not None else np.diag(perr**2)
        optimizer_used = "iminuit (MIGRAD+HESSE)"
        success = bool(m.valid)
        message = "Valid minimum" if m.valid else "MIGRAD did not reach a valid minimum"
    except ImportError:
        popt, pcov = optimize.curve_fit(
            model_fn,
            xv,
            yv,
            p0=p0,
            sigma=sv,
            absolute_sigma=True,
            bounds=(lower, upper),
            method="trf",
            maxfev=25000,
        )
        perr = np.sqrt(np.maximum(np.diag(pcov), 0.0))

    y_fit = model_fn(xv, *popt)
    residuals = (yv - y_fit) / sv
    chi2_val = float(np.sum(residuals**2))
    chi2_ndf = chi2_val / ndf
    p_value = float(stats.chi2.sf(chi2_val, ndf))

    # Calcola la moda effettiva (picco) della curva fittata su griglia fine
    x_dense = np.linspace(float(xv[0]), float(xv[-1]), 4000)
    y_dense = model_fn(x_dense, *popt)
    curve_mode_ch = float(x_dense[int(np.argmax(y_dense))])

    return FitResult(
        model_name=model_name,
        dataset_label=dataset_label,
        ch_min=float(ch_min),
        ch_max=float(ch_max),
        n_bins=n_bins,
        n_params=n_params,
        ndf=ndf,
        chi2=chi2_val,
        chi2_ndf=chi2_ndf,
        p_value=p_value,
        param_names=list(param_names),
        params={name: float(val) for name, val in zip(param_names, popt)},
        errors={name: float(err) for name, err in zip(param_names, perr)},
        covariance=np.asarray(pcov, dtype=np.float64),
        curve_mode_ch=curve_mode_ch,
        optimizer_used=optimizer_used,
        success=success,
        message=message,
    )
