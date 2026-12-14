#!/usr/bin/env python3
"""Fasi 3-5: Sottrazione del fondo, stima range di fit, fit Landau/Langaus,
studio di stabilita' sul range, diagnostica residui (anche log) con eventuale
fit bonus a due componenti, grafici e tabelle riassuntive MD/LaTeX.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.landau_models import (
    FitResult,
    double_langaus_model,
    estimate_initial_landau_params,
    fit_chi2,
    langaus_model,
    langaus_plus_gauss_model,
    pure_landau_model,
)

# Stile grafico pulito da relazione scientifica
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    }
)


@dataclass
class AutoRangeInfo:
    """Risultato della stima automatica del range di fit."""

    ch_peak: int
    peak_counts_smooth: float
    noise_peak_detected: bool
    noise_peak_ch: int | None
    ch_min: int
    ch_max: int
    ch_min_nosub: int
    rationale: str


@dataclass
class ExcessRegion:
    """Regione di eccesso coerente rilevata nei residui normalizzati della Langaus singola."""

    ch_start: float
    ch_end: float
    peak_ch: float
    max_rolling_pull: float
    mean_rolling_pull: float
    max_rel_ratio: float
    location_label: str  # "low_channel_pedestal", "high_channel_shoulder", o "near_peak_shape_deviation"


def _safe_pulls(y: np.ndarray, y_model: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Calcola (y - y_model) / sigma senza warning sui bin a varianza nulla."""
    out = np.full_like(y, np.nan, dtype=np.float64)
    valid = np.isfinite(sigma) & (sigma > 0.0)
    np.divide(y - y_model, sigma, out=out, where=valid)
    return out


def load_spectrum_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Carica channel, counts, sigma_counts da CSV."""
    channels, counts, sigmas = [], [], []
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            channels.append(float(row["channel"]))
            counts.append(float(row["counts"]))
            sigmas.append(float(row["sigma_counts"]))
    return (
        np.asarray(channels, dtype=np.float64),
        np.asarray(counts, dtype=np.float64),
        np.asarray(sigmas, dtype=np.float64),
    )


def rebin_spectrum(
    channels: np.ndarray,
    counts: np.ndarray,
    factor: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rebinning esatto per fattore intero con propagazione Poissoniana."""
    if factor <= 1:
        return channels.copy(), counts.copy(), np.sqrt(np.maximum(counts, 0.0))
    n_groups = len(channels) // factor
    ch_trimmed = channels[: n_groups * factor].reshape(n_groups, factor)
    cnt_trimmed = counts[: n_groups * factor].reshape(n_groups, factor)
    ch_rebin = ch_trimmed.mean(axis=1)
    cnt_rebin = cnt_trimmed.sum(axis=1)
    sig_rebin = np.sqrt(np.maximum(cnt_rebin, 0.0))
    return ch_rebin, cnt_rebin, sig_rebin


def subtract_background(
    sig_counts: np.ndarray,
    bkg_counts: np.ndarray,
    k_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Calcola fondo riscalato e spettro netto con propagazione esatta degli errori."""
    bkg_scaled = k_scale * bkg_counts
    bkg_scaled_err = k_scale * np.sqrt(np.maximum(bkg_counts, 0.0))
    net_counts = sig_counts - bkg_scaled
    net_err = np.sqrt(np.maximum(sig_counts, 0.0) + (k_scale**2) * np.maximum(bkg_counts, 0.0))
    return bkg_scaled, bkg_scaled_err, net_counts, net_err


def estimate_fit_range(
    channels: np.ndarray,
    sig_counts: np.ndarray,
    bkg_scaled: np.ndarray,
    net_counts: np.ndarray,
    min_counts: float = 20.0,
) -> AutoRangeInfo:
    """Stima automatica del range di fit [ch_min, ch_max] e ch_min_nosub.

    Gestisce sia spettri con picco di rumore a bassi canali (individuando la valle)
    sia spettri con taglio LLD hardware (individuando il bordo pulito di salita).
    """
    smooth_sigma = max(2.0, 8.0 / max(1.0, float(np.median(np.diff(channels)))))
    sig_smooth = gaussian_filter1d(np.maximum(sig_counts, 0.0), sigma=smooth_sigma)
    net_smooth = gaussian_filter1d(np.maximum(net_counts, 0.0), sigma=smooth_sigma)
    bkg_smooth = gaussian_filter1d(np.maximum(bkg_scaled, 0.0), sigma=smooth_sigma)

    # Identifica il picco principale della Landau evitando eventuali primissimi canali rumorosi
    # Cerca il massimo nella zona oltre i primi 2% dei canali (o dove il segnale domina il fondo)
    start_search = min(int(0.02 * len(channels)), 50)
    peak_idx = start_search + int(np.argmax(net_smooth[start_search:]))
    peak_ch = int(round(channels[peak_idx]))
    peak_val = float(net_smooth[peak_idx])

    # Verifica se esiste un picco di rumore a sinistra del picco Landau
    left_profile = sig_smooth[:peak_idx]
    noise_peak_detected = False
    noise_peak_ch: int | None = None
    ch_min_idx = 0

    if len(left_profile) > 20:
        # Cerca un massimo locale significativo prima del fronte di salita della Landau
        grad = np.gradient(left_profile)
        local_max_idxs = np.where((grad[:-1] > 0) & (grad[1:] <= 0))[0] + 1
        # Filtra massimi ben separati dal picco Landau e con altezza apprezzabile
        cand = [
            idx
            for idx in local_max_idxs
            if idx < int(0.85 * peak_idx) and left_profile[idx] > max(min_counts, 0.02 * peak_val)
        ]
        if cand:
            # Controlla se dopo il candidato c'e' una vera valle (almeno 20% piu' bassa del candidato)
            best_noise = max(cand, key=lambda i: left_profile[i])
            valley_slice = left_profile[best_noise:peak_idx]
            valley_rel = int(np.argmin(valley_slice))
            valley_val = float(valley_slice[valley_rel])
            if valley_val < 0.8 * left_profile[best_noise]:
                noise_peak_detected = True
                noise_peak_ch = int(round(channels[best_noise]))
                ch_min_idx = best_noise + valley_rel

    if not noise_peak_detected:
        # Nessun picco di rumore a bassi canali (taglio LLD attivo):
        # scegliamo il punto sul fronte di salita dove il conteggio supera stabilmente
        # max(min_counts, 1.5% del picco), evitando la distorsione di soglia LLD.
        turn_on_thresh = max(min_counts, 0.015 * peak_val)
        above_left = np.where(net_smooth[:peak_idx] >= turn_on_thresh)[0]
        if len(above_left) > 0:
            ch_min_idx = int(above_left[0])
        else:
            nz_left = np.where(net_counts[:peak_idx] > 0)[0]
            ch_min_idx = int(nz_left[0]) if len(nz_left) > 0 else 0

    # Stima ch_max: scansiona a destra del picco finche' i conteggi smussati scendono sotto min_counts
    below_right = np.where(net_smooth[peak_idx:] < min_counts)[0]
    if len(below_right) > 0:
        ch_max_idx = peak_idx + int(below_right[0]) - 1
    else:
        ch_max_idx = len(channels) - 1
    ch_max_idx = max(ch_max_idx, peak_idx + 10)

    # Stima ch_min_nosub (configurazione B senza sottrazione fondo):
    # dove il fondo riscalato e' trascurabile (<1% del segnale) e oltre la zona rumore/LLD
    if noise_peak_detected:
        # Sposta leggermente a destra della valle dove il fondo si azzera rispetto al segnale
        cand_nosub = np.where(
            (np.arange(len(channels)) >= ch_min_idx)
            & (np.arange(len(channels)) < peak_idx)
            & (bkg_smooth < 0.01 * np.maximum(sig_smooth, 1.0))
        )[0]
        ch_min_nosub_idx = int(cand_nosub[0]) if len(cand_nosub) > 0 else ch_min_idx
    else:
        # Senza picco di rumore a bassi canali, parte dal bordo pulito oltre LLD dove il fondo e' trascurabile
        turn_on_nosub = max(min_counts, 0.02 * peak_val)
        cand_nosub = np.where(
            (np.arange(len(channels)) < peak_idx)
            & (sig_smooth >= turn_on_nosub)
            & (bkg_smooth < 0.01 * np.maximum(sig_smooth, 1.0))
        )[0]
        ch_min_nosub_idx = int(cand_nosub[0]) if len(cand_nosub) > 0 else ch_min_idx

    ch_min = int(round(channels[ch_min_idx]))
    ch_max = int(round(channels[ch_max_idx]))
    ch_min_nosub = int(round(channels[ch_min_nosub_idx]))

    if noise_peak_detected:
        rationale = (
            f"Picco di rumore rilevato a ch~{noise_peak_ch}; valle a ch_min={ch_min}, "
            f"coda tagliata a ch_max={ch_max} (soglia {min_counts:.0f} conteggi/bin)."
        )
    else:
        rationale = (
            f"Nessun picco di rumore a bassi canali (taglio LLD hardware attivo); "
            f"ch_min={ch_min} scelto sul fronte di salita oltre la soglia LLD (>=1.5% del picco), "
            f"ch_max={ch_max} dove i conteggi smussati scendono sotto {min_counts:.0f}/bin."
        )

    return AutoRangeInfo(
        ch_peak=peak_ch,
        peak_counts_smooth=peak_val,
        noise_peak_detected=noise_peak_detected,
        noise_peak_ch=noise_peak_ch,
        ch_min=ch_min,
        ch_max=ch_max,
        ch_min_nosub=ch_min_nosub,
        rationale=rationale,
    )


def save_figure(fig: plt.Figure, out_base: Path) -> None:
    """Salva la figura sia in PNG ad alta risoluzione sia in PDF."""
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_exploratory(
    channels: np.ndarray,
    sig_counts: np.ndarray,
    bkg_scaled: np.ndarray,
    net_counts: np.ndarray,
    net_err: np.ndarray,
    k_scale: float,
    ch_min: int,
    ch_max: int,
    plots_dir: Path,
) -> None:
    """Fase 3.3: Genera i plot esplorativi (lineare, logaritmico, spettro netto)."""
    active_hi = min(int(channels[-1]), max(ch_max + 800, 6000))
    active_lo = max(int(channels[0]), min(ch_min - 250, 200))

    # 1. Segnale grezzo vs fondo riscalato (scala lineare)
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    mask = (channels >= active_lo) & (channels <= active_hi)
    ax.step(channels[mask], sig_counts[mask], where="mid", color="#1f5aa6", lw=1.2, label="Segnale grezzo (landau.Chn)")
    ax.step(
        channels[mask],
        bkg_scaled[mask],
        where="mid",
        color="#2a9d47",
        lw=1.2,
        label=f"Fondo riscalato (k = {k_scale:.4f})",
    )
    ax.axvspan(ch_min, ch_max, color="#f4a261", alpha=0.14, label=f"Range di fit [{ch_min}, {ch_max}]")
    ax.set_xlabel("Canale MCA")
    ax.set_ylabel("Conteggi / bin")
    ax.set_title("Confronto segnale grezzo e fondo riscalato (scala lineare)")
    ax.set_xlim(active_lo, active_hi)
    ax.legend(frameon=True)
    save_figure(fig, plots_dir / "exploratory_raw_vs_bkg_linear")

    # 2. Segnale grezzo vs fondo riscalato (scala logaritmica)
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    log_hi = min(int(channels[-1]), max(ch_max + 2000, 8000))
    mask_log = (channels >= 0) & (channels <= log_hi)
    sig_pos = np.where(sig_counts[mask_log] > 0, sig_counts[mask_log], np.nan)
    bkg_pos = np.where(bkg_scaled[mask_log] > 0, bkg_scaled[mask_log], np.nan)
    ax.plot(channels[mask_log], sig_pos, color="#1f5aa6", lw=1.0, label="Segnale grezzo (landau.Chn)")
    ax.plot(
        channels[mask_log],
        bkg_pos,
        color="#2a9d47",
        lw=0.9,
        alpha=0.85,
        label=f"Fondo riscalato (k = {k_scale:.4f})",
    )
    ax.axvspan(ch_min, ch_max, color="#f4a261", alpha=0.14, label=f"Range di fit [{ch_min}, {ch_max}]")
    ax.set_yscale("log")
    ax.set_xlabel("Canale MCA")
    ax.set_ylabel("Conteggi / bin (scala log)")
    ax.set_title("Confronto segnale grezzo e fondo riscalato (scala logaritmica)")
    ax.set_xlim(0, log_hi)
    ax.set_ylim(bottom=0.3)
    ax.legend(frameon=True)
    save_figure(fig, plots_dir / "exploratory_raw_vs_bkg_log")

    # 3. Spettro netto post-sottrazione del fondo con barre d'errore
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    # Subsampling visivo solo per leggibilita' delle barre d'errore quando ci sono migliaia di canali
    stride = max(1, int(np.sum(mask)) // 450)
    idx_m = np.where(mask)[0][::stride]
    ax.errorbar(
        channels[idx_m],
        net_counts[idx_m],
        yerr=net_err[idx_m],
        fmt=".",
        ms=2.8,
        lw=0.7,
        capsize=0,
        color="#1f5aa6",
        ecolor="#5c8fd6",
        label=f"Spettro netto (mostrato 1 bin ogni {stride})" if stride > 1 else "Spettro netto",
    )
    ax.axvspan(ch_min, ch_max, color="#f4a261", alpha=0.14, label=f"Range di fit [{ch_min}, {ch_max}]")
    ax.axhline(0.0, color="black", lw=0.8, ls=":")
    ax.set_xlabel("Canale MCA")
    ax.set_ylabel("Conteggi netti / bin")
    ax.set_title("Spettro netto post-sottrazione del fondo con barre d'errore")
    ax.set_xlim(active_lo, active_hi)
    ax.legend(frameon=True)
    save_figure(fig, plots_dir / "exploratory_net_spectrum")


def run_baseline_fits(
    channels: np.ndarray,
    sig_counts: np.ndarray,
    sig_err: np.ndarray,
    net_counts: np.ndarray,
    net_err: np.ndarray,
    ch_min: int,
    ch_max: int,
    ch_min_nosub: int,
) -> dict[str, FitResult]:
    """Esegue i tre fit baseline: Landau pura (A), Langaus sottratto (A), Langaus non sottratto (B)."""
    mask_a = (channels >= ch_min) & (channels <= ch_max)
    xa, ya, sa = channels[mask_a], net_counts[mask_a], net_err[mask_a]
    width0, mpv0, area0, sigma_g0 = estimate_initial_landau_params(xa, ya)

    # 1. Landau pura (su spettro con fondo sottratto)
    fit_pure = fit_chi2(
        model_fn=pure_landau_model,
        x=xa,
        y=ya,
        sigma=sa,
        param_names=["Width", "MPV", "Area"],
        p0=[width0 * 1.4, mpv0, area0],
        bounds=([1.0, float(xa[0]), 1.0], [2000.0, float(xa[-1]), area0 * 20.0]),
        model_name="Landau pura",
        dataset_label="Fondo sottratto (A)",
        ch_min=ch_min,
        ch_max=ch_max,
    )

    # 2. Langaus (A) su spettro con fondo sottratto
    fit_langaus_a = fit_chi2(
        model_fn=langaus_model,
        x=xa,
        y=ya,
        sigma=sa,
        param_names=["Width", "MPV", "Area", "Sigma_G"],
        p0=[width0, mpv0, area0, sigma_g0],
        bounds=([1.0, float(xa[0]), 1.0, 0.5], [2000.0, float(xa[-1]), area0 * 20.0, 2000.0]),
        model_name="Langaus (A)",
        dataset_label="Fondo sottratto (A)",
        ch_min=ch_min,
        ch_max=ch_max,
    )

    # 3. Langaus (B) su spettro non sottratto
    mask_b = (channels >= ch_min_nosub) & (channels <= ch_max)
    xb, yb, sb = channels[mask_b], sig_counts[mask_b], sig_err[mask_b]
    p0_b = [
        fit_langaus_a.params["Width"],
        fit_langaus_a.params["MPV"],
        fit_langaus_a.params["Area"],
        fit_langaus_a.params["Sigma_G"],
    ]
    fit_langaus_b = fit_chi2(
        model_fn=langaus_model,
        x=xb,
        y=yb,
        sigma=sb,
        param_names=["Width", "MPV", "Area", "Sigma_G"],
        p0=p0_b,
        bounds=([1.0, float(xb[0]), 1.0, 0.5], [2000.0, float(xb[-1]), p0_b[2] * 20.0, 2000.0]),
        model_name="Langaus (B)",
        dataset_label="Non sottratto (B)",
        ch_min=ch_min_nosub,
        ch_max=ch_max,
    )

    return {
        "pure_landau": fit_pure,
        "langaus_sub": fit_langaus_a,
        "langaus_nosub": fit_langaus_b,
    }


def run_range_stability_study(
    channels: np.ndarray,
    net_counts: np.ndarray,
    net_err: np.ndarray,
    base_fit: FitResult,
    ch_peak: int,
    ch_min_default: int,
    ch_max_default: int,
) -> list[dict[str, Any]]:
    """Valuta la stabilita' dei parametri Langaus (MPV, Width, Sigma_G, chi2/ndf) variando il range di fit."""
    # Costruisce una lista sensata di finestre:
    # (1) Variazione di ch_max a ch_min fisso (dal picco/prima coda fino alla coda completa)
    # (2) Variazione di ch_min a ch_max fisso (fronte di salita)
    ch_max_candidates = sorted(
        set(
            c
            for c in [
                int(ch_peak * 1.7),
                int(ch_peak * 2.0),
                int(ch_peak * 2.3),
                int(ch_peak * 2.8),
                int(ch_peak * 3.5),
                int(ch_peak * 4.2),
                ch_max_default,
            ]
            if ch_peak + 300 <= c <= int(channels[-1])
        )
    )
    ch_min_candidates = sorted(
        set(
            c
            for c in [
                max(int(channels[0]), ch_min_default - 60),
                max(int(channels[0]), ch_min_default - 30),
                ch_min_default,
                ch_min_default + 50,
                ch_min_default + 100,
                ch_min_default + 150,
            ]
            if c < ch_peak - 150
        )
    )

    windows: list[tuple[str, int, int]] = []
    for cmax in ch_max_candidates:
        windows.append(("scan_ch_max", ch_min_default, cmax))
    # Scan su ch_min usando sia la finestra core (se presente) sia quella di default
    core_cmax = min(ch_max_candidates) if ch_max_candidates else ch_max_default
    for cmin in ch_min_candidates:
        windows.append(("scan_ch_min_default", cmin, ch_max_default))
        if core_cmax != ch_max_default:
            windows.append(("scan_ch_min_core", cmin, core_cmax))

    p0_base = [
        base_fit.params["Width"],
        base_fit.params["MPV"],
        base_fit.params["Area"],
        base_fit.params["Sigma_G"],
    ]

    results: list[dict[str, Any]] = []
    seen: set[tuple[str, int, int]] = set()
    for scan_type, cmin, cmax in windows:
        key = (scan_type, cmin, cmax)
        if key in seen or cmax <= cmin + 50:
            continue
        seen.add(key)
        mask = (channels >= cmin) & (channels <= cmax)
        x_w, y_w, s_w = channels[mask], net_counts[mask], net_err[mask]
        try:
            res = fit_chi2(
                model_fn=langaus_model,
                x=x_w,
                y=y_w,
                sigma=s_w,
                param_names=["Width", "MPV", "Area", "Sigma_G"],
                p0=p0_base,
                bounds=([1.0, float(x_w[0]), 1.0, 0.5], [2000.0, float(x_w[-1]), p0_base[2] * 20.0, 2000.0]),
                model_name=f"Langaus [{cmin},{cmax}]",
                dataset_label=scan_type,
                ch_min=cmin,
                ch_max=cmax,
            )
            results.append(
                {
                    "scan_type": scan_type,
                    "ch_min": cmin,
                    "ch_max": cmax,
                    "ndf": res.ndf,
                    "chi2_ndf": res.chi2_ndf,
                    "MPV": res.params["MPV"],
                    "MPV_err": res.errors["MPV"],
                    "Width": res.params["Width"],
                    "Width_err": res.errors["Width"],
                    "Sigma_G": res.params["Sigma_G"],
                    "Sigma_G_err": res.errors["Sigma_G"],
                    "Area": res.params["Area"],
                    "Area_err": res.errors["Area"],
                    "curve_mode_ch": res.curve_mode_ch,
                }
            )
        except Exception as exc:  # pragma: no cover
            print(f"[WARNING] Scan range [{cmin}, {cmax}] fallito: {exc}")

    return results


def plot_range_stability(stability_rows: list[dict[str, Any]], ch_min_def: int, ch_max_def: int, plots_dir: Path) -> None:
    """Grafico di stabilita' dei parametri MPV, Width, Sigma_G e chi2/ndf vs ch_max e ch_min."""
    rows_max = [r for r in stability_rows if r["scan_type"] == "scan_ch_max"]
    rows_min = [r for r in stability_rows if r["scan_type"] == "scan_ch_min_default"]

    fig, axes = plt.subplots(4, 2, figsize=(12.5, 11.0), sharex="col")
    metrics = [
        ("MPV", "MPV_err", "MPV [canali]"),
        ("Width", "Width_err", "Width ($\\xi$) [canali]"),
        ("Sigma_G", "Sigma_G_err", "$\\sigma_G$ [canali]"),
        ("chi2_ndf", None, "$\\chi^2 / \\mathrm{ndf}$"),
    ]

    for row_idx, (val_k, err_k, ylabel) in enumerate(metrics):
        # Colonna sinistra: scan su ch_max
        ax_l = axes[row_idx, 0]
        if rows_max:
            xs = [r["ch_max"] for r in rows_max]
            ys = [r[val_k] for r in rows_max]
            if err_k is not None:
                es = [r[err_k] for r in rows_max]
                ax_l.errorbar(xs, ys, yerr=es, fmt="o-", color="#1f5aa6", capsize=3, lw=1.4)
            else:
                ax_l.plot(xs, ys, "o-", color="#c1121f", lw=1.4)
                ax_l.axhline(1.0, color="gray", ls="--", lw=0.9)
            ax_l.axvline(ch_max_def, color="#2a9d47", ls=":", lw=1.2)
        ax_l.set_ylabel(ylabel)
        if row_idx == 0:
            ax_l.set_title(f"Stabilità vs $ch_{{\\max}}$ ($ch_{{\\min}}={ch_min_def}$)")
        if row_idx == 3:
            ax_l.set_xlabel("$ch_{\\max}$ [canali]")

        # Colonna destra: scan su ch_min
        ax_r = axes[row_idx, 1]
        if rows_min:
            xs = [r["ch_min"] for r in rows_min]
            ys = [r[val_k] for r in rows_min]
            if err_k is not None:
                es = [r[err_k] for r in rows_min]
                ax_r.errorbar(xs, ys, yerr=es, fmt="s-", color="#1f5aa6", capsize=3, lw=1.4)
            else:
                ax_r.plot(xs, ys, "s-", color="#c1121f", lw=1.4)
                ax_r.axhline(1.0, color="gray", ls="--", lw=0.9)
            ax_r.axvline(ch_min_def, color="#2a9d47", ls=":", lw=1.2)
        if row_idx == 0:
            ax_r.set_title(f"Stabilità vs $ch_{{\\min}}$ ($ch_{{\\max}}={ch_max_def}$)")
        if row_idx == 3:
            ax_r.set_xlabel("$ch_{\\min}$ [canali]")

    fig.suptitle("Studio di stabilità dei parametri Langaus rispetto al range di fit", y=0.995, fontsize=14)
    fig.tight_layout()
    save_figure(fig, plots_dir / "fit_range_stability")


def detect_residual_excesses(
    channels: np.ndarray,
    net_counts: np.ndarray,
    net_err: np.ndarray,
    fit_res: FitResult,
    ch_peak: int,
    rolling_window: int = 31,
    pull_threshold: float = 3.0,
    min_run_bins: int = 40,
) -> tuple[list[ExcessRegion], np.ndarray, np.ndarray, np.ndarray]:
    """Diagnostica i residui della Langaus singola e rileva eventuali eccessi coerenti.

    Restituisce:
    - lista di `ExcessRegion` con eccesso medio continuo > `pull_threshold` per almeno `min_run_bins` bin
    - y_model su tutto l'array `channels`
    - normalized_pulls su tutto l'array `channels` (NaN dove sigma <= 0)
    - rolling_pulls (media mobile su `rolling_window` bin)
    """
    y_model = langaus_model(
        channels,
        width=fit_res.params["Width"],
        mpv=fit_res.params["MPV"],
        area=fit_res.params["Area"],
        sigma_g=fit_res.params["Sigma_G"],
    )
    pulls = _safe_pulls(net_counts, y_model, net_err)
    valid = np.isfinite(pulls)

    # Calcola media mobile nella regione attiva (da poco prima di ch_min fino a ch_max)
    in_range = (channels >= fit_res.ch_min) & (channels <= fit_res.ch_max) & valid
    pulls_zero = np.where(in_range, pulls, 0.0)
    counts_valid = in_range.astype(np.float64)
    num = uniform_filter1d(pulls_zero, size=rolling_window, mode="constant")
    den = uniform_filter1d(counts_valid, size=rolling_window, mode="constant")
    rolling_pulls = np.full_like(channels, np.nan, dtype=np.float64)
    np.divide(num, den, out=rolling_pulls, where=den > 0.5)

    # Rapporto smussato Dati / Fit per distinguere deviazioni di forma (~3-7%) da vere strutture secondarie (>12%)
    y_smooth = uniform_filter1d(np.maximum(net_counts, 0.0), size=rolling_window, mode="nearest")
    m_smooth = uniform_filter1d(np.maximum(y_model, 0.0), size=rolling_window, mode="nearest")
    rel_ratio = np.full_like(channels, np.nan, dtype=np.float64)
    np.divide(y_smooth, m_smooth, out=rel_ratio, where=m_smooth > 5.0)

    # Cerca segmenti contigui di eccesso positivo (dati > modello) dentro il range di fit
    above = in_range & np.isfinite(rolling_pulls) & (rolling_pulls >= pull_threshold)
    regions: list[ExcessRegion] = []
    idx = 0
    n = len(channels)
    while idx < n:
        if above[idx]:
            start = idx
            while idx < n and above[idx]:
                idx += 1
            end = idx - 1
            if (end - start + 1) >= min_run_bins:
                seg_rolls = rolling_pulls[start : end + 1]
                local_peak_i = start + int(np.nanargmax(seg_rolls))
                peak_ch = float(channels[local_peak_i])
                max_pull = float(np.nanmax(seg_rolls))
                mean_pull = float(np.nanmean(seg_rolls))
                seg_ratios = rel_ratio[start : end + 1]
                max_ratio = float(np.nanmax(seg_ratios)) if np.any(np.isfinite(seg_ratios)) else 1.0

                # Distingue vere strutture staccate (pedestal o spalla con eccesso relativo >=12% o ben separate dal picco)
                # dalle lievi ondulazioni di forma sul picco ad altissima statistica
                if (ch_peak - 320 <= peak_ch <= ch_peak + 550) and max_ratio < 1.15:
                    loc_label = "near_peak_shape_deviation"
                elif peak_ch < ch_peak - 320:
                    loc_label = "low_channel_pedestal"
                else:
                    loc_label = "high_channel_shoulder"
                regions.append(
                    ExcessRegion(
                        ch_start=float(channels[start]),
                        ch_end=float(channels[end]),
                        peak_ch=peak_ch,
                        max_rolling_pull=max_pull,
                        mean_rolling_pull=mean_pull,
                        max_rel_ratio=max_ratio,
                        location_label=loc_label,
                    )
                )
        else:
            idx += 1

    return regions, y_model, pulls, rolling_pulls


def plot_diagnostic_residuals_log(
    channels: np.ndarray,
    net_counts: np.ndarray,
    net_err: np.ndarray,
    bkg_scaled: np.ndarray,
    fit_res: FitResult,
    y_model: np.ndarray,
    pulls: np.ndarray,
    rolling_pulls: np.ndarray,
    excess_regions: list[ExcessRegion],
    plots_dir: Path,
) -> None:
    """Grafico diagnostico in scala logaritmica della Langaus singola con residui e rapporto dati/fit."""
    x_lo = max(int(channels[0]), int(fit_res.ch_min) - 200)
    x_hi = min(int(channels[-1]), int(fit_res.ch_max) + 1200)
    mask = (channels >= x_lo) & (channels <= x_hi)

    fig, (ax_top, ax_pull, ax_rat) = plt.subplots(
        3,
        1,
        figsize=(10.5, 9.2),
        sharex=True,
        gridspec_kw={"height_ratios": [2.6, 1.3, 1.2], "hspace": 0.08},
    )

    # Pannello superiore (log)
    y_pos = np.where(net_counts[mask] > 0, net_counts[mask], np.nan)
    b_pos = np.where(bkg_scaled[mask] > 0, bkg_scaled[mask], np.nan)
    m_pos = np.where(y_model[mask] > 1e-2, y_model[mask], np.nan)
    ax_top.plot(channels[mask], y_pos, color="#1f5aa6", lw=0.9, label="Dati netti (fondo sottratto)")
    ax_top.plot(channels[mask], b_pos, color="#2a9d47", lw=0.8, alpha=0.8, label="Fondo riscalato")
    ax_top.plot(channels[mask], m_pos, color="#d62828", lw=1.8, label="Fit Langaus singola")
    ax_top.axvline(fit_res.ch_min, color="gray", ls="--", lw=1.0, label=f"Range fit [{int(fit_res.ch_min)}, {int(fit_res.ch_max)}]")
    ax_top.axvline(fit_res.ch_max, color="gray", ls="--", lw=1.0)
    for idx_r, reg in enumerate(excess_regions):
        lbl = "Regione eccesso residui (>3$\\sigma$)" if idx_r == 0 else None
        ax_top.axvspan(reg.ch_start, reg.ch_end, color="#e76f51", alpha=0.18, label=lbl)
    ax_top.set_yscale("log")
    ax_top.set_ylim(0.5, max(float(np.nanmax(y_pos)) * 2.5, 10.0))
    ax_top.set_ylabel("Conteggi / bin (log)")
    ax_top.set_title(
        f"Diagnostica residui Langaus singola in scala logaritmica "
        f"($\\chi^2/\\mathrm{{ndf}} = {fit_res.chi2_ndf:.2f}$)"
    )
    ax_top.legend(loc="upper right", frameon=True)

    # Pannello centrale: residui normalizzati + media mobile
    ax_pull.axhline(0.0, color="black", lw=0.9)
    ax_pull.axhspan(-1, 1, color="#a8dadc", alpha=0.35)
    ax_pull.axhspan(-3, 3, color="#a8dadc", alpha=0.15)
    ax_pull.plot(channels[mask], pulls[mask], ".", ms=1.8, color="#457b9d", alpha=0.45, label="Residui $(y-f)/\\sigma$")
    ax_pull.plot(channels[mask], rolling_pulls[mask], color="#d62828", lw=1.5, label="Media mobile (31 bin)")
    ax_pull.axvline(fit_res.ch_min, color="gray", ls="--", lw=1.0)
    ax_pull.axvline(fit_res.ch_max, color="gray", ls="--", lw=1.0)
    for reg in excess_regions:
        ax_pull.axvspan(reg.ch_start, reg.ch_end, color="#e76f51", alpha=0.18)
    # Limita y in modo leggibile senza tagliare il trend principale
    finite_rolls = rolling_pulls[mask & np.isfinite(rolling_pulls)]
    y_lim_p = max(6.0, min(25.0, float(np.nanmax(np.abs(finite_rolls))) * 1.3)) if len(finite_rolls) else 6.0
    ax_pull.set_ylim(-y_lim_p, y_lim_p)
    ax_pull.set_ylabel("$(y_i - f_i)/\\sigma_i$")
    ax_pull.legend(loc="upper right", fontsize=9, frameon=True)

    # Pannello inferiore: rapporto Dati / Fit
    ratio = np.full(int(np.sum(mask)), np.nan, dtype=np.float64)
    np.divide(
        net_counts[mask],
        y_model[mask],
        out=ratio,
        where=(y_model[mask] > 5.0) & (net_counts[mask] > 0.0),
    )
    ax_rat.axhline(1.0, color="black", lw=0.9)
    ax_rat.plot(channels[mask], ratio, ".", ms=2.0, color="#1f5aa6", alpha=0.55)
    ax_rat.axvline(fit_res.ch_min, color="gray", ls="--", lw=1.0)
    ax_rat.axvline(fit_res.ch_max, color="gray", ls="--", lw=1.0)
    for reg in excess_regions:
        ax_rat.axvspan(reg.ch_start, reg.ch_end, color="#e76f51", alpha=0.18)
    ax_rat.set_ylim(0.0, 2.5)
    ax_rat.set_ylabel("Dati / Fit")
    ax_rat.set_xlabel("Canale MCA")
    ax_rat.set_xlim(x_lo, x_hi)

    save_figure(fig, plots_dir / "diagnostic_langaus_residuals_log")


def run_bonus_two_component_fit(
    channels: np.ndarray,
    net_counts: np.ndarray,
    net_err: np.ndarray,
    single_fit: FitResult,
    excess_regions: list[ExcessRegion],
) -> dict[str, FitResult]:
    """Esegue i fit bonus a due componenti (Langaus+Gauss e Doppia Langaus) se rilevato un eccesso chiaro."""
    # Seleziona la struttura secondaria staccata con maggiore eccesso relativo Dati/Fit
    secondary = [r for r in excess_regions if r.location_label != "near_peak_shape_deviation"]
    target_reg = max(secondary, key=lambda r: r.max_rel_ratio) if secondary else max(
        excess_regions, key=lambda r: r.max_rel_ratio
    )

    ch_min = int(single_fit.ch_min)
    ch_max = int(single_fit.ch_max)
    mask = (channels >= ch_min) & (channels <= ch_max)
    x, y, s = channels[mask], net_counts[mask], net_err[mask]

    w1 = single_fit.params["Width"]
    mpv1 = single_fit.params["MPV"]
    a1 = single_fit.params["Area"]
    sg1 = single_fit.params["Sigma_G"]

    sec_center = target_reg.peak_ch
    sec_width = max((target_reg.ch_end - target_reg.ch_start) / 2.2, 120.0)
    # Stima l'area dell'eccesso nella finestra secondaria
    reg_mask = (x >= target_reg.ch_start) & (x <= target_reg.ch_end)
    y_single_reg = langaus_model(x[reg_mask], width=w1, mpv=mpv1, area=a1, sigma_g=sg1)
    excess_area_est = float(np.sum(np.maximum(y[reg_mask] - y_single_reg, 0.0)))
    sec_area = max(excess_area_est * 1.3, 0.01 * a1)

    c2_lo = max(float(x[0]), target_reg.ch_start - 350.0)
    c2_hi = min(float(x[-1]), target_reg.ch_end + 350.0)
    if target_reg.location_label == "high_channel_shoulder":
        c2_lo = max(c2_lo, mpv1 + 400.0)

    # Bonus 1: Langaus + Gauss (ancorata alla struttura secondaria rilevata)
    fit_lg_g = fit_chi2(
        model_fn=langaus_plus_gauss_model,
        x=x,
        y=y,
        sigma=s,
        param_names=["Width", "MPV", "Area", "Sigma_G", "G_Area", "G_Mean", "G_Sigma"],
        p0=[w1, mpv1, a1 * 0.96, sg1, sec_area, sec_center, sec_width],
        bounds=(
            [1.0, mpv1 - 150.0, 1.0, 0.5, 1.0, c2_lo, 20.0],
            [2000.0, mpv1 + 150.0, a1 * 5.0, 2000.0, a1 * 2.0, c2_hi, 1200.0],
        ),
        model_name="Bonus: Langaus + Gauss",
        dataset_label="Fondo sottratto (A)",
        ch_min=ch_min,
        ch_max=ch_max,
    )

    # Bonus 2: Doppia Langaus (ancorata alla struttura secondaria rilevata)
    fit_2lg = fit_chi2(
        model_fn=double_langaus_model,
        x=x,
        y=y,
        sigma=s,
        param_names=["Width1", "MPV1", "Area1", "Sigma_G1", "Width2", "MPV2", "Area2", "Sigma_G2"],
        p0=[w1, mpv1, a1 * 0.96, sg1, max(w1 * 0.8, 40.0), sec_center, sec_area, max(sec_width * 0.7, 80.0)],
        bounds=(
            [1.0, mpv1 - 150.0, 1.0, 0.5, 5.0, c2_lo, 1.0, 5.0],
            [
                2000.0,
                mpv1 + 150.0,
                a1 * 5.0,
                2000.0,
                1000.0,
                c2_hi,
                a1 * 2.0,
                1200.0,
            ],
        ),
        model_name="Bonus: Doppia Langaus",
        dataset_label="Fondo sottratto (A)",
        ch_min=ch_min,
        ch_max=ch_max,
    )

    return {"langaus_plus_gauss": fit_lg_g, "double_langaus": fit_2lg}


def plot_bonus_two_component(
    channels: np.ndarray,
    net_counts: np.ndarray,
    net_err: np.ndarray,
    single_fit: FitResult,
    bonus_fits: dict[str, FitResult],
    plots_dir: Path,
) -> FitResult:
    """Genera il grafico bonus (lineare + logaritmico + residui) per il miglior modello a due componenti."""
    best_key = min(bonus_fits.keys(), key=lambda k: bonus_fits[k].chi2_ndf)
    best = bonus_fits[best_key]

    x_lo = max(int(channels[0]), int(best.ch_min) - 150)
    x_hi = min(int(channels[-1]), int(best.ch_max) + 600)
    mask = (channels >= x_lo) & (channels <= x_hi)
    in_fit = (channels >= best.ch_min) & (channels <= best.ch_max)

    y_single = langaus_model(
        channels,
        width=single_fit.params["Width"],
        mpv=single_fit.params["MPV"],
        area=single_fit.params["Area"],
        sigma_g=single_fit.params["Sigma_G"],
    )

    if best_key == "langaus_plus_gauss":
        p = best.params
        y_comp1 = langaus_model(channels, width=p["Width"], mpv=p["MPV"], area=p["Area"], sigma_g=p["Sigma_G"])
        y_comp2 = (
            p["G_Area"]
            / (np.sqrt(2.0 * np.pi) * p["G_Sigma"])
            * np.exp(-0.5 * ((channels - p["G_Mean"]) / p["G_Sigma"]) ** 2)
        )
        comp2_label = f"Componente 2: Gauss ($\\mu={p['G_Mean']:.1f}$, $\\sigma={p['G_Sigma']:.1f}$)"
    else:
        p = best.params
        y_comp1 = langaus_model(channels, width=p["Width1"], mpv=p["MPV1"], area=p["Area1"], sigma_g=p["Sigma_G1"])
        y_comp2 = langaus_model(channels, width=p["Width2"], mpv=p["MPV2"], area=p["Area2"], sigma_g=p["Sigma_G2"])
        comp2_label = f"Componente 2: Langaus ($\\mathrm{{MPV}}_2={p['MPV2']:.1f}$, $W_2={p['Width2']:.1f}$)"

    y_tot = y_comp1 + y_comp2
    pulls_best = _safe_pulls(net_counts, y_tot, net_err)
    pulls_single = _safe_pulls(net_counts, y_single, net_err)

    fig, (ax_lin, ax_log, ax_res) = plt.subplots(
        3,
        1,
        figsize=(10.5, 10.2),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 2.2, 1.3], "hspace": 0.08},
    )

    # Pannello 1: scala lineare
    ax_lin.plot(channels[mask], net_counts[mask], color="#1f5aa6", lw=0.9, label="Dati netti")
    ax_lin.plot(channels[in_fit], y_single[in_fit], color="gray", ls="--", lw=1.3, label=f"Langaus singola ($\\chi^2/\\mathrm{{ndf}}={single_fit.chi2_ndf:.2f}$)")
    ax_lin.plot(channels[in_fit], y_tot[in_fit], color="#d62828", lw=1.9, label=f"{best.model_name} ($\\chi^2/\\mathrm{{ndf}}={best.chi2_ndf:.2f}$)")
    ax_lin.plot(channels[in_fit], y_comp1[in_fit], color="#f77f00", ls="-.", lw=1.2, label="Componente 1 (Langaus MIP)")
    ax_lin.plot(channels[in_fit], y_comp2[in_fit], color="#7b2cbf", ls=":", lw=1.6, label=comp2_label)
    ax_lin.set_ylabel("Conteggi netti / bin")
    ax_lin.set_title(f"Analisi bonus a due componenti: {best.model_name} vs Langaus singola")
    ax_lin.legend(loc="upper right", fontsize=9, frameon=True)

    # Pannello 2: scala logaritmica
    y_pos = np.where(net_counts[mask] > 0, net_counts[mask], np.nan)
    ax_log.plot(channels[mask], y_pos, color="#1f5aa6", lw=0.9)
    ax_log.plot(channels[in_fit], np.maximum(y_single[in_fit], 1e-2), color="gray", ls="--", lw=1.3)
    ax_log.plot(channels[in_fit], np.maximum(y_tot[in_fit], 1e-2), color="#d62828", lw=1.9)
    ax_log.plot(channels[in_fit], np.maximum(y_comp1[in_fit], 1e-2), color="#f77f00", ls="-.", lw=1.2)
    ax_log.plot(channels[in_fit], np.maximum(y_comp2[in_fit], 1e-2), color="#7b2cbf", ls=":", lw=1.6)
    ax_log.set_yscale("log")
    ax_log.set_ylim(0.5, max(float(np.nanmax(y_pos)) * 2.5, 10.0))
    ax_log.set_ylabel("Conteggi netti / bin (log)")

    # Pannello 3: residui normalizzati a confronto
    ax_res.axhline(0.0, color="black", lw=0.9)
    ax_res.axhspan(-1, 1, color="#a8dadc", alpha=0.35)
    ax_res.axhspan(-3, 3, color="#a8dadc", alpha=0.15)
    ax_res.plot(channels[in_fit], pulls_single[in_fit], ".", ms=1.8, color="gray", alpha=0.35, label="Residui Langaus singola")
    ax_res.plot(channels[in_fit], pulls_best[in_fit], ".", ms=2.0, color="#d62828", alpha=0.55, label=f"Residui {best.model_name}")
    ax_res.set_ylim(-10, 10)
    ax_res.set_ylabel("$(y_i - f_i)/\\sigma_i$")
    ax_res.set_xlabel("Canale MCA")
    ax_res.set_xlim(x_lo, x_hi)
    ax_res.legend(loc="upper right", fontsize=9, frameon=True)

    save_figure(fig, plots_dir / "bonus_two_component_fit")
    return best


def plot_final_langaus(
    channels: np.ndarray,
    net_counts: np.ndarray,
    net_err: np.ndarray,
    bkg_scaled: np.ndarray,
    fit_res: FitResult,
    k_scale: float,
    plots_dir: Path,
) -> None:
    """Fase 5.1: Grafico finale stile relazione scientifica con box statistico e pannello residui."""
    x_lo = max(int(channels[0]), int(fit_res.ch_min) - 180)
    x_hi = min(int(channels[-1]), int(fit_res.ch_max) + 500)
    mask = (channels >= x_lo) & (channels <= x_hi)
    in_fit = (channels >= fit_res.ch_min) & (channels <= fit_res.ch_max)

    y_fit_in = langaus_model(
        channels[in_fit],
        width=fit_res.params["Width"],
        mpv=fit_res.params["MPV"],
        area=fit_res.params["Area"],
        sigma_g=fit_res.params["Sigma_G"],
    )
    pulls = _safe_pulls(net_counts[in_fit], y_fit_in, net_err[in_fit])

    fig, (ax_main, ax_res) = plt.subplots(
        2,
        1,
        figsize=(10.2, 7.6),
        sharex=True,
        gridspec_kw={"height_ratios": [3.0, 1.15], "hspace": 0.07},
    )

    # Dati sperimentali (blu), fondo riscalato (verde), curva di fit (rosso)
    stride = max(1, int(np.sum(mask)) // 550)
    idx_m = np.where(mask)[0][::stride]
    ax_main.errorbar(
        channels[idx_m],
        net_counts[idx_m],
        yerr=net_err[idx_m],
        fmt=".",
        ms=2.6,
        lw=0.65,
        color="#1f5aa6",
        ecolor="#6b9bd2",
        label="Dati sperimentali (fondo sottratto)",
        zorder=2,
    )
    ax_main.step(
        channels[mask],
        bkg_scaled[mask],
        where="mid",
        color="#2a9d47",
        lw=1.3,
        label=f"Fondo riscalato ($k = {k_scale:.4f}$)",
        zorder=3,
    )
    ax_main.plot(
        channels[in_fit],
        y_fit_in,
        color="#d62828",
        lw=2.1,
        label="Fit Langaus ($\\mathrm{Landau} \\otimes \\mathrm{Gauss}$)",
        zorder=4,
    )
    ax_main.axvline(fit_res.ch_min, color="gray", ls="--", lw=0.9)
    ax_main.axvline(fit_res.ch_max, color="gray", ls="--", lw=0.9)

    p, e = fit_res.params, fit_res.errors
    stats_text = "\n".join(
        [
            f"Fit Langaus [{int(fit_res.ch_min)}, {int(fit_res.ch_max)}]",
            f"MPV         = {p['MPV']:.2f} ± {e['MPV']:.2f} ch",
            f"Width (ξ)   = {p['Width']:.2f} ± {e['Width']:.2f} ch",
            f"Sigma_G     = {p['Sigma_G']:.2f} ± {e['Sigma_G']:.2f} ch",
            f"Area        = {p['Area']:.3e} ± {e['Area']:.1e}",
            f"Picco curva = {fit_res.curve_mode_ch:.1f} ch",
            f"χ² / ndf    = {fit_res.chi2:.1f} / {fit_res.ndf} ({fit_res.chi2_ndf:.2f})",
        ]
    )
    ax_main.text(
        0.56,
        0.69,
        stats_text,
        transform=ax_main.transAxes,
        ha="left",
        va="top",
        multialignment="left",
        fontsize=9.2,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.48", "facecolor": "white", "edgecolor": "#333333", "alpha": 0.94},
    )
    ax_main.set_ylabel("Conteggi / bin")
    ax_main.set_title("Spettro di perdita di energia ($^{90}\\mathrm{Sr}/^{90}\\mathrm{Y}$, Si 200 $\\mu$m) — Fit Langaus")
    ax_main.legend(loc="upper right", frameon=True)

    # Residui normalizzati
    ax_res.axhline(0.0, color="black", lw=0.9)
    ax_res.axhspan(-1.0, 1.0, color="#a8dadc", alpha=0.4, label="$\\pm 1\\sigma$")
    ax_res.axhspan(-3.0, 3.0, color="#a8dadc", alpha=0.18, label="$\\pm 3\\sigma$")
    ax_res.plot(channels[in_fit], pulls, ".", ms=2.0, color="#1f5aa6", alpha=0.65)
    ax_res.axvline(fit_res.ch_min, color="gray", ls="--", lw=0.9)
    ax_res.axvline(fit_res.ch_max, color="gray", ls="--", lw=0.9)
    finite_p = pulls[np.isfinite(pulls)]
    p_lim = max(5.0, min(15.0, float(np.percentile(np.abs(finite_p), 98)) * 1.25)) if len(finite_p) else 5.0
    ax_res.set_ylim(-p_lim, p_lim)
    ax_res.set_ylabel("$(y_i - f_i) / \\sigma_i$")
    ax_res.set_xlabel("Canale MCA")
    ax_res.set_xlim(x_lo, x_hi)
    ax_res.legend(loc="upper right", ncol=2, fontsize=8.5, frameon=True)

    save_figure(fig, plots_dir / "fit_langaus_subtracted")


def plot_models_comparison(
    channels: np.ndarray,
    net_counts: np.ndarray,
    net_err: np.ndarray,
    fits: dict[str, FitResult],
    plots_dir: Path,
) -> None:
    """Grafico comparativo: Landau pura vs Langaus (A) sottratto vs Langaus (B) non sottratto."""
    f_pure = fits["pure_landau"]
    f_a = fits["langaus_sub"]
    f_b = fits["langaus_nosub"]

    x_lo = max(int(channels[0]), int(min(f_a.ch_min, f_b.ch_min)) - 150)
    x_hi = min(int(channels[-1]), int(max(f_a.ch_max, f_b.ch_max)) + 400)
    mask = (channels >= x_lo) & (channels <= x_hi)
    in_a = (channels >= f_a.ch_min) & (channels <= f_a.ch_max)
    in_b = (channels >= f_b.ch_min) & (channels <= f_b.ch_max)

    y_pure = pure_landau_model(
        channels[in_a], width=f_pure.params["Width"], mpv=f_pure.params["MPV"], area=f_pure.params["Area"]
    )
    y_a = langaus_model(
        channels[in_a],
        width=f_a.params["Width"],
        mpv=f_a.params["MPV"],
        area=f_a.params["Area"],
        sigma_g=f_a.params["Sigma_G"],
    )
    y_b = langaus_model(
        channels[in_b],
        width=f_b.params["Width"],
        mpv=f_b.params["MPV"],
        area=f_b.params["Area"],
        sigma_g=f_b.params["Sigma_G"],
    )

    fig, (ax_top, ax_res) = plt.subplots(
        2,
        1,
        figsize=(10.2, 7.4),
        sharex=True,
        gridspec_kw={"height_ratios": [2.8, 1.3], "hspace": 0.07},
    )
    ax_top.plot(channels[mask], net_counts[mask], color="#1f5aa6", lw=0.9, alpha=0.85, label="Dati netti")
    ax_top.plot(
        channels[in_a],
        y_pure,
        color="#f77f00",
        ls="--",
        lw=1.7,
        label=f"Landau pura ($\\chi^2/\\mathrm{{ndf}} = {f_pure.chi2_ndf:.2f}$)",
    )
    ax_top.plot(
        channels[in_a],
        y_a,
        color="#d62828",
        lw=2.0,
        label=f"Langaus (A) sottratto ($\\chi^2/\\mathrm{{ndf}} = {f_a.chi2_ndf:.2f}$)",
    )
    ax_top.plot(
        channels[in_b],
        y_b,
        color="#2a9d47",
        ls=":",
        lw=2.0,
        label=f"Langaus (B) non sottratto ($\\chi^2/\\mathrm{{ndf}} = {f_b.chi2_ndf:.2f}$)",
    )
    ax_top.set_ylabel("Conteggi / bin")
    ax_top.set_title("Confronto modelli di fit: Landau pura vs Langaus (A) vs Langaus (B)")
    ax_top.legend(loc="upper right", frameon=True)

    pull_pure = _safe_pulls(net_counts[in_a], y_pure, net_err[in_a])
    pull_a = _safe_pulls(net_counts[in_a], y_a, net_err[in_a])
    ax_res.axhline(0.0, color="black", lw=0.9)
    ax_res.axhspan(-3.0, 3.0, color="#a8dadc", alpha=0.22)
    ax_res.plot(channels[in_a], pull_pure, ".", ms=1.8, color="#f77f00", alpha=0.45, label="Residui Landau pura")
    ax_res.plot(channels[in_a], pull_a, ".", ms=2.0, color="#d62828", alpha=0.65, label="Residui Langaus (A)")
    ax_res.set_ylim(-15, 15)
    ax_res.set_ylabel("$(y_i - f_i) / \\sigma_i$")
    ax_res.set_xlabel("Canale MCA")
    ax_res.set_xlim(x_lo, x_hi)
    ax_res.legend(loc="upper right", fontsize=9, frameon=True)

    save_figure(fig, plots_dir / "fit_models_comparison")


def _fmt_val_err(val: float | None, err: float | None, sci: bool = False) -> str:
    if val is None or err is None:
        return "—"
    if sci:
        return f"({val:.4e} ± {err:.2e})"
    return f"{val:.2f} ± {err:.2f}"


def _fmt_val_err_tex(val: float | None, err: float | None, sci: bool = False) -> str:
    if val is None or err is None:
        return "---"
    if sci:
        exp = int(np.floor(np.log10(abs(val)))) if val != 0 else 0
        mant = val / (10**exp)
        emant = err / (10**exp)
        decimals = 4 if emant < 0.005 else 3
        return f"$({mant:.{decimals}f} \\pm {emant:.{decimals}f}) \\times 10^{{{exp}}}$"
    return f"${val:.2f} \\pm {err:.2f}$"


def write_summary_reports(
    metadata: dict[str, Any],
    range_info: AutoRangeInfo,
    used_range: tuple[int, int, int],
    fits: dict[str, FitResult],
    stability_rows: list[dict[str, Any]],
    excess_regions: list[ExcessRegion],
    bonus_fits: dict[str, FitResult] | None,
    output_dir: Path,
) -> None:
    """Fase 5.2: Scrive outputs/fit_summary.md e outputs/fit_summary.tex."""
    ch_min, ch_max, ch_min_nosub = used_range
    k_scale = float(metadata["background_scale_factor_k"])
    thickness_um = metadata["experiment"]["detector_thickness_um"]

    ordered = [fits["pure_landau"], fits["langaus_sub"], fits["langaus_nosub"]]

    # --- Markdown ---
    md_lines = [
        "# Riepilogo Analisi e Fit Distribuzione di Landau ($^{90}$Sr / $^{90}$Y)",
        "",
        "## Contesto Sperimentale e Pre-analisi",
        f"- **Rivelatore**: Silicio, spessore `{thickness_um:.0f} um`, analisi in **canali MCA** (nessuna calibrazione in energia).",
        f"- **Segnale**: `{metadata['signal']['filename']}` — `live_time = {metadata['signal']['live_time_s']:.2f} s`, "
        f"`real_time = {metadata['signal']['real_time_s']:.2f} s`, `dead_time = {metadata['signal']['dead_time_pct']:.4f}%`, "
        f"conteggi totali = `{metadata['signal']['total_counts']:,}`.",
        f"- **Fondo**: `{metadata['background']['filename']}` — `live_time = {metadata['background']['live_time_s']:.2f} s`, "
        f"`real_time = {metadata['background']['real_time_s']:.2f} s`, `dead_time = {metadata['background']['dead_time_pct']:.4f}%`, "
        f"conteggi totali = `{metadata['background']['total_counts']:,}`.",
        f"- **Fattore di scala del fondo**: $k = t_{{\\text{{live, sig}}}} / t_{{\\text{{live, bkg}}}} = {k_scale:.6f}$.",
        f"- **Range di fit utilizzato**: `[{ch_min}, {ch_max}]` (sottratto A), `[{ch_min_nosub}, {ch_max}]` (non sottratto B).",
        f"- **Nota stima automatica**: {range_info.rationale}",
        f"- **Ottimizzatore**: `{fits['langaus_sub'].optimizer_used}` (convenzione parametri identica a `ROOT::TMath::Landau` / `langaus.C`).",
        "",
        "## Confronto Fit Baseline (Landau pura vs Langaus)",
        "",
        "| Modello | Spettro | Range [ch] | MPV [ch] | Width ($\\xi$) [ch] | $\\sigma_G$ [ch] | Area | Picco curva [ch] | $\\chi^2 / \\text{ndf}$ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for f in ordered:
        md_lines.append(
            f"| {f.model_name} | {f.dataset_label} | [{int(f.ch_min)}, {int(f.ch_max)}] "
            f"| {_fmt_val_err(f.params.get('MPV'), f.errors.get('MPV'))} "
            f"| {_fmt_val_err(f.params.get('Width'), f.errors.get('Width'))} "
            f"| {_fmt_val_err(f.params.get('Sigma_G'), f.errors.get('Sigma_G'))} "
            f"| {_fmt_val_err(f.params.get('Area'), f.errors.get('Area'), sci=True)} "
            f"| {f.curve_mode_ch:.1f} "
            f"| {f.chi2:.1f} / {f.ndf} (**{f.chi2_ndf:.2f}**) |"
        )

    # Differenza sistematica (A) vs (B)
    fa, fb = fits["langaus_sub"], fits["langaus_nosub"]
    dmpv = fa.params["MPV"] - fb.params["MPV"]
    dw = fa.params["Width"] - fb.params["Width"]
    dsg = fa.params["Sigma_G"] - fb.params["Sigma_G"]
    md_lines.extend(
        [
            "",
            "### Confronto sistematico (A) Fondo sottratto vs (B) Non sottratto",
            f"- $\\Delta \\text{{MPV}} = {dmpv:+.3f}$ ch ({dmpv / fa.params['MPV'] * 100:+.4f}%)",
            f"- $\\Delta \\text{{Width}} = {dw:+.3f}$ ch ({dw / fa.params['Width'] * 100:+.4f}%)",
            f"- $\\Delta \\sigma_G = {dsg:+.3f}$ ch ({dsg / fa.params['Sigma_G'] * 100:+.4f}%)",
            "",
            "## Studio di Stabilita' rispetto al Range di Fit (Langaus sottratto)",
            "",
            "| Tipo scan | Range [ch] | MPV [ch] | Width [ch] | $\\sigma_G$ [ch] | Picco curva [ch] | $\\chi^2 / \\text{ndf}$ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in stability_rows:
        md_lines.append(
            f"| `{r['scan_type']}` | [{r['ch_min']}, {r['ch_max']}] "
            f"| {r['MPV']:.2f} ± {r['MPV_err']:.2f} "
            f"| {r['Width']:.2f} ± {r['Width_err']:.2f} "
            f"| {r['Sigma_G']:.2f} ± {r['Sigma_G_err']:.2f} "
            f"| {r['curve_mode_ch']:.1f} "
            f"| {r['chi2_ndf']:.2f} (ndf={r['ndf']}) |"
        )

    md_lines.extend(["", "## Diagnostica Residui (Scala Logaritmica) ed Eventuale Fit Bonus"])
    if excess_regions:
        md_lines.append("Rilevate le seguenti regioni con eccesso coerente (media mobile 31 bin dei residui normalizzati $> +3\\sigma$):")
        for reg in excess_regions:
            md_lines.append(
                f"- **[{int(reg.ch_start)}, {int(reg.ch_end)}] ch** (`{reg.location_label}`): "
                f"picco eccesso a ch `{reg.peak_ch:.0f}`, max media mobile = `+{reg.max_rolling_pull:.2f} sigma`, "
                f"media nella regione = `+{reg.mean_rolling_pull:.2f} sigma`, max Dati/Fit = `{reg.max_rel_ratio:.2f}`."
            )
        if bonus_fits:
            md_lines.extend(
                [
                    "",
                    "### Confronto Fit Bonus a Due Componenti (sullo stesso range della Langaus A)",
                    "",
                    "| Modello | Range [ch] | Parametri principali | $\\chi^2 / \\text{ndf}$ |",
                    "| :--- | :---: | :--- | :---: |",
                    f"| Langaus singola (A) | [{int(fa.ch_min)}, {int(fa.ch_max)}] "
                    f"| MPV={fa.params['MPV']:.2f}±{fa.errors['MPV']:.2f}, W={fa.params['Width']:.2f}±{fa.errors['Width']:.2f}, "
                    f"$\\sigma_G$={fa.params['Sigma_G']:.2f}±{fa.errors['Sigma_G']:.2f} "
                    f"| {fa.chi2:.1f} / {fa.ndf} (**{fa.chi2_ndf:.2f}**) |",
                ]
            )
            flg = bonus_fits["langaus_plus_gauss"]
            p, e = flg.params, flg.errors
            md_lines.append(
                f"| {flg.model_name} | [{int(flg.ch_min)}, {int(flg.ch_max)}] "
                f"| MPV={p['MPV']:.2f}±{e['MPV']:.2f}, W={p['Width']:.2f}±{e['Width']:.2f}, $\\sigma_G$={p['Sigma_G']:.2f}±{e['Sigma_G']:.2f}; "
                f"Gauss: $\\mu$={p['G_Mean']:.1f}±{e['G_Mean']:.1f}, $\\sigma$={p['G_Sigma']:.1f}±{e['G_Sigma']:.1f} "
                f"| {flg.chi2:.1f} / {flg.ndf} (**{flg.chi2_ndf:.2f}**) |"
            )
            f2 = bonus_fits["double_langaus"]
            p, e = f2.params, f2.errors
            md_lines.append(
                f"| {f2.model_name} | [{int(f2.ch_min)}, {int(f2.ch_max)}] "
                f"| C1: MPV={p['MPV1']:.2f}±{e['MPV1']:.2f}, W={p['Width1']:.2f}±{e['Width1']:.2f}, $\\sigma_G$={p['Sigma_G1']:.2f}±{e['Sigma_G1']:.2f}; "
                f"C2: MPV={p['MPV2']:.1f}±{e['MPV2']:.1f}, W={p['Width2']:.1f}±{e['Width2']:.1f}, $\\sigma_G$={p['Sigma_G2']:.1f}±{e['Sigma_G2']:.1f} "
                f"| {f2.chi2:.1f} / {f2.ndf} (**{f2.chi2_ndf:.2f}**) |"
            )
    else:
        md_lines.append(
            "Nessuna regione con eccesso coerente (> +3 sigma su >= 40 bin consecutivi) rilevata nei residui della Langaus singola; "
            "fit bonus a due componenti non attivato."
        )

    md_path = output_dir / "fit_summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # --- LaTeX (booktabs) ---
    tex_lines = [
        "% Tabella generata automaticamente da src/analyze_landau.py (richiede \\usepackage{booktabs})",
        "\\begin{table}[htbp]",
        "  \\centering",
        "  \\caption{Confronto dei parametri di fit (in canali MCA) per lo spettro $^{90}\\mathrm{Sr}/^{90}\\mathrm{Y}$ su rivelatore al silicio da $200\\,\\mu\\mathrm{m}$ (convenzione parametri \\texttt{ROOT::TMath::Landau} / \\texttt{langaus.C}).}",
        "  \\label{tab:landau_fit_summary}",
        "  \\resizebox{\\textwidth}{!}{%",
        "  \\begin{tabular}{llcccccc}",
        "    \\toprule",
        "    Modello & Spettro & Range [ch] & MPV [ch] & Width ($\\xi$) [ch] & $\\sigma_G$ [ch] & Area & $\\chi^2/\\mathrm{ndf}$ \\\\",
        "    \\midrule",
    ]
    for f in ordered:
        tex_lines.append(
            f"    {f.model_name} & {f.dataset_label} & $[{int(f.ch_min)}, {int(f.ch_max)}]$ "
            f"& {_fmt_val_err_tex(f.params.get('MPV'), f.errors.get('MPV'))} "
            f"& {_fmt_val_err_tex(f.params.get('Width'), f.errors.get('Width'))} "
            f"& {_fmt_val_err_tex(f.params.get('Sigma_G'), f.errors.get('Sigma_G'))} "
            f"& {_fmt_val_err_tex(f.params.get('Area'), f.errors.get('Area'), sci=True)} "
            f"& ${f.chi2:.1f}/{f.ndf} = {f.chi2_ndf:.2f}$ \\\\"
        )
    if bonus_fits:
        tex_lines.append("    \\midrule")
        for key in ("langaus_plus_gauss", "double_langaus"):
            fb_item = bonus_fits[key]
            mpv_k = "MPV" if "MPV" in fb_item.params else "MPV1"
            w_k = "Width" if "Width" in fb_item.params else "Width1"
            sg_k = "Sigma_G" if "Sigma_G" in fb_item.params else "Sigma_G1"
            a_k = "Area" if "Area" in fb_item.params else "Area1"
            tex_lines.append(
                f"    {fb_item.model_name} (comp.~1) & {fb_item.dataset_label} & $[{int(fb_item.ch_min)}, {int(fb_item.ch_max)}]$ "
                f"& {_fmt_val_err_tex(fb_item.params.get(mpv_k), fb_item.errors.get(mpv_k))} "
                f"& {_fmt_val_err_tex(fb_item.params.get(w_k), fb_item.errors.get(w_k))} "
                f"& {_fmt_val_err_tex(fb_item.params.get(sg_k), fb_item.errors.get(sg_k))} "
                f"& {_fmt_val_err_tex(fb_item.params.get(a_k), fb_item.errors.get(a_k), sci=True)} "
                f"& ${fb_item.chi2:.1f}/{fb_item.ndf} = {fb_item.chi2_ndf:.2f}$ \\\\"
            )
    tex_lines.extend(
        [
            "    \\bottomrule",
            "  \\end{tabular}%",
            "  }",
            "\\end{table}",
        ]
    )
    tex_path = output_dir / "fit_summary.tex"
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analisi completa spettro Landau: sottrazione fondo, fit Landau/Langaus, stabilita' range e diagnostica residui."
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
        help="Cartella con landau.csv, background.csv e metadata.json (default: data/processed).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Cartella di output per plot e tabelle riassuntive (default: outputs).",
    )
    parser.add_argument("--ch-min", type=int, default=None, help="Sovrascrive il ch_min stimato automaticamente.")
    parser.add_argument("--ch-max", type=int, default=None, help="Sovrascrive il ch_max stimato automaticamente.")
    parser.add_argument(
        "--ch-min-nosub",
        type=int,
        default=None,
        help="Sovrascrive ch_min per il fit (B) su spettro non sottratto.",
    )
    parser.add_argument(
        "--min-counts",
        type=float,
        default=20.0,
        help="Soglia minima di conteggi/bin per il taglio automatico della coda ch_max (default: 20).",
    )
    parser.add_argument(
        "--rebin",
        type=int,
        default=1,
        help="Fattore intero di rebinning (default: 1 = nessun rebinning).",
    )
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    meta_path = args.processed_dir / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"File metadati non trovato: {meta_path}. Esegui prima `src/convert_chn.py`.")

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    lt_sig = float(metadata["signal"]["live_time_s"])
    lt_bkg = float(metadata["background"]["live_time_s"])
    if lt_sig <= 0.0 or lt_bkg <= 0.0:
        raise ValueError(
            f"live_time non valido nei metadati (sig={lt_sig}, bkg={lt_bkg}). "
            "Impossibile normalizzare il fondo senza inventare valori."
        )
    k_scale = lt_sig / lt_bkg

    ch_s, cnt_s, _ = load_spectrum_csv(args.processed_dir / "landau.csv")
    ch_b, cnt_b, _ = load_spectrum_csv(args.processed_dir / "background.csv")
    if len(ch_s) != len(ch_b) or not np.allclose(ch_s, ch_b):
        raise ValueError("I canali di landau.csv e background.csv non coincidono.")

    channels, sig_counts, sig_err = rebin_spectrum(ch_s, cnt_s, args.rebin)
    _, bkg_counts, _ = rebin_spectrum(ch_b, cnt_b, args.rebin)
    bkg_scaled, _, net_counts, net_err = subtract_background(sig_counts, bkg_counts, k_scale)

    range_info = estimate_fit_range(
        channels=channels,
        sig_counts=sig_counts,
        bkg_scaled=bkg_scaled,
        net_counts=net_counts,
        min_counts=args.min_counts * args.rebin,
    )
    ch_min = args.ch_min if args.ch_min is not None else range_info.ch_min
    ch_max = args.ch_max if args.ch_max is not None else range_info.ch_max
    ch_min_nosub = args.ch_min_nosub if args.ch_min_nosub is not None else range_info.ch_min_nosub

    plots_dir = args.output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("FASE 3 — PRE-ANALISI E STIMA RANGE DI FIT")
    print("=" * 72)
    print(f"Fattore normalizzazione fondo : k = {k_scale:.6f}")
    print(f"Picco Landau (smussato)       : ch ~ {range_info.ch_peak} ({range_info.peak_counts_smooth:.0f} conteggi/bin)")
    print(f"Stima automatica range        : [{range_info.ch_min}, {range_info.ch_max}] (nosub min={range_info.ch_min_nosub})")
    print(f"Range effettivamente usato    : [{ch_min}, {ch_max}] (nosub min={ch_min_nosub})")
    print(f"Motivazione                   : {range_info.rationale}")

    plot_exploratory(channels, sig_counts, bkg_scaled, net_counts, net_err, k_scale, ch_min, ch_max, plots_dir)

    print("\n" + "=" * 72)
    print("FASE 4 — FIT BASELINE (LANDAU PURA vs LANGAUS A/B)")
    print("=" * 72)
    fits = run_baseline_fits(channels, sig_counts, sig_err, net_counts, net_err, ch_min, ch_max, ch_min_nosub)
    for key in ("pure_landau", "langaus_sub", "langaus_nosub"):
        f = fits[key]
        print(
            f"{f.model_name:14s} [{int(f.ch_min):4d},{int(f.ch_max):4d}] | "
            f"MPV={f.params['MPV']:7.2f}±{f.errors['MPV']:.2f} | "
            f"W={f.params['Width']:6.2f}±{f.errors['Width']:.2f} | "
            f"SG={f.params.get('Sigma_G', float('nan')):6.2f} | "
            f"chi2/ndf={f.chi2:.1f}/{f.ndf} ({f.chi2_ndf:.2f})"
        )

    print("\n" + "=" * 72)
    print("STUDIO DI STABILITA' SUL RANGE DI FIT")
    print("=" * 72)
    stability_rows = run_range_stability_study(
        channels, net_counts, net_err, fits["langaus_sub"], range_info.ch_peak, ch_min, ch_max
    )
    for r in stability_rows:
        print(
            f"{r['scan_type']:20s} [{r['ch_min']:4d},{r['ch_max']:4d}] | "
            f"MPV={r['MPV']:7.2f}±{r['MPV_err']:.2f} | "
            f"W={r['Width']:6.2f}±{r['Width_err']:.2f} | "
            f"SG={r['Sigma_G']:6.2f}±{r['Sigma_G_err']:.2f} | "
            f"chi2/ndf={r['chi2_ndf']:.2f}"
        )
    plot_range_stability(stability_rows, ch_min, ch_max, plots_dir)

    print("\n" + "=" * 72)
    print("DIAGNOSTICA RESIDUI (LOG) & CONTROLLO STRUTTURE SECONDARIE")
    print("=" * 72)
    excess_regions, y_model_all, pulls_all, rolling_pulls = detect_residual_excesses(
        channels, net_counts, net_err, fits["langaus_sub"], range_info.ch_peak
    )
    plot_diagnostic_residuals_log(
        channels, net_counts, net_err, bkg_scaled, fits["langaus_sub"], y_model_all, pulls_all, rolling_pulls, excess_regions, plots_dir
    )

    bonus_fits: dict[str, FitResult] | None = None
    clear_secondary = [
        r
        for r in excess_regions
        if r.location_label != "near_peak_shape_deviation" and r.max_rolling_pull >= 4.0
    ]
    if clear_secondary:
        print(f"Rilevata struttura secondaria staccata nei residui ({len(clear_secondary)} regione/i):")
        for reg in clear_secondary:
            print(
                f"  - [{int(reg.ch_start)}, {int(reg.ch_end)}] ({reg.location_label}): "
                f"picco ch={reg.peak_ch:.0f}, max_rolling_pull=+{reg.max_rolling_pull:.2f} sigma, "
                f"max Dati/Fit={reg.max_rel_ratio:.2f}"
            )
        bonus_fits = run_bonus_two_component_fit(channels, net_counts, net_err, fits["langaus_sub"], clear_secondary)
        best_bonus = plot_bonus_two_component(channels, net_counts, net_err, fits["langaus_sub"], bonus_fits, plots_dir)
        for bk, bf in bonus_fits.items():
            print(f"  {bf.model_name:24s} | chi2/ndf = {bf.chi2:.1f}/{bf.ndf} ({bf.chi2_ndf:.2f})")
        print(f"  -> Grafico bonus salvato per il modello migliore: {best_bonus.model_name}")
    else:
        print("Nessun eccesso secondario significativo rilevato; fit bonus a due componenti saltato.")

    plot_final_langaus(channels, net_counts, net_err, bkg_scaled, fits["langaus_sub"], k_scale, plots_dir)
    plot_models_comparison(channels, net_counts, net_err, fits, plots_dir)
    write_summary_reports(
        metadata=metadata,
        range_info=range_info,
        used_range=(ch_min, ch_max, ch_min_nosub),
        fits=fits,
        stability_rows=stability_rows,
        excess_regions=excess_regions,
        bonus_fits=bonus_fits,
        output_dir=args.output_dir,
    )

    print("\n" + "=" * 72)
    print(f"Output salvati in: {args.output_dir.resolve()}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
