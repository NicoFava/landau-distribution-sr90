"""Suite di test automatici per la pipeline di analisi spettro Landau (.Chn)."""

from __future__ import annotations

from pathlib import Path
import struct
import subprocess

import numpy as np
import pytest

from src.analyze_landau import (
    estimate_fit_range,
    rebin_spectrum,
    subtract_background,
)
from src.chn_parser import ORTEC_HEADER_FMT, parse_chn, parse_chn_bytes
from src.landau_models import (
    estimate_initial_landau_params,
    fit_chi2,
    landau_pdf_root,
    langaus_model,
    pure_landau_model,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_synthetic_chn(
    counts: list[int],
    real_ticks: int = 5000,
    live_ticks: int = 4900,
    magic: int = -1,
    chan_offset: int = 0,
) -> bytes:
    header = struct.pack(
        ORTEC_HEADER_FMT,
        magic,
        1,
        1,
        b"30",
        real_ticks,
        live_ticks,
        b"02Dec261",
        b"1200",
        chan_offset,
        len(counts),
    )
    body = np.asarray(counts, dtype="<u4").tobytes()
    return header + body


def test_parse_real_chn_files() -> None:
    sig_path = PROJECT_ROOT / "landau.Chn"
    bkg_path = PROJECT_ROOT / "background.Chn"
    if not (sig_path.exists() and bkg_path.exists()):
        pytest.skip("File .Chn sperimentali non presenti in questo clone locale")

    sig = parse_chn(sig_path)
    bkg = parse_chn(bkg_path)

    assert sig.n_channels == 16384
    assert bkg.n_channels == 16384
    assert sig.magic == -1 and bkg.magic == -1
    assert sig.live_time_s == pytest.approx(80270.58, abs=1e-2)
    assert sig.real_time_s == pytest.approx(81083.38, abs=1e-2)
    assert bkg.live_time_s == pytest.approx(86011.48, abs=1e-2)
    assert bkg.real_time_s == pytest.approx(86014.72, abs=1e-2)
    assert sig.total_counts == 20061709
    assert bkg.total_counts == 2025
    assert sig.anomalies == []
    assert bkg.anomalies == []


def test_parse_chn_anomalies_and_invalid_magic() -> None:
    zero_live = _make_synthetic_chn([1, 2, 3, 4], real_ticks=100, live_ticks=0)
    spec = parse_chn_bytes(zero_live, filename="zero_live.Chn")
    assert spec.live_time_s == 0.0
    assert any("live_time nullo" in msg for msg in spec.anomalies)

    bad_magic = _make_synthetic_chn([1, 2, 3, 4], magic=42)
    with pytest.raises(ValueError, match="magic=42"):
        parse_chn_bytes(bad_magic, filename="bad.Chn")


def test_background_subtraction_and_rebin() -> None:
    sig = np.array([100.0, 200.0, 300.0, 400.0])
    bkg = np.array([10.0, 20.0, 30.0, 40.0])
    k = 0.5
    bkg_s, bkg_se, net, net_e = subtract_background(sig, bkg, k)
    assert np.allclose(bkg_s, [5.0, 10.0, 15.0, 20.0])
    assert np.allclose(bkg_se, k * np.sqrt(bkg))
    assert np.allclose(net, sig - k * bkg)
    assert np.allclose(net_e, np.sqrt(sig + (k**2) * bkg))

    ch = np.arange(4, dtype=float)
    ch_r, cnt_r, sig_r = rebin_spectrum(ch, sig, factor=2)
    assert np.allclose(ch_r, [0.5, 2.5])
    assert np.allclose(cnt_r, [300.0, 700.0])
    assert np.allclose(sig_r, np.sqrt([300.0, 700.0]))


def test_landau_root_convention_peak_and_norm() -> None:
    mpv = 920.0
    width = 90.0
    x = np.linspace(mpv - 500.0, mpv + 50000.0, 100000)
    pdf = landau_pdf_root(x, mpv=mpv, width=width)
    # Verifica posizione esatta del massimo
    x_fine = np.linspace(mpv - 5.0, mpv + 5.0, 10001)
    peak_x = x_fine[int(np.argmax(landau_pdf_root(x_fine, mpv=mpv, width=width)))]
    assert peak_x == pytest.approx(mpv, abs=0.02)
    # Verifica normalizzazione quasi unitaria (la coda di Landau decade lentamente come 1/x^2)
    integral = float(np.trapezoid(pdf, x))
    assert 0.99 < integral <= 1.001


def test_landau_matches_pyroot_when_available() -> None:
    """Cross-check numerico esatto contro ROOT.TMath.Landau se /usr/bin/python3 ha PyROOT."""
    if not Path("/usr/bin/python3").exists():
        pytest.skip("/usr/bin/python3 non presente")

    xs = [700.0, 850.0, 920.0, 1100.0, 1800.0, 3000.0]
    mpv = 920.0
    width = 90.0
    mpc = mpv - (-0.22278298) * width

    code = (
        "import ROOT, json, sys; "
        f"xs = {xs!r}; "
        f"vals = [ROOT.TMath.Landau(x, {mpc}, {width}, True) for x in xs]; "
        "print(json.dumps(vals))"
    )
    proc = subprocess.run(["/usr/bin/python3", "-c", code], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        pytest.skip("PyROOT non disponibile in /usr/bin/python3")

    import json

    root_vals = np.asarray(json.loads(proc.stdout.strip().splitlines()[-1]), dtype=np.float64)
    scipy_vals = landau_pdf_root(np.asarray(xs, dtype=np.float64), mpv=mpv, width=width)
    assert np.allclose(scipy_vals, root_vals, rtol=1e-4, atol=1e-7)


def test_langaus_limit_integral_and_parameter_recovery() -> None:
    x = np.arange(300.0, 4000.0, 1.0)
    # Limite sigma_g -> 0 deve coincidere con Landau pura
    y_pure = pure_landau_model(x, width=80.0, mpv=900.0, area=1e6)
    y_lim = langaus_model(x, width=80.0, mpv=900.0, area=1e6, sigma_g=1e-9)
    assert np.allclose(y_lim, y_pure, rtol=1e-6)

    # Convoluzione conserva l'area
    y_conv = langaus_model(x, width=80.0, mpv=900.0, area=1e6, sigma_g=120.0)
    assert np.trapezoid(y_conv, x) == pytest.approx(np.trapezoid(y_pure, x), rel=0.01)

    # Recupero parametri su spettro sintetico rumoroso
    rng = np.random.default_rng(42)
    true_params = (85.0, 950.0, 5.0e6, 130.0)
    y_true = langaus_model(x, *true_params)
    y_obs = rng.poisson(np.maximum(y_true, 0.0)).astype(np.float64)
    sigma = np.sqrt(np.maximum(y_obs, 0.0))

    mask = (x >= 450) & (x <= 3500)
    w0, m0, a0, s0 = estimate_initial_landau_params(x[mask], y_obs[mask])
    res = fit_chi2(
        model_fn=langaus_model,
        x=x[mask],
        y=y_obs[mask],
        sigma=sigma[mask],
        param_names=["Width", "MPV", "Area", "Sigma_G"],
        p0=[w0, m0, a0, s0],
        bounds=([5.0, 500.0, 1e3, 5.0], [500.0, 1500.0, 1e8, 500.0]),
        model_name="Synthetic Langaus",
        dataset_label="Synthetic",
        ch_min=450,
        ch_max=3500,
    )
    assert 0.85 < res.chi2_ndf < 1.15
    assert abs(res.params["Width"] - true_params[0]) < 3.5 * res.errors["Width"]
    assert abs(res.params["MPV"] - true_params[1]) < 3.5 * res.errors["MPV"]
    assert abs(res.params["Sigma_G"] - true_params[3]) < 3.5 * res.errors["Sigma_G"]


def test_estimate_fit_range_with_noise_peak_and_with_lld() -> None:
    x = np.arange(0.0, 5000.0, 1.0)
    landau_sig = langaus_model(x, width=85.0, mpv=1000.0, area=5e6, sigma_g=100.0)
    # Caso 1: presenza di picco di rumore a bassi canali (ch ~ 120)
    noise_peak = 12000.0 * np.exp(-0.5 * ((x - 120.0) / 40.0) ** 2)
    sig_with_noise = landau_sig + noise_peak
    info_noise = estimate_fit_range(x, sig_with_noise, noise_peak, landau_sig, min_counts=20.0)
    assert info_noise.noise_peak_detected is True
    assert 100 <= (info_noise.noise_peak_ch or 0) <= 140
    assert 200 <= info_noise.ch_min <= 600

    # Caso 2: taglio LLD hardware (nessun picco di rumore)
    sig_lld = np.where(x >= 350.0, landau_sig, 0.0)
    info_lld = estimate_fit_range(x, sig_lld, np.zeros_like(x), sig_lld, min_counts=20.0)
    assert info_lld.noise_peak_detected is False
    assert 350 <= info_lld.ch_min <= 700
    assert info_lld.ch_max > 2500
