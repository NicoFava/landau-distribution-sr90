#!/usr/bin/env python3
"""Fase 1-2: Ispezione e conversione dei file ORTEC .Chn in CSV, metadata.json e (opzionale) spectra.root."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np

# Permette esecuzione sia come `python src/convert_chn.py` sia come `python -m src.convert_chn`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chn_parser import ChnSpectrum, format_spectrum_summary, parse_chn


def write_spectrum_csv(spec: ChnSpectrum, csv_path: Path) -> None:
    """Scrive uno spettro in formato CSV: channel,counts,sigma_counts (sigma = sqrt(N))."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    sigmas = np.sqrt(spec.counts.astype(np.float64))
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["channel", "counts", "sigma_counts"])
        for ch, cnt, sig in zip(spec.channels.tolist(), spec.counts.tolist(), sigmas.tolist()):
            writer.writerow([ch, cnt, f"{sig:.6f}"])


def _export_root_inprocess(
    sig: ChnSpectrum,
    bkg: ChnSpectrum,
    k_scale: float | None,
    root_path: Path,
) -> tuple[bool, str]:
    """Esporta spectra.root se PyROOT o uproot sono disponibili nell'interprete corrente."""
    try:
        import ROOT  # type: ignore

        ROOT.gROOT.SetBatch(True)
        root_path.parent.mkdir(parents=True, exist_ok=True)
        tfile = ROOT.TFile(str(root_path), "RECREATE")

        def make_th1d(name: str, title: str, channels: np.ndarray, values: np.ndarray, errors: np.ndarray):
            n = len(channels)
            x_min = float(channels[0]) - 0.5
            x_max = float(channels[-1]) + 0.5
            h = ROOT.TH1D(name, title, n, x_min, x_max)
            h.Sumw2()
            for i in range(n):
                h.SetBinContent(i + 1, float(values[i]))
                h.SetBinError(i + 1, float(errors[i]))
            return h

        sig_val = sig.counts.astype(np.float64)
        sig_err = np.sqrt(sig_val)
        bkg_val = bkg.counts.astype(np.float64)
        bkg_err = np.sqrt(bkg_val)

        h_sig = make_th1d("h_landau", "Segnale Landau (grezzo);Canale MCA;Conteggi", sig.channels, sig_val, sig_err)
        h_bkg = make_th1d("h_background", "Fondo (grezzo);Canale MCA;Conteggi", bkg.channels, bkg_val, bkg_err)
        h_sig.Write()
        h_bkg.Write()

        if k_scale is not None and len(sig.channels) == len(bkg.channels):
            bkg_scaled = k_scale * bkg_val
            bkg_scaled_err = k_scale * bkg_err
            net_val = sig_val - bkg_scaled
            net_err = np.sqrt(sig_val + (k_scale**2) * bkg_val)
            h_bkg_s = make_th1d(
                "h_background_scaled",
                f"Fondo riscalato (k={k_scale:.6f});Canale MCA;Conteggi",
                bkg.channels,
                bkg_scaled,
                bkg_scaled_err,
            )
            h_net = make_th1d(
                "h_net",
                "Segnale netto (fondo sottratto);Canale MCA;Conteggi netti",
                sig.channels,
                net_val,
                net_err,
            )
            h_bkg_s.Write()
            h_net.Write()

        tfile.Close()
        return True, f"Esportato via PyROOT ({ROOT.__version__}): {root_path}"
    except ImportError:
        pass

    try:
        import uproot  # type: ignore

        root_path.parent.mkdir(parents=True, exist_ok=True)
        edges = np.arange(sig.channels[0], sig.channels[-1] + 2, dtype=np.float64) - 0.5
        sig_val = sig.counts.astype(np.float64)
        bkg_val = bkg.counts.astype(np.float64)
        with uproot.recreate(root_path) as fout:
            fout["h_landau"] = (sig_val, edges)
            fout["h_background"] = (bkg_val, edges)
            if k_scale is not None and len(sig.channels) == len(bkg.channels):
                fout["h_background_scaled"] = (k_scale * bkg_val, edges)
                fout["h_net"] = (sig_val - k_scale * bkg_val, edges)
        return True, f"Esportato via uproot ({uproot.__version__}): {root_path}"
    except ImportError:
        return False, "PyROOT e uproot non disponibili nell'interprete Python corrente (export .root saltato)."


def _export_root_via_external_python(
    root_python: str,
    sig_csv: Path,
    bkg_csv: Path,
    k_scale: float | None,
    root_path: Path,
) -> tuple[bool, str]:
    """Delegazione opzionale a un altro interprete Python con PyROOT (es. /usr/bin/python3)."""
    helper_code = r"""
import csv, math, sys
import ROOT

sig_csv, bkg_csv, k_str, out_root = sys.argv[1:5]
k_scale = None if k_str == "None" else float(k_str)

def read_csv(path):
    ch, val, err = [], [], []
    with open(path, "r", encoding="utf-8") as fh:
        r = csv.DictReader(fh)
        for row in r:
            ch.append(int(row["channel"]))
            val.append(float(row["counts"]))
            err.append(float(row["sigma_counts"]))
    return ch, val, err

ch_s, val_s, err_s = read_csv(sig_csv)
ch_b, val_b, err_b = read_csv(bkg_csv)

ROOT.gROOT.SetBatch(True)
f = ROOT.TFile(out_root, "RECREATE")

def make_h(name, title, ch, val, err):
    n = len(ch)
    h = ROOT.TH1D(name, title, n, ch[0] - 0.5, ch[-1] + 0.5)
    h.Sumw2()
    for i in range(n):
        h.SetBinContent(i + 1, val[i])
        h.SetBinError(i + 1, err[i])
    return h

make_h("h_landau", "Segnale Landau (grezzo);Canale MCA;Conteggi", ch_s, val_s, err_s).Write()
make_h("h_background", "Fondo (grezzo);Canale MCA;Conteggi", ch_b, val_b, err_b).Write()
if k_scale is not None and len(ch_s) == len(ch_b):
    val_bs = [k_scale * v for v in val_b]
    err_bs = [k_scale * e for e in err_b]
    val_net = [s - bs for s, bs in zip(val_s, val_bs)]
    err_net = [math.sqrt(s + (k_scale ** 2) * b) for s, b in zip(val_s, val_b)]
    make_h("h_background_scaled", f"Fondo riscalato (k={k_scale:.6f});Canale MCA;Conteggi", ch_b, val_bs, err_bs).Write()
    make_h("h_net", "Segnale netto (fondo sottratto);Canale MCA;Conteggi netti", ch_s, val_net, err_net).Write()
f.Close()
print(f"ROOT {ROOT.__version__}")
"""
    try:
        proc = subprocess.run(
            [root_python, "-c", helper_code, str(sig_csv), str(bkg_csv), str(k_scale), str(root_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            ver = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "PyROOT"
            return True, f"Esportato via {root_python} ({ver}): {root_path}"
        return False, f"Export ROOT via {root_python} non riuscito (non bloccante): {proc.stderr.strip()}"
    except OSError as exc:
        return False, f"Interprete {root_python} non eseguibile (non bloccante): {exc}"


def convert_spectra(
    signal_path: Path,
    background_path: Path,
    output_dir: Path,
    detector_thickness_um: float = 200.0,
    root_python: str | None = None,
    skip_root: bool = False,
) -> dict[str, Any]:
    """Esegue ispezione completa e conversione dei due file .Chn."""
    sig = parse_chn(signal_path)
    bkg = parse_chn(background_path)

    print("=" * 72)
    print("FASE 1 — ISPEZIONE FILE .CHN")
    print("=" * 72)
    print(format_spectrum_summary(sig))
    print("-" * 72)
    print(format_spectrum_summary(bkg))
    print("=" * 72)

    k_scale: float | None = None
    global_anomalies: list[str] = []
    if sig.live_time_s > 0 and bkg.live_time_s > 0:
        k_scale = sig.live_time_s / bkg.live_time_s
        print(
            f"Fattore di normalizzazione fondo (live_time): "
            f"k = {sig.live_time_s:.2f} / {bkg.live_time_s:.2f} = {k_scale:.6f}"
        )
    else:
        msg = (
            "Impossibile calcolare k = t_live_sig / t_live_bkg: almeno un file ha live_time <= 0. "
            "Nessun valore inventato."
        )
        global_anomalies.append(msg)
        print(f"[WARNING] {msg}")

    if sig.n_channels != bkg.n_channels or sig.channel_offset != bkg.channel_offset:
        msg = (
            f"Griglia canali diversa tra segnale (n={sig.n_channels}, off={sig.channel_offset}) "
            f"e fondo (n={bkg.n_channels}, off={bkg.channel_offset})."
        )
        global_anomalies.append(msg)
        print(f"[WARNING] {msg}")

    output_dir.mkdir(parents=True, exist_ok=True)
    sig_csv = output_dir / "landau.csv"
    bkg_csv = output_dir / "background.csv"
    write_spectrum_csv(sig, sig_csv)
    write_spectrum_csv(bkg, bkg_csv)

    root_exported = False
    root_message = "Export .root disabilitato da CLI (--skip-root)."
    root_path = output_dir / "spectra.root"
    if not skip_root:
        root_exported, root_message = _export_root_inprocess(sig, bkg, k_scale, root_path)
        if not root_exported and root_python:
            root_exported, root_message = _export_root_via_external_python(
                root_python, sig_csv, bkg_csv, k_scale, root_path
            )
        elif not root_exported and Path("/usr/bin/python3").exists():
            # Verifica silenziosa se PyROOT di sistema è già disponibile
            ok, msg = _export_root_via_external_python(
                "/usr/bin/python3", sig_csv, bkg_csv, k_scale, root_path
            )
            if ok:
                root_exported, root_message = ok, msg
    print(f"Export ROOT   : {root_message}")

    metadata: dict[str, Any] = {
        "experiment": {
            "source": "Sr-90 / Y-90",
            "detector_material": "Silicon",
            "detector_thickness_um": detector_thickness_um,
            "energy_calibrated": False,
            "x_axis_unit": "MCA channel",
        },
        "background_scale_factor_k": None if k_scale is None else round(k_scale, 8),
        "signal": sig.to_metadata_dict(),
        "background": bkg.to_metadata_dict(),
        "processed_files": {
            "signal_csv": str(sig_csv.resolve()),
            "background_csv": str(bkg_csv.resolve()),
            "spectra_root": str(root_path.resolve()) if root_exported else None,
        },
        "root_export_status": root_message,
        "anomalies": global_anomalies,
    }

    meta_path = output_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"CSV segnale   : {sig_csv}")
    print(f"CSV fondo     : {bkg_csv}")
    print(f"Metadati JSON : {meta_path}")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ispeziona e converte due file ORTEC .Chn (segnale Landau e fondo) in CSV, JSON e opzionalmente ROOT."
    )
    parser.add_argument(
        "--signal",
        type=Path,
        default=Path("landau.Chn"),
        help="Percorso al file .Chn del segnale Landau (default: landau.Chn).",
    )
    parser.add_argument(
        "--background",
        type=Path,
        default=Path("background.Chn"),
        help="Percorso al file .Chn del fondo (default: background.Chn).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
        help="Cartella di output per CSV, metadata.json e spectra.root (default: data/processed).",
    )
    parser.add_argument(
        "--detector-thickness-um",
        type=float,
        default=200.0,
        help="Spessore del rivelatore al silicio in micrometri (default: 200.0).",
    )
    parser.add_argument(
        "--root-python",
        type=str,
        default=None,
        help="Eventuale interprete Python alternativo con PyROOT per esportare spectra.root.",
    )
    parser.add_argument(
        "--skip-root",
        action="store_true",
        help="Disabilita il tentativo di esportazione di spectra.root.",
    )
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    convert_spectra(
        signal_path=args.signal,
        background_path=args.background,
        output_dir=args.output_dir,
        detector_thickness_um=args.detector_thickness_um,
        root_python=args.root_python,
        skip_root=args.skip_root,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
