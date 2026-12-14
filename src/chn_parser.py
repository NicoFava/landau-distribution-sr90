"""Parser binario per file spettroscopici ORTEC Maestro/MCA (.Chn).

Standard binario ORTEC .CHN (little-endian):
- Header (32 byte):
    int16  magic            (-1 per file spettro ORTEC standard)
    int16  mca_number       (identificativo rivelatore/ingresso MCA)
    int16  segment          (numero di segmento)
    char[2] start_time_ss   (secondi ASCII, es. b"45")
    uint32 real_time_ticks  (tempo reale in tick da 20 ms)
    uint32 live_time_ticks  (tempo vivo in tick da 20 ms)
    char[8] start_date      (data ASCII "DDMMMYYC", C='1' per 20xx)
    char[4] start_time_hhmm (ora/minuti ASCII "HHMM")
    int16  channel_offset   (offset iniziale dei canali)
    int16  n_channels       (numero totale di canali)
- Dati: n_channels * uint32 (4 byte ciascuno)
- Trailer opzionale (512 byte, magic int16 = -101 o -102):
    calibrazione in energia/picco e stringhe descrittive del rivelatore/campione.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import struct
from typing import Any

import numpy as np

ORTEC_HEADER_FMT = "<hhh2sII8s4shh"
ORTEC_HEADER_SIZE = struct.calcsize(ORTEC_HEADER_FMT)  # 32 byte
ORTEC_TICK_SECONDS = 0.02  # 20 ms per tick

_MONTH_MAP = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}


@dataclass
class ChnSpectrum:
    """Rappresentazione strutturata di uno spettro MCA letto da file .Chn."""

    filename: str
    filepath: str
    file_size_bytes: int
    format_name: str
    magic: int
    mca_number: int
    segment: int
    channel_offset: int
    n_channels: int
    real_time_ticks: int
    live_time_ticks: int
    real_time_s: float
    live_time_s: float
    dead_time_pct: float | None
    start_date_raw: str
    start_time_raw: str
    start_timestamp_iso: str | None
    trailer_magic: int | None
    detector_description: str
    sample_description: str
    calibration_coeffs: dict[str, float]
    channels: np.ndarray
    counts: np.ndarray
    total_counts: int
    mean_rate_live_cps: float | None
    mean_rate_real_cps: float | None
    first_nonzero_channel: int | None
    last_nonzero_channel: int | None
    peak_channel: int | None
    peak_counts: int
    anomalies: list[str] = field(default_factory=list)

    def to_metadata_dict(self) -> dict[str, Any]:
        """Serializza i metadati (senza gli array per canale) in dizionario JSON-ready."""
        return {
            "filename": self.filename,
            "filepath": self.filepath,
            "file_size_bytes": self.file_size_bytes,
            "format_name": self.format_name,
            "magic": self.magic,
            "mca_number": self.mca_number,
            "segment": self.segment,
            "channel_offset": self.channel_offset,
            "n_channels": self.n_channels,
            "real_time_ticks": self.real_time_ticks,
            "live_time_ticks": self.live_time_ticks,
            "real_time_s": round(self.real_time_s, 6),
            "live_time_s": round(self.live_time_s, 6),
            "dead_time_pct": None if self.dead_time_pct is None else round(self.dead_time_pct, 6),
            "start_date_raw": self.start_date_raw,
            "start_time_raw": self.start_time_raw,
            "start_timestamp_iso": self.start_timestamp_iso,
            "trailer_magic": self.trailer_magic,
            "detector_description": self.detector_description,
            "sample_description": self.sample_description,
            "calibration_coeffs": self.calibration_coeffs,
            "total_counts": self.total_counts,
            "mean_rate_live_cps": (
                None if self.mean_rate_live_cps is None else round(self.mean_rate_live_cps, 6)
            ),
            "mean_rate_real_cps": (
                None if self.mean_rate_real_cps is None else round(self.mean_rate_real_cps, 6)
            ),
            "first_nonzero_channel": self.first_nonzero_channel,
            "last_nonzero_channel": self.last_nonzero_channel,
            "peak_channel": self.peak_channel,
            "peak_counts": self.peak_counts,
            "anomalies": list(self.anomalies),
        }


def _decode_ortec_timestamp(date_bytes: bytes, hhmm_bytes: bytes, ss_bytes: bytes) -> tuple[str, str, str | None]:
    """Decodifica data e ora ORTEC ('DDMMMYYC', 'HHMM', 'SS') in stringa ISO-8601."""
    date_str = date_bytes.decode("ascii", errors="replace").strip("\x00 ")
    hhmm_str = hhmm_bytes.decode("ascii", errors="replace").strip("\x00 ")
    ss_str = ss_bytes.decode("ascii", errors="replace").strip("\x00 ")
    time_raw = f"{hhmm_str}:{ss_str}" if hhmm_str or ss_str else ""

    iso_str: str | None = None
    try:
        if len(date_str) >= 7 and len(hhmm_str) == 4:
            day = int(date_str[0:2])
            mon_key = date_str[2:5].lower()
            month = _MONTH_MAP[mon_key]
            year_2d = int(date_str[5:7])
            century_char = date_str[7:8] if len(date_str) >= 8 else "0"
            year = (2000 + year_2d) if century_char == "1" else (1900 + year_2d)
            hour = int(hhmm_str[0:2])
            minute = int(hhmm_str[2:4])
            second = int(ss_str) if ss_str.isdigit() else 0
            iso_str = datetime(year, month, day, hour, minute, second).isoformat()
    except (ValueError, KeyError):
        iso_str = None

    return date_str, time_raw, iso_str


def _parse_ortec_trailer(trailer: bytes) -> tuple[int | None, dict[str, float], str, str]:
    """Estrae i campi noti dal trailer ORTEC da 512 byte (-101 o -102)."""
    if len(trailer) < 2:
        return None, {}, "", ""

    t_magic = struct.unpack("<h", trailer[:2])[0]
    cal_coeffs: dict[str, float] = {}
    det_desc = ""
    sample_desc = ""

    if t_magic in (-101, -102) and len(trailer) >= 28:
        _, _, en_zero, en_slope, en_quad, pk_zero, pk_slope, pk_quad = struct.unpack(
            "<hhffffff", trailer[:28]
        )
        cal_coeffs = {
            "energy_zero": float(en_zero),
            "energy_slope": float(en_slope),
            "energy_quad": float(en_quad),
            "peak_zero": float(pk_zero),
            "peak_slope": float(pk_slope),
            "peak_quad": float(pk_quad),
        }

    # Nei file ORTEC -102 (512 byte):
    # offset 256: 1 byte lunghezza + fino a 63 byte descrizione rivelatore
    # offset 320: 1 byte lunghezza + fino a 63 byte descrizione campione
    if len(trailer) >= 384 and t_magic in (-101, -102):
        det_len = trailer[256]
        if 0 < det_len <= 63:
            det_desc = trailer[257 : 257 + det_len].decode("ascii", errors="replace").strip("\x00 ")
        samp_len = trailer[320]
        if 0 < samp_len <= 63:
            sample_desc = (
                trailer[321 : 321 + samp_len].decode("ascii", errors="replace").strip("\x00 ")
            )

    return t_magic, cal_coeffs, det_desc, sample_desc


def parse_chn_bytes(raw: bytes, filename: str = "<memory>", filepath: str = "<memory>") -> ChnSpectrum:
    """Parsa un buffer binario ORTEC .CHN ed esegue controlli di integrità."""
    file_size = len(raw)
    if file_size < ORTEC_HEADER_SIZE:
        raise ValueError(
            f"File '{filename}' troppo corto ({file_size} byte) per contenere un header ORTEC .CHN da 32 byte."
        )

    (
        magic,
        mca_number,
        segment,
        start_ss,
        real_ticks,
        live_ticks,
        start_date,
        start_hhmm,
        channel_offset,
        n_channels,
    ) = struct.unpack(ORTEC_HEADER_FMT, raw[:ORTEC_HEADER_SIZE])

    if magic != -1:
        header_hex = raw[:ORTEC_HEADER_SIZE].hex()
        raise ValueError(
            f"Formato non riconosciuto per '{filename}': magic={magic} (atteso -1 per ORTEC .CHN). "
            f"Header hex: {header_hex}"
        )

    anomalies: list[str] = []
    if n_channels <= 0:
        raise ValueError(f"Numero di canali non valido in '{filename}': n_channels={n_channels}")

    expected_counts_bytes = n_channels * 4
    counts_end = ORTEC_HEADER_SIZE + expected_counts_bytes
    if file_size < counts_end:
        raise ValueError(
            f"File '{filename}' troncato: attesi almeno {counts_end} byte per {n_channels} canali, "
            f"trovati {file_size} byte."
        )

    trailer = raw[counts_end:]
    if len(trailer) not in (0, 512):
        anomalies.append(
            f"Dimensione trailer non standard: {len(trailer)} byte (attesi 0 o 512 byte)."
        )

    counts = np.frombuffer(raw[ORTEC_HEADER_SIZE:counts_end], dtype="<u4").copy()
    channels = np.arange(channel_offset, channel_offset + n_channels, dtype=np.int32)

    real_time_s = real_ticks * ORTEC_TICK_SECONDS
    live_time_s = live_ticks * ORTEC_TICK_SECONDS

    if real_ticks == 0:
        anomalies.append("real_time nullo (0 s) nell'header .Chn.")
    if live_ticks == 0:
        anomalies.append("live_time nullo (0 s) nell'header .Chn.")
    if live_ticks > real_ticks and real_ticks > 0:
        anomalies.append(
            f"Incoerenza tempi: live_time ({live_time_s:.2f} s) > real_time ({real_time_s:.2f} s)."
        )

    dead_time_pct: float | None = None
    if real_time_s > 0:
        dead_time_pct = (real_time_s - live_time_s) / real_time_s * 100.0
        if dead_time_pct < 0:
            anomalies.append(f"dead_time negativo ({dead_time_pct:.4f}%).")
        elif dead_time_pct > 50.0:
            anomalies.append(f"dead_time molto elevato ({dead_time_pct:.2f}%).")

    date_raw, time_raw, timestamp_iso = _decode_ortec_timestamp(start_date, start_hhmm, start_ss)
    if timestamp_iso is None:
        anomalies.append(f"Timestamp non decodificabile: date={date_raw!r}, time={time_raw!r}.")

    trailer_magic, cal_coeffs, det_desc, sample_desc = _parse_ortec_trailer(trailer)

    total_counts = int(counts.sum(dtype=np.uint64))
    mean_rate_live = (total_counts / live_time_s) if live_time_s > 0 else None
    mean_rate_real = (total_counts / real_time_s) if real_time_s > 0 else None

    nz = np.nonzero(counts)[0]
    if len(nz) > 0:
        first_nz = int(channels[nz[0]])
        last_nz = int(channels[nz[-1]])
        peak_idx = int(np.argmax(counts))
        peak_ch = int(channels[peak_idx])
        peak_val = int(counts[peak_idx])
    else:
        first_nz = None
        last_nz = None
        peak_ch = None
        peak_val = 0
        anomalies.append("Spettro vuoto: tutti i canali hanno 0 conteggi.")

    return ChnSpectrum(
        filename=filename,
        filepath=filepath,
        file_size_bytes=file_size,
        format_name="ORTEC .CHN (standard 32B header + uint32 counts)",
        magic=int(magic),
        mca_number=int(mca_number),
        segment=int(segment),
        channel_offset=int(channel_offset),
        n_channels=int(n_channels),
        real_time_ticks=int(real_ticks),
        live_time_ticks=int(live_ticks),
        real_time_s=float(real_time_s),
        live_time_s=float(live_time_s),
        dead_time_pct=dead_time_pct,
        start_date_raw=date_raw,
        start_time_raw=time_raw,
        start_timestamp_iso=timestamp_iso,
        trailer_magic=trailer_magic,
        detector_description=det_desc,
        sample_description=sample_desc,
        calibration_coeffs=cal_coeffs,
        channels=channels,
        counts=counts,
        total_counts=total_counts,
        mean_rate_live_cps=mean_rate_live,
        mean_rate_real_cps=mean_rate_real,
        first_nonzero_channel=first_nz,
        last_nonzero_channel=last_nz,
        peak_channel=peak_ch,
        peak_counts=peak_val,
        anomalies=anomalies,
    )


def parse_chn(path: str | Path) -> ChnSpectrum:
    """Legge e parsa un file .Chn da disco."""
    p = Path(path).resolve()
    raw = p.read_bytes()
    return parse_chn_bytes(raw, filename=p.name, filepath=str(p))


def format_spectrum_summary(spec: ChnSpectrum) -> str:
    """Restituisce un riepilogo leggibile per stampa a terminale."""
    dt_str = f"{spec.dead_time_pct:.4f}%" if spec.dead_time_pct is not None else "N/A"
    rate_live_str = (
        f"{spec.mean_rate_live_cps:.4f} counts/s" if spec.mean_rate_live_cps is not None else "N/A"
    )
    rate_real_str = (
        f"{spec.mean_rate_real_cps:.4f} counts/s" if spec.mean_rate_real_cps is not None else "N/A"
    )
    lines = [
        f"File: {spec.filename} ({spec.file_size_bytes} byte) — {spec.format_name}",
        f"  Timestamp     : {spec.start_timestamp_iso or 'N/A'} (raw: {spec.start_date_raw} {spec.start_time_raw})",
        f"  Rivelatore    : {spec.detector_description or 'N/A'} (MCA={spec.mca_number}, seg={spec.segment})",
        f"  n_channels    : {spec.n_channels} (offset={spec.channel_offset})",
        f"  real_time     : {spec.real_time_s:.2f} s ({spec.real_time_ticks} tick da 20 ms)",
        f"  live_time     : {spec.live_time_s:.2f} s ({spec.live_time_ticks} tick da 20 ms)",
        f"  dead_time     : {dt_str}",
        f"  Conteggi tot. : {spec.total_counts:,}",
        f"  Rate medio    : {rate_live_str} (su live_time) | {rate_real_str} (su real_time)",
        f"  Canali attivi : [{spec.first_nonzero_channel}, {spec.last_nonzero_channel}], "
        f"picco = {spec.peak_counts:,} al ch {spec.peak_channel}",
    ]
    if spec.anomalies:
        lines.append("  ANOMALIE RILEVATE:")
        for item in spec.anomalies:
            lines.append(f"    - [WARNING] {item}")
    else:
        lines.append("  Anomalie      : nessuna")
    return "\n".join(lines)
