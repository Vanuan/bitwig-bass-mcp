#!/usr/bin/env python3
"""Read-only multi-stem forensics audit for harmonic / non-drum / non-bass stems.

Audits the six harmonic stems (Brass, Other, Synth, Strings, Keyboard, Guitar)
cross-referenced against Bass, Drums, Lead Vocals and Backing Vocals across the
full 52-bar window (72 BPM, beats 0..208) of the separated stems in
/home/john/Downloads.

Checks implemented
------------------
1. Per-bar RMS (dBFS) + peak for every stem; active / silent bar ranges;
   arrangement sections with per-section stem levels.
2. Bleed-vs-split-source matrix, computed per section:
     * band-envelope correlation (30-250 Hz and 250-2000 Hz)
     * 12-bin chroma cosine similarity
     * level offset vs Bass / Drums / Vocals
     * unique onsets (stem onsets with no reference onset within +-40 ms)
     * 6x6 pairwise harmonic matrix (envelope corr, chroma cos, centroid,
       onset match, stereo pan / width)
     * dedicated Guitar-vs-Bass/Drums bleed + unique-pitched-event test
3. Register (5-band energy split), stereo fingerprint (pan / L-R correlation /
   side-mid), and polyphony (simultaneous chroma peaks) per stem and section.
4. Acoustic vs. synth cues on the 3-5 loudest representative bars per stem:
   attack rise (10->90 %), spectral-centroid trajectory over the attack,
   post-onset decay slope, F0 vibrato / pitch drift (4.5-7 Hz modulation),
   plus a Keyboard-transient / other-stem-body leak probe.
5. Machine-readable report for the layer map + listening checklist, written to
   --out (default /tmp/harmonic-forensics/report.json).

The script is strictly READ-ONLY with respect to the Bitwig project: it only
decodes the given stem MP3s and writes the JSON report.

Usage
-----
  bass-mcp/.venv/bin/python bass-mcp/dsp/harmonic_stem_forensics.py \
      --stems-dir /home/john/Downloads \
      --bpm 72 --bars 52 \
      --out /tmp/harmonic-forensics/report.json
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import librosa
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfiltfilt, hilbert

SR = 22050
HOP = 512
NFFT = 2048
ONSET_HOP = 256
ONSET_TOL_SEC = 0.04

FILE_MAP = {
    "Lead Vocals": "0 Lead Vocals.mp3",
    "Backing Vocals": "1 Backing Vocals.mp3",
    "Drums": "2 Drums.mp3",
    "Bass": "3 Bass.mp3",
    "Guitar": "4 Guitar.mp3",
    "Keyboard": "5 Keyboard.mp3",
    "Percussion": "6 Percussion.mp3",
    "Strings": "7 Strings.mp3",
    "Synth": "8 Synth.mp3",
    "Other": "9 Other.mp3",
    "Brass": "10 Brass.mp3",
}

ALL_STEMS = [
    "Lead Vocals", "Backing Vocals", "Drums", "Bass", "Guitar",
    "Keyboard", "Percussion", "Strings", "Synth", "Other", "Brass",
]
HARMONIC = ["Brass", "Other", "Synth", "Strings", "Keyboard", "Guitar"]
REF_STEMS = ["Bass", "Drums", "Lead Vocals", "Backing Vocals"]

REGISTER_BANDS = [
    ("lt150", 0.0, 150.0),
    ("150_400", 150.0, 400.0),
    ("400_1200", 400.0, 1200.0),
    ("1200_4000", 1200.0, 4000.0),
    ("gt4000", 4000.0, SR / 2.0 + 1.0),
]

ENV_BANDS = {
    "30_250": (30.0, 250.0),
    "250_2000": (250.0, 2000.0),
}

# Arrangement sections derived from the per-bar activity map (bars 1-52).
DEFAULT_SECTIONS = [
    {"name": "S01 Intro (keys/synth only)", "start_bar": 1, "end_bar": 1},
    {"name": "S02 Verse 1a (vox+bass+keys, no full drums)", "start_bar": 2, "end_bar": 5},
    {"name": "S03 Verse 1b (drums enter)", "start_bar": 6, "end_bar": 8},
    {"name": "S04 Strings entrance", "start_bar": 9, "end_bar": 13},
    {"name": "S05 Mid groove A", "start_bar": 14, "end_bar": 23},
    {"name": "S06 Strings/Brass swell", "start_bar": 24, "end_bar": 25},
    {"name": "S07 Build", "start_bar": 26, "end_bar": 34},
    {"name": "S08 Drop / breakdown", "start_bar": 35, "end_bar": 36},
    {"name": "S09 Chorus (strings peak)", "start_bar": 37, "end_bar": 40},
    {"name": "S10 Post-chorus / break", "start_bar": 41, "end_bar": 42},
    {"name": "S11 Groove B", "start_bar": 43, "end_bar": 46},
    {"name": "S12 Break", "start_bar": 47, "end_bar": 48},
    {"name": "S13 Outro", "start_bar": 49, "end_bar": 52},
]


# ---------------------------------------------------------------------------
# basic utilities
# ---------------------------------------------------------------------------
def db_amp(v: float) -> float:
    return 20.0 * math.log10(max(float(v), 1e-12))


def _safe_float(x):
    if x is None:
        return None
    try:
        v = float(x)
    except Exception:
        return None
    if math.isnan(v) or math.isinf(v):
        return None
    return v


def clean_for_json(obj, ndigits: int = 4):
    """Recursively convert numpy scalars/arrays and drop NaN/Inf -> None."""
    if isinstance(obj, dict):
        return {str(k): clean_for_json(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_for_json(v, ndigits) for v in obj]
    if isinstance(obj, np.ndarray):
        return [clean_for_json(v, ndigits) for v in obj.tolist()]
    if isinstance(obj, (np.floating, float)):
        v = _safe_float(obj)
        return None if v is None else round(v, ndigits)
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def decode_stereo(path: Path, sr: int = SR) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "2", "-ar", str(sr),
         "-f", "f32le", "-"],
        check=True, capture_output=True,
    ).stdout
    x = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).astype(np.float64)
    if x.shape[0] == 0:
        raise RuntimeError(f"decoded empty audio: {path}")
    return x


def band_envelope(mono: np.ndarray, lo: float, hi: float, sr: int = SR,
                  hop: int = HOP) -> np.ndarray:
    sos = butter(4, [lo, hi], btype="band", fs=sr, output="sos")
    y = sosfiltfilt(sos, mono)
    n = len(y) // hop
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    e = np.sqrt(np.mean(y[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-20)
    k = np.hanning(5)
    k /= k.sum()
    return np.convolve(e, k, mode="same")


def pearson(a, b) -> float | None:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = min(len(a), len(b))
    if n < 5:
        return None
    a = a[:n] - a[:n].mean()
    b = b[:n] - b[:n].mean()
    den = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    if den <= 1e-15:
        return None
    return float((a * b).sum() / den)


def cosine(a, b) -> float | None:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return None
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-15 or nb <= 1e-15:
        return None
    return float(np.dot(a, b) / (na * nb))


def match_onsets(src, ref, tol: float = ONSET_TOL_SEC) -> dict:
    """Onset matching: for each src onset, is there a ref onset within +-tol?"""
    src = np.asarray(sorted(float(x) for x in src), dtype=np.float64)
    ref = np.asarray(sorted(float(x) for x in ref), dtype=np.float64)
    n_src = int(len(src))
    n_ref = int(len(ref))
    if n_src == 0:
        return {"n_src": 0, "n_ref": n_ref, "n_matched": 0, "n_unique": 0,
                "match_frac": None, "unique_frac": None, "unique_times": []}
    if n_ref == 0:
        return {"n_src": n_src, "n_ref": 0, "n_matched": 0, "n_unique": n_src,
                "match_frac": 0.0, "unique_frac": 1.0, "unique_times": src.tolist()}
    idx = np.searchsorted(ref, src)
    matched = np.zeros(n_src, dtype=bool)
    for i, s in enumerate(src):
        j = int(idx[i])
        if j < n_ref and abs(ref[j] - s) <= tol:
            matched[i] = True
            continue
        if j > 0 and abs(ref[j - 1] - s) <= tol:
            matched[i] = True
    n_matched = int(matched.sum())
    return {
        "n_src": n_src,
        "n_ref": n_ref,
        "n_matched": n_matched,
        "n_unique": int(n_src - n_matched),
        "match_frac": float(n_matched / n_src),
        "unique_frac": float((n_src - n_matched) / n_src),
        "unique_times": src[~matched].tolist(),
    }


def contiguous_ranges(active: np.ndarray, one_based: bool = True):
    out = []
    start = None
    for i, v in enumerate(active):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append([start + 1, i])
            start = None
    if start is not None:
        out.append([start + 1, len(active)])
    return out


# ---------------------------------------------------------------------------
# acoustic cues
# ---------------------------------------------------------------------------
def acoustic_cues(mono: np.ndarray, onset_times: np.ndarray, rep_bars,
                  bar_samples: int, sr: int = SR) -> dict:
    bar_sec = bar_samples / sr
    rise_list, slope_list, cent_rows = [], [], []
    per_bar_onsets = {}
    for b in rep_bars:
        tbar0 = b * bar_sec
        tbar1 = (b + 1) * bar_sec
        ons = [float(t) for t in onset_times if tbar0 <= t < tbar1]
        per_bar_onsets[b] = len(ons)
        if len(ons) > 20:
            keep = np.linspace(0, len(ons) - 1, 20).astype(int)
            ons = [ons[k] for k in np.unique(keep)]
        for to in ons:
            s0 = int(max(0, (to - 0.10) * sr))
            s1 = int(min(len(mono), (to + 0.45) * sr))
            chunk = mono[s0:s1]
            if len(chunk) < int(0.15 * sr):
                continue
            r = librosa.feature.rms(y=chunk, frame_length=256, hop_length=64)[0]
            te = librosa.frames_to_time(np.arange(len(r)), sr=sr, hop_length=64)
            to_rel = float(to - s0 / sr)
            m = (te >= to_rel - 0.02) & (te <= to_rel + 0.12)
            if not m.any():
                continue
            idxs = np.where(m)[0]
            pk = int(idxs[np.argmax(r[idxs])])
            peak_val = float(r[pk])
            if peak_val <= 1e-6:
                continue
            j10 = pk
            while j10 > 0 and r[j10] > 0.1 * peak_val:
                j10 -= 1
            j90 = pk
            while j90 > 0 and r[j90] > 0.9 * peak_val:
                j90 -= 1
            rise_ms = float((te[j90] - te[j10]) * 1000.0)
            if 0.0 <= rise_ms <= 300.0:
                rise_list.append(rise_ms)
            md = (te >= te[pk] + 0.03) & (te <= te[pk] + 0.40)
            if md.sum() >= 5:
                vals = 20.0 * np.log10(r[md] + 1e-12)
                if float(vals.max() - vals.min()) > 1.0:
                    slope = float(np.polyfit(te[md], vals, 1)[0])
                    slope_list.append(slope)
            S = np.abs(librosa.stft(chunk, n_fft=512, hop_length=128))
            fr = librosa.fft_frequencies(sr=sr, n_fft=512)
            tc = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=128) - to_rel

            def _win_cent(lo, hi):
                mm = (tc >= lo) & (tc < hi)
                if not mm.any():
                    return None
                Sc = S[:, mm]
                en = float((Sc * Sc).sum())
                if en <= 1e-10:
                    return None
                return float((fr[:, None] * Sc).sum() / (Sc.sum() + 1e-12))

            c_early = _win_cent(0.0, 0.035)
            c_mid = _win_cent(0.035, 0.085)
            c_late = _win_cent(0.085, 0.16)
            if c_early is not None and c_late is not None and c_early > 0:
                cent_rows.append((c_early, c_mid, c_late))

    def _med(v):
        return float(np.median(v)) if len(v) else None

    c_early = _med([r[0] for r in cent_rows])
    c_mid = _med([r[1] for r in cent_rows]) if any(r[1] is not None for r in cent_rows) else None
    c_late = _med([r[2] for r in cent_rows])
    ratio = None
    if c_early and c_late and c_early > 0:
        ratio = float(c_late / c_early)
    if ratio is None:
        cls = None
    elif ratio >= 1.10:
        cls = "centroid_rises_during_attack (swell/brass-like)"
    elif ratio <= 0.90:
        cls = "centroid_drops_after_onset (pluck/piano-like)"
    else:
        cls = "centroid_flat"
    frac_rise = frac_drop = None
    if cent_rows:
        ratios = [r[2] / r[0] for r in cent_rows if r[0] > 0]
        frac_rise = float(np.mean([x >= 1.10 for x in ratios]))
        frac_drop = float(np.mean([x <= 0.90 for x in ratios]))
    return {
        "n_events": int(len(rise_list)),
        "per_bar_onset_counts": {int(k) + 1: int(v) for k, v in per_bar_onsets.items()},
        "attack_rise_ms_median": _med(rise_list),
        "attack_rise_ms_p25": float(np.percentile(rise_list, 25)) if rise_list else None,
        "attack_rise_ms_p75": float(np.percentile(rise_list, 75)) if rise_list else None,
        "centroid_early_hz_median": c_early,
        "centroid_mid_hz_median": c_mid,
        "centroid_late_hz_median": c_late,
        "centroid_late_over_early": ratio,
        "centroid_classification": cls,
        "frac_events_centroid_rise": frac_rise,
        "frac_events_centroid_drop": frac_drop,
        "decay_slope_db_per_s_median": _med(slope_list),
        "decay_slope_db_per_s_p25": float(np.percentile(slope_list, 25)) if slope_list else None,
        "decay_slope_db_per_s_p75": float(np.percentile(slope_list, 75)) if slope_list else None,
    }


def vibrato_cues(mono: np.ndarray, rep_bars, bar_samples: int, sr: int = SR) -> dict:
    """Pitch-drift / vibrato of the strongest sustained partials.

    Tracks the instantaneous frequency (Hilbert, 5 ms step) of the top two
    sustained spectral peaks (150-1500 Hz) in each representative bar, detrends
    with a 0.48 s median filter and measures 4.5-7 Hz modulation depth/power.
    More robust than pyin on polyphonic stems (no octave-tracking jumps).
    """
    per_bar = []
    for b in list(rep_bars)[:3]:
        seg = mono[b * bar_samples:(b + 1) * bar_samples]
        if len(seg) < int(0.8 * sr):
            continue
        S = np.abs(librosa.stft(seg, n_fft=4096, hop_length=512))
        fr = librosa.fft_frequencies(sr=sr, n_fft=4096)
        meanS = S.mean(axis=1)
        peaks = librosa.util.peak_pick(
            meanS, pre_max=8, post_max=8, pre_avg=8, post_avg=8,
            delta=0.05 * float(meanS.max()), wait=8,
        )
        peaks = sorted(
            [p for p in peaks if 150.0 <= fr[p] <= 1500.0],
            key=lambda p: -float(meanS[p]),
        )[:2]
        rows = []
        for p in peaks:
            f0 = float(fr[p])
            lo = max(30.0, f0 * 0.94)
            hi = min(sr / 2.0 - 100.0, f0 * 1.06)
            if hi <= lo:
                continue
            sos = butter(4, [lo, hi], btype="band", fs=sr, output="sos")
            y = sosfiltfilt(sos, seg)
            a = hilbert(y)
            env = np.abs(a)
            step = max(1, int(0.005 * sr))
            env_s = env[::step]
            ph = a[::step]
            if len(ph) < 12:
                continue
            inst = np.angle(ph[1:] * np.conj(ph[:-1]))
            f_inst = inst * sr / (2.0 * np.pi * step) + f0
            env2 = env_s[1:]
            ok = env2 > 0.2 * float(env2.max())
            if ok.sum() < 20:
                continue
            f = f_inst[ok]
            cents = 1200.0 * np.log2(np.maximum(f, 1.0) / np.median(f))
            trend = median_filter(cents, size=41, mode="nearest")
            dev = cents - trend
            dev -= dev.mean()
            n = len(dev)
            if n < 8:
                continue
            spec = np.abs(np.fft.rfft(dev * np.hanning(n), n=2048))
            ff = np.fft.rfftfreq(2048, d=step / sr)
            m_vib = (ff >= 4.5) & (ff <= 7.0)
            m_all = (ff >= 1.0) & (ff <= 12.0)
            vib_pow = float((spec[m_vib] ** 2).sum())
            all_pow = float((spec[m_all] ** 2).sum()) + 1e-12
            rows.append({
                "partial_hz": f0,
                "n_frames": int(n),
                "depth_std_cents": float(np.std(dev)),
                "vibrato_peak_hz": float(ff[m_vib][np.argmax(spec[m_vib])]) if m_vib.any() else None,
                "vibrato_4p5_7hz_power_ratio": float(vib_pow / all_pow),
            })
        if not rows:
            continue
        stable = [r for r in rows if r["n_frames"] >= 40 and r["depth_std_cents"] < 60.0]
        pool = stable if stable else [r for r in rows if r["n_frames"] >= 40] or rows
        pick = max(pool, key=lambda r: r["n_frames"])
        per_bar.append({
            "bar": int(b) + 1,
            "selected_partial_hz": pick["partial_hz"],
            "n_frames": pick["n_frames"],
            "depth_std_cents": pick["depth_std_cents"],
            "vibrato_peak_hz": pick["vibrato_peak_hz"],
            "vibrato_4p5_7hz_power_ratio": pick["vibrato_4p5_7hz_power_ratio"],
            "partials": rows,
        })

    def _med(key):
        vals = [r[key] for r in per_bar if r.get(key) is not None]
        return float(np.median(vals)) if vals else None

    return {
        "per_bar": per_bar,
        "depth_std_cents_median": _med("depth_std_cents"),
        "vibrato_peak_hz_median": _med("vibrato_peak_hz"),
        "vibrato_4p5_7hz_power_ratio_median": _med("vibrato_4p5_7hz_power_ratio"),
    }


# ---------------------------------------------------------------------------
# per-stem analysis
# ---------------------------------------------------------------------------
def analyze_stem(label: str, path: Path, n_bars: int, bar_samples: int,
                 sr: int = SR) -> dict:
    st = decode_stereo(path, sr)
    N = n_bars * bar_samples
    if st.shape[0] < N:
        st = np.vstack([st, np.zeros((N - st.shape[0], 2), dtype=st.dtype)])
    st = st[:N]
    mono = st.mean(axis=1)

    rms_db = np.zeros(n_bars)
    peak_db = np.zeros(n_bars)
    for b in range(n_bars):
        seg = mono[b * bar_samples:(b + 1) * bar_samples]
        rms_db[b] = db_amp(float(np.sqrt(np.mean(seg * seg))))
        peak_db[b] = db_amp(float(np.max(np.abs(seg)) if seg.size else 0.0))

    # full-window STFT (magnitude)
    S = np.abs(librosa.stft(mono, n_fft=NFFT, hop_length=HOP))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=NFFT)
    n_frames = S.shape[1]
    centers = np.arange(n_frames) * HOP
    bar_frames = []
    for b in range(n_bars):
        i0 = int(np.searchsorted(centers, b * bar_samples, side="left"))
        i1 = int(np.searchsorted(centers, (b + 1) * bar_samples, side="left"))
        bar_frames.append((i0, i1))

    centroid = np.full(n_bars, np.nan)
    flatness = np.full(n_bars, np.nan)
    band_pct = np.full((n_bars, len(REGISTER_BANDS)), np.nan)
    power_total = np.zeros(n_bars)
    flat_frames = librosa.feature.spectral_flatness(S=S)[0]
    for b, (i0, i1) in enumerate(bar_frames):
        if i1 <= i0:
            continue
        Sb = S[:, i0:i1]
        Pw = Sb * Sb
        tot = float(Pw.sum())
        power_total[b] = tot
        flatness[b] = float(np.mean(flat_frames[i0:i1])) if i1 <= len(flat_frames) else np.nan
        if tot <= 1e-12:
            continue
        centroid[b] = float((freqs[:, None] * Sb).sum() / (Sb.sum() + 1e-12))
        for k, (_name, lo, hi) in enumerate(REGISTER_BANDS):
            m = (freqs >= lo) & (freqs < hi)
            band_pct[b, k] = 100.0 * float(Pw[m].sum()) / tot
    del S

    chroma = librosa.feature.chroma_cqt(
        y=mono, sr=sr, hop_length=HOP,
        fmin=librosa.note_to_hz("C1"), n_octaves=7, bins_per_octave=36,
        norm=None,
    ).astype(np.float32)
    nf = min(chroma.shape[1], n_frames)

    poly = []
    for b, (i0, i1) in enumerate(bar_frames):
        i1c = min(i1, nf)
        if i1c <= i0:
            poly.append({"median_peaks": None, "p90_peaks": None,
                         "frac_poly": None, "n_active_frames": 0})
            continue
        C = chroma[:, i0:i1c]
        mx = C.max(axis=0)
        ok = mx > 1e-5
        if not ok.any():
            poly.append({"median_peaks": None, "p90_peaks": None,
                         "frac_poly": None, "n_active_frames": 0})
            continue
        Cn = C[:, ok] / (mx[ok] + 1e-12)
        counts = (Cn >= 0.5).sum(axis=0)
        poly.append({
            "median_peaks": float(np.median(counts)),
            "p90_peaks": float(np.percentile(counts, 90)),
            "frac_poly": float(np.mean(counts >= 3)),
            "n_active_frames": int(ok.sum()),
        })

    env_low = band_envelope(mono, *ENV_BANDS["30_250"], sr=sr)
    env_mid = band_envelope(mono, *ENV_BANDS["250_2000"], sr=sr)

    oenv = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=ONSET_HOP)
    oframes = librosa.onset.onset_detect(
        onset_envelope=oenv, sr=sr, hop_length=ONSET_HOP,
        units="frames", backtrack=True,
    )
    onset_times = librosa.frames_to_time(oframes, sr=sr, hop_length=ONSET_HOP)

    stereo = []
    for b in range(n_bars):
        Lb = st[b * bar_samples:(b + 1) * bar_samples, 0].copy()
        Rb = st[b * bar_samples:(b + 1) * bar_samples, 1].copy()
        Lb -= Lb.mean()
        Rb -= Rb.mean()
        vL = float(np.mean(Lb * Lb))
        vR = float(np.mean(Rb * Rb))
        cov = float(np.mean(Lb * Rb))
        mid = (Lb + Rb) * 0.5
        side = (Lb - Rb) * 0.5
        vM = float(np.mean(mid * mid))
        vS = float(np.mean(side * side))
        corr = cov / math.sqrt(vL * vR) if vL > 1e-20 and vR > 1e-20 else None
        stereo.append({
            "varL": vL, "varR": vR, "cov": cov,
            "varMid": vM, "varSide": vS,
            "lr_corr": corr,
            "pan_db": 10.0 * math.log10((vL + 1e-20) / (vR + 1e-20)),
            "side_mid_db": 10.0 * math.log10((vS + 1e-20) / (vM + 1e-20)),
        })

    peak_bar_rms = float(np.max(rms_db))
    rel_thr = max(-60.0, peak_bar_rms - 12.0)
    cand = [b for b in range(n_bars) if rms_db[b] >= rel_thr]
    cand.sort(key=lambda b: -rms_db[b])
    rep_bars = sorted(cand[:5])

    acoustic = acoustic_cues(mono, onset_times, rep_bars, bar_samples, sr)
    vibrato = vibrato_cues(mono, rep_bars, bar_samples, sr) if label in HARMONIC else {
        "per_bar": [],
        "depth_std_cents_median": None,
        "vibrato_peak_hz_median": None,
        "vibrato_4p5_7hz_power_ratio_median": None,
    }
    acoustic["vibrato"] = vibrato

    print(f"  analyzed {label:15s} peak_bar_rms={peak_bar_rms:6.1f} dBFS "
          f"onsets={len(onset_times):4d} rep_bars={[int(b) + 1 for b in rep_bars]}",
          flush=True)

    return {
        "rms_db": rms_db,
        "peak_db": peak_db,
        "centroid": centroid,
        "flatness": flatness,
        "band_pct": band_pct,
        "power_total": power_total,
        "chroma": chroma,
        "n_chroma_frames": int(nf),
        "bar_frames": bar_frames,
        "poly": poly,
        "env_low": env_low,
        "env_mid": env_mid,
        "onsets": onset_times,
        "stereo": stereo,
        "rep_bars": rep_bars,
        "acoustic": acoustic,
    }


# ---------------------------------------------------------------------------
# section-level aggregation
# ---------------------------------------------------------------------------
def _env_slice(env: np.ndarray, b0: int, b1: int, bar_samples: int) -> np.ndarray:
    i0 = int(math.floor(b0 * bar_samples / HOP))
    i1 = int(math.ceil(b1 * bar_samples / HOP))
    i0 = max(0, min(i0, len(env)))
    i1 = max(i0, min(i1, len(env)))
    return env[i0:i1]


def _section_rms_db(d: dict, b0: int, b1: int) -> float:
    r = d["rms_db"][b0:b1]
    if r.size == 0:
        return -240.0
    p = float(np.mean(10.0 ** (r / 10.0)))
    return 10.0 * math.log10(p + 1e-20)


def _section_peak_db(d: dict, b0: int, b1: int) -> float:
    p = d["peak_db"][b0:b1]
    return float(np.max(p)) if p.size else -240.0


def _section_centroid(d: dict, b0: int, b1: int):
    w = d["power_total"][b0:b1]
    c = d["centroid"][b0:b1]
    m = np.isfinite(c) & (w > 0)
    if not m.any():
        return None
    return float((c[m] * w[m]).sum() / w[m].sum())


def _section_flatness(d: dict, b0: int, b1: int):
    w = d["power_total"][b0:b1]
    f = d["flatness"][b0:b1]
    m = np.isfinite(f) & (w > 0)
    if not m.any():
        return None
    return float((f[m] * w[m]).sum() / w[m].sum())


def _section_bands(d: dict, b0: int, b1: int):
    w = d["power_total"][b0:b1].copy()
    bp = d["band_pct"][b0:b1]
    good = np.isfinite(bp).all(axis=1) & (w > 0)
    w = w[good]
    bp = bp[good]
    if w.size == 0 or w.sum() <= 0:
        return None
    w = w / w.sum()
    vals = (bp * w[:, None]).sum(axis=0)
    return {REGISTER_BANDS[k][0]: float(vals[k]) for k in range(len(REGISTER_BANDS))}


def _section_stereo(d: dict, b0: int, b1: int):
    sb = d["stereo"][b0:b1]
    if not sb:
        return None
    vL = sum(x["varL"] for x in sb)
    vR = sum(x["varR"] for x in sb)
    cov = sum(x["cov"] for x in sb)
    vM = sum(x["varMid"] for x in sb)
    vS = sum(x["varSide"] for x in sb)
    corr = cov / math.sqrt(vL * vR) if vL > 1e-20 and vR > 1e-20 else None
    return {
        "pan_imbalance_db": 10.0 * math.log10((vL + 1e-20) / (vR + 1e-20)),
        "lr_corr": corr,
        "side_mid_db": 10.0 * math.log10((vS + 1e-20) / (vM + 1e-20)),
    }


def _section_chroma(d: dict, b0: int, b1: int):
    i0 = d["bar_frames"][b0][0]
    i1 = d["bar_frames"][b1 - 1][1]
    i1 = min(i1, d["chroma"].shape[1])
    if i1 <= i0:
        return np.zeros(12, dtype=np.float64)
    return d["chroma"][:, i0:i1].mean(axis=1).astype(np.float64)


def _section_poly(d: dict, b0: int, b1: int):
    i0 = d["bar_frames"][b0][0]
    i1 = min(d["bar_frames"][b1 - 1][1], d["chroma"].shape[1])
    if i1 <= i0:
        return {"median_peaks": None, "p90_peaks": None,
                "frac_frames_ge3": None, "n_frames": 0}
    C = d["chroma"][:, i0:i1]
    mx = C.max(axis=0)
    ok = mx > 1e-5
    if not ok.any():
        return {"median_peaks": None, "p90_peaks": None,
                "frac_frames_ge3": None,
                "median_peaks_0p3": None, "frac_frames_ge3_0p3": None,
                "n_frames": 0}
    Cn = C[:, ok] / (mx[ok] + 1e-12)
    counts = (Cn >= 0.5).sum(axis=0)
    counts_lo = (Cn >= 0.3).sum(axis=0)
    return {
        "median_peaks": float(np.median(counts)),
        "p90_peaks": float(np.percentile(counts, 90)),
        "frac_frames_ge3": float(np.mean(counts >= 3)),
        "median_peaks_0p3": float(np.median(counts_lo)),
        "frac_frames_ge3_0p3": float(np.mean(counts_lo >= 3)),
        "n_frames": int(ok.sum()),
    }


def _onsets_between(onsets, t0: float, t1: float):
    return [float(t) for t in np.asarray(onsets) if t0 <= t < t1]


def section_stats(sec_start: int, sec_end: int, feats: dict, bar_samples: int,
                  n_bars: int, sr: int) -> dict:
    """sec_start, sec_end are 0-based, end exclusive."""
    t0 = sec_start * bar_samples / sr
    t1 = sec_end * bar_samples / sr

    # per-stem: rms, peak, centroid, flatness, register, stereo, polyphony
    rms_db, peak_db, centroid, flatness = {}, {}, {}, {}
    bands, stereo, poly = {}, {}, {}
    for s in ALL_STEMS:
        d = feats[s]
        rms_db[s] = _section_rms_db(d, sec_start, sec_end)
        peak_db[s] = _section_peak_db(d, sec_start, sec_end)
        centroid[s] = _section_centroid(d, sec_start, sec_end)
        flatness[s] = _section_flatness(d, sec_start, sec_end)
        bands[s] = _section_bands(d, sec_start, sec_end)
        stereo[s] = _section_stereo(d, sec_start, sec_end)
        poly[s] = _section_poly(d, sec_start, sec_end)

    # chroma vectors per stem
    chroma_vec = {s: _section_chroma(feats[s], sec_start, sec_end) for s in ALL_STEMS}
    chroma_vec["Bass+Drums"] = chroma_vec["Bass"] + chroma_vec["Drums"]

    # envelope slices per stem
    env_slices = {}
    for s in ALL_STEMS:
        d = feats[s]
        env_slices[s] = {
            "30_250": _env_slice(d["env_low"], sec_start, sec_end, bar_samples),
            "250_2000": _env_slice(d["env_mid"], sec_start, sec_end, bar_samples),
        }
    env_slices["Bass+Drums"] = {}
    for band in ENV_BANDS:
        a = env_slices["Bass"][band]
        b = env_slices["Drums"][band]
        n = min(len(a), len(b))
        env_slices["Bass+Drums"][band] = np.sqrt(a[:n] ** 2 + b[:n] ** 2)
    rms_db["Bass+Drums"] = 10.0 * math.log10(
        10.0 ** (rms_db["Bass"] / 10.0) + 10.0 ** (rms_db["Drums"] / 10.0) + 1e-20
    )

    # onsets per stem in section
    onsets_sec = {s: _onsets_between(feats[s]["onsets"], t0, t1) for s in ALL_STEMS}

    # combined reference onset lists
    ref_lists = {
        "Bass": onsets_sec["Bass"],
        "Drums": onsets_sec["Drums"],
        "Bass+Drums": sorted(onsets_sec["Bass"] + onsets_sec["Drums"]),
        "Lead Vocals": onsets_sec["Lead Vocals"],
        "Backing Vocals": onsets_sec["Backing Vocals"],
        "Percussion": onsets_sec["Percussion"],
    }

    def _env_corr(sa, sb, band):
        a = env_slices[sa][band]
        b = env_slices[sb][band]
        # Require at least a little energy in the band in both stems
        if a.size < 8 or b.size < 8:
            return None
        return pearson(a, b)

    # vs reference matrix for harmonic stems
    vs_ref = {}
    for hs in HARMONIC:
        entry = {}
        for ref in ["Bass", "Drums", "Bass+Drums", "Lead Vocals", "Backing Vocals", "Percussion"]:
            om = match_onsets(onsets_sec[hs], ref_lists[ref], ONSET_TOL_SEC)
            entry[ref] = {
                "envelope_corr_30_250": _env_corr(hs, ref, "30_250") if ref in ALL_STEMS or ref == "Bass+Drums" else None,
                "envelope_corr_250_2000": _env_corr(hs, ref, "250_2000") if ref in ALL_STEMS or ref == "Bass+Drums" else None,
                "chroma_cosine": cosine(chroma_vec[hs], chroma_vec[ref]) if ref in ALL_STEMS or ref == "Bass+Drums" else None,
                "level_offset_db": float(rms_db[hs] - rms_db[ref]) if ref in ALL_STEMS or ref == "Bass+Drums" else None,
                "n_onsets": om["n_src"],
                "n_ref_onsets": om["n_ref"],
                "n_matched": om["n_matched"],
                "n_unique": om["n_unique"],
                "unique_frac": om["unique_frac"],
                "match_frac": om["match_frac"],
            }
        vs_ref[hs] = entry

    # 6x6 pairwise harmonic matrix
    pairwise = {}
    for i in range(len(HARMONIC)):
        for j in range(i + 1, len(HARMONIC)):
            a = HARMONIC[i]
            b = HARMONIC[j]
            oa = match_onsets(onsets_sec[a], onsets_sec[b], ONSET_TOL_SEC)
            ob = match_onsets(onsets_sec[b], onsets_sec[a], ONSET_TOL_SEC)
            sa = stereo.get(a) or {}
            sb = stereo.get(b) or {}
            pairwise[f"{a}|{b}"] = {
                "envelope_corr_30_250": _env_corr(a, b, "30_250"),
                "envelope_corr_250_2000": _env_corr(a, b, "250_2000"),
                "chroma_cosine": cosine(chroma_vec[a], chroma_vec[b]),
                "centroid_a_hz": centroid[a],
                "centroid_b_hz": centroid[b],
                "centroid_diff_hz": (None if centroid[a] is None or centroid[b] is None
                                     else float(centroid[a] - centroid[b])),
                "level_a_minus_b_db": (None if rms_db[a] is None or rms_db[b] is None
                                       else float(rms_db[a] - rms_db[b])),
                "onset_match_a_in_b_frac": oa["match_frac"],
                "onset_match_b_in_a_frac": ob["match_frac"],
                "onset_coincidence_n_a": oa["n_matched"],
                "onset_coincidence_n_b": ob["n_matched"],
                "pan_a_db": sa.get("pan_imbalance_db"),
                "pan_b_db": sb.get("pan_imbalance_db"),
                "pan_diff_db": (None if sa.get("pan_imbalance_db") is None
                                or sb.get("pan_imbalance_db") is None
                                else float(sa["pan_imbalance_db"] - sb["pan_imbalance_db"])),
                "side_mid_a_db": sa.get("side_mid_db"),
                "side_mid_b_db": sb.get("side_mid_db"),
                "side_mid_diff_db": (None if sa.get("side_mid_db") is None
                                     or sb.get("side_mid_db") is None
                                     else float(sa["side_mid_db"] - sb["side_mid_db"])),
                "lr_corr_a": sa.get("lr_corr"),
                "lr_corr_b": sb.get("lr_corr"),
            }

    return {
        "sec_start_bar": sec_start + 1,
        "sec_end_bar": sec_end,
        "rms_db": rms_db,
        "peak_db": peak_db,
        "centroid_hz": centroid,
        "spectral_flatness": flatness,
        "register_band_pct": bands,
        "stereo": stereo,
        "polyphony": poly,
        "harmonic_vs_reference": vs_ref,
        "harmonic_pairwise": pairwise,
    }


# ---------------------------------------------------------------------------
# dedicated tests
# ---------------------------------------------------------------------------
def guitar_test(feats: dict, n_bars: int, bar_samples: int, sr: int) -> dict:
    gt = feats["Guitar"]
    gt_on = [float(t) for t in gt["onsets"] if 0 <= t < n_bars * bar_samples / sr]

    refs = {
        "Bass": [float(x) for x in feats["Bass"]["onsets"]],
        "Drums": [float(x) for x in feats["Drums"]["onsets"]],
        "Bass+Drums": sorted([float(x) for x in feats["Bass"]["onsets"]]
                             + [float(x) for x in feats["Drums"]["onsets"]]),
        "Lead Vocals": [float(x) for x in feats["Lead Vocals"]["onsets"]],
        "Backing Vocals": [float(x) for x in feats["Backing Vocals"]["onsets"]],
        "Keyboard": [float(x) for x in feats["Keyboard"]["onsets"]],
        "Synth": [float(x) for x in feats["Synth"]["onsets"]],
        "Strings": [float(x) for x in feats["Strings"]["onsets"]],
        "Brass": [float(x) for x in feats["Brass"]["onsets"]],
        "Other": [float(x) for x in feats["Other"]["onsets"]],
        "Percussion": [float(x) for x in feats["Percussion"]["onsets"]],
    }
    all_other = []
    for k, v in refs.items():
        if k == "Bass+Drums":
            continue
        all_other.extend(v)
    all_other = sorted(all_other)

    res = {"guitar_total_onsets": len(gt_on), "against": {}}
    for name, ref in list(refs.items()) + [("ALL_OTHER_STEMS", all_other)]:
        om = match_onsets(gt_on, ref, ONSET_TOL_SEC)
        res["against"][name] = {
            "n_ref_onsets": om["n_ref"],
            "n_unique_guitar_onsets": om["n_unique"],
            "unique_frac": om["unique_frac"],
            "match_frac": om["match_frac"],
        }
    # unique guitar events vs ALL other stems
    om_all = match_onsets(gt_on, all_other, ONSET_TOL_SEC)
    uniq = om_all["unique_times"]
    bar_sec = bar_samples / sr
    events = []
    for t in uniq[:200]:
        bar_idx = int(t / bar_sec)
        beat = 4.0 * (t / bar_sec - bar_idx)
        r = gt["rms_db"][min(max(bar_idx, 0), n_bars - 1)]
        events.append({"time_sec": float(t), "bar": bar_idx + 1,
                       "beat": float(beat), "bar_rms_dbfs": float(r)})

    # full-window correlations vs refs
    full = {}
    for name in ["Bass", "Drums", "Lead Vocals", "Backing Vocals", "Keyboard", "Synth", "Strings"]:
        d = feats[name]
        full[name] = {
            "envelope_corr_30_250": pearson(gt["env_low"], d["env_low"]),
            "envelope_corr_250_2000": pearson(gt["env_mid"], d["env_mid"]),
            "chroma_cosine": cosine(
                gt["chroma"].mean(axis=1) if gt["chroma"].size else np.zeros(12),
                d["chroma"].mean(axis=1) if d["chroma"].size else np.zeros(12),
            ),
        }
    res["full_window_vs_refs"] = full
    res["unique_vs_all_other_events"] = events
    res["n_unique_vs_all_other"] = len(uniq)
    return res


def transient_leak_test(feats: dict, n_bars: int, bar_samples: int, sr: int) -> dict:
    """At Keyboard onsets, measure each stem's attack (0-35 ms) vs body
    (90-250 ms) envelope level (250-2000 Hz band) to see whether a Keyboard
    transient sits alone while sustain leaks into Synth / Other / Brass."""
    kb_on_all = [float(t) for t in feats["Keyboard"]["onsets"]
                 if 0 <= t < n_bars * bar_samples / sr]
    kb_rms = feats["Keyboard"]["rms_db"]
    bar_sec = bar_samples / sr
    kb_on = [t for t in kb_on_all
             if kb_rms[min(int(t / bar_sec), n_bars - 1)] > -45.0]
    if not kb_on:
        return {"n_keyboard_onsets": 0, "per_stem": {}}

    def _frame_env(env, t, off0, off1):
        i0 = int(math.floor((t + off0) * sr / HOP))
        i1 = int(math.ceil((t + off1) * sr / HOP))
        i0 = max(0, min(i0, len(env)))
        i1 = max(i0, min(i1, len(env)))
        if i1 <= i0:
            return None
        return float(np.mean(env[i0:i1]))

    per_stem = {}
    for s in ALL_STEMS:
        env = feats[s]["env_mid"]
        att_vals, body_vals = [], []
        for t in kb_on:
            a = _frame_env(env, t, 0.0, 0.035)
            b = _frame_env(env, t, 0.09, 0.25)
            if a is not None and b is not None:
                att_vals.append(a)
                body_vals.append(b)
        if not att_vals:
            continue
        att = float(np.median(att_vals))
        body = float(np.median(body_vals))
        # onset coincidence with keyboard onsets
        stem_on = [float(x) for x in feats[s]["onsets"]]
        om = match_onsets(kb_on, stem_on, ONSET_TOL_SEC)
        per_stem[s] = {
            "attack_dbfs_250_2000": db_amp(att),
            "body_dbfs_250_2000": db_amp(body),
            "attack_minus_body_db": db_amp(att) - db_amp(body),
            "attack_rel_to_keyboard_db": None,  # filled below
            "keyboard_onsets_matched_frac": om["match_frac"],
        }
    kb_att = per_stem.get("Keyboard", {}).get("attack_dbfs_250_2000")
    if kb_att is not None:
        for s, row in per_stem.items():
            row["attack_rel_to_keyboard_db"] = (
                row["attack_dbfs_250_2000"] - kb_att
            )
    return {"n_keyboard_onsets": len(kb_on), "per_stem": per_stem}


# ---------------------------------------------------------------------------
# activity map
# ---------------------------------------------------------------------------
def activity_summary(feats: dict, n_bars: int) -> dict:
    out = {}
    for s in ALL_STEMS:
        r = feats[s]["rms_db"]
        max_rms = float(np.max(r))
        active45 = r > -45.0
        active_rel = r > (max_rms - 12.0)
        active_bars_45 = [int(i) + 1 for i in np.where(active45)[0]]
        active_bars_rel = [int(i) + 1 for i in np.where(active_rel)[0]]
        out[s] = {
            "overall_rms_dbfs": 10.0 * math.log10(float(np.mean(10.0 ** (r / 10.0))) + 1e-20),
            "max_bar_rms_dbfs": max_rms,
            "max_bar": int(np.argmax(r)) + 1,
            "active_gt_minus45_dbfs_bars": active_bars_45,
            "active_gt_minus45_ranges": contiguous_ranges(active45),
            "active_gt_peak_minus12db_bars": active_bars_rel,
            "active_gt_peak_minus12db_ranges": contiguous_ranges(active_rel),
            "silent_le_minus45_dbfs_ranges": contiguous_ranges(~active45),
        }
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stems-dir", default="/home/john/Downloads")
    ap.add_argument("--bpm", type=float, default=72.0)
    ap.add_argument("--bars", type=int, default=52)
    ap.add_argument("--out", default="/tmp/harmonic-forensics/report.json")
    args = ap.parse_args(argv)

    stems_dir = Path(args.stems_dir)
    n_bars = int(args.bars)
    bar_sec = 4.0 * 60.0 / float(args.bpm)
    bar_samples = int(round(bar_sec * SR))
    print(f"stems_dir={stems_dir} bpm={args.bpm} bars={n_bars} "
          f"bar_samples={bar_samples} SR={SR}", flush=True)

    t_start = time.time()
    feats = {}
    missing = []
    for s in ALL_STEMS:
        p = stems_dir / FILE_MAP[s]
        if not p.exists():
            missing.append(str(p))
            continue
        t0 = time.time()
        feats[s] = analyze_stem(s, p, n_bars, bar_samples, SR)
        print(f"  -> {s} done in {time.time() - t0:.1f}s", flush=True)
    if missing:
        print("ERROR: missing stem files:", missing, file=sys.stderr)
        return 2
    print(f"all stems analyzed in {time.time() - t_start:.1f}s", flush=True)

    # per-bar table
    bars = [int(i) + 1 for i in range(n_bars)]
    per_bar = {
        "bars": bars,
        "beat_start": [float((b - 1) * 4.0) for b in bars],
        "beat_end": [float(b * 4.0) for b in bars],
        "rms_dbfs": {s: [float(x) for x in feats[s]["rms_db"]] for s in ALL_STEMS},
        "peak_dbfs": {s: [float(x) for x in feats[s]["peak_db"]] for s in ALL_STEMS},
        "centroid_hz": {s: [None if not np.isfinite(x) else float(x)
                            for x in feats[s]["centroid"]] for s in ALL_STEMS},
        "spectral_flatness": {s: [None if not np.isfinite(x) else float(x)
                                  for x in feats[s]["flatness"]] for s in ALL_STEMS},
        "polyphony_median_chroma_peaks": {
            s: [feats[s]["poly"][b]["median_peaks"] for b in range(n_bars)]
            for s in ALL_STEMS
        },
        "polyphony_frac_frames_ge3": {
            s: [feats[s]["poly"][b]["frac_poly"] for b in range(n_bars)]
            for s in ALL_STEMS
        },
        "stereo_pan_db": {
            s: [feats[s]["stereo"][b]["pan_db"] for b in range(n_bars)]
            for s in ALL_STEMS
        },
        "stereo_lr_corr": {
            s: [feats[s]["stereo"][b]["lr_corr"] for b in range(n_bars)]
            for s in ALL_STEMS
        },
        "stereo_side_mid_db": {
            s: [feats[s]["stereo"][b]["side_mid_db"] for b in range(n_bars)]
            for s in ALL_STEMS
        },
    }

    activity = activity_summary(feats, n_bars)

    # sections
    sections_report = []
    for sec in DEFAULT_SECTIONS:
        b0 = int(sec["start_bar"]) - 1
        b1 = int(sec["end_bar"])
        st = section_stats(b0, b1, feats, bar_samples, n_bars, SR)
        st["name"] = sec["name"]
        st["start_bar"] = int(sec["start_bar"])
        st["end_bar"] = int(sec["end_bar"])
        st["start_beat"] = float((sec["start_bar"] - 1) * 4.0)
        st["end_beat"] = float(sec["end_bar"] * 4.0)
        sections_report.append(st)

    full_song = section_stats(0, n_bars, feats, bar_samples, n_bars, SR)
    full_song["name"] = "FULL 1-52"
    full_song["start_bar"] = 1
    full_song["end_bar"] = n_bars
    full_song["start_beat"] = 0.0
    full_song["end_beat"] = float(n_bars * 4.0)

    # acoustic cues per stem (explicit)
    acoustic_report = {}
    for s in ALL_STEMS:
        a = dict(feats[s]["acoustic"])
        a["representative_bars"] = [int(b) + 1 for b in feats[s]["rep_bars"]]
        a["representative_bar_rms_dbfs"] = [float(feats[s]["rms_db"][b])
                                            for b in feats[s]["rep_bars"]]
        acoustic_report[s] = a

    gt = guitar_test(feats, n_bars, bar_samples, SR)
    tl = transient_leak_test(feats, n_bars, bar_samples, SR)

    report = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "script": str(Path(__file__).resolve()),
            "stems_dir": str(stems_dir),
            "bpm": float(args.bpm),
            "bars": n_bars,
            "beats": float(n_bars * 4),
            "window_sec": float(n_bars * bar_sec),
            "sample_rate_hz": SR,
            "stft": {"n_fft": NFFT, "hop_length": HOP},
            "onset_hop_length": ONSET_HOP,
            "onset_match_tolerance_sec": ONSET_TOL_SEC,
            "harmonic_stems": HARMONIC,
            "reference_stems": REF_STEMS,
            "all_stems": ALL_STEMS,
            "read_only": True,
            "sections_definition": DEFAULT_SECTIONS,
            "notes": [
                "All Bar numbers are 1-based; beats are quarter-note beats at 72 BPM (4 beats/bar).",
                "Analysis window covers bars 1-52 (beats 0-208); audio tail beyond 52 bars was ignored.",
                "Envelope bands: 30-250 Hz and 250-2000 Hz, 23.2 ms frames.",
                "Onset uniqueness: no reference onset within +/-40 ms.",
                "Polyphony: per-frame count of chroma pitch classes >= 50% of that frame's max; median over frames.",
                "Vibrato: instantaneous frequency (Hilbert, 5 ms) of the strongest sustained partials in up to 3 loudest representative bars; cents deviation after 0.48 s median detrend; 4.5-7 Hz modulation power ratio.",
            ],
        },
        "per_bar": per_bar,
        "activity": activity,
        "sections": sections_report,
        "full_song": full_song,
        "acoustic_cues": acoustic_report,
        "guitar_test": gt,
        "transient_leak_test": tl,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(clean_for_json(report), fh, indent=2, ensure_ascii=False)
    print(f"wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) "
          f"in {time.time() - t_start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
