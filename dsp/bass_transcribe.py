#!/usr/bin/env python3
"""Transcribe the bass stem (3 Bass.mp3) onto a 16th-note grid at 72 BPM.

This is an onset-driven transcriber, not an amplitude-gate slicer.  See
``bass-mcp/PLAYBOOK.md`` for the full description; the short version:

* **Grid**: 16th notes at ``beat_offset`` (default 0.25) with step 0.25.  Every
  grid slot samples a +-40 ms window in the feature envelopes, which is the
  refined-flux search window from the drum-MCP detector.
* **Pitch**: harmonic-comb scorer over E1..D3 (MIDI 28..50) plus the
  odd-harmonic octave-down check (``3*f0`` at >= 8% of the spectral max).
  ``D2`` readings fold down to ``D1`` when the low-octave comb score is >= 1.08x
  the high-octave score.  A same-pitch-class reading that is exactly an octave
  above the held note within 0.26 beat folds DOWN onto the held note (H2
  guard); it never folds a lower reading UP onto a stray H2 ghost.
* **Note existence (union rule)**: a note starts on
  - a verified pitch change (after the fold rules),
  - a legacy Hilbert amplitude attack (``>= 2.0 dB`` intro / ``>= 3.0 dB``
    riff) so dark/sustained notes still trigger, or
  - a corroborated legato re-pluck: normalized spectral flux (30-130 Hz and
    250-4000 Hz, 2 s local-max normalization, 20% floor) ``>= 0.40`` AND
    2-8 kHz pluck-transient prominence ``>= 0.004`` AND librosa onset strength
    (40-1200 Hz) ``>= 1.0``.
  Every frame must pass the active-bass gate: legacy level ``> -33 dB`` and
  30-350 Hz RMS above the local rest floor (20th percentile over +-2 s,
  clamped to -70..-45 dB) by at least 4 dB.
* **Ghost precision guard**: in the riff (beat >= 20) a pitch-change or
  post-dip candidate with no onset corroboration, a weak attack (< 3 dB) and a
  quiet ``rms50`` is rejected when the low-band flux / high-band transient also
  fail.  This drops H2 / fret-release artifacts during decays while keeping
  quiet pitch-change pickups that have a real transient.
* **Velocities**: ``rms50`` (RMS over the first 50 ms from the grid onset)
  mapped through a P98-anchored square-root curve, clipped to 0.18..0.98 (no
  flat ceiling at 127).
* **Durations**: 25 ms Hann-smoothed Hilbert envelope, peak in the first 80 ms,
  time to ``peak - 20 dB`` sustained for ``>= 0.45`` beats, capped at 4.0
  beats.  If the note is still ringing at the next onset, its end is
  ``next_onset - 0.03`` beats.

Usage:
    bass-mcp/.venv/bin/python bass-mcp/dsp/bass_transcribe.py \
        [--source "/home/john/Downloads/3 Bass.mp3"] \
        [--out /tmp/drumsmcp-dsp/bass_notes.json] \
        [--beat-offset 0.25] [--end-beat 208]
"""
from __future__ import annotations

import argparse
import json
import subprocess

import librosa
import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import butter, filtfilt, find_peaks, hilbert, sosfilt

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
CANDIDATES = list(range(28, 50))  # E1..D3
ALLOWED_PCS = {0, 2, 4, 5, 7, 9}  # C D E F G A (observed scale degrees)

# Normalized multi-band flux (matches drum-mcp/drums.py band onset detector).
FLUX_BANDS = {"low": (30.0, 130.0), "mid": (250.0, 4000.0)}
FLUX_HOP = 256
FLUX_NFFT = 2048
FLUX_LOCAL_WINDOW_SEC = 2.0
FLUX_LOCAL_FLOOR_FRAC = 0.20
FEATURE_WINDOW_SEC = 0.04

# Onset corroboration thresholds (legato re-pluck without a big amplitude rise).
FLUX_MIN = 0.40
HB_MIN = 0.004
OS_MIN = 1.0
HB_BAND = (2000.0, 8000.0)
OS_BAND = (40.0, 1200.0)
BASS_BAND = (30.0, 350.0)
REST_FLOOR_WINDOW_SEC = 2.0
REST_FLOOR_PCT = 20.0
REST_FLOOR_MIN_DB = -70.0
REST_FLOOR_MAX_DB = -45.0
BASS_MARGIN_MIN_DB = 4.0
LEGACY_LVL_GATE_DB = -33.0
ATTACK_THRESHOLD_INTRO_DB = 2.0
ATTACK_THRESHOLD_RIFF_DB = 3.0

# Ghost precision guard (riff only).
GHOST_RMS50_DB = -30.0
GHOST_RMS50_START_DB = -31.0
GHOST_FALLBACK_FLUX_MIN = 0.40
GHOST_FALLBACK_HB_MIN = 0.004

# Durations.
DECAY_DROP_DB = 20.0
DECAY_PEAK_WINDOW_SEC = 0.08
DECAY_RUN_BEATS = 0.45
MAX_HOLD_BEATS = 4.0
ONSET_GAP_BEATS = 0.03

# Velocities: P98 anchor, sqrt compression, soft ceiling (no flat 127 clamp).
VEL_ANCHOR_PCT = 98.0
VEL_SCALE = 0.96
VEL_MIN = 0.18
VEL_MAX = 0.98


def note_name(midi: int) -> str:
    return f"{NAMES[midi % 12]}{midi // 12 - 1}"


def midi_to_hz(midi: int) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


def decode(path: str, sr: int = 48000) -> np.ndarray:
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(p.stdout, dtype=np.float32).astype(np.float64)


def comb_score(F: np.ndarray, freqs: np.ndarray, f0: float) -> float:
    weights = [1.0, 0.9, 0.8, 0.7, 0.6]
    score = 0.0
    for h, w in enumerate(weights, start=1):
        fq = f0 * h
        if fq > 650:
            break
        i0 = np.searchsorted(freqs, fq * 0.988)
        i1 = np.searchsorted(freqs, fq * 1.012)
        if i1 <= i0:
            i1 = i0 + 1
        score += w * (F[i0:i1].max() if i0 < len(F) else 0.0)
    return score


def peak_at(F: np.ndarray, freqs: np.ndarray, fq: float, tol: float = 0.012) -> float:
    i0 = np.searchsorted(freqs, fq * (1 - tol))
    i1 = np.searchsorted(freqs, fq * (1 + tol))
    if i1 <= i0:
        i1 = i0 + 1
    return float(F[i0:i1].max() if i0 < len(F) else 0.0)


def snap_pc(m: int) -> int:
    if m % 12 in ALLOWED_PCS:
        return m
    best = None
    for c in range(m - 3, m + 4):
        if c % 12 in ALLOWED_PCS:
            d = abs(c - m)
            if best is None or d < best[0]:
                best = (d, c)
    return best[1]


class BassFeatures:
    """Precomputed envelopes and per-slot metrics for the bass stem."""

    def __init__(self, x: np.ndarray, sr: int = 48000, bpm: float = 72.0):
        self.x = x
        self.sr = sr
        self.bpm = bpm
        self.spb = 60.0 / bpm

        # Legacy low-passed Hilbert envelope (lvl / att / intro fallback).
        env = np.abs(hilbert(x))
        b, a = butter(2, 25 / (sr / 2))
        self.env_leg = np.maximum(filtfilt(b, a, env), 0.0)

        # 25 ms Hann-smoothed Hilbert envelope for the -20 dB decay measurement.
        k = np.hanning(int(0.025 * sr))
        k /= k.sum()
        self.env25 = np.convolve(np.abs(hilbert(x)), k, mode="same")

        # Multi-band normalized spectral flux (drum-mcp style).
        S = np.abs(librosa.stft(x, n_fft=FLUX_NFFT, hop_length=FLUX_HOP, center=True)).astype(np.float32)
        freqs = librosa.fft_frequencies(sr=sr, n_fft=FLUX_NFFT)
        self.t_flux = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=FLUX_HOP)
        local_win = max(1, int(FLUX_LOCAL_WINDOW_SEC * sr / FLUX_HOP))
        self.band_flux: dict[str, np.ndarray] = {}
        for name, (lo, hi) in FLUX_BANDS.items():
            mask = (freqs >= lo) & (freqs < hi)
            sb = S[mask].sum(axis=0).astype(np.float64)
            flux = np.maximum(0.0, np.diff(sb, prepend=sb[0]))
            fmax = float(flux.max())
            scale = np.maximum(
                maximum_filter1d(flux, size=local_win, mode="nearest"),
                fmax * FLUX_LOCAL_FLOOR_FRAC,
            )
            self.band_flux[name] = flux / np.maximum(scale, 1e-9)

        # librosa onset strength on the 40-1200 Hz bass band.
        bb, aa = butter(4, [OS_BAND[0] / (sr / 2), OS_BAND[1] / (sr / 2)], btype="band")
        xb = filtfilt(bb, aa, x).astype(np.float32)
        os_hop = 128
        self.os_env = librosa.onset.onset_strength(y=xb, sr=sr, hop_length=os_hop, n_fft=2048)
        self.t_os = librosa.frames_to_time(np.arange(len(self.os_env)), sr=sr, hop_length=os_hop)

        # 2-8 kHz pluck-transient prominence.
        sos = butter(4, [HB_BAND[0] / (sr / 2), HB_BAND[1] / (sr / 2)], btype="band", output="sos")
        hb = np.abs(hilbert(sosfilt(sos, x)))
        kh = np.hanning(int(0.005 * sr))
        kh /= kh.sum()
        hb = np.convolve(hb, kh, mode="same")
        pk_hb, props_hb = find_peaks(hb, distance=int(0.06 * sr), prominence=0.0005)
        self.t_hb = pk_hb / sr
        self.prom_hb = props_hb["prominences"]

        # 30-350 Hz RMS: 50 ms window every 10 ms, for the active-bass gate.
        sosl = butter(4, [BASS_BAND[0] / (sr / 2), BASS_BAND[1] / (sr / 2)], btype="band", output="sos")
        lb = sosfilt(sosl, x)
        hop_lb = int(0.01 * sr)
        win_lb = int(0.05 * sr)
        cs = np.concatenate([[0.0], np.cumsum(lb ** 2)])
        idx = np.arange(0, len(lb) - win_lb, hop_lb)
        rms_lb = np.sqrt((cs[idx + win_lb] - cs[idx]) / win_lb)
        self.t_lb = (idx + win_lb / 2) / sr
        self.db_lb = 20 * np.log10(rms_lb + 1e-12)

    # ---- scalar helpers -------------------------------------------------
    def envdb(self, t0: float, dur: float) -> float:
        a = max(0, int(t0 * self.sr))
        b = min(len(self.env_leg), int((t0 + dur) * self.sr))
        if b <= a:
            return -120.0
        mean = float(self.env_leg[a:b].mean())
        if not np.isfinite(mean) or mean <= 0.0:
            return -120.0
        return 20 * np.log10(mean + 1e-12)

    def attack_db(self, t0: float) -> float:
        pre = min(self.envdb(t0 - 0.10 + i * 0.01, 0.02) for i in range(9))
        post = max(self.envdb(t0 + i * 0.01, 0.03) for i in range(7))
        return post - pre

    @staticmethod
    def _window_max(arr: np.ndarray, tarr: np.ndarray, center: float, tol: float = FEATURE_WINDOW_SEC) -> float:
        i0 = np.searchsorted(tarr, center - tol)
        i1 = np.searchsorted(tarr, center + tol)
        if i1 <= i0:
            return 0.0
        return float(np.max(arr[i0:i1]))

    def local_rest_floor_db(self, t0: float) -> float:
        i0 = np.searchsorted(self.t_lb, t0 - REST_FLOOR_WINDOW_SEC)
        i1 = np.searchsorted(self.t_lb, t0 + REST_FLOOR_WINDOW_SEC)
        if i1 <= i0:
            return REST_FLOOR_MAX_DB
        val = float(np.percentile(self.db_lb[i0:i1], REST_FLOOR_PCT))
        return float(np.clip(val, REST_FLOOR_MIN_DB, REST_FLOOR_MAX_DB))

    def pitch_at(self, t0: float) -> int:
        s = int((t0 + 0.02) * self.sr)
        e = min(len(self.x), int((t0 + 0.17) * self.sr))
        seg = self.x[s:e] * np.hanning(max(1, e - s))
        n = 1 << 18
        F = np.abs(np.fft.rfft(seg, n))
        f = np.fft.rfftfreq(n, 1 / self.sr)
        m = (f >= 30) & (f <= 650)
        fm, Fm = f[m], F[m]
        mid = max(CANDIDATES, key=lambda mm: comb_score(Fm, fm, midi_to_hz(mm)))
        mx = Fm.max() + 1e-12
        low = mid - 12
        # Legacy odd-harmonic octave check (3*f0 confirms the lower octave).
        if low >= 28 and low in CANDIDATES and peak_at(Fm, fm, midi_to_hz(low) * 3) >= 0.08 * mx:
            mid = low
        # D1 sits below the E1..D3 comb range: prefer it when the low-octave
        # harmonic comb clearly outscores the D2 reading.
        elif 26 <= low < 28 and comb_score(Fm, fm, midi_to_hz(low)) >= 1.08 * comb_score(Fm, fm, midi_to_hz(mid)):
            mid = low
        return mid

    def rms50_db(self, t0: float) -> float:
        s = int(t0 * self.sr)
        e = min(len(self.x), s + int(0.05 * self.sr))
        if e <= s:
            return -120.0
        return float(20 * np.log10(np.sqrt(np.mean(self.x[s:e] ** 2)) + 1e-12))

    def decay_beats(self, t0: float, max_beats: float, next_onset_beat: float) -> float | None:
        """Beats from t0 until the 25 ms envelope stays below peak-20 dB for
        >= DECAY_RUN_BEATS.  Returns None when the note is still ringing at the
        next onset (caller then uses next_onset - 0.03)."""
        s = max(0, int(t0 * self.sr))
        beats = max(max_beats, 0.5)
        e = min(len(self.env25), int((t0 + beats * self.spb + 0.05) * self.sr))
        seg = self.env25[s:e]
        if len(seg) < 16:
            return max_beats
        first = min(len(seg), int(DECAY_PEAK_WINDOW_SEC * self.sr))
        pk = int(np.argmax(seg[:first]))
        pv = float(seg[pk]) + 1e-12
        thresh = pv * (10.0 ** (-DECAY_DROP_DB / 20.0))
        below = seg < thresh
        need = max(1, int(DECAY_RUN_BEATS * self.spb * self.sr))
        n = len(seg)
        if pk + need > n:
            return None
        cs = np.concatenate([[0], np.cumsum(below.astype(np.int64))])
        counts = cs[pk + need : n + 1] - cs[pk : n + 1 - need]
        hits = np.where(counts == need)[0]
        if len(hits) == 0:
            return None
        end_t = (s + pk + int(hits[0])) / self.sr
        end_beat = end_t / self.spb
        if end_beat >= next_onset_beat - ONSET_GAP_BEATS:
            return None
        return float(end_beat - t0 / self.spb)

    def slot_metrics(self, beat: float) -> dict:
        t0 = beat * self.spb
        lvl = self.envdb(t0 + 0.02, 0.16)
        att = self.attack_db(t0)
        flux_low = self._window_max(self.band_flux["low"], self.t_flux, t0)
        flux_mid = self._window_max(self.band_flux["mid"], self.t_flux, t0)
        flux = max(flux_low, flux_mid)
        osv = self._window_max(self.os_env, self.t_os, t0)
        hb = self._window_max(self.prom_hb, self.t_hb, t0)
        i0 = np.searchsorted(self.t_lb, t0 - 0.02)
        i1 = np.searchsorted(self.t_lb, t0 + 0.05)
        bass_db = float(np.max(self.db_lb[i0:i1])) if i1 > i0 else -120.0
        floor = self.local_rest_floor_db(t0)
        margin = bass_db - floor
        corroborated = flux >= FLUX_MIN and hb >= HB_MIN and osv >= OS_MIN
        return {
            "beat": beat,
            "t0": t0,
            "lvl": lvl,
            "att": att,
            "flux": flux,
            "fluxLow": flux_low,
            "fluxMid": flux_mid,
            "os": osv,
            "hbProm": hb,
            "bassDb": bass_db,
            "restFloorDb": floor,
            "bassMarginDb": margin,
            "corroborated": corroborated,
            "rms50Db": self.rms50_db(t0),
            "key": snap_pc(self.pitch_at(t0)),
        }


def transcribe(
    source: str,
    beat_offset: float = 0.25,
    end_beat: float = 208.0,
    bpm: float = 72.0,
) -> list[dict]:
    sr = 48000
    x = decode(source, sr)
    feat = BassFeatures(x, sr=sr, bpm=bpm)
    step = 0.25

    frames: list[dict] = []
    k = 0
    while True:
        beat = round(beat_offset + step * k, 4)
        if beat >= end_beat:
            break
        t0 = beat * feat.spb
        if (t0 + 0.28) * sr > len(x):
            break
        frames.append(feat.slot_metrics(beat))
        k += 1

    # ---- note existence (union rule) ------------------------------------
    raw: list[dict] = []
    cur: dict | None = None
    prev_hold: float | None = None

    def close_cur(new_end: float | None = None) -> None:
        nonlocal cur
        if cur is None:
            return
        if new_end is not None:
            cur["end"] = new_end
        raw.append(cur)
        cur = None

    for fr in frames:
        beat = fr["beat"]
        if cur is not None and beat - cur["end"] > 1e-6:
            close_cur()
            prev_hold = None

        active = fr["lvl"] > LEGACY_LVL_GATE_DB and fr["bassMarginDb"] >= BASS_MARGIN_MIN_DB
        if not active:
            continue

        key = fr["key"]
        # H2 guard: an octave-up reading folds back down onto the held note.
        if cur is not None and key % 12 == cur["key"] % 12:
            if prev_hold is not None and beat - prev_hold <= 0.26 and key > cur["key"]:
                key = cur["key"]

        threshold = ATTACK_THRESHOLD_INTRO_DB if beat < 20.0 else ATTACK_THRESHOLD_RIFF_DB
        attack_hit = fr["att"] >= threshold
        corr = fr["corroborated"]
        pitch_change = cur is not None and key != cur["key"]
        new = cur is None or pitch_change or attack_hit or corr

        if new:
            # Ghost precision guard (riff only): a pitch-change / post-dip
            # candidate with no onset corroboration and a weak attack must
            # either be audible (rms50) or carry a real band flux + transient.
            if beat >= 20.0 and not corr and not attack_hit:
                has_transient = fr["flux"] >= GHOST_FALLBACK_FLUX_MIN and fr["hbProm"] >= GHOST_FALLBACK_HB_MIN
                if pitch_change:
                    reject = fr["rms50Db"] < GHOST_RMS50_DB and not has_transient
                else:  # cur is None: re-open after a level dip
                    reject = fr["rms50Db"] < GHOST_RMS50_START_DB and not has_transient
                if reject:
                    # Keep the held note open through the decaying tail; do not
                    # let the rejected frame close it and re-open a ghost note.
                    if cur is not None:
                        cur["end"] = round(beat + step, 4)
                    continue

            trigger = []
            if cur is None:
                trigger.append("start")
            if pitch_change:
                trigger.append("pitch_change")
            if attack_hit:
                trigger.append("attack")
            if corr:
                trigger.append("onset")
            if cur is not None:
                cur["end"] = beat
                raw.append(cur)
            cur = {
                "key": key,
                "start": beat,
                "end": round(beat + step, 4),
                "frames": [fr],
                "trigger": "+".join(trigger),
                "onset": {
                    "corroborated": corr,
                    "flux": round(fr["flux"], 4),
                    "fluxLow": round(fr["fluxLow"], 4),
                    "fluxMid": round(fr["fluxMid"], 4),
                    "os": round(fr["os"], 4),
                    "hbProm": round(fr["hbProm"], 5),
                    "bassDb": round(fr["bassDb"], 2),
                    "restFloorDb": round(fr["restFloorDb"], 2),
                    "bassMarginDb": round(fr["bassMarginDb"], 2),
                    "attackDb": round(fr["att"], 2),
                },
            }
        else:
            cur["end"] = round(beat + step, 4)
            cur["frames"].append(fr)
        prev_hold = beat
    close_cur()

    # ---- durations -------------------------------------------------------
    notes: list[dict] = []
    for i, n in enumerate(raw):
        start = n["start"]
        next_onset = raw[i + 1]["start"] if i + 1 < len(raw) else end_beat
        t0 = start * feat.spb
        if next_onset - start <= MAX_HOLD_BEATS:
            decay = feat.decay_beats(t0, next_onset - start, next_onset)
            if decay is None:
                dur = round(next_onset - ONSET_GAP_BEATS - start, 4)
            else:
                dur = round(min(decay, MAX_HOLD_BEATS, next_onset - ONSET_GAP_BEATS - start), 4)
        else:
            decay = feat.decay_beats(t0, MAX_HOLD_BEATS, next_onset)
            dur = round(MAX_HOLD_BEATS if decay is None else min(decay, MAX_HOLD_BEATS), 4)
        if dur <= 0:
            continue
        fr0 = n["frames"][0]
        lvl = float(np.mean([f["lvl"] for f in n["frames"]]))
        notes.append(
            {
                "key": n["key"],
                "startBeats": start,
                "durationBeats": dur,
                "note": note_name(n["key"]),
                "lvl": round(lvl, 1),
                "rms50Db": round(fr0["rms50Db"], 2),
                "trigger": n["trigger"],
                "onset": n["onset"],
            }
        )

    # ---- velocities: rms50 P98-anchored sqrt mapping ---------------------
    p98 = float(np.percentile([n["rms50Db"] for n in notes], VEL_ANCHOR_PCT))
    for n in notes:
        amp = 10.0 ** ((n["rms50Db"] - p98) / 20.0)
        n["velocity"] = round(float(np.clip(VEL_SCALE * np.sqrt(amp), VEL_MIN, VEL_MAX)), 3)
    return notes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="/home/john/Downloads/3 Bass.mp3")
    ap.add_argument("--out", default="/tmp/drumsmcp-dsp/bass_notes.json")
    ap.add_argument("--beat-offset", type=float, default=0.25)
    ap.add_argument("--end-beat", type=float, default=208.0)
    ap.add_argument("--bpm", type=float, default=72.0)
    ap.add_argument(
        "--onset-delta",
        type=float,
        default=0.07,
        help="Accepted for backwards compatibility; note existence now uses corroborated flux + transient strength.",
    )
    args = ap.parse_args()

    notes = transcribe(args.source, beat_offset=args.beat_offset, end_beat=args.end_beat, bpm=args.bpm)
    with open(args.out, "w") as f:
        json.dump(notes, f, indent=1)
    counts: dict[str, int] = {}
    for n in notes:
        counts[n["note"]] = counts.get(n["note"], 0) + 1
    print(f"Wrote {len(notes)} notes to {args.out}")
    print("pitch counts:", counts)
    print("beat range:", notes[0]["startBeats"], "->", notes[-1]["startBeats"] + notes[-1]["durationBeats"])
    w = [n for n in notes if 20 <= n["startBeats"] < 36]
    print("notes in 20..36:", len(w))


if __name__ == "__main__":
    main()
