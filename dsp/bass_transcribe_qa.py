#!/usr/bin/env python3
"""Quality-assurance gates for the 3 Bass.mp3 transcription.

Runs the transcription gates from docs/how-to/qa-checklist.md against the audio:

  G1  Grid phase / timing alignment
  G2  Pitch class and octave confidence
  G3  Phrasing / segmentation (no machine-gun re-triggers, held notes stay held)
  G4  Activity / envelope / dynamics consistency
  G5  Onset recall (strong corroborated onsets must have a note start within
      +-1/32 beat; report missed onsets and unsupported notes)

The feature definitions and thresholds are imported from ``bass_transcribe``
so the QA gate and the transcriber cannot drift apart.

Usage:
    bass-mcp/.venv/bin/python bass-mcp/dsp/bass_transcribe_qa.py \
        [--source "/home/john/Downloads/3 Bass.mp3"] \
        [--notes /tmp/drumsmcp-dsp/bass_notes.json] \
        [--bpm 72] [--beat-offset 0.25]
"""
from __future__ import annotations

import argparse
import json

import librosa
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, filtfilt, hilbert

from bass_transcribe import (
    ATTACK_THRESHOLD_INTRO_DB,
    ATTACK_THRESHOLD_RIFF_DB,
    BASS_MARGIN_MIN_DB,
    LEGACY_LVL_GATE_DB,
    BassFeatures,
    decode,
    midi_to_hz,
    note_name,
)

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
CANDIDATES = list(range(24, 62))  # C1..D4 for the octave-ambiguity audit
ONSET_RECALL_TOL_BEATS = 0.125  # 1/32 beat
G3_HELD_ACTIVE_GATE_DB = -45.0
G4_ACTIVE_GATE_DB = -45.0


def make_env(x: np.ndarray, sr: int) -> np.ndarray:
    env = np.abs(hilbert(x))
    b, a = butter(2, 25 / (sr / 2))
    env = filtfilt(b, a, env)
    return np.maximum(env, 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="/home/john/Downloads/3 Bass.mp3")
    ap.add_argument("--notes", default="/tmp/drumsmcp-dsp/bass_notes.json")
    ap.add_argument("--bpm", type=float, default=72.0)
    ap.add_argument("--beat-offset", type=float, default=0.25)
    args = ap.parse_args()

    sr = 48000
    notes = json.load(open(args.notes))
    x = decode(args.source, sr)
    env = make_env(x, sr)
    spb = 60.0 / args.bpm

    def envdb(t0: float, dur: float) -> float:
        s = max(0, int(t0 * sr))
        e = min(len(env), int((t0 + dur) * sr))
        if e <= s:
            return -120.0
        m = float(env[s:e].mean())
        if not np.isfinite(m) or m <= 0.0:
            return -120.0
        return 20 * np.log10(m + 1e-12)

    def attack(beat: float) -> float:
        t = beat * spb
        pre = min(envdb(t - 0.10 + i * 0.01, 0.02) for i in range(9))
        post = max(envdb(t + i * 0.01, 0.03) for i in range(7))
        return post - pre

    starts = np.array([n["startBeats"] for n in notes])
    keys = np.array([n["key"] for n in notes])

    print(f"Notes: {len(notes)}  range {starts.min():.2f}..{max(n['startBeats']+n['durationBeats'] for n in notes):.2f} beats")
    fails = []

    # ---- G1: grid phase / timing ------------------------------------------------
    b, a = butter(4, [40 / (sr / 2), 1200 / (sr / 2)], btype="band")
    xb = filtfilt(b, a, x).astype(np.float32)
    onsets = librosa.onset.onset_detect(y=xb, sr=sr, units="time", delta=0.06, wait=4, hop_length=128)
    ob = np.sort(onsets * args.bpm / 60.0)
    ob = ob[(ob > 3.0) & (ob < 210.0)]
    offs = np.array([ob[np.argmin(np.abs(ob - s))] - s for s in starts])
    within = float(np.mean(np.abs(offs) <= 0.125))
    med = float(np.median(offs))
    g1 = abs(med) <= 0.02 and within >= 0.80
    print("\n[G1] Grid phase & timing")
    print(f"  note-start -> nearest detected onset: median {med:+.4f} beat ({med*spb*1000:+.0f} ms), "
          f"p10 {np.percentile(offs,10):+.4f}, p90 {np.percentile(offs,90):+.4f}")
    print(f"  within ±1/32 beat (±0.125): {within*100:.1f}%  -> {'PASS' if g1 else 'FAIL'}")
    if not g1:
        fails.append("G1")

    # ---- G2: pitch / octave -----------------------------------------------------
    def comb_at(t0: float, f0: float) -> float:
        s = int((t0 + 0.02) * sr)
        e = int((t0 + 0.17) * sr)
        seg = x[s:e] * np.hanning(e - s)
        N = 1 << 18
        F = np.abs(np.fft.rfft(seg, N))
        fr = np.fft.rfftfreq(N, 1 / sr)

        def peak(fq: float, tol: float = 0.012) -> float:
            i0 = np.searchsorted(fr, fq * (1 - tol))
            i1 = np.searchsorted(fr, fq * (1 + tol))
            return float(F[i0:i1].max()) if i1 > i0 else 0.0

        w = [1.0, 0.9, 0.8, 0.7, 0.6]
        return sum(w[h - 1] * peak(f0 * h) for h in range(1, 6))

    def odd_harmonic_ratio(t0: float, f0: float) -> float:
        s = int((t0 + 0.02) * sr)
        e = int((t0 + 0.17) * sr)
        seg = x[s:e] * np.hanning(e - s)
        N = 1 << 18
        F = np.abs(np.fft.rfft(seg, N))
        fr = np.fft.rfftfreq(N, 1 / sr)
        m = (fr >= 30) & (fr <= 650)
        mx = float(F[m].max()) + 1e-12
        i0 = np.searchsorted(fr, f0 * 3 * 0.988)
        i1 = np.searchsorted(fr, f0 * 3 * 1.012)
        return float(F[i0:i1].max()) / mx if i1 > i0 else 0.0

    pc_match = 0
    oct_up = 0
    mismatches = []
    oct_odd_ratios = []
    for n in notes:
        t = n["startBeats"] * spb
        scores = {m: comb_at(t, midi_to_hz(m)) for m in CANDIDATES}
        best = max(scores, key=scores.get)
        if best % 12 == n["key"] % 12:
            pc_match += 1
            if best != n["key"]:
                oct_up += 1
                oct_odd_ratios.append(odd_harmonic_ratio(t, midi_to_hz(n["key"])))
        else:
            mismatches.append((n["startBeats"], n["note"], note_name(best)))
    pc_rate = pc_match / len(notes)
    odd_med = float(np.median(oct_odd_ratios)) if oct_odd_ratios else 0.0
    g2 = pc_rate >= 0.93 and (oct_up == 0 or odd_med >= 0.04)
    print("\n[G2] Pitch / octave confidence")
    print(f"  pitch-class agreement: {pc_match}/{len(notes)} ({pc_rate*100:.1f}%)")
    print(f"  octave-up ambiguity resolved by odd-harmonic/octave rules: {oct_up} notes, median H3/max = {odd_med:.3f}")
    if mismatches:
        print(f"  pitch-class mismatches ({len(mismatches)}, low-confidence frames): "
              + ", ".join(f"{b:.2f}:{nm}->{bn}" for b, nm, bn in mismatches[:12])
              + (" ..." if len(mismatches) > 12 else ""))
    print(f"  -> {'PASS' if g2 else 'FAIL'}")
    if not g2:
        fails.append("G2")

    # ---- G3: phrasing / segmentation --------------------------------------------
    main_weak_same = 0
    pitch_changes = 0
    strong_replucks = 0
    pre_attack_dups = []
    for i, n in enumerate(notes):
        if i == 0:
            continue
        prev = notes[i - 1]
        if n["startBeats"] >= 20.0:
            a = attack(n["startBeats"])
            corr = bool(n.get("onset", {}).get("corroborated")) or "onset" in str(n.get("trigger", ""))
            if n["key"] % 12 == prev["key"] % 12:
                if a < 3.0 and not corr:
                    main_weak_same += 1
                else:
                    strong_replucks += 1
            else:
                pitch_changes += 1
    for i in range(len(notes) - 1):
        a, bn = notes[i], notes[i + 1]
        if bn["key"] == a["key"] and bn["startBeats"] - a["startBeats"] <= 0.26:
            aa = attack(a["startBeats"])
            ab = attack(bn["startBeats"])
            acorr = bool(a.get("onset", {}).get("corroborated")) or "onset" in str(a.get("trigger", ""))
            if aa <= 0.5 and ab >= 2.0 and not acorr:
                pre_attack_dups.append((a["startBeats"], a["note"]))

    held = [n for n in notes if n["durationBeats"] >= 1.0]
    held_ok = 0
    for n in held:
        s = n["startBeats"]
        e = n["startBeats"] + n["durationBeats"]
        vals = [envdb(s * spb + dt * 0.01, 0.02) for dt in range(int((e - s) * spb / 0.01))]
        # Long holds ring down to peak-20 dB (and end at next_onset-0.03), so
        # coverage is measured at -45 dB rather than the -33 dB note-existence gate.
        if np.mean(np.array(vals) > G3_HELD_ACTIVE_GATE_DB) >= 0.90:
            held_ok += 1
    held_rate = held_ok / max(1, len(held))
    g3 = main_weak_same == 0 and held_rate >= 0.85
    print("\n[G3] Phrasing / segmentation")
    print(f"  main-section starts: {pitch_changes} pitch-change, {strong_replucks} corroborated/strong same-pitch re-attacks, "
          f"{main_weak_same} weak unsupported same-pitch re-triggers")
    print(f"  held notes (>=1 beat): {len(held)}, >=90% active above {G3_HELD_ACTIVE_GATE_DB:.0f} dB: "
          f"{held_ok} ({held_rate*100:.0f}%)")
    bars = {}
    for n in notes:
        bnum = int(n["startBeats"] // 4) + 1
        bars[bnum] = bars.get(bnum, 0) + 1
    empty = [b for b in range(1, 53) if b not in bars]
    print(f"  per-bar note count: min {min(bars.values())} max {max(bars.values())}; empty bars {empty}")
    bar2 = [(round(n["startBeats"], 2), n["note"]) for n in notes if 4 <= n["startBeats"] < 8]
    print(f"  bar 2: {bar2}")
    if pre_attack_dups:
        print(f"  WARN legato/pre-attack pairs (weak pitch-change frame + strong re-attack 0.25 beat later): "
              f"{len(pre_attack_dups)} -> " + ", ".join(f"{b:.2f} {nm}" for b, nm in pre_attack_dups[:8])
              + (" ..." if len(pre_attack_dups) > 8 else ""))
    print(f"  -> {'PASS' if g3 else 'FAIL'}")
    if not g3:
        fails.append("G3")

    # ---- G4: activity / envelope / dynamics -------------------------------------
    step = 0.01
    L = int(len(x) / sr / step)
    gate = np.zeros(L)
    for n in notes:
        s = int(n["startBeats"] * spb / step)
        e = int((n["startBeats"] + n["durationBeats"]) * spb / step)
        gate[s:min(L, e)] = n["velocity"]
    edb = np.array([envdb(t * step + 0.005, 0.03) for t in range(L)])
    edb_s = uniform_filter1d(edb, size=5)
    gate_s = uniform_filter1d(gate, size=5)
    # Note durations extend through peak-20 dB decay tails and 0.03-beat gaps;
    # coverage/silence uses -45 dB, while note existence uses the -33 dB gate.
    act = edb_s > G4_ACTIVE_GATE_DB
    on = gate_s > 0.01
    uncovered = float(np.mean(act & ~on))
    on_silence = float(np.mean(~act & on))
    corr = float(np.corrcoef(edb_s, gate_s)[0, 1])
    if all("rms50Db" in n for n in notes):
        lv = np.array([float(n["rms50Db"]) for n in notes])
        lv_name = "rms50"
    else:
        lv = np.array([float(n["lvl"]) for n in notes])
        lv_name = "lvl"
    vv = np.array([n["velocity"] for n in notes])
    vel_corr = float(np.corrcoef(lv, vv)[0, 1])
    grid_frac = float(np.mean(np.abs((starts - args.beat_offset) / 0.25 - np.round((starts - args.beat_offset) / 0.25)) < 1e-6))
    flat_ceiling = float(np.mean(vv >= 0.999))
    intro_v = [n["velocity"] for n in notes if 4 <= n["startBeats"] < 20]
    riff_v = [n["velocity"] for n in notes if 20 <= n["startBeats"] < 36]
    intro_db = [n["rms50Db"] for n in notes if 4 <= n["startBeats"] < 20 and "rms50Db" in n]
    riff_db = [n["rms50Db"] for n in notes if 20 <= n["startBeats"] < 36 and "rms50Db" in n]
    g4 = (
        uncovered <= 0.05
        and on_silence <= 0.05
        and vel_corr >= 0.9
        and flat_ceiling <= 0.02
        and vv.max() < 1.0
    )
    print("\n[G4] Activity / envelope / dynamics")
    print(f"  active-audio frames: {act.mean()*100:.1f}%, note-gate frames: {on.mean()*100:.1f}%, "
          f"uncovered active audio: {uncovered*100:.1f}%, gate-on-silence: {on_silence*100:.1f}%")
    print(f"  audio-envelope vs note-gate correlation: {corr:.3f}")
    print(f"  velocity vs measured {lv_name} correlation: {vel_corr:.3f}; velocity range {vv.min():.2f}..{vv.max():.2f}; "
          f"flat-at-ceiling {flat_ceiling*100:.1f}%")
    if intro_v and riff_v:
        print(f"  velocity medians: intro {np.median(intro_v)*127:.0f}/127, riff(20-36) {np.median(riff_v)*127:.0f}/127"
              + (f"; rms50 medians: intro {np.median(intro_db):.1f} dB, riff {np.median(riff_db):.1f} dB" if intro_db and riff_db else ""))
    print(f"  notes on 16th grid: {grid_frac*100:.0f}% (quantized; raw onset median {med*spb*1000:+.0f} ms)")
    print(f"  -> {'PASS' if g4 else 'FAIL'}")
    if not g4:
        fails.append("G4")

    # ---- G5: onset recall -------------------------------------------------------
    feat = BassFeatures(x, sr=sr, bpm=args.bpm)
    end_beat = float(np.ceil(max(n["startBeats"] + n["durationBeats"] for n in notes) / 0.25) * 0.25)
    slots: list[dict] = []
    k = 0
    while True:
        beat = round(args.beat_offset + 0.25 * k, 4)
        if beat >= end_beat:
            break
        slots.append(feat.slot_metrics(beat))
        k += 1
    slot_by_beat = {s["beat"]: s for s in slots}
    strong = [
        s["beat"]
        for s in slots
        if s["lvl"] > LEGACY_LVL_GATE_DB
        and s["bassMarginDb"] >= BASS_MARGIN_MIN_DB
        and s["corroborated"]
    ]
    missed = []
    for b in strong:
        if not np.any(np.abs(starts - b) <= ONSET_RECALL_TOL_BEATS):
            missed.append(b)
    unsupported = []
    for i, n in enumerate(notes):
        s = slot_by_beat.get(round(n["startBeats"], 4))
        if s is None:
            continue
        threshold = ATTACK_THRESHOLD_INTRO_DB if n["startBeats"] < 20.0 else ATTACK_THRESHOLD_RIFF_DB
        prev = notes[i - 1] if i > 0 else None
        pitch_change = prev is not None and n["key"] != prev["key"]
        explained = s["corroborated"] or s["att"] >= threshold or pitch_change
        if not explained:
            unsupported.append((n["startBeats"], n["note"], round(s["flux"], 2), round(s["os"], 2),
                                round(s["hbProm"], 4), round(s["att"], 1), round(s["rms50Db"], 1)))
    g5 = len(missed) == 0 and len(unsupported) == 0
    print("\n[G5] Onset recall / precision")
    print(f"  strong corroborated onsets (flux>={0.40:.2f}, 2-8k prom>={0.004}, onset>={1.0:.1f}, active bass): {len(strong)}")
    print(f"  missed onsets (no note start within ±{ONSET_RECALL_TOL_BEATS} beat): {len(missed)}"
          + (" -> " + ", ".join(f"{b:.2f}" for b in missed[:16]) + (" ..." if len(missed) > 16 else "") if missed else ""))
    print(f"  unsupported notes (no corroborated onset / attack / pitch change): {len(unsupported)}"
          + (" -> " + ", ".join(f"{b:.2f} {nm}" for b, nm, *_ in unsupported[:16])
             + (" ..." if len(unsupported) > 16 else "") if unsupported else ""))
    print(f"  -> {'PASS' if g5 else 'FAIL'}")
    if not g5:
        fails.append("G5")

    print(f"\nRESULT: {'ALL GATES PASS' if not fails else 'FAILED: ' + ', '.join(fails)}")


if __name__ == "__main__":
    main()
