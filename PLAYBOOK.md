# Bass transcription playbook — `bass_transcribe.py` / `bass_transcribe_qa.py`

This playbook is the 1:1 specification for `dsp/bass_transcribe.py` and
`dsp/bass_transcribe_qa.py`. The QA script imports its constants from the
transcriber, so the documented algorithm, the code, and the gates cannot drift
apart. The reference material is `/home/john/Downloads/3 Bass.mp3` at
`72 BPM` (half-time project grid; the music itself measures `144.2 BPM`, see
§10).

---

## 0. What went wrong before (and what this prevents)

| Old behaviour | Symptom | Now |
| --- | --- | --- |
| Note existence gated on a Hilbert **amplitude attack** (`att >= 2.0` intro / `>= 3.0` riff) | Legato same-pitch re-plucks with a strong pluck transient but almost no low-band envelope rise were dropped. Bar 6 had **7** notes instead of **9** (`E1@20.75` `att ≈ 2.1 dB`; `F1@22.75` `att ≈ −1.3 dB`). | Onset-driven existence: multi-band normalized spectral flux + librosa onset strength + 2–8 kHz pluck prominence, unioned with pitch changes and the legacy attack fallback. |
| QA only checked **note → nearest onset** | "ALL GATES PASS" while whole notes were missing. | **G5 onset recall** independently detects every strong corroborated onset and requires a note start within `±1/32 beat`; reports missed onsets and unsupported notes. |
| QA held-note/dynamics coverage used the `−33 dB` existence gate | Long holds and extended decays fail coverage even when correct (old clip also "failed"). | Duration coverage uses **`−45 dB`** (the notes ring to `peak − 20 dB` and stop at `next_onset − 0.03`); `−33 dB` is only the note-existence gate. |
| H2 fold rule could fold a lower reading up onto a stray octave ghost | `F2@47.75` (ghost) dragged `48.00 F1` up to F2. | Fold **only downward** (`key > held_key`, same pitch class, within `0.26 beat`); `D2` also folds to `D1` when the low-octave comb score is `≥ 1.08×`. |
| Quiet decay tails could become ghost notes | `G2@88.0` / `D2@184.25` pitch-change artifacts during a decay. | Ghost precision guard in the riff (no corroborated onset + weak attack + quiet `rms50`), and a rejected pitch flip keeps the held note open. |

---

## 1. Feature definitions and thresholds (exact)

All audio is decoded to **mono 48 kHz float32** through `ffmpeg`.

### 1.1 Pitch (`pitch_at`)

- Window: `t0 + 20 ms … t0 + 170 ms`, Hann, zero-padded FFT `N = 1 << 18`.
- Analysis band: `30–650 Hz`.
- Harmonic comb: candidates **E1…D3 (MIDI 28…50)**, harmonics `1..5` with
  weights `[1.0, 0.9, 0.8, 0.7, 0.6]`, stop above `650 Hz`.
- Scale snap: allowed pitch classes `{C, D, E, F, G, A}` (`0,2,4,5,7,9`);
  other pitch classes snap to the nearest allowed class.
- **Odd-harmonic octave check (legacy):** let `low = mid − 12`. If
  `low ≥ 28`, `low` is a candidate, and the peak at `3·f0(low)` is
  `≥ 0.08 × max(F in 30–650 Hz)`, fold `mid ← low`.
- **D1 low-octave check:** else if `26 ≤ low < 28` and
  `comb(low) ≥ 1.08 × comb(mid)`, fold `mid ← low` (D1 = MIDI 26).
  `C1` (24) is never folded (below the sampled bass range, 26–48).
- **Frame-loop H2 fold:** if the new reading has the same pitch class as the
  currently held note, is higher (`key > cur.key`), and the last held frame was
  within `0.26 beat`, fold `key ← cur.key`. Never fold a lower reading upward.

### 1.2 Onset corroboration

Per 16th-note slot (`beat_offset=0.25`, step `0.25` beats), all features are
sampled as the max inside `±40 ms` of the grid time.

| Feature | Band / estimator | Threshold |
| --- | --- | --- |
| Normalized band flux | `30–130 Hz` and `250–4000 Hz`; `librosa.stft(n_fft=2048, hop=256)`; positive diff of band magnitude sum; normalized by `max(2 s running max, 0.20 × global max)` | `flux = max(flux_low, flux_mid) ≥ 0.40` |
| Onset strength `os` | `40–1200 Hz` 4th-order Butterworth band-pass → `librosa.onset.onset_strength(hop_length=128, n_fft=2048)` | `≥ 1.0` |
| Pluck prominence `hb` | `2–8 kHz` 4th-order band-pass → Hilbert → `5 ms` Hann smooth → `find_peaks(distance=0.06 s, prominence=0.0005)`; value = max peak prominence in window (`0` if no peak) | `≥ 0.004` |

A slot is **corroborated** when all three hold:
`flux ≥ 0.40 AND hb ≥ 0.004 AND os ≥ 1.0`.

### 1.3 Active-bass gate

Every frame must satisfy both:

- **Legacy level**: `lvl = mean(25 Hz low-passed Hilbert envelope over
  [t0+20 ms, t0+180 ms]) > −33 dB`.
- **Low-band presence**: `30–350 Hz` 4th-order band-pass, `50 ms` RMS every
  `10 ms`; `bass_db` = max in `[t0−20 ms, t0+50 ms]`; `rest_floor` =
  20th percentile over `±2 s`, clipped to `[−70, −45] dB`;
  `margin = bass_db − rest_floor ≥ 4 dB`.

This prevents grid slots during silence, decay tails, or high-band-only drum
bleed from starting notes.

---

## 2. Note-existence union rule

Frames are processed in order. A note starts when **any** of these is true
(after the active-bass gate and octave fold):

1. `cur is None` (first note / after a rest),
2. **verified pitch change** (`key != cur.key`),
3. **legacy amplitude attack**: `att ≥ 2.0 dB` for `beat < 20`,
   `≥ 3.0 dB` for `beat ≥ 20`, where `att = max(envdb(t0+0..60 ms, 30 ms)) −
   min(envdb(t0−100..−20 ms, 20 ms))`,
4. **corroborated legato re-pluck** (`flux ≥ 0.40 AND hb ≥ 0.004 AND os ≥ 1.0`).

This union keeps dark/sustained intro and outro notes (they have a real attack
or pitch change) while recovering same-pitch legato re-plucks that have a
pluck transient but little low-band envelope rise.

A note closes when its `end` no longer reaches the next active frame; a rest
(`inactive`) frame breaks continuity. The `trigger` field records which rules
fired (`start`, `pitch_change`, `attack`, `onset`, joined with `+`).

### 2.1 Ghost precision guard (riff only, `beat ≥ 20`)

When a candidate is **not corroborated** and **not** an attack hit
(`att < threshold`):

- `has_transient = flux ≥ 0.40 AND hb ≥ 0.004`
- pitch-change candidate: reject if `rms50 < −30 dB AND not has_transient`.
- `cur is None` candidate (re-open after a level dip): reject if
  `rms50 < −31 dB AND not has_transient`.

On rejection, the currently held note stays open through the decaying tail
(`cur.end = beat + 0.25`); it is not closed and re-opened as a ghost on the
next slot. This rejects `G2@88.0` and `D2@184.25`, while keeping quiet
pitch-change pickups that have a real transient.

---

## 3. Velocities

1. `rms50` = RMS of the decoded signal over the first `50 ms` starting at the
   grid onset; `rms50Db = 20·log10(rms50)`.
2. `p98` = 98th percentile of `rms50Db` over all notes in the clip.
3. `amp = 10^((rms50Db − p98) / 20)`
4. `velocity = clip(0.96 · sqrt(amp), 0.18, 0.98)` — **no P90 normalization,
   no flat clamp at 127**, no post-hoc widening of quiet notes.

Reference (`3 Bass`, 72 BPM grid): `p98 = −15.81 dB`; velocity range
`0.256 … 0.98` (`32.5 … 124.5 / 127`), `0 %` at the ceiling; velocity
medians intro `67/127`, riff `20–36` `96/127`; `rms50` medians intro
`−26.1 dB`, riff `−19.9 dB` (bar 2 ≈ `−28.9 dB`, ~`8–9 dB` below the riff).
Velocity vs `rms50` correlation: `0.987`.

---

## 4. Durations

1. `25 ms` Hann-smoothed Hilbert envelope (`env25`).
2. Peak in the first `80 ms` after the onset.
3. Threshold = `peak − 20 dB`.
4. Find the first time the envelope stays below that threshold for at least
   **`0.45 beats`**.
5. If that point is at/after `next_onset − 0.03` (still ringing at the next
   onset), or never occurs: end = `next_onset − 0.03` beats.
6. Otherwise end at the decay point; cap every hold at **`4.0 beats`**.

Notes never overlap; the `0.03`-beat gap (`≈25 ms` at 72 BPM) lets a mono synth
with `Retrigger = NEVER` re-attack cleanly.

Reference: `F2@6.0 = 2.22` beats, `F1@14.0 = 2.22`, `A1@32.25 = 3.47`
(max hold; no 4.0 cap hit). Bars 1, 36, 42, 48 at `72 BPM` are **digital
silence** (`−75 … −90 dBFS`) — do not fill empty bars; they are real rests.

---

## 5. JSON output schema

Each note object:

```json
{
  "key": 28,
  "startBeats": 20.25,
  "durationBeats": 0.22,
  "note": "E1",
  "lvl": -18.6,
  "rms50Db": -21.8,
  "trigger": "pitch_change+attack+onset",
  "onset": {
    "corroborated": true,
    "flux": 0.79, "fluxLow": 0.79, "fluxMid": 0.78,
    "os": 2.16, "hbProm": 0.0044,
    "bassDb": -21.3, "restFloorDb": -45.0, "bassMarginDb": 23.7,
    "attackDb": 11.5
  },
  "velocity": 0.685
}
```

`key`, `startBeats`, `durationBeats`, `velocity`, `note`, `lvl` are the
compatibility fields consumed by `bass_transcribe_qa` and the Bitwig writers.
`rms50Db`, `trigger` and `onset` are audit fields.

---

## 6. CLI / MCP usage

```sh
bass-mcp/.venv/bin/python bass-mcp/dsp/bass_transcribe.py \
    --source "/home/john/Downloads/3 Bass.mp3" \
    --out /tmp/bar6-recheck/new_notes.json \
    --beat-offset 0.25 --end-beat 208 --bpm 72

bass-mcp/.venv/bin/python bass-mcp/dsp/bass_transcribe_qa.py \
    --source "/home/john/Downloads/3 Bass.mp3" \
    --notes /tmp/bar6-recheck/new_notes.json \
    --bpm 72 --beat-offset 0.25
```

`--onset-delta` is accepted for backwards compatibility and is unused: note
existence is governed by the flux/transient corroboration above. MCP wrappers
are `bass_transcribe` and `bass_transcribe_qa` in `server.py`.

---

## 7. QA gates (G1–G5)

QA imports all thresholds from `bass_transcribe.py`.

| Gate | What it checks | Pass condition |
| --- | --- | --- |
| **G1** Grid phase / timing | Note start → nearest librosa onset (`40–1200 Hz`, `delta=0.06`) offset | `abs(median) ≤ 0.02 beat` AND `≥ 80%` within `±0.125 beat` (1/32) |
| **G2** Pitch / octave | Pitch-class agreement of the full comb (`C1…D4`) vs written pitch; octave-up cases resolved by the odd-harmonic rule | `≥ 93%` pitch-class match AND (`0` octave-up ambiguities OR median `H3/max ≥ 0.04`) |
| **G3** Phrasing / segmentation | Riff same-pitch starts must be corroborated or have `att ≥ 3 dB`; held notes (`≥ 1 beat`) must have `≥ 90%` coverage above **`−45 dB`** | `0` weak unsupported same-pitch re-triggers AND `≥ 85%` of held notes pass coverage |
| **G4** Activity / dynamics | Coverage of audio above **`−45 dB`** by the note gate; velocity vs measured `rms50` correlation; no flat ceiling | uncovered `≤ 5%`, gate-on-silence `≤ 5%`, `vel_corr ≥ 0.90`, flat-at-ceiling `≤ 2%`, `max(velocity) < 1.0` |
| **G5** Onset recall / precision | Independently detect **strong corroborated onsets** (active bass + flux `≥ 0.40` + `hb ≥ 0.004` + `os ≥ 1.0`); every one must have a note start within `±0.125 beat`; classify unsupported notes (no corroborated onset, no attack threshold, no pitch change) | **`0` missed onsets AND `0` unsupported notes** |

Reference run (`3 Bass`, 422 notes):

- G1: median `−0.0112 beat` (`−9 ms`), `94.3%` within `±0.125` → PASS
- G2: `412/422` (`97.6%`) pitch-class agreement; `29` octave-up resolved, median `H3/max = 0.088` → PASS
- G3: `90` pitch-change, `319` corroborated/strong same-pitch, `0` weak; held `21`, `20` pass (`95%`) → PASS
- G4: active `83.5%`, note gate `81.2%`, uncovered `2.6%`, on-silence `0.3%`, `vel_corr = 0.987`, flat ceiling `0.0%`, range `0.26…0.98` → PASS
- G5: strong onsets `320`, missed `0`, unsupported `0` → PASS

`WARN legato/pre-attack pairs` in G3 is informational only (a weak frame
followed by a strong re-attack); it does not fail G3.

---

## 8. Reference audit (what "good" looks like)

- **422 notes**, range `4.25 → 207.97` beats at 72 BPM.
- **Bars 2–5 (intro)**: 13 notes, unchanged starts/pitches/durations:
  `4.25 C2`, `4.75 C2`, `5.5 C2`, `6.0 F2`, `8.25 A1`, `10.0 G1`,
  `11.5 G1`, `12.25 E2`, `14.0 F1`, `16.25 A1`, `18.0 A1`, `18.25 G1`,
  `19.75 G1`.
- **Bar 6**: **9** notes — `20.25 E1`, `20.5 E1`, `20.75 E1`, `21.0 E1`,
  `22.0 F1`, `22.25 F1`, `22.5 F1`, `22.75 F1`, `23.0 F1`
  (the newly recovered legato re-plucks are `20.75 E1` and `22.75 F1`).
- **Bar 7**: 12; **bar 8**: 11; **bar 10**: 10; **bar 11**: 12.
- **Empty bars** `[1, 36, 42, 48]` at 72 BPM are digital silence
  (`−75 … −90 dBFS` RMS); they are rests, not missed notes.
- **Long holds preserved**: `F2@6.0 = 2.22`, `F1@14.0 = 2.22`,
  `A1@32.25 = 3.47` beats.
- **Quiet tail kept and flagged for ear review**: `F2@31.75`
  (`rms50 ≈ −28.8 dB`, trigger `start+attack`, not onset-corroborated).
- **Verified pitch reconciliation**: on re-transcription, a note at the same
  start beat and pitch class as the existing verified clip keeps the existing
  octave. In this clip `201.75` is kept as **C3 (48)**: the raw comb picks C2,
  but the audio has C3's `130.8 Hz` fundamental (`amp = 74.2`) and essentially
  no C2 `65.4 Hz` (`amp = 1.5`).
- **Removed old ghosts**: `175.25 E1` (`rms50 −30.2 dB`, `att −12.1`) and
  `183.25 G1` (`rms50 −35.3 dB`, `att −14.1`) were quiet pitch-change
  artifacts in the previous clip and fail the ghost guard.

---

## 9. Writing the clip back to Bitwig (safe workflow)

1. Stop transport (`POST /v1/transport {"action":"stop"}`).
2. Back up the Arrangement clip:
   `GET /v1/5.2/arranger/clips?trackIndex=2&includeEvents=true` → save JSON.
3. Reconcile verified pitches (same start & pitch class → keep existing key).
4. Write the Launcher clip with the step-grid endpoint at `stepSize = 0.25`:
   `POST /v1/clip/grid` with
   `{trackIndex, slot:0, overwrite:true, mode:"replace", stepSize:0.25,
   lengthBeats:208, name:"Bass 52bar @72 (3 Bass ref)",
   notes:[{x: round(startBeats/0.25), y: key, velocity, duration: durationBeats}]}`.
   All starts must be exact multiples of `0.25`; duration is in beats.
5. Wait ~1.2–1.5 s; verify `GET /v1/clip/grid` reports the expected note count
   and that durations read back within `0.03` beats (no step conversion).
6. Print to Arrangement:
   `POST /v1/5.2/arranger/clip/print` with
   `{trackIndex, slot:0, startBeats:0, endBeats:208, apply:true,
   replaceOverlapping:true, name}`.
7. Verify the Arrangement clip (`0–208`, `422` notes, bar 6 = `9`), compare all
   notes to the JSON (`0` diffs), and confirm devices/tracks are unchanged.
8. Set the audition loop (bar 6–8 = `startBeats 20.0, lengthBeats 12.0`), set
   position `20.0`, leave transport stopped.

Do **not** call `/v1/device/layers` in this project: the bridge's layer bank is
hard-wired to an index that is no longer the Bass track. Leave devices, layer
balance, and other tracks untouched during a transcription update.

---

## 10. Tempo / bar-grid sanity (144 BPM vs 72 BPM half-time)

Measured on both `3 Bass` and `2 Drums`: **`144.2 BPM`** (median; p10
`142.4`). The project is at `72 BPM` = half-time. The bass plays **8th notes
at 144 BPM = 16th notes at 72 BPM** (`0.208 s`).

- Smallest onset-autocorr pulse: `0.208 s`; inter-onset histogram spikes at
  `0.21 s` and `0.42 s`. There are no 16th@144 notes.
- Strong high-band peaks: `69 %` on the 16th@72 grid, only `5.5 %` near the
  half-slot (which would be 16th@144).
- The bass root cells change every `2 beats @72 = 4 beats @144` (one 4/4 bar
  at 144): a clean `E1 → F1 → A1 → G1` four-bar loop at 144 = beats
  `20–28 @72` = `40–56 @144`.
- If you keep 72 BPM, treat every project bar as two musical bars; the loop
  `20–32 @72` is 6 bars at 144 (`E–F–A–G–E–F`).
- If you switch the project to 144 BPM: multiply all beats/durations by `2`
  (clip `0–416` = 104 bars), double the `0.03`-beat gap to `0.06` (same 25 ms),
  and move the loop from `20–32 @72` to `40–64 @144`. Nothing in the audio or
  note timing changes in seconds.

---

## 11. Do-not list

- Do **not** gate note existence on amplitude attack alone — it misses legato
  same-pitch re-plucks (`bar 6: 7` instead of `9`).
- Do **not** trust "all QA gates pass" without **G5 onset recall**.
- Do **not** use mean-envelope level for velocity or P90 normalization; keep
  `rms50` → P98 anchor → `sqrt` → clip `0.18…0.98` (no flat `127`).
- Do **not** measure held-note/dynamics coverage at `−33 dB`; use `−45 dB`
  because notes intentionally ring to `peak − 20 dB` and stop at
  `next_onset − 0.03`.
- Do **not** fold a lower detected octave **up** onto a held H2 ghost; fold
  only downward, and keep the D1 low-octave check at `≥ 1.08×` comb score.
- Do **not** fill empty bars `[1, 36, 42, 48]` — they are digital silence.
- Do **not** delete quiet tails blindly (`F2@31.75` stays, flagged for ear
  review) and keep verified clip octaves on re-transcription.
- Do **not** touch `3 Bass`, `2 Drums`, other reference tracks, or Bass device
  settings during a transcription update.
