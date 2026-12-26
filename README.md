# bass-mcp — Python MCP server for bass forensics and Bitwig bass patch tuning

One stdio `FastMCP` server for bass-specific DSP and tuning workflows. It imports the
shared bridge client/path resolver from [`bitwig-core-mcp`](../bitwig-core-mcp) and
pairs with it for Bitwig device control.

## Layout

- `dsp/` — bass analysis scripts moved from `drum-mcp/scripts/`:
  `bass_harmonic_forensics.py`, `bass_stereo_forensics.py`, `bass_forensics_pitchtrack.py`,
  `bass_ab_measure.py`, `bass_ab_compare.py`, `bass_transcribe.py`,
  `bass_transcribe_qa.py`, `bass_tune_helper.py`.
  They remain runnable as CLIs.
- `server.py` — MCP tool wrappers.
- `common.py` — path resolution (`BASS_MCP_*` env overrides, falling back to
  `DRUMSMCP_*`) and bridge HTTP helpers.
- [`PLAYBOOK.md`](./PLAYBOOK.md) — 1:1 specification of the transcription
  algorithm, thresholds, QA gates G1–G5, reference baseline, and the safe
  Bitwig write-back workflow.

Poly Grid and Polymer device control are generic and live in `bitwig-core-mcp`:

- `polygrid_inspect`, `polygrid_build_patch`, `polygrid_add_module`,
  `polygrid_connect`, `polygrid_disconnect`, `polygrid_move_module`,
  `polygrid_set_param`, `polygrid_set_curve`, `polygrid_set_setting`
- `get_device_voicing`, `set_device_voicing`, `inspect_device_modulation`,
  `assign_device_modulation`, `set_device_param`
- `render_audio_to_wav` (realtime monitor capture; Bitwig has no offline audio-render
  extension endpoint)

## Environment / bootstrap

```sh
cd bass-mcp
uv sync --frozen        # or `uv sync`; venv at .venv
./run.sh                # stdio server, sets BASS_MCP_BASE_URL from DRUMSMCP_BASE_URL
```

Environment variables:

| Variable | Default |
| --- | --- |
| `BASS_MCP_BASE_URL` / `DRUMSMCP_BASE_URL` / `BITWIG_MCP_BASE_URL` | `http://127.0.0.1:8182` |
| `BASS_MCP_WORK_DIR` / `BASS_MCP_DSP_WORK_DIR` | OS temp dir + `/drumsmcp-dsp` |
| `BASS_MCP_SAMPLES_DIR` / `BITWIG_MANAGED_SAMPLES_DIR` | `<current project>/samples/drumsmcp` |

## Tools

| Tool | Purpose |
| --- | --- |
| `dsp_status` | Work dir, managed samples dir, disk space, bridge health, installed `dsp/` modules. |
| `bass_harmonic_forensics(wav, notes, bpm=72, out?)` | Offline harmonic/inharmonicity forensics: per-note f0 (attack/sustain harmonic-sum), H1..H20 frequencies, cents, dB re H1, attack→sustain changes, HNR, band energy %. `notes` = `["label:beat:f_guess", ...]`. |
| `bass_stereo_forensics(source, notes?, bpm=72, json_out?)` | Native-stereo (no mono downmix) L/R correlation and Side/Mid by band, attack vs tail, sustain decay/RT60, stereo modulation spectrum. |
| `bass_pitchtrack(source, notes, bpm=72)` | Sliding-window fine f0 track + short-time 500–4000 Hz energy/flatness probe. |
| `bass_ab_measure(cand_track=20, ref_track=5, bar2="4:8", riff="20:36", ...)` | Renders candidate + reference ranges (realtime monitor capture) and compares RMS, bar2-vs-riff delta, and per-note harmonic forensics. Supports `no_render=true`, `reuse_ref=true`. |
| `bass_ab_compare(wav?, track_index=-1, ...)` | Render/load the two-note (C2 then G1) test clip and score against the cached harmonic forensics reference. |
| `bass_transcribe(source, out?, beat_offset=0.25, end_beat=208, bpm=72, onset_delta=0.07)` | Onset-driven 16th-grid transcription: harmonic comb + odd-harmonic/`D1` octave guards, note existence from corroborated multi-band flux + librosa onset strength + 2–8 kHz pluck prominence unioned with pitch changes/legacy attack (active-bass gated, ghost-guarded), `rms50` P98 velocities, `peak − 20 dB` durations (cap 4.0, `next_onset − 0.03`). Writes notes JSON. `onset_delta` is accepted for compatibility and unused. |
| `bass_transcribe_qa(source, notes?, bpm=72, beat_offset=0.25)` | G1–G5 gates: grid timing, pitch/octave, phrasing (corroborated re-plucks + held coverage at `−45 dB`), dynamics (`rms50` correlation + no flat ceiling), and **G5 onset recall/precision** (`±1/32 beat`, `0` missed onsets, `0` unsupported notes). |

## Notes

- Analysis tools are offline. `bass_ab_measure` and `bass_ab_compare` depend on
  `render_audio_to_wav` and therefore require Bitwig transport + a running bridge.
- Transcription algorithm, QA gates, reference results (422 notes, bar 6 = 9),
  and the `144.2 BPM` vs `72 BPM` half-time grid note are documented in
  [`PLAYBOOK.md`](./PLAYBOOK.md).
- Paths may be absolute, resolvable through Bitwig's project roots, or (for inputs)
  existing absolute files such as `/home/john/Downloads/3 Bass.mp3`.
- For patch authoring, prefer `polygrid_build_patch` with `col`/`row` grid cells.
  Poly Grid module coordinates are cells, not pixels (`x = -2 + 3*col`,
  `y = -1 + 3*row`); auto-flow places 4 modules per row.
