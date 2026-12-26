"""bass-mcp — Python FastMCP server for bass forensics, transcription QA, and A/B tuning.

Bass DSP lives in ``dsp/`` (moved from drum-mcp/scripts): harmonic and stereo
forensics, pitch tracking, transcription/QA, and A/B render comparison.
Poly Grid and Polymer device control live in ``bitwig-core-mcp`` (polygrid_*,
get/set_device_voicing, inspect/assign_device_modulation, set_device_param,
render_audio_to_wav) and are shared with this server.

Note: render-based tools (bass_ab_*) use Bitwig's realtime monitor capture via
``bitwig_core_mcp.render_audio.render_audio_to_wav``; Bitwig has no offline
audio-render extension endpoint. Prefer ``bass_harmonic_forensics`` on already
rendered/decoded WAVs when you want pure offline analysis.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DSP = HERE / "dsp"
for _p in (HERE, DSP):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    import bitwig_core_mcp  # noqa: F401
except ModuleNotFoundError:  # allow running without an installed editable dep
    sys.path.insert(0, str(HERE.parent / "bitwig-core-mcp" / "src"))

from mcp.server.fastmcp import FastMCP  # noqa: E402
from mcp.server.fastmcp.exceptions import ToolError  # noqa: E402

import common  # noqa: E402

mcp = FastMCP(
    "bass-mcp",
    instructions=(
        "Bass workflow MCP server: harmonic/stereo forensics, pitch tracking, bass "
        "transcription + QA gates, and A/B render comparison against a bass stem. "
        "Pair with bitwig-core-mcp for Bitwig transport, clip/device edits, Polymer "
        "voicing/modulation, and Poly Grid patch building (polygrid_* tools). "
        "Render-based tools play the Arrangement in realtime; analysis-only tools are "
        "offline. Input audio paths may be absolute, project-relative, or file handles "
        "(rec:/smp:/proj:/asset:) when resolvable through Bitwig's project roots."
    ),
    log_level="WARNING",
)


def _pretty(obj) -> str:
    return json.dumps(obj, indent=2, default=common._json_default)


def _resolve_input(path_or_ref: str) -> Path:
    try:
        return common.resolve_audio_path(path_or_ref)
    except Exception:
        p = Path(str(path_or_ref)).expanduser()
        if p.is_file():
            return p
        raise


def _resolve_out(path: str | None, default_name: str) -> Path:
    if path:
        return common.resolve_output_path(path, persistent=True)
    return common.WORK_DIR / "bass" / default_name


def _run_script(script: str, args: list[str], timeout: float = 900.0) -> dict:
    cmd = [sys.executable, str(DSP / script), *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    out = {"returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr[-4000:]}
    if proc.returncode != 0:
        raise ToolError(_pretty(out))
    return out


def _parse_note_specs(notes: list[str] | list[dict] | None) -> list[tuple[str, float, float | None]]:
    specs: list[tuple[str, float, float | None]] = []
    for item in notes or []:
        if isinstance(item, dict):
            specs.append((str(item.get("label", "")), float(item["beat"]), float(item["f_guess"]) if item.get("f_guess") is not None else None))
            continue
        parts = str(item).split(":")
        if len(parts) < 2:
            raise ToolError(f"note spec must be 'label:beat[:f_guess]', got {item!r}")
        fg = float(parts[2]) if len(parts) >= 3 and parts[2] != "" else None
        specs.append((parts[0], float(parts[1]), fg))
    return specs


@mcp.tool(
    title="Bass DSP status",
    description="Report bass-mcp work dir, managed samples dir, free disk, bridge health, and installed modules.",
)
def dsp_status() -> str:
    import shutil

    info: dict = {
        "workDir": str(common.WORK_DIR),
        "managedSamplesDir": str(common.samples_dir()),
        "bridgeBase": common.BRIDGE_BASE,
        "modules": sorted(p.stem for p in DSP.glob("*.py")),
    }
    try:
        usage = shutil.disk_usage(common.WORK_DIR)
        info["workDirDiskFreeGb"] = round(usage.free / 1024**3, 2)
    except Exception:
        pass
    try:
        info["bridge"] = common.bridge_request("GET", "/v1/health", timeout=8)
    except Exception as e:
        info["bridge"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    return _pretty(info)


@mcp.tool(
    title="Bass harmonic forensics",
    description=(
        "Read-only harmonic/inharmonicity forensics for a monophonic bass source. Each "
        "note spec is 'label:beat:f_guess' (beat on the given BPM grid, f_guess Hz). "
        "Returns per-note f0 (attack/sustain harmonic-sum), H1..H20 measured frequency, "
        "cents vs k*f0, level re H1 (attack/sustain + attack->sustain change), HNR in "
        "500-1200 / 1200-3500 Hz, and band energy %. Offline (decodes with ffmpeg). "
        "Writes JSON to `out` when provided or under the work dir."
    ),
)
def bass_harmonic_forensics(
    wav: str,
    notes: list[str],
    bpm: float = 72.0,
    out: str | None = None,
) -> str:
    import bass_harmonic_forensics as bf

    try:
        src = _resolve_input(wav)
        specs = _parse_note_specs(notes)
        x = bf.decode(str(src))
        env = bf.envelope(x)
        rows = []
        for label, beat, f_guess in specs:
            if f_guess is None:
                raise ToolError("f_guess is required in each note spec")
            r = bf.analyse_note(x, env, bf.SR, label, beat, bpm, f_guess)
            if r is not None:
                rows.append(r)
        out_path = _resolve_out(out, "harmonic_forensics.json")
        common.write_json(out_path, {"source": str(src), "bpm": bpm, "notes": rows})
        return _pretty({"source": str(src), "json": str(out_path), "notes": rows})
    except ToolError:
        raise
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Bass stereo forensics",
    description=(
        "Native-stereo forensics (no mono downmix): L/R correlation and Side/Mid dB split "
        "by band (<180, 180-1200, >1200 Hz) for attack (0-200 ms) vs tail (400-1400 ms), "
        "sustain decay/RT60, and stereo modulation spectrum. Offline; wraps "
        "dsp/bass_stereo_forensics.py. Return value includes stdout plus parsed JSON."
    ),
)
def bass_stereo_forensics(
    source: str,
    notes: list[str] | None = None,
    bpm: float = 72.0,
    json_out: str | None = None,
) -> str:
    try:
        src = _resolve_input(source)
        out_path = _resolve_out(json_out, "stereo_forensics.json")
        args = ["--source", str(src), "--bpm", str(bpm), "--json-out", str(out_path)]
        if notes:
            args += ["--notes", *[str(n) for n in notes]]
        res = _run_script("bass_stereo_forensics.py", args)
        res["json_path"] = str(out_path)
        if out_path.is_file():
            res["json"] = json.loads(out_path.read_text(encoding="utf-8"))
        return _pretty(res)
    except ToolError:
        raise
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Bass pitch track",
    description=(
        "Sliding-window fine f0 track (Hann DTFT) and 500-4000 Hz short-time energy/"
        "flatness probe around note onsets. Notes are 'label:beat:f_guess'. Offline."
    ),
)
def bass_pitchtrack(source: str, notes: list[str], bpm: float = 72.0) -> str:
    import bass_forensics_pitchtrack as bt
    import bass_harmonic_forensics as bf

    try:
        src = _resolve_input(source)
        specs = _parse_note_specs(notes)
        x = bf.decode(str(src))
        env = bf.envelope(x)
        out_rows = []
        for label, beat, f_guess in specs:
            if f_guess is None:
                raise ToolError("f_guess is required in each note spec")
            i0 = bf.find_onset(x, env, beat * 60.0 / bpm)
            out_rows.append({
                "label": label,
                "beat": beat,
                "onset_sec": i0 / bf.SR,
                "pitch_track_ms_hz": bt.track(x, i0, f_guess),
                "hf_energy_flatness": [
                    {"t_ms": t, "rms_db": rms, "flatness": flat}
                    for t, rms, flat in bt.hf_measure(x, i0)
                ],
            })
        return _pretty({"source": str(src), "bpm": bpm, "notes": out_rows})
    except ToolError:
        raise
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Bass A/B measure (render)",
    description=(
        "Render a candidate track and the reference bass track over bar2 and riff ranges "
        "and compare whole-range RMS, bar2-vs-riff level delta, and per-note harmonic "
        "forensics (H2/H3/H4 attack/sustain, H5-H12 decay, bands, HNR). Uses Bitwig realtime "
        "monitor capture via render_audio_to_wav. Pass no_render=true to analyze existing "
        "WAVs, reuse_ref=true to reuse cached reference renders."
    ),
)
def bass_ab_measure(
    cand_track: int = 20,
    ref_track: int = 5,
    bar2: str = "4:8",
    riff: str = "20:36",
    bar2_note: str = "C2:4.25:65.3",
    riff_note: str = "G1:26.0:49.2",
    bar2_first: float = 4.25,
    riff_first: float = 20.25,
    no_render: bool = False,
    reuse_ref: bool = False,
    json_out: str | None = None,
) -> str:
    try:
        args = [
            "--cand-track", str(cand_track), "--ref-track", str(ref_track),
            "--bar2", bar2, "--riff", riff, "--bar2-note", bar2_note, "--riff-note", riff_note,
            "--bar2-first", str(bar2_first), "--riff-first", str(riff_first),
        ]
        if no_render:
            args.append("--no-render")
        if reuse_ref:
            args.append("--reuse-ref")
        out_path = _resolve_out(json_out, "bass_ab_measure.json")
        args += ["--json-out", str(out_path)]
        res = _run_script("bass_ab_measure.py", args, timeout=300.0)
        res["json_path"] = str(out_path)
        return _pretty(res)
    except ToolError:
        raise
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Bass A/B compare (render)",
    description=(
        "Render a candidate bass track's test clip (two sustained notes C2 then G1) or load "
        "an existing WAV and score it against the cached harmonic forensics reference. "
        "Uses Bitwig realtime capture unless wav is supplied."
    ),
)
def bass_ab_compare(
    wav: str | None = None,
    track_index: int = -1,
    out_name: str = "bass-ab-candidate.wav",
    bpm: float = 72.0,
    c2_beat: float = 0.25,
    g1_beat: float = 2.25,
    json_out: str | None = None,
) -> str:
    try:
        args = ["--track-index", str(track_index), "--out-name", out_name,
                "--bpm", str(bpm), "--c2-beat", str(c2_beat), "--g1-beat", str(g1_beat)]
        if wav:
            args += ["--wav", str(_resolve_input(wav))]
        out_path = _resolve_out(json_out, "bass_ab_compare.json")
        args += ["--json-out", str(out_path)]
        res = _run_script("bass_ab_compare.py", args, timeout=300.0)
        res["json_path"] = str(out_path)
        return _pretty(res)
    except ToolError:
        raise
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Bass transcribe",
    description=(
        "Transcribe a bass stem onto a 16th-note grid: harmonic-comb pitch scorer with "
        "odd-harmonic/D1 octave guards; onset-driven note existence from corroborated multi-band "
        "normalized spectral flux + librosa onset strength + 2-8 kHz pluck prominence unioned "
        "with pitch changes and legacy attack (active-bass gated, ghost-guarded); rms50 P98 "
        "velocities; peak-20 dB decay durations (4.0-beat cap, next_onset-0.03). Writes notes JSON "
        "(default under the work dir) and returns its path, note count, and script stdout."
    ),
)
def bass_transcribe(
    source: str,
    out: str | None = None,
    beat_offset: float = 0.25,
    end_beat: float = 208.0,
    bpm: float = 72.0,
    onset_delta: float = 0.07,
) -> str:
    try:
        src = _resolve_input(source)
        out_path = _resolve_out(out, "bass_notes.json")
        args = ["--source", str(src), "--out", str(out_path), "--beat-offset", str(beat_offset),
                "--end-beat", str(end_beat), "--bpm", str(bpm), "--onset-delta", str(onset_delta)]
        res = _run_script("bass_transcribe.py", args, timeout=600.0)
        res["out"] = str(out_path)
        if out_path.is_file():
            data = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "notes" in data:
                res["note_count"] = len(data["notes"])
            elif isinstance(data, list):
                res["note_count"] = len(data)
        return _pretty(res)
    except ToolError:
        raise
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Bass transcription QA",
    description=(
        "Run quality-assurance gates G1-G5 (grid phase/timing, pitch class/octave confidence, "
        "phrasing/segmentation, activity/dynamics, and onset recall/precision) against a bass "
        "transcription JSON."
    ),
)
def bass_transcribe_qa(
    source: str,
    notes: str | None = None,
    bpm: float = 72.0,
    beat_offset: float = 0.25,
) -> str:
    try:
        src = _resolve_input(source)
        notes_path = _resolve_input(notes) if notes else _resolve_out(None, "bass_notes.json")
        args = ["--source", str(src), "--notes", str(notes_path), "--bpm", str(bpm),
                "--beat-offset", str(beat_offset)]
        res = _run_script("bass_transcribe_qa.py", args, timeout=600.0)
        return _pretty(res)
    except ToolError:
        raise
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    mcp.run()
