"""AltClimax cinematic ending engine.

Turns an alternate ending into a short film scene instead of a slideshow:

    script climax -> storyboard (6-8 shots) -> one image per shot
    -> one narration clip per shot -> cinematic MP4

The render step gives every shot a slow camera move (zoom / pan), smooth
crossfade transitions, burned-in subtitles timed to the narration, a title
card, letterbox bars, and background music that ducks under the voice.
Images are centre-cropped to 16:9, never stretched.

This module is deliberately dependency-light: Python standard library plus
ffmpeg/ffprobe on PATH. It contains no API keys and makes no network calls.
The host app (AltClimax) supplies three callables -- one for the text model,
one for image generation, one for text-to-speech -- see
altclimax_integration.py.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

CAMERA_MOVES = ("zoom_in", "zoom_out", "pan_left", "pan_right", "static")
DEFAULT_STYLE_LOCK = (
    "cinematic film still, photorealistic, dramatic lighting, "
    "rich colour grade, 16:9 widescreen composition, no text, no watermark"
)


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------

@dataclass
class Shot:
    """One storyboard shot."""

    visual: str                       # what the image model should draw
    narration: str                    # spoken line for this shot
    camera: str = "zoom_in"           # one of CAMERA_MOVES
    dialogue: str = ""                # optional character line (subtitle)
    image_path: str | None = None     # filled in after image generation
    audio_path: str | None = None     # filled in after TTS
    duration: float | None = None     # seconds; derived from audio if unset

    def subtitle_text(self) -> str:
        parts = [p.strip() for p in (self.narration, self.dialogue) if p.strip()]
        return "\n".join(parts)


@dataclass
class Storyboard:
    title: str
    logline: str
    character_lock: str               # fixed character description, reused
    style_lock: str                   # fixed visual style, reused
    shots: list[Shot] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "logline": self.logline,
            "character_lock": self.character_lock,
            "style_lock": self.style_lock,
            "shots": [vars(s) for s in self.shots],
        }


# --------------------------------------------------------------------------
# Script context: read the climax, not the opening
# --------------------------------------------------------------------------

_SCENE_HEADING = re.compile(
    r"^\s*(INT\.|EXT\.|INT/EXT\.|EST\.)\s+.+$", re.IGNORECASE | re.MULTILINE
)


def extract_climax_context(script_text: str, max_chars: int = 9000) -> str:
    """Return the part of a screenplay that matters for rewriting the ending.

    The original AltClimax sent only the first 1,500 characters of the
    script -- the opening -- so the rewrite barely knew the real climax.
    This takes the final act instead: from the last scene heading that
    starts the closing stretch, capped at ``max_chars``.
    """
    text = (script_text or "").strip()
    if len(text) <= max_chars:
        return text

    tail = text[-max_chars:]
    # Start at a scene heading inside the tail when one exists near the
    # front of it, so the context begins at a clean scene boundary.
    headings = list(_SCENE_HEADING.finditer(tail))
    if headings and headings[0].start() < max_chars * 0.35:
        tail = tail[headings[0].start():]
    else:
        # Otherwise start at the next line break to avoid a cut word.
        nl = tail.find("\n")
        if 0 < nl < 400:
            tail = tail[nl + 1:]
    return tail.strip()


# --------------------------------------------------------------------------
# Storyboard prompt + parsing
# --------------------------------------------------------------------------

def build_storyboard_prompt(
    movie: str,
    user_idea: str,
    climax_context: str,
    mood: str = "hopeful",
    num_shots: int = 7,
) -> str:
    """Prompt for the text model. Demands strict JSON so parsing is safe."""
    num_shots = max(4, min(10, int(num_shots)))
    return f"""You are rewriting the ending of the movie "{movie}" as a short film scene.

The viewer's idea for the new ending:
{user_idea}

Target mood: {mood}

Here is the final part of the original screenplay, so your new ending
connects to the real climax, characters and setting:
---
{climax_context}
---

Write a storyboard of exactly {num_shots} shots that tells this new ending
as a clear visual story: setup, turning point, emotional peak, resolution.

Rules:
- Keep the real character names in narration and dialogue.
- In "visual" descriptions, describe characters by appearance only
  (age, hair, clothing) -- never actor names, never trademarked items.
- Invent one fixed appearance description per main character and reuse the
  exact same words in every shot they appear in. Put those descriptions in
  "character_lock".
- Each narration line is 1-2 sentences, written to be spoken aloud in
  about 4-6 seconds.
- Vary the camera moves. Allowed values: {", ".join(CAMERA_MOVES)}.

Reply with ONLY a JSON object, no markdown fences, in exactly this shape:
{{
  "title": "short title for the new ending",
  "logline": "one sentence summary",
  "character_lock": "fixed appearance description of each main character",
  "style_lock": "one fixed visual style phrase used for every shot",
  "shots": [
    {{
      "visual": "what the camera sees in this shot",
      "narration": "spoken narration line",
      "dialogue": "optional character line, or empty string",
      "camera": "zoom_in"
    }}
  ]
}}"""


def parse_storyboard(model_text: str) -> Storyboard:
    """Parse the text model's reply into a Storyboard.

    Tolerates markdown fences and stray prose around the JSON object.
    Raises ValueError with a plain message if no usable storyboard is found.
    """
    if not model_text or not model_text.strip():
        raise ValueError("The text model returned an empty reply.")

    text = model_text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("No storyboard JSON found in the model reply.")

    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"Storyboard JSON could not be read: {exc}") from exc

    raw_shots = data.get("shots") or []
    shots: list[Shot] = []
    for raw in raw_shots:
        if not isinstance(raw, dict):
            continue
        visual = str(raw.get("visual", "")).strip()
        narration = str(raw.get("narration", "")).strip()
        if not visual or not narration:
            continue
        camera = str(raw.get("camera", "zoom_in")).strip().lower()
        if camera not in CAMERA_MOVES:
            camera = "zoom_in"
        shots.append(Shot(
            visual=visual,
            narration=narration,
            dialogue=str(raw.get("dialogue", "")).strip(),
            camera=camera,
        ))

    if len(shots) < 3:
        raise ValueError(
            f"Storyboard needs at least 3 usable shots, got {len(shots)}."
        )

    return Storyboard(
        title=str(data.get("title", "Alternate Ending")).strip() or "Alternate Ending",
        logline=str(data.get("logline", "")).strip(),
        character_lock=str(data.get("character_lock", "")).strip(),
        style_lock=str(data.get("style_lock", "")).strip() or DEFAULT_STYLE_LOCK,
        shots=shots[:10],
    )


def image_prompt_for_shot(shot: Shot, board: Storyboard) -> str:
    """One image prompt with character + style locked across every shot.

    Reusing the exact same character and style wording is what stops the
    cast and the look from changing between shots.
    """
    parts = [shot.visual.rstrip(". ")]
    if board.character_lock:
        parts.append(board.character_lock.rstrip(". "))
    parts.append(board.style_lock or DEFAULT_STYLE_LOCK)
    return ". ".join(parts) + "."


# --------------------------------------------------------------------------
# ffmpeg helpers
# --------------------------------------------------------------------------

def _require_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise RuntimeError(
                f"{tool} is not installed or not on PATH. "
                "Install FFmpeg first (https://ffmpeg.org/download.html)."
            )


def probe_duration(path: str | Path) -> float:
    """Duration of a media file in seconds (0.0 if it cannot be read)."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, timeout=30,
        )
        return float(out.stdout.strip())
    except (ValueError, subprocess.SubprocessError):
        return 0.0


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or "").strip().splitlines()[-12:])
        raise RuntimeError(f"FFmpeg failed:\n{tail}")


def _find_font() -> str | None:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
        "C:/Windows/Fonts/georgiab.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def _escape_drawtext(text: str) -> str:
    return (text.replace("\\", "\\\\").replace(":", "\\:")
            .replace("'", "\\'").replace("%", "\\%"))


def _escape_filter_path(path: str) -> str:
    """Escape a file path for use inside an FFmpeg filter argument.

    Windows paths contain a drive colon (C:/Windows/Fonts/...) which
    FFmpeg reads as an option separator unless it is escaped, even
    inside quotes.
    """
    return path.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def _camera_filter(camera: str, frames: int, width: int, height: int, fps: int) -> str:
    """Ken Burns camera move over a still image.

    The image is first scaled/cropped to 2x the output size so the zoom
    stays smooth and the picture is never stretched.
    """
    big_w, big_h = width * 2, height * 2
    base = (f"scale={big_w}:{big_h}:force_original_aspect_ratio=increase,"
            f"crop={big_w}:{big_h}")
    f = max(frames, 2)
    if camera == "zoom_out":
        z = f"max(1.14-0.14*on/{f},1.0)"
        x = "iw/2-(iw/zoom/2)"
        y = "ih/2-(ih/zoom/2)"
    elif camera == "pan_right":
        z, x, y = "1.10", f"(iw-iw/zoom)*on/{f}", "ih/2-(ih/zoom/2)"
    elif camera == "pan_left":
        z, x, y = "1.10", f"(iw-iw/zoom)*(1-on/{f})", "ih/2-(ih/zoom/2)"
    elif camera == "static":
        z, x, y = "1.03", "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"
    else:  # zoom_in
        z = f"min(1.0+0.14*on/{f},1.14)"
        x = "iw/2-(iw/zoom/2)"
        y = "ih/2-(ih/zoom/2)"
    return (f"{base},zoompan=z='{z}':x='{x}':y='{y}':d={frames}"
            f":s={width}x{height}:fps={fps}")


def _render_segment(
    image_path: str,
    audio_path: str | None,
    duration: float,
    camera: str,
    out_path: Path,
    width: int,
    height: int,
    fps: int,
    letterbox: bool,
    title_text: str | None = None,
    subtitle_text: str | None = None,
) -> None:
    frames = max(int(round(duration * fps)), 2)
    vf = _camera_filter(camera, frames, width, height, fps)
    vf += ",eq=saturation=1.06:contrast=1.03,vignette=PI/5"
    if title_text:
        # Title card: darken + blur the first shot behind the words.
        vf += ",boxblur=18:2,eq=brightness=-0.28"
        font = _find_font()
        font_opt = f"fontfile='{_escape_filter_path(font)}':" if font else ""
        vf += (f",drawtext={font_opt}text='{_escape_drawtext(title_text)}'"
               f":fontsize={int(height * 0.072)}:fontcolor=white"
               f":x=(w-text_w)/2:y=(h-text_h)/2-{int(height * 0.05)}"
               f":shadowcolor=black@0.6:shadowx=2:shadowy=2")
        if subtitle_text:
            vf += (f",drawtext={font_opt}text='{_escape_drawtext(subtitle_text)}'"
                   f":fontsize={int(height * 0.034)}:fontcolor=white@0.85"
                   f":x=(w-text_w)/2:y=(h/2)+{int(height * 0.045)}"
                   f":shadowcolor=black@0.6:shadowx=1:shadowy=1")
    if letterbox:
        bar = int(height * 0.065)
        vf += (f",drawbox=x=0:y=0:w=iw:h={bar}:color=black:t=fill"
               f",drawbox=x=0:y=ih-{bar}:w=iw:h={bar}:color=black:t=fill")
    vf += f",format=yuv420p,fps={fps}"

    cmd = ["ffmpeg", "-y", "-i", image_path]
    if audio_path:
        cmd += ["-i", audio_path]
        # Small lead-in so the voice does not start on the cut, then pad
        # or trim to exactly the segment length.
        af = (f"aresample=48000,adelay=350|350,apad,atrim=0:{duration:.3f},"
              f"aformat=sample_fmts=fltp:channel_layouts=stereo")
    else:
        cmd += ["-f", "lavfi", "-t", f"{duration:.3f}",
                "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"]
        af = "aformat=sample_fmts=fltp:channel_layouts=stereo"

    cmd += ["-filter_complex", f"[0:v]{vf}[v];[1:a]{af}[a]",
            "-map", "[v]", "-map", "[a]",
            "-t", f"{duration:.3f}",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-c:a", "aac", "-b:a", "192k", str(out_path)]
    _run(cmd)


def _ass_time(seconds: float) -> str:
    seconds = max(seconds, 0.0)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def _write_subtitles(path: Path, cues: list[tuple[float, float, str]],
                     width: int, height: int) -> None:
    font_size = max(int(height * 0.040), 20)
    margin_v = int(height * 0.085)
    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, "
        "BackColour, Bold, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV",
        f"Style: Default,DejaVu Sans,{font_size},&H00FFFFFF,&H00000000,"
        f"&H64000000,-1,1,2,1,2,60,60,{margin_v}",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Text",
    ]
    for start, end, text in cues:
        clean = text.replace("\n", "\\N").replace("{", "(").replace("}", ")")
        lines.append(
            f"Dialogue: 0,{_ass_time(start)},{_ass_time(end)},Default,{clean}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# Main render
# --------------------------------------------------------------------------

def render_video(
    board: Storyboard,
    output_path: str | Path,
    music_path: str | Path | None = None,
    width: int = 1920,
    height: int = 1080,
    fps: int = 30,
    transition: float = 0.7,
    title_seconds: float = 2.4,
    letterbox: bool = True,
    burn_subtitles: bool = True,
    music_volume: float = 0.14,
) -> Path:
    """Render a storyboard (images + narration already generated) to MP4.

    Every shot needs ``image_path`` set. ``audio_path`` is optional; without
    it the shot is silent and uses ``duration`` (default 4.5s). With audio,
    the shot lasts as long as its narration plus a short breathing pad --
    so picture and voice stay in sync shot by shot, unlike the original
    equal-split slideshow.
    """
    _require_ffmpeg()
    shots = [s for s in board.shots if s.image_path]
    if not shots:
        raise ValueError("No shots with images to render.")
    for s in shots:
        if not os.path.exists(s.image_path):
            raise FileNotFoundError(f"Shot image not found: {s.image_path}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    durations: list[float] = []
    for s in shots:
        if s.duration:
            durations.append(max(float(s.duration), 1.5))
        elif s.audio_path and os.path.exists(s.audio_path):
            durations.append(max(probe_duration(s.audio_path) + 0.9, 3.0))
        else:
            durations.append(4.5)

    with tempfile.TemporaryDirectory(prefix="altclimax_") as tmp:
        tmpdir = Path(tmp)
        segments: list[Path] = []
        seg_durations: list[float] = []

        if title_seconds > 0:
            title_seg = tmpdir / "seg_title.mp4"
            _render_segment(
                shots[0].image_path, None, title_seconds, "zoom_in",
                title_seg, width, height, fps, letterbox,
                title_text=board.title,
                subtitle_text=board.logline[:90] if board.logline else None,
            )
            segments.append(title_seg)
            seg_durations.append(title_seconds)

        for i, (shot, dur) in enumerate(zip(shots, durations)):
            seg = tmpdir / f"seg_{i:02d}.mp4"
            _render_segment(
                shot.image_path,
                shot.audio_path if shot.audio_path and os.path.exists(shot.audio_path) else None,
                dur, shot.camera, seg, width, height, fps, letterbox,
            )
            segments.append(seg)
            seg_durations.append(dur)

        # Final timeline: each segment starts `transition` before the
        # previous one ends (the crossfade overlap).
        starts: list[float] = []
        cursor = 0.0
        for dur in seg_durations:
            starts.append(cursor)
            cursor += dur - transition
        total = cursor + transition

        cues: list[tuple[float, float, str]] = []
        shot_offset = 1 if title_seconds > 0 else 0
        for i, shot in enumerate(shots):
            text = shot.subtitle_text()
            if not text:
                continue
            seg_start = starts[i + shot_offset]
            cues.append((seg_start + 0.45,
                         seg_start + durations[i] - transition - 0.15,
                         text))

        # Build the join filter: xfade chain for video, acrossfade for audio.
        cmd = ["ffmpeg", "-y"]
        for seg in segments:
            cmd += ["-i", str(seg)]
        music_index = None
        if music_path and os.path.exists(music_path):
            music_index = len(segments)
            cmd += ["-stream_loop", "-1", "-i", str(music_path)]

        filters: list[str] = []
        if len(segments) == 1:
            filters.append("[0:v]null[vout]")
            filters.append("[0:a]anull[narr]")
        else:
            v_label, a_label = "0:v", "0:a"
            for i in range(1, len(segments)):
                v_next = "vjoin" if i == len(segments) - 1 else f"vx{i}"
                a_next = "narr" if i == len(segments) - 1 else f"ax{i}"
                offset = starts[i]
                filters.append(
                    f"[{v_label}][{i}:v]xfade=transition=fade"
                    f":duration={transition:.3f}:offset={offset:.3f}[{v_next}]"
                )
                filters.append(
                    f"[{a_label}][{i}:a]acrossfade=d={transition:.3f}[{a_next}]"
                )
                v_label, a_label = v_next, a_next

        if burn_subtitles and cues:
            subs = tmpdir / "subs.ass"
            _write_subtitles(subs, cues, width, height)
            subs_escaped = _escape_filter_path(str(subs))
            filters.append(f"[vjoin]subtitles='{subs_escaped}'[vout]")
        elif len(segments) > 1:
            filters.append("[vjoin]null[vout]")

        if music_index is not None:
            # Music loops under the whole film, fades in/out, and ducks
            # down automatically whenever the narration is speaking.
            fade_out_start = max(total - 2.0, 0.0)
            filters.append(
                f"[{music_index}:a]aresample=48000,atrim=0:{total:.3f},"
                f"volume={music_volume:.3f},"
                f"afade=t=in:st=0:d=1.5,afade=t=out:st={fade_out_start:.3f}:d=2.0,"
                f"aformat=sample_fmts=fltp:channel_layouts=stereo[music]"
            )
            filters.append("[narr]asplit=2[narr_main][narr_side]")
            filters.append(
                "[music][narr_side]sidechaincompress="
                "threshold=0.03:ratio=8:attack=80:release=600[ducked]"
            )
            filters.append(
                "[narr_main][ducked]amix=inputs=2:duration=first:"
                "dropout_transition=0:normalize=0,"
                "alimiter=limit=0.95[aout]"
            )
        else:
            filters.append("[narr]anull[aout]")

        cmd += ["-filter_complex", ";".join(filters),
                "-map", "[vout]", "-map", "[aout]",
                "-t", f"{total:.3f}",
                "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                "-pix_fmt", "yuv420p", "-r", str(fps),
                "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart", str(output_path)]
        _run(cmd)

    return output_path
