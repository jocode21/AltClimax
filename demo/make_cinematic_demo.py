"""Render the demo alternate ending: the ship turns in time.

Uses the four demo stills + narration clips in demo/assets and a soft
ambient pad generated with FFmpeg (no copyrighted music). Run from the
project root:

    python demo/make_cinematic_demo.py

Output: demo/alternate_ending_demo.mp4 (demo stills/narration are in the release zip, not committed)
"""

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cinematic_engine import Shot, Storyboard, render_video  # noqa: E402

ASSETS = Path(__file__).resolve().parent / "assets"
OUT = Path(__file__).resolve().parent / "alternate_ending_demo.mp4"


def make_music(path: Path, seconds: int = 40) -> Path:
    """A gentle original ambient pad: layered sine tones with slow fades."""
    if path.exists():
        return path
    # A major-ish pad (A2, E3, A3, C#4) with tremolo, low-passed.
    freqs = [110.0, 164.81, 220.0, 277.18]
    inputs, filters = [], []
    for i, f in enumerate(freqs):
        inputs += ["-f", "lavfi", "-t", str(seconds),
                   "-i", f"sine=frequency={f}:sample_rate=48000"]
        filters.append(f"[{i}:a]volume={0.16 / (i + 1):.3f}[t{i}]")
    mix = "".join(f"[t{i}]" for i in range(len(freqs)))
    filters.append(
        f"{mix}amix=inputs={len(freqs)}:duration=first,"
        f"tremolo=f=0.12:d=0.35,lowpass=f=900,"
        f"afade=t=in:st=0:d=3,afade=t=out:st={seconds - 4}:d=4,"
        f"aformat=sample_fmts=fltp:channel_layouts=stereo[a]"
    )
    subprocess.run(
        ["ffmpeg", "-y", *inputs, "-filter_complex", ";".join(filters),
         "-map", "[a]", "-c:a", "aac", "-b:a", "160k", str(path)],
        check=True, capture_output=True, text=True,
    )
    return path


def main() -> None:
    board = Storyboard(
        title="The Night She Turned",
        logline="An alternate ending where the ship sees the ice in time.",
        character_lock=(
            "a young woman with long auburn hair in a teal Edwardian coat, "
            "a young man in a brown jacket"
        ),
        style_lock="cinematic film still, photorealistic, 16:9",
        shots=[
            Shot(
                visual="Lookout spots the iceberg in moonlit fog",
                narration="That night, the lookout saw the ice in time.",
                camera="zoom_in",
                image_path=str(ASSETS / "shot_01_iceberg.webp"),
                audio_path=str(ASSETS / "narration_01.mp3"),
            ),
            Shot(
                visual="The liner turns away from the iceberg",
                narration="The great ship turned, slow and heavy, and the sea let her pass.",
                camera="pan_right",
                image_path=str(ASSETS / "shot_02_turn.webp"),
                audio_path=str(ASSETS / "narration_02.mp3"),
            ),
            Shot(
                visual="The couple watches dawn from the bow",
                narration="By dawn, fear had turned to wonder.",
                camera="zoom_out",
                image_path=str(ASSETS / "shot_03_dawn.webp"),
                audio_path=str(ASSETS / "narration_03.mp3"),
            ),
            Shot(
                visual="The ship arrives safely into harbour at sunrise",
                narration="And this time, everyone came home.",
                camera="pan_left",
                image_path=str(ASSETS / "shot_04_harbour.webp"),
                audio_path=str(ASSETS / "narration_04.mp3"),
            ),
        ],
    )
    music = make_music(ASSETS / "ambient_pad.m4a")
    render_video(board, OUT, music_path=music)
    print(f"Demo written to {OUT}")


if __name__ == "__main__":
    main()
