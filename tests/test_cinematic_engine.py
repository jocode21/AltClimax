"""Tests for the cinematic ending engine. Run: python -m pytest tests/
or plain: python -m unittest discover tests
"""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cinematic_engine import (  # noqa: E402
    Shot,
    _escape_filter_path,
    Storyboard,
    build_storyboard_prompt,
    extract_climax_context,
    image_prompt_for_shot,
    parse_storyboard,
    probe_duration,
    render_video,
)

SAMPLE = {
    "title": "The Night She Turned",
    "logline": "The ship sees the ice in time.",
    "character_lock": "a young woman with long auburn hair in a teal coat",
    "style_lock": "cinematic film still, photorealistic, 16:9",
    "shots": [
        {"visual": "Lookout spots iceberg", "narration": "He saw it in time.",
         "dialogue": "", "camera": "zoom_in"},
        {"visual": "Ship turns away", "narration": "The ship turned.",
         "dialogue": "Hard to starboard!", "camera": "pan_right"},
        {"visual": "Dawn at the bow", "narration": "By dawn, calm.",
         "dialogue": "", "camera": "bogus_move"},
        {"visual": "Harbour arrival", "narration": "Everyone came home.",
         "dialogue": "", "camera": "zoom_out"},
    ],
}


class TestStoryboardParsing(unittest.TestCase):
    def test_plain_json(self):
        board = parse_storyboard(json.dumps(SAMPLE))
        self.assertEqual(board.title, "The Night She Turned")
        self.assertEqual(len(board.shots), 4)

    def test_fenced_json_with_prose(self):
        text = "Here is your storyboard:\n```json\n" + json.dumps(SAMPLE) + "\n```"
        board = parse_storyboard(text)
        self.assertEqual(len(board.shots), 4)

    def test_bad_camera_falls_back(self):
        board = parse_storyboard(json.dumps(SAMPLE))
        self.assertEqual(board.shots[2].camera, "zoom_in")

    def test_too_few_shots_rejected(self):
        bad = dict(SAMPLE, shots=SAMPLE["shots"][:2])
        with self.assertRaises(ValueError):
            parse_storyboard(json.dumps(bad))

    def test_empty_reply_rejected(self):
        with self.assertRaises(ValueError):
            parse_storyboard("   ")


class TestPromptAndLocks(unittest.TestCase):
    def test_prompt_contains_idea_mood_and_climax(self):
        prompt = build_storyboard_prompt(
            "Titanic", "ship turns in time", "INT. BRIDGE - NIGHT", "hopeful", 7
        )
        self.assertIn("ship turns in time", prompt)
        self.assertIn("hopeful", prompt)
        self.assertIn("INT. BRIDGE", prompt)
        self.assertIn("exactly 7 shots", prompt)

    def test_image_prompt_locks_character_and_style(self):
        board = parse_storyboard(json.dumps(SAMPLE))
        prompt = image_prompt_for_shot(board.shots[0], board)
        self.assertIn("auburn hair", prompt)
        self.assertIn("cinematic film still", prompt)


class TestWindowsPaths(unittest.TestCase):
    def test_drive_colon_escaped_for_ffmpeg_filter(self):
        # Regression: C:/Windows/Fonts/georgiab.ttf broke drawtext parsing
        # on Windows because the drive colon read as an option separator.
        self.assertEqual(
            _escape_filter_path("C:/Windows/Fonts/georgiab.ttf"),
            "C\\:/Windows/Fonts/georgiab.ttf",
        )
        self.assertEqual(
            _escape_filter_path("C:\\Users\\joel\\subs.ass"),
            "C\\:/Users/joel/subs.ass",
        )


class TestClimaxContext(unittest.TestCase):
    def test_short_script_returned_whole(self):
        self.assertEqual(extract_climax_context("INT. ROOM - DAY"), "INT. ROOM - DAY")

    def test_long_script_returns_final_act_not_opening(self):
        opening = "OPENING SCENE " * 500
        climax = "\nINT. BRIDGE - NIGHT\nThe lookout shouts.\n" + "Final act. " * 200
        context = extract_climax_context(opening + climax, max_chars=3000)
        self.assertNotIn("OPENING SCENE", context)
        self.assertIn("INT. BRIDGE", context)


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
class TestRender(unittest.TestCase):
    def test_render_small_video_with_subtitles_and_music(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            # Two solid-colour stills + a tone as narration + a pad as music.
            for i, colour in enumerate(("navy", "darkorange")):
                subprocess.run(
                    ["ffmpeg", "-y", "-f", "lavfi", "-i",
                     f"color=c={colour}:s=1280x720", "-frames:v", "1",
                     str(tmp / f"img{i}.png")],
                    check=True, capture_output=True,
                )
                subprocess.run(
                    ["ffmpeg", "-y", "-f", "lavfi", "-t", "2", "-i",
                     "sine=frequency=440:sample_rate=48000",
                     str(tmp / f"voice{i}.mp3")],
                    check=True, capture_output=True,
                )
            subprocess.run(
                ["ffmpeg", "-y", "-f", "lavfi", "-t", "10", "-i",
                 "sine=frequency=110:sample_rate=48000", str(tmp / "music.mp3")],
                check=True, capture_output=True,
            )

            board = Storyboard(
                title="Test Ending",
                logline="A tiny test film.",
                character_lock="",
                style_lock="",
                shots=[
                    Shot(visual="a", narration="First line.", camera="zoom_in",
                         image_path=str(tmp / "img0.png"),
                         audio_path=str(tmp / "voice0.mp3")),
                    Shot(visual="b", narration="Second line.", camera="pan_left",
                         image_path=str(tmp / "img1.png"),
                         audio_path=str(tmp / "voice1.mp3")),
                ],
            )
            out = render_video(
                board, tmp / "out.mp4", music_path=tmp / "music.mp3",
                width=640, height=360, fps=24,
            )
            self.assertTrue(out.exists())
            duration = probe_duration(out)
            # title 2.4 + two shots ~2.9 each - two 0.7 crossfades ~= 6.8s
            self.assertGreater(duration, 5.5)
            self.assertLess(duration, 8.5)


if __name__ == "__main__":
    unittest.main()
