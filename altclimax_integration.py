"""Plug the cinematic ending engine into the existing AltClimax Flask app.

AltClimax already has working calls for Gemini (text), DALL-E (images) and
Google TTS (voice). This file does not replace them and contains no API
keys. It only asks the host app to hand over three small callables:

    text_model(prompt: str) -> str
        Send a prompt to Gemini, return the reply text.

    image_model(prompt: str, out_path: str) -> str
        Generate one image for the prompt, save it to out_path,
        return out_path.

    tts_model(text: str, out_path: str) -> str
        Speak the text, save the audio to out_path, return out_path.

Then one call runs the whole pipeline:

    result = generate_cinematic_ending(
        movie="Titanic",
        user_idea="The ship turns in time and everyone reaches harbour.",
        mood="hopeful",
        script_text=full_script_from_imsdb,
        text_model=..., image_model=..., tts_model=...,
        work_dir="static/cinematic",
    )
    # result["video_path"], result["storyboard"], result["title"], ...

Security note for the host app: read API keys from environment variables
only. Never hardcode keys in source, and never keep a .env file inside the
static/ folder -- Flask serves that folder to anyone who asks.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Callable

from cinematic_engine import (
    Storyboard,
    build_storyboard_prompt,
    extract_climax_context,
    image_prompt_for_shot,
    parse_storyboard,
    render_video,
)

TextModel = Callable[[str], str]
ImageModel = Callable[[str, str], str]
TtsModel = Callable[[str, str], str]
ProgressFn = Callable[[str, int, int], None]


def generate_cinematic_ending(
    movie: str,
    user_idea: str,
    script_text: str,
    text_model: TextModel,
    image_model: ImageModel,
    tts_model: TtsModel,
    mood: str = "hopeful",
    num_shots: int = 7,
    work_dir: str | Path = "static/cinematic",
    music_path: str | Path | None = None,
    progress: ProgressFn | None = None,
) -> dict:
    """Run storyboard -> images -> narration -> cinematic MP4.

    Returns a dict with the video path plus the storyboard, so the UI can
    show the title, logline and per-shot text next to the player.
    Raises ValueError/RuntimeError with a plain message on failure; the
    caller decides how to show it.
    """
    def report(stage: str, done: int, total: int) -> None:
        if progress:
            progress(stage, done, total)

    work = Path(work_dir)
    stamp = hashlib.md5(
        f"{movie}|{user_idea}|{mood}|{time.time()}".encode()
    ).hexdigest()[:10]
    job_dir = work / stamp
    job_dir.mkdir(parents=True, exist_ok=True)

    # 1. Storyboard from the real climax of the script.
    report("storyboard", 0, 1)
    climax = extract_climax_context(script_text)
    prompt = build_storyboard_prompt(movie, user_idea, climax, mood, num_shots)
    board: Storyboard = parse_storyboard(text_model(prompt))
    report("storyboard", 1, 1)

    # 2. One image per shot, character + style locked across shots.
    for i, shot in enumerate(board.shots):
        report("images", i, len(board.shots))
        out = job_dir / f"shot_{i:02d}.png"
        shot.image_path = image_model(image_prompt_for_shot(shot, board), str(out))
    report("images", len(board.shots), len(board.shots))

    # 3. One narration clip per shot, so voice and picture stay in sync.
    for i, shot in enumerate(board.shots):
        report("voice", i, len(board.shots))
        spoken = shot.narration
        if shot.dialogue:
            spoken = f"{spoken} {shot.dialogue}"
        out = job_dir / f"shot_{i:02d}.mp3"
        shot.audio_path = tts_model(spoken, str(out))
    report("voice", len(board.shots), len(board.shots))

    # 4. Cinematic render.
    report("render", 0, 1)
    video_path = job_dir / "alternate_ending.mp4"
    render_video(board, video_path, music_path=music_path)
    report("render", 1, 1)

    (job_dir / "storyboard.json").write_text(
        json.dumps(board.to_dict(), indent=2), encoding="utf-8"
    )

    return {
        "status": "success",
        "title": board.title,
        "logline": board.logline,
        "video_path": str(video_path),
        "storyboard": board.to_dict(),
    }


def register_cinematic_route(app, *, get_script, text_model, image_model,
                             tts_model, work_dir="static/cinematic",
                             music_path=None):
    """Add POST /generate_cinematic_ending to an existing Flask app.

    get_script(movie: str) -> str | None supplies the full screenplay
    (AltClimax already has this: its IMSDb fetch). Request JSON:
    {"movie": "...", "prompt": "...", "mood": "hopeful"}.
    Response JSON matches generate_cinematic_ending(), with video_path
    rewritten as a /static/... URL when work_dir lives under static/.
    """
    from flask import jsonify, request

    @app.route("/generate_cinematic_ending", methods=["POST"])
    def generate_cinematic_ending_route():
        data = request.get_json(silent=True) or {}
        movie = str(data.get("movie", "")).strip()
        idea = str(data.get("prompt", "")).strip()
        mood = str(data.get("mood", "hopeful")).strip() or "hopeful"
        if not movie or not idea:
            return jsonify({"error": "Movie and prompt are required"}), 400

        script = get_script(movie)
        if not script:
            return jsonify({"error": "Failed to fetch script"}), 404

        try:
            result = generate_cinematic_ending(
                movie=movie, user_idea=idea, mood=mood, script_text=script,
                text_model=text_model, image_model=image_model,
                tts_model=tts_model, work_dir=work_dir, music_path=music_path,
            )
        except (ValueError, RuntimeError) as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

        video_path = result.pop("video_path")
        rel = os.path.relpath(video_path).replace(os.sep, "/")
        result["video_url"] = "/" + rel if rel.startswith("static/") else rel
        return jsonify(result)

    return app
