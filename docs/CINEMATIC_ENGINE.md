# AltClimax — Cinematic Ending Engine

Joel's contribution to AltClimax: the video generation part.

The original final video was a slideshow — 3 still images shown one after
another over a single voice track, stretched to 1920×1080. This engine
turns the alternate ending into a short film scene instead:

- **Storyboard, not slideshow** — the text model writes 6–8 shots
  (setup → turning point → emotional peak → resolution), each with its own
  visual, narration line, optional dialogue, and camera move.
- **Real climax context** — the rewrite reads the *final act* of the
  screenplay, not just the first 1,500 characters (the opening).
- **Character + style lock** — one fixed appearance description per
  character and one fixed style phrase are reused word-for-word in every
  image prompt, so the cast and look don't change between shots.
- **Voice and picture in sync** — one narration clip per shot; each shot
  lasts exactly as long as its narration, instead of an equal split.
- **Cinematic render** — slow zoom/pan camera moves, crossfade
  transitions, burned-in subtitles timed to the voice, title card,
  letterbox bars, proper 16:9 centre-crop (never stretched), and
  background music that automatically ducks under the narration.

## Files

| File | What it is |
|---|---|
| `cinematic_engine.py` | Core engine: storyboard prompt/parsing, climax extraction, FFmpeg render. Stdlib only, no keys, no network. |
| `altclimax_integration.py` | Pipeline + Flask route that plug into the existing AltClimax app using its Gemini / DALL·E / TTS calls. |
| `demo/make_cinematic_demo.py` | Renders `demo/alternate_ending_demo.mp4 (demo stills/narration are in the release zip, not committed)` from the demo stills and narration in `demo/assets/`. |
| `tests/test_cinematic_engine.py` | Unit tests + a small real render test. |

## Requirements

- Python 3.10+
- FFmpeg + ffprobe on PATH — https://ffmpeg.org/download.html
- No extra pip packages for the engine itself.

## Try the demo

```bash
python demo/make_cinematic_demo.py
# -> demo/alternate_ending_demo.mp4 (demo stills/narration are in the release zip, not committed)
```

## Plug into AltClimax

AltClimax already has the three API calls. Wrap them as three small
functions and hand them over — the engine never sees an API key:

```python
from altclimax_integration import register_cinematic_route

register_cinematic_route(
    app,
    get_script=get_movie_script,          # existing IMSDb fetch
    text_model=lambda prompt: gemini_reply(prompt),
    image_model=lambda prompt, out: dalle_save(prompt, out),
    tts_model=lambda text, out: google_tts_save(text, out),
    work_dir="static/cinematic",
    music_path="static/music/ambient.mp3",  # optional
)
# Adds POST /generate_cinematic_ending
# Body: {"movie": "...", "prompt": "...", "mood": "hopeful"}
# Returns: {"title", "logline", "video_url", "storyboard"}
```

Or call `generate_cinematic_ending(...)` directly from any route.

## Security note (please read)

The current AltClimax repo has API keys hardcoded in `app.py` and a `.env`
file inside `static/` — a folder Flask serves to anyone. Those keys should
be **revoked and rotated**, keys should be read from environment variables
only, and `.env` should be git-ignored and kept out of `static/`. This
engine follows that rule: no keys in code, ever.

## Tests

```bash
python -m unittest discover tests -v
```
