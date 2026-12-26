# GazeTrail
Draws eye-movement (iris) trace lines onto any face video. Runs locally.

## Setup (Python 3.11 or 3.12)
    python -m venv .venv
    .venv\Scripts\activate        # Mac/Linux: source .venv/bin/activate
    pip install -r requirements.txt

## Use
    python gazetrail.py input.mp4 -o output.mp4 --csv eyes.csv

`--trail` sets line length, `--gain` magnifies movement.

## Limits
- Traces iris movement, not the on-screen point the person is looking at.
- One face. Glasses glare, low light and small faces reduce accuracy.
- Output has no audio.
- Only process videos of people who have consented.

Uses MediaPipe Face Landmarker.
