# Drowsiness Detector

Real-time driver drowsiness detection using the Eye Aspect Ratio (EAR) algorithm with MediaPipe Face Mesh.

Monitors a webcam feed and triggers multi-channel alerts when sustained eye closure is detected — audio beep, OS desktop notification, and a red visual overlay banner.

## How It Works

1. **Face Mesh** — MediaPipe FaceLandmarker detects 478 facial landmarks per frame.
2. **EAR** — Eye Aspect Ratio is computed for both eyes and averaged. A ratio below the threshold means the eye is closing.
3. **FSM** — A three-state machine (`AWAKE → CLOSING → DROWSY`) tracks sustained closure over wall-clock time.
4. **Alerts** — On DROWSY transition: audio beep (pygame), OS desktop notification (plyer), and a red banner overlay on the video frame.

## Requirements

- Python 3.13+
- Webcam accessible at `/dev/video0` (or specify a different index with `--cam-index`)
- MediaPipe `face_landmarker.task` model file (see Installation)

## Installation

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Download the MediaPipe face landmarker model into `assets/`:

```bash
wget -q -O assets/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

The alarm WAV file is synthesized automatically on first run if it is missing — no manual setup needed.

## Usage

```bash
python main.py
```

Press `q` or `ESC` to quit. The window's close button also triggers a clean shutdown.

### CLI Options

| Flag | Default | Description |
|---|---|---|
| `--ear-thresh FLOAT` | `0.21` | EAR value below which an eye counts as closed |
| `--closed-seconds FLOAT` | `1.0` | Seconds of continuous closure before DROWSY is triggered |
| `--cooldown FLOAT` | `3.0` | Minimum seconds between successive audio/notification alerts |
| `--cam-index INT` | `0` | OpenCV camera device index |

Example — stricter threshold with a longer hold time:

```bash
python main.py --ear-thresh 0.25 --closed-seconds 1.5
```

## Architecture

```
main.py       Entry point, CLI parsing, capture loop, asset synthesis
config.py     Immutable Config dataclass + argparse wiring
detector.py   MediaPipe FaceLandmarker wrapper (Tasks API)
ear.py        Pure EAR computation — no I/O, no side effects
state.py      Drowsiness FSM — clock injected for testability
alerter.py    Multi-channel alerter with daemon worker thread
assets/       face_landmarker.task (download) + alarm.wav (auto-generated)
tests/        Unit tests for EAR math and FSM transitions
```

The alerter uses a dedicated daemon thread for all blocking I/O (sound playback, OS notifications). The main capture loop stays non-blocking and only calls `trigger()` on each DROWSY frame.

## Running Tests

No webcam, audio, or MediaPipe installation required for the test suite.

```bash
pytest tests/
```
