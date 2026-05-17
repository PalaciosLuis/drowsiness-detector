"""main.py — Entry point for the drowsiness detector.

Responsibilities (design §1.6):
  1. Parse CLI → Config
  2. Probe audio (pygame.mixer.init)
  3. Probe notifier (plyer.notification.notify)
  4. Ensure assets/alarm.wav exists; synthesize if missing
  5. Open cv2.VideoCapture; validate; fail loud if unavailable
  6. Construct Detector, DrowsinessState, Alerter; start alerter
  7. Run the capture loop (design §7)
  8. Cleanup on exit (KeyboardInterrupt or key press)

Hard rule: NO business logic here. All logic lives in the modules.
"""
from __future__ import annotations

import logging
import math
import struct
import sys
import time
import wave
from pathlib import Path

import cv2

from alerter import Alerter
from config import parse_args
from detector import Detector
from ear import compute_avg_ear
from state import DrowsinessState, State

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# EAR readout appearance
_EAR_FONT = cv2.FONT_HERSHEY_SIMPLEX
_EAR_FONT_SCALE = 0.55
_EAR_THICKNESS = 1
_EAR_COLOR_BGR = (0, 230, 0)  # green
_EAR_POS = (10, 25)           # top-left, (x, y)

# Exit keys
_EXIT_KEYS = {ord("q"), ord("Q"), 27}  # 27 = ESC


# ---------------------------------------------------------------------------
# Asset synthesis (design §8, ADR-006)
# ---------------------------------------------------------------------------

def _synthesize_alarm_wav(path: str, freq: float = 880.0, duration: float = 1.0) -> None:
    """Generate a mono 16-bit 44100 Hz sine-wave WAV at *path* using stdlib only."""
    sample_rate = 44100
    amplitude = 28000
    n_samples = int(sample_rate * duration)
    samples = [
        int(amplitude * math.sin(2.0 * math.pi * freq * i / sample_rate))
        for i in range(n_samples)
    ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{n_samples}h", *samples))
    log.info("Synthesized alarm WAV → %s", path)


def _ensure_alarm_wav(alarm_path: str) -> None:
    """Create alarm.wav from scratch if it is missing."""
    if not Path(alarm_path).exists():
        log.warning("Alarm file not found at '%s'. Synthesizing a fallback beep.", alarm_path)
        _synthesize_alarm_wav(alarm_path)


# ---------------------------------------------------------------------------
# Capability probes (design §5)
# ---------------------------------------------------------------------------

def _probe_audio(alarm_path: str) -> bool:
    """Try pygame.mixer.init() + load the sound file. Return capability flag."""
    try:
        import pygame  # noqa: PLC0415
        pygame.mixer.init()
        _ = pygame.mixer.Sound(alarm_path)
        return True
    except Exception as exc:  # noqa: BLE001
        log.warning("Audio disabled: %s", exc)
        return False


def _probe_notifier() -> bool:
    """Try a silent plyer notification. Return capability flag."""
    try:
        from plyer import notification  # noqa: PLC0415
        notification.notify(
            app_name="Drowsiness Detector",
            title="Drowsiness Detector",
            message="ready",
            timeout=1,
        )
        return True
    except Exception as exc:  # noqa: BLE001
        log.warning("Notifications disabled: %s", exc)
        return False


# ---------------------------------------------------------------------------
# Camera probe (design §5.5)
# ---------------------------------------------------------------------------

def _open_camera(cam_index: int) -> cv2.VideoCapture:
    """Open the camera and validate by reading one frame. Exit non-zero on failure."""
    cap = cv2.VideoCapture(cam_index)
    ret, _ = cap.read()
    if not ret:
        cap.release()
        print(
            f"ERROR: Cannot open camera at index {cam_index}. "
            f"Try a different index with --cam-index.",
            file=sys.stderr,
        )
        sys.exit(1)
    return cap


# ---------------------------------------------------------------------------
# Capture loop (design §7)
# ---------------------------------------------------------------------------

def _run_loop(
    cap: cv2.VideoCapture,
    detector: Detector,
    fsm: DrowsinessState,
    alerter: Alerter,
    window_title: str,
) -> None:
    """Main capture + inference + display loop.

    Exits cleanly on 'q', ESC, or window close.
    """
    last_signal_ts: float = 0.0

    while True:
        # Step 1: Read frame
        ret, frame = cap.read()
        if not ret:
            log.warning("Failed to read frame — skipping.")
            continue

        now = time.time()

        # Step 2: Landmark detection
        lms = detector.process(frame)

        # Step 3: EAR computation
        ear: float | None = compute_avg_ear(lms) if lms is not None else None

        # Step 4: FSM update
        fired = fsm.update(ear, now)

        # Step 5-8: Alert routing (design §7 steps 6-8)
        if fired:
            # AWAKE → DROWSY edge: trigger immediately
            alerter.trigger()
            last_signal_ts = now

        if fsm.state is State.AWAKE:
            alerter.clear_overlay()
        elif fsm.state is State.DROWSY:
            # Sustained closure: re-signal alerter each frame;
            # alerter enforces cooldown internally (design §7 step 8).
            if now - last_signal_ts >= alerter._cooldown_seconds:
                alerter.trigger()
                last_signal_ts = now

        # Step 9: Draw overlay (red banner when drowsy)
        alerter.draw_overlay(frame, alerter.overlay_active())

        # Step 10: EAR readout (top-left, small green font)
        ear_text = f"EAR {ear:.3f}" if ear is not None else "EAR --"
        cv2.putText(
            frame,
            ear_text,
            _EAR_POS,
            _EAR_FONT,
            _EAR_FONT_SCALE,
            _EAR_COLOR_BGR,
            _EAR_THICKNESS,
            cv2.LINE_AA,
        )

        # Step 11: Display
        cv2.imshow(window_title, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in _EXIT_KEYS:
            log.info("Exit key pressed — shutting down.")
            break

        # Handle window close button via property check
        if cv2.getWindowProperty(window_title, cv2.WND_PROP_VISIBLE) < 1:
            log.info("Window closed — shutting down.")
            break


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    # 1. Parse CLI → Config
    cfg = parse_args()
    log.info(
        "Config: ear_thresh=%.2f  closed_seconds=%.1f  cooldown=%.1f  cam=%d",
        cfg.ear_thresh,
        cfg.closed_seconds,
        cfg.cooldown_seconds,
        cfg.cam_index,
    )

    # 2. Ensure alarm asset exists before probing audio
    _ensure_alarm_wav(cfg.alarm_path)

    # 3. Probe audio
    audio_available = _probe_audio(cfg.alarm_path)

    # 4. Probe notifier
    notify_available = _probe_notifier()

    # 5. Open camera (exits non-zero if unavailable)
    cap = _open_camera(cfg.cam_index)

    # 6. Construct components
    detector = Detector()
    fsm = DrowsinessState(
        ear_thresh=cfg.ear_thresh,
        closed_seconds=cfg.closed_seconds,
    )
    alerter = Alerter(
        alarm_path=cfg.alarm_path,
        cooldown_seconds=cfg.cooldown_seconds,
        audio_available=audio_available,
        notify_available=notify_available,
    )
    alerter.start()

    log.info("Drowsiness Detector running. Press 'q' or ESC to quit.")

    try:
        _run_loop(cap, detector, fsm, alerter, cfg.window_title)
    except KeyboardInterrupt:
        log.info("KeyboardInterrupt received — shutting down.")
    finally:
        # 7. Cleanup — guaranteed even if an exception escapes
        detector.close()
        alerter.close()
        cap.release()
        cv2.destroyAllWindows()
        log.info("Shutdown complete.")


if __name__ == "__main__":
    main()
