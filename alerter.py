"""alerter.py — Multi-channel alert sink with a daemon worker thread.

Channels:
  1. Audio   — pygame.mixer.Sound.play()
  2. Notify  — plyer.notification.notify()
  3. Overlay — cv2 rectangle + text (main thread, draw_overlay())

Threading model (design §2.1):
  - Main thread: trigger(), clear_overlay(), overlay_active(), draw_overlay()
  - Worker thread: sound + notification dispatch + cooldown enforcement

All blocking I/O lives in the worker. Main-thread methods are O(microseconds).
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

# Overlay appearance constants
_OVERLAY_COLOR_BGR = (0, 0, 220)       # red in BGR
_OVERLAY_TEXT_COLOR = (255, 255, 255)  # white
_OVERLAY_FONT_SCALE = 2.0
_OVERLAY_THICKNESS = 3
_OVERLAY_HEIGHT_FRACTION = 0.18        # banner is 18 % of frame height


class Alerter:
    """Multi-channel drowsiness alerter.

    Parameters
    ----------
    alarm_path:
        Path to the WAV file used for the audio alert.
    cooldown_seconds:
        Minimum wall-clock seconds between successive sound+notify dispatches.
        The overlay flag is NOT subject to cooldown — it reflects FSM state.
    audio_available:
        Pre-computed flag from startup probe (``main.py``).
        If ``False``, the sound channel is permanently disabled.
    notify_available:
        Pre-computed flag from startup probe (``main.py``).
        If ``False``, the notify channel is permanently disabled.
    """

    def __init__(
        self,
        alarm_path: str,
        cooldown_seconds: float,
        audio_available: bool,
        notify_available: bool,
    ) -> None:
        self._alarm_path = alarm_path
        self._cooldown_seconds = cooldown_seconds
        self.audio_available = audio_available
        self.notify_available = notify_available

        # Overlay state — guarded by lock for cross-thread visibility.
        self._overlay_active: bool = False
        self._overlay_lock = threading.Lock()

        # Worker synchronization primitives.
        self._alert_event = threading.Event()
        self._stop_event = threading.Event()

        # Worker internal state (written ONLY by the worker thread).
        self._last_alert_ts: float = 0.0

        # Sound object — loaded lazily on first trigger if audio is available.
        self._sound: Optional[object] = None
        if audio_available:
            self._sound = self._load_sound(alarm_path)

        # Worker thread — not yet started; call start().
        self._worker: Optional[threading.Thread] = None
        self._started = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Spawn the daemon worker thread. Idempotent."""
        if self._started:
            return
        self._worker = threading.Thread(
            target=self._worker_loop,
            name="alerter-worker",
            daemon=True,
        )
        self._worker.start()
        self._started = True

    def close(self) -> None:
        """Stop the worker thread and release pygame resources. Idempotent."""
        if not self._started:
            return
        self._stop_event.set()
        self._alert_event.set()  # unblock the worker if it's waiting
        if self._worker is not None:
            self._worker.join(timeout=2.0)
            self._worker = None
        if self.audio_available:
            try:
                import pygame  # noqa: PLC0415
                pygame.mixer.quit()
            except Exception as exc:  # noqa: BLE001
                log.warning("pygame.mixer.quit() failed: %s", exc)
        self._started = False

    # ------------------------------------------------------------------
    # Main-thread interface (must be O(microseconds))
    # ------------------------------------------------------------------

    def trigger(self) -> None:
        """Signal a DROWSY event.

        Sets the overlay flag and wakes the worker thread.
        Non-blocking — safe to call from the capture loop on every DROWSY frame.
        """
        with self._overlay_lock:
            self._overlay_active = True
        self._alert_event.set()

    def overlay_active(self) -> bool:
        """Return True while a DROWSY banner should be rendered."""
        with self._overlay_lock:
            return self._overlay_active

    def clear_overlay(self) -> None:
        """Clear the overlay flag. Called from the main thread when FSM → AWAKE."""
        with self._overlay_lock:
            self._overlay_active = False

    def draw_overlay(self, frame: np.ndarray, active: bool) -> np.ndarray:
        """Render a red banner with 'DROWSY!' text onto the frame.

        Parameters
        ----------
        frame:
            H×W×3 BGR numpy array. Modified IN-PLACE and also returned.
        active:
            If ``False``, returns the frame unmodified (convenience parameter
            so callers don't need an extra ``if`` guard).

        Returns
        -------
        numpy.ndarray
            The same frame object, modified in-place.
        """
        if not active:
            return frame

        import cv2  # noqa: PLC0415

        h, w = frame.shape[:2]
        banner_h = max(int(h * _OVERLAY_HEIGHT_FRACTION), 60)

        # Red rectangle across the top of the frame.
        cv2.rectangle(frame, (0, 0), (w, banner_h), _OVERLAY_COLOR_BGR, thickness=-1)

        # "DROWSY!" label centred in the banner.
        label = "DROWSY!"
        (text_w, text_h), baseline = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            _OVERLAY_FONT_SCALE,
            _OVERLAY_THICKNESS,
        )
        text_x = (w - text_w) // 2
        text_y = (banner_h + text_h) // 2

        cv2.putText(
            frame,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            _OVERLAY_FONT_SCALE,
            _OVERLAY_TEXT_COLOR,
            _OVERLAY_THICKNESS,
            cv2.LINE_AA,
        )
        return frame

    # ------------------------------------------------------------------
    # Worker thread
    # ------------------------------------------------------------------

    def _worker_loop(self) -> None:
        """Daemon worker: waits for alert events, enforces cooldown, dispatches channels."""
        while not self._stop_event.is_set():
            fired = self._alert_event.wait(timeout=0.25)

            if self._stop_event.is_set():
                break

            if not fired:
                continue

            self._alert_event.clear()

            now = time.time()
            if now - self._last_alert_ts < self._cooldown_seconds:
                # Within cooldown window — skip sound + notify, overlay already set.
                continue

            # Dispatch each channel independently.
            if self.audio_available:
                self._play_sound_safely()

            if self.notify_available:
                self._notify_safely()

            self._last_alert_ts = now

    def _play_sound_safely(self) -> None:
        """Play the alarm sound. Failures are logged and do NOT crash the worker."""
        try:
            if self._sound is not None:
                self._sound.play()  # type: ignore[union-attr]
        except Exception as exc:  # noqa: BLE001
            log.warning("Sound playback failed: %s", exc)

    def _notify_safely(self) -> None:
        """Send an OS notification. Failures are logged and do NOT crash the worker."""
        try:
            from plyer import notification  # noqa: PLC0415

            notification.notify(
                title="Drowsiness Alert",
                message="You appear to be drowsy. Please take a break.",
                app_name="Drowsiness Detector",
                timeout=3,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("OS notification failed: %s", exc)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_sound(alarm_path: str) -> Optional[object]:
        """Load and return a pygame.mixer.Sound object, or None on failure."""
        try:
            import pygame  # noqa: PLC0415

            return pygame.mixer.Sound(alarm_path)
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not load alarm sound from %s: %s", alarm_path, exc)
            return None
