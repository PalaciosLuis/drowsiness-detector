"""detector.py — MediaPipe FaceLandmarker wrapper (Tasks API).

Owns all MediaPipe interaction. Returns landmark pixel coords or None.
Context-manager friendly for guaranteed teardown.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

_DEFAULT_MODEL = Path(__file__).parent / "assets" / "face_landmarker.task"


class Detector:
    """Thin wrapper around mediapipe.tasks.python.vision.FaceLandmarker.

    Uses the Tasks API (mediapipe 0.10.x+). Requires the face_landmarker.task
    model file in assets/ (downloaded separately).

    Usage
    -----
    ::

        with Detector() as det:
            lms = det.process(frame_bgr)  # (478, 2) float32 or None

    Or manually::

        det = Detector()
        lms = det.process(frame_bgr)
        det.close()
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        # Import here so that the module can be imported without mediapipe for
        # testing purposes, as long as process() is not called.
        import mediapipe as mp  # noqa: PLC0415
        from mediapipe.tasks.python import vision  # noqa: PLC0415
        from mediapipe.tasks.python.core import base_options as bo  # noqa: PLC0415

        resolved = model_path or os.environ.get("FACE_LANDMARKER_MODEL") or str(_DEFAULT_MODEL)

        options = vision.FaceLandmarkerOptions(
            base_options=bo.BaseOptions(model_asset_path=resolved),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._mp = mp
        self._closed = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Detect face landmarks in a single BGR frame.

        Parameters
        ----------
        frame_bgr:
            H×W×3 uint8 numpy array in BGR color order (as returned by
            ``cv2.VideoCapture.read``). The input frame is NOT mutated.

        Returns
        -------
        numpy.ndarray or None
            ``(N, 2)`` float32 array of landmark coordinates in **pixel**
            space (x, y) for the first detected face, or ``None`` when no
            face is found. N=478 with iris landmarks.
        """
        if self._closed:
            raise RuntimeError("Detector has been closed; cannot call process().")

        frame_rgb = frame_bgr[:, :, ::-1].copy()
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=frame_rgb,
        )

        result = self._landmarker.detect(mp_image)

        if not result.face_landmarks:
            return None

        h, w = frame_bgr.shape[:2]
        coords = np.array(
            [(lm.x * w, lm.y * h) for lm in result.face_landmarks[0]],
            dtype=np.float32,
        )

        return coords

    def close(self) -> None:
        """Release the FaceLandmarker resource. Idempotent."""
        if not self._closed:
            try:
                self._landmarker.close()
            except Exception as exc:  # noqa: BLE001
                log.warning("Error closing FaceLandmarker: %s", exc)
            finally:
                self._closed = True

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> "Detector":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
