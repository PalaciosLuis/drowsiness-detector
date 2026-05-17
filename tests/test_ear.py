"""tests/test_ear.py — Unit tests for ear.py.

No webcam, audio, or mediapipe required.
All landmark arrays are hand-crafted to hit specific EAR values.
"""
from __future__ import annotations

import numpy as np
import pytest

from ear import (
    LEFT_EYE_IDX,
    RIGHT_EYE_IDX,
    compute_avg_ear,
    compute_ear,
)


def _make_landmarks(eye_indices: tuple[int, ...], pts: list[tuple[float, float]]) -> np.ndarray:
    """Build a (468, 2) landmark array with specific coords at eye_indices."""
    lms = np.zeros((468, 2), dtype=np.float32)
    for idx, pt in zip(eye_indices, pts):
        lms[idx] = pt
    return lms


def _open_eye_landmarks(eye_indices: tuple[int, ...]) -> np.ndarray:
    """Return landmarks configured for a wide-open eye (EAR ~0.33).

    Geometry:
      p1=(0,0), p2=(1,2), p3=(2,2), p4=(3,0), p5=(2,-2), p6=(1,-2)
      ||p2-p6|| = ||(0, 4)|| = 4
      ||p3-p5|| = ||(0, 4)|| = 4
      ||p1-p4|| = ||(3, 0)|| = 3
      EAR = (4 + 4) / (2 * 3) = 8/6 ≈ 0.333
    """
    pts = [(0, 0), (1, 2), (2, 2), (3, 0), (2, -2), (1, -2)]
    return _make_landmarks(eye_indices, pts)


def _closed_eye_landmarks(eye_indices: tuple[int, ...]) -> np.ndarray:
    """Return landmarks configured for a nearly-closed eye (EAR ~0.05).

    Geometry:
      p1=(0,0), p2=(1,0.1), p3=(2,0.1), p4=(3,0), p5=(2,-0.1), p6=(1,-0.1)
      ||p2-p6|| = ||(0, 0.2)|| = 0.2
      ||p3-p5|| = ||(0, 0.2)|| = 0.2
      ||p1-p4|| = ||(3, 0)|| = 3
      EAR = (0.2 + 0.2) / (2 * 3) = 0.4/6 ≈ 0.067
    """
    pts = [(0, 0), (1, 0.1), (2, 0.1), (3, 0), (2, -0.1), (1, -0.1)]
    return _make_landmarks(eye_indices, pts)


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------


class TestComputeEar:
    def test_open_eye_ear_above_threshold(self) -> None:
        """EAR > 0.21 for a wide-open eye."""
        lms = _open_eye_landmarks(RIGHT_EYE_IDX)
        ear = compute_ear(lms, RIGHT_EYE_IDX)
        assert ear > 0.21, f"Expected EAR > 0.21 for open eye, got {ear:.4f}"

    def test_closed_eye_ear_below_threshold(self) -> None:
        """EAR < 0.21 for a nearly-closed eye."""
        lms = _closed_eye_landmarks(RIGHT_EYE_IDX)
        ear = compute_ear(lms, RIGHT_EYE_IDX)
        assert ear < 0.21, f"Expected EAR < 0.21 for closed eye, got {ear:.4f}"

    def test_open_eye_exact_value(self) -> None:
        """EAR matches the expected geometric value for the open-eye fixture."""
        lms = _open_eye_landmarks(RIGHT_EYE_IDX)
        ear = compute_ear(lms, RIGHT_EYE_IDX)
        assert abs(ear - (8.0 / 6.0)) < 1e-5

    def test_closed_eye_exact_value(self) -> None:
        """EAR matches the expected geometric value for the closed-eye fixture."""
        lms = _closed_eye_landmarks(RIGHT_EYE_IDX)
        ear = compute_ear(lms, RIGHT_EYE_IDX)
        assert abs(ear - (0.4 / 6.0)) < 1e-5

    def test_accepts_3d_landmarks(self) -> None:
        """compute_ear works on (468, 3) arrays — uses only x and y."""
        lms_2d = _open_eye_landmarks(RIGHT_EYE_IDX)
        lms_3d = np.hstack([lms_2d, np.zeros((468, 1), dtype=np.float32)])
        ear_2d = compute_ear(lms_2d, RIGHT_EYE_IDX)
        ear_3d = compute_ear(lms_3d, RIGHT_EYE_IDX)
        assert abs(ear_2d - ear_3d) < 1e-6

    def test_invalid_shape_raises_value_error(self) -> None:
        """ValueError is raised when landmark array has wrong shape."""
        bad = np.zeros((10, 2), dtype=np.float32)
        with pytest.raises(ValueError):
            compute_ear(bad, RIGHT_EYE_IDX)

    def test_invalid_1d_array_raises_value_error(self) -> None:
        """ValueError is raised for a 1-D array."""
        bad = np.zeros(468, dtype=np.float32)
        with pytest.raises(ValueError):
            compute_ear(bad, RIGHT_EYE_IDX)

    def test_wrong_eye_indices_length_raises_value_error(self) -> None:
        """ValueError is raised when eye_indices does not have 6 elements."""
        lms = np.zeros((468, 2), dtype=np.float32)
        with pytest.raises(ValueError):
            compute_ear(lms, [33, 160, 158])  # only 3 indices


class TestComputeAvgEar:
    def test_avg_of_two_open_eyes(self) -> None:
        """Average EAR of two identical open eyes equals the single-eye EAR."""
        lms = np.zeros((468, 2), dtype=np.float32)
        # Populate both eye regions with the same open-eye geometry
        open_pts = [(0, 0), (1, 2), (2, 2), (3, 0), (2, -2), (1, -2)]
        for indices in (RIGHT_EYE_IDX, LEFT_EYE_IDX):
            for idx, pt in zip(indices, open_pts):
                lms[idx] = pt

        avg = compute_avg_ear(lms)
        single = compute_ear(lms, RIGHT_EYE_IDX)
        assert abs(avg - single) < 1e-6

    def test_avg_open_eye_above_threshold(self) -> None:
        """compute_avg_ear returns > 0.21 when both eyes are open."""
        lms = np.zeros((468, 2), dtype=np.float32)
        open_pts = [(0, 0), (1, 2), (2, 2), (3, 0), (2, -2), (1, -2)]
        for indices in (RIGHT_EYE_IDX, LEFT_EYE_IDX):
            for idx, pt in zip(indices, open_pts):
                lms[idx] = pt
        assert compute_avg_ear(lms) > 0.21

    def test_avg_closed_eye_below_threshold(self) -> None:
        """compute_avg_ear returns < 0.21 when both eyes are closed."""
        lms = np.zeros((468, 2), dtype=np.float32)
        closed_pts = [(0, 0), (1, 0.1), (2, 0.1), (3, 0), (2, -0.1), (1, -0.1)]
        for indices in (RIGHT_EYE_IDX, LEFT_EYE_IDX):
            for idx, pt in zip(indices, closed_pts):
                lms[idx] = pt
        assert compute_avg_ear(lms) < 0.21

    def test_avg_propagates_value_error(self) -> None:
        """compute_avg_ear propagates ValueError on bad shape."""
        bad = np.zeros((5, 2), dtype=np.float32)
        with pytest.raises(ValueError):
            compute_avg_ear(bad)
