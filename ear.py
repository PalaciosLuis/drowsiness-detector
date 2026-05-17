"""ear.py — Eye Aspect Ratio computation.

Pure math module. No I/O, no side effects, no globals beyond the index constants.
Only dependencies: numpy and stdlib.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

# MediaPipe Face Mesh 468-point model — eye landmark indices.
# Order convention (EAR formula):
#   p1 outer corner, p2 upper-outer lid, p3 upper-inner lid,
#   p4 inner corner, p5 lower-inner lid, p6 lower-outer lid.
RIGHT_EYE_IDX: tuple[int, ...] = (33, 160, 158, 133, 153, 144)
LEFT_EYE_IDX: tuple[int, ...] = (362, 385, 387, 263, 373, 380)


def compute_ear(landmarks: np.ndarray, eye_indices: Sequence[int]) -> float:
    """Compute the Eye Aspect Ratio for one eye.

    Parameters
    ----------
    landmarks:
        Array of shape ``(468, 2)`` or ``(468, 3)`` containing landmark
        coordinates in image space (pixels) or normalized form. Only the
        first two dimensions are used.
    eye_indices:
        Ordered 6-element sequence ``[p1, p2, p3, p4, p5, p6]`` indexing
        into ``landmarks`` following the EAR convention.

    Returns
    -------
    float
        Scalar EAR value.

    Raises
    ------
    ValueError
        If ``landmarks`` has fewer than 468 points or less than 2 coords, or
        if ``eye_indices`` does not contain exactly 6 elements.
    """
    if landmarks.ndim != 2 or landmarks.shape[0] < 468 or landmarks.shape[1] < 2:
        raise ValueError(
            f"landmarks must have at least 468 points with 2+ coords, got {landmarks.shape}"
        )
    if len(eye_indices) != 6:
        raise ValueError(
            f"eye_indices must contain exactly 6 elements, got {len(eye_indices)}"
        )

    p1, p2, p3, p4, p5, p6 = (landmarks[i, :2] for i in eye_indices)

    vertical_a = np.linalg.norm(p2 - p6)
    vertical_b = np.linalg.norm(p3 - p5)
    horizontal = np.linalg.norm(p1 - p4)

    # Guard: if the two eye corners coincide (degenerate), return 0.0
    if horizontal == 0.0:
        return 0.0

    return float((vertical_a + vertical_b) / (2.0 * horizontal))


def compute_avg_ear(landmarks: np.ndarray) -> float:
    """Compute the average EAR over both eyes.

    Parameters
    ----------
    landmarks:
        Array of shape ``(468, 2)`` or ``(468, 3)``.

    Returns
    -------
    float
        Average of the right-eye and left-eye EAR values.

    Raises
    ------
    ValueError
        Propagated from ``compute_ear`` if the shape is invalid.
    """
    right = compute_ear(landmarks, RIGHT_EYE_IDX)
    left = compute_ear(landmarks, LEFT_EYE_IDX)
    return (right + left) / 2.0
