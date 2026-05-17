"""tests/test_state.py — Unit tests for state.py (DrowsinessState FSM).

All tests use a fake clock (ts parameter) — no webcam, audio, or mediapipe needed.
"""
from __future__ import annotations

import pytest

from state import DrowsinessState, State

# Default thresholds used in most tests
EAR_THRESH = 0.21
CLOSED_SECONDS = 1.0

OPEN_EAR = 0.35   # clearly above threshold
CLOSED_EAR = 0.10  # clearly below threshold


def make_fsm() -> DrowsinessState:
    """Return a fresh FSM with default thresholds."""
    return DrowsinessState(ear_thresh=EAR_THRESH, closed_seconds=CLOSED_SECONDS)


class TestAwakeTransitions:
    def test_starts_in_awake(self) -> None:
        fsm = make_fsm()
        assert fsm.state is State.AWAKE

    def test_open_eye_stays_awake(self) -> None:
        fsm = make_fsm()
        result = fsm.update(OPEN_EAR, ts=0.0)
        assert fsm.state is State.AWAKE
        assert result is False

    def test_none_in_awake_stays_awake(self) -> None:
        """ear=None in AWAKE → no-signal, stay AWAKE."""
        fsm = make_fsm()
        result = fsm.update(None, ts=0.0)
        assert fsm.state is State.AWAKE
        assert result is False

    def test_closed_eye_transitions_to_closing(self) -> None:
        fsm = make_fsm()
        result = fsm.update(CLOSED_EAR, ts=0.0)
        assert fsm.state is State.CLOSING
        assert result is False  # not DROWSY yet, just entered CLOSING


class TestClosingTransitions:
    def test_eyes_closed_long_enough_triggers_drowsy(self) -> None:
        """Eyes closed >= closed_seconds → DROWSY, returns True exactly once."""
        fsm = make_fsm()
        fsm.update(CLOSED_EAR, ts=0.0)  # AWAKE → CLOSING
        result = fsm.update(CLOSED_EAR, ts=1.0)  # 1.0 s elapsed >= 1.0 → DROWSY
        assert fsm.state is State.DROWSY
        assert result is True

    def test_blink_shorter_than_threshold_stays_awake(self) -> None:
        """A sub-threshold blink does NOT trigger DROWSY."""
        fsm = make_fsm()
        fsm.update(CLOSED_EAR, ts=0.0)   # AWAKE → CLOSING
        fsm.update(CLOSED_EAR, ts=0.3)   # only 0.3 s, stay CLOSING
        result = fsm.update(OPEN_EAR, ts=0.4)  # eyes reopen → AWAKE
        assert fsm.state is State.AWAKE
        assert result is False

    def test_eyes_reopen_in_closing_goes_to_awake(self) -> None:
        """Reopening eyes during CLOSING → immediate AWAKE."""
        fsm = make_fsm()
        fsm.update(CLOSED_EAR, ts=0.0)  # → CLOSING
        result = fsm.update(OPEN_EAR, ts=0.5)  # → AWAKE
        assert fsm.state is State.AWAKE
        assert result is False

    def test_none_in_closing_freezes_timer(self) -> None:
        """ear=None in CLOSING → timer frozen; stays CLOSING; does NOT reset."""
        fsm = make_fsm()
        fsm.update(CLOSED_EAR, ts=0.0)   # → CLOSING (t0=0.0)
        result = fsm.update(None, ts=5.0)  # no face: freeze, stay CLOSING
        assert fsm.state is State.CLOSING
        assert result is False

    def test_none_then_closed_resumes_from_original_t0(self) -> None:
        """After None (freeze) in CLOSING, a sub-threshold frame continues from original t0."""
        fsm = make_fsm()
        fsm.update(CLOSED_EAR, ts=0.0)  # → CLOSING, t0=0.0
        fsm.update(None, ts=0.8)         # freeze timer
        # Now 0.8 s have "happened" but timer is at 0.8 - 0.0 = 0.8 < 1.0, still CLOSING
        result = fsm.update(CLOSED_EAR, ts=0.8)  # elapsed = 0.8 < 1.0 → stay CLOSING
        assert fsm.state is State.CLOSING
        assert result is False

    def test_sustained_drowsy_does_not_re_emit_true(self) -> None:
        """Once DROWSY, repeated update() calls return False (no re-emit from FSM)."""
        fsm = make_fsm()
        fsm.update(CLOSED_EAR, ts=0.0)   # → CLOSING
        fsm.update(CLOSED_EAR, ts=1.0)   # → DROWSY, True
        result1 = fsm.update(CLOSED_EAR, ts=2.0)  # stay DROWSY
        result2 = fsm.update(CLOSED_EAR, ts=5.0)  # stay DROWSY (cooldown is alerter's job)
        assert fsm.state is State.DROWSY
        assert result1 is False
        assert result2 is False


class TestDrowsyTransitions:
    def _enter_drowsy(self) -> DrowsinessState:
        """Helper: return an FSM already in DROWSY state."""
        fsm = make_fsm()
        fsm.update(CLOSED_EAR, ts=0.0)
        fsm.update(CLOSED_EAR, ts=1.0)
        assert fsm.state is State.DROWSY
        return fsm

    def test_eyes_reopen_after_drowsy_goes_to_awake(self) -> None:
        """DROWSY → AWAKE when EAR rises above threshold."""
        fsm = self._enter_drowsy()
        result = fsm.update(OPEN_EAR, ts=2.0)
        assert fsm.state is State.AWAKE
        assert result is False

    def test_none_in_drowsy_stays_drowsy(self) -> None:
        """ear=None while DROWSY → stay DROWSY (face lost while drowsy)."""
        fsm = self._enter_drowsy()
        result = fsm.update(None, ts=2.0)
        assert fsm.state is State.DROWSY
        assert result is False

    def test_full_cycle_awake_closing_drowsy_awake(self) -> None:
        """Complete AWAKE → CLOSING → DROWSY → AWAKE cycle."""
        fsm = make_fsm()

        assert fsm.update(OPEN_EAR, ts=0.0) is False  # AWAKE
        assert fsm.update(CLOSED_EAR, ts=1.0) is False  # → CLOSING
        assert fsm.update(CLOSED_EAR, ts=2.0) is True   # → DROWSY (edge)
        assert fsm.state is State.DROWSY
        assert fsm.update(OPEN_EAR, ts=2.1) is False    # → AWAKE
        assert fsm.state is State.AWAKE

    def test_second_episode_triggers_again(self) -> None:
        """After returning to AWAKE, a new closure episode fires DROWSY again."""
        fsm = make_fsm()
        # First episode
        fsm.update(CLOSED_EAR, ts=0.0)
        fsm.update(CLOSED_EAR, ts=1.0)   # → DROWSY
        fsm.update(OPEN_EAR, ts=1.5)     # → AWAKE

        # Second episode
        fsm.update(CLOSED_EAR, ts=2.0)   # → CLOSING
        result = fsm.update(CLOSED_EAR, ts=3.0)  # → DROWSY again
        assert fsm.state is State.DROWSY
        assert result is True
