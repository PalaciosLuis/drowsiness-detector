"""state.py — Drowsiness FSM.

Pure logic module. No I/O, no threading, no time.time() calls.
Wall-clock time is passed in as the `ts` parameter so tests can drive the clock.
Only stdlib imports.
"""
from __future__ import annotations

from enum import Enum, auto
from typing import Optional


class State(Enum):
    AWAKE = auto()
    CLOSING = auto()
    DROWSY = auto()


class DrowsinessState:
    """Wall-clock-based finite state machine for drowsiness detection.

    States
    ------
    AWAKE   — eyes open (or no signal); default start state.
    CLOSING — EAR has been below threshold; timer started.
    DROWSY  — eyes closed for >= closed_seconds; alert has fired this episode.

    Transition rules (design §3.3)
    --------------------------------
    AWAKE:
      ear is None  → stay AWAKE (no-signal, no state change)
      ear >= thresh → stay AWAKE
      ear < thresh  → → CLOSING; record t0 = ts

    CLOSING:
      ear is None  → stay CLOSING; freeze timer (do NOT reset t0)
      ear >= thresh → → AWAKE; clear t0
      ear < thresh AND elapsed >= closed_seconds → → DROWSY; return True
      ear < thresh AND elapsed < closed_seconds  → stay CLOSING

    DROWSY:
      ear is None  → stay DROWSY (face lost while drowsy; alerter owns cooldown)
      ear >= thresh → → AWAKE; clear t0
      ear < thresh  → stay DROWSY (no re-emit; cooldown re-fire is alerter's job)
    """

    def __init__(self, ear_thresh: float, closed_seconds: float) -> None:
        self._ear_thresh = ear_thresh
        self._closed_seconds = closed_seconds
        self._state: State = State.AWAKE
        self._t_closed_start: Optional[float] = None
        self._last_elapsed: float = 0.0

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def update(self, ear: Optional[float], ts: float) -> bool:
        """Advance the FSM by one frame.

        Parameters
        ----------
        ear:
            Per-frame averaged EAR value, or ``None`` when no face is detected.
        ts:
            Current wall-clock time in seconds (e.g. ``time.time()``).
            Passed in for testability — the FSM never calls time.time() itself.

        Returns
        -------
        bool
            ``True`` exactly on the frame where the FSM transitions from
            CLOSING → DROWSY (i.e. one True per AWAKE→DROWSY episode).
            ``False`` in all other cases.
        """
        if self._state is State.AWAKE:
            return self._handle_awake(ear, ts)
        elif self._state is State.CLOSING:
            return self._handle_closing(ear, ts)
        else:  # DROWSY
            return self._handle_drowsy(ear)

    @property
    def state(self) -> State:
        """Current FSM state."""
        return self._state

    @property
    def closed_for(self) -> float:
        """Seconds the eyes have been continuously below threshold.

        Returns the elapsed time recorded on the last update() call.
        Zero when not in CLOSING state.
        """
        return self._last_elapsed

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _handle_awake(self, ear: Optional[float], ts: float) -> bool:
        if ear is None or ear >= self._ear_thresh:
            # No-signal or eyes open → stay AWAKE
            return False
        # ear < thresh → start closing timer
        self._t_closed_start = ts
        self._state = State.CLOSING
        self._last_elapsed = 0.0
        return False

    def _handle_closing(self, ear: Optional[float], ts: float) -> bool:
        if ear is None:
            # No face: freeze timer, stay CLOSING
            return False
        if ear >= self._ear_thresh:
            # Eyes re-opened → back to AWAKE
            self._t_closed_start = None
            self._state = State.AWAKE
            self._last_elapsed = 0.0
            return False
        # ear < thresh: check elapsed time
        elapsed = ts - self._t_closed_start  # type: ignore[operator]
        self._last_elapsed = elapsed
        if elapsed >= self._closed_seconds:
            self._state = State.DROWSY
            return True  # DROWSY edge — emit exactly once
        return False

    def _handle_drowsy(self, ear: Optional[float]) -> bool:
        if ear is None or ear < self._ear_thresh:
            # Sustained closure or face lost → stay DROWSY (no re-emit)
            return False
        # Eyes re-opened → back to AWAKE
        self._t_closed_start = None
        self._state = State.AWAKE
        self._last_elapsed = 0.0
        return False
