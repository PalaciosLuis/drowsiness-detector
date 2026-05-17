"""config.py — Immutable configuration and CLI argument parsing.

No I/O, no logging. Pure construction only.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    """Immutable configuration for the drowsiness detector.

    All tunables originate here; no other module hardcodes defaults.
    """

    ear_thresh: float = 0.21
    closed_seconds: float = 1.0
    cooldown_seconds: float = 3.0
    cam_index: int = 0
    alarm_path: str = "assets/alarm.wav"
    window_title: str = "Drowsiness Detector"


def build_arg_parser() -> argparse.ArgumentParser:
    """Return a pre-populated ArgumentParser.

    Defaults are read from Config() so there is a single source of truth.
    """
    defaults = Config()
    parser = argparse.ArgumentParser(
        prog="drowsiness-detector",
        description="Real-time drowsiness detection using EAR and MediaPipe Face Mesh.",
    )
    parser.add_argument(
        "--ear-thresh",
        type=float,
        default=defaults.ear_thresh,
        metavar="FLOAT",
        help=f"EAR threshold below which the eye counts as closed (default: {defaults.ear_thresh})",
    )
    parser.add_argument(
        "--closed-seconds",
        type=float,
        default=defaults.closed_seconds,
        metavar="FLOAT",
        help=(
            f"Continuous seconds eyes must be closed to trigger DROWSY "
            f"(default: {defaults.closed_seconds})"
        ),
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=defaults.cooldown_seconds,
        metavar="FLOAT",
        help=f"Minimum seconds between repeated alerts (default: {defaults.cooldown_seconds})",
    )
    parser.add_argument(
        "--cam-index",
        type=int,
        default=defaults.cam_index,
        metavar="INT",
        help=f"OpenCV camera device index (default: {defaults.cam_index})",
    )
    return parser


def config_from_args(ns: argparse.Namespace) -> Config:
    """Map a parsed Namespace to a Config instance."""
    return Config(
        ear_thresh=ns.ear_thresh,
        closed_seconds=ns.closed_seconds,
        cooldown_seconds=ns.cooldown,
        cam_index=ns.cam_index,
    )


def parse_args() -> Config:
    """Parse sys.argv and return a Config.

    Convenience wrapper used by main.py.
    """
    parser = build_arg_parser()
    ns = parser.parse_args()
    return config_from_args(ns)
