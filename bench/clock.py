"""The run's one clock anchor, read by load.py and sample.py and taken by run.py.

A wall time and the monotonic time taken together; every wall_ts of every CSV of the run is
wall_anchor + (time.monotonic() - mono_anchor), so a jump of the system clock cannot pull the
client and the samplers apart. run.py takes the anchor once and passes it as --wall-anchor and
--mono-anchor; a program started alone takes its own. time.monotonic() is the same clock in
every process of the machine.
"""

import argparse
import time
from dataclasses import dataclass
from datetime import UTC, datetime


@dataclass(frozen=True)
class Clock:
    wall_anchor: float
    mono_anchor: float

    @classmethod
    def take(cls) -> "Clock":
        return cls(time.time(), time.monotonic())

    def wall(self, t: float) -> float:
        """The wall time of the monotonic time t."""
        return self.wall_anchor + (t - self.mono_anchor)

    def now(self) -> float:
        return self.wall(time.monotonic())

    def utc(self, t: float) -> str:
        return datetime.fromtimestamp(self.wall(t), UTC).isoformat(timespec="microseconds")

    def header(self) -> dict[str, str]:
        """The '# key: value' lines every CSV that uses the anchor starts with."""
        return {
            "wall_anchor_unix": f"{self.wall_anchor:.6f}",
            "wall_anchor_utc": self.utc(self.mono_anchor),
            "monotonic_anchor": f"{self.mono_anchor:.6f}",
        }

    def arguments(self) -> list[str]:
        return ["--wall-anchor", repr(self.wall_anchor), "--mono-anchor", repr(self.mono_anchor)]


def add_anchor_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--wall-anchor", type=float, default=None,
                        help="wall time of the anchor; with --mono-anchor, from run.py")
    parser.add_argument("--mono-anchor", type=float, default=None,
                        help="monotonic time of the anchor; default: take one now")


def clock_from(args: argparse.Namespace) -> Clock:
    """The anchor given on the command line, or a new one when none is given."""
    wall_anchor: float | None = args.wall_anchor
    mono_anchor: float | None = args.mono_anchor
    if wall_anchor is None and mono_anchor is None:
        return Clock.take()
    if wall_anchor is None or mono_anchor is None:
        raise SystemExit("--wall-anchor and --mono-anchor go together")
    return Clock(wall_anchor, mono_anchor)
