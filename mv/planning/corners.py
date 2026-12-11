"""Corner-by-corner breakdown of a lap: where is the time spent, and where is it won?

A lap time is one number; to see *where* a line or a driver gains or loses,
the lap is cut into corners.  Here a "corner" runs from one braking point to
the next:

    braking zone  ->  apex (lowest speed)  ->  acceleration  ->  straight  ->  (next braking point)

The straight belongs to the corner before it on purpose: the speed at which
the car leaves a corner decides how fast it travels down the whole straight
that follows (on a power-limited straight a slower exit costs time all the
way to the next braking point).  So the time of one piece is the full price
of how that corner was driven - which is also exactly the stretch the line
optimiser looks at when it judges a change in one corner
(``raceline._influence_windows``).

Bends taken flat out (no braking) are not corners in this sense; they belong
to the straight they are on.  Pieces are found from the longitudinal
acceleration of the lap, so this works for any car and track, and for the
reference lap as well as for a recorded driver lap given on the same stations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Corner", "split_corners", "corner_table", "format_corner_table"]


@dataclass
class Corner:
    """One piece of a lap, as station indices of the track (``end`` may wrap past the start line)."""
    number: int     # 1, 2, ... in driving order from the start line
    start: int      # station where braking starts
    apex: int       # station of the lowest speed in the piece
    end: int        # station where the NEXT corner's braking starts (not part of this piece)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(first, last+1) of every run of True in a closed (circular) boolean array."""
    m = len(mask)
    if mask.all():
        return [(0, m)]
    shift = int(np.argmin(mask))                 # start the scan on a False so no run is cut by the start line
    rolled = np.roll(mask, -shift)
    edges = np.diff(np.concatenate([[0], rolled.astype(int), [0]]))
    starts, stops = np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]
    return [((a + shift) % m, (b + shift - 1) % m + 1) for a, b in zip(starts, stops)]


def split_corners(speed: np.ndarray, ax: np.ndarray, ds: float, brake_ms2: float = 2.5,
                  min_brake_m: float = 10.0, merge_m: float = 20.0) -> list[Corner]:
    """Cut a closed lap into corners, braking point to braking point.

    ``speed`` (m/s) and ``ax`` (m/s^2, acceleration towards the next station)
    are given at stations ``ds`` metres apart.  A braking zone is a stretch
    of at least ``min_brake_m`` metres decelerating harder than ``brake_ms2``
    (2.5 m/s^2 is about a quarter of a road car's braking: clearly more than
    drag or lifting off).  Two braking zones less than ``merge_m`` apart are one
    (a driver easing off the brake for a moment does not start a new corner).
    A lap without any braking zone is returned as a single corner.
    """
    m = len(speed)
    # braking zones as (first station, number of stations), in driving order
    zones = sorted((a, (b - a) % m or m) for a, b in _runs(ax < -brake_ms2))
    zones = [(a, n) for a, n in zones if n * ds >= min_brake_m]
    merged: list[list[int]] = []
    for a, n in zones:
        if merged and ((a - (merged[-1][0] + merged[-1][1])) % m) * ds < merge_m:
            merged[-1][1] = (a + n - merged[-1][0]) % m or m
        else:
            merged.append([a, n])
    if len(merged) > 1 and ((merged[0][0] - (merged[-1][0] + merged[-1][1])) % m) * ds < merge_m:
        merged[0] = [merged[-1][0], (merged[0][0] + merged[0][1] - merged[-1][0]) % m or m]   # across the start line
        merged.pop()
        merged.sort()
    starts = [a for a, _ in merged] or [0]
    corners = []
    for i, a in enumerate(starts):
        b = starts[(i + 1) % len(starts)]
        span = (b - a) % m or m
        idx = (a + np.arange(span)) % m
        corners.append(Corner(number=i + 1, start=a, apex=int(idx[np.argmin(speed[idx])]), end=b))
    return corners


def _piece_time(time: np.ndarray, lap_time: float, a: int, b: int) -> float:
    """Time from station a to station b on a closed lap (``time`` = arrival time at each station)."""
    t = time[b] - time[a] if b != a else lap_time
    return float(t if t > 0 else t + lap_time)


def corner_table(lap, compare=None, corners: list[Corner] | None = None) -> list[dict]:
    """One row per corner of ``lap`` (a :class:`~mv.planning.reference.ReferenceLap` or anything
    with ``s, speed, ax, time, lap_time`` on the track's stations).

    With ``compare`` (another lap on the SAME track stations, e.g. the
    minimum-curvature line or a driver's lap) each row also says how much
    slower ``compare`` is in that corner (``delta_s`` > 0: ``lap`` is faster).
    The corners are cut from ``lap`` unless given.
    """
    ds = float(lap.s[1] - lap.s[0])
    corners = corners or split_corners(lap.speed, lap.ax, ds)
    rows = []
    for c in corners:
        last = (c.end - 1) % len(lap.speed)
        row = {"corner": c.number, "brake_at_m": round(float(lap.s[c.start]), 1),
               "entry_kmh": round(float(lap.speed[c.start]) * 3.6, 1),
               "apex_at_m": round(float(lap.s[c.apex]), 1), "apex_kmh": round(float(lap.speed[c.apex]) * 3.6, 1),
               "top_kmh": round(float(lap.speed[last]) * 3.6, 1),
               "length_m": round(((c.end - c.start) % len(lap.speed) or len(lap.speed)) * ds, 1),
               "time_s": round(_piece_time(lap.time, lap.lap_time, c.start, c.end), 3)}
        if compare is not None:
            if len(compare.speed) != len(lap.speed):
                raise ValueError("compare must be given on the same track stations as lap")
            other = _piece_time(compare.time, compare.lap_time, c.start, c.end)
            row["compare_time_s"] = round(other, 3)
            row["delta_s"] = round(other - row["time_s"], 3)
            row["compare_apex_kmh"] = round(float(compare.speed[c.apex]) * 3.6, 1)
        rows.append(row)
    return rows


def format_corner_table(rows: list[dict], compare_label: str = "other") -> str:
    """The rows of :func:`corner_table` as a plain-text table."""
    head = f"  {'#':>3}{'brake at':>10}{'entry':>8}{'apex at':>10}{'apex':>7}{'top':>7}{'length':>8}{'time':>9}"
    if rows and "delta_s" in rows[0]:
        head += f"{compare_label + ' at apex':>19}{'gain':>9}"
    lines = [head + "   (m, km/h, s)"]
    for r in rows:
        line = (f"  {r['corner']:>3}{r['brake_at_m']:>10.0f}{r['entry_kmh']:>8.0f}{r['apex_at_m']:>10.0f}"
                f"{r['apex_kmh']:>7.0f}{r['top_kmh']:>7.0f}{r['length_m']:>8.0f}{r['time_s']:>9.3f}")
        if "delta_s" in r:
            line += f"{r['compare_apex_kmh']:>19.0f}{r['delta_s']:>+9.3f}"
        lines.append(line)
    return "\n".join(lines)
