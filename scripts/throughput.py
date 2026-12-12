"""Throughput model: how many racks a day, from the step durations in a commissioning record. SIMULATED.

    python -m scripts.throughput                                  # sensitivity table from demo/clean
    python -m scripts.throughput demo/clean/rack_commissioning_record.json --racks 4 --channels 1 2 4

The rig in the sim runs one port at a time. This script asks what happens with more fluid channels: one
operator (an arm or a technician) couples a port, the channel runs the dry check, the fluid steps and the drain
on its own, and the operator comes back to uncouple. The operator is needed only to couple and uncouple; a channel
is held from the start of coupling to the end of uncoupling. Moving to the next rack costs `move_s` of operator
time (a mobile base, a cart, or one arm per rack; the sim has none of these, so it is a parameter).

The same scheduler runs for a robot and for a technician. The difference is only in the parameters you give
each: time to couple, hours worked a day. Two models: the simple one counts all work and dwell inside the
working hours; the shift-aware one (`schedule`) lets the operator act only in shift and lets dwell either carry
on off shift (unattended holds allowed) or stop (not allowed). Which applies on a real site is an open question. Nothing here is measured; every input comes from the uncalibrated
sim or from the command line.
"""
from __future__ import annotations

import argparse
import heapq
import json
from dataclasses import dataclass
from pathlib import Path

FLUID = ("fill", "flush", "purge", "pressure_hold", "leak_check")


@dataclass(frozen=True)
class PortTimes:
    couple_s: float      # operator busy: arm motion to couple
    dwell_s: float       # channel busy, operator free: dry check, fluid steps, drain
    uncouple_s: float    # operator busy: arm motion to uncouple

    @property
    def total_s(self) -> float:
        return self.couple_s + self.dwell_s + self.uncouple_s


def port_times(rec: dict) -> list[PortTimes]:
    """Per port, from a record's steps (only ports that ran)."""
    out = []
    for p in rec["ports"]:
        if not p.get("steps"):
            continue
        c = d = u = 0.0
        for s in p["steps"]:
            m = s["measured"]
            dur, arm = float(m.get("duration_s", 0)), float(m.get("arm_motion_s", 0))
            if s["step"] == "connect":
                c += arm
                d += dur - arm
            elif s["step"] == "record":
                u += arm
                d += dur - arm
            elif s["step"] in FLUID:
                d += dur
        out.append(PortTimes(c, d, u))
    return out


def scale(ports: list[PortTimes], arm_x: float = 1.0, dwell_x: float = 1.0) -> list[PortTimes]:
    return [PortTimes(p.couple_s * arm_x, p.dwell_s * dwell_x, p.uncouple_s * arm_x) for p in ports]


def makespan(ports: list[PortTimes], racks: int = 1, channels: int = 1, move_s: float = 0.0) -> float:
    """Seconds of working time for `racks` identical racks, served one after another.

    Within a rack: uncoupling a finished port comes first (it frees a channel); otherwise couple the next port if
    a channel is free; otherwise wait. The operator and its channels finish a rack before moving to the next one,
    so more channels than ports per rack buy nothing."""
    t = 0.0                     # operator clock
    free = channels
    done: list[tuple[float, int, PortTimes]] = []   # (dwell ends, seq, port) waiting for uncouple
    nxt = 0
    while nxt < len(ports) or done:
        if done and (done[0][0] <= t or free == 0 or nxt >= len(ports)):
            ready, _s, p = heapq.heappop(done)
            t = max(t, ready) + p.uncouple_s
            free += 1
            continue
        p = ports[nxt]
        t += p.couple_s
        free -= 1
        heapq.heappush(done, (t + p.dwell_s, nxt, p))
        nxt += 1
    return racks * t + max(0, racks - 1) * move_s


DAY_S = 86400.0


def _in_shift(t: float, d: float, shift_h: float) -> float:
    """Advance clock time `t` by `d` seconds of work that happens only inside a daily shift starting at 00:00."""
    sh = shift_h * 3600
    if sh >= DAY_S:
        return t + d
    while d > 1e-9:
        k, r = divmod(t, DAY_S)
        if r >= sh - 1e-9:
            t = (k + 1) * DAY_S
            continue
        step = min(d, sh - r)
        t += step
        d -= step
    return t


def schedule(ports: list[PortTimes], racks: int = 1, channels: int = 1, move_s: float = 0.0,
             shift_h: float = 24.0, dwell_off_shift: bool = True) -> float:
    """Clock seconds for `racks` racks when the operator works only `shift_h` hours a day.

    Same policy as `makespan`. If `dwell_off_shift`, a channel keeps filling, holding and draining outside the
    shift (it needs nobody there); otherwise dwell also counts only inside the shift. With shift_h = 24 this
    equals `makespan`."""
    t = 0.0
    for r in range(racks):
        if r:
            t = _in_shift(t, move_s, shift_h)
        free, done, nxt = channels, [], 0
        while nxt < len(ports) or done:
            if done and (done[0][0] <= t or free == 0 or nxt >= len(ports)):
                ready, _s, p = heapq.heappop(done)
                t = _in_shift(max(t, ready), p.uncouple_s, shift_h)
                free += 1
                continue
            p = ports[nxt]
            t = _in_shift(t, p.couple_s, shift_h)
            free -= 1
            end = t + p.dwell_s if dwell_off_shift else _in_shift(t, p.dwell_s, shift_h)
            heapq.heappush(done, (end, nxt, p))
            nxt += 1
    return t


def racks_per_day(ports: list[PortTimes], hours: float, channels: int, move_s: float, racks: int = 10,
                  dwell_off_shift: bool | None = None) -> float:
    """Racks per calendar day over `racks` racks.

    dwell_off_shift=None: the simple model, everything (dwell too) only inside the working hours.
    True/False: the shift-aware schedule, operator only in shift, dwell running off shift or not."""
    if dwell_off_shift is None:
        return racks * hours * 3600 / makespan(ports, racks, channels, move_s)
    t = schedule(ports, racks, channels, move_s, hours, dwell_off_shift)
    while t < 20 * DAY_S:                  # run long enough that the last part-day does not flatter the rate
        racks *= 2
        t = schedule(ports, racks, channels, move_s, hours, dwell_off_shift)
    return racks * DAY_S / t


def table(ports: list[PortTimes], channels: list[int], dwell_xs: list[float], who: dict[str, dict],
          move_s: float, dwell_off_shift: bool | None = None) -> str:
    lines = ["| Operator | Hours/day | Couple time x | Dwell x | " + " | ".join(f"{c} ch" for c in channels) + " |",
             "|---|---|---|---|" + "---|" * len(channels)]
    for name, w in who.items():
        for dx in dwell_xs:
            ps = scale(ports, w["arm_x"], dx)
            row = [f"{racks_per_day(ps, w['hours'], c, move_s, dwell_off_shift=dwell_off_shift):.2f}"
                   for c in channels]
            lines.append(f"| {name} | {w['hours']:g} | {w['arm_x']:g} | {dx:g} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("record", nargs="?", default="demo/clean/rack_commissioning_record.json")
    ap.add_argument("--channels", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--dwell-x", type=float, nargs="+", default=[1, 10, 30],
                    help="multiply the sim's fluid dwell (desktop loop) toward a real rack loop")
    ap.add_argument("--move-s", type=float, default=600, help="operator time to move to the next rack")
    ap.add_argument("--robot-hours", type=float, default=20)
    ap.add_argument("--robot-arm-x", type=float, default=1.0)
    ap.add_argument("--human-hours", type=float, default=7.5)
    ap.add_argument("--human-arm-x", type=float, default=1.0)
    a = ap.parse_args()
    ports = port_times(json.loads(Path(a.record).read_text()))
    one = sum(p.total_s for p in ports)
    arm = sum(p.couple_s + p.uncouple_s for p in ports)
    print(f"SIMULATED. {len(ports)} ports from {a.record}: {one / 60:.1f} min serial, of which operator "
          f"{arm / 60:.1f} min. Move between racks {a.move_s:g} s.\n")
    who = {"robot": {"hours": a.robot_hours, "arm_x": a.robot_arm_x},
           "technician": {"hours": a.human_hours, "arm_x": a.human_arm_x}}
    for title, mode in [("Simple model: all work and all dwell inside the working hours", None),
                        ("Shift-aware: operator in shift only, dwell carries on off shift (unattended holds allowed)",
                         True),
                        ("Shift-aware: operator in shift only, dwell stops off shift (no unattended holds)", False)]:
        print(f"Racks per day. {title}:\n")
        print(table(ports, a.channels, a.dwell_x, who, a.move_s, mode) + "\n")


if __name__ == "__main__":
    main()
