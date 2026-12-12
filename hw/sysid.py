"""System identification for the SO-ARM 101 joints: step responses, fitted gain, delay and backlash.

Runs on the simulation today and on the real arm later, through the same two methods (read, write).

    python -m hw.sysid                                   # on the sim (servo model from sim/so101_rack.py), fits
    python -m hw.sysid --arm COM5                        # real arm: DRY RUN, prints the schedule, sends nothing
    python -m hw.sysid --arm COM5 --live                 # real arm, powered. E-stop in hand, coupling off

Test per joint, the other joints held at the start pose: at each amplitude A (default 1, 2 and 4 deg, under LeRobot's
5 deg max_relative_target so no step is split), step 0 -> +A -> 0 -> -A -> 0, holding each level for HOLD_S, logged at
50 Hz. From the log:
- delay and time constant: a first order plus dead time fit to every step. It also absorbs the servo's own rise, so
  read it as apparent delay. When the servo settles faster than one 20 ms sample (as the sim servo does), the delay
  only resolves to about one sample; on the sim, adding 30 ms of bus latency moves the fit by 20 to 30 ms. Log faster
  if the real arm needs a finer figure,
- backlash: arriving at 0 from above and from below settles on two different readings; the gap is the play,
- static gain: (reading at +A minus reading at -A + backlash) / 2A.

What it measures, plainly: the gap between commanded and read joint position. The STS3215 reads a magnetic encoder
on its output shaft [ASSUMPTION, check the datasheet and the arm], so play inside the servo shows up in the readings.
Play outside the encoder (a loose horn, a flexing printed link) does not; that needs an outside reference such as a
dial gauge or the wrist camera on a fixed marker. Nothing here has run on hardware.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
RATE_HZ = 50
HOLD_S = 1.5
AMPS_DEG = (1.0, 2.0, 4.0)
MAX_AMP_DEG = 5.0


# ---- the two backends ------------------------------------------------------------------------------------
class SimJoints:
    """The SO-101 sim. read() is the sim's joint reading; encoder="output" (the default here) reads the link side,
    as an encoder on the servo's output shaft would. With encoder="motor" the play is invisible and the fit says 0."""
    live = True

    def __init__(self, encoder: str = "output", **servo):
        from sim.so101_rack import CONTROL_DT, So101RackSim
        self.s = So101RackSim(encoder=encoder, **servo)
        self.ticks = int(round(1 / RATE_HZ / CONTROL_DT))
        self.sub = int(round(CONTROL_DT / self.s.model.opt.timestep))
        self.q = self.s.q_cmd.copy()

    def read(self) -> np.ndarray:
        return self.s.joint_reading()

    def write(self, q: np.ndarray) -> None:
        self.q = np.asarray(q, float)

    def wait(self) -> None:                       # one 50 Hz period of simulated time, command sent every tick
        for _ in range(self.ticks):
            self.s.command(self.q)
            self.s.step(self.sub)


class ArmJoints:
    """The real arm through LeRobot (hw/so101.py). dry_run=True never sends a command."""

    def __init__(self, robot=None, dry_run: bool = True):
        from . import so101 as H
        self.H, self.robot, self.dry_run = H, robot, dry_run
        self.live = robot is not None and not dry_run
        self.q = H.robot_to_rad(robot.get_observation()) if robot is not None else np.zeros(5)
        self._next = time.monotonic()

    def read(self) -> np.ndarray:
        if self.robot is not None:
            self.q_read = self.H.robot_to_rad(self.robot.get_observation())
            return self.q_read
        return self.q.copy()

    def write(self, q: np.ndarray) -> None:
        self.q = np.asarray(q, float)
        if self.live:
            self.robot.send_action({**self.H.rad_to_robot(self.q), "gripper.pos": 0.0})

    def wait(self) -> None:
        if not self.live:
            return
        self._next += 1 / RATE_HZ
        time.sleep(max(0.0, self._next - time.monotonic()))


# ---- experiment ------------------------------------------------------------------------------------------
def schedule(amps_deg=AMPS_DEG) -> list[tuple[float, float]]:
    """(offset in deg, seconds) for one joint: 0 -> +A -> 0 -> -A -> 0 per amplitude."""
    if max(amps_deg) > MAX_AMP_DEG:
        raise ValueError(f"steps above {MAX_AMP_DEG} deg would be split by max_relative_target")
    out = [(0.0, HOLD_S)]
    for a in amps_deg:
        out += [(a, HOLD_S), (0.0, HOLD_S), (-a, HOLD_S), (0.0, HOLD_S)]
    return out


def run_joint(io, j: int, q0: np.ndarray, amps_deg=AMPS_DEG) -> dict:
    t, cmd, meas = [], [], []
    k = 0
    io.write(q0)
    for off, secs in schedule(amps_deg):
        q = q0.copy()
        q[j] += np.radians(off)
        for _ in range(int(round(secs * RATE_HZ))):
            io.write(q)                       # write, then the period passes, then read: as a 50 Hz host loop would
            io.wait()
            k += 1
            t.append(k / RATE_HZ)
            cmd.append(float(q[j]))
            meas.append(float(io.read()[j]))
    return {"joint": JOINTS[j], "rate_hz": RATE_HZ, "amps_deg": list(amps_deg), "t": t, "cmd": cmd, "meas": meas}


# ---- fitting ---------------------------------------------------------------------------------------------
def _fopdt(t, theta, tau):
    x = np.clip(t - theta, 0, None)
    return 1 - np.exp(-x / tau)


def fit_step(t: np.ndarray, y: np.ndarray, y0: float, du: float) -> dict:
    """First order plus dead time on one step: y = y0 + K du (1 - exp(-(t - theta) / tau)) after theta."""
    best = None
    for theta in np.arange(0.0, 0.12, 0.001):
        for tau in np.geomspace(0.001, 0.5, 60):
            b = _fopdt(t, theta, tau) * du
            K = float(b @ (y - y0) / (b @ b)) if b @ b > 0 else 0.0
            err = float(np.sum((y - y0 - K * b) ** 2))
            if best is None or err < best[0]:
                best = (err, theta, tau, K)
    return {"delay_s": best[1], "tau_s": float(best[2]), "K": best[3]}


def fit(log: dict) -> dict:
    t, cmd, meas = (np.array(log[k]) for k in ("t", "cmd", "meas"))
    n_hold = int(round(HOLD_S * RATE_HZ))
    settled = lambda i: float(np.mean(meas[i - 5:i]))          # mean of the last 5 samples of a hold
    steps, gaps, gains = [], [], []
    for a_i, a in enumerate(log["amps_deg"]):
        base = n_hold * (1 + 4 * a_i)                           # index where this amplitude's first step starts
        ends = [base + n_hold * (m + 1) for m in range(4)]      # +A, 0 from above, -A, 0 from below
        y_pA, y_0hi, y_mA, y_0lo = (settled(e) for e in ends)
        gap = y_0hi - y_0lo
        gaps.append(gap)
        gains.append((y_pA - y_mA + gap) / (2 * np.radians(a)))
        for m in range(4):
            i0 = base + n_hold * m
            seg = slice(i0, i0 + n_hold)
            prev = settled(i0)
            du = cmd[i0] - cmd[i0 - 1]
            r = fit_step(t[seg] - t[i0 - 1], meas[seg], prev, du)  # time from the sample the command was written
            steps.append({"amp_deg": a, "step": ["+A", "0 from above", "-A", "0 from below"][m], **r})
    usable = [s for s in steps if s["amp_deg"] >= 2 * max(np.degrees(np.median(gaps)), 0.1)] or steps
    return {"joint": log["joint"],
            "backlash_deg": round(float(np.degrees(np.median(gaps))), 3),
            "static_gain": round(float(np.median(gains)), 3),
            "delay_ms": round(1000 * float(np.median([s["delay_s"] for s in usable])), 1),
            "tau_ms": round(1000 * float(np.median([s["tau_s"] for s in usable])), 1),
            "steps": steps}


def identify(io, q0: np.ndarray, joints=range(5), amps_deg=AMPS_DEG) -> list[dict]:
    out = []
    for j in joints:
        log = run_joint(io, j, q0, amps_deg)
        out.append({"fit": fit(log), "log": log})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", help="serial port of the real arm; without --live nothing is sent")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--joints", default="0,1,2,3,4")
    ap.add_argument("--amps", default=",".join(str(a) for a in AMPS_DEG))
    ap.add_argument("--backlash-deg", type=float, help="sim only: override the servo model")
    ap.add_argument("--latency-ticks", type=int, help="sim only: override the servo model")
    ap.add_argument("--out", default="runs/sysid.json")
    a = ap.parse_args()
    joints = [int(x) for x in a.joints.split(",")]
    amps = tuple(float(x) for x in a.amps.split(","))
    if a.arm:
        from . import so101 as H
        if not a.live:
            print("DRY RUN: nothing will be sent. Schedule per joint (offset deg, seconds):")
            print(schedule(amps))
            print(f"Joints {[JOINTS[j] for j in joints]}, {sum(s for _, s in schedule(amps)):.0f} s each at {RATE_HZ} Hz.")
            return
        robot = H.open_robot(a.arm)
        io = ArmJoints(robot, dry_run=False)
        q0 = io.read()
        try:
            res = identify(io, q0, joints, amps)
        finally:
            io.write(q0)
    else:
        kw = {k: v for k, v in (("backlash_deg", a.backlash_deg), ("latency_ticks", a.latency_ticks)) if v is not None}
        io = SimJoints(**kw)
        res = identify(io, io.q.copy(), joints, amps)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"source": "arm" if a.arm else "sim", "results": res}))
    print(f"{'joint':<14}{'backlash deg':>13}{'gain':>7}{'delay ms':>10}{'tau ms':>8}")
    for r in res:
        f = r["fit"]
        print(f"{f['joint']:<14}{f['backlash_deg']:>13}{f['static_gain']:>7}{f['delay_ms']:>10}{f['tau_ms']:>8}")
    print(f"Log and fits: {out}")


if __name__ == "__main__":
    main()
