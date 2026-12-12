"""The real SO-ARM 101 as a rig executor, through LeRobot. UNTESTED ON HARDWARE: written before the arms arrived.

Same interface as sim.so101_rack.So101RackArm, so rig/agent.py runs on it unchanged:
    connect(port) -> {align_mm, align_deg, motion_s}, disconnect(port), park(), dwell(s), summary()

How it finds the ports (v0, no camera): teach them. With torque off, put the coupling nose on each port by hand
and record the joint angles (python -m hw.teach_ports). Forward kinematics of the MuJoCo model turns those into
port positions in the base frame. A camera and markers can replace teaching later (sim/port_vision.py does it in
simulation); the tolerance sweep (scripts/tolerance_sweep.py) says detection must be within about 2 mm per axis
for the 4 mm engage tolerance once backlash is counted.

What align_mm means here: the distance between the nose position from the arm's own encoders (forward
kinematics) and the taught port. That is a proxy, not ground truth. The ground truth that the coupling sealed is
the dry check that follows in the connect step, on the rig board.

Safety in this module (the hard limits still live on the rig board and the e-stop):
- dry_run=True (the default) never sends a joint command: it logs what it would send.
- LeRobot's max_relative_target caps each command at MAX_STEP_DEG from the measured position.
- Cartesian speed is capped (APPROACH_MPS near the port, TRAVEL_MPS elsewhere).
- Any exception during motion disables torque in a finally block only if the arm is not docked (a docked arm
  holding a coupling under pressure should hold position, not go limp); the rig board vents first.

Needs: pip install lerobot (the SO-101 follower and Feetech bus support). Joint names and the degrees mode follow
LeRobot's so101_follower; check against the installed version on the day (see hw/README.md).
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import mujoco
import numpy as np

from sim import so101_rack as SR

log = logging.getLogger("loopwerks.hw.so101")

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
# Sim radians -> LeRobot degrees. Sign and offset per joint [ASSUMPTION: the Menagerie model was derived from
# LeRobot's so101_new_calib, so zero should match a LeRobot calibration with use_degrees=True. Verify with
# python -m hw.check_joint_map before the first powered move].
JOINT_MAP = {j: {"sign": 1.0, "offset_deg": 0.0} for j in JOINTS}
MAX_STEP_DEG = 5.0
TRAVEL_MPS, APPROACH_MPS = 0.05, 0.01
RATE_HZ = 50
TAUGHT_FILE = Path(__file__).resolve().parent / "taught_ports.json"


class Kinematics:
    """FK and IK from the same MuJoCo model the simulation uses."""

    def __init__(self):
        self.sim_spec = SR.build_spec()
        self.model = self.sim_spec.compile()
        self.data = mujoco.MjData(self.model)
        self.tcp = self.model.site("tcp").id
        self._ik_host = SR.So101RackSim.__new__(SR.So101RackSim)   # reuse the tested IK without physics
        self._ik_host.model, self._ik_host.ik_data, self._ik_host.tcp = self.model, self.data, self.tcp
        self._ik_host.q_rest = np.array([0.0, -1.0, 1.0, 0.0, 0.0])

    def fk(self, q_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.data.qpos[SR.ARM] = q_rad
        mujoco.mj_kinematics(self.model, self.data)
        axis = -self.data.xmat[self.model.body("gripper").id].reshape(3, 3)[:, 2].copy()
        return self.data.site_xpos[self.tcp].copy(), axis

    def ik(self, pos: np.ndarray, q0: np.ndarray) -> np.ndarray:
        return SR.So101RackSim.ik(self._ik_host, np.asarray(pos, float), q0, iters=300)


def rad_to_robot(q: np.ndarray) -> dict:
    return {f"{j}.pos": float(JOINT_MAP[j]["sign"] * np.degrees(q[i]) + JOINT_MAP[j]["offset_deg"])
            for i, j in enumerate(JOINTS)}


def robot_to_rad(obs: dict) -> np.ndarray:
    return np.array([np.radians((obs[f"{j}.pos"] - JOINT_MAP[j]["offset_deg"]) * JOINT_MAP[j]["sign"])
                     for j in JOINTS])


def open_robot(port: str, robot_id: str = "loopwerks_arm"):
    from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig   # optional dependency
    cfg = SO101FollowerConfig(port=port, id=robot_id, use_degrees=True, max_relative_target=MAX_STEP_DEG)
    robot = SO101Follower(cfg)
    robot.connect()
    return robot


class So101HwArm:
    name, live = "so101_hardware", True

    def __init__(self, robot=None, taught_file: Path = TAUGHT_FILE, dry_run: bool = True):
        self.robot, self.dry_run = robot, dry_run
        self.k = Kinematics()
        self.ports = {int(k): np.array(v["nose_m"]) for k, v in json.loads(Path(taught_file).read_text())["ports"].items()}
        self.q = robot_to_rad(robot.get_observation()) if robot else self.k.ik(SR.READY, self.k._ik_host.q_rest)
        self.port = None
        self.skills: list[dict] = []
        self.t0 = time.monotonic()

    # ---- low level ------------------------------------------------------------------------------------
    def _read(self) -> np.ndarray:
        if self.robot is not None:
            self.q = robot_to_rad(self.robot.get_observation())
        return self.q

    def _send(self, q: np.ndarray) -> None:
        if self.dry_run or self.robot is None:
            log.info("dry run: %s", {k: round(v, 2) for k, v in rad_to_robot(q).items()})
            self.q = q
            return
        self.robot.send_action({**rad_to_robot(q), "gripper.pos": self._grip_closed()})

    def _grip_closed(self) -> float:
        return 0.0                                        # jaws closed on the coupling head [ASSUMPTION]

    def move_to(self, pos, speed: float) -> None:
        q = self._read().copy()
        start, _ = self.k.fk(q)
        pos = np.asarray(pos, float)
        n = max(int(np.linalg.norm(pos - start) / speed * RATE_HZ), 1)
        try:
            for i in range(1, n + 1):
                s = i / n
                s = 10 * s**3 - 15 * s**4 + 6 * s**5
                q = self.k.ik(start + s * (pos - start), q)
                self._send(q)
                if not self.dry_run:
                    time.sleep(1 / RATE_HZ)
            if not self.dry_run:
                time.sleep(0.5)                               # settle
        except Exception:
            if self.robot is not None and self.port is None and not self.dry_run:
                self.robot.bus.disable_torque()
            raise

    # ---- executor interface ---------------------------------------------------------------------------
    def connect(self, port: int) -> dict:
        t0 = time.monotonic()
        target = self.ports[port]
        self.move_to(target - [SR.STANDOFF, 0, 0], TRAVEL_MPS)
        self.move_to(target, APPROACH_MPS)
        nose, axis = self.k.fk(self._read())
        miss = float(np.linalg.norm(nose - target)) * 1000
        ang = float(np.degrees(np.arccos(np.clip(axis @ SR.A_FWD, -1, 1))))
        self.port = port if miss <= SR.ALIGN_MM and ang <= SR.ALIGN_DEG else None
        rec = {"skill": "connect", "port": port, "align_mm": round(miss, 2), "align_deg": round(ang, 2),
               "engaged_by_encoders": self.port == port, "dry_run": self.dry_run}
        self.skills.append(rec)
        return {"align_mm": rec["align_mm"], "align_deg": rec["align_deg"], "motion_s": round(time.monotonic() - t0, 2)}

    def disconnect(self, port: int) -> dict:
        t0 = time.monotonic()
        self.move_to(self.ports[port] - [SR.STANDOFF, 0, 0], APPROACH_MPS)
        self.port = None
        self.skills.append({"skill": "disconnect", "port": port})
        return {"motion_s": round(time.monotonic() - t0, 2)}

    def park(self) -> dict:
        t0 = time.monotonic()
        self.move_to(SR.READY, TRAVEL_MPS)
        return {"motion_s": round(time.monotonic() - t0, 2)}

    def dwell(self, seconds: float) -> None:
        if not self.dry_run:
            time.sleep(seconds)

    def summary(self) -> dict:
        return {"name": self.name, "simulated": self.dry_run, "arm": "SO-ARM 101 (LeRobot)",
                "dry_run": self.dry_run, "wall_s": round(time.monotonic() - self.t0, 1), "skills": self.skills}
