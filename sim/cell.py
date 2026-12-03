"""Controller for the MuJoCo cell: inverse kinematics, physics-stepped motion and the five skills.

Everything here is simulation. The arm is never teleported: joint targets come from inverse kinematics, go to
the arm's position actuators, and the arm moves under physics. Grasps are friction contacts between the finger
pads and the part. Coupling connect and disconnect use a weld constraint that engages only when the two halves
are aligned within tolerance.
"""
from __future__ import annotations

from typing import Callable

import mujoco
import numpy as np

from . import scene as S

R_DOWN = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])   # tool pointing down, fingers closing along y
CONTROL_DT = 0.01
CLEAR_Z = 0.20            # travel height of the tool centre point between stations
ALIGN_TOL = 0.004         # a coupling engages only if the halves are within 4 mm
PLACE_TOL = 0.008
ARM = slice(0, 7)


class SkillError(RuntimeError):
    """A skill did not reach its goal within tolerance. The cell reports it; it never fakes success."""


class CellSim:
    def __init__(self, on_frame: Callable[["CellSim"], None] | None = None, frame_dt: float = 1 / 30,
                 on_state: Callable[[dict], None] | None = None, state_dt: float = 0.2, log: bool = True):
        self.model = S.build_model()
        self.data = mujoco.MjData(self.model)
        self.ik_data = mujoco.MjData(self.model)
        m = self.model
        self.tcp = m.site("tcp").id
        self.pads = {m.geom("pad_l").id, m.geom("pad_r").id}
        self.finger_qadr = [m.joint("finger_l").qposadr[0], m.joint("finger_r").qposadr[0]]
        self.q_rest = np.array([0, -0.35, 0, 1.75, 0, 0.53, 0])
        mujoco.mj_resetDataKeyframe(m, self.data, m.key("ready").id)
        mujoco.mj_forward(m, self.data)
        self.skill, self.target_name, self.held = "idle", "", None
        self.on_frame, self.frame_dt, self._next_frame = on_frame, frame_dt, 0.0
        self.on_state, self.state_dt, self._next_state = on_state, state_dt, 0.0
        self.log_enabled, self._next_log = log, 0.0
        self.log_rows: list[list[float]] = []
        self.skill_log: list[dict] = []
        self.peak_contact_n = 0.0
        self.settle(0.5)

    # ---- low level ----------------------------------------------------------------------------------------
    @property
    def t(self) -> float:
        return float(self.data.time)

    def tcp_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.tcp].copy()

    def body_pos(self, name: str) -> np.ndarray:
        return self.data.body(name).xpos.copy()

    def pad_force(self) -> float:
        """Sum of normal contact force on the two finger pads, in newtons, from the physics."""
        total, f = 0.0, np.zeros(6)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if c.geom1 in self.pads or c.geom2 in self.pads:
                mujoco.mj_contactForce(self.model, self.data, i, f)
                total += abs(f[0])
        return total

    def state(self) -> dict:
        d = self.data
        return {"t_s": round(self.t, 2), "skill": self.skill, "target": self.target_name,
                "joints_deg": [round(float(np.degrees(q)), 1) for q in d.qpos[ARM]],
                "gripper_mm": round(float(90 - 1000 * (d.qpos[self.finger_qadr[0]] + d.qpos[self.finger_qadr[1]])), 1),
                "tcp_mm": [round(float(v) * 1000) for v in self.tcp_pos()],
                "pad_force_n": round(self.pad_force(), 1), "holding": self.held}

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)
            t = self.data.time
            if self.log_enabled and t >= self._next_log:
                self._next_log = t + 0.02
                pf = self.pad_force()
                self.peak_contact_n = max(self.peak_contact_n, pf)
                self.log_rows.append([t, *self.data.qpos[ARM], self.data.qpos[self.finger_qadr[0]],
                                      self.data.qpos[self.finger_qadr[1]], *self.data.site_xpos[self.tcp], pf])
            if self.on_state and t >= self._next_state:
                self._next_state = t + self.state_dt
                self.on_state(self.state())
            if self.on_frame and t >= self._next_frame:
                self._next_frame = t + self.frame_dt
                self.on_frame(self)

    def settle(self, seconds: float) -> None:
        self.step(int(seconds / self.model.opt.timestep))

    def ik(self, pos: np.ndarray, q0: np.ndarray, iters: int = 60, tol: float = 2e-4) -> np.ndarray:
        """Damped least squares IK for the tool centre point, tool pointing down. Null space pulls to a rest pose."""
        m, d = self.model, self.ik_data
        q = q0.copy()
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        lo, hi = m.jnt_range[:7, 0], m.jnt_range[:7, 1]
        for _ in range(iters):
            d.qpos[ARM] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            R = d.site_xmat[self.tcp].reshape(3, 3)
            e_p = pos - d.site_xpos[self.tcp]
            e_r = 0.5 * sum(np.cross(R[:, i], R_DOWN[:, i]) for i in range(3))
            err = np.concatenate([e_p, e_r])
            if np.linalg.norm(e_p) < tol and np.linalg.norm(e_r) < 1e-3:
                break
            mujoco.mj_jacSite(m, d, jp, jr, self.tcp)
            J = np.vstack([jp[:, :7], jr[:, :7]])
            JJt = J @ J.T + 1e-4 * np.eye(6)
            dq = J.T @ np.linalg.solve(JJt, err)
            null = np.eye(7) - J.T @ np.linalg.solve(JJt, J)
            dq += null @ (0.1 * (self.q_rest - q))
            q = np.clip(q + np.clip(dq, -0.2, 0.2), lo, hi)
        else:
            if np.linalg.norm(e_p) > 2e-3:
                raise SkillError(f"IK did not converge for {np.round(pos, 3).tolist()} (error {np.linalg.norm(e_p) * 1000:.1f} mm)")
        return q

    def move_to(self, pos, speed: float = 0.30, tol: float = 0.003, settle_s: float = 2.5) -> None:
        """Straight-line move of the tool centre point. IK every control tick, the arm follows under physics."""
        pos = np.asarray(pos, float)
        q = self.data.ctrl[ARM].copy()
        self.ik_data.qpos[ARM] = q
        mujoco.mj_kinematics(self.model, self.ik_data)
        start = self.ik_data.site_xpos[self.tcp].copy()
        dist = float(np.linalg.norm(pos - start))
        n = max(int(max(0.5, 1.6 * dist / speed) / CONTROL_DT), 1)
        sub = int(CONTROL_DT / self.model.opt.timestep)
        for i in range(1, n + 1):
            s = i / n
            s = 10 * s**3 - 15 * s**4 + 6 * s**5          # minimum-jerk time scaling
            q = self.ik(start + s * (pos - start), q, iters=8 if i < n else 60)
            self.data.ctrl[ARM] = q
            self.step(sub)
        for _ in range(int(settle_s / CONTROL_DT)):
            if np.linalg.norm(self.tcp_pos() - pos) < tol and np.abs(self.data.qvel[ARM]).max() < 0.02:
                return
            self.step(sub)
        raise SkillError(f"{self.skill}: tool stopped {np.linalg.norm(self.tcp_pos() - pos) * 1000:.1f} mm from target")

    def travel(self, xy, z: float) -> None:
        """Lift to the clearance height, cross, then descend. Keeps carried parts above everything on the table."""
        p = self.tcp_pos()
        if p[2] < CLEAR_Z - 0.01:
            self.move_to([p[0], p[1], CLEAR_Z])
        self.move_to([xy[0], xy[1], CLEAR_Z])
        self.move_to([xy[0], xy[1], z], speed=0.15)

    def gripper(self, close: bool, wait: float = 0.5) -> None:
        self.data.ctrl[7:9] = 0.045 if close else 0.0
        self.settle(wait)

    def clamp(self, close: bool) -> None:
        self.data.ctrl[9] = 0.030 if close else 0.0
        self.settle(0.5)

    def weld(self, name: str, on: bool) -> None:
        self.data.eq_active[self.model.equality(name).id] = 1 if on else 0

    def _skill(self, name: str, target: str):
        self.skill, self.target_name = name, target
        self.skill_log.append({"skill": name, "target": target, "t_start_s": round(self.t, 2)})

    def _done(self, **extra) -> dict:
        rec = self.skill_log[-1]
        rec.update(t_end_s=round(self.t, 2), duration_s=round(self.t - rec["t_start_s"], 2), **extra)
        self.skill, self.target_name = "idle", ""
        return rec

    # ---- skills -------------------------------------------------------------------------------------------
    def pick(self, body: str, grip_dz: float = 0.0) -> dict:
        self._skill("pick", body)
        self.gripper(False, 0.2)
        p = self.body_pos(body)
        self.travel(p[:2], p[2] + grip_dz)
        self.gripper(True)
        force = self.pad_force()
        if force < 5:
            raise SkillError(f"pick: no grip on {body} (pad force {force:.1f} N)")
        z0 = self.body_pos(body)[2]
        self.move_to(self.tcp_pos() + [0, 0, 0.06], speed=0.15)
        if self.body_pos(body)[2] - z0 < 0.04:
            raise SkillError(f"pick: {body} did not lift with the gripper")
        self.held = body
        return self._done(grip_force_n=round(force, 1))

    def place(self, body: str, target, grip_dz: float = 0.0, name: str = "place", release: bool = True) -> dict:
        """Put the held body down with its centre at target. Checks where it ended up."""
        self._skill(name, body)
        target = np.asarray(target, float)
        off = self.tcp_pos() - self.body_pos(body)          # where the part actually sits in the gripper
        self.travel(target[:2] + off[:2], target[2] + off[2] + 0.001)
        if release:
            self.gripper(False)
            self.held = None
            self.move_to(self.tcp_pos() + [0, 0, 0.06], speed=0.15)
            self.settle(0.2)
            err = float(np.linalg.norm(self.body_pos(body)[:2] - target[:2]))
            if err > PLACE_TOL or abs(self.body_pos(body)[2] - target[2]) > 0.01:
                raise SkillError(f"{name}: {body} ended {err * 1000:.1f} mm from its target")
            return self._done(place_error_mm=round(err * 1000, 2))
        return self._done()

    def insert_into_fixture(self, part: str) -> dict:
        fx, fy = S.FIXTURE_XY
        rec = self.place(part, [fx, fy, S.FIX_H + S.PLATE["lz"] / 2], name="insert")
        self.clamp(True)
        return rec

    def connect_coupling(self, moving: str, weld: str, mate_pos: Callable[[], np.ndarray], grip_dz: float,
                         release: bool) -> dict:
        """Bring a held coupling half to its mate. The weld engages only if the halves are aligned."""
        self._skill("connect", moving)
        target = mate_pos()
        off = self.tcp_pos() - self.body_pos(moving)
        self.travel(target[:2] + off[:2], target[2] + off[2] + 0.0005)
        self.settle(0.15)
        miss = float(np.linalg.norm(self.body_pos(moving) - mate_pos()))
        if miss > ALIGN_TOL:
            raise SkillError(f"connect: {moving} is {miss * 1000:.1f} mm from its mate, tolerance {ALIGN_TOL * 1000:.0f} mm")
        self.weld(weld, True)
        self.settle(0.2)
        seat = self.pad_force()
        if release:
            self.gripper(False)
            self.held = None
            self.move_to(self.tcp_pos() + [0, 0, 0.06], speed=0.15)
        return self._done(align_error_mm=round(miss * 1000, 2), pad_force_n=round(seat, 1))

    def disconnect_coupling(self, moving: str, weld: str, grip_dz: float, lift: float = 0.05) -> dict:
        """Grip a mated coupling half (if not already held), release the weld and pull it straight off."""
        self._skill("disconnect", moving)
        if self.held != moving:
            self.gripper(False, 0.2)
            p = self.body_pos(moving)
            self.travel(p[:2], p[2] + grip_dz)
            self.gripper(True)
            if self.pad_force() < 5:
                raise SkillError(f"disconnect: no grip on {moving}")
            self.held = moving
        z0 = self.body_pos(moving)[2]
        self.weld(weld, False)
        self.move_to(self.tcp_pos() + [0, 0, lift], speed=0.15)
        if self.body_pos(moving)[2] - z0 < lift - 0.015:
            raise SkillError(f"disconnect: {moving} did not come off")
        return self._done()

    def park(self) -> None:
        self._skill("park", "")
        p = self.tcp_pos()
        if p[2] < CLEAR_Z - 0.01:
            self.move_to([p[0], p[1], CLEAR_Z])
        self.move_to([0.36, -0.02, 0.30])
        self._done()

    # ---- cell verbs (what the agents' executor calls) -------------------------------------------------------
    CONN_DZ, QD_DZ = 0.009, 0.008

    def load_part(self, slot: str) -> list[dict]:
        part = f"part_{slot}"
        if slot.startswith("P"):
            return [self.pick(part), self.insert_into_fixture(part)]
        return [self.pick(part, self.QD_DZ)]

    def connect(self, slot: str) -> list[dict]:
        part = f"part_{slot}"
        if slot.startswith("Q"):
            return [self._qd_connect(slot)]
        out = []
        for c, port in (("A", 0), ("B", 1)):
            out.append(self.pick(f"conn_{c}", self.CONN_DZ))
            site = self.model.site(f"{part}_port{port}").id
            out.append(self.connect_coupling(f"conn_{c}", f"weld_{slot}_{c}", lambda s=site: self.data.site_xpos[s].copy(),
                                             self.CONN_DZ, release=True))
        self.park()
        return out

    def _qd_connect(self, slot: str) -> dict:
        site = self.model.site("socket").id
        return self.connect_coupling(f"part_{slot}", f"weld_{slot}_socket", lambda: self.data.site_xpos[site].copy(),
                                     self.QD_DZ, release=False)

    def cycle_coupling(self, slot: str, cycles: int) -> list[dict]:
        """Extra connect and disconnect cycles on a QD plug that is already mated and held."""
        out = []
        for _ in range(cycles):
            out.append(self.disconnect_coupling(f"part_{slot}", f"weld_{slot}_socket", self.QD_DZ, lift=0.04))
            out.append(self._qd_connect(slot))
        return out

    def dwell(self, seconds: float) -> None:
        self._skill("test dwell", "")
        self.settle(seconds)
        self._done()

    def disconnect(self, slot: str) -> list[dict]:
        if slot.startswith("Q"):
            return [self.disconnect_coupling(f"part_{slot}", f"weld_{slot}_socket", self.QD_DZ)]
        out = []
        for c in ("A", "B"):
            out.append(self.disconnect_coupling(f"conn_{c}", f"weld_{slot}_{c}", self.CONN_DZ))
            dx, dy = S.DOCKS[c]
            out.append(self.place(f"conn_{c}", [dx, dy, S.FIX_H + S.CONN["h"] / 2]))
        self.clamp(False)
        return out

    def sort(self, slot: str, dest: str) -> list[dict]:
        part = f"part_{slot}"
        out = []
        plate = slot.startswith("P")
        if plate:
            out.append(self.pick(part))
        if dest == "pass":
            x, y = S.PASS[slot]
            z = S.PED_H + (S.PLATE["lz"] if plate else S.QD["h"]) / 2
        else:
            x, y = S.QUARANTINE["plate" if plate else "qd"]
            z = 0.012 + (S.PLATE["lz"] if plate else S.QD["h"]) / 2
        out.append(self.place(part, [x, y, z], name="sort"))
        self.park()
        return out

    # ---- checks -------------------------------------------------------------------------------------------
    def where(self, slot: str) -> str:
        """Which station a part is physically resting in, from its body position."""
        p = self.body_pos(f"part_{slot}")
        if p[2] < -0.01 or not (-0.2 < p[0] < 0.8 and -0.62 < p[1] < 0.62):
            return "off the table"
        spots = {"infeed": S.INFEED[slot], "pass": S.PASS[slot], "fixture": S.FIXTURE_XY, "socket": S.QD_SOCKET_XY,
                 "quarantine": S.QUARANTINE["plate" if slot.startswith("P") else "qd"]}
        name, d = min(((k, np.linalg.norm(p[:2] - np.array(v))) for k, v in spots.items()), key=lambda kv: kv[1])
        return name if d < 0.02 else "loose"

    def log_array(self) -> np.ndarray:
        return np.array(self.log_rows)

    LOG_COLUMNS = ["t_s", "joint1_rad", "joint2_rad", "joint3_rad", "joint4_rad", "joint5_rad", "joint6_rad",
                   "joint7_rad", "finger_l_m", "finger_r_m", "tcp_x_m", "tcp_y_m", "tcp_z_m", "pad_contact_force_n"]
