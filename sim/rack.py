"""MuJoCo scene and arm executor for the rack commissioning scenario. SIMULATION ONLY: no rig or rack exists.

A procedural mock rack manifold (40 x 40 mm tube, 400 mm tall, 4 ports at 80 mm pitch facing the arm, matching
startup/cad/rig_v0/CAD_LOG.md) stands in front of the Flexiv Rizon 4 (MuJoCo Menagerie, Apache 2.0, unmodified).
The arm carries the service coupling head rigidly on its tool, as in RIG_V0_DESIGN.md section 7.

Choices, stated plainly:
- Rizon 4, not SO-ARM 101: the Rizon is already validated in this repo and holds a full 6D tool pose. Both SO-101
  MJCFs are also Apache 2.0 (TheRobotStudio SO-ARM100 Simulation/SO101, Menagerie robotstudio_so101); porting is
  planned for January, after system identification on the real arm.
- The coupling head is part of the tool, so there is no grasp in this scenario. Its geometry has collisions off;
  the connect is judged geometrically: the weld engages only if the coupling nose is within 4 mm and 3 deg of the
  port. There is no contact force model of the latch and no force control.
- The commanded port position includes a simulated marker detection error, uniform up to 1.5 mm per axis
  [ASSUMPTION], seeded, so the alignment numbers in the record come from the physics, not from a constant.
"""
from __future__ import annotations

import random
from typing import Callable

import mujoco
import numpy as np

from . import scene as S
from .cell import ARM, CONTROL_DT, CellSim, SkillError

# Tool pointing along world +x (towards the manifold), tool y along world y.
R_FWD = np.array([[0.0, 0, 1], [0, 1.0, 0], [-1.0, 0, 0]])
ALIGN_MM, ALIGN_DEG = 4.0, 3.0
MANIFOLD = dict(x=0.62, y=0.0, z0=0.10, h=0.40, w=0.040)
PORT_Z = [MANIFOLD["z0"] + z for z in (0.08, 0.16, 0.24, 0.32)]      # CAD: ports at Z 80, 160, 240, 320 mm
COUPLING_OUT = 0.029                                                   # coupling face 29 mm proud of the tube
STANDOFF = 0.06
DETECT_ERR = 0.0015


def port_mate(i: int) -> np.ndarray:
    """World position of port i's coupling face (1-based), where the service nose must arrive."""
    return np.array([MANIFOLD["x"] - MANIFOLD["w"] / 2 - COUPLING_OUT, MANIFOLD["y"], PORT_Z[i - 1]])


def build_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(S.ARM_XML))
    spec.modelname = "loopwerks_rack"
    spec.option.timestep = 0.002
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.option.noslip_iterations = 3
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1080
    spec.visual.headlight.ambient = [0.30, 0.31, 0.34]
    spec.visual.headlight.diffuse = [0.35, 0.36, 0.38]
    spec.visual.headlight.specular = [0.1, 0.1, 0.1]
    spec.visual.quality.shadowsize = 4096
    spec.visual.map.znear = 0.02
    for mat in spec.materials:
        if mat.name == "robot":
            mat.rgba = [0.16, 0.17, 0.19, 1]
        elif mat.name == "cover":
            mat.rgba = [0.86, 0.88, 0.91, 1]
    g = S._gripper(spec)
    # service coupling head on the tool: body, hose stub and a nose whose tip is the tcp site
    S._cyl(g, "head_body", [0, 0, 0.055], 0.013, 0.018, S.PALE, **S.VIS)
    S._cyl(g, "head_band", [0, 0, 0.066], 0.0135, 0.002, S.CYAN, **S.VIS)
    S._cyl(g, "head_nose", [0, 0, 0.079], 0.0055, 0.005, S.STEEL, **S.VIS)
    S._box(g, "head_hose", [0.026, 0, 0.050], [0.012, 0.005, 0.005], S.DARK, **S.VIS)

    w = spec.worldbody
    w.add_light(name="key", pos=[0.2, -0.8, 1.6], dir=[0.15, 0.45, -0.9], diffuse=[0.75, 0.78, 0.82],
                specular=[0.25, 0.25, 0.25], castshadow=True)
    w.add_light(name="fill", pos=[0.9, 0.9, 1.2], dir=[-0.4, -0.6, -0.7], diffuse=[0.22, 0.26, 0.30],
                specular=[0.05, 0.05, 0.05], castshadow=False)
    S._box(w, "floor", [0.3, 0, -0.52], [4, 4, 0.01], [0.02, 0.022, 0.026, 1], **S.VIS)
    S._box(w, "table", [0.32, 0, -0.02], [0.47, 0.62, 0.02], S.DARK)
    S._box(w, "table_leg", [0.32, 0, -0.28], [0.40, 0.55, 0.24], [0.045, 0.048, 0.055, 1], **S.VIS)
    S._cyl(w, "base_plinth", [0, 0, 0.002], 0.085, 0.002, S.GRAPHITE, **S.VIS)

    # mock rack: 2020 frame, manifold tube, end caps, 4 port couplings, drip tray, tag
    mx, my, z0, h, wd = MANIFOLD["x"], MANIFOLD["y"], MANIFOLD["z0"], MANIFOLD["h"], MANIFOLD["w"]
    m = w.add_body(name="manifold", pos=[mx, my, 0])
    S._box(m, "frame_base", [0.03, 0, 0.005], [0.06, 0.16, 0.005], S.GRAPHITE)
    for i, dy in enumerate((-0.12, 0.12)):
        S._box(m, f"frame_post{i}", [0.03, dy, 0.30], [0.01, 0.01, 0.30], S.STEEL)
    S._box(m, "frame_top", [0.03, 0, 0.60], [0.01, 0.13, 0.01], S.STEEL)
    S._box(m, "tube", [0, 0, z0 + h / 2], [wd / 2, wd / 2, h / 2], [0.62, 0.64, 0.68, 1])
    for i, dy in enumerate((-0.07, 0.07)):
        S._box(m, f"bracket{i}", [0.02, dy / 1.75, z0 + 0.05 + i * 0.30], [0.005, 0.045, 0.01], S.STEEL)
    S._box(m, "cap_in", [0, 0, z0 - 0.003], [wd / 2, wd / 2, 0.003], S.GRAPHITE)
    S._box(m, "cap_bleed", [0, 0, z0 + h + 0.003], [wd / 2, wd / 2, 0.003], S.GRAPHITE)
    S._cyl(m, "bleed", [0, 0, z0 + h + 0.016], 0.004, 0.010, S.STEEL, **S.VIS)
    S._box(m, "drip_tray", [-0.04, 0, 0.012], [0.07, 0.10, 0.012], [0.10, 0.10, 0.11, 1])
    S._box(m, "tag", [-wd / 2 - 0.0005, 0, z0 + h - 0.025], [0.0005, 0.016, 0.016], S.PALE, **S.VIS)
    S._box(m, "tag_inner", [-wd / 2 - 0.001, 0, z0 + h - 0.025], [0.0005, 0.010, 0.010], S.DARK, **S.VIS)
    rot_y = [np.cos(np.pi / 4), 0, np.sin(np.pi / 4), 0]                 # cylinder axis along x
    for i, z in enumerate(PORT_Z, start=1):
        c = S._cyl(m, f"port{i}_hex", [-wd / 2 - 0.003, 0, z], 0.008, 0.003, S.STEEL, **S.VIS)
        c.quat = rot_y
        c = S._cyl(m, f"port{i}_body", [-wd / 2 - 0.006 - 0.0115, 0, z], 0.008, 0.0115, S.COPPER, **S.VIS)
        c.quat = rot_y
        c = S._cyl(m, f"port{i}_ring", [-wd / 2 - COUPLING_OUT + 0.001, 0, z], 0.0085, 0.001, S.CYAN, **S.VIS)
        c.quat = rot_y
        m.add_site(name=f"port{i}", pos=[-wd / 2 - COUPLING_OUT, 0, z], size=[0.003, 0, 0], rgba=[0, 0, 0, 0])

    e = spec.add_equality(name="dock", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY,
                          name1="manifold", name2="gripper", active=False)
    e.solref = [0.01, 1]

    def cam(name, pos, target, fovy):
        c = w.add_camera(name=name, pos=pos, fovy=fovy)
        f = np.array(target, float) - np.array(pos, float)
        f /= np.linalg.norm(f)
        r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r)
        u = np.cross(r, f)
        q = np.zeros(4); mujoco.mju_mat2Quat(q, np.column_stack([r, u, -f]).flatten())
        c.quat = q
    cam("wide", [1.10, -1.15, 0.80], [0.34, 0.0, 0.28], 42)
    cam("port", [0.28, -0.72, 0.50], [0.50, 0.0, 0.28], 40)
    spec.add_key(name="ready", qpos=[0, -0.35, 0, 1.75, 0, 0.53, 0, 0, 0],
                 ctrl=[0, -0.35, 0, 1.75, 0, 0.53, 0, 0, 0])
    return spec


class RackSim(CellSim):
    """CellSim with the rack scene, a forward-pointing tool and the dock weld. Same IK, motion and logging."""

    def __init__(self, on_frame: Callable | None = None, frame_dt: float = 1 / 30, log: bool = True):
        m = self.model = build_spec().compile()
        self.data = mujoco.MjData(m)
        self.ik_data = mujoco.MjData(m)
        self.tcp = m.site("tcp").id
        self.pads = {m.geom("pad_l").id, m.geom("pad_r").id}
        self.finger_qadr = [m.joint("finger_l").qposadr[0], m.joint("finger_r").qposadr[0]]
        self.q_rest = np.array([0, -0.35, 0, 1.75, 0, 0.53, 0])
        mujoco.mj_resetDataKeyframe(m, self.data, m.key("ready").id)
        mujoco.mj_forward(m, self.data)
        self.skill, self.target_name, self.held = "idle", "", None
        self.on_frame, self.frame_dt, self._next_frame = on_frame, frame_dt, 0.0
        self.on_state, self.state_dt, self._next_state = None, 0.2, 0.0
        self.log_enabled, self._next_log = log, 0.0
        self.log_rows, self.skill_log = [], []
        self.peak_contact_n = 0.0
        self.R_target = R_FWD
        self.settle(0.3)
        q_ready = self.ik(np.array([0.36, 0.0, 0.30]), self.data.ctrl[ARM].copy(), iters=400)
        self.q_rest = q_ready
        self.data.ctrl[ARM] = q_ready                        # joint space move to the ready pose: tool level,
        self.settle(2.0)                                     # facing the rack
        self.skill_log.clear()

    def ik(self, pos: np.ndarray, q0: np.ndarray, iters: int = 60, tol: float = 2e-4) -> np.ndarray:
        """Damped least squares IK as in CellSim, with the tool orientation target R_target."""
        m, d = self.model, self.ik_data
        q = q0.copy()
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        lo, hi = m.jnt_range[:7, 0], m.jnt_range[:7, 1]
        R_t = getattr(self, "R_target", R_FWD)
        for _ in range(iters):
            d.qpos[ARM] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            R = d.site_xmat[self.tcp].reshape(3, 3)
            e_p = pos - d.site_xpos[self.tcp]
            e_r = 0.5 * sum(np.cross(R[:, i], R_t[:, i]) for i in range(3))
            if np.linalg.norm(e_p) < tol and np.linalg.norm(e_r) < 1e-3:
                break
            mujoco.mj_jacSite(m, d, jp, jr, self.tcp)
            J = np.vstack([jp[:, :7], jr[:, :7]])
            JJt = J @ J.T + 1e-4 * np.eye(6)
            dq = J.T @ np.linalg.solve(JJt, np.concatenate([e_p, e_r]))
            null = np.eye(7) - J.T @ np.linalg.solve(JJt, J)
            dq += null @ (0.1 * (self.q_rest - q))
            q = np.clip(q + np.clip(dq, -0.2, 0.2), lo, hi)
        else:
            if np.linalg.norm(e_p) > 2e-3:
                raise SkillError(f"IK did not converge for {np.round(pos, 3).tolist()} "
                                 f"(error {np.linalg.norm(e_p) * 1000:.1f} mm)")
        return q

    def tool_axis(self) -> np.ndarray:
        return self.data.site_xmat[self.tcp].reshape(3, 3)[:, 2].copy()

    def dock(self, on: bool) -> None:
        m, d = self.model, self.data
        eid = m.equality("dock").id
        if on:
            b1, b2 = d.body("manifold"), d.body("gripper")
            R1 = b1.xmat.reshape(3, 3)
            rel = R1.T @ (b2.xpos - b1.xpos)
            q1i, q = np.zeros(4), np.zeros(4)
            mujoco.mju_negQuat(q1i, b1.xquat)
            mujoco.mju_mulQuat(q, q1i, b2.xquat)
            m.eq_data[eid, :3] = 0
            m.eq_data[eid, 3:6] = rel
            m.eq_data[eid, 6:10] = q
            m.eq_data[eid, 10] = 1
        d.eq_active[eid] = 1 if on else 0


class RackArm:
    """Executor used by rig/agent.py. connect/disconnect drive the Rizon in MuJoCo; everything else is modelled."""
    name, live = "mujoco_rizon4", False

    def __init__(self, seed: int = 7, on_frame: Callable | None = None, log: bool = True):
        self.r = random.Random(f"{seed}:detect")
        self.sim = RackSim(on_frame=on_frame, log=log)
        self.skills: list[dict] = []
        self.port = None

    def _err(self) -> np.ndarray:
        return np.array([self.r.uniform(-DETECT_ERR, DETECT_ERR) for _ in range(3)])

    def connect(self, port: int) -> dict:
        s, t0 = self.sim, self.sim.t
        s.skill, s.target_name = "connect", f"port {port}"
        true = port_mate(port)
        est = true + self._err() * np.array([0, 1, 1])     # depth error does not matter: the approach is along x
        s.move_to(est - [STANDOFF, 0, 0], speed=0.30)
        s.move_to(est, speed=0.05, settle_s=2.5)
        s.settle(0.2)
        miss = float(np.linalg.norm(s.tcp_pos() - true)) * 1000
        ang = float(np.degrees(np.arccos(np.clip(s.tool_axis() @ np.array([1.0, 0, 0]), -1, 1))))
        engaged = miss <= ALIGN_MM and ang <= ALIGN_DEG
        if engaged:
            s.dock(True)
            s.settle(0.3)
        self.port = port if engaged else None
        rec = {"skill": "connect", "port": port, "align_mm": round(miss, 2), "align_deg": round(ang, 2),
               "engaged": engaged, "t0": round(t0, 2), "t1": round(s.t, 2)}
        self.skills.append(rec)
        s.skill = "docked" if engaged else "connect failed"
        return {"align_mm": rec["align_mm"], "align_deg": rec["align_deg"], "motion_s": round(s.t - t0, 2)}

    def disconnect(self, port: int) -> dict:
        s, t0 = self.sim, self.sim.t
        s.skill, s.target_name = "disconnect", f"port {port}"
        s.dock(False)
        s.move_to(s.tcp_pos() - [STANDOFF, 0, 0], speed=0.05)
        self.port = None
        self.skills.append({"skill": "disconnect", "port": port, "t0": round(t0, 2), "t1": round(s.t, 2)})
        s.skill = "idle"
        return {"motion_s": round(s.t - t0, 2)}

    def park(self) -> dict:
        s, t0 = self.sim, self.sim.t
        s.skill, s.target_name = "park", ""
        s.move_to([0.36, 0.0, 0.30], speed=0.30)
        s.skill = "parked"
        return {"motion_s": round(s.t - t0, 2)}

    def dwell(self, seconds: float) -> None:
        self.sim.settle(seconds)

    def summary(self) -> dict:
        return {"name": self.name, "simulated": True, "physics": "MuJoCo", "arm": "Flexiv Rizon 4 (Menagerie)",
                "motion_s": round(self.sim.t, 1), "skills": self.skills}
