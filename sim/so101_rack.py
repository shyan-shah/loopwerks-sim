"""SO-ARM 101 desktop rig v0 in MuJoCo: the rack commissioning scenario at desktop scale. SIMULATION ONLY.

This is the port of sim/rack.py from the Flexiv Rizon 4 to the arm actually on order, the SO-ARM 101 (MuJoCo
Menagerie robotstudio_so101, Apache 2.0, copied unmodified to sim/models/robotstudio_so101/). Same executor
interface as RackArm, so rig/agent.py runs on it unchanged: `python -m scripts.run_rack --arm so101`.

Choices, stated plainly:
- The SO-101 has 5 arm joints. It cannot hold a full 6D tool pose. The IK asks for the coupling nose position
  (hard) and the approach axis (soft) and leaves the roll free, pulled to a rest pose. A side offset of the port
  from the arm's plane turns into a yaw of the nose of about atan(y / x): 1 mm at 400 mm is 0.14 deg.
- Desktop mock manifold, scaled to the SO-101's reach [ASSUMPTION, to match against the real rig]: 4 ports at
  40 mm pitch, coupling faces 400 mm in front of the base, from 100 mm to 220 mm above the table. That is the middle of
  the region where the SO-101 can hold the nose level (mapped by sampling: x 310 to 500 mm for z 80 to 240 mm).
- The coupling head is held rigidly in the closed jaws, as on the Rizon. No grasp, no contact force model of the
  latch. The connect is judged geometrically against the same 4 mm and 3 deg tolerance as the Rizon scenario.
- The servo model is Menagerie's STS3215 fit (kp, damping, armature, 2.94 N m force range). Commanded targets are
  rounded to the STS3215 encoder resolution (4096 counts per turn, 0.088 deg) as the real bus would.
- Gear backlash [ASSUMPTION, default 0.5 deg total play per joint until hw/sysid.py measures it]: a play operator
  between the servo horn and the link. The link target moves only once the horn has taken up the play, so the link
  settles up to half the play short of the command, on the side it came from. The starting side of the play is
  seeded. This is kinematic hysteresis only: gravity pressing a link against one side of the play is not modelled.
- Bus latency [ASSUMPTION, default one 10 ms control tick]: a command written at tick k reaches the servos at k + 1.
- Where the joint reading comes from (encoder="motor" by default, the pessimistic case): the servo side of the play,
  so the host cannot see the play and the camera pose computed from the readings carries it. encoder="output": the
  link side, as an encoder on the servo's output shaft would read; the host then knows where its camera is. In both
  cases the link still stops short by the play (the servo's own loop is not modelled), so positioning stays
  pessimistic. hw/sysid.py reads the same reading, so on the motor setting it sees no backlash at all.
- Port detection, two modes. "uniform" (default, fast): the commanded port position is the truth plus a seeded error,
  uniform up to 1.5 mm per axis. "camera": an ArUco marker beside each port, the wrist camera image rendered by
  MuJoCo, cv2.aruco and solvePnP (sim/port_vision.py), with the camera pose from the encoder readings. In both modes
  only the two axes across the approach come from detection; the axial stop is left to the approach (no contact
  model of the latch here).
"""
from __future__ import annotations

import random
from collections import deque
from pathlib import Path
from typing import Callable

import mujoco
import numpy as np

from . import scene as S

MODEL_XML = Path(__file__).resolve().parent / "models" / "robotstudio_so101" / "so101.xml"
ARM = slice(0, 5)                     # shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll
GRIP = 5
CONTROL_DT = 0.01
COUNT_RAD = 2 * np.pi / 4096           # STS3215 encoder resolution
ALIGN_MM, ALIGN_DEG = 4.0, 3.0
A_FWD = np.array([1.0, 0, 0])         # approach axis: coupling nose points along world +x, at the manifold
MANIFOLD = dict(x=0.422, y=0.0, z_ports=(0.10, 0.14, 0.18, 0.22), w=0.020)
COUPLING_OUT = 0.012                  # coupling face 12 mm proud of the 20 mm tube
STANDOFF = 0.04
DETECT_ERR = 0.0015
BACKLASH_DEG = 0.5                    # total play per arm joint [ASSUMPTION until system identification]
LATENCY_TICKS = 1                     # bus delay in control ticks [ASSUMPTION]
ENCODER = "motor"                     # which side of the play the joint reading comes from [ASSUMPTION, see below]
NOSE = 0.030                          # coupling nose tip 30 mm past the fingertip frame
READY = np.array([0.34, 0.0, 0.16])


class SkillError(RuntimeError):
    """A skill did not reach its goal within tolerance. The rig reports it; it never fakes success."""


MARKER_DY = 0.026                     # ArUco marker centre beside each port, on a bracket at +y
VIEW = 0.08                           # camera look pose: nose this far back from the nominal port
MATE_FROM_MARKER = np.array([-(COUPLING_OUT - 0.001), -MARKER_DY, 0.0])   # marker face is 1 mm proud of the tube


def port_mate(i: int) -> np.ndarray:
    """World position of port i's coupling face (1-based), where the service nose must arrive (nominal layout)."""
    return np.array([MANIFOLD["x"] - MANIFOLD["w"] / 2 - COUPLING_OUT, MANIFOLD["y"], MANIFOLD["z_ports"][i - 1]])


def build_spec(manifold_offset=(0.0, 0.0, 0.0)) -> mujoco.MjSpec:
    """manifold_offset shifts the real manifold from its nominal place, as a rig set up by hand would be."""
    from . import port_vision as V
    spec = mujoco.MjSpec.from_file(str(MODEL_XML))
    spec.modelname = "loopwerks_so101_rack"
    spec.option.timestep = 0.002
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1080
    spec.visual.map.znear = 0.01
    vis = dict(contype=0, conaffinity=0)

    # Coupling head in the closed jaws. In the gripper body frame the fingertip frame sits at
    # (0.012, -0.0002, -0.098) and the approach direction is local -z (from so101.xml, site "gripperframe").
    g = spec.body("gripper")
    tip = np.array([0.012, -0.000218, -0.098127])
    down = np.array([0.0, 0, -1.0])
    for name, off, r, half, rgba in (("head_body", 0.004, 0.009, 0.010, S.PALE),
                                     ("head_band", 0.015, 0.0095, 0.0015, S.CYAN),
                                     ("head_nose", 0.024, 0.0045, 0.006, S.STEEL)):
        c = S._cyl(g, name, (tip + down * off).tolist(), r, half, rgba, **vis)
        c.mass = 0.004
    g.add_site(name="tcp", pos=(tip + down * NOSE).tolist(), size=[0.002, 0, 0], rgba=[0, 0, 0, 0])

    w = spec.worldbody
    w.add_light(name="key", pos=[0.1, -0.5, 1.0], dir=[0.1, 0.45, -0.9], diffuse=[0.75, 0.78, 0.82],
                castshadow=True)
    S._box(w, "table", [0.22, 0, -0.01], [0.32, 0.25, 0.01], S.DARK)

    mx, my, wd = MANIFOLD["x"], MANIFOLD["y"], MANIFOLD["w"]
    zs = MANIFOLD["z_ports"]
    z0, z1 = zs[0] - 0.04, zs[-1] + 0.04
    m = w.add_body(name="manifold", pos=[mx + manifold_offset[0], my + manifold_offset[1], manifold_offset[2]])
    S._box(m, "base_plate", [0.02, 0, 0.003], [0.04, 0.08, 0.003], S.GRAPHITE)
    S._box(m, "post", [0.02, 0, z1 / 2], [0.006, 0.006, z1 / 2], S.STEEL)
    S._box(m, "tube", [0, 0, (z0 + z1) / 2], [wd / 2, wd / 2, (z1 - z0) / 2], [0.62, 0.64, 0.68, 1])
    rot_y = [np.cos(np.pi / 4), 0, np.sin(np.pi / 4), 0]
    for i, z in enumerate(zs, start=1):
        c = S._cyl(m, f"port{i}_body", [-wd / 2 - COUPLING_OUT / 2, 0, z], 0.006, COUPLING_OUT / 2, S.COPPER, **vis)
        c.quat = rot_y
        m.add_site(name=f"port{i}", pos=[-wd / 2 - COUPLING_OUT, 0, z], size=[0.002, 0, 0], rgba=[0, 0, 0, 0])
        V.add_marker(spec, m, i, [-wd / 2 - 0.0005, MARKER_DY, z])
    S._box(m, "marker_bracket", [0, MARKER_DY, (z0 + z1) / 2], [wd / 2, 0.012, (z1 - z0) / 2], S.GRAPHITE, **vis)

    e = spec.add_equality(name="dock", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY,
                          name1="manifold", name2="gripper", active=False)
    e.solref = [0.01, 1]
    w.add_camera(name="wide", pos=[0.55, -0.55, 0.40], xyaxes=[0.707, 0.707, 0, -0.25, 0.25, 0.935], fovy=40)
    return spec


class So101RackSim:
    """Physics-stepped SO-101: IK every control tick, joint targets to the STS3215 position actuators."""

    def __init__(self, on_frame: Callable | None = None, frame_dt: float = 1 / 30,
                 backlash_deg: float = BACKLASH_DEG, latency_ticks: int = LATENCY_TICKS, seed: int = 0,
                 manifold_offset=(0.0, 0.0, 0.0), encoder: str = ENCODER):
        if encoder not in ("motor", "output"):
            raise ValueError(encoder)
        self.encoder = encoder
        self.manifold_offset = np.asarray(manifold_offset, float)
        m = self.model = build_spec(self.manifold_offset).compile()
        self._renderer = None
        self.data, self.ik_data = mujoco.MjData(m), mujoco.MjData(m)
        self.tcp = m.site("tcp").id
        self.on_frame, self.frame_dt, self._next_frame = on_frame, frame_dt, 0.0
        self.skill = "idle"
        self.half_play = np.radians(backlash_deg) / 2
        self.latency_ticks = int(latency_ticks)
        self.q_rest = np.array([0.0, -1.0, 1.0, 0.0, 0.0])
        r = random.Random(f"{seed}:backlash")
        side = np.array([r.uniform(-1, 1) for _ in range(5)])        # where in the play each joint starts
        self.q_horn = self.q_rest.copy()                             # servo output shaft, after the bus
        self.q_link = self.q_rest + side * self.half_play            # link side of the gears: the actuator target
        self._bus = deque([self.q_rest.copy()] * self.latency_ticks)
        self.data.qpos[ARM] = self.q_link
        self.data.ctrl[ARM] = self.q_link
        self.data.ctrl[GRIP] = self.data.qpos[GRIP] = 0.0           # jaws closed on the coupling head
        mujoco.mj_forward(m, self.data)
        self.settle(0.5)
        q = self.ik(READY, self.q_rest.copy(), iters=400)
        self.q_rest = q.copy()
        self.hold(q, 2.0)

    def command(self, q: np.ndarray) -> None:
        """Write one control tick of joint targets: encoder rounding, then the bus delay, then the gear play."""
        q = np.round(np.asarray(q, float) / COUNT_RAD) * COUNT_RAD
        self.q_cmd = q
        self.link_estimate = None                 # any new command spoils a preload
        self._bus.append(q)
        self.q_horn = self._bus.popleft()
        lo, hi = self.q_horn - self.half_play, self.q_horn + self.half_play
        self.q_link = np.clip(self.q_link, lo, hi)                  # play operator: dragged only at the ends
        self.data.ctrl[ARM] = self.q_link

    def take_up_play(self, comp_deg: float) -> None:
        """Preload every joint from below, then command half the (identified) play past the target, so the link
        should come to rest on the target itself. comp_deg is the backlash the host believes in, from hw/sysid.py;
        if it is wrong, the residual is half the difference. A small joint space wiggle at the end of a move: about
        a millimetre at the nose."""
        q = self.q_cmd.copy()
        half = np.radians(comp_deg) / 2
        self.hold(q - 2 * half - np.radians(0.2), 0.3)
        self.hold(q + half, 0.6)
        self.link_estimate = q

    def hold(self, q: np.ndarray, seconds: float) -> None:
        """Keep commanding q every control tick for a while (lets the bus deliver it)."""
        sub = int(round(CONTROL_DT / self.model.opt.timestep))
        for _ in range(max(int(seconds / CONTROL_DT), 1)):
            self.command(q)
            self.step(sub)

    @property
    def t(self) -> float:
        return float(self.data.time)

    def tcp_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.tcp].copy()

    def tool_axis(self, d=None) -> np.ndarray:
        """Approach direction of the coupling nose (gripper body -z) in world coordinates."""
        d = d or self.data
        return -d.xmat[self.model.body("gripper").id].reshape(3, 3)[:, 2].copy()

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)
            if self.on_frame and self.data.time >= self._next_frame:
                self._next_frame = self.data.time + self.frame_dt
                self.on_frame(self)

    def settle(self, seconds: float) -> None:
        self.step(int(seconds / self.model.opt.timestep))

    def ik(self, pos: np.ndarray, q0: np.ndarray, iters: int = 60, tol: float = 2e-4,
           strict: bool = True) -> np.ndarray:
        """Task priority IK: nose position first, approach axis in the joint space that is left.

        A 5 joint arm with a base pan cannot keep the approach axis exactly along world x when the target is off
        the arm's vertical plane: a side offset y forces a yaw of about atan(y / x). So position is the primary
        task, the axis the secondary one, and the engage check judges the angle that results.
        """
        m, d = self.model, self.ik_data
        q = q0.copy()
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        lo, hi = m.jnt_range[ARM, 0], m.jnt_range[ARM, 1]
        lam = 1e-4
        for _ in range(iters):
            d.qpos[ARM] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            e_p = pos - d.site_xpos[self.tcp]
            e_r = np.cross(self.tool_axis(d), A_FWD)
            if np.linalg.norm(e_p) < tol and np.linalg.norm(e_r) < 1e-3:
                break
            mujoco.mj_jacSite(m, d, jp, jr, self.tcp)
            Jp, Jr = jp[:, ARM], jr[:, ARM]
            # task priority: position first, the approach axis only in what is left of the joint space
            Jp_pinv = Jp.T @ np.linalg.inv(Jp @ Jp.T + lam * np.eye(3))
            N1 = np.eye(5) - Jp_pinv @ Jp
            dq = Jp_pinv @ e_p
            JrN = Jr @ N1
            dq += N1 @ (JrN.T @ np.linalg.solve(JrN @ JrN.T + 1e-3 * np.eye(3), e_r - Jr @ dq))
            q = np.clip(q + np.clip(dq, -0.2, 0.2), lo, hi)
        if strict and np.linalg.norm(e_p) > 1e-3:
            raise SkillError(f"IK did not converge for {np.round(pos, 3).tolist()} "
                             f"(error {np.linalg.norm(e_p) * 1000:.1f} mm)")
        return q

    def move_to(self, pos, speed: float = 0.15, tol: float = 0.003, settle_s: float = 2.5) -> None:
        pos = np.asarray(pos, float)
        q = self.q_cmd.copy()                     # open loop from the last command, as the host would
        self.ik_data.qpos[ARM] = q
        mujoco.mj_kinematics(self.model, self.ik_data)
        start = self.ik_data.site_xpos[self.tcp].copy()
        n = max(int(max(0.5, 1.6 * float(np.linalg.norm(pos - start)) / speed) / CONTROL_DT), 1)
        sub = int(round(CONTROL_DT / self.model.opt.timestep))
        for i in range(1, n + 1):
            s = i / n
            s = 10 * s**3 - 15 * s**4 + 6 * s**5
            q = self.ik(start + s * (pos - start), q, iters=8 if i < n else 300, strict=i == n)
            self.command(q)
            self.step(sub)
        for _ in range(int(settle_s / CONTROL_DT)):
            self.command(q)
            self.step(sub)
            if np.linalg.norm(self.tcp_pos() - pos) < tol and np.abs(self.data.qvel[ARM]).max() < 0.02:
                return
        raise SkillError(f"{self.skill}: tool stopped {np.linalg.norm(self.tcp_pos() - pos) * 1000:.1f} mm from target")

    def wrist_image(self, width: int = 640, height: int = 480) -> np.ndarray:
        """RGB frame from the wrist camera (wrist_cam in the Menagerie model), rendered from the physics state."""
        if self._renderer is None or self._renderer.width != width or self._renderer.height != height:
            self._renderer = mujoco.Renderer(self.model, height, width)
        self._renderer.update_scene(self.data, camera="wrist_cam")
        return self._renderer.render().copy()

    def joint_reading(self) -> np.ndarray:
        """What the host reads back for the arm joints: the servo side or the link side of the play."""
        return (self.q_horn if self.encoder == "motor" else self.data.qpos[ARM]).copy()

    def wrist_cam_pose_from_encoders(self) -> tuple[np.ndarray, np.ndarray]:
        """Camera pose by forward kinematics of the joint readings, as the host would compute it. On the motor
        setting the true camera sits a little elsewhere because of the play: that is part of the error."""
        m, d = self.model, self.ik_data
        use_estimate = self.encoder == "motor" and self.link_estimate is not None
        d.qpos[ARM] = self.link_estimate if use_estimate else self.joint_reading()
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_camlight(m, d)
        cid = m.camera("wrist_cam").id
        return d.cam_xpos[cid].copy(), d.cam_xmat[cid].copy()

    def dock(self, on: bool) -> None:
        m, d = self.model, self.data
        eid = m.equality("dock").id
        if on:
            b1, b2 = d.body("manifold"), d.body("gripper")
            rel = b1.xmat.reshape(3, 3).T @ (b2.xpos - b1.xpos)
            q1i, q = np.zeros(4), np.zeros(4)
            mujoco.mju_negQuat(q1i, b1.xquat)
            mujoco.mju_mulQuat(q, q1i, b2.xquat)
            m.eq_data[eid, :3] = 0
            m.eq_data[eid, 3:6] = rel
            m.eq_data[eid, 6:10] = q
            m.eq_data[eid, 10] = 1
        d.eq_active[eid] = 1 if on else 0


class So101RackArm:
    """Executor for rig/agent.py on the SO-101 model. Same interface as sim.rack.RackArm and hw.so101.So101HwArm."""
    name, live = "mujoco_so101", False

    def __init__(self, seed: int = 7, on_frame: Callable | None = None, detect_err: float = DETECT_ERR,
                 backlash_deg: float = BACKLASH_DEG, latency_ticks: int = LATENCY_TICKS, detect: str = "uniform",
                 manifold_offset=(0.0, 0.0, 0.0), encoder: str = ENCODER, relook: bool = False,
                 preload: bool = False):
        """detect="uniform": the port position is the truth plus a seeded uniform error up to detect_err per axis.
        detect="camera": the arm moves to a look pose in front of the nominal port, renders the wrist camera,
        finds the port's ArUco marker and uses that estimate (sim/port_vision.py).
        relook (camera only): look again from the standoff, just before going in, and use that estimate.
        preload: take up the gear play from one side at every look pose and at the port, compensating with the
        backlash the host believes in (here the true one, as if hw/sysid.py had measured it exactly)."""
        if detect not in ("uniform", "camera"):
            raise ValueError(detect)
        self.r = random.Random(f"{seed}:detect")
        self.rng = np.random.default_rng(seed)
        self.detect_err, self.detect = detect_err, detect
        self.relook, self.preload, self.comp_deg = relook, preload, backlash_deg
        self.sim = So101RackSim(on_frame=on_frame, backlash_deg=backlash_deg, latency_ticks=latency_ticks, seed=seed,
                                manifold_offset=manifold_offset, encoder=encoder)
        self.skills: list[dict] = []
        self.port = None

    def _err(self) -> np.ndarray:
        return np.array([self.r.uniform(-self.detect_err, self.detect_err) for _ in range(3)])

    def true_mate(self, port: int) -> np.ndarray:
        return port_mate(port) + self.sim.manifold_offset

    def locate(self, port: int) -> tuple[np.ndarray | None, dict]:
        """Camera mode: look at the nominal port, find its marker, return the estimated coupling face position."""
        return self._look(port, port_mate(port) - [VIEW, 0, 0])

    def _look(self, port: int, at: np.ndarray) -> tuple[np.ndarray | None, dict]:
        from . import port_vision as V
        s = self.sim
        s.skill = "locate"
        s.move_to(at, speed=0.15, settle_s=1.5)
        if self.preload:
            s.take_up_play(self.comp_deg)
        s.settle(0.3)
        rgb = V.add_noise(s.wrist_image(), self.rng)
        K = V.intrinsics(s.model, "wrist_cam", rgb.shape[1], rgb.shape[0])
        cam_pos, cam_xmat = s.wrist_cam_pose_from_encoders()
        found = V.marker_centres(rgb, K, cam_pos, cam_xmat)
        info = {"markers_seen": sorted(found)}
        if port not in found:
            return None, info
        est = found[port]["centre"] + MATE_FROM_MARKER
        info.update(range_mm=round(found[port]["range_m"] * 1000, 1), diag_px=found[port]["diag_px"],
                    detect_err_mm=[round(float(v) * 1000, 2) for v in est - self.true_mate(port)])
        return est, info

    def connect(self, port: int) -> dict:
        s, t0 = self.sim, self.sim.t
        s.skill = "connect"
        true = self.true_mate(port)
        if self.detect == "camera":
            est, info = self.locate(port)
            self.skills.append({"skill": "locate", "port": port, **info})
            if est is None:                         # marker not seen: no blind approach, the connect fails
                miss = float(np.linalg.norm(s.tcp_pos() - true)) * 1000
                ang = float(np.degrees(np.arccos(np.clip(s.tool_axis() @ A_FWD, -1, 1))))
                self.port = None
                self.skills.append({"skill": "connect", "port": port, "align_mm": round(miss, 2),
                                    "align_deg": round(ang, 2), "engaged": False, "reason": "marker not found"})
                s.skill = "connect failed"
                return {"align_mm": round(miss, 2), "align_deg": round(ang, 2), "motion_s": round(s.t - t0, 2)}
            est = np.array([true[0], est[1], est[2]])   # axial error is taken up by the approach, as in uniform mode
            if self.relook:                             # second look from the standoff, just before going in
                est2, info2 = self._look(port, est - [STANDOFF, 0, 0])
                self.skills.append({"skill": "relook", "port": port, **info2})
                if est2 is not None:
                    est = np.array([true[0], est2[1], est2[2]])
            s.skill = "connect"
        else:
            est = true + self._err() * np.array([0, 1, 1])
        try:
            s.move_to(est - [STANDOFF, 0, 0], speed=0.15)
            s.move_to(est, speed=0.03, settle_s=2.5)
            if self.preload:
                s.take_up_play(self.comp_deg)
        except SkillError as e:                    # report where the nose actually is; the limit check fails it
            self.skills.append({"skill": "connect_motion_error", "port": port, "error": str(e)})
        s.settle(0.2)
        miss = float(np.linalg.norm(s.tcp_pos() - true)) * 1000
        ang = float(np.degrees(np.arccos(np.clip(s.tool_axis() @ A_FWD, -1, 1))))
        engaged = miss <= ALIGN_MM and ang <= ALIGN_DEG
        if engaged:
            s.dock(True)
            s.settle(0.3)
        self.port = port if engaged else None
        self.skills.append({"skill": "connect", "port": port, "align_mm": round(miss, 2), "align_deg": round(ang, 2),
                            "engaged": engaged, "t0": round(t0, 2), "t1": round(s.t, 2)})
        s.skill = "docked" if engaged else "connect failed"
        return {"align_mm": round(miss, 2), "align_deg": round(ang, 2), "motion_s": round(s.t - t0, 2)}

    def disconnect(self, port: int) -> dict:
        s, t0 = self.sim, self.sim.t
        s.skill = "disconnect"
        s.dock(False)
        back = s.tcp_pos() - [STANDOFF, 0, 0]
        back[1:] = self.true_mate(port)[1:]        # retract straight out along the port axis
        s.move_to(back, speed=0.03)
        self.port = None
        self.skills.append({"skill": "disconnect", "port": port, "t0": round(t0, 2), "t1": round(s.t, 2)})
        s.skill = "idle"
        return {"motion_s": round(s.t - t0, 2)}

    def park(self) -> dict:
        s, t0 = self.sim, self.sim.t
        s.skill = "park"
        s.move_to(READY, speed=0.15)
        s.skill = "parked"
        return {"motion_s": round(s.t - t0, 2)}

    def dwell(self, seconds: float) -> None:
        self.sim.settle(seconds)

    def summary(self) -> dict:
        return {"name": self.name, "simulated": True, "physics": "MuJoCo",
                "arm": "SO-ARM 101 (Menagerie robotstudio_so101)", "motion_s": round(self.sim.t, 1),
                "servo_model": {"backlash_deg": round(float(np.degrees(2 * self.sim.half_play)), 3),
                                "latency_ticks": self.sim.latency_ticks, "control_dt_s": CONTROL_DT,
                                "joint_reading": f"{self.sim.encoder} side of the play",
                                "source": "assumed, not yet identified on the real arm"},
                "port_detection": ("wrist camera, ArUco markers, rendered images" if self.detect == "camera"
                                   else f"truth plus uniform error up to {self.detect_err * 1000:g} mm per axis"),
                "skills": self.skills}
