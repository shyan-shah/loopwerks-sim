"""MuJoCo scene for the Loopwerks robot test cell. Simulation only: no hardware exists.

The arm is the Flexiv Rizon 4 model from MuJoCo Menagerie (Apache-2.0, see sim/models/flexiv_rizon4/LICENSE),
loaded unmodified. The gripper, parts, trays and fixture are built here in code. All dimensions are metres.
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

ARM_XML = Path(__file__).resolve().parent / "models" / "flexiv_rizon4" / "flexiv_rizon4.xml"

CYAN = [0.302, 0.882, 1.0, 1.0]          # #4DE1FF, the one accent
DARK = [0.07, 0.075, 0.085, 1.0]
GRAPHITE = [0.13, 0.14, 0.16, 1.0]
STEEL = [0.34, 0.36, 0.40, 1.0]
COPPER = [0.78, 0.46, 0.26, 1.0]
PALE = [0.80, 0.82, 0.86, 1.0]

# --- layout -----------------------------------------------------------------------------------------------
PED_H = 0.030                             # pedestal height in trays and fixture
PLATE = dict(lx=0.080, ly=0.050, lz=0.016, mass=0.25, port_dx=0.024)
QD = dict(l=0.026, h=0.036, mass=0.08)    # square grip body of a quick disconnect plug
CONN = dict(l=0.024, h=0.030, mass=0.05)  # coolant connector on the fixture

INFEED = {  # serial slot -> centre of the part's resting place (x, y)
    "P1": (0.34, 0.28), "P2": (0.34, 0.39), "P3": (0.46, 0.28), "P4": (0.46, 0.39),
    "Q1": (0.57, 0.28), "Q2": (0.57, 0.38),
}
PASS = {
    "P1": (0.34, -0.28), "P2": (0.34, -0.39), "P3": (0.46, -0.28), "P4": (0.46, -0.39),
    "Q1": (0.57, -0.28), "Q2": (0.57, -0.38),
}
QUARANTINE = {"plate": (0.17, -0.38), "qd": (0.17, -0.47)}
FIXTURE_XY = (0.50, 0.05)                 # plate nest centre
QD_SOCKET_XY = (0.50, -0.10)
DOCKS = {"A": (0.62, -0.005), "B": (0.62, 0.105)}   # where the two coolant connectors park
FIX_H = 0.050                             # fixture pedestal height
SOCKET_H = 0.050

G = mujoco.mjtGeom
VIS = dict(contype=0, conaffinity=0)      # visual only


def _box(body, name, pos, size, rgba, **kw):
    return body.add_geom(name=name, type=G.mjGEOM_BOX, pos=pos, size=size, rgba=rgba, **kw)


def _cyl(body, name, pos, radius, half, rgba, **kw):
    return body.add_geom(name=name, type=G.mjGEOM_CYLINDER, pos=pos, size=[radius, half, 0], rgba=rgba, **kw)


def _position(spec, name, joint, kp, kv, frc, ctrl):
    a = spec.add_actuator(name=name, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT)
    a.set_to_position(kp=kp, kv=kv)
    a.forcelimited, a.forcerange = True, [-frc, frc]
    a.ctrllimited, a.ctrlrange = True, ctrl
    return a


def _gripper(spec):
    """Parallel-jaw gripper on the Rizon flange: two fingers on slide joints, one position actuator each."""
    flange = spec.body("link7").add_body(name="gripper", pos=[0, 0, 0.081], gravcomp=1)
    _box(flange, "palm", [0, 0, 0.016], [0.022, 0.062, 0.016], GRAPHITE, mass=0.35)
    _box(flange, "palm_accent", [0.0225, 0, 0.016], [0.0006, 0.05, 0.003], CYAN, **VIS)
    for side, sgn in (("l", 1), ("r", -1)):
        f = flange.add_body(name=f"finger_{side}", pos=[0, sgn * 0.050, 0.032], gravcomp=1)
        f.add_joint(name=f"finger_{side}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, -sgn, 0], range=[0, 0.045],
                    damping=8, armature=0.05)
        _box(f, f"finger_{side}_body", [0, sgn * 0.004, 0.035], [0.011, 0.004, 0.035], STEEL, mass=0.06,
             contype=0, conaffinity=0)
        _box(f, f"pad_{side}", [0, -sgn * 0.0015, 0.052], [0.010, 0.0015, 0.016], DARK, mass=0.01,
             friction=[1.6, 0.02, 0.0005], condim=4, solref=[0.004, 1], priority=1)
        _position(spec, f"finger_{side}", f"finger_{side}", kp=900, kv=30, frc=28, ctrl=[0, 0.045])
    flange.add_site(name="tcp", pos=[0, 0, 0.032 + 0.052], size=[0.004, 0.004, 0.004], rgba=[0, 0, 0, 0])
    return flange


def _pedestal(body, name, x, y, h, lx, ly, rgba=GRAPHITE):
    """A raised pad narrower than the part, so the fingers can reach down past the part's sides."""
    _box(body, name, [x, y, h / 2], [lx / 2, ly / 2, h / 2], rgba)


def _plate_nest(body, name, x, y, h, stops=True, lead_in=False):
    _pedestal(body, f"{name}_ped", x, y, h, PLATE["lx"] - 0.004, PLATE["ly"] - 0.016)
    if not stops:
        return
    gap = PLATE["lx"] / 2 + (0.003 if lead_in else 0.002)
    for i, sgn in enumerate((1, -1)):
        _box(body, f"{name}_stop{i}", [x + sgn * (gap + 0.004), y, h + 0.004], [0.004, 0.012, 0.004], STEEL)
        if lead_in:  # sloped guide above the stop, to funnel the plate in along x
            g = _box(body, f"{name}_guide{i}", [x + sgn * (gap + 0.0065), y, h + 0.011], [0.005, 0.012, 0.002], STEEL)
            g.quat = [np.cos(sgn * 0.35), 0, np.sin(sgn * 0.35), 0]


def _pocket(body, name, x, y, h, inner, depth=0.006, rgba=STEEL, clearance=0.0012):
    """A shallow square pocket on a post: locates a square-bodied connector or plug."""
    _pedestal(body, f"{name}_post", x, y, h, inner + 0.010 + 2 * clearance, inner + 0.010 + 2 * clearance)
    w, half = 0.003, inner / 2 + clearance
    for i, (dx, dy, sx, sy) in enumerate(((half + w / 2, 0, w / 2, half + w), (-half - w / 2, 0, w / 2, half + w),
                                          (0, half + w / 2, half, w / 2), (0, -half - w / 2, half, w / 2))):
        _box(body, f"{name}_wall{i}", [x + dx, y + dy, h + depth / 2], [sx, sy, depth / 2], rgba)


def _free_body(spec, name, pos):
    b = spec.worldbody.add_body(name=name, pos=pos)
    b.add_freejoint(name=name)
    return b


def build_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(ARM_XML))
    spec.modelname = "loopwerks_cell"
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
    for mat in spec.materials:            # darker arm to suit the brand, same geometry
        if mat.name == "robot":
            mat.rgba = [0.16, 0.17, 0.19, 1]
        elif mat.name == "cover":
            mat.rgba = [0.86, 0.88, 0.91, 1]
    _gripper(spec)

    w = spec.worldbody
    w.add_light(name="key", pos=[0.2, -0.8, 1.6], dir=[0.15, 0.45, -0.9], diffuse=[0.75, 0.78, 0.82],
                specular=[0.25, 0.25, 0.25], castshadow=True)
    w.add_light(name="fill", pos=[0.9, 0.9, 1.2], dir=[-0.4, -0.6, -0.7], diffuse=[0.22, 0.26, 0.30],
                specular=[0.05, 0.05, 0.05], castshadow=False)
    _box(w, "floor", [0.3, 0, -0.52], [4, 4, 0.01], [0.02, 0.022, 0.026, 1], **VIS)
    _box(w, "table", [0.32, 0, -0.02], [0.47, 0.62, 0.02], DARK)
    _box(w, "table_edge", [0.32, -0.6205, -0.02], [0.47, 0.0006, 0.004], CYAN, **VIS)
    _box(w, "table_leg", [0.32, 0, -0.28], [0.40, 0.55, 0.24], [0.045, 0.048, 0.055, 1], **VIS)
    _cyl(w, "base_plinth", [0, 0, 0.002], 0.085, 0.002, GRAPHITE, **VIS)

    # infeed tray
    _box(w, "infeed_base", [0.455, 0.335, 0.003], [0.165, 0.115, 0.003], GRAPHITE)
    _box(w, "infeed_mark", [0.455, 0.4515, 0.0062], [0.165, 0.0015, 0.0003], CYAN, **VIS)
    for k in ("P1", "P2", "P3", "P4"):
        _plate_nest(w, f"in_{k}", *INFEED[k], PED_H)
    for k in ("Q1", "Q2"):
        _pocket(w, f"in_{k}", *INFEED[k], PED_H, QD["l"])

    # pass tray
    _box(w, "pass_base", [0.455, -0.335, 0.003], [0.165, 0.115, 0.003], GRAPHITE)
    for k in ("P1", "P2", "P3", "P4"):
        _plate_nest(w, f"out_{k}", *PASS[k], PED_H)
    for k in ("Q1", "Q2"):
        _pocket(w, f"out_{k}", *PASS[k], PED_H, QD["l"], depth=0.004, clearance=0.004)

    # quarantine bin: open box with a pale rim
    bx, by, bw, bd, bh = 0.17, -0.425, 0.075, 0.105, 0.040
    _box(w, "bin_floor", [bx, by, 0.002], [bw, bd, 0.002], [0.10, 0.10, 0.11, 1])
    for i, (dx, dy, sx, sy) in enumerate(((bw, 0, 0.003, bd), (-bw, 0, 0.003, bd), (0, bd, bw, 0.003),
                                          (0, -bd, bw, 0.003))):
        _box(w, f"bin_wall{i}", [bx + dx, by + dy, bh / 2], [sx, sy, bh / 2], [0.20, 0.20, 0.22, 1])
        _box(w, f"bin_rim{i}", [bx + dx, by + dy, bh + 0.001], [sx + 0.001, sy + 0.001, 0.001], PALE, **VIS)
    _pedestal(w, "bin_plate_ped", *QUARANTINE["plate"], 0.012, PLATE["lx"] - 0.004, PLATE["ly"] - 0.016)
    _pedestal(w, "bin_qd_ped", *QUARANTINE["qd"], 0.012, 0.04, 0.04)

    # test fixture: plate nest with lead-in, sliding clamp, connector docks, QD socket
    fx, fy = FIXTURE_XY
    _box(w, "fixture_base", [0.53, 0.0, 0.004], [0.13, 0.15, 0.004], GRAPHITE)
    _box(w, "fixture_accent", [0.53, -0.1505, 0.004], [0.13, 0.0006, 0.003], CYAN, **VIS)
    _plate_nest(w, "fix", fx, fy, FIX_H, lead_in=True)
    clamp = w.add_body(name="clamp", pos=[fx - PLATE["lx"] / 2 - 0.034, fy, FIX_H + PLATE["lz"] + 0.006])
    clamp.add_joint(name="clamp", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], range=[0, 0.030], damping=20,
                    armature=0.02)
    _box(clamp, "clamp_bar", [0, 0, 0], [0.012, 0.016, 0.003], STEEL, mass=0.08)
    _box(clamp, "clamp_tip", [0.0125, 0, 0], [0.0006, 0.016, 0.003], CYAN, **VIS)
    _box(w, "clamp_rail", [fx - PLATE["lx"] / 2 - 0.040, fy, (FIX_H + PLATE["lz"]) / 2], [0.010, 0.020,
                                                                                         (FIX_H + PLATE["lz"]) / 2],
         GRAPHITE)
    _position(spec, "clamp", "clamp", kp=600, kv=40, frc=20, ctrl=[0, 0.030])
    for k, (dx, dy) in DOCKS.items():
        _pocket(w, f"dock_{k}", dx, dy, FIX_H, CONN["l"])
    sx, sy = QD_SOCKET_XY
    _pedestal(w, "socket_post", sx, sy, SOCKET_H, 0.040, 0.040, STEEL)
    _cyl(w, "socket_ring", [sx, sy, SOCKET_H + 0.0005], 0.010, 0.0005, CYAN, **VIS)
    _cyl(w, "socket_bore", [sx, sy, SOCKET_H + 0.0008], 0.007, 0.0005, [0.01, 0.01, 0.01, 1], **VIS)
    w.add_site(name="socket", pos=[sx, sy, SOCKET_H + QD["h"] / 2])

    # parts
    grip = dict(friction=[1.2, 0.02, 0.0005], condim=4)
    for k in ("P1", "P2", "P3", "P4"):
        x, y = INFEED[k]
        b = _free_body(spec, f"part_{k}", [x, y, PED_H + PLATE["lz"] / 2 + 0.0005])
        _box(b, f"part_{k}_body", [0, 0, 0], [PLATE["lx"] / 2, PLATE["ly"] / 2, PLATE["lz"] / 2], COPPER,
             mass=PLATE["mass"], **grip)
        for i, sgn in enumerate((1, -1)):
            _cyl(b, f"part_{k}_port{i}", [sgn * PLATE["port_dx"], 0, PLATE["lz"] / 2 + 0.004], 0.006, 0.004, PALE,
                 **VIS)
            b.add_site(name=f"part_{k}_port{i}", pos=[sgn * PLATE["port_dx"], 0, PLATE["lz"] / 2 + CONN["h"] / 2])
    for k in ("Q1", "Q2"):
        x, y = INFEED[k]
        b = _free_body(spec, f"part_{k}", [x, y, PED_H + QD["h"] / 2 + 0.0005])
        _box(b, f"part_{k}_body", [0, 0, 0], [QD["l"] / 2, QD["l"] / 2, QD["h"] / 2], PALE, mass=QD["mass"], **grip)
        _box(b, f"part_{k}_band", [0, 0, 0.012], [QD["l"] / 2 + 0.0004, QD["l"] / 2 + 0.0004, 0.002], STEEL, **VIS)
    for k, (dx, dy) in DOCKS.items():
        b = _free_body(spec, f"conn_{k}", [dx, dy, FIX_H + CONN["h"] / 2 + 0.0005])
        _box(b, f"conn_{k}_body", [0, 0, 0], [CONN["l"] / 2, CONN["l"] / 2, CONN["h"] / 2], GRAPHITE,
             mass=CONN["mass"], **grip)
        _box(b, f"conn_{k}_band", [0, 0, 0.010], [CONN["l"] / 2 + 0.0004, CONN["l"] / 2 + 0.0004, 0.002], CYAN, **VIS)

    # welds: coolant connector onto a plate port, and QD plug onto the socket. All start inactive. The mated
    # pose is given explicitly (relpose), so engaging a weld never pulls a body across the cell.
    E = mujoco.mjtEq.mjEQ_WELD
    for k in ("P1", "P2", "P3", "P4"):
        for c, sgn in (("A", 1), ("B", -1)):
            e = spec.add_equality(name=f"weld_{k}_{c}", type=E, objtype=mujoco.mjtObj.mjOBJ_BODY,
                                  name1=f"part_{k}", name2=f"conn_{c}", active=False)
            e.data = [0, 0, 0, sgn * PLATE["port_dx"], 0, PLATE["lz"] / 2 + CONN["h"] / 2, 1, 0, 0, 0, 1, 0]
            e.solref = [0.006, 1]
    for k in ("Q1", "Q2"):
        e = spec.add_equality(name=f"weld_{k}_socket", type=E, objtype=mujoco.mjtObj.mjOBJ_BODY,
                              name1="world", name2=f"part_{k}", active=False)
        e.data = [0, 0, 0, sx, sy, SOCKET_H + QD["h"] / 2, 1, 0, 0, 0, 1, 0]
        e.solref = [0.006, 1]

    # cameras
    def cam(name, pos, target, fovy):
        c = w.add_camera(name=name, pos=pos, fovy=fovy)
        f = np.array(target, float) - np.array(pos, float)
        f /= np.linalg.norm(f)
        r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r)
        u = np.cross(r, f)
        q = np.zeros(4); mujoco.mju_mat2Quat(q, np.column_stack([r, u, -f]).flatten())
        c.quat = q
    cam("wide", [1.80, -0.70, 1.12], [0.30, 0.14, 0.35], 39)   # whole arm in frame for every pose in a shift
    cam("fixture", [0.92, -0.20, 0.36], [0.52, 0.03, 0.09], 32)
    cam("quarantine", [0.62, -0.92, 0.50], [0.24, -0.38, 0.06], 34)
    spec.add_key(name="ready", qpos=_ready_qpos(spec), ctrl=[0, -0.35, 0, 1.75, 0, 0.53, 0, 0, 0, 0])
    return spec


def _ready_qpos(spec):
    free = []
    for b in spec.worldbody.bodies:
        if b.name.startswith(("part_", "conn_")):
            free += list(b.pos) + [1, 0, 0, 0]
    # order in qpos follows body order in the tree: arm (7), fingers (2), clamp (1), then free bodies
    return [0, -0.35, 0, 1.75, 0, 0.53, 0, 0, 0, 0] + free


def build_model() -> mujoco.MjModel:
    return build_spec().compile()
