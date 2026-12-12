"""Port detection from the SO-101 wrist camera with ArUco markers. SIMULATION ONLY.

Each manifold port has a printed ArUco marker (DICT_4X4_50, id = port number) on a bracket beside it, at a known
offset from the port's coupling face. The wrist camera image is rendered by MuJoCo, the markers are found with
cv2.aruco, and each marker's pose comes from solvePnP. The camera pose in the base frame comes from forward
kinematics of the encoder readings, as it would on the real arm, so gear backlash shows up as detection error.

What this does not model, stated plainly: lens distortion, motion blur, exposure and glare, a printed marker that
is not flat, and hand-eye calibration error (the camera mount pose is taken from the model as exact). Rendered images
are cleaner than a real webcam's; a little pixel noise is added, nothing more. The real figure comes from the rig.
"""
from __future__ import annotations

import cv2
import mujoco
import numpy as np

DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
MARKER = 0.016                  # black square edge, metres (print at 16 mm)
BITS_PX = 10                    # texture pixels per marker bit
QUIET_BITS = 1                  # white margin around the black square, in bits
CV_FROM_MJ = np.diag([1.0, -1.0, -1.0])   # MuJoCo cameras look down -z with y up; OpenCV looks down +z with y down


def marker_rgb(marker_id: int) -> np.ndarray:
    """Marker image with its white quiet zone, as an RGB uint8 texture."""
    n = 6 * BITS_PX                                     # 4x4 bits plus a 1 bit black border each side
    img = cv2.aruco.generateImageMarker(DICT, marker_id, n, borderBits=1)
    q = QUIET_BITS * BITS_PX
    img = cv2.copyMakeBorder(img, q, q, q, q, cv2.BORDER_CONSTANT, value=255)
    return np.ascontiguousarray(np.repeat(img[:, :, None], 3, axis=2))


def plate_half() -> float:
    """Half edge of the white plate that carries the marker, so the black square is exactly MARKER."""
    return MARKER / 2 * (6 + 2 * QUIET_BITS) / 6


def add_marker(spec: mujoco.MjSpec, body, marker_id: int, pos) -> None:
    """A thin plate facing -x (towards the arm) with the marker texture on it."""
    rgb = np.ascontiguousarray(marker_rgb(marker_id)[:, ::-1])   # MuJoCo maps a box's -x face mirrored
    name = f"aruco{marker_id}"
    t = spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, width=rgb.shape[1], height=rgb.shape[0],
                         nchannel=3)
    t.data = rgb.tobytes()
    mat = spec.add_material(name=name)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
    h = plate_half()
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(pos), size=[0.0005, h, h], material=name,
                  contype=0, conaffinity=0)


def intrinsics(model: mujoco.MjModel, camera: str, width: int, height: int) -> np.ndarray:
    """Pinhole camera matrix from the MuJoCo camera's vertical field of view (square pixels, no distortion)."""
    fovy = np.radians(model.cam_fovy[model.camera(camera).id])
    f = height / 2 / np.tan(fovy / 2)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])


def detect(rgb: np.ndarray) -> dict[int, np.ndarray]:
    """Marker id -> 4x2 corner pixels (top left, top right, bottom right, bottom left of the marker)."""
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(DICT, params)
    corners, ids, _ = det.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)}


def marker_centres(rgb: np.ndarray, K: np.ndarray, cam_pos: np.ndarray, cam_xmat: np.ndarray) -> dict[int, dict]:
    """Marker id -> centre in the base frame, from one image and the camera pose (MuJoCo convention)."""
    s = MARKER / 2
    obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], dtype=np.float64)
    out = {}
    R_world_cv = cam_xmat.reshape(3, 3) @ CV_FROM_MJ
    for mid, c in detect(rgb).items():
        ok, rvec, tvec = cv2.solvePnP(obj, c.astype(np.float64), K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            continue
        px = float(np.linalg.norm(c[0] - c[2]))           # diagonal in pixels, a rough quality figure
        out[mid] = {"centre": cam_pos + R_world_cv @ tvec.ravel(), "range_m": float(np.linalg.norm(tvec)),
                    "diag_px": round(px, 1)}
    return out


def add_noise(rgb: np.ndarray, rng: np.random.Generator, sigma: float = 2.0) -> np.ndarray:
    return np.clip(rgb.astype(np.float32) + rng.normal(0, sigma, rgb.shape), 0, 255).astype(np.uint8)
