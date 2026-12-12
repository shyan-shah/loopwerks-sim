"""How good does port detection have to be? Connect success on the SO-101 model against marker detection error.

SIMULATION ONLY. For each detection error bound, the commanded port position gets a seeded uniform error up to
that bound on the two axes across the approach (height and side). The arm then approaches under physics and the
connect is judged against the 4 mm / 3 deg engage tolerance. The result is a requirement for the camera and
marker pipeline on desktop rig v0, not a measurement of it.

Each bound is run twice: with an ideal servo (encoder rounding only) and with the assumed servo model (gear
backlash and one tick of bus latency, see sim/so101_rack.py). Both servo figures are assumptions until
hw/sysid.py has been run on the real arm.

    python -m scripts.tolerance_sweep                  # writes demo/so101_tolerance_sweep.md and .json
    python -m scripts.tolerance_sweep --trials 10      # quicker
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sim.so101_rack import ALIGN_DEG, ALIGN_MM, BACKLASH_DEG, LATENCY_TICKS, So101RackArm

ROOT = Path(__file__).resolve().parent.parent
SERVOS = {"ideal": dict(backlash_deg=0.0, latency_ticks=0),
          "servo_model": dict(backlash_deg=BACKLASH_DEG, latency_ticks=LATENCY_TICKS)}


def sweep(bounds_mm, trials: int, seed: int = 11, backlash_deg: float = 0.0, latency_ticks: int = 0) -> list[dict]:
    rows = []
    for b in bounds_mm:
        arm = So101RackArm(seed=seed, detect_err=b / 1000, backlash_deg=backlash_deg, latency_ticks=latency_ticks)
        misses, ok = [], 0
        for k in range(trials):
            port = 1 + k % 4
            r = arm.connect(port)
            if arm.port is not None:
                arm.disconnect(port)
            else:                                    # not engaged: back off and start again from ready
                arm.park()
            misses.append(r["align_mm"])
            ok += r["align_mm"] <= ALIGN_MM and r["align_deg"] <= ALIGN_DEG
        rows.append({"detect_err_mm": b, "trials": trials, "engaged": ok, "success_pct": round(100 * ok / trials, 1),
                     "miss_mm_median": round(float(np.median(misses)), 2),
                     "miss_mm_p95": round(float(np.percentile(misses, 95)), 2),
                     "miss_mm_max": round(float(max(misses)), 2)})
        print(rows[-1])
    return rows


CAMERA_CASES = {"ideal": dict(backlash_deg=0.0, latency_ticks=0),
                "servo_model_motor_encoder": dict(backlash_deg=BACKLASH_DEG, latency_ticks=LATENCY_TICKS,
                                                  encoder="motor"),
                "servo_model_output_encoder": dict(backlash_deg=BACKLASH_DEG, latency_ticks=LATENCY_TICKS,
                                                   encoder="output"),
                "servo_model_motor_encoder_relook_preload": dict(backlash_deg=BACKLASH_DEG,
                                                                 latency_ticks=LATENCY_TICKS, encoder="motor",
                                                                 relook=True, preload=True),
                "servo_model_output_encoder_relook_preload": dict(backlash_deg=BACKLASH_DEG,
                                                                  latency_ticks=LATENCY_TICKS, encoder="output",
                                                                  relook=True, preload=True)}


def camera_trials(trials: int, seed: int = 11, offset_mm: float = 5.0, backlash_deg: float = 0.0,
                  latency_ticks: int = 0, encoder: str = "motor", relook: bool = False,
                  preload: bool = False) -> dict:
    """Wrist camera detection instead of a drawn error. Each trial moves the whole manifold off its nominal place by a
    seeded uniform offset up to offset_mm per axis, so the nominal layout alone would miss; the camera has to find it."""
    rng = np.random.default_rng(seed)
    errs, misses, ok, seen = [], [], 0, 0
    for k in range(trials):
        off = rng.uniform(-offset_mm, offset_mm, 3) / 1000
        arm = So101RackArm(seed=seed + k, detect="camera", manifold_offset=off, backlash_deg=backlash_deg,
                           latency_ticks=latency_ticks, encoder=encoder, relook=relook, preload=preload)
        port = 1 + k % 4
        r = arm.connect(port)
        loc = [s for s in arm.skills if s["skill"] in ("locate", "relook")][-1]   # the estimate actually used
        if "detect_err_mm" in loc:
            seen += 1
            errs.append(np.abs(loc["detect_err_mm"][1:]))        # the two axes across the approach
        misses.append(r["align_mm"])
        ok += r["align_mm"] <= ALIGN_MM and r["align_deg"] <= ALIGN_DEG
    e = np.array(errs) if errs else np.zeros((1, 2))
    row = {"trials": trials, "manifold_offset_mm": offset_mm, "marker_found": seen, "engaged": ok,
           "success_pct": round(100 * ok / trials, 1),
           "detect_err_mm_median": round(float(np.median(e.max(axis=1))), 2),
           "detect_err_mm_p95": round(float(np.percentile(e.max(axis=1), 95)), 2),
           "miss_mm_median": round(float(np.median(misses)), 2),
           "miss_mm_p95": round(float(np.percentile(misses, 95)), 2), "miss_mm_max": round(float(max(misses)), 2)}
    print(row)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--out", default=str(ROOT / "demo"))
    ap.add_argument("--camera-only", action="store_true", help="run only the wrist camera rows")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cam = {name: {"servo": kw, **camera_trials(a.trials, **kw)} for name, kw in CAMERA_CASES.items()}
    (out / "so101_camera_detection.json").write_text(json.dumps(cam, indent=2))
    sm = SERVOS["servo_model"]
    lines = ["# SO-101 wrist camera port detection (SIMULATION)", "",
             f"ArUco marker (DICT_4X4_50, 16 mm) beside each port; 640 x 480 wrist camera image rendered by MuJoCo with "
             "light pixel noise; cv2.aruco and solvePnP; camera pose from forward kinematics of the encoder readings. "
             f"Each of {a.trials} trials shifts the manifold by a uniform offset up to 5 mm per axis from its nominal "
             "place. Not modelled: lens distortion, blur, glare, hand-eye calibration error. Detection error is the "
             "larger of the two axes across the approach. Joint reading: motor side means the host cannot see the "
             "gear play, so the camera pose it computes carries it; output side means it reads the link, as an "
             "encoder on the servo output shaft would. In both, the link still stops short by the play.", "",
             "| Servo | Marker found | Connect success | Detection error median (mm) | Detection error p95 (mm) | "
             "Miss median (mm) | Miss p95 (mm) | Miss max (mm) |", "|---|---|---|---|---|---|---|---|"]
    for name, r in cam.items():
        label = "ideal" if name == "ideal" else (f"{sm['backlash_deg']} deg backlash, {sm['latency_ticks']} tick "
                                                 f"latency, joint reading on the {r['servo']['encoder']} side")
        if r["servo"].get("relook"):
            label += ", second look from the standoff and play taken up from one side"
        lines.append(f"| {label} | {r['marker_found']}/{r['trials']} | {r['success_pct']} % | {r['detect_err_mm_median']} "
                     f"| {r['detect_err_mm_p95']} | {r['miss_mm_median']} | {r['miss_mm_p95']} | {r['miss_mm_max']} |")
    (out / "so101_camera_detection.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if a.camera_only:
        return
    bounds = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0]
    res = {}
    for name, kw in SERVOS.items():
        print(name, kw)
        res[name] = {"servo": kw, "rows": sweep(bounds, a.trials, **kw)}
    (out / "so101_tolerance_sweep.json").write_text(json.dumps(res, indent=2))
    sm = SERVOS["servo_model"]
    lines = ["# SO-101 connect success against port detection error (SIMULATION)", "",
             f"Uniform detection error up to the bound on height and side; engage tolerance {ALIGN_MM:g} mm and "
             f"{ALIGN_DEG:g} deg; {a.trials} connects per row across the 4 ports; encoder quantised to 4096 counts per "
             f"turn. Ideal servo: no backlash, no bus delay. Servo model: {sm['backlash_deg']} deg backlash per joint "
             f"and {sm['latency_ticks']} control tick (10 ms) of bus latency, both assumed until measured.", "",
             "| Detection error bound (mm) | Success, ideal servo | Miss p95, ideal (mm) | Success, servo model | "
             "Miss median, servo model (mm) | Miss p95, servo model (mm) | Miss max, servo model (mm) |",
             "|---|---|---|---|---|---|---|"]
    for i, ri in enumerate(res["ideal"]["rows"]):
        rs = res["servo_model"]["rows"][i]
        lines.append(f"| {ri['detect_err_mm']} | {ri['success_pct']} % | {ri['miss_mm_p95']} | {rs['success_pct']} % | "
                     f"{rs['miss_mm_median']} | {rs['miss_mm_p95']} | {rs['miss_mm_max']} |")
    (out / "so101_tolerance_sweep.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
