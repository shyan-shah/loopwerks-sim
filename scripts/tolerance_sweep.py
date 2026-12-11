"""How good does port detection have to be? Connect success on the SO-101 model against marker detection error.

SIMULATION ONLY. For each detection error bound, the commanded port position gets a seeded uniform error up to
that bound on the two axes across the approach (height and side). The arm then approaches under physics and the
connect is judged against the 4 mm / 3 deg engage tolerance. The result is a requirement for the camera and
marker pipeline on desktop rig v0, not a measurement of it.

    python -m scripts.tolerance_sweep                  # writes demo/so101_tolerance_sweep.md and .json
    python -m scripts.tolerance_sweep --trials 10      # quicker
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sim.so101_rack import ALIGN_MM, So101RackArm

ROOT = Path(__file__).resolve().parent.parent


def sweep(bounds_mm, trials: int, seed: int = 11) -> list[dict]:
    rows = []
    for b in bounds_mm:
        arm = So101RackArm(seed=seed, detect_err=b / 1000)
        misses, ok = [], 0
        for k in range(trials):
            port = 1 + k % 4
            r = arm.connect(port)
            if arm.port is not None:
                arm.disconnect(port)
            else:                                    # not engaged: back off and start again from ready
                arm.park()
            misses.append(r["align_mm"])
            ok += r["align_mm"] <= ALIGN_MM and r["align_deg"] <= 3.0
        rows.append({"detect_err_mm": b, "trials": trials, "engaged": ok, "success_pct": round(100 * ok / trials, 1),
                     "miss_mm_median": round(float(np.median(misses)), 2),
                     "miss_mm_p95": round(float(np.percentile(misses, 95)), 2),
                     "miss_mm_max": round(float(max(misses)), 2)})
        print(rows[-1])
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--out", default=str(ROOT / "demo"))
    a = ap.parse_args()
    rows = sweep([0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0], a.trials)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "so101_tolerance_sweep.json").write_text(json.dumps(rows, indent=2))
    lines = ["# SO-101 connect success against port detection error (SIMULATION)", "",
             "Uniform detection error up to the bound on height and side; engage tolerance 4 mm and 3 deg; "
             f"{a.trials} connects per row across the 4 ports; encoder quantised to 4096 counts per turn; no "
             "backlash or bus delay modelled.", "",
             "| Detection error bound (mm) | Engaged | Success | Miss median (mm) | Miss p95 (mm) | Miss max (mm) |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {r['detect_err_mm']} | {r['engaged']}/{r['trials']} | {r['success_pct']} % | {r['miss_mm_median']} | "
              f"{r['miss_mm_p95']} | {r['miss_mm_max']} |" for r in rows]
    (out / "so101_tolerance_sweep.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
