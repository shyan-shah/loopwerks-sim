"""Simulated robot and test rigs. No hardware exists: every value here is generated.

Pressure decay comes from the gas model in cell/leak_model.py, driven by a hidden leak size per part
(LEAK_MODEL=physics, the default). The older fault table model is kept as a fallback: set LEAK_MODEL=table, and
it is also used automatically if the gas model cannot run. Each result names the model that produced it.
Flow, flow balance and connect force results come from fault table models.

Results are deterministic for a given (seed, serial, attempt), so a run and its replay always agree.
Times are simulated cell seconds, not wall-clock time.
"""
from __future__ import annotations

import os
import random

from . import leak_model
from .parts import PARTS, TEST_LABELS

LEAK_MODELS = ("physics", "table")

CHANGEOVER_S = 240          # fixture and recipe change when the part number changes
LOAD_S, CONNECT_S, DISCONNECT_S, PLACE_S, RESEAT_S = 18, 10, 14, 12, 16


def _rng(seed: int, serial: str, attempt: int, test: str) -> random.Random:
    return random.Random(f"{seed}:{serial}:{attempt}:{test}")


def leak_model_name() -> str:
    """Which pressure decay model is asked for. Read from LEAK_MODEL at call time."""
    name = os.environ.get("LEAK_MODEL", "physics").strip().lower() or "physics"
    if name not in LEAK_MODELS:
        raise ValueError(f"LEAK_MODEL must be one of {', '.join(LEAK_MODELS)}, not '{name}'.")
    return name


def _pressure_decay(t: dict, entry: dict, seed: int, attempt: int, r: random.Random) -> dict:
    """Pressure decay from the gas model, or from the fault table if asked for or if the gas model fails."""
    note = ""
    if leak_model_name() == "physics":
        try:
            family = PARTS[entry["part_number"]]["family"]
            return leak_model.pressure_decay(t, entry, family, seed, attempt)
        except Exception as e:  # noqa: BLE001 - any failure of the gas model falls back to the table
            note = f"Gas model could not run ({type(e).__name__}: {e}). Fault table model used instead."
    res = _pressure_decay_table(t, r, entry.get("defect"), attempt)
    res["measured"]["leak_model"] = "table"
    if note:
        res["measured"]["leak_model_note"] = note
    return res


def _pressure_decay_table(t: dict, r: random.Random, defect: str | None, attempt: int) -> dict:
    """The old model: the drop is looked up from the planted defect. Kept as the fallback."""
    n = 7
    if defect == "leak":
        total, shape = 2.4 + r.uniform(-0.15, 0.15), "linear"
    elif defect == "seal_not_seated" and attempt == 1:
        total, shape = 1.1 + r.uniform(-0.1, 0.1), "front"
    else:
        total, shape = 0.12 + r.uniform(-0.05, 0.05), "linear"
    curve = []
    for i in range(n):
        x = i / (n - 1)
        frac = x if shape == "linear" else min(1.0, x * 3.2) ** 0.6
        curve.append(round(total * frac, 3))
    drop = curve[-1]
    limit = t["limit"]["max_drop_kpa"]
    first_third = curve[2] / drop if drop else 0.0
    signature = "front-loaded" if first_third > 0.7 else "steady"
    ok = drop <= limit
    return {"measured": {"drop_kpa": drop, "test_pressure_bar": t["test_pressure_bar"], "curve_kpa": curve,
                         "decay_signature": signature},
            "pass": ok, "duration_s": t["stabilise_s"] + t["measure_s"] + 12,
            "reason": "" if ok else f"Pressure dropped {drop:.2f} kPa in {t['measure_s']} s at "
                                    f"{t['test_pressure_bar']:g} bar; limit is {limit:g} kPa."}


def _flow_dp(t: dict, r: random.Random, defect: str | None, nominal: float) -> dict:
    dp = nominal * (1 + r.uniform(-0.04, 0.04)) * (1.38 if defect == "blocked_channel" else 1.0)
    dp = round(dp, 2)
    lo, hi = t["limit"]["dp_min_kpa"], t["limit"]["dp_max_kpa"]
    ok = lo <= dp <= hi
    return {"measured": {"dp_kpa": dp, "flow_lpm": t["flow_lpm"]}, "pass": ok, "duration_s": t["dwell_s"] + 14,
            "reason": "" if ok else f"Pressure drop {dp:g} kPa at {t['flow_lpm']:g} L/min is outside "
                                    f"{lo:g} to {hi:g} kPa."}


def _flow_balance(t: dict, r: random.Random, defect: str | None) -> dict:
    n = t["branches"]
    share = t["flow_lpm"] / n
    flows = [share * (1 + r.uniform(-0.03, 0.03)) for _ in range(n)]
    if defect == "blocked_branch":
        flows[3] *= 0.71
    mean = sum(flows) / n
    devs = [round((f - mean) / mean * 100, 1) for f in flows]
    worst = max(range(n), key=lambda i: abs(devs[i]))
    limit = t["limit"]["max_branch_deviation_pct"]
    ok = abs(devs[worst]) <= limit
    return {"measured": {"branch_flow_lpm": [round(f, 3) for f in flows], "branch_deviation_pct": devs,
                         "worst_branch": worst + 1, "worst_deviation_pct": devs[worst]},
            "pass": ok, "duration_s": t["dwell_s"] + 16,
            "reason": "" if ok else f"Branch {worst + 1} flow is {devs[worst]:+g} % from the mean; "
                                    f"limit is +/-{limit:g} %."}


def _qd_cycling(t: dict, r: random.Random, defect: str | None) -> dict:
    lim = t["limit"]
    forces, spills, failed_at = [], [], None
    for c in range(1, t["cycles"] + 1):
        f = 62 + r.uniform(-4, 4)
        if defect == "high_connect_force":
            f += max(0, c - 6) * 4.4
        forces.append(round(f, 1))
        spills.append(round(0.012 + r.uniform(0, 0.012), 3))
        if not (lim["force_min_n"] <= f <= lim["force_max_n"]):
            failed_at = c
            break
    ok = failed_at is None and max(spills) <= lim["max_spill_ml"]
    reason = ""
    if failed_at is not None:
        reason = (f"Connect force reached {forces[-1]:g} N on cycle {failed_at} of {t['cycles']}; window is "
                  f"{lim['force_min_n']:g} to {lim['force_max_n']:g} N.")
    return {"measured": {"cycles_completed": len(forces), "connect_force_n": forces,
                         "max_force_n": max(forces), "max_spill_ml": max(spills)},
            "pass": ok, "duration_s": len(forces) * t["cycle_s"] + 8, "reason": reason}


def run_test(t: dict, entry: dict, seed: int, attempt: int, nominal_dp_kpa: float) -> dict:
    """One test result from the deterministic test models. Never from the MuJoCo physics, whichever executor
    is in use. Pressure decay is computed by the gas model from the part's hidden leak size."""
    r = _rng(seed, entry["serial"], attempt, t["test"])
    defect = entry.get("defect")
    if t["test"] == "pressure_decay":
        return _pressure_decay(t, entry, seed, attempt, r)
    if t["test"] == "flow_dp":
        return _flow_dp(t, r, defect, nominal_dp_kpa)
    if t["test"] == "flow_balance":
        return _flow_balance(t, r, defect)
    return _qd_cycling(t, r, defect)


def run_attempt(entry: dict, recipe: dict, nominal_dp_kpa: float, seed: int, attempt: int, executor=None,
                on_item=None) -> dict:
    """Run one test attempt on one part through the cell executor. Stops at the first failed test, as a real
    cell would.

    The executor supplies the robot steps (load_part, connect, run_test, disconnect). The default executor only
    models their durations. Returns a timeline of robot steps and test results with simulated durations.
    on_item, if given, is called with each timeline item as soon as it is produced.
    """
    if executor is None:
        from .executor import MODELLED as executor
    serial = entry["serial"]
    timeline: list[dict] = []

    def add(item: dict) -> None:
        timeline.append(item)
        if on_item:
            on_item(item)

    def step(s: dict) -> None:
        add({"kind": "step", "actor": "robot", **s})

    if attempt == 1:
        step(executor.load_part(entry))
        step(executor.connect(entry))
    else:
        step(executor.reseat(entry))
    all_pass = True
    for t in recipe["tests"]:
        res = executor.run_test(entry, t, seed, attempt, nominal_dp_kpa)
        add({"kind": "test", "test": t["test"], "label": TEST_LABELS[t["test"]], "attempt": attempt,
             "limit": t["limit"], **res})
        if not res["pass"]:
            all_pass = False
            break
    step(executor.disconnect(entry))
    return {"serial": serial, "attempt": attempt, "pass": all_pass, "timeline": timeline,
            "duration_s": sum(x["duration_s"] for x in timeline)}
