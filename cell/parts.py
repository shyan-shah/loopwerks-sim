"""Part catalogue, recipe library and the demo part streams.

Everything here is illustrative demo data. The maker is fictional. The limits are example values a maker
might set for an end-of-line check; they are not taken from any standard.
"""
from __future__ import annotations

MAKER = "Northwind Thermal (fictional)"
LIMITS_NOTE = "Illustrative limits set for this demo. Not taken from a standard."

# part_number -> spec the maker would hold for the part
PARTS: dict[str, dict] = {
    "CP-1400": {"family": "cold_plate", "description": "Single-phase cold plate, copper, skived fins, G1/4 ports",
                "max_operating_pressure_bar": 5.0, "rated_flow_lpm": 1.5, "nominal_dp_kpa": 12.0},
    "MF-0612": {"family": "manifold", "description": "Rack manifold, 6 branch ports",
                "max_operating_pressure_bar": 6.0, "rated_flow_lpm": 9.0, "nominal_dp_kpa": 8.0, "branches": 6},
    "QD-08": {"family": "quick_disconnect", "description": "Quick disconnect pair, 8 mm bore",
              "max_operating_pressure_bar": 6.0, "rated_flow_lpm": 8.0, "nominal_dp_kpa": 15.0},
}

# recipe library: what the cell is allowed to run for each part family
RECIPES: dict[str, dict] = {
    "R-CP-01": {"rev": "A", "status": "superseded", "family": "cold_plate",
                "title": "Cold plate end-of-line check (old revision)",
                "tests": [{"test": "pressure_decay", "pressure_factor": 1.1, "stabilise_s": 10, "measure_s": 15,
                           "max_drop_kpa": 0.5},
                          {"test": "flow_dp", "tolerance_pct": 15, "dwell_s": 25}]},
    "R-CP-02": {"rev": "B", "status": "released", "family": "cold_plate",
                "title": "Cold plate end-of-line check",
                "tests": [{"test": "pressure_decay", "pressure_factor": 1.5, "stabilise_s": 20, "measure_s": 30,
                           "max_drop_kpa": 0.5},
                          {"test": "flow_dp", "tolerance_pct": 15, "dwell_s": 25}]},
    "R-MF-01": {"rev": "A", "status": "released", "family": "manifold",
                "title": "Manifold end-of-line check",
                "tests": [{"test": "pressure_decay", "pressure_factor": 1.5, "stabilise_s": 30, "measure_s": 40,
                           "max_drop_kpa": 0.8},
                          {"test": "flow_balance", "max_branch_deviation_pct": 10, "dwell_s": 40}]},
    "R-QD-01": {"rev": "A", "status": "released", "family": "quick_disconnect",
                "title": "Quick disconnect end-of-line check",
                "tests": [{"test": "pressure_decay", "pressure_factor": 1.5, "stabilise_s": 15, "measure_s": 25,
                           "max_drop_kpa": 0.4},
                          {"test": "qd_cycling", "cycles": 20, "force_window_n": [40, 90], "max_spill_ml": 0.05,
                           "cycle_s": 6},
                          {"test": "flow_dp", "tolerance_pct": 15, "dwell_s": 20}]},
}

TEST_LABELS = {"pressure_decay": "Pressure decay", "flow_dp": "Flow and pressure drop",
               "flow_balance": "Flow balance across branches", "qd_cycling": "Connect and disconnect cycling"}


def recipes_for(part_number: str) -> dict:
    """Candidate recipes for a part number. Unknown part numbers return no candidates."""
    part = PARTS.get(part_number)
    if part is None:
        return {"part_number": part_number, "in_catalogue": False, "candidates": [],
                "note": "Part number is not in the maker's catalogue for this line."}
    cands = [{"recipe_id": rid, "rev": r["rev"], "status": r["status"], "title": r["title"],
              "tests": [t["test"] for t in r["tests"]]}
             for rid, r in RECIPES.items() if r["family"] == part["family"]]
    return {"part_number": part_number, "in_catalogue": True, "family": part["family"],
            "description": part["description"], "candidates": cands}


def concrete_recipe(part_number: str, recipe_id: str) -> dict:
    """Turn a library recipe into concrete set points and limits for one part number."""
    if part_number not in PARTS:
        raise ValueError(f"Unknown part number '{part_number}'")
    if recipe_id not in RECIPES:
        raise ValueError(f"Unknown recipe '{recipe_id}'. Known: {sorted(RECIPES)}")
    part, rec = PARTS[part_number], RECIPES[recipe_id]
    if rec["family"] != part["family"]:
        raise ValueError(f"Recipe {recipe_id} is for {rec['family']} parts; {part_number} is a {part['family']}")
    mop, flow, dp = part["max_operating_pressure_bar"], part["rated_flow_lpm"], part["nominal_dp_kpa"]
    tests = []
    for t in rec["tests"]:
        if t["test"] == "pressure_decay":
            tests.append({"test": "pressure_decay", "medium": "dry air",
                          "test_pressure_bar": round(mop * t["pressure_factor"], 2),
                          "stabilise_s": t["stabilise_s"], "measure_s": t["measure_s"],
                          "limit": {"max_drop_kpa": t["max_drop_kpa"]}})
        elif t["test"] == "flow_dp":
            tol = t["tolerance_pct"] / 100
            tests.append({"test": "flow_dp", "medium": "water", "flow_lpm": flow, "dwell_s": t["dwell_s"],
                          "limit": {"dp_min_kpa": round(dp * (1 - tol), 2), "dp_max_kpa": round(dp * (1 + tol), 2)}})
        elif t["test"] == "flow_balance":
            tests.append({"test": "flow_balance", "medium": "water", "flow_lpm": flow, "dwell_s": t["dwell_s"],
                          "branches": part["branches"],
                          "limit": {"max_branch_deviation_pct": t["max_branch_deviation_pct"]}})
        elif t["test"] == "qd_cycling":
            tests.append({"test": "qd_cycling", "cycles": t["cycles"], "cycle_s": t["cycle_s"],
                          "limit": {"force_min_n": t["force_window_n"][0], "force_max_n": t["force_window_n"][1],
                                    "max_spill_ml": t["max_spill_ml"]}})
    return {"part_number": part_number, "recipe_id": recipe_id, "rev": rec["rev"], "status": rec["status"],
            "title": rec["title"], "family": rec["family"], "tests": tests, "limits_note": LIMITS_NOTE}


def _run(prefix: str, part_number: str, n: int, defects: dict[int, str], start: int = 1) -> list[dict]:
    return [{"serial": f"{prefix}-{i:03d}", "part_number": part_number, "defect": defects.get(i)}
            for i in range(start, start + n)]


def streams() -> dict[str, dict]:
    """Demo part streams. Defects are planted so the same parts fail on every run."""
    shift = (_run("CP", "CP-1400", 10, {4: "seal_not_seated", 7: "leak"})
             + [{"serial": "CP-011", "part_number": "CP-1400-B", "defect": None}]
             + _run("MF", "MF-0612", 5, {3: "blocked_branch"})
             + _run("QD", "QD-08", 8, {5: "high_connect_force"}))
    short = _run("QD", "QD-08", 5, {2: "high_connect_force"}) + _run("CP", "CP-1400", 3, {2: "leak"})
    sim6 = _run("CP", "CP-1400", 4, {3: "leak"}) + _run("QD", "QD-08", 2, {2: "high_connect_force"})
    return {
        "shift": {"title": "Mixed shift, 24 parts (demo case)",
                  "spec": {"maker": MAKER, "line": "Line 2, end of line", "works_order": "WO-2611-A",
                           "expected": {"CP-1400": 10, "CP-1400-B": 1, "MF-0612": 5, "QD-08": 8},
                           "stream": "shift", "seed": 2611,
                           "notes": "Mixed shift. One tote carries a label for a part number the line has not "
                                    "released a recipe for."}, "parts": shift},
        "short": {"title": "Short run, 8 parts",
                  "spec": {"maker": MAKER, "line": "Line 2, end of line", "works_order": "WO-2611-B",
                           "expected": {"QD-08": 5, "CP-1400": 3}, "stream": "short", "seed": 2612, "notes": ""},
                  "parts": short},
        "sim6": {"title": "MuJoCo cell, 6 parts (physics simulation)",
                 "spec": {"maker": MAKER, "line": "Line 2, end of line", "works_order": "WO-2611-S",
                          "expected": {"CP-1400": 4, "QD-08": 2}, "stream": "sim6", "seed": 2611,
                          "executor": "mujoco",
                          "notes": "Six parts on the MuJoCo cell. A simulated arm does the handling. Test results "
                                   "come from the test models, not from the MuJoCo physics."}, "parts": sim6},
    }


def check_works_order(spec: dict) -> dict:
    """Deterministic works order check: required fields, stream exists, counts match the stream."""
    issues = []
    for f in ("maker", "line", "works_order", "stream"):
        if not spec.get(f):
            issues.append({"field": f, "severity": "error", "message": f"{f} is missing."})
    all_streams = streams()
    parts = all_streams.get(spec.get("stream", ""), {}).get("parts")
    if spec.get("stream") and parts is None:
        issues.append({"field": "stream", "severity": "error",
                       "message": f"No part stream '{spec['stream']}'. Known: {sorted(all_streams)}."})
    counts: dict[str, int] = {}
    for p in parts or []:
        counts[p["part_number"]] = counts.get(p["part_number"], 0) + 1
    expected = spec.get("expected") or {}
    if parts is not None and expected and expected != counts:
        issues.append({"field": "expected", "severity": "error",
                       "message": f"Works order expects {expected} but the stream holds {counts}."})
    unknown = sorted(pn for pn in counts if pn not in PARTS)
    for pn in unknown:
        issues.append({"field": "expected", "severity": "warning",
                       "message": f"{pn} is not in the catalogue. Parts with this number will be held, not tested."})
    return {"accepted": not any(i["severity"] == "error" for i in issues), "issues": issues,
            "part_counts": counts, "total_parts": sum(counts.values()), "unknown_part_numbers": unknown,
            "distinct_part_numbers": len(counts)}
