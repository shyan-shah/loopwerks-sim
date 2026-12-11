"""Turn raw rig sensor traces into the measurements rig/sequence.py checks. Deterministic, no hardware needed.

These are the same formulas the simulated rig uses in rig/fluid.py, written against raw traces so that the real
desktop rig v0 board (firmware/rig_v0) and the mock board (hw/mock_board.py) feed the same state machine and the
same record. Units on the wire: pressure in bar gauge, temperature in degC, volume in ml, time in s.
"""
from __future__ import annotations

import statistics

BETA_WATER = 2.1e-4          # 1/K, volumetric thermal expansion of water near 20 degC


def dry_check(trace_bar: list[float], window_s: float) -> dict:
    drop_mbar = (trace_bar[0] - trace_bar[-1]) * 1000
    return {"test_pressure_bar": round(trace_bar[0], 3), "window_s": window_s, "drop_mbar": round(drop_mbar, 2),
            "trace_mbar": [round(x * 1000, 1) for x in trace_bar[:: max(1, len(trace_bar) // 30)]]}


def fill(pumped_ml: float, duration_s: float) -> dict:
    return {"volume_in_l": round(pumped_ml / 1000, 3), "flow_lpm": round(pumped_ml / 1000 / max(duration_s, 1e-6) * 60, 3),
            "duration_s": round(duration_s, 1)}


def flush(flow_trace_lpm: list[float], turnovers: float, duration_s: float) -> dict:
    tail = flow_trace_lpm[len(flow_trace_lpm) // 2:] or flow_trace_lpm      # steady part, after spin-up
    return {"flow_lpm": round(statistics.fmean(tail), 3), "turnovers": turnovers, "duration_s": round(duration_s, 1)}


def ripple_pct(window_lpm: list[float]) -> float:
    """Flow ripple: standard deviation over mean of a short window of flow readings, in percent."""
    if len(window_lpm) < 2:
        return 0.0
    mean = statistics.fmean(window_lpm)
    return 100 * statistics.pstdev(window_lpm) / mean if mean > 0 else 100.0


def purge(ripple_trace_pct: list[float], sample_dt_s: float, limit_pct: float, settle_s: float) -> dict:
    below, s = 0.0, 0.0
    for r in ripple_trace_pct:
        s += sample_dt_s
        below = below + sample_dt_s if r < limit_pct else 0.0
    return {"ripple_trace_pct": ripple_trace_pct[:: max(1, len(ripple_trace_pct) // 30)],
            "final_ripple_pct": ripple_trace_pct[-1] if ripple_trace_pct else 100.0, "purge_s": round(s, 1),
            "converged": below >= settle_s, "duration_s": round(s, 1)}


def pressure_hold(pumped_ml: float, test_bar: float, pres_bar: list[float], temp_c: list[float],
                  stabilise_s: float, hold_s: float, loop_volume_l: float) -> dict:
    """Compliance from the volume pumped to reach test pressure, then the temperature compensated drop.

    c_meas = pumped volume / pressure rise. The thermal part of the drop is beta * V * dT / c. A warming loop
    raises pressure, so it is added back to the observed drop. Leak rate = compensated drop * c / hold time.
    """
    c_m3_pa = pumped_ml / 1e6 / (test_bar * 1e5)
    drop_pa = (pres_bar[0] - pres_bar[-1]) * 1e5
    d_temp = temp_c[-1] - temp_c[0]
    thermal_pa = BETA_WATER * (loop_volume_l / 1000) * d_temp / c_m3_pa
    comp_pa = drop_pa + thermal_pa
    leak_ml_min = max(comp_pa, 0.0) * c_m3_pa / hold_s * 1e6 * 60
    step = max(1, len(pres_bar) // 30)
    return {"test_pressure_bar": test_bar, "stabilise_s": stabilise_s, "hold_s": hold_s,
            "pumped_ml": round(pumped_ml, 3), "compliance_ml_per_bar": round(c_m3_pa * 1e5 * 1e6, 3),
            "drop_mbar": round(drop_pa / 100, 2), "temp_change_k": round(d_temp, 3),
            "thermal_part_mbar": round(-thermal_pa / 100, 2), "compensated_drop_mbar": round(comp_pa / 100, 2),
            "leak_rate_ml_min": round(leak_ml_min, 4), "pressure_trace_bar": [round(x, 4) for x in pres_bar[::step]],
            "duration_s": stabilise_s + hold_s + 15}


def leak_check(leak_sensor_wet: bool, leak_rate_ml_min: float) -> dict:
    return {"leak_sensor_wet": bool(leak_sensor_wet), "leak_rate_ml_min": leak_rate_ml_min, "duration_s": 10}
