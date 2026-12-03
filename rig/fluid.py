"""Lumped fluid model of one cooling loop behind one manifold port, for the rack commissioning scenario.

SIMULATION ONLY. No rig exists. Every parameter value here is illustrative [ASSUMPTION], sized for the desktop rig v0
(a mock manifold of 40 x 40 mm tube with 4 G1/4 ports at 80 mm pitch, a small 12 V pump, about 1 bar test
pressure). Nothing is calibrated to a real rack, pump, hose or sensor. It is a lumped model (each loop is one
volume with one pressure), not a fluid simulation.

What it models, step by step
----------------------------
Each port has a hidden truth, drawn from the run seed and the port number: the loop volume, the air left after the
fill, how fast that air purges, the hose compliance, a flow restriction, a hidden leak hole and a temperature drift.
The rig never sees the truth. It sees only what its sensors would read.

1. Dry check (inside Connect). Low pressure dry air, isolated, pressure watched for a short window. Reuses the gas
   model in cell/leak_model.py. It catches gross faults (an unlatched coupling) before any liquid goes in.
2. Fill. The pump fills at a constant flow until the loop is full. The rig integrates the flow meter, so it measures
   the volume it put in. Far more than expected means liquid is going somewhere else.
3. Flush. Circulate for a number of loop volumes. Flow comes from a pump and a loop resistance; a blocked loop
   shows as low flow.
4. Purge air. Trapped air fraction a(t) = a0 exp(-t / tau). The rig cannot see a directly. It sees the flow
   ripple (air bubbles passing the pump make the flow unsteady), modelled as ripple_pct = K_RIPPLE * a + noise.
5. Pressure hold. Pressurise to the test pressure with liquid, isolate, wait to stabilise, then watch the pressure.
   The loop's compliance C (how much volume it takes per pascal) decides how fast a leak shows:
       C = V_liquid / K_water + C_hose + V_air / P_abs          (water, hose wall, trapped air, isothermal)
       dP/dt = (-Q_leak + beta_w V_liquid dT/dt) / C
       Q_leak = Cd A sqrt(2 dP / rho)                          (equivalent orifice, liquid)
   The rig measures C itself during pressurisation (volume pumped in divided by pressure rise), so it can turn the
   pressure drop into a leak rate, and a high C tells it air is still trapped. It also logs temperature and removes
   the thermal part of the drop, because a small temperature drift moves a liquid hold by about as much as a leak.
6. Leak check. A leak sensor under the joint goes wet once the leaked volume passes a threshold, and the
   temperature-compensated leak rate from the hold is compared with the limit.

Real micro leaks are often laminar, so the hole sizes are equivalent sizes only.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

from cell import leak_model

# ---- physical constants (textbook values) -------------------------------------------------------------------
RHO_WATER = 998.0            # kg/m3 at 20 degC
K_WATER = 2.2e9              # Pa, bulk modulus of water
BETA_WATER = 2.1e-4          # 1/K, volumetric thermal expansion of water near 20 degC
P_ATM = 101_325.0            # Pa

# ---- desktop rig v0 parameters [ASSUMPTION] ----------------------------------------------------------------
LOOP_VOLUME_L = 0.25         # nominal liquid volume behind one port: hose, stand-in load, share of manifold
FILL_FLOW_LPM = 1.0          # pump flow while filling
FLUSH_FLOW_NOMINAL_LPM = 1.2 # nominal circulating flow with an open loop
FLUSH_TURNOVERS = 10         # loop volumes pushed through during the flush
C_HOSE_M3_PA = 3.0e-12       # hose wall compliance per loop
CD_LIQUID = 0.6              # discharge coefficient of the equivalent leak hole
K_RIPPLE = 40.0              # flow ripple in % per unit air fraction (2 % ripple at 5 % air)
RIPPLE_NOISE_PCT = 0.03
PRESSURE_NOISE_PA = 30.0     # one reading of the hold transducer, standard deviation
TEMP_NOISE_K = 0.005
DRY_CHECK_BAR = 0.3          # gauge
DRY_CHECK_S = 15
TEST_PRESSURE_BAR = 1.0      # gauge. Limited by the desktop fittings and a 1.5 bar relief valve
STABILISE_S = 30
HOLD_S = 120
SAMPLE_DT_S = 1.0

# Hidden truth ranges [ASSUMPTION]
AIR_AFTER_FILL = (0.03, 0.08)      # fraction of loop volume
TAU_PURGE_S = (15.0, 25.0)
GOOD_LEAK_UM = (0.0, 2.0)          # equivalent hole of a tight loop
DRIFT_K_PER_S = (-0.002, 0.002)    # loop temperature drift during the hold


@dataclass
class PortTruth:
    """The hidden state of one port's loop. Never written to a record."""
    port: int
    volume_l: float
    air0: float
    tau_purge_s: float
    restriction: float          # multiplies the loop resistance; 1.0 is nominal
    leak_um: float
    drift_k_per_s: float
    coupling_leak_um: float     # leak at the coupling itself, for the dry check (gross if unlatched)
    pocket0: float = 0.0        # air held in a high point pocket: compressible, but it does not pass the pump,
    tau_pocket_s: float = 60.0  # so the flow ripple cannot see it. It only leaves slowly while purging.


def port_truth(seed: int, port: int, fault: str | None = None) -> PortTruth:
    """Deterministic hidden truth for one port. `fault` plants a defect:

    - "stubborn_air": a 2 % air pocket at a high point that the ripple cannot see (the hold finds it, so a
      second, longer purge is needed)
    - "leak": a hidden 15 um equivalent hole in the loop (fails the pressure hold, too small for the dry check)
    - "unlatched": the coupling did not latch (a 200 um hole at the coupling, caught by the dry check)
    - "blocked": the loop resistance is 3 times nominal (low flush flow)
    """
    r = random.Random(f"{seed}:port{port}:truth")
    t = PortTruth(port=port, volume_l=LOOP_VOLUME_L * r.uniform(0.95, 1.05), air0=r.uniform(*AIR_AFTER_FILL),
                  tau_purge_s=r.uniform(*TAU_PURGE_S), restriction=r.uniform(0.95, 1.05),
                  leak_um=r.uniform(*GOOD_LEAK_UM), drift_k_per_s=r.uniform(*DRIFT_K_PER_S),
                  coupling_leak_um=r.uniform(0.3, 0.8))
    if fault == "stubborn_air":
        t.pocket0 = 0.02
    elif fault == "leak":
        t.leak_um = 15.0
    elif fault == "unlatched":
        t.coupling_leak_um = 200.0
    elif fault == "blocked":
        t.restriction = 3.0
    elif fault is not None:
        raise ValueError(f"Unknown fault '{fault}'")
    return t


def _rng(seed: int, port: int, step: str, attempt: int = 1) -> random.Random:
    return random.Random(f"{seed}:port{port}:{step}:{attempt}:sensor")


# ---- 1. dry check -----------------------------------------------------------------------------------------
def dry_check(t: PortTruth, seed: int) -> dict:
    """Low pressure dry air hold before any liquid. Uses the gas model from the end of line cell."""
    sim = leak_model.simulate(volume_ml=t.volume_l * 1000, test_pressure_bar=DRY_CHECK_BAR, stabilise_s=5,
                              measure_s=DRY_CHECK_S, part_um=t.leak_um, connection_um=t.coupling_leak_um,
                              rng=_rng(seed, t.port, "dry"), n_samples=6)
    drop_mbar = sim["drop_kpa"] * 10
    return {"test_pressure_bar": DRY_CHECK_BAR, "window_s": DRY_CHECK_S, "drop_mbar": round(drop_mbar, 2),
            "trace_mbar": [round(x * 10, 2) for x in sim["curve_kpa"]], "duration_s": 5 + DRY_CHECK_S + 10}


# ---- 2. fill ----------------------------------------------------------------------------------------------
def fill(t: PortTruth, seed: int) -> dict:
    """Fill at constant flow. The rig measures the volume it pumped in (flow meter integrated)."""
    r = _rng(seed, t.port, "fill")
    liquid_l = t.volume_l * (1 - t.air0)                 # air trapped in high points stays behind
    leaked_l = 0.0
    if t.leak_um > 50:                                   # only a gross hole loses meaningful liquid at fill pressure
        leaked_l = 0.2
    pumped_l = (liquid_l + leaked_l) * (1 + r.gauss(0, 0.01))
    duration = pumped_l / FILL_FLOW_LPM * 60
    return {"volume_in_l": round(pumped_l, 3), "flow_lpm": FILL_FLOW_LPM, "duration_s": round(duration + 10, 1)}


# ---- 3. flush ---------------------------------------------------------------------------------------------
def flush(t: PortTruth, seed: int) -> dict:
    r = _rng(seed, t.port, "flush")
    flow = FLUSH_FLOW_NOMINAL_LPM / math.sqrt(t.restriction) * (1 + r.gauss(0, 0.01))   # dP ~ Q^2 at fixed head
    duration = FLUSH_TURNOVERS * t.volume_l / max(flow, 1e-6) * 60
    return {"flow_lpm": round(flow, 3), "turnovers": FLUSH_TURNOVERS, "duration_s": round(duration, 1)}


# ---- 4. purge ---------------------------------------------------------------------------------------------
def air_fraction(t: PortTruth, purge_s_total: float) -> float:
    """Circulating air: the part the pump and the flow meter feel."""
    return t.air0 * math.exp(-purge_s_total / t.tau_purge_s)


def pocket_fraction(t: PortTruth, purge_s_total: float) -> float:
    """Air trapped in a high point pocket: invisible to the ripple, still compressible."""
    return t.pocket0 * math.exp(-purge_s_total / t.tau_pocket_s)


def purge(t: PortTruth, seed: int, already_purged_s: float = 0.0, attempt: int = 1, max_s: float = 180.0,
          ripple_limit_pct: float = 0.1, settle_s: float = 10.0, min_s: float = 0.0) -> dict:
    """Circulate and vent until the flow ripple stays under the limit for settle_s (and at least min_s has
    passed), or max_s runs out. A repeat purge uses min_s to cycle the high point vents for longer.

    already_purged_s carries over from an earlier purge on the same port (air removed stays removed).
    """
    r = _rng(seed, t.port, "purge", attempt)
    trace, below, s = [], 0.0, 0.0
    while s < max_s:
        s += SAMPLE_DT_S
        a = air_fraction(t, already_purged_s + s)
        ripple = max(K_RIPPLE * a + r.gauss(0, RIPPLE_NOISE_PCT), 0.0)
        trace.append(round(ripple, 3))
        below = below + SAMPLE_DT_S if ripple < ripple_limit_pct else 0.0
        if below >= settle_s and s >= min_s:
            break
    return {"ripple_trace_pct": trace[:: max(1, len(trace) // 30)], "final_ripple_pct": trace[-1],
            "purge_s": s, "converged": below >= settle_s, "duration_s": round(s, 1)}


# ---- 5. pressure hold -------------------------------------------------------------------------------------
def compliance(t: PortTruth, air_frac: float, p_abs: float) -> float:
    v = t.volume_l / 1000
    return v * (1 - air_frac) / K_WATER + C_HOSE_M3_PA + v * air_frac / p_abs


def liquid_leak_m3_s(area_m2: float, dp_pa: float) -> float:
    if area_m2 <= 0 or dp_pa <= 0:
        return 0.0
    return CD_LIQUID * area_m2 * math.sqrt(2 * dp_pa / RHO_WATER)


def pressure_hold(t: PortTruth, seed: int, purge_s_total: float, attempt: int = 1,
                  test_bar: float = TEST_PRESSURE_BAR, stabilise_s: float = STABILISE_S,
                  hold_s: float = HOLD_S) -> dict:
    """Pressurise, isolate, stabilise, hold. Returns what the rig measures and what it infers.

    Measured: pumped volume during pressurisation, pressure and temperature samples.
    Inferred (by deterministic code, the same a real rig controller would run): compliance, the
    temperature-compensated pressure drop and the leak rate.
    """
    r = _rng(seed, t.port, "hold", attempt)
    a = air_fraction(t, purge_s_total) + pocket_fraction(t, purge_s_total)
    p0 = test_bar * 1e5 + P_ATM
    c_true = compliance(t, a, (P_ATM + p0) / 2)
    pumped_ml = c_true * test_bar * 1e5 * 1e6 * (1 + r.gauss(0, 0.02))      # what the flow meter saw
    c_meas = pumped_ml / 1e6 / (test_bar * 1e5)

    area = math.pi / 4 * (t.leak_um * 1e-6) ** 2
    v_liq = t.volume_l / 1000 * (1 - a)
    dt = 0.1
    p, temp, leaked = p0, 20.0, 0.0
    times, pres, temps = [], [], []
    n = int((stabilise_s + hold_s) / dt)
    for i in range(n + 1):
        tt = i * dt
        if i % int(SAMPLE_DT_S / dt) == 0 and tt >= stabilise_s:
            times.append(tt - stabilise_s)
            pres.append(p + r.gauss(0, PRESSURE_NOISE_PA))
            temps.append(temp + r.gauss(0, TEMP_NOISE_K))
        q = liquid_leak_m3_s(area, p - P_ATM)
        c = compliance(t, a, p)
        p += (-q + BETA_WATER * v_liq * t.drift_k_per_s) / c * dt
        temp += t.drift_k_per_s * dt
        leaked += q * dt

    drop_pa = pres[0] - pres[-1]
    d_temp = temps[-1] - temps[0]
    thermal_pa = BETA_WATER * v_liq * d_temp / c_meas          # the rig's own estimate of the thermal part
    comp_drop_pa = drop_pa + thermal_pa                         # a warming loop raises pressure; add it back
    leak_ml_min = max(comp_drop_pa, 0.0) * c_meas / hold_s * 1e6 * 60
    step = max(1, len(pres) // 30)
    return {"test_pressure_bar": test_bar, "stabilise_s": stabilise_s, "hold_s": hold_s,
            "pumped_ml": round(pumped_ml, 3), "compliance_ml_per_bar": round(c_meas * 1e5 * 1e6, 3),
            "drop_mbar": round(drop_pa / 100, 2), "temp_change_k": round(d_temp, 3),
            "thermal_part_mbar": round(-thermal_pa / 100, 2),
            "compensated_drop_mbar": round(comp_drop_pa / 100, 2), "leak_rate_ml_min": round(leak_ml_min, 4),
            "pressure_trace_bar": [round((x - P_ATM) / 1e5, 4) for x in pres[::step]],
            "leaked_ml": leaked * 1e6, "duration_s": stabilise_s + hold_s + 15}


# ---- 6. leak check ----------------------------------------------------------------------------------------
LEAK_SENSOR_WET_ML = 0.5     # liquid under the joint before the sensor reads wet [ASSUMPTION]


def leak_check(hold: dict, t: PortTruth, seed: int) -> dict:
    """Leak sensor under the joint, plus the leak rate inferred in the hold."""
    leaked = hold["leaked_ml"]
    return {"leak_sensor_wet": leaked >= LEAK_SENSOR_WET_ML, "leak_rate_ml_min": hold["leak_rate_ml_min"],
            "duration_s": 10}
