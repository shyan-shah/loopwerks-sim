"""Pressure decay from a simple gas model, driven by a hidden leak size per part.

SIMULATION ONLY. No rig exists. Every parameter value in this module is illustrative [ASSUMPTION]: the test
volumes, the hole sizes, the discharge coefficient, the thermal term and the sensor noise are chosen so the demo
behaves sensibly. None of them is calibrated to a real part, a real tester or a standard. This is a lumped
model of one gas volume. It is not a fluid simulation.

What it does
------------
Each part has one hidden truth: an equivalent leak hole in the part itself (diameter in micrometres), drawn
deterministically from the shift seed and the serial number. Each test connection has its own, smaller, hidden
hole, drawn from the seed, the serial and the attempt, so a reseat gives a new connection but never a new part.
The pass or fail result is computed from those holes. It is not looked up.

Test sequence [ASSUMPTION]: fill with dry air to the test pressure, close the isolation valve, wait for the
stabilise time, then record the pressure over the measurement window. The drop over the window is compared
with the recipe limit.

Equations
---------
State: gas mass m in a fixed volume V, gas temperature T(t).

1. Ideal gas:            P = m R T / V                       (R = 287.05 J/(kg K) for dry air)
2. Leak, choked flow, when P_atm / P <= (2 / (g + 1)) ** (g / (g - 1)) = 0.528 for g = 1.4:
       mdot = Cd A P sqrt(g / (R T)) (2 / (g + 1)) ** ((g + 1) / (2 (g - 1)))
3. Leak, subsonic flow, otherwise, with r = P_atm / P:
       mdot = Cd A P sqrt(2 g / ((g - 1) R T)) sqrt(r ** (2 / g) - r ** ((g + 1) / g))
4. Mass balance:         dm/dt = -mdot                       (explicit Euler, 0.05 s steps)
5. Thermal settling: the fill warms the gas by dT0, and it relaxes to ambient:
       T(t) = T_amb + dT0 exp(-t / tau_thermal)
6. A badly seated connection seal settles under pressure, so its leak area closes with time:
       A_conn(t) = A_conn(0) exp(-t / tau_seat)
   That gives a drop that comes early in the window (a "front-loaded" trace). A hole in the part has a
   constant area and gives a steady trace. The seal sizes and tau_seat are tuned to the timing of the cold
   plate recipe R-CP-02 (20 s stabilise, 30 s window), the only place the demo plants this defect. With a
   longer stabilise the seal has settled before the window opens and the part passes.
7. Sensor: each pressure reading has Gaussian noise from the seeded generator.
8. Reported leak rate, as a real pressure decay tester would infer it from the drop:
       Q = V dP / dt        in mbar l/s, and in sccm referred to 0 degC and 101.325 kPa.

The total leak area A is the part hole plus the connection hole. Real leaks of a few micrometres are often
laminar or molecular rather than orifice flow, so the hole diameters here are equivalent sizes only.
"""
from __future__ import annotations

import math
import random

R_AIR = 287.05            # J/(kg K), dry air
GAMMA = 1.4
T_AMB_K = 293.15          # 20 degC [ASSUMPTION]
P_ATM_KPA = 101.325
CD = 0.6                  # discharge coefficient of the equivalent hole [ASSUMPTION]
DT_FILL_K = 1.0           # gas warming left at the end of the fill [ASSUMPTION]
TAU_THERMAL_S = 4.0       # thermal settling time constant [ASSUMPTION]
TAU_SEAT_S = 5.0          # settling time constant of a badly seated seal [ASSUMPTION]
SENSOR_NOISE_KPA = 0.008  # standard deviation of one pressure reading [ASSUMPTION]
DT_S = 0.05
N_SAMPLES = 7             # readings across the measurement window, as in the trace on screen
STD_T_K = 273.15          # reference temperature for sccm

REF_VOLUME_ML = 100.0
# Internal test volume by part family, part plus rig lines up to the isolation valve [ASSUMPTION].
TEST_VOLUME_ML = {"cold_plate": 100.0, "manifold": 1500.0, "quick_disconnect": 50.0}
# Hidden hole diameters in micrometres for the 100 ml reference volume [ASSUMPTION]. For other volumes the
# diameters scale with sqrt(V / 100 ml), so each family sees a similar fractional decay rate.
GOOD_PART_UM = (0.8, 1.6)
GOOD_CONNECTION_UM = (0.5, 1.2)
LEAKING_PART_UM = (9.6, 10.6)           # seeded defect "leak": a hole in the part
UNSEATED_CONNECTION_UM = (118.0, 128.0)  # seeded defect "seal_not_seated": size at the end of the fill

_CHOKED_RATIO = (2 / (GAMMA + 1)) ** (GAMMA / (GAMMA - 1))
_CHOKED_K = math.sqrt(GAMMA) * (2 / (GAMMA + 1)) ** ((GAMMA + 1) / (2 * (GAMMA - 1)))


def area_m2(diameter_um: float) -> float:
    return math.pi / 4 * (diameter_um * 1e-6) ** 2


def mass_flow_kg_s(area: float, p_abs_pa: float, t_k: float, p_out_pa: float = P_ATM_KPA * 1000) -> float:
    """Air mass flow through an equivalent hole. Equations 2 and 3 in the module docstring."""
    if area <= 0 or p_abs_pa <= p_out_pa:
        return 0.0
    r = p_out_pa / p_abs_pa
    if r <= _CHOKED_RATIO:
        return CD * area * p_abs_pa * _CHOKED_K / math.sqrt(R_AIR * t_k)
    return (CD * area * p_abs_pa * math.sqrt(2 * GAMMA / ((GAMMA - 1) * R_AIR * t_k))
            * math.sqrt(r ** (2 / GAMMA) - r ** ((GAMMA + 1) / GAMMA)))


def volume_ml_for(family: str) -> float:
    if family not in TEST_VOLUME_ML:
        raise KeyError(f"No test volume for part family '{family}'")
    return TEST_VOLUME_ML[family]


def hidden_leak(seed: int, serial: str, family: str, defect: str | None, attempt: int = 1) -> dict:
    """The hidden truth for one part and one connection attempt. Deterministic. Never written to a record.

    The part hole depends on the seed and serial only, so it is the same on every attempt. The connection hole
    depends on the attempt too: a reseat makes a new connection. A "leak" defect is a large hole in the part.
    A "seal_not_seated" defect is a large, settling hole at the connection on the first attempt only.
    """
    scale = math.sqrt(volume_ml_for(family) / REF_VOLUME_ML)
    rp = random.Random(f"{seed}:{serial}:hidden_part_leak")
    rc = random.Random(f"{seed}:{serial}:{attempt}:hidden_connection_leak")
    part_um = rp.uniform(*(LEAKING_PART_UM if defect == "leak" else GOOD_PART_UM)) * scale
    unseated = defect == "seal_not_seated" and attempt == 1
    conn_um = rc.uniform(*(UNSEATED_CONNECTION_UM if unseated else GOOD_CONNECTION_UM)) * scale
    return {"part_um": part_um, "connection_um": conn_um, "connection_tau_s": TAU_SEAT_S if unseated else None,
            "leak_location": "part" if defect == "leak" else "connection" if unseated else "none"}


def simulate(volume_ml: float, test_pressure_bar: float, stabilise_s: float, measure_s: float, part_um: float,
             connection_um: float = 0.0, connection_tau_s: float | None = None, rng: random.Random | None = None,
             noise_kpa: float = SENSOR_NOISE_KPA, dt_fill_k: float = DT_FILL_K, n_samples: int = N_SAMPLES) -> dict:
    """Integrate the gas model through stabilise and the measurement window.

    test_pressure_bar is gauge pressure. Returns the readings as drop from the first reading, in kPa. With
    rng None there is no sensor noise. Set dt_fill_k to 0 to switch the thermal term off.
    """
    v = volume_ml * 1e-6
    a_part, a_conn0 = area_m2(part_um), area_m2(connection_um)
    p0 = test_pressure_bar * 1e5 + P_ATM_KPA * 1000              # absolute, Pa, at the end of the fill
    m = p0 * v / (R_AIR * (T_AMB_K + dt_fill_k))

    def temp(t: float) -> float:
        return T_AMB_K + dt_fill_k * math.exp(-t / TAU_THERMAL_S)

    def pressure(t: float) -> float:
        return m * R_AIR * temp(t) / v

    sample_at = [stabilise_s + measure_s * i / (n_samples - 1) for i in range(n_samples)]
    readings, t, k = [], 0.0, 0
    steps = int(round((stabilise_s + measure_s) / DT_S))
    for i in range(steps + 1):
        t = i * DT_S
        while k < n_samples and t >= sample_at[k] - 1e-9:
            noise = rng.gauss(0.0, noise_kpa) if rng is not None and noise_kpa else 0.0
            readings.append(pressure(t) / 1000 + noise)
            k += 1
        a = a_part + (a_conn0 * math.exp(-t / connection_tau_s) if connection_tau_s else a_conn0)
        m = max(m - mass_flow_kg_s(a, pressure(t), temp(t)) * DT_S, 0.0)
    if not all(math.isfinite(x) for x in readings) or len(readings) != n_samples:
        raise ArithmeticError("pressure decay model produced no usable trace")
    curve = [readings[0] - x for x in readings]
    return {"curve_kpa": curve, "drop_kpa": curve[-1], "start_pressure_kpa_abs": readings[0],
            "end_pressure_kpa_abs": readings[-1]}


def leak_rate(volume_ml: float, drop_kpa: float, measure_s: float) -> dict:
    """Apparent leak rate from the pressure drop, Q = V dP / dt. Equation 8. Never negative."""
    q_mbar_l_s = max(volume_ml / 1000 * drop_kpa * 10 / measure_s, 0.0)
    q_pa_m3_s = q_mbar_l_s * 0.1
    sccm = q_pa_m3_s / (P_ATM_KPA * 1000) * 1e6 * 60 * STD_T_K / T_AMB_K
    return {"leak_rate_mbar_l_s": q_mbar_l_s, "leak_rate_sccm": sccm}


def pressure_decay(test: dict, entry: dict, family: str, seed: int, attempt: int) -> dict:
    """One pressure decay result for the station, computed from the part's hidden leak.

    test is the concrete recipe step (test pressure, stabilise and measure times, limit). The result has the
    same shape as the fault table model in cell/station.py, plus the leak rate and the model name.
    """
    volume = volume_ml_for(family)
    hid = hidden_leak(seed, entry["serial"], family, entry.get("defect"), attempt)
    rng = random.Random(f"{seed}:{entry['serial']}:{attempt}:pressure_decay_sensor")
    sim = simulate(volume, test["test_pressure_bar"], test["stabilise_s"], test["measure_s"], hid["part_um"],
                   hid["connection_um"], hid["connection_tau_s"], rng)
    curve = [round(x, 3) for x in sim["curve_kpa"]]
    drop = curve[-1]
    limit = test["limit"]["max_drop_kpa"]
    first_third = curve[2] / drop if drop > 0 else 0.0
    rate = leak_rate(volume, drop, test["measure_s"])
    ok = drop <= limit
    sccm, mbar = round(rate["leak_rate_sccm"], 3), round(rate["leak_rate_mbar_l_s"], 5)
    return {"measured": {"drop_kpa": drop, "test_pressure_bar": test["test_pressure_bar"], "curve_kpa": curve,
                         "decay_signature": "front-loaded" if first_third > 0.7 else "steady",
                         "leak_rate_sccm": sccm, "leak_rate_mbar_l_s": mbar, "test_volume_ml": volume,
                         "window_start_pressure_bar": round((sim["start_pressure_kpa_abs"] - P_ATM_KPA) / 100, 3),
                         "leak_model": "physics"},
            "pass": ok, "duration_s": test["stabilise_s"] + test["measure_s"] + 12,
            "reason": "" if ok else f"Pressure dropped {drop:.2f} kPa in {test['measure_s']} s at "
                                    f"{test['test_pressure_bar']:g} bar; limit is {limit:g} kPa. "
                                    f"Apparent leak rate {sccm:.2f} sccm."}
