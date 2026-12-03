"""Rack commissioning scenario: fluid model, state machine, agent guards and the record. Simulation only."""
from __future__ import annotations

import asyncio
import os

import pytest

os.environ.setdefault("SCRIPTED_STEP_DELAY", "0")

from agents.core import ToolError, execute_tool  # noqa: E402
from rig import agent as A  # noqa: E402
from rig import fluid as F  # noqa: E402
from rig.record import validate  # noqa: E402
from rig.sequence import LIMITS, STEPS, PortRun, SequenceError, evaluate  # noqa: E402
from scripts.run_rack import run  # noqa: E402


# ---- fluid model ----------------------------------------------------------------------------------------
def test_bigger_leak_gives_bigger_hold_drop():
    drops = []
    for um in (0.0, 5.0, 15.0, 30.0):
        t = F.port_truth(1, 1)
        t.leak_um, t.drift_k_per_s = um, 0.0
        drops.append(F.pressure_hold(t, 1, purge_s_total=300)["compensated_drop_mbar"])
    assert drops == sorted(drops) and drops[-1] > 100 * max(abs(drops[0]), 1)


def test_tight_loop_with_no_drift_holds_within_noise():
    t = F.port_truth(1, 1)
    t.leak_um, t.drift_k_per_s = 0.0, 0.0
    h = F.pressure_hold(t, 1, purge_s_total=300)
    assert abs(h["compensated_drop_mbar"]) < 2 and h["leak_rate_ml_min"] < 0.005


def test_temperature_drift_moves_raw_drop_and_compensation_removes_it():
    t = F.port_truth(1, 1)
    t.leak_um, t.drift_k_per_s = 0.0, -0.002          # cooling loop: pressure falls with no leak
    h = F.pressure_hold(t, 1, purge_s_total=300)
    assert h["drop_mbar"] > LIMITS["pressure_hold"]["compensated_drop_mbar_max"]     # raw would fail
    assert abs(h["compensated_drop_mbar"]) < LIMITS["pressure_hold"]["compensated_drop_mbar_max"] / 2


def test_trapped_air_raises_compliance_and_purging_lowers_it():
    t = F.port_truth(1, 1, "stubborn_air")
    early = F.pressure_hold(t, 1, purge_s_total=30)["compliance_ml_per_bar"]
    late = F.pressure_hold(t, 1, purge_s_total=400)["compliance_ml_per_bar"]
    assert early > LIMITS["pressure_hold"]["compliance_ml_per_bar_max"] > late


def test_purge_reduces_air_and_ripple_converges():
    t = F.port_truth(3, 2)
    assert F.air_fraction(t, 60) < F.air_fraction(t, 0) / 5
    p = F.purge(t, 3)
    assert p["converged"] and p["final_ripple_pct"] < LIMITS["purge"]["ripple_pct_max"]


def test_dry_check_catches_unlatched_coupling_but_not_a_small_leak():
    lim = LIMITS["connect"]["dry_drop_mbar_max"]
    assert F.dry_check(F.port_truth(1, 1, "unlatched"), 1)["drop_mbar"] > lim
    assert F.dry_check(F.port_truth(1, 1, "leak"), 1)["drop_mbar"] < lim       # the liquid hold must catch it
    assert F.dry_check(F.port_truth(1, 1), 1)["drop_mbar"] < lim


def test_blocked_loop_shows_low_flush_flow():
    assert F.flush(F.port_truth(1, 1, "blocked"), 1)["flow_lpm"] < LIMITS["flush"]["flow_lpm_min"]
    assert F.flush(F.port_truth(1, 1), 1)["flow_lpm"] > LIMITS["flush"]["flow_lpm_min"]


def test_same_seed_same_result():
    a = F.pressure_hold(F.port_truth(5, 3, "leak"), 5, 60)
    b = F.pressure_hold(F.port_truth(5, 3, "leak"), 5, 60)
    assert a == b


# ---- state machine --------------------------------------------------------------------------------------
def test_steps_must_run_in_order():
    r = PortRun(1)
    with pytest.raises(SequenceError):
        r.check_allowed("fill")
    r.apply("connect", {"align_mm": 1, "align_deg": 0.5, "dry_drop_mbar": 1, "duration_s": 40})
    assert r.state == "connected" and r.next_step() == "fill"


def test_misaligned_coupling_fails_connect_and_stops_the_port():
    r = PortRun(1)
    res = r.apply("connect", {"align_mm": 5.0, "align_deg": 0.5, "dry_drop_mbar": 1, "duration_s": 40})
    assert not res["ok"] and r.state == "failed" and res["check"] == "connect:align"
    with pytest.raises(SequenceError):
        r.check_allowed("fill")


def test_timeout_is_a_failure():
    ok, check, _ = evaluate("fill", {"volume_in_l": 0.25, "duration_s": LIMITS["fill"]["timeout_s"] + 1})
    assert not ok and check == "fill:timeout"


def test_leak_failure_stops_the_rack_but_trapped_air_allows_one_repeat_purge():
    r = PortRun(1)
    r.state = "purged"
    res = r.apply("pressure_hold", {"compensated_drop_mbar": 2, "compliance_ml_per_bar": 1.6,
                                    "leak_rate_ml_min": 0, "duration_s": 165})
    assert res["repeat_purge_allowed"] and not res["stop_rack"] and r.state == "purged"
    r2 = PortRun(2)
    r2.state = "purged"
    res2 = r2.apply("pressure_hold", {"compensated_drop_mbar": 300, "compliance_ml_per_bar": 0.5,
                                      "leak_rate_ml_min": 0.08, "duration_s": 165})
    assert res2["stop_rack"] and r2.state == "failed"


def test_repeat_purge_is_limited():
    r = PortRun(1)
    r.state, r.purges = "purged", LIMITS["purge"]["max_purges"]
    with pytest.raises(SequenceError):
        r.check_allowed("purge", repeat_purge=True)


# ---- agent and record -----------------------------------------------------------------------------------
def test_default_rack_run_stops_on_the_leak_and_writes_a_valid_record():
    rec, log, _ = asyncio.run(run(seed=7, verbose=False))
    assert validate(rec) == []
    res = {p["port"]: p["result"] for p in rec["ports"]}
    assert res == {1: "pass", 2: "pass", 3: "fail", 4: "not_run"}
    assert rec["result"]["status"] == "stopped" and rec["simulated"] is True
    p2 = next(p for p in rec["ports"] if p["port"] == 2)
    assert p2["purges"] == 2                                     # the agent repeated the purge once
    p3 = next(p for p in rec["ports"] if p["port"] == 3)
    assert p3["failure"]["step"] == "pressure_hold" and p3["failure"]["stop_rack"]
    assert rec["sign_off"]["by"] is None


def test_clean_rack_passes_every_port():
    rec, _, _ = asyncio.run(run(seed=7, faults={}, verbose=False))
    assert rec["result"]["status"] == "pass" and validate(rec) == []
    for p in rec["ports"]:
        assert [s["step"] for s in p["steps"] if s["ok"]] == STEPS


def test_record_never_contains_the_hidden_truth():
    rec, _, _ = asyncio.run(run(seed=7, verbose=False))
    text = str(rec)
    for k in ("leak_um", "air0", "pocket0", "tau_purge", "leaked_ml"):
        assert k not in text


def _ctx():
    async def emit(*a, **k):
        return None
    return A.new_context(emit, seed=7)


def test_agent_cannot_pass_a_rack_that_has_not_run():
    ctx = _ctx()
    res, is_err, _ = asyncio.run(execute_tool(A.AGENT, ctx, "submit_record", {"status": "pass", "summary": "x"}, "t1"))
    assert is_err and "Cannot pass" in res["error"]


def test_agent_cannot_skip_a_step_or_stop_without_a_reason_to():
    ctx = _ctx()
    res, is_err, _ = asyncio.run(execute_tool(A.AGENT, ctx, "run_step", {"port": 1, "step": "fill"}, "t1"))
    assert is_err and "next step is connect" in res["error"]
    res, is_err, _ = asyncio.run(execute_tool(A.AGENT, ctx, "stop_rack", {"reason": "bored"}, "t2"))
    assert is_err


def test_after_a_stop_no_more_steps_run():
    rec, _, ctx = asyncio.run(run(seed=7, verbose=False))
    with pytest.raises(ToolError):
        A._run_step(ctx, {"port": 4, "step": "connect"})


# ---- MuJoCo arm (skipped if MuJoCo is not installed) ----------------------------------------------------
def test_mujoco_arm_couples_within_tolerance_and_refuses_a_bad_alignment():
    pytest.importorskip("mujoco")
    import sim.rack as R
    arm = R.RackArm(seed=7, log=False)
    c = arm.connect(1)
    assert c["align_mm"] <= R.ALIGN_MM and c["align_deg"] <= R.ALIGN_DEG and arm.skills[-1]["engaged"]
    arm.disconnect(1)
    old = R.DETECT_ERR
    R.DETECT_ERR = 0.012                      # a 12 mm marker error: the weld must not engage
    try:
        arm.r.seed(1)
        c = arm.connect(2)
    finally:
        R.DETECT_ERR = old
    assert not arm.skills[-1]["engaged"] and c["align_mm"] > R.ALIGN_MM
    ok, check, _ = __import__("rig.sequence", fromlist=["evaluate"]).evaluate(
        "connect", {**c, "dry_drop_mbar": 1.0, "duration_s": 40})
    assert not ok and check == "connect:align"
