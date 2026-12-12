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


def test_agent_mode_is_part_of_the_record_and_checked():
    rec, _, _ = asyncio.run(run(seed=7, faults={}, verbose=False))
    assert rec["agent_mode"].startswith("scripted") and validate(rec) == []
    assert validate({**rec, "agent_mode": "autopilot"})               # unknown mode refused
    assert validate({**rec, "agent_mode": "live (x)", "agent_decisions": []})  # live with no reasons refused
    assert validate({**rec, "agent_mode": "live (x)"}) == []


def test_time_breakdown_adds_up_to_the_rack_clock_and_shows_in_the_report():
    from scripts.render_record import render
    for faults in ({}, None):                                     # clean rack, and the default stopped rack
        kw = {"faults": faults} if faults is not None else {}
        rec, _, _ = asyncio.run(run(seed=7, verbose=False, **kw))
        tb, res = rec["result"]["time_breakdown"], rec["result"]
        assert tb["simulated"] is True and validate(rec) == []
        tot = tb["total"]
        assert tot["total_s"] == res["simulated_duration_s"]
        assert abs(tot["arm_s"] + tot["checks_s"] + tot["fluid_s"] + tot["other_s"] - tot["total_s"]) < 0.5
        assert all(v > 0 for k, v in tot.items() if k != "other_s")
        for p in rec["ports"]:                                     # per port matches the step durations
            if p["steps"]:
                assert abs(tb["per_port"][str(p["port"])]["total_s"]
                           - sum(s["measured"]["duration_s"] for s in p["steps"])) < 0.5
        if faults == {}:
            assert tot["other_s"] < 1                              # nothing outside port steps on a clean rack
        else:
            assert tot["other_s"] > 0 and "4" not in tb["per_port"]  # stop and uncoupling; port 4 never ran
        page = render(rec)
        assert "Time per rack" in page and "Fluid dwell" in page and "(simulated)" in page
    bad = __import__("copy").deepcopy(rec)
    bad["result"]["time_breakdown"]["total"]["fluid_s"] += 10_000
    assert any("time breakdown" in e for e in validate(bad))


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


# ---- SO-ARM 101 desktop rig model ----------------------------------------------------------------------
def test_so101_couples_every_port_within_tolerance():
    from sim.so101_rack import ALIGN_DEG, ALIGN_MM, So101RackArm
    arm = So101RackArm(seed=3)
    for port in (1, 2, 3, 4):
        r = arm.connect(port)
        assert r["align_mm"] <= ALIGN_MM and r["align_deg"] <= ALIGN_DEG and arm.port == port
        arm.disconnect(port)
        assert arm.port is None


def test_so101_refuses_to_engage_when_detection_is_far_off():
    from sim.so101_rack import ALIGN_MM, So101RackArm
    arm = So101RackArm(seed=3, detect_err=0.0)
    arm._err = lambda: __import__("numpy").array([0.0, 0.0, 0.009])   # 9 mm high: must not engage
    r = arm.connect(2)
    assert r["align_mm"] > ALIGN_MM and arm.port is None


def test_so101_bus_delivers_a_command_one_tick_late():
    import numpy as np

    from sim.so101_rack import So101RackSim
    s = So101RackSim(backlash_deg=0.0, latency_ticks=1)
    before = s.data.ctrl[:5].copy()
    q = before + 0.01
    s.command(q)
    assert np.allclose(s.data.ctrl[:5], before, atol=2e-3)       # still the previous command
    s.command(q)
    assert np.allclose(s.data.ctrl[:5], q, atol=2e-3)            # arrives one tick later


def test_so101_backlash_leaves_the_link_short_on_the_side_it_came_from():
    import numpy as np

    from sim.so101_rack import So101RackSim
    s = So101RackSim(backlash_deg=0.5, latency_ticks=0)
    half = np.radians(0.25)
    q0 = s.q_cmd.copy()
    up = q0 + 0.05
    s.command(up)
    horn = s.q_horn.copy()                                       # the command after encoder rounding
    assert np.allclose(s.q_link, horn - half)                    # approached from below: lags by half the play
    s.command(up - 0.5 * half)                                   # reverse inside the play: link does not move
    assert np.allclose(s.q_link, horn - half)
    s.command(q0)
    assert np.allclose(s.q_link, s.q_horn + half)                # approached from above: short on the other side


def test_so101_with_servo_model_still_couples_and_reports_it():
    from sim.so101_rack import ALIGN_DEG, ALIGN_MM, So101RackArm
    arm = So101RackArm(seed=3, backlash_deg=0.5, latency_ticks=1)
    for port in (1, 4):
        r = arm.connect(port)
        assert r["align_mm"] <= ALIGN_MM and r["align_deg"] <= ALIGN_DEG and arm.port == port
        arm.disconnect(port)
    assert arm.summary()["servo_model"]["backlash_deg"] == 0.5


def test_wrist_camera_finds_every_port_marker_to_within_half_a_millimetre_with_an_ideal_servo():
    from sim.so101_rack import So101RackArm
    arm = So101RackArm(seed=3, detect="camera", backlash_deg=0.0, latency_ticks=0,
                       manifold_offset=(0.002, -0.004, 0.003))
    for port in (1, 2, 3, 4):
        est, info = arm.locate(port)
        assert est is not None and port in info["markers_seen"]
        assert max(abs(e) for e in info["detect_err_mm"][1:]) < 0.5      # the two axes across the approach


def test_camera_connect_finds_a_displaced_manifold_that_the_nominal_layout_would_miss():
    from sim.so101_rack import ALIGN_MM, So101RackArm, port_mate
    off = (0.0, 0.005, -0.005)                                           # 7 mm from nominal: blind would miss
    arm = So101RackArm(seed=3, detect="camera", manifold_offset=off)
    assert __import__("numpy").linalg.norm(arm.true_mate(2) - port_mate(2)) * 1000 > ALIGN_MM
    r = arm.connect(2)
    assert arm.port == 2 and r["align_mm"] <= ALIGN_MM
    assert arm.summary()["port_detection"].startswith("wrist camera")


def test_camera_connect_refuses_when_the_marker_is_not_seen(monkeypatch):
    from sim import port_vision
    from sim.so101_rack import ALIGN_MM, So101RackArm
    arm = So101RackArm(seed=3, detect="camera")
    monkeypatch.setattr(port_vision, "detect", lambda rgb: {})
    r = arm.connect(1)
    assert arm.port is None and r["align_mm"] > ALIGN_MM
    assert arm.skills[-1]["reason"] == "marker not found"


def test_sysid_recovers_the_backlash_and_sees_added_latency_on_the_sim():
    from hw import sysid as S
    fits = {}
    for bl, lat in ((0.0, 0), (0.5, 0), (1.0, 3)):
        io = S.SimJoints(backlash_deg=bl, latency_ticks=lat)
        fits[(bl, lat)] = S.identify(io, io.q.copy(), joints=[2], amps_deg=(2.0, 4.0))[0]["fit"]
    for (bl, _lat), f in fits.items():
        assert abs(f["backlash_deg"] - bl) < 0.05 and abs(f["static_gain"] - 1) < 0.03
    assert fits[(1.0, 3)]["delay_ms"] - fits[(0.0, 0)]["delay_ms"] >= 15     # 30 ms added, 20 ms samples


def test_encoder_side_decides_whether_sysid_and_the_camera_see_the_play():
    from hw import sysid as S
    from sim.so101_rack import So101RackArm
    io = S.SimJoints(encoder="motor", backlash_deg=0.5, latency_ticks=0)
    assert abs(S.identify(io, io.q.copy(), joints=[2], amps_deg=(2.0,))[0]["fit"]["backlash_deg"]) < 0.05
    errs = {}
    for enc in ("motor", "output"):
        arm = So101RackArm(seed=3, detect="camera", backlash_deg=0.5, encoder=enc)
        errs[enc] = max(max(abs(e) for e in arm.locate(p)[1]["detect_err_mm"][1:]) for p in (2, 3))
    assert errs["output"] < 0.5 < errs["motor"]


def test_second_look_and_preload_bring_the_motor_side_case_back_inside_a_millimetre_or_so():
    from sim.so101_rack import So101RackArm
    plain = So101RackArm(seed=3, detect="camera", backlash_deg=0.5, encoder="motor")
    better = So101RackArm(seed=3, detect="camera", backlash_deg=0.5, encoder="motor", relook=True, preload=True)
    miss = {}
    for name, arm in (("plain", plain), ("better", better)):
        miss[name] = []
        for port in (2, 3):
            miss[name].append(arm.connect(port)["align_mm"])
            arm.disconnect(port)
    assert max(miss["better"]) < 1.2 and max(miss["better"]) < max(miss["plain"])
    assert any(s["skill"] == "relook" for s in better.skills)


def test_sysid_on_the_real_arm_path_sends_nothing_in_dry_run():
    import numpy as np

    from hw import sysid as S

    class Robot:
        sent = []

        def get_observation(self):
            return {f"{j}.pos": 0.0 for j in S.JOINTS}

        def send_action(self, a):
            self.sent.append(a)
    r = Robot()
    io = S.ArmJoints(r, dry_run=True)
    S.run_joint(io, 0, np.zeros(5), amps_deg=(1.0,))
    assert r.sent == []
    with pytest.raises(ValueError):
        S.schedule((10.0,))                                    # would be split by max_relative_target


def test_report_shows_every_value_against_its_limit_and_leaves_sign_off_empty():
    import hashlib
    import re

    from scripts.render_record import render
    rec, _log, _ctx = asyncio.run(run(7, verbose=False))
    raw = __import__("json").dumps(rec).encode()
    page = render(rec, raw)
    assert "SIMULATION" in page and "STOPPED" in page
    assert hashlib.sha256(raw).hexdigest() in page
    bad = re.findall(r"<td class='bad'>([^<]+)</td>", page)
    assert bad == ["338"]                                       # port 3 hold drop, the only value outside its limit
    assert "first pressure hold did not pass" in page           # port 2's retry is explained, not hidden
    assert "Accept with conditions" in page and "Signature" in page
    assert "<script" not in page


def test_report_marks_a_clean_rack_pass_and_a_failed_connect_by_the_records_own_verdict():
    import re

    from scripts.render_record import render
    clean, _l, _c = asyncio.run(run(7, faults={}, verbose=False))
    page = render(clean)
    assert "badge pass" in page and "<td class='bad'>" not in page

    rec = __import__("copy").deepcopy(clean)                 # port 2 connect missed by angle, not by distance
    s = rec["ports"][1]["steps"][0]
    s.update(ok=False, check="connect:align", reason="Coupling 1.0 mm and 3.4 deg from the port.")
    s["measured"]["align_deg"] = 3.4
    rec["ports"][1].update(result="fail", steps=[s], failure={"step": "connect", "reason": s["reason"]})
    page = render(rec)
    assert re.findall(r"<td class='bad'>([^<]+)</td>", page) == [f"{s['measured']['align_mm']:.3g} / 3.4"]
    assert "Port 2 failed at connect" in page

    s["measured"] = {"duration_s": 130}                       # a timeout: no value to colour, reason still shown
    s.update(check="connect:timeout", reason="connect took 130 s; timeout is 120 s.")
    page = render(rec)
    assert "connect:timeout" in page and "timeout is 120 s" in page


def test_full_rack_run_on_so101_matches_the_modelled_arm_outcome():
    from sim.so101_rack import So101RackArm
    rec, _log, _ctx = asyncio.run(run(7, arm=So101RackArm(seed=7), verbose=False))
    assert not validate(rec)
    assert rec["result"]["status"] == "stopped" and rec["result"]["ports_passed"] == 2
    assert rec["rig"]["executor"]["name"] == "mujoco_so101"


# ---- desktop rig board path (hw/), run against the mock board ------------------------------------------
def _board_run(seed=7, faults=None, mock_kw=None):
    from hw.mock_board import MockBoard
    from hw.rig_link import HwFluid, RigLink
    faults = A.DEFAULT_FAULTS if faults is None else faults
    board = MockBoard(seed=seed, faults=faults, **(mock_kw or {}))
    link = RigLink(board)
    assert link.hello()["protocol"] == "loopwerks-rig/0"

    async def go():
        ctx = A.new_context(lambda *a, **k: asyncio.sleep(0), seed=seed, faults=faults, fluid=HwFluid(link))
        from agents.core import run_scripted
        await run_scripted(A.AGENT, ctx)
        return ctx.outputs["record"], board
    return asyncio.run(go())


def test_board_path_reaches_the_same_verdicts_as_the_sim_path():
    rec_hw, board = _board_run()
    rec_sim, _log, _ctx = asyncio.run(run(7, verbose=False))
    assert not validate(rec_hw)
    assert rec_hw["result"]["status"] == rec_sim["result"]["status"] == "stopped"
    assert [p["result"] for p in rec_hw["ports"]] == [p["result"] for p in rec_sim["ports"]]
    assert {m["cmd"] for m in board.log} >= {"hello", "dry_check", "fill", "flush", "purge", "hold", "leak"}


def test_board_path_passes_a_clean_rack():
    rec, _board = _board_run(seed=7, faults={})
    assert rec["result"]["status"] == "pass" and rec["result"]["ports_passed"] == 4


def test_board_trip_stops_the_rack_and_software_cannot_override_it():
    from hw.mock_board import MockBoard
    from hw.rig_link import BoardTripped, RigLink
    link = RigLink(MockBoard())
    with pytest.raises(BoardTripped):
        link.call("hold", port=1, bar=2.0, stabilise_s=30, hold_s=120)      # above the 1.5 bar trip
    with pytest.raises(BoardTripped):
        link.call("fill", port=1, max_ml=300)                                # latched: nothing else runs
    link.safe()                                                              # safe is always allowed


def test_metrics_match_the_simulated_rig_formulas():
    from hw import metrics as M
    t = F.port_truth(1, 1)
    t.leak_um, t.drift_k_per_s = 15.0, 0.001
    h = F.pressure_hold(t, 1, purge_s_total=300)
    n = len(h["pressure_trace_bar"])
    temps = [20 + h["temp_change_k"] * k / (n - 1) for k in range(n)]
    m = M.pressure_hold(h["pumped_ml"], 1.0, h["pressure_trace_bar"], temps, 30, 120, t.volume_l)
    assert m["compliance_ml_per_bar"] == pytest.approx(h["compliance_ml_per_bar"], rel=1e-3)
    assert m["compensated_drop_mbar"] == pytest.approx(h["compensated_drop_mbar"], rel=0.1, abs=3)
    assert M.ripple_pct([1.0, 1.0, 1.0]) == 0 and M.ripple_pct([0.9, 1.1]) == pytest.approx(10.0)


def test_hardware_arm_dry_run_with_mock_board_runs_the_whole_rack(tmp_path):
    import json as _json

    from hw.mock_board import MockBoard
    from hw.rig_link import HwFluid, RigLink
    from hw.so101 import So101HwArm
    from sim.so101_rack import port_mate
    taught = tmp_path / "taught.json"
    taught.write_text(_json.dumps({"ports": {str(i): {"nose_m": port_mate(i).tolist()} for i in (1, 2, 3, 4)}}))
    arm = So101HwArm(robot=None, taught_file=taught, dry_run=True)
    link = RigLink(MockBoard(seed=7, faults=A.DEFAULT_FAULTS))

    async def go():
        from agents.core import run_scripted
        ctx = A.new_context(lambda *a, **k: asyncio.sleep(0), seed=7, arm=arm, fluid=HwFluid(link))
        await run_scripted(A.AGENT, ctx)
        return ctx.outputs["record"]
    rec = asyncio.run(go())
    assert not validate(rec) and rec["result"]["status"] == "stopped"
    assert all(s["align_mm"] < 1.0 for s in arm.skills if s["skill"] == "connect")
