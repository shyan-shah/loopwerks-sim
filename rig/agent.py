"""Commissioning Agent: runs the seven steps on every port of a rack and writes the record.

SIMULATION ONLY. Same pattern as the end of line cell: the agent chooses, deterministic tools compute and check.
The state machine in rig/sequence.py refuses any illegal move, so a wrong choice by the agent comes back as an
error, never as a wrong record. Scripted by default; a live (Claude) run uses the same tools and has not been done.

The agent is never in the safety loop. On the real rig, hard pressure limits, the relief valve, leak sensors and
the e-stop live in a separate safety layer the agent cannot command (RIG_V0_DESIGN.md section 2).
"""
from __future__ import annotations

from agents.common import GROUND_RULES
from agents.core import AgentDef, JobContext, ScriptedSession, Tool, ToolError

from . import fluid as F
from hw.rig_link import BoardTripped
from .record import rack_record
from .sequence import LIMITS, STEPS, PortRun, SequenceError

SYSTEM = f"""You are the Commissioning Agent on a Loopwerks rig that commissions the liquid cooling loops of an
AI rack. The rig couples to each manifold port in turn and runs seven steps: connect (with a low pressure dry
check before any liquid), fill, flush, purge air, pressure hold, leak check, record.

Process:
1. Call get_rack_plan.
2. For each port, call run_step for each step in order. Read every result.
3. If a pressure hold shows trapped air (repeat_purge_allowed is true), you may call repeat_purge once, then run
   the pressure hold again. Otherwise never repeat a step.
4. If a result says stop_rack, call stop_rack straight away with the reason. Do not run any other port.
   Any other failure: the port has failed; move to the next port.
5. Call submit_record with the rack status and a short summary for the commissioning engineer, quoting the
   measured value and limit for every failure. The engineer signs off, never you.

{GROUND_RULES}"""

RACK = {"rack_id": "RACK-SIM-01", "site": "Simulated data hall (fictional)",
        "manifold": "Mock vertical manifold, 40 x 40 mm tube, 4 G1/4 ports at 80 mm pitch",
        "ports": [1, 2, 3, 4], "fluid": "Water (simulated)"}
DEFAULT_FAULTS = {2: "stubborn_air", 3: "leak"}


class ModelledArm:
    """No robot: a connect reports a small seeded misalignment and a fixed motion time."""
    name, live = "modelled", False

    def __init__(self, seed: int = 0):
        import random
        self.r = random.Random(f"{seed}:arm")
        self.t = 0.0

    def connect(self, port: int) -> dict:
        self.t += 25
        return {"align_mm": round(self.r.uniform(0.3, 1.5), 2), "align_deg": round(self.r.uniform(0.1, 0.8), 2),
                "motion_s": 25.0}

    def disconnect(self, port: int) -> dict:
        self.t += 15
        return {"motion_s": 15.0}

    def park(self) -> dict:
        return {"motion_s": 0.0}

    def dwell(self, seconds: float) -> None:
        pass

    def summary(self) -> dict:
        return {"name": self.name, "simulated": True, "motion_s": self.t}


def _state(ctx: JobContext) -> dict:
    return ctx.data["rig"]


def _plan(ctx: JobContext, _inp: dict) -> dict:
    return {"rack": RACK, "steps": STEPS, "limits": LIMITS, "simulated": True}


def _run_for(ctx: JobContext, port: int) -> PortRun:
    st = _state(ctx)
    if st["stopped"]:
        raise ToolError(f"The rack is stopped ({st['stop_reason']}). No further steps.")
    if port not in RACK["ports"]:
        raise ToolError(f"Port {port} is not on this manifold.")
    runs = st["runs"]
    if port not in runs:
        if any(r.state not in ("recorded", "failed") for r in runs.values()):
            raise ToolError("Finish the current port before starting another.")
        runs[port] = PortRun(port)
    return runs[port]


def _measure(ctx: JobContext, run: PortRun, step: str) -> dict:
    st = _state(ctx)
    seed, arm = st["seed"], st["arm"]
    hw = st.get("fluid")
    if hw is not None:                                      # desktop rig board (real, or hw/mock_board.py)
        if step == "connect":
            a = arm.connect(run.port)
            m = hw.measure("connect", run.port)
            return {"align_mm": a["align_mm"], "align_deg": a["align_deg"], "dry_drop_mbar": m["dry_drop_mbar"],
                    "dry_trace_mbar": m["dry_trace_mbar"], "arm_motion_s": a["motion_s"],
                    "duration_s": a["motion_s"] + m["duration_s"]}
        if step == "record":
            m = hw.measure("record", run.port)
            d = arm.disconnect(run.port)
            return {"record_id": f"{RACK['rack_id']}-P{run.port}", "arm_motion_s": d["motion_s"],
                    "duration_s": d["motion_s"] + m["duration_s"]}
        return hw.measure(step, run.port, run.purge_s_total, attempt=run.purges + (1 if step == "purge" else 0))
    truth = F.port_truth(seed, run.port, st["faults"].get(run.port))
    if step == "connect":
        a = arm.connect(run.port)
        dry = F.dry_check(truth, seed)
        return {"align_mm": a["align_mm"], "align_deg": a["align_deg"], "dry_drop_mbar": dry["drop_mbar"],
                "dry_trace_mbar": dry["trace_mbar"], "arm_motion_s": a["motion_s"],
                "duration_s": a["motion_s"] + dry["duration_s"]}
    if step == "fill":
        return F.fill(truth, seed)
    if step == "flush":
        return F.flush(truth, seed)
    if step == "purge":
        return F.purge(truth, seed, run.purge_s_total, attempt=run.purges + 1)
    if step == "pressure_hold":
        h = F.pressure_hold(truth, seed, run.purge_s_total, attempt=run.purges)
        st["leaked_ml"][run.port] = h.pop("leaked_ml")          # hidden truth: only the leak sensor sees it
        return h
    if step == "leak_check":
        last = next(s for s in reversed(run.steps) if s["step"] == "pressure_hold")["measured"]
        lc = F.leak_check({"leaked_ml": st["leaked_ml"].get(run.port, 0.0),
                           "leak_rate_ml_min": last["leak_rate_ml_min"]}, truth, seed)
        return lc
    # record: close the port. Drain to the rig tank is modelled, then the arm disconnects.
    d = arm.disconnect(run.port)
    return {"record_id": f"{RACK['rack_id']}-P{run.port}", "arm_motion_s": d["motion_s"],
            "duration_s": d["motion_s"] + 10}


def _advance(ctx: JobContext, m: dict) -> None:
    ctx.data["rig"]["clock"] += m.get("duration_s", 0)
    ctx.data["rig"]["timeline"].append({"t_s": round(ctx.data["rig"]["clock"], 1)})


def _summary(res: dict) -> dict:
    keep = {k: v for k, v in res["measured"].items() if not k.endswith("trace_pct") and not k.endswith("trace_bar")
            and not k.endswith("trace_mbar")}
    return {"port": None, "step": res["step"], "ok": res["ok"], "reason": res["reason"], "measured": keep,
            "state": res["state"], "repeat_purge_allowed": res["repeat_purge_allowed"],
            "stop_rack": res["stop_rack"], "simulated": True}


def _run_step(ctx: JobContext, inp: dict) -> dict:
    port, step = int(inp["port"]), inp["step"]
    run = _run_for(ctx, port)
    try:
        run.check_allowed(step)
    except SequenceError as e:
        raise ToolError(str(e)) from e
    try:
        m = _measure(ctx, run, step)
    except BoardTripped as e:      # the board's own safety layer stopped the rig; the agent must now stop the rack
        run.state, run.failure = "failed", {"step": step, "check": f"{step}:board_trip",
                                            "reason": f"Rig board safety trip: {e}", "stop_rack": True}
        return {"port": port, "step": step, "ok": False, "reason": f"Rig board safety trip: {e}",
                "state": "failed", "repeat_purge_allowed": False, "stop_rack": True, "measured": {}}
    res = run.apply(step, m)
    _advance(ctx, m)
    ctx.data["rig"]["events"].append({"port": port, **res, "t_s": ctx.data["rig"]["clock"]})
    if not res["ok"] and not res["repeat_purge_allowed"] and not res["stop_rack"] and step != "record":
        d = ctx.data["rig"]["arm"].disconnect(port)            # failed port: drain, disconnect, move on
        ctx.data["rig"]["clock"] += d["motion_s"]
    out = _summary(res)
    out["port"] = port
    return out


def _repeat_purge(ctx: JobContext, inp: dict) -> dict:
    port = int(inp["port"])
    run = _run_for(ctx, port)
    try:
        run.check_allowed("purge", repeat_purge=True)
    except SequenceError as e:
        raise ToolError(str(e)) from e
    st = _state(ctx)
    truth = F.port_truth(st["seed"], port, st["faults"].get(port))
    if st.get("fluid") is not None:
        m = st["fluid"].measure("purge", port, run.purge_s_total, attempt=run.purges + 1, min_s=120)
    else:
        m = F.purge(truth, st["seed"], run.purge_s_total, attempt=run.purges + 1, min_s=120)
    m["mode"] = "extended purge: high point vents cycled for at least 120 s"
    res = run.apply("purge", m, repeat_purge=True)
    _advance(ctx, m)
    st["events"].append({"port": port, **res, "t_s": st["clock"]})
    if not res["ok"]:
        st["clock"] += st["arm"].disconnect(port)["motion_s"]
    out = _summary(res)
    out["port"] = port
    return out


def _stop(ctx: JobContext, inp: dict) -> dict:
    st = _state(ctx)
    failed = [r for r in st["runs"].values() if r.failure and r.failure["stop_rack"]]
    if not failed:
        raise ToolError("Nothing requires a rack stop. Stop is for a failure that may put liquid outside the loop.")
    st["stopped"], st["stop_reason"] = True, inp["reason"]
    port = failed[0].port
    d = st["arm"].disconnect(port)                              # depressurise, close valves, disconnect, park
    st["arm"].park()
    st["clock"] += d["motion_s"] + 20
    return {"stopped": True, "port": port, "actions": ["pump off", "isolation valves closed",
                                                       "loop depressurised to the rig tank", "coupling disconnected",
                                                       "arm parked", "human called"], "simulated": True}


def _submit(ctx: JobContext, inp: dict) -> dict:
    st = _state(ctx)
    runs = st["runs"]
    any_fail = any(r.state == "failed" for r in runs.values())
    all_done = all(p in runs and runs[p].state == "recorded" for p in RACK["ports"])
    if inp["status"] == "pass" and not all_done:
        raise ToolError("Cannot pass the rack: not every port passed all seven steps.")
    if inp["status"] == "stopped" and not st["stopped"]:
        raise ToolError("The rack was not stopped. Call stop_rack first if a failure requires it.")
    if inp["status"] == "fail" and not any_fail:
        raise ToolError("No port failed.")
    if not st["stopped"] and not all(p in runs and runs[p].state in ("recorded", "failed") for p in RACK["ports"]):
        raise ToolError("Ports are still to run. Run every port, or stop the rack.")
    rec = rack_record(RACK, [runs[p] for p in sorted(runs)], st["decisions"] + [
        {"agent": "commissioning", "decision": inp["status"], "summary": inp["summary"]}],
        inp["status"], st["stop_reason"], st["clock"], st["arm"].summary(), st["seed"])
    ctx.outputs["record"] = rec
    return {"recorded": True, "status": inp["status"], "ports": [(p["port"], p["result"]) for p in rec["ports"]]}


def _note(ctx: JobContext, text: str) -> None:
    ctx.data["rig"]["decisions"].append({"agent": "commissioning", "t_s": round(ctx.data["rig"]["clock"], 1),
                                         "note": text})


TOOLS = [
    Tool("get_rack_plan", "The rack, its manifold ports, the seven steps and every limit and timeout.",
         {"type": "object", "properties": {}, "additionalProperties": False}, _plan),
    Tool("run_step", "Run the next step on a port. The rig measures; the state machine checks the limit and "
         "refuses an out of order step. Returns the measured values, pass or fail, reason, and what is allowed next.",
         {"type": "object", "additionalProperties": False, "required": ["port", "step"],
          "properties": {"port": {"type": "integer"}, "step": {"type": "string", "enum": STEPS}}}, _run_step),
    Tool("repeat_purge", "An extended purge after a pressure hold showed trapped air. Allowed once per port.",
         {"type": "object", "additionalProperties": False, "required": ["port"],
          "properties": {"port": {"type": "integer"}}}, _repeat_purge),
    Tool("stop_rack", "Stop the rack after a failure that may put liquid outside the loop: pump off, valves closed, "
         "depressurise, disconnect, park, call a human.",
         {"type": "object", "additionalProperties": False, "required": ["reason"],
          "properties": {"reason": {"type": "string"}}}, _stop),
    Tool("submit_record", "Write the commissioning record for the rack. Ends your turn.",
         {"type": "object", "additionalProperties": False, "required": ["status", "summary"],
          "properties": {"status": {"type": "string", "enum": ["pass", "fail", "stopped"]},
                         "summary": {"type": "string"}}}, _submit, terminal=True),
]


def build_task(ctx: JobContext) -> str:
    return f"Commission rack {RACK['rack_id']}: ports {RACK['ports']}. Write the record."


async def scripted(s: ScriptedSession) -> None:
    plan = await s.tool("get_rack_plan", {})
    await s.say(f"Rack {plan['rack']['rack_id']}, {len(plan['rack']['ports'])} ports. Seven steps per port. "
                "Simulated rig.")
    for port in plan["rack"]["ports"]:
        await s.say(f"Port {port}: coupling and running the sequence.")
        step_i = 0
        while step_i < len(STEPS):
            step = STEPS[step_i]
            res = await s.tool("run_step", {"port": port, "step": step})
            if res["ok"]:
                step_i += 1
                continue
            if res["repeat_purge_allowed"]:
                c = res["measured"]["compliance_ml_per_bar"]
                msg = (f"Port {port}: {res['reason']} The loop took {c:g} ml per bar, so air is still trapped "
                       "at a high point that the flow ripple cannot see. One extended purge, then hold again.")
                await s.say(msg)
                _note(s.ctx, msg)
                rp = await s.tool("repeat_purge", {"port": port})
                if rp["ok"]:
                    continue                               # the state machine now expects pressure_hold again
                msg = f"Port {port}: extended purge did not converge. {rp['reason']} Port failed."
                await s.say(msg)
                _note(s.ctx, msg)
                break
            if res["stop_rack"]:
                rest = [p for p in plan["rack"]["ports"] if p > port]
                msg = (f"Port {port} failed {step}: {res['reason']} Liquid may be outside the loop. Stopping the "
                       "rack and calling a human." + (f" Port{'s' if len(rest) > 1 else ''} "
                                                      f"{', '.join(map(str, rest))} will not run." if rest else ""))
                await s.say(msg)
                _note(s.ctx, msg)
                await s.tool("stop_rack", {"reason": res["reason"]})
                await _close(s, "stopped")
                return
            msg = f"Port {port} failed {step}: {res['reason']} Port drained and disconnected. Moving on."
            await s.say(msg)
            _note(s.ctx, msg)
            break
    st = s.ctx.data["rig"]
    await _close(s, "fail" if any(r.state == "failed" for r in st["runs"].values()) else "pass")


async def _close(s: ScriptedSession, status: str) -> None:
    st = s.ctx.data["rig"]
    lines = []
    for p in RACK["ports"]:
        r = st["runs"].get(p)
        if r is None:
            lines.append(f"port {p} not run")
        elif r.state == "recorded":
            lines.append(f"port {p} passed" + (f" after {r.purges} purges" if r.purges > 1 else ""))
        else:
            lines.append(f"port {p} failed at {r.failure['step']}: {r.failure['reason'].rstrip('.')}")
    summary = (f"Simulated results. Rack {RACK['rack_id']} {status}. " + "; ".join(lines) +
               ". Awaiting sign-off by a commissioning engineer.")
    await s.say(summary)
    await s.tool("submit_record", {"status": status, "summary": summary})


AGENT = AgentDef("commissioning", "Commissioning Agent", "Runs the seven steps per port and writes the record",
                 SYSTEM, TOOLS, build_task, scripted)


def new_context(emit_fn, seed: int = 7, faults: dict | None = None, arm=None, fluid=None) -> JobContext:
    ctx = JobContext(job_id="RACK-RUN", raw_spec={"rack": RACK["rack_id"]}, emit_fn=emit_fn, mode="scripted")
    arm = arm or ModelledArm(seed)
    ctx.data["executor"] = arm
    ctx.data["rig"] = {"seed": seed, "faults": DEFAULT_FAULTS if faults is None else faults, "arm": arm,
                       "runs": {}, "stopped": False, "stop_reason": "", "clock": 0.0, "events": [],
                       "decisions": [], "timeline": [], "leaked_ml": {}, "fluid": fluid}
    return ctx
