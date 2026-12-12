"""Run the rack commissioning scenario headless. SIMULATION ONLY.

    python -m scripts.run_rack                 # modelled arm (no physics)
    python -m scripts.run_rack --mujoco        # Rizon 4 in MuJoCo does every connect and disconnect
    python -m scripts.run_rack --arm so101     # SO-ARM 101 (the desktop rig v0 arm) in MuJoCo
    python -m scripts.run_rack --clean --out demo/clean   # no planted faults: the all-pass example record

Writes the commissioning record (JSON) and a short results summary (Markdown) to demo/ by default.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path

os.environ.setdefault("SCRIPTED_STEP_DELAY", "0")

from agents.core import run_scripted  # noqa: E402
from rig import agent as A  # noqa: E402
from rig.record import SCRIPTED_MODE, dumps, validate  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


async def run(seed: int = 7, faults: dict | None = None, arm=None, verbose: bool = True, on_event=None,
              live: bool = False, client=None):
    """live=True drives the agent with Claude through agents.core.LiveRunner (needs ANTHROPIC_API_KEY); the model's
    messages go into the record as its decisions, since the live agent has no scripted notes."""
    log: list[dict] = []
    holder: dict = {}

    async def emit(type_, agent, payload, persist=True):
        if not persist:
            return
        if live and type_ == "agent_message" and holder:
            st = holder["ctx"].data["rig"]
            st["decisions"].append({"agent": "commissioning", "t_s": round(st["clock"], 1), "note": payload["text"]})
        log.append({"type": type_, "agent": agent, "payload": payload})
        if on_event:
            on_event(type_, payload)
        if verbose and type_ == "agent_message":
            print(f"[agent] {payload['text']}")
        if verbose and type_ == "tool_result" and payload["tool"] in ("run_step", "repeat_purge"):
            o = payload["output"]
            if isinstance(o, dict) and "step" in o:
                print(f"   port {o['port']} {o['step']:<14} {'OK  ' if o['ok'] else 'FAIL'} {o['reason']}")

    ctx = A.new_context(emit, seed=seed, faults=faults, arm=arm)
    holder["ctx"] = ctx
    if live:
        from agents.core import LiveRunner, model_name
        await LiveRunner(client).run(A.AGENT, ctx, max_turns=80)
        ctx.outputs["record"]["agent_mode"] = f"live ({model_name()})"
    else:
        await run_scripted(A.AGENT, ctx)
        ctx.outputs["record"]["agent_mode"] = SCRIPTED_MODE
    return ctx.outputs["record"], log, ctx


def summary_md(rec: dict, wall_s: float, executor: str) -> str:
    r = rec["result"]
    lines = ["# Rack commissioning: results summary (SIMULATION)", "", rec["banner"], "",
             f"- Rack: {rec['rack']['rack_id']}, {rec['rack']['manifold']}",
             f"- Executor: {executor}. Agent mode: {rec.get('agent_mode', SCRIPTED_MODE)}.",
             f"- Status: **{r['status']}**. Ports passed {r['ports_passed']}, failed {r['ports_failed']}, "
             f"not run {r['ports_not_run']}.",
             f"- Stop reason: {r['stop_reason'] or 'none'}",
             f"- Simulated duration: {r['simulated_duration_s']} s. Wall time: {wall_s:.1f} s.",
             *([f"- Simulated time split: arm motion {t['arm_s'] / 60:.1f} min, rig checks {t['checks_s'] / 60:.1f} "
                f"min, fluid dwell {t['fluid_s'] / 60:.1f} min, other {t['other_s'] / 60:.1f} min."]
               if (t := r.get("time_breakdown", {}).get("total")) else []), "",
             "| Port | Result | Purges | Hold: raw drop (mbar) | Thermal part (mbar) | Compensated (mbar) | "
             "Compliance (ml/bar) | Leak rate (ml/min) |", "|---|---|---|---|---|---|---|---|"]
    for p in rec["ports"]:
        holds = [s for s in p["steps"] if s["step"] == "pressure_hold"]
        if holds:
            for h in holds:
                m = h["measured"]
                lines.append(f"| {p['port']} | {p['result']} | {p['purges']} | {m['drop_mbar']} | "
                             f"{m['thermal_part_mbar']} | {m['compensated_drop_mbar']} | "
                             f"{m['compliance_ml_per_bar']} | {m['leak_rate_ml_min']} |")
        else:
            lines.append(f"| {p['port']} | {p['result']} | {p['purges']} | | | | | |")
    lines += ["", "Limits (illustrative, desktop rig v0): compensated drop 10 mbar in 120 s at 1.0 bar, "
              "compliance 1.0 ml/bar, leak rate 0.05 ml/min.", "",
              "Agent notes:", ""] + [f"- {d.get('note') or d.get('summary')}" for d in rec["agent_decisions"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mujoco", action="store_true", help="same as --arm rizon4")
    ap.add_argument("--arm", choices=["modelled", "rizon4", "so101"], default="modelled")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--detect", choices=["uniform", "camera"], default="uniform",
                    help="SO-101 only: port detection by seeded uniform error or by wrist camera and ArUco markers")
    ap.add_argument("--live", action="store_true", help="drive the agent with Claude (needs ANTHROPIC_API_KEY)")
    ap.add_argument("--clean", action="store_true", help="no planted faults: every port should pass")
    ap.add_argument("--out", default=str(ROOT / "demo"))
    a = ap.parse_args()
    if a.live and not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("--live needs ANTHROPIC_API_KEY set. Nothing was run.")
    arm = None
    if a.mujoco or a.arm == "rizon4":
        from sim.rack import RackArm
        arm = RackArm()
    elif a.arm == "so101":
        from sim.so101_rack import So101RackArm
        arm = So101RackArm(seed=a.seed, detect=a.detect)
    t0 = time.time()
    rec, _log, _ctx = asyncio.run(run(a.seed, faults={} if a.clean else None, arm=arm, live=a.live))
    wall = time.time() - t0
    errs = validate(rec)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rack_commissioning_record.json").write_text(dumps(rec))
    (out / "rack_commissioning_summary.md").write_text(summary_md(rec, wall, rec["rig"]["executor"]["name"]),
                                                       encoding="utf-8")
    print(f"\nRecord: {out / 'rack_commissioning_record.json'}  valid: {not errs} {errs or ''}")
    print(json.dumps(rec["result"]))


if __name__ == "__main__":
    main()
