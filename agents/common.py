"""Shared helpers for agent modules."""
from __future__ import annotations

import asyncio

from cell.parts import PARTS
from cell.station import run_attempt

from .core import JobContext, ToolError

GROUND_RULES = """
Ground rules (non-negotiable):
- Every number you state (pressures, flows, forces, counts) must come from a tool result in this
  conversation. Never estimate, extrapolate or invent a figure yourself.
- The cell is not built. Every result in this demo is simulated and must be called simulated.
- The limits are illustrative values for the demo. Never say they come from a standard, and never claim
  certification, accreditation or compliance. Loopwerks is not a certification body.
- Be concise and specific, like a test engineer writing in a shift log: short sentences, units always,
  no marketing language.
- Finish by calling your submit tool exactly once.
""".strip()


def entry_for(ctx: JobContext, serial: str) -> dict:
    for p in ctx.data["parts"]:
        if p["serial"] == serial:
            return p
    raise ToolError(f"Unknown serial '{serial}'")


def run_and_queue(ctx: JobContext, entry: dict, attempt: int) -> tuple[dict, list[tuple[str, dict]]]:
    """Run one simulated attempt, advance the cell clock and return the events that describe it."""
    recipe = ctx.data["recipes"][entry["part_number"]]
    executor = ctx.data.get("executor")
    live = bool(executor and executor.live)      # a physics executor: emit each item as it finishes
    events = []

    def on_item(x: dict) -> None:
        ctx.data["clock"] += x["duration_s"]
        base = {"serial": entry["serial"], "t_s": ctx.data["clock"], "simulated": True}
        if x["kind"] == "step":
            ev = ("cell_step", {**base, **{k: v for k, v in x.items() if k != "kind"}})
        else:
            ev = ("test_result", {**base, **{k: v for k, v in x.items() if k != "kind"}})
        if live:
            emit_from_thread(ctx, *ev)
        else:
            events.append(ev)

    att = run_attempt(entry, recipe, PARTS[entry["part_number"]]["nominal_dp_kpa"], ctx.data["seed"], attempt,
                      executor=executor, on_item=on_item)
    ctx.data["attempts"].setdefault(entry["serial"], []).append(att)
    return att, events


def emit_from_thread(ctx: JobContext, type_: str, payload: dict, persist: bool = True, gate: bool = True) -> None:
    """Emit an event from the physics thread, in order, then honour Pause and Step between robot steps."""
    loop = ctx.data.get("loop")
    if loop is None or not loop.is_running():      # called on the loop thread itself (tests, scripts)
        ctx.pending.append((type_, payload))
        return
    asyncio.run_coroutine_threadsafe(ctx.emit(type_, None, payload, persist), loop).result()
    if gate:
        asyncio.run_coroutine_threadsafe(ctx.control.wait(0.0), loop).result()
