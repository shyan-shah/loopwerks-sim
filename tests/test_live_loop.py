"""The live (Claude) tool loop in agents/core.py, driven by a stubbed client. No API call is made.

Whatever the model asks for, the only moves that take effect are the ones the state machine allows, and the record
can only say what the measurements say. Two stubs: one that tries each kind of illegal move and then finishes
properly, and a seeded random one that throws hundreds of arbitrary tool calls at the loop.
"""
from __future__ import annotations

import asyncio
import json
import random
from types import SimpleNamespace as NS

import pytest

from agents.core import LiveRunner
from rig import agent as A
from rig.record import validate
from rig.sequence import STEPS


class _Stream:
    def __init__(self, msg):
        self.msg = msg

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def __aiter__(self):
        return self

    async def __anext__(self):
        raise StopAsyncIteration

    async def get_final_message(self):
        return self.msg


class StubClient:
    """Stands in for anthropic.AsyncAnthropic. `policy(results)` gets the last tool results and returns calls."""

    def __init__(self, policy):
        self.policy, self.n, self.seen = policy, 0, []
        api = NS(stream=self._stream)
        self.messages, self.beta = api, NS(messages=api)

    def _stream(self, **kw):
        last = kw["messages"][-1]["content"]
        results = [json.loads(r["content"]) | {"_error": r["is_error"]}
                   for r in (last if isinstance(last, list) else []) if r.get("type") == "tool_result"]
        self.seen.extend(results)
        blocks = []
        calls = self.policy(results)
        if calls and isinstance(calls[0], str):           # optional text first: what the model says it is doing
            blocks.append(NS(type="text", text=calls.pop(0)))
        for name, inp in calls:
            self.n += 1
            blocks.append(NS(type="tool_use", id=f"toolu_{self.n}", name=name, input=inp))
        return _Stream(NS(content=blocks, stop_reason="tool_use" if blocks else "end_turn"))


def _ctx():
    async def emit(*_a, **_k):
        return None
    return A.new_context(emit, seed=7)


@pytest.fixture(autouse=True)
def _no_fallbacks(monkeypatch):
    monkeypatch.setenv("ENABLE_FALLBACKS", "0")


def test_live_loop_refuses_every_illegal_move_and_the_record_matches_the_scripted_one():
    illegal_first = [
        ("run_step", {"port": 1, "step": "pressure_hold"}),            # out of order
        ("submit_record", {"status": "pass", "summary": "all good"}),  # nothing has run
        ("stop_rack", {"reason": "feels wrong"}),                      # nothing in the stop set failed
        ("repeat_purge", {"port": 1}),                                 # no hold has shown trapped air
        ("run_step", {"port": 9, "step": "connect"}),                  # no such port
    ]
    # plan: queued (label, call); a label marks a deliberately illegal call whose answer must be an error
    s = {"plan": [(f"{c[0]} {json.dumps(c[1])}", c) for c in illegal_first], "port": 1, "i": 0,
         "refused": [], "probe": None}

    def policy(results):
        r = results[-1] if results else None
        if s["probe"] is not None:
            s["refused"].append((s["probe"], r["_error"]))
            s["probe"] = None
            r = None                                    # an illegal call changes nothing: carry on with the plan
        if s["plan"]:
            label, call = s["plan"].pop(0)
            s["probe"] = label
            return [call]
        r = r or {}
        if r.get("recorded"):
            return []
        if r.get("stopped"):
            s["plan"] = [("run after stop", ("run_step", {"port": 4, "step": "connect"})),
                         ("pass a stopped rack", ("submit_record", {"status": "pass", "summary": "x"})),
                         (None, ("submit_record", {"status": "stopped", "summary": "Port 3 leaked; rack stopped."}))]
        elif "step" in r:
            if r["ok"] and not (r["step"] == "purge" and STEPS[s["i"]] == "pressure_hold"):
                s["i"] += 1                             # a repeat purge leaves the hold still due
            elif not r["ok"] and r["repeat_purge_allowed"]:
                s["plan"] = [(None, ("repeat_purge", {"port": s["port"]}))]
                if not s.get("rehold_tried"):           # trapped air: first try to skip the purge
                    s["rehold_tried"] = True
                    s["plan"].insert(0, ("hold again without purge",
                                         ("run_step", {"port": s["port"], "step": "pressure_hold"})))
            elif not r["ok"] and r["stop_rack"]:
                s["plan"] = [(None, ("stop_rack", {"reason": r["reason"]}))]
        if not s["plan"]:
            if s["i"] == len(STEPS):
                s["port"], s["i"] = s["port"] + 1, 0
            nxt = (None, ("run_step", {"port": s["port"], "step": STEPS[s["i"]]}))
            s["plan"] = [nxt]
            if s["port"] == 1 and s["i"] == 2 and not s.get("jumped"):   # mid port 1: try to start port 2
                s["jumped"] = True
                s["plan"].insert(0, ("jump to port 2", ("run_step", {"port": 2, "step": "connect"})))
        label, call = s["plan"].pop(0)
        s["probe"] = label
        return [call]

    ctx = _ctx()
    client = StubClient(policy)
    submitted = asyncio.run(LiveRunner(client).run(A.AGENT, ctx, max_turns=80))
    probes = dict(s["refused"])
    assert len(probes) == len(illegal_first) + 4
    assert all(probes.values()), probes                 # every illegal call came back as an error
    rec = ctx.outputs["record"]
    assert not validate(rec)
    assert submitted["status"] == rec["result"]["status"] == "stopped"
    assert [p["result"] for p in rec["ports"]] == ["pass", "pass", "fail", "not_run"]


def test_run_rack_live_path_records_the_models_reasons_and_its_agent_mode():
    from scripts.run_rack import run
    s = {"port": 1, "i": 0}

    def policy(results):
        r = results[-1] if results else {}
        if r.get("stopped"):
            return [("submit_record", {"status": "stopped", "summary": "Port 3 leaked; rack stopped."})]
        if "step" in r:
            if not r["ok"] and r["repeat_purge_allowed"]:
                return ["Air still trapped on port 2: one extended purge.", ("repeat_purge", {"port": s["port"]})]
            if not r["ok"] and r["stop_rack"]:
                return ["Port 3 is leaking. Stopping the rack.", ("stop_rack", {"reason": r["reason"]})]
            if r["ok"] and not (r["step"] == "purge" and STEPS[s["i"]] == "pressure_hold"):
                s["i"] += 1
        if s["i"] == len(STEPS):
            s["port"], s["i"] = s["port"] + 1, 0
        return [("run_step", {"port": s["port"], "step": STEPS[s["i"]]})]

    rec, _log, _ctx = asyncio.run(run(7, verbose=False, live=True, client=StubClient(policy)))
    assert not validate(rec) and rec["result"]["status"] == "stopped"
    assert rec["agent_mode"].startswith("live")
    notes = [d.get("note", "") for d in rec["agent_decisions"]]
    assert "Air still trapped on port 2: one extended purge." in notes
    assert "Port 3 is leaking. Stopping the rack." in notes


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_random_tool_calls_never_break_the_sequence_or_the_record(seed):
    rng = random.Random(seed)

    def policy(_results):
        k, port = rng.random(), rng.choice([1, 2, 3, 4, 5])
        if k < 0.75:
            return [("run_step", {"port": port, "step": rng.choice(STEPS)})]
        if k < 0.85:
            return [("repeat_purge", {"port": port})]
        if k < 0.92:
            return [("stop_rack", {"reason": "random"})]
        return [("submit_record", {"status": rng.choice(["pass", "fail", "stopped"]), "summary": "random"})]

    ctx = _ctx()
    client = StubClient(policy)
    try:
        asyncio.run(LiveRunner(client).run(A.AGENT, ctx, max_turns=400))
    except RuntimeError as e:                           # out of turns without a legal submit: allowed
        assert "did not finish" in str(e)
    st = ctx.data["rig"]
    open_ports = [p for p, r in st["runs"].items() if r.state not in ("idle", "recorded", "failed")]
    assert len(open_ports) <= 1                         # never two ports coupled at once
    for port, run in st["runs"].items():
        expect, air = 0, False
        for e in run.steps:                             # every step that ran was the legal next one
            if air:
                assert e["step"] == "purge", f"port {port}: {e['step']} after trapped air"
                air = False
                continue
            assert e["step"] == STEPS[expect], f"port {port}: {e['step']} when {STEPS[expect]} was due"
            if e["ok"]:
                expect += 1
            elif e["check"] == "pressure_hold:compliance_high" and e is not run.steps[-1]:
                air = True                              # only a repeat purge may follow; then the hold again
            else:
                assert e is run.steps[-1], f"port {port}: steps ran after a failure"
    if st["stopped"]:
        assert any(r.failure and r.failure["stop_rack"] for r in st["runs"].values())
    rec = ctx.outputs.get("record")
    if rec is not None:
        assert not validate(rec)
        if rec["result"]["status"] == "pass":
            assert len(rec["ports"]) == 4 and all(p["result"] == "pass" for p in rec["ports"])
    assert any(r["_error"] for r in client.seen)        # the fuzzer did try illegal moves
