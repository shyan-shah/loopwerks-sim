"""An in-process stand-in for the desktop rig v0 board, driven by the hidden truth in rig/fluid.py. SIMULATION ONLY.

It speaks the same line protocol as firmware/rig_v0, so the whole host stack (agent, state machine, RigLink,
HwFluid, metrics, record) can run end to end before any hardware exists, and the tests can check that the
hardware path and the simulated path reach the same verdicts. It also models the board's safety layer: over
pressure and a wet leak sensor trip and latch, exactly as the firmware does.
"""
from __future__ import annotations

import json
import random
from collections import deque

from rig import fluid as F

from .rig_link import PROTOCOL

P_TRIP_BAR = 1.5


class MockBoard:
    def __init__(self, seed: int = 7, faults: dict | None = None, emit_trip_on_wet: bool = True):
        self.seed, self.faults = seed, faults or {}
        self.out: deque[str] = deque()
        self.tripped: str | None = None
        self.leaked_ml: dict[int, float] = {}
        self.purged_s: dict[int, float] = {}
        self.attempts: dict[tuple, int] = {}
        self.emit_trip_on_wet = emit_trip_on_wet
        self.log: list[dict] = []

    # Transport interface ------------------------------------------------------------------------------------
    def write_line(self, line: str) -> None:
        msg = json.loads(line)
        self.log.append(msg)
        try:
            reply = self._handle(msg)
            self.out.append(json.dumps({"id": msg["id"], "ok": True, **reply}))
        except _Trip as e:
            self.out.append(json.dumps({"id": msg["id"], "ok": False, "error": f"tripped: {e}"}))
        except Exception as e:                                 # noqa: BLE001  report, never crash the link
            self.out.append(json.dumps({"id": msg["id"], "ok": False, "error": str(e)}))

    def read_line(self, timeout_s: float) -> str | None:
        return self.out.popleft() if self.out else None

    # Board behaviour ----------------------------------------------------------------------------------------
    def _truth(self, port: int) -> F.PortTruth:
        return F.port_truth(self.seed, port, self.faults.get(port))

    def _attempt(self, port: int, step: str) -> int:
        k = (port, step)
        self.attempts[k] = self.attempts.get(k, 0) + 1
        return self.attempts[k]

    def _trip(self, reason: str):
        self.tripped = reason
        self.out.append(json.dumps({"evt": "trip", "reason": reason}))
        raise _Trip(reason)

    def _handle(self, m: dict) -> dict:
        cmd = m["cmd"]
        if cmd == "hello":
            return {"protocol": PROTOCOL, "fw": "mock", "p_trip_bar": P_TRIP_BAR, "heartbeat_timeout_s": 2.0}
        if cmd == "safe":
            return {"pump": False, "vent": True}
        if self.tripped:
            raise _Trip(self.tripped)
        port = m.get("port")
        if cmd == "status":
            return {"tripped": self.tripped, "p_bar": 0.0, "wet": False}
        if m.get("bar", 0) > P_TRIP_BAR:
            self._trip("over_pressure")
        t = self._truth(port)
        if cmd == "dry_check":
            d = F.dry_check(t, self.seed)
            n = 16
            return {"window_s": d["window_s"],
                    "trace_bar": [round(m["bar"] - d["drop_mbar"] / 1000 * k / (n - 1), 5) for k in range(n)]}
        if cmd == "fill":
            f = F.fill(t, self.seed)
            return {"pumped_ml": min(f["volume_in_l"] * 1000, m["max_ml"]), "duration_s": f["duration_s"],
                    "stopped_by": "full_sensor" if f["volume_in_l"] * 1000 < m["max_ml"] else "max_ml"}
        if cmd == "flush":
            f = F.flush(t, self.seed)
            r = random.Random(f"{self.seed}:{port}:flushtrace")
            return {"flow_trace_lpm": [round(f["flow_lpm"] * (min(1, k / 5)) + r.gauss(0, 0.005), 4)
                                       for k in range(40)], "duration_s": f["duration_s"]}
        if cmd == "purge":
            a = self._attempt(port, "purge")
            p = F.purge(t, self.seed, self.purged_s.get(port, 0.0), attempt=a, max_s=m["max_s"],
                        ripple_limit_pct=m["limit_pct"], settle_s=m["settle_s"], min_s=m["min_s"])
            self.purged_s[port] = self.purged_s.get(port, 0.0) + p["purge_s"]
            return {"ripple_trace_pct": p["ripple_trace_pct"], "purge_s": p["purge_s"], "converged": p["converged"]}
        if cmd == "hold":
            a = self._attempt(port, "hold")
            h = F.pressure_hold(t, self.seed, self.purged_s.get(port, 0.0), attempt=a, test_bar=m["bar"],
                                stabilise_s=m["stabilise_s"], hold_s=m["hold_s"])
            self.leaked_ml[port] = h["leaked_ml"]
            n = len(h["pressure_trace_bar"])
            temps = [20.0 + h["temp_change_k"] * k / max(n - 1, 1) for k in range(n)]
            return {"pumped_ml": h["pumped_ml"], "pres_bar": h["pressure_trace_bar"], "temp_c": temps}
        if cmd == "leak":
            wet = self.leaked_ml.get(port, 0.0) >= F.LEAK_SENSOR_WET_ML
            if wet and self.emit_trip_on_wet:
                self._trip("leak_sensor")                        # as the firmware: a wet sensor trips the board
            return {"wet": wet}
        if cmd == "drain":
            return {"drained_ml": round(t.volume_l * 1000, 1), "duration_s": 10}
        raise ValueError(f"unknown command {cmd!r}")


class _Trip(Exception):
    pass
