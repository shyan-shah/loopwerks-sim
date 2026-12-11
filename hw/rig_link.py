"""Host side of the desktop rig v0 board link: a newline delimited JSON protocol over USB serial. UNTESTED ON HARDWARE.

The board (firmware/rig_v0/rig_v0.ino, an ESP32) owns the pump, the valves and the sensors, runs each timed
routine itself and returns raw traces. It also owns the hard limits: over pressure, a wet leak sensor or a lost
host heartbeat trips it, the pump stops, the vent opens, and the trip latches. The host never gets a command that
overrides a trip, and the agent never talks to the board directly: it calls run_step, rig/sequence.py checks the
numbers, and this module only moves data.

Wire format, one JSON object per line:
    host -> board   {"id": 7, "cmd": "hold", "port": 2, "bar": 1.0, "stabilise_s": 30, "hold_s": 120}
    board -> host   {"id": 7, "ok": true, "pumped_ml": 0.41, "pres_bar": [...], "temp_c": [...]}
                    {"id": 7, "ok": false, "error": "tripped: over_pressure"}
    board -> host   {"evt": "trip", "reason": "leak_sensor"}          (unsolicited, any time)
"""
from __future__ import annotations

import json
import time
from typing import Protocol

from rig import fluid as F
from rig.sequence import LIMITS

from . import metrics as M

PROTOCOL = "loopwerks-rig/0"


class Transport(Protocol):
    def write_line(self, line: str) -> None: ...
    def read_line(self, timeout_s: float) -> str | None: ...


class BoardTripped(RuntimeError):
    """The board's own safety layer stopped the rig. Treated as a stop of the rack, never retried by software."""


class BoardError(RuntimeError):
    pass


class SerialTransport:
    """USB serial to the ESP32. Needs pyserial (pip install pyserial)."""

    def __init__(self, port: str, baud: int = 115200):
        import serial                                    # optional dependency, only for real hardware
        self.s = serial.Serial(port, baud, timeout=0.1)
        time.sleep(2.0)                                  # ESP32 resets when the port opens
        self.s.reset_input_buffer()

    def write_line(self, line: str) -> None:
        self.s.write((line + "\n").encode())

    def read_line(self, timeout_s: float) -> str | None:
        end, buf = time.monotonic() + timeout_s, b""
        while time.monotonic() < end:
            buf += self.s.readline()
            if buf.endswith(b"\n"):
                return buf.decode(errors="replace").strip()
        return None


class RigLink:
    def __init__(self, transport: Transport):
        self.t, self.n = transport, 0
        self.events: list[dict] = []
        self.tripped: str | None = None

    def call(self, cmd: str, timeout_s: float = 30.0, **args) -> dict:
        if self.tripped:
            raise BoardTripped(self.tripped)
        self.n += 1
        self.t.write_line(json.dumps({"id": self.n, "cmd": cmd, **args}))
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            line = self.t.read_line(max(0.05, end - time.monotonic()))
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue                                    # boot chatter or a debug print
            if "evt" in msg:
                self.events.append(msg)
                if msg["evt"] == "trip":
                    self.tripped = msg.get("reason", "unknown")
                continue
            if msg.get("id") != self.n:
                continue
            if not msg.get("ok"):
                err = msg.get("error", "error")
                if err.startswith("tripped"):
                    self.tripped = err
                    raise BoardTripped(err)
                raise BoardError(f"{cmd}: {err}")
            return msg
        raise BoardError(f"{cmd}: no reply within {timeout_s:g} s")

    def hello(self) -> dict:
        r = self.call("hello", timeout_s=5)
        if r.get("protocol") != PROTOCOL:
            raise BoardError(f"board speaks {r.get('protocol')!r}, host expects {PROTOCOL!r}")
        return r

    def safe(self) -> None:
        """Pump off, valves closed, vent open. Allowed even after a trip."""
        tripped, self.tripped = self.tripped, None
        try:
            self.call("safe", timeout_s=5)
        finally:
            self.tripped = tripped


class HwFluid:
    """Runs one step on the board and returns the measurement dict rig/sequence.py expects."""

    def __init__(self, link: RigLink, loop_volume_l: float = F.LOOP_VOLUME_L):
        self.link, self.v = link, loop_volume_l
        self.last_hold: dict = {}

    def measure(self, step: str, port: int, purge_s_total: float = 0.0, attempt: int = 1,
                min_s: float = 0.0) -> dict:
        L, c = LIMITS, self.link.call
        if step == "connect":
            r = c("dry_check", port=port, bar=L["connect"]["dry_check_bar"], window_s=F.DRY_CHECK_S, timeout_s=60)
            d = M.dry_check(r["trace_bar"], r["window_s"])
            return {"dry_drop_mbar": d["drop_mbar"], "dry_trace_mbar": d["trace_mbar"], "duration_s": r["window_s"]}
        if step == "fill":
            max_ml = 1000 * self.v * (L["fill"]["volume_ratio_max"] + 0.05)   # board stops at full or this volume
            r = c("fill", port=port, max_ml=max_ml, timeout_s_board=L["fill"]["timeout_s"], timeout_s=90)
            return M.fill(r["pumped_ml"], r["duration_s"])
        if step == "flush":
            r = c("flush", port=port, turnovers=L["flush"]["turnovers"], volume_ml=1000 * self.v, timeout_s=400)
            return M.flush(r["flow_trace_lpm"], L["flush"]["turnovers"], r["duration_s"])
        if step == "purge":
            P = L["purge"]
            r = c("purge", port=port, max_s=P["timeout_s"] - 5, limit_pct=P["ripple_pct_max"],
                  settle_s=P["settle_s"], min_s=min_s, timeout_s=P["timeout_s"] + 30)
            return {"ripple_trace_pct": r["ripple_trace_pct"][:: max(1, len(r["ripple_trace_pct"]) // 30)],
                    "final_ripple_pct": r["ripple_trace_pct"][-1], "purge_s": r["purge_s"],
                    "converged": bool(r["converged"]), "duration_s": r["purge_s"]}
        if step == "pressure_hold":
            H = L["pressure_hold"]
            r = c("hold", port=port, bar=H["test_pressure_bar"], stabilise_s=H["stabilise_s"], hold_s=H["hold_s"],
                  timeout_s=H["stabilise_s"] + H["hold_s"] + 60)
            self.last_hold = M.pressure_hold(r["pumped_ml"], H["test_pressure_bar"], r["pres_bar"], r["temp_c"],
                                             H["stabilise_s"], H["hold_s"], self.v)
            return dict(self.last_hold)
        if step == "leak_check":
            r = c("leak", port=port, timeout_s=10)
            return M.leak_check(r["wet"], self.last_hold.get("leak_rate_ml_min", 0.0))
        if step == "record":
            r = c("drain", port=port, timeout_s=120)
            return {"drained_ml": r.get("drained_ml"), "duration_s": r.get("duration_s", 10)}
        raise ValueError(step)
