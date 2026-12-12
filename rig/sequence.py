"""The seven commissioning steps as a state machine, with limits, timeouts and failure transitions.

SIMULATION ONLY. Limits are illustrative values for the desktop rig v0 [ASSUMPTION], not from a standard or a
customer specification. This module is deterministic code: it decides whether a reading is inside its limit. The
agent decides only what to do next among the moves this state machine allows.

States per port:  idle -> connected -> filled -> flushed -> purged -> held -> leak_checked -> recorded
Any out of range result moves the port to "failed". A failure that can put liquid near the rack (a leak) also
stops the whole rack: the remaining ports are not run.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import fluid as F

STEPS = ["connect", "fill", "flush", "purge", "pressure_hold", "leak_check", "record"]
STATE_AFTER = {"connect": "connected", "fill": "filled", "flush": "flushed", "purge": "purged",
               "pressure_hold": "held", "leak_check": "leak_checked", "record": "recorded"}

# Limits and timeouts [ASSUMPTION, desktop rig v0]. One table, used by the code, the tests and RIG_V0_DESIGN.md.
LIMITS = {
    "connect": {"align_mm_max": 4.0, "align_deg_max": 3.0, "dry_check_bar": F.DRY_CHECK_BAR,
                "dry_drop_mbar_max": 5.0, "timeout_s": 120},
    "fill": {"volume_ratio_min": 0.80, "volume_ratio_max": 1.20, "nominal_volume_l": F.LOOP_VOLUME_L,
             "timeout_s": 60},
    "flush": {"flow_lpm_min": 0.9, "turnovers": F.FLUSH_TURNOVERS, "timeout_s": 300},
    "purge": {"ripple_pct_max": 0.1, "settle_s": 10, "timeout_s": 180, "max_purges": 2},
    "pressure_hold": {"test_pressure_bar": F.TEST_PRESSURE_BAR, "stabilise_s": F.STABILISE_S,
                      "hold_s": F.HOLD_S, "compliance_ml_per_bar_max": 1.0,
                      "compensated_drop_mbar_max": 10.0, "timeout_s": 240},
    "leak_check": {"leak_rate_ml_min_max": 0.05, "leak_sensor_wet": False, "timeout_s": 30},
    "record": {"timeout_s": 60},
}

# Failures after which liquid may be outside the loop: stop the rack, call a human.
STOP_RACK = {"pressure_hold:compensated_drop", "leak_check:leak_rate", "leak_check:leak_sensor", "fill:volume_high"}


class SequenceError(RuntimeError):
    """An illegal move: a step out of order, a repeat that is not allowed, or work after a stop."""


def evaluate(step: str, m: dict) -> tuple[bool, str, str]:
    """Check one step's measurements against LIMITS. Returns (ok, check_id, reason). Deterministic."""
    L = LIMITS[step]
    if m.get("duration_s", 0) > L["timeout_s"]:
        return False, f"{step}:timeout", f"{step} took {m['duration_s']:g} s; timeout is {L['timeout_s']} s."
    if step == "connect":
        if m["align_mm"] > L["align_mm_max"] or m["align_deg"] > L["align_deg_max"]:
            return False, "connect:align", (f"Coupling {m['align_mm']:.1f} mm and {m['align_deg']:.1f} deg from the "
                                            f"port; limits {L['align_mm_max']} mm and {L['align_deg_max']} deg.")
        if m["dry_drop_mbar"] > L["dry_drop_mbar_max"]:
            return False, "connect:dry_check", (f"Dry check dropped {m['dry_drop_mbar']:.1f} mbar at "
                                                f"{L['dry_check_bar']} bar; limit {L['dry_drop_mbar_max']} mbar. "
                                                "Coupling not sealed. No liquid sent.")
    elif step == "fill":
        ratio = m["volume_in_l"] / L["nominal_volume_l"]
        if ratio > L["volume_ratio_max"]:
            return False, "fill:volume_high", (f"Filled {m['volume_in_l']:.3f} l, {ratio:.0%} of nominal; limit "
                                               f"{L['volume_ratio_max']:.0%}. Liquid may be going elsewhere.")
        if ratio < L["volume_ratio_min"]:
            return False, "fill:volume_low", (f"Filled {m['volume_in_l']:.3f} l, {ratio:.0%} of nominal; limit "
                                              f"{L['volume_ratio_min']:.0%}. Blocked path or large air pocket.")
    elif step == "flush":
        if m["flow_lpm"] < L["flow_lpm_min"]:
            return False, "flush:flow_low", (f"Flush flow {m['flow_lpm']:.2f} l/min; minimum "
                                             f"{L['flow_lpm_min']} l/min. Restriction in the loop.")
    elif step == "purge":
        if not m["converged"]:
            return False, "purge:not_converged", (f"Flow ripple still {m['final_ripple_pct']:.2f} % after "
                                                  f"{m['purge_s']:g} s; limit {L['ripple_pct_max']} %.")
    elif step == "pressure_hold":
        if m["compensated_drop_mbar"] > L["compensated_drop_mbar_max"]:
            return False, "pressure_hold:compensated_drop", (
                f"Pressure fell {m['compensated_drop_mbar']:.1f} mbar in {L['hold_s']} s after temperature "
                f"correction; limit {L['compensated_drop_mbar_max']} mbar. Leak rate about "
                f"{m['leak_rate_ml_min']:.3f} ml/min.")
        if m["compliance_ml_per_bar"] > L["compliance_ml_per_bar_max"]:
            return False, "pressure_hold:compliance_high", (
                f"Loop took {m['compliance_ml_per_bar']:.2f} ml per bar; limit {L['compliance_ml_per_bar_max']}. "
                "Air still trapped.")
    elif step == "leak_check":
        if m["leak_sensor_wet"]:
            return False, "leak_check:leak_sensor", "Leak sensor under the joint is wet."
        if m["leak_rate_ml_min"] > L["leak_rate_ml_min_max"]:
            return False, "leak_check:leak_rate", (f"Leak rate {m['leak_rate_ml_min']:.3f} ml/min; limit "
                                                   f"{L['leak_rate_ml_min_max']} ml/min.")
    return True, f"{step}:ok", ""


@dataclass
class PortRun:
    """State machine for one port. Every step result goes through `apply`, which refuses illegal moves."""
    port: int
    state: str = "idle"
    steps: list = field(default_factory=list)
    purges: int = 0
    purge_s_total: float = 0.0
    failure: dict | None = None
    awaiting_purge: bool = False      # a hold showed trapped air: only a repeat purge (or a rack stop) may follow

    def next_step(self) -> str | None:
        if self.state in ("failed", "recorded"):
            return None
        done = [s for s in STEPS if STATE_AFTER[s] == self.state]
        return STEPS[0] if self.state == "idle" else STEPS[STEPS.index(done[0]) + 1]

    def check_allowed(self, step: str, repeat_purge: bool = False) -> None:
        if self.state == "failed":
            raise SequenceError(f"Port {self.port} has failed. No further steps.")
        if repeat_purge:
            if step != "purge" or self.state != "purged" or not self.awaiting_purge:
                raise SequenceError("A repeat purge is only allowed straight after a pressure hold showed trapped air.")
            if self.purges >= LIMITS["purge"]["max_purges"]:
                raise SequenceError(f"Port {self.port} has had {self.purges} purges; the limit is "
                                    f"{LIMITS['purge']['max_purges']}.")
            return
        if self.awaiting_purge:
            raise SequenceError(f"Port {self.port}: the hold showed trapped air. Only a repeat purge is allowed now.")
        if step != self.next_step():
            raise SequenceError(f"Port {self.port}: next step is {self.next_step()}, not {step}.")

    def apply(self, step: str, measured: dict, repeat_purge: bool = False) -> dict:
        self.check_allowed(step, repeat_purge)
        ok, check, reason = evaluate(step, measured)
        if step == "purge":
            self.purges += 1
            self.purge_s_total += measured["purge_s"]
        entry = {"step": step, "attempt": self.purges if step == "purge" else 1, "ok": ok, "check": check,
                 "reason": reason, "limits": LIMITS[step], "measured": measured}
        self.steps.append(entry)
        retry_air = (check == "pressure_hold:compliance_high" and self.purges < LIMITS["purge"]["max_purges"])
        self.awaiting_purge = retry_air
        if ok:
            self.state = STATE_AFTER[step]
        elif retry_air:
            self.state = "purged"            # stays purged: the only legal move is a repeat purge, or a stop
        else:
            self.state, self.failure = "failed", {"step": step, "check": check, "reason": reason,
                                                  "stop_rack": check in STOP_RACK}
        return {**entry, "state": self.state, "repeat_purge_allowed": retry_air,
                "stop_rack": bool(self.failure and self.failure["stop_rack"])}
