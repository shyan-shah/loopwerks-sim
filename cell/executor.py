"""Cell executors: what carries out the robot steps the agents ask for.

Every executor offers the same five verbs: load_part, connect, run_test, disconnect and sort (plus reseat and
changeover). The agents and the orchestrator do not know which one is in use.

- ModelledExecutor (default): no robot at all. Each step is a fixed, modelled duration.
- MujocoExecutor (sim/executor.py): a robot arm in a MuJoCo physics simulation performs each step.

In both, test results come from the deterministic test models in cell/station.py, never from the MuJoCo
physics. Pressure decay is computed by the gas model in cell/leak_model.py from a hidden leak size per part.
Nothing here is hardware.
"""
from __future__ import annotations

from . import station

SORT_TEXT = {"pass": "Place part on the pass conveyor", "quarantine": "Place part in the quarantine bin and tag it",
             "hold": "Move part to the hold rack, not tested"}


class ModelledExecutor:
    name = "modelled"
    live = False        # steps return at once, so the orchestrator paces and emits them itself

    def load_part(self, entry: dict) -> dict:
        return {"text": "Pick part from infeed and load fixture", "duration_s": station.LOAD_S}

    def connect(self, entry: dict) -> dict:
        return {"text": "Connect test ports, confirm seating by force", "duration_s": station.CONNECT_S}

    def reseat(self, entry: dict) -> dict:
        return {"text": "Disconnect, reseat the test ports, reconnect", "duration_s": station.RESEAT_S}

    def run_test(self, entry: dict, test: dict, seed: int, attempt: int, nominal_dp_kpa: float) -> dict:
        return station.run_test(test, entry, seed, attempt, nominal_dp_kpa)

    def disconnect(self, entry: dict) -> dict:
        return {"text": "Disconnect and drain", "duration_s": station.DISCONNECT_S}

    def sort(self, entry: dict, destination: str) -> dict:
        return {"text": SORT_TEXT[destination], "duration_s": station.PLACE_S}

    def changeover(self, recipe: dict) -> dict:
        return {"text": f"Changeover: swap fixture and load {recipe['recipe_id']} rev {recipe['rev']}",
                "duration_s": station.CHANGEOVER_S}

    def finish(self, records: list[dict]) -> dict | None:
        return None


MODELLED = ModelledExecutor()


def make_executor(name: str, parts: list[dict], **kw):
    """Build the executor a works order asks for. MuJoCo is imported only when it is asked for."""
    if name in (None, "", "modelled"):
        return MODELLED
    if name == "mujoco":
        try:
            from sim.executor import MujocoExecutor
        except ImportError as e:  # mujoco is an optional extra, see requirements-sim.txt
            raise RuntimeError("The MuJoCo cell needs the simulation extras: pip install -r requirements-sim.txt"
                               ) from e
        return MujocoExecutor(parts, **kw)
    raise ValueError(f"Unknown executor '{name}'. Known: modelled, mujoco.")
