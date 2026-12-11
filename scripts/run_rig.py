"""Run the rack commissioning sequence on the desktop rig v0. UNTESTED ON HARDWARE.

    python -m scripts.run_rig                                         # dry-run arm + mock board: no hardware
    python -m scripts.run_rig --board /dev/ttyUSB0                    # real rig board, dry-run arm
    python -m scripts.run_rig --board /dev/ttyUSB0 --arm /dev/ttyACM0 --live   # everything real

--live is needed before the arm moves. Without --board, the mock board (hw/mock_board.py) stands in, driven by
the same hidden faults as the simulation. Writes the record and summary to runs/<timestamp>/.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime
from pathlib import Path

from agents.core import run_scripted
from hw.rig_link import HwFluid, RigLink, SerialTransport
from rig import agent as A
from rig.record import dumps, validate
from scripts.run_rack import summary_md

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", help="serial port of the rig board; omit for the mock board")
    ap.add_argument("--arm", help="serial port of the SO-101 follower; omit for a dry-run arm")
    ap.add_argument("--live", action="store_true", help="actually command the arm")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    if a.board:
        transport = SerialTransport(a.board)
    else:
        from hw.mock_board import MockBoard
        transport = MockBoard(seed=a.seed, faults=A.DEFAULT_FAULTS)
    link = RigLink(transport)
    print("board:", link.hello())

    from hw.so101 import So101HwArm, open_robot
    robot = open_robot(a.arm) if a.arm else None
    arm = So101HwArm(robot=robot, dry_run=not a.live)

    async def go():
        async def emit(type_, agent, payload, persist=True):
            if type_ == "agent_message":
                print("[agent]", payload["text"])
        ctx = A.new_context(emit, seed=a.seed, arm=arm, fluid=HwFluid(link))
        await run_scripted(A.AGENT, ctx)
        return ctx.outputs["record"]

    try:
        rec = asyncio.run(go())
    finally:
        link.safe()
        if robot is not None:
            robot.disconnect()
    out = ROOT / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "record.json").write_text(dumps(rec))
    (out / "summary.md").write_text(summary_md(rec, 0.0, rec["rig"]["executor"]["name"]), encoding="utf-8")
    print(f"record valid: {not validate(rec)}  ->  {out}")
    print(json.dumps(rec["result"]))


if __name__ == "__main__":
    main()
