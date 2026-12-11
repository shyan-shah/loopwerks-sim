"""Teach the four port positions by hand. UNTESTED ON HARDWARE.

    python -m hw.teach_ports --port /dev/ttyACM0            # macOS: /dev/tty.usbmodem...; Windows: COM5
    python -m hw.teach_ports --demo                         # no arm: writes the sim's port positions

Torque goes off. For each port, hold the coupling nose square on the port face and press Enter. The joint angles
are read, forward kinematics gives the nose position in the base frame, and everything goes to
hw/taught_ports.json. Torque comes back on at the end, holding the last pose.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import numpy as np

from sim import so101_rack as SR

from .so101 import TAUGHT_FILE, Kinematics, open_robot, rad_to_robot, robot_to_rad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", help="serial port of the follower arm")
    ap.add_argument("--demo", action="store_true", help="write the simulated port positions, no arm")
    a = ap.parse_args()
    k = Kinematics()
    out = {"taught_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "ports": {}}
    if a.demo:
        out["source"] = "sim.so101_rack.port_mate (demo, not taught)"
        for i in (1, 2, 3, 4):
            out["ports"][str(i)] = {"nose_m": [round(float(v), 5) for v in SR.port_mate(i)]}
    else:
        robot = open_robot(a.port)
        robot.bus.disable_torque()
        out["source"] = f"taught by hand on {a.port}"
        try:
            for i in (1, 2, 3, 4):
                input(f"Hold the nose square on port {i}, then press Enter... ")
                q = robot_to_rad(robot.get_observation())
                nose, axis = k.fk(q)
                tilt = float(np.degrees(np.arccos(np.clip(axis @ SR.A_FWD, -1, 1))))
                print(f"  port {i}: nose {np.round(nose * 1000, 1)} mm, axis tilt {tilt:.1f} deg")
                out["ports"][str(i)] = {"nose_m": [round(float(v), 5) for v in nose], "joints": rad_to_robot(q),
                                        "axis_tilt_deg": round(tilt, 2)}
        finally:
            robot.bus.enable_torque()
            robot.disconnect()
    TAUGHT_FILE.write_text(json.dumps(out, indent=2))
    print(f"Wrote {TAUGHT_FILE}")


if __name__ == "__main__":
    main()
