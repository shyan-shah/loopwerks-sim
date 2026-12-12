# loopwerks-sim

**Robots that build AI infrastructure: agent-run commissioning for liquid cooled AI racks.**

![Rack commissioning in MuJoCo: the arm couples to each manifold port, the agent runs the sequence and stops the rack on a leak at port 3](demo/rack_commissioning.gif)

![tests](https://github.com/shyan-shah/loopwerks-sim/actions/workflows/tests.yml/badge.svg) 46 tests, a few seconds on a laptop.

**Everything here is a simulation.** No rig, rack or sensor exists yet. The fluid model is uncalibrated and the limits are illustrative values for a desktop rig, not from a standard or a customer specification. This is the simulation side of [Loopwerks](https://loopwerks.com).

## What it does

Before a liquid cooled AI rack goes live, every cooling loop has to be connected, filled, flushed, purged of air, pressure tested and leak checked, and someone has to write down what happened. Today that is manual work.

This repo simulates a robot doing it, port by port, with an agent deciding what to do next and deterministic code doing the measuring and the checking:

- A Flexiv Rizon 4 arm in [MuJoCo](https://mujoco.org) moves a service coupling to each of four ports on a mock rack manifold (40 x 40 mm tube, G1/4 ports at 80 mm pitch). Inverse kinematics every 10 ms, joint targets to the arm's position actuators, motion under physics. The coupling engages only if the nose is within 4 mm and 3 degrees of the port.
- A lumped fluid model gives each loop a hidden truth (volume, trapped air, hose compliance, a leak hole, temperature drift). The rig sees only what its sensors would read.
- A Commissioning Agent runs the sequence through five tools, retries a purge when the data says air is trapped, and stops the whole rack when a failure could put liquid outside the loop.
- Every run writes a commissioning record: each measured value against its limit, each agent decision with its reason, and a sign-off field that only an engineer can fill.

## Architecture

![Architecture: agent, tools, state machine, arm and fluid model, record, engineer sign-off, planned hardware safety layer](architecture.svg)

| Module | What it is |
|---|---|
| `rig/sequence.py` | The 7 step state machine, the limits table and the stop rules |
| `rig/agent.py` | The Commissioning Agent: system prompt, tools, scripted policy |
| `rig/fluid.py` | Lumped fluid model of one loop per port |
| `rig/record.py` | Commissioning record schema and validation |
| `scripts/render_record.py` | Record JSON to a one page HTML report for engineer sign-off |
| `scripts/throughput.py` | Racks per day from a record's step durations, for more fluid channels, longer dwell and hours worked (simulated; robot and technician through the same scheduler) |
| `sim/rack.py`, `sim/scene.py`, `sim/cell.py` | MuJoCo scene, mock manifold, arm skills and IK |
| `cell/leak_model.py` | Gas model used for the dry check inside Connect |
| `agents/core.py` | Tool runner shared by scripted and live agents |
| `scripts/run_rack.py`, `scripts/render_rack_video.py` | Run headless; render the video and GIF |
| `sim/so101_rack.py` | The same scenario on the SO-ARM 101 (the desktop rig v0 arm) at desktop scale |
| `sim/port_vision.py` | ArUco markers beside the ports, wrist camera detection and pose estimate |
| `scripts/tolerance_sweep.py` | Connect success on the SO-101 against port detection error, and with camera detection |
| `hw/` | Hardware layer for desktop rig v0: SO-101 via LeRobot, rig board protocol, mock board. See [hw/README.md](hw/README.md) |
| `firmware/rig_v0/` | ESP32 firmware for the rig board, including the hard safety layer |
| `scripts/run_rig.py` | Run the sequence through the hardware layer (dry-run arm and mock board by default) |

## The 7 step sequence

Each port runs these steps in order (`rig/sequence.py`). The state machine refuses any step out of order.

| # | Step | Checked against (illustrative limits) |
|---|---|---|
| 1 | Connect | Alignment within 4 mm and 3 deg; low pressure dry check drops no more than 5 mbar before any liquid goes in |
| 2 | Fill | Volume pumped in between 80 % and 120 % of nominal |
| 3 | Flush | Flow at least 0.9 l/min |
| 4 | Purge | Flow ripple below 0.1 % (air bubbles make the flow unsteady) |
| 5 | Pressure hold | At 1.0 bar: temperature compensated drop at most 10 mbar in 120 s; loop compliance at most 1.0 ml/bar |
| 6 | Leak check | Leak sensor dry; leak rate at most 0.05 ml/min |
| 7 | Record | Drain to the rig tank, disconnect, close the port record |

Every step also has a timeout.

## How the agent decides, and where the hard limits live

The agent chooses only among the moves the state machine allows:

- continue to the next step,
- one extended purge, only straight after a pressure hold showed high compliance (trapped air), at most two purges per port,
- stop the rack, only after a failure in the stop set (a pressure hold drop, a leak rate or wet leak sensor, an overfill). The other ports are not run and a human is called,
- submit the record as pass, fail or stopped. The tool refuses a pass if any port has not passed all seven steps.

Limits are checked in `rig/sequence.py` by plain code, not by the agent. A wrong choice by the agent comes back as an error, never as a wrong record. The agent never signs off a rack.

**Agent mode, honestly.** Every run so far, including the one below, used the scripted policy in `rig/agent.py`. No language model call was made. The same agent is defined with a system prompt and tools for a Claude tool-use loop (`agents/core.py`); `python -m scripts.run_rack --live` is written to run it (needs `ANTHROPIC_API_KEY` and `pip install anthropic`), but it has never been run against the API, and the request options in `agents/core.py` have not been checked against a current SDK. What is tested is the loop itself, with a stubbed client in place of the model (`tests/test_live_loop.py`): one stub tries every kind of illegal move (steps out of order, a second port while one is open, a hold again without the purge, a stop with nothing in the stop set, a pass on a stopped rack) and each comes back as an error with nothing changed; a seeded random stub throws hundreds of arbitrary tool calls and the steps that actually run always follow the sequence. Those tests found and closed two gaps in the state machine: a hold could be repeated without the extended purge, and an extended purge was accepted straight after a normal one.

**Hard safety (PLANNED).** On the real rig the hard limits will sit in a layer the agent cannot command: a mechanical relief valve, a pressure switch that cuts the pump supply, leak sensors on a separate safety microcontroller, and an e-stop. None of that is modelled here.

## Quickstart

Python 3.12. ffmpeg is needed only to render video.

```
git clone https://github.com/shyan-shah/loopwerks-sim
cd loopwerks-sim
python -m venv .venv
.venv\Scripts\activate            # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m scripts.run_rack                    # modelled arm, no physics, about 1 s
python -m scripts.run_rack --mujoco           # Rizon 4 in MuJoCo does every connect and disconnect
python -m scripts.run_rack --arm so101        # SO-ARM 101 in MuJoCo, desktop scale
python -m scripts.tolerance_sweep             # SO-101 connect success against detection error
python -m scripts.run_rig                     # hardware code path, dry-run arm + mock board
python -m pytest -q                           # 46 tests
python -m scripts.render_rack_video           # demo/rack_commissioning.mp4 and .gif (needs ffmpeg)
```

`run_rack` writes `demo/rack_commissioning_record.json` and `demo/rack_commissioning_summary.md` (use `--out` to write elsewhere). `python -m scripts.render_record <record.json>` turns a record into a one page HTML report for an engineer to review, print and sign: each value against its limit, the agent's decisions with reasons, where the rack's time went per port (arm motion, rig checks, fluid dwell; simulated), an empty sign-off box and the record's SHA-256 ([example with a leak stop](demo/rack_commissioning_record.html), [all-pass example](demo/clean/rack_commissioning_record.html) from `run_rack --clean`; download and open in a browser). The fluid model is seeded: same seed, same result.

## Results from the last run

MuJoCo arm, seed 7, scripted agent, run on 3 December 2026 ([summary](demo/rack_commissioning_summary.md), [record](demo/rack_commissioning_record.json)). Two faults are planted on purpose: stubborn air on port 2 and a leak on port 3.

| Port | Result | What happened |
|---|---|---|
| 1 | pass | All seven steps inside limits. Coupling aligned to 0.17 mm |
| 2 | pass | First pressure hold showed 1.52 ml/bar compliance (limit 1.0): air still trapped. One extended purge, hold again, pass |
| 3 | **fail, rack stopped** | Pressure hold: 337.6 mbar drop in 120 s after temperature correction (limit 10 mbar), leak rate about 0.081 ml/min. Pump off, valves closed, depressurised, disconnected, human called |
| 4 | not run | Rack stopped before it |

Simulated duration 1590 s; wall time 54 s on a laptop. The planted leak was caught at step 5 on port 3, and port 4 never saw liquid.

## SO-ARM 101 at desktop scale

`sim/so101_rack.py` ports the scenario to the arm on order (Menagerie `robotstudio_so101`, Apache 2.0). A 4 port mock manifold at 40 mm pitch sits 400 mm in front of the base, 100 to 220 mm up: the middle of the region where the SO-101 can hold the nose level, mapped by sampling its joint space. Commanded joint targets are rounded to the STS3215 encoder resolution, then delayed by one 10 ms control tick of bus latency, then pass through 0.5 deg of gear backlash per joint (a play operator: the link stops up to half the play short, on the side it came from). Both servo figures are assumptions until system identification on the real arm; gravity loading against the play is not modelled.

The SO-101 has 5 arm joints, so it cannot hold a full 6D tool pose. The IK puts the nose position first and the approach axis second. A port off the arm's vertical plane makes the nose yaw by about atan(y / x), 0.14 deg per mm at 400 mm, well inside the 3 deg engage tolerance.

**How good does port detection have to be?** (`scripts/tolerance_sweep.py`, simulation, 40 connects per row, [full table](demo/so101_tolerance_sweep.md))

| Detection error bound per axis | Success, ideal servo | Miss p95, ideal | Success, with backlash and latency | Miss p95, with backlash and latency |
|---|---|---|---|---|
| 0 (perfect detection) | 100 % | 0.8 mm | 100 % | 1.4 mm |
| up to 2 mm | 100 % | 2.2 mm | 100 % | 2.4 mm |
| 3 mm | 100 % | 3.2 mm | 97.5 % | 3.9 mm |
| 4 mm | 75 % | 4.5 mm | 62.5 % | 5.2 mm |
| 5 mm | 52.5 % | 5.5 mm | 40 % | 6.6 mm |
| 6 mm | 35 % | 6.7 mm | 27.5 % | 8.0 mm |

With the assumed servo model the arm alone uses up to about 1.4 mm of the 4 mm engage tolerance, so the camera and marker pipeline (or hand teaching) should locate a port to within about 2 mm per axis to keep every connect inside tolerance. If system identification on the real arm finds more backlash than 0.5 deg, this budget shrinks.

**Finding the ports with the wrist camera** (`sim/port_vision.py`, `python -m scripts.run_rack --arm so101 --detect camera`). Each port has a 16 mm ArUco marker beside it. The arm moves to a look pose 80 mm in front of the nominal port, MuJoCo renders the 640 x 480 wrist camera image, `cv2.aruco` finds the marker and `solvePnP` gives its position; the camera pose comes from forward kinematics of the encoder readings, as it would on the real arm. In 40 trials per row the whole manifold was moved up to 5 mm per axis from where the layout says it is ([table](demo/so101_camera_detection.md)):

| Servo | Marker found | Connect success | Detection error p95 | Miss p95 | Miss max |
|---|---|---|---|---|---|
| ideal | 40/40 | 100 % | 0.2 mm | 0.4 mm | 0.6 mm |
| 0.5 deg backlash, 1 tick latency, joint reading on the motor side of the play | 40/40 | 100 % | 2.2 mm | 3.0 mm | 4.0 mm |
| same, joint reading on the output side | 40/40 | 100 % | 0.2 mm | 2.0 mm | 2.1 mm |
| motor side, plus a second look from the standoff and the play taken up from one side | 40/40 | 100 % | 0.5 mm | 0.6 mm | 0.6 mm |
| output side, plus the same | 40/40 | 100 % | 0.1 mm | 1.1 mm | 1.1 mm |

The vision itself is good to about 0.2 mm in simulation. What matters is which side of the gear play the joint reading comes from. If the host reads the motor side, it does not know exactly where its own camera is, detection error grows to 2.2 mm and the worst connect sits right at the 4 mm limit. If it reads the link side, as an encoder on the servo's output shaft would, detection stays at 0.2 mm and the remaining miss is the approach itself stopping short by the play. The STS3215 is expected to read its output shaft; `hw/sysid.py` and a dial gauge on the real arm will settle it.

The last two rows add two fixes (`relook=True, preload=True`): a second look from 40 mm, just before going in, and taking up the play at every look pose and at the port by driving each joint up from below and then half the play past the target. Either way the worst connect is then about 1 mm. The preload uses the backlash the host believes in; here that is the true 0.5 deg, as if system identification were exact, so on the real arm expect half the identification error on top. The preload is a joint wiggle of about a millimetre at the nose at the end of the approach; with a real latch in the way it may need to happen just before contact. Rendered images are cleaner than a real webcam's: no lens distortion, blur or glare, and the hand-eye calibration is taken as exact. The SO-101 rack run in `demo/so101/` uses camera detection. The full rack run on the SO-101 reaches the same verdicts as the Rizon run ([summary](demo/so101/rack_commissioning_summary.md)).

## Hardware layer (written, not yet run on hardware)

`hw/` and `firmware/rig_v0/` are the code for desktop rig v0, written before the arms arrived. An ESP32 board owns the pump, valves and sensors, runs each timed routine and returns raw traces; it also owns the hard limits (over pressure, wet leak sensor, routine timeout, watchdog), which latch and cannot be cleared from the host. `hw/rig_link.py` turns the traces into the same measurements the state machine checks. `hw/mock_board.py` speaks the same protocol, driven by the sim's hidden faults, so the whole stack runs end to end today; a test checks that the hardware path and the simulated path give the same verdict port by port. The bring-up checklist and parts list are in [hw/README.md](hw/README.md).

## Built vs Planned

| Built (in this repo, simulated) | Planned |
|---|---|
| 7 step state machine with limits, timeouts and stop rules | Desktop rig v0 hardware: SO-ARM 101, a mock manifold, small pump, valves and sensors (arms ordered; nothing else built). Its software is written: see `hw/` |
| Rizon 4 and SO-ARM 101 in MuJoCo coupling to four ports, alignment from the physics | Fitting the SO-101 servo model (backlash, delay; assumed values in the sim today) from system identification on the real arm |
| Hardware layer and ESP32 firmware with a latched safety layer, run against a mock board | First run on the real board and arm; firmware not yet compiled (a PlatformIO project is in `firmware/rig_v0/`; the first build attempt stopped at the toolchain install) |
| Lumped fluid model with hidden faults and temperature compensation | Calibrating the fluid model against measured traces |
| Scripted Commissioning Agent and a validated record | A live Claude run on the rack scenario |
| 46 tests, CI on every push | Hardware safety layer: relief valve, pressure switch, leak sensors, e-stop |
| | Force control of the coupling. There is no contact force model of the latch in this sim |

## Roadmap

All PLANNED.

1. **SO-ARM 101 desktop rig.** Connect a quick disconnect to a mock manifold, fill, purge, pressure hold, catch an injected leak and write the record on real hardware. Target end of February 2027.
2. **UR3e force-controlled coupling.** Real data centre quick disconnects on an industrial arm, with the tool taking the axial load.
3. **Real rack loop.** A rack-scale pump and pressure, real couplings, and a commissioning contractor's own procedure.

## Licence and credits

Code: MIT, see [LICENSE](LICENSE).

| Item | Source | Licence |
|---|---|---|
| Flexiv Rizon 4 model | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) `flexiv_rizon4`, files copied unmodified to `sim/models/flexiv_rizon4/` | Apache 2.0, licence file kept in that folder |
| SO-ARM 101 model | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) `robotstudio_so101`, files copied unmodified to `sim/models/robotstudio_so101/` | Apache 2.0, licence file kept in that folder |
| MuJoCo | `pip install mujoco` | Apache 2.0 |

The arm model has not been checked against a real Rizon 4. Comments in the code refer to `RIG_V0_DESIGN.md` and `CAD_LOG.md`; those design notes live in a private repository. This code was extracted from a private Loopwerks working repository; the history before this first commit is not included.
