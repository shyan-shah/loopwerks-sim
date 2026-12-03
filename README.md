# loopwerks-sim

**Robots that build AI infrastructure: agent-run commissioning for liquid cooled AI racks.**

![Rack commissioning in MuJoCo: the arm couples to each manifold port, the agent runs the sequence and stops the rack on a leak at port 3](demo/rack_commissioning.gif)

![tests](https://github.com/shyan-shah/loopwerks-sim/actions/workflows/tests.yml/badge.svg) 20 tests, about 15 s on a laptop.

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
| `sim/rack.py`, `sim/scene.py`, `sim/cell.py` | MuJoCo scene, mock manifold, arm skills and IK |
| `cell/leak_model.py` | Gas model used for the dry check inside Connect |
| `agents/core.py` | Tool runner shared by scripted and live agents |
| `scripts/run_rack.py`, `scripts/render_rack_video.py` | Run headless; render the video and GIF |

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

**Agent mode, honestly.** Every run so far, including the one below, used the scripted policy in `rig/agent.py`. No language model call was made. The same agent is defined with a system prompt and tools for a Claude tool-use loop (`agents/core.py`), but that has not been run on the rack scenario.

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
python -m pytest -q                           # 20 tests
python -m scripts.render_rack_video           # demo/rack_commissioning.mp4 and .gif (needs ffmpeg)
```

`run_rack` writes `demo/rack_commissioning_record.json` and `demo/rack_commissioning_summary.md` (use `--out` to write elsewhere). The fluid model is seeded: same seed, same result.

## Results from the last run

MuJoCo arm, seed 7, scripted agent, run on 3 December 2026 ([summary](demo/rack_commissioning_summary.md), [record](demo/rack_commissioning_record.json)). Two faults are planted on purpose: stubborn air on port 2 and a leak on port 3.

| Port | Result | What happened |
|---|---|---|
| 1 | pass | All seven steps inside limits. Coupling aligned to 0.17 mm |
| 2 | pass | First pressure hold showed 1.52 ml/bar compliance (limit 1.0): air still trapped. One extended purge, hold again, pass |
| 3 | **fail, rack stopped** | Pressure hold: 337.6 mbar drop in 120 s after temperature correction (limit 10 mbar), leak rate about 0.081 ml/min. Pump off, valves closed, depressurised, disconnected, human called |
| 4 | not run | Rack stopped before it |

Simulated duration 1590 s; wall time 54 s on a laptop. The planted leak was caught at step 5 on port 3, and port 4 never saw liquid.

## Built vs Planned

| Built (in this repo, simulated) | Planned |
|---|---|
| 7 step state machine with limits, timeouts and stop rules | Desktop rig v0: SO-ARM 101, a mock manifold, small pump, valves and sensors (arms ordered; nothing else built) |
| Rizon 4 in MuJoCo coupling to four ports, alignment from the physics | Porting the scene to the SO-101 model after system identification on the real arm |
| Lumped fluid model with hidden faults and temperature compensation | Calibrating the fluid model against measured traces |
| Scripted Commissioning Agent and a validated record | A live Claude run on the rack scenario |
| 20 tests, CI on every push | Hardware safety layer: relief valve, pressure switch, leak sensors, e-stop |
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
| MuJoCo | `pip install mujoco` | Apache 2.0 |

The arm model has not been checked against a real Rizon 4. Comments in the code refer to `RIG_V0_DESIGN.md` and `CAD_LOG.md`; those design notes live in a private repository. This code was extracted from a private Loopwerks working repository; the history before this first commit is not included.
