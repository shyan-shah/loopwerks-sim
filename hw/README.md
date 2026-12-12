# Desktop rig v0: hardware layer

**Nothing in this folder has run on hardware yet.** It was written before the SO-ARM 101s arrived so that bring-up day is about the hardware, not the software. Every module here runs today against stand-ins (a dry-run arm and `mock_board.py`), and the tests check that the hardware path reaches the same verdicts as the simulation.

```
python -m scripts.run_rig                                        # dry-run arm + mock board, no hardware
python -m scripts.run_rig --board /dev/ttyUSB0                   # real rig board, dry-run arm
python -m scripts.run_rig --board /dev/ttyUSB0 --arm /dev/ttyACM0 --live
```

| File | What it is |
|---|---|
| `so101.py` | The real SO-101 as a rig executor via LeRobot. IK and FK from the same MuJoCo model as the sim. Dry run by default |
| `sysid.py` | Joint step responses at 50 Hz; fits backlash, gain and delay. Runs on the sim now, the arm later. Dry run by default |
| `teach_ports.py` | Torque off, put the nose on each port by hand, record. Writes `taught_ports.json` |
| `rig_link.py` | Host side of the board protocol (`loopwerks-rig/0`, newline JSON over USB serial) and `HwFluid`, which turns each step into the measurements `rig/sequence.py` checks |
| `metrics.py` | Raw traces to measurements: the same formulas as `rig/fluid.py` |
| `mock_board.py` | In-process board driven by the sim's hidden faults. Same protocol, same trips |
| `../firmware/rig_v0/rig_v0.ino` | ESP32 firmware: pump, valves, sensors and the hard safety layer. Not yet compiled. `platformio.ini` beside it: `pio run -d firmware/rig_v0` from PowerShell or cmd (the pioarduino toolchain installer refuses to run from Git Bash/MSYS) |

## Where the safety lives

Three layers, and the agent is in none of them:

1. **Mechanical and electrical, no code:** 1.5 bar relief valve on the pump outlet; e-stop that cuts the pump's 12 V supply; drip tray.
2. **Board firmware:** over pressure (1.5 bar), wet leak sensor, routine timeout and a stalled loop (task watchdog) all trip the board: pump off, supply closed, vent open. The trip latches and clears only after the cause is gone and the physical reset button is pressed. The host has no command that clears a trip.
3. **Host code:** `rig/sequence.py` checks every number against its limit and stops the rack on the stop set. A board trip arrives as `BoardTripped` and fails the step with a rack stop.

## Bring-up day checklist

Arm (SO-ARM 101 follower):

1. `pip install lerobot`, then confirm the follower class and joint names: `python -c "from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig"`. If the import path differs in the installed version, fix `open_robot` in `so101.py` first.
2. Find the port (`lerobot-find-port`) and run LeRobot's calibration for the follower with id `loopwerks_arm`.
3. **Joint map check before any powered move.** With torque off, read `get_observation()` at the sim's zero pose and at +20 deg per joint. Set `JOINT_MAP` sign and offset so that `robot_to_rad` matches the sim joint angles. The assumption in the code is sign +1, offset 0; it is unverified.
4. Print the coupling head holder, close the jaws on it, then `python -m hw.teach_ports --port <port>`.
5. `python -m scripts.run_rig --arm <port>` (dry run) and read the logged joint targets. Then `--live` with the e-stop in hand, fluid lines disconnected.
6. System identification for the sim: `python -m hw.sysid --arm <port>` prints the schedule (dry run); add `--live` to run it, e-stop in hand, coupling off. Steps of 1, 2 and 4 deg per joint, logged at 50 Hz; it fits backlash, static gain, apparent delay and time constant and writes the log to `runs/sysid.json`. Set `BACKLASH_DEG` and `LATENCY_TICKS` in `sim/so101_rack.py` from the fit and rerun `scripts/tolerance_sweep.py`. On the sim it recovers planted backlash to within 0.05 deg; delay resolves to about one 20 ms sample. It reads the servo's own encoder, so play outside the encoder (loose horn, flexing printed link) needs an outside reference: a dial gauge, or the wrist camera on a fixed marker.
7. Check where the STS3215 encoder sits: put a dial gauge on a link, step the joint through the play and compare with the reading. If the reading follows the link (output shaft encoder, expected), set `ENCODER = "output"` in `sim/so101_rack.py`: the camera sweep then gives 0.2 mm detection error instead of 2.2 mm. If it reads the motor side, `hw/sysid.py` will report about zero backlash and the play has to be measured with the gauge.

Board:

1. Flash `firmware/rig_v0/rig_v0.ino` (ESP32 Arduino core 3.x; ArduinoJson 7, Adafruit ADS1X15, OneWire, DallasTemperature). Fix the pin table to the wiring.
2. Dry bench first, no water: `{"id":1,"cmd":"hello"}` in a serial monitor, then `status`. Check every trip: lift the pressure line to the trip value with a hand pump, wet the leak sensor, hold the reset button.
3. Calibrate the flow sensor by weighing water pumped into a jug (pulses per litre), and zero the pressure transducer open to air.
4. Water in, one port, `python -m scripts.run_rig --board <port>`.
5. Plant the faults on purpose: an unlatched coupling (dry check should fail), a pin-hole leak (hold should fail), an air pocket at a high point (compliance high, extended purge).

## Desktop rig v0 parts list (types and specs, not yet bought)

| Part | Spec that matters |
|---|---|
| SO-ARM 101 follower | Ordered |
| ESP32 DevKit | Any; USB serial |
| 12 V diaphragm pump | About 1 l/min at 1 bar, PWM through a logic level MOSFET with flyback diode |
| 5 x 12 V solenoid valves | Normally closed for supply, return, drain, air; normally open for the vent so power loss vents |
| Pressure transducer | 0 to 4 bar gauge, 0.5 to 4.5 V ratiometric, G1/4; read through an ADS1115 |
| ADS1115 16 bit ADC | Gives about 0.1 mbar resolution; the hold limit is a 10 mbar drop |
| Hall flow sensor | 0.3 to 6 l/min class (YF-S401 or similar); calibrate by weighing |
| DS18B20 temperature probe | On the loop line, for the hold's temperature correction |
| Leak sensor | Rope or two-probe pad under the coupling, through a comparator |
| Mechanical relief valve | 1.5 bar, on the pump outlet |
| E-stop | Latching, breaking the pump's 12 V supply |
| Quick disconnect pair | Dry break, G1/4; the coupling the arm carries and one per port |
| Small air pump + valve | For the 0.3 bar dry check |
| Mock manifold | 20 x 20 mm tube, 4 G1/4 ports at 40 mm pitch, faces 400 mm from the arm base, 100 to 220 mm high (matches `sim/so101_rack.py`) |
