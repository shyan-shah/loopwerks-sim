# SO-101 connect success against port detection error (SIMULATION)

Uniform detection error up to the bound on height and side; engage tolerance 4 mm and 3 deg; 40 connects per row across the 4 ports; encoder quantised to 4096 counts per turn. Ideal servo: no backlash, no bus delay. Servo model: 0.5 deg backlash per joint and 1 control tick (10 ms) of bus latency, both assumed until measured.

| Detection error bound (mm) | Success, ideal servo | Miss p95, ideal (mm) | Success, servo model | Miss median, servo model (mm) | Miss p95, servo model (mm) | Miss max, servo model (mm) |
|---|---|---|---|---|---|---|
| 0.0 | 100.0 % | 0.75 | 100.0 % | 0.77 | 1.36 | 1.36 |
| 0.5 | 100.0 % | 0.79 | 100.0 % | 0.85 | 1.28 | 1.35 |
| 1.0 | 100.0 % | 1.17 | 100.0 % | 1.0 | 1.8 | 2.17 |
| 1.5 | 100.0 % | 1.79 | 100.0 % | 1.23 | 2.19 | 2.32 |
| 2.0 | 100.0 % | 2.15 | 100.0 % | 1.54 | 2.38 | 2.74 |
| 3.0 | 100.0 % | 3.22 | 97.5 % | 2.29 | 3.91 | 4.09 |
| 4.0 | 75.0 % | 4.46 | 62.5 % | 3.56 | 5.24 | 5.62 |
| 5.0 | 52.5 % | 5.49 | 40.0 % | 4.83 | 6.61 | 7.54 |
| 6.0 | 35.0 % | 6.7 | 27.5 % | 5.6 | 7.96 | 8.39 |
