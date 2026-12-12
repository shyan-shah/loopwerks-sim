# SO-101 wrist camera port detection (SIMULATION)

ArUco marker (DICT_4X4_50, 16 mm) beside each port; 640 x 480 wrist camera image rendered by MuJoCo with light pixel noise; cv2.aruco and solvePnP; camera pose from forward kinematics of the encoder readings. Each of 40 trials shifts the manifold by a uniform offset up to 5 mm per axis from its nominal place. Not modelled: lens distortion, blur, glare, hand-eye calibration error. Detection error is the larger of the two axes across the approach. Joint reading: motor side means the host cannot see the gear play, so the camera pose it computes carries it; output side means it reads the link, as an encoder on the servo output shaft would. In both, the link still stops short by the play.

| Servo | Marker found | Connect success | Detection error median (mm) | Detection error p95 (mm) | Miss median (mm) | Miss p95 (mm) | Miss max (mm) |
|---|---|---|---|---|---|---|---|
| ideal | 40/40 | 100.0 % | 0.18 | 0.23 | 0.3 | 0.4 | 0.64 |
| 0.5 deg backlash, 1 tick latency, joint reading on the motor side | 40/40 | 100.0 % | 1.35 | 2.22 | 1.59 | 2.96 | 4.0 |
| 0.5 deg backlash, 1 tick latency, joint reading on the output side | 40/40 | 100.0 % | 0.1 | 0.16 | 1.38 | 2.01 | 2.08 |
| 0.5 deg backlash, 1 tick latency, joint reading on the motor side, second look from the standoff and play taken up from one side | 40/40 | 100.0 % | 0.43 | 0.5 | 0.24 | 0.56 | 0.6 |
| 0.5 deg backlash, 1 tick latency, joint reading on the output side, second look from the standoff and play taken up from one side | 40/40 | 100.0 % | 0.08 | 0.13 | 0.61 | 1.05 | 1.1 |
