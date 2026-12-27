# AIR65 Python FPV Simulator & Reinforcement Learning

Single-folder Python engineering simulator for the **BETAFPV Air65 II** brushless whoop (initial baseline: **Air65 II Champion**), built strictly from [PROMPT_AND_PRD.md](PROMPT_AND_PRD.md) (v0.2-draft).

## Architecture Principles

- **Full-Python application:** all project source code (physics, flight controller, sensors, world, visualization orchestration, RL, data provenance, and testing) lives in one Python project (`src/air65sim/`).
- **No external simulator or firmware process:** does not use Betaflight SITL, PX4 SITL, Gazebo, AirSim, Isaac Sim, Unity, Unreal, ROS stacks, or PyBullet.
- **Betaflight-inspired Python controller (never bit-exact):** the planned in-project rate/PID flight controller is inspired by public Betaflight documentation and BETAFPV CLI dumps, not original Betaflight firmware.
- **SI units & explicit frames:** world frame is right-handed **ENU** (`+X` East, `+Y` North, `+Z` Up), body frame is right-handed **FLU** (`+X` Forward, `+Y` Left, `+Z` Up), attitude quaternion order is `[w, x, y, z]`, internal angles/rates are radians and rad/s.
- **Decoupled timing:** physics integration defaults to **10,000 Hz** (`dt = 0.1 ms`, status `revised`), Python rate controller defaults to **4,000 Hz** per vehicle profile (status `derived+assumed`, configurable per gyro revision), RL action updates run at **50–100 Hz** (held across controller steps, which run across physics steps), and rendering runs at **60 FPS** on read-only snapshots (and can be disabled completely in headless mode).
- **Strict source-data discipline:** raw vendor datasets are preserved verbatim with source URLs; missing hardware data remain `unknown` or explicitly `estimated` with provenance and uncertainty; never claim sim-to-real validity without measured hardware comparison.

## Development Status

- [x] **Phase 0 (Data Foundation & Skeleton):** repository layout, provenance schema, validated YAML config models, source registry, raw 27-point 0702 motor bench CSV, SI unit conversion utilities, and integrity tests.
- [x] **Phase 1 (Static Propulsion Model):** Level-1 piecewise-linear static lookup, isolated `estimated` linear `motor_command → bench_throttle_pct` adapter, derived 30–100% static `kT` fit, Freestyle mismatch guard, validation script, and engineering curve plots.
- [x] **Phase 2 (6-DOF Physics Core):** ENU/FLU coordinate frames, scalar-first `[w, x, y, z]` quaternion algebra, immutable SI rigid-body state, integer-tick clock, component-wise `estimated` inertia/CG placeholder, explicit quad-X motor layout (`props_in`/`props_out`), fixed-step RK4 6-DOF integrator, and 2,000–20,000 Hz timestep convergence verification.
- [x] **Phase 3 (Betaflight-Inspired Python Flight Controller):** RC-standard 1000–2000 µs input mapping (`Box[-1, 1]`), Actual/Legacy rate curves in SI rad/s, PT1/Biquad LPF & Notch filters, derivative-on-measurement rate PID + saturation-aware anti-windup + optional feedforward, and airmode Quad-X motor mixer synced with `QuadXMotorLayout`.
- [x] **Phase 4 (Virtual Sensors, Battery & Headless Closed-Loop Simulation):** deterministic virtual gyro/accelerometer (`noise`, `bias`, `scale`, `quantization`, `latency`, independent sampling rates), complementary attitude estimator, `SensorObservation` vs `PrivilegedState` separation, baseline 1S LiHV Thevenin battery (`estimated`), JSONL flight-log recording/replay, and nested-loop headless `SimulationCore`.
- [x] **Phase 5 (Panda3D Visualization & Virtual FPV Camera):** procedural Python Air65 II Champion 3D rig (ducts, motors, animated 3-blade props, FC, LAVA II battery, canopy, C03 lens, antenna), World ENU engineering arena, configurable FLU-aligned offscreen FPV camera (`RGB`/`GRAY`, `uint8`), telemetry HUD, and verified bit-for-bit headless vs rendered physics parity.
- [x] **Phase 6 (Gymnasium & Stable-Baselines3 PPO Baseline):** headless `Air65GymEnv` passing SB3 `check_env`, uniform `Box[-1, 1]` RC-standard 1000–2000 µs action space, Stage 1 hover/attitude-rate observation & decomposed reward telemetry, `RewardComponentsCallback`, reproducible PPO training with config snapshots, checkpoint save/reload, and deterministic evaluation metrics.
- [ ] **Phase 7:** Racing gates and staged observation curriculum.
- [ ] **Phase 8:** Hardware calibration data import and sim-to-real comparison tools.

## Physics accuracy

```bash
python scripts/validate_physics.py
```

This checks the physics core against closed-form solutions and all 27 vendor bench rows; every check must stay within 1 %. It verifies the solver, not the airframe: drag, inertia, `kQ`, motor lag, and battery resistance are still `estimated` because nobody has measured them on a real Air65 II. See [docs/PHYSICS_AUDIT.md](docs/PHYSICS_AUDIT.md) for the findings, parameter bounds, and which measurement to make first.

Air temperature, pressure, humidity, wind, and gusts are set under `environment` in `configs/simulation.yaml`. Wind needs the high-fidelity aerodynamics model.

## FPV camera

The virtual camera follows the BETAFPV C03 datasheet in `reference_data/camera_reference_c03.yaml`:

| Datasheet | In the simulator |
|---|---|
| 2.1 mm lens, FOV 160° | Fisheye (equidistant), 160° diagonal = 128° × 96° on a 4:3 frame |
| NTSC, 4:3 | 320 × 240 frames, one NTSC field; 59.94 per second (RL captures one per policy step) |
| S/N > 50 dB | Pixel noise of 0.8 levels out of 255 |
| Auto shutter and gain, 0.01 lux minimum | `scene_illuminance_lux`: noise rises below 1 lux (estimated), the image darkens below 0.01 lux |

D-WDR, power draw and the resolution limit of 1200 TVL are recorded but not simulated. Mount
position and tilt still need measuring on a real drone.

## Gate detector

The detector reports a gate as 8 points: the corners of its outer square (1.2 m) and of its inner
square (0.8 m), each with a flag that says whether the corner was really seen. It fits a gate of
that size to the straight blue edges in the picture, so three edges are enough to place all 8
points, even those off the frame or behind the ducts. If too little of the gate shows, it reports
only a box around the blue patch, with a confidence below 50%.

On 161 frames from new autopilot flights it found the centre of the next gate within 15 pixels in
87% of the frames where that centre is in view. The earlier 4-corner detector managed 28%.

- After changing the lens, tilt or mount, trace the ducts again in
  `HSVGateDetectorConfig.drone_outline`.
- For real footage, train a YOLO pose model with 8 keypoints in the order of `GATE_POINT_NAMES` and
  pass it with `--yolo-weights`.

## Training the gate race

The policy sees only the 240p gate detector and MAVLink telemetry (50 numbers per frame). First it imitates a scripted
autopilot; PPO can then fine-tune the result:

```bash
python -m air65sim.rl.pretrain --n-envs 8
```

```bash
python -m air65sim.rl.train_visual --task gate_race --timesteps 100000 --learning-rate 5e-5 --critic-warmup 25000 --log-std -3.0 --resume experiments/checkpoints/<checkpoint>.zip
```

```bash
python scripts/run_viewer.py --policy experiments/checkpoints/<checkpoint>.zip
```

Policies trained before the C03 lens model and the 8-point detector do not fit the current input
and must be retrained. With the current setup, pretraining alone (seed 42) landed all 240
evaluation laps after passing all four gates. Other training seeds have not been tried yet, nor
has this policy been tested with domain randomization, link latency or analog video noise.

For comparison, the earlier camera and 4-corner detector gave, over 240 laps per seed under the
same conditions:

| Model | Seed 42 landed | Seed 7 landed |
|---|---|---|
| Pretrained | 92.9% | 96.7% |
| After PPO fine-tuning | 96.3% | 96.3% |

Keep each checkpoint next to its `_vecnormalize.pkl` file.

## Quickstart (Phase 0)

Run the Phase 0 verification suite:

```bash
pytest
```

Inspect configuration and dataset integrity from the CLI:

```bash
python -m air65sim.app --vehicle air65_champion
```
