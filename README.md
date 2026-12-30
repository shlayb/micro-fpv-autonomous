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
- [x] **Phase 5 (Panda3D Visualization & Virtual FPV Camera):** procedural Python Air65 II Champion 3D rig (ducts, motors, animated 3-blade props, FC, LAVA II battery, canopy, C03 lens, antenna), World ENU engineering arena, configurable FLU-aligned offscreen FPV camera (`RGB`/`GRAY`, `uint8`), telemetry HUD, and verified bit-for-bit headless vs rendered physics parity. The viewer also has a [CAD model](#cad-airframe) of the Air65 II Racing.
- [x] **Phase 6 (Gymnasium & Stable-Baselines3 PPO Baseline):** headless `Air65GymEnv` passing SB3 `check_env`, uniform `Box[-1, 1]` RC-standard 1000–2000 µs action space, Stage 1 hover/attitude-rate observation & decomposed reward telemetry, `RewardComponentsCallback`, reproducible PPO training with config snapshots, checkpoint save/reload, and deterministic evaluation metrics.
- [ ] **Phase 7:** Racing gates and staged observation curriculum.
- [ ] **Phase 8:** Hardware calibration data import and sim-to-real comparison tools.

## Physics accuracy

```bash
python scripts/validate_physics.py
```

This checks the physics core against closed-form solutions and all 27 vendor bench rows; every check must stay within 1 %. It verifies the solver, not the airframe: drag, inertia, `kQ`, motor lag, and battery resistance are still `estimated` because nobody has measured them on a real Air65 II. See [docs/PHYSICS_AUDIT.md](docs/PHYSICS_AUDIT.md) for the findings, parameter bounds, and which measurement to make first.

Air temperature, pressure, humidity, wind, and gusts are set under `environment` in `configs/simulation.yaml`. Wind needs the high-fidelity aerodynamics model.

## CAD airframe

The viewer shows a CAD model of the Air65 II Racing, drawn at true size from vendor drawings and
photos, with the camera at 27° (about ±1°, measured from a side photo). To see the older model:

```bash
python scripts/run_viewer.py --airframe procedural
```

- **Appearance only:** physics, contact points, and vehicle configs don't use it.
- **Trained policies are unaffected:** their camera still sees the procedural model that they were
  trained with, and `RendererConfig.airframe` defaults to `"procedural"`.
- **Update it:** ask Claude for the design's mesh export (JSON) in the chat that made it, then run
  `python scripts/import_cad_airframe.py whoop.json`.

## Fly with your own RC transmitter over USB

Plug the radio in with a data cable, choose **USB Joystick (HID)** on it, then:

```bash
python scripts/run_viewer.py --usb-remote --camera FPV_ONBOARD
```

The first time, the settings window opens by itself; later press **U**. Click CALIBRATE STICKS and
follow the seven steps: the viewer finds out which channel is which, so any stick mode and channel
order works.

- **Settings:** reverse per stick, deadband, expo, rate (share of the drone's full turn rate), an arm
  switch and a reset switch. They apply only to flying by USB remote, never to policies.
- **Arming:** throttle down, then turn the arm switch from off to on. Without an arm switch the drone
  arms as soon as the throttle is down. After a crash, only the throttle has to come down again.
- **Motors off:** while the settings window is open, and at once if the USB cable comes out.
- **Several radios:** each keeps its own settings, in `configs/usb_remote.local.yaml` (not in Git).
- **Other pilots:** Space switches between the USB remote, the keyboard, the demo and the policy.

## The flying room

The simulator flies in a copy of the real room: 7 m x 4.5 m, with the black office wall, the rolling
door, the pipes and the planned net. The four gates are the real ones: 1 m x 1 m of 1 inch PVC pipe
and cardboard, a 60 cm opening, bottom edge 10 cm above the floor. Touching a wall, the net or the
pipes ends the flight.

- **Sizes:** `src/air65sim/physics/arena.py` and `physics/obstacles.py`. Heights in the room are
  estimates from photos; measure them before you rely on them.
- **Light:** the viewer shows ray-traced light and worn surfaces. `--plain-light` shows the simple
  scene instead. Policies always see the simple scene, in training and in the viewer.
- **After changing the room, the gates or the lamps**, compute the light again (2 minutes on a CPU):

```bash
python scripts/bake_room_light.py
```

## Training the gate race

The policy sees only the 240p gate detector and MAVLink telemetry. First it imitates a scripted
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

The results below come from the previous arena (1.2 m gates with an 80 cm opening, no walls). Policies
have to be trained again for the room and the smaller gates.

Results from scratch over 240 evaluation laps per seed, without domain randomization, link
latency or analog video noise:

| Model | Seed 42 landed | Seed 7 landed |
|---|---|---|
| Pretrained | 92.9% | 96.7% |
| After PPO fine-tuning | 96.3% | 96.3% |

Keep each checkpoint next to its `_vecnormalize.pkl` file.

### Racing style

`racing_pretrain` imitates a racing pilot instead of the careful one: the Air65 II Racing flies one
banked turn through all four gates at up to 30° of lean, with the nose locked on the gate centers.
The autopilot itself needs about 6 s per lap instead of 7.5 s and passes the gates 7 cm off center
instead of 10 cm (7 cm for both with the new, lower gates). Camera (30° up-tilt, 128° horizontal) and rewards are in
`configs/rl/racing_pretrain.yaml`; use the same file for the PPO run afterwards.

```bash
python -m air65sim.rl.racing_pretrain --backend warp
```

### Kalman filter: a policy that knows where it is

With `configs/rl/racing_state.yaml` the policy no longer sees gate corners. A Kalman filter
(`src/air65sim/perception/state_estimator.py`) combines the corners of all gates in the picture,
the attitude telemetry and the throttle that was sent into position, velocity and attitude, and the
policy gets that state relative to its next gate. The filter needs a map of the gates, so on a real
course their positions have to be measured first.

```bash
python -m air65sim.rl.racing_pretrain --backend warp --config configs/rl/racing_state.yaml
```

```bash
python scripts/run_viewer.py --config configs/rl/racing_state.yaml --policy experiments/checkpoints/<checkpoint>.zip
```

Training needs no camera: it uses the true state plus errors of the filter's size, which runs on the
CPU at several thousand steps per second. Every `[VISUAL EVAL]` and the viewer use the real camera
and filter. Results after pretraining only, on one seed:

| Policy input | Landed | Largest lean |
|---|---|---|
| Gate corners, last 10 frames (`racing_pretrain.yaml`) | 88% of 240 laps | 72° |
| Kalman filter state (`racing_state.yaml`) | 64 of 64 laps | 30° |

In flight the filter is off by about 2 cm (median) and 8 cm (95%).

### Training on the GPU

`--backend warp` simulates every drone in one process on the GPU, instead of one process and one
OpenGL window per drone. It needs an NVIDIA driver but neither a display nor a CUDA toolkit:

```bash
pip install -e ".[rl,vision,comms,gpu]"
```

Measure your computer first, then train:

```bash
python scripts/benchmark_warp.py
```

```bash
python -m air65sim.rl.pretrain --backend warp
```

```bash
python -m air65sim.rl.train_visual --backend warp --n-envs 256 --timesteps 500000 --learning-rate 5e-5 --critic-warmup 50000 --log-std -3.0 --resume experiments/checkpoints/<checkpoint>.zip
```

Checkpoints work in both simulators, so the viewer and evaluation commands stay the same.

- **Supported:** `gate_race` with `gate_detector_240p` or `state_estimate` and high-fidelity physics, including
  domain randomization and link latency. Other modes stop with an error; use `--backend cpu`.
- **Accuracy:** without sensor noise, physics and flight controller match `SimulationCore` to
  rounding error. The camera draws only what the gate detector looks at, and the detector itself is
  the same code. In a few frames, with a gate edge right behind the drone's own ducts, the detected
  corners differ.
- **Batch size:** PPO collects at least 64 steps per drone, so 256 drones give 16,384 steps per
  update. Raise `--timesteps` along with `--n-envs`. Pretraining works best with about 32.
- **Without a GPU** it also runs on the CPU (`--sim-device cpu`); the camera is then the slow part.
- `--device` is only where PyTorch keeps the policy. The CPU is normally faster for this small network.

## Quickstart (Phase 0)

Run the Phase 0 verification suite:

```bash
pytest
```

Inspect configuration and dataset integrity from the CLI:

```bash
python -m air65sim.app --vehicle air65_champion
```
