# Physics audit (2026-12-23)

## What accuracy can be claimed

- **Solver:** 14 checks against closed-form solutions and the vendor bench table agree to 0.03 % or better (`python scripts/validate_physics.py`).
- **Real Air65 II:** unknown. No flight log, torque stand, pendulum, or battery test exists in this repository, so no percentage can be stated. The parameters listed under "Still estimated" dominate the error.

**Policies trained before this audit must be retrained.** The dynamics changed materially around hover, in yaw, and at speed.

## Defects fixed

| # | Defect | Evidence before | After |
|---|---|---|---|
| 1 | Dynamic motor model used the Champion 20 % bench RPM (5,602), which contradicts the thrust in the same row | Thrust error -17.5 % at 28 % throttle, -44 % at 25 %, -85 % at 20 %. Hover is at 29.5 % | Matches the static bench curve over 20-100 %. The raw CSV is unchanged |
| 2 | Propeller torque coefficient `kQ = 1.8e-10` broke energy conservation | 53 W of shaft power from 27.5 W of electrical input | `kQ = 3.5e-11`, 10.3 W |
| 3 | Parasitic drag implied `CdA` = 131 cm^2, larger than the whole 82.6 x 82.6 mm outline (68 cm^2) | 7.5 m/s forward at 72 deg tilt and full throttle | `CdA` = 14.5 cm^2 frontal, 24.5 cm^2 planform; 14.6 m/s in the same test |
| 4 | Rotor drag did not depend on rotor speed; rate damping was about 8x smaller than the same rotor drag implies at the motor arms | - | Both scale with rotor speed; damping derived from arm length |
| 5 | Ground effect ignored attitude | An inverted drone was pushed into the floor | Scaled by `cos(tilt)`, zero when inverted |
| 6 | Any floor contact froze the drone | It stayed tilted at 34 deg, stopped sliding instantly, and logged 4,758 contact events in 0.4 s | Impulse contact with friction, restitution, and tipping; one event per touchdown |
| 7 | Spin-up drew *less* current than steady state (10 A against 29 A at bench full throttle) | - | DC-motor inrush, with battery sag solved implicitly |
| 8 | Rotor spin inertia had no effect on the airframe | - | Yaw reaction and gyroscopic torque |
| 9 | No air density, wind, or turbulence | - | `environment` block in `configs/simulation.yaml` |
| 10 | Randomized gate heading turned the pass plane opposite to the gate | Plane skewed by up to 8 deg | Pass direction rotates with the gate |
| 11 | `SimulationCore` state was initialized inside `apply_rigid_body_properties` | `sim.state` raised `AttributeError` before the first `reset()` | Initialized in the constructor |

The pack also counted as depleted on any momentary dip to 2.8 V. It now has to stay there for 0.25 s.

## Where the new estimates come from

**`kQ`.** The bench table gives voltage, current, and speed. Shaft power cannot exceed electrical power, which caps `kQ` at 9.3e-11. Treating 100 % throttle as full duty gives a lumped resistance of 0.289 ohm, and `V*I = Ke*omega*Im + R*Im^2` then yields motor torque at every row. Dividing by `omega^2` gives 4.3e-11 at full throttle; removing the fitted no-load current gives 2.7e-11. The midpoint is used, +-25 %.

**Drag.** `CdA` covers solid parts only: ducts, battery, canopy, motors. The rotor drag coefficients are unchanged (0.012 and 0.022 N/(m/s) at hover). Two cross-checks support them: duct momentum drag at hover is at most `rho * A * v_i` = 0.021 N/(m/s), and with 1 N of thrust the axial term cancels thrust at 22 m/s, close to the pitch speed of a 31 mm whoop propeller.

**Rotor inertia.** 8e-9 kg m^2, chosen to agree with the existing 18 ms spin-up time through `J = tau * (Ke^2/R + 2*kQ*omega)`.

**Bench air density.** The vendor does not state it. ISA (1.225 kg/m^3) is assumed.

## Still estimated, in the order worth measuring

| Parameter | Current uncertainty | Measurement |
|---|---|---|
| Spin-up and spin-down time | Not bounded by any data | Blackbox log with bidirectional DShot RPM during throttle steps |
| Drag, rotor thrust loss | Order-of-magnitude bounds | Steady forward flight at several tilt angles, speed from video |
| Inertia tensor | Component estimate, +-12 % assumed | Bifilar pendulum |
| `kQ` | +-25 % | Yaw step response from the same Blackbox log |
| Battery `R0`, `R1`, `C1` | Not bounded by any data | Voltage and current during a 20 A pulse |
| Throttle to RPM mapping | Assumed equal to bench throttle | Blackbox motor output against RPM |
| Floor friction and restitution | Typical plastic-on-floor values | Slide and drop test on video |

## Not modelled

Propwash and vortex-ring state, rotor-to-rotor interference, thrust change from the ducts in forward flight, ceiling and wall effects, propeller stall, frame flex, battery temperature, and the effect of air density on motor speed. Gate impacts end the episode; they are not simulated as contacts.

## Performance

Headless closed loop, one core, simulated seconds per wall-clock second:

| Mode | Before | After |
|---|---|---|
| Low fidelity | 1.4 | 2.9 |
| High fidelity | 0.99 | 1.8 |

Low-fidelity flight away from the floor gives the same trajectory as before except in yaw, where `kQ` changed.

`physics_hz: 8000` in `configs/simulation.yaml` is a further 1.4x faster in high fidelity because physics ticks then line up with the 8 kHz gyro. Position differs from a 40 kHz reference by 0.7 mm after 1.5 s of manoeuvring (0.4 mm at the default 10 kHz).
