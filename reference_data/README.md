# Reference Data Directory

This directory stores **verbatim transcribed manufacturer datasets and hardware reference records** from [PROMPT_AND_PRD.md](../PROMPT_AND_PRD.md) (v0.2-draft).

## Strict Source-Data Rules

1. **Do not overwrite raw vendor data with fitted values.** Derived approximations (such as `kT` least-squares fits) must be stored separately with `status: derived` and linked back to the raw CSV.
2. **Preserve original vendor units** (`gf`, `RPM`, `g`, `mm`, `mAh`) here; convert to SI units only at model boundaries using `air65sim.data.units`.
3. **Never claim Freestyle GF1207 bench data represents stock GF1219S performance.** All 27 rows in `motor_bench_0702_2026.csv` were tested with `GF1207_3B`, including the Freestyle 25,000 KV motor, whereas the Air65 II Freestyle ships with `GF1219S 3-blade`.
4. **Keep unknowns explicitly `unknown`.** Missing physical quantities (CG, inertia tensor, `kQ`, motor rise/fall time, battery OCV/R_int curves, per-variant motor mass) remain `null` with `status: unknown` until measured.

## Files

- `motor_bench_0702_2026.csv` — Canonical 27-point (9 per variant) bench thrust table transcribed verbatim from PRD Appendix C / Section 7.
- `sources.yaml` — Master registry of official hardware URLs, CLI attachments, community mirror warnings, and software reference links with access dates.
- `airframe_reference.yaml` — Air65 Champion Frame, Air65 II Frame, Matrix 1S 5IN1 II FC/ESC, and stock propeller metadata.
- `battery_reference.yaml` — BETAFPV LAVA II 1S 320 mAh 95C LiHV vendor specs and explicit modeling gaps.
- `camera_reference_c03.yaml` — BETAFPV C03 FPV camera datasheet and the camera parameters still to be measured.
- `controller_reference_champion.yaml` — Published Betaflight CLI parameters for Air65 II Champion (separate from Python controller tuned gains), plus the unverified community mirror note for `pid_process_denom`.
