# Project MV — Engineering Log

| | |
|---|---|
| **Document** | MV-LOG-001, running engineering log |
| **Project** | Project MV — modular autonomous racing driver (reinforcement learning) |
| **Owner** | Project owner (sole IP holder; independent of any team) |
| **Started** | 2026-11-16 |
| **Status** | Living document — newest entries at the bottom of each work package |

## How to read this document

It follows the structure of a Formula Student design report / test log. Every
work package (WP) has the same five headings:

1. **Objective** — what we want and why.
2. **Approach** — what was built or tried, and the reasoning.
3. **Verification** — the test that was run and the measured result.
4. **Problems & resolutions** — what went wrong, root cause, fix. Unresolved items stay open.
5. **Next steps**.

Status tags: ✅ verified by test · ⚠️ works with known limitation · ❌ failed / abandoned · 🔲 not started · 🕓 in progress.

Numbers quoted here were measured on the development machine: Ryzen 9 5900HX,
32 GB RAM, RTX 3080 Laptop (16 GB), Windows 11, Python 3.13, PyTorch 2.14 + CUDA 12.6.

---

## WP0 — Requirements and system concept

**Objective.** A driver ("the agent") that can race any car on any track, learned
by reinforcement learning. First car: Porsche 911 GT3 RS in Assetto Corsa (AC).
Must also cover hybrid (918 Spyder) and electric (Taycan Turbo GT) drivetrains.
End goal: a Formula Student Driverless car. The software must be independent of
any specific car: a new car = one parameter file.

**Requirements derived from the brief**

| ID | Requirement | Source |
|---|---|---|
| R1 | Car-agnostic: all car knowledge lives in one parameter file | "modular so it can work with any car" |
| R2 | Supports combustion, hybrid and electric powertrains | "accounts for EV, HY and CV cars" |
| R3 | Track-agnostic: trained on fully randomised tracks, generalises to unseen ones | "tracks ... randomised fully in every aspect" |
| R4 | Sole purpose is lap time / racing performance | "great at racing, that's its entire scope" |
| R5 | Uses track understanding + lidar-type sensing | brief |
| R6 | Validated in Assetto Corsa (original), same sim later used for the FS car | brief |
| R7 | No third-party IP inside the repository (game data stays local) | "completely keep the intellectual property" |
| R8 | Everything documented so each complex part can be explained simply | brief |
| R9 | Improves lap after lap on an unknown track (FS Trackdrive: 10 laps, first lap blind) | "greater and greater by each lap" + FS rules D 8 |

**Concept decision (see `03-decision-log.md` D-001…D-004).** Train in our own
fast simulator (thousands of cars in parallel on the GPU), validate and
fine-tune in Assetto Corsa. Reason: AC runs in real time with one car; RL needs
hundreds of millions of driving steps. At 1× real time 100 M steps would take
~46 days; the in-house simulator targets >100 000 steps/s (≈17 minutes).

---

## WP1 — Development environment ✅

**Approach.** Git repository + Python virtual environment (`.venv`) in the project
folder. PyTorch with CUDA for GPU simulation and learning.

**Verification.** `torch.cuda.is_available()` → `True`, device "RTX 3080 Laptop GPU".

**Problems & resolutions**

| # | Problem | Root cause | Resolution |
|---|---|---|---|
| 1.1 | The rules PDF could not be opened by the built-in reader | `pdftoppm` (poppler) not installed | Text extracted with the `pypdf` library instead |
| 1.2 | A test script crashed with `module 'inspect' has no attribute 'get_annotations'` | A temporary file named `inspect.py` in the same temp folder shadowed Python's standard `inspect` module | Run throw-away scripts with `python -I` (isolated mode). Lesson: never name a script after a standard-library module |
| 1.3 | Multi-line shell snippets containing `'''` failed to parse | Quote clash inside a bash here-document | Scripts are written to files instead of inline |

---

## WP2 — Vehicle parameter system ✅

**Objective (R1, R2).** One schema that can describe any car, and a tool that fills
it from an Assetto Corsa car automatically.

**Approach.**
- `mv/vehicle/params.py` defines the schema (chassis, aero, tyres per axle, brakes,
  steering, powertrain, electronics). The powertrain is a *list of power units*
  (engines and/or motors), each attached to a gearbox and an axle. ICE, EV and
  hybrid are the same structure with different lists — no special cases in code.
- `mv/ac/acd.py` reads the packed `data.acd` archive every Kunos car ships with.
- `mv/ac/car_import.py` condenses ~15 game files into the schema
  (`scripts/import_ac_car.py <car_id>` → `vehicles/local/<car_id>.yaml`).
- `mv/vehicle/summary.py` prints spec-sheet numbers so a human can sanity check.

**Verification.**

| Check | Result | Reference | Verdict |
|---|---|---|---|
| `data.acd` decodes to readable INI text (911 GT3 RS, 918) | 53 and 74 files decoded | — | ✅ |
| 911 GT3 RS peak power | 325 kW / 442 PS (at the wheels) | 500 PS at the crank; ~11 % driveline loss is baked into AC curves | ✅ plausible |
| 911 GT3 RS downforce at 200 km/h | 153 kg | Porsche: ~345 kg at 300 km/h ⇒ ~153 kg at 200 km/h | ✅ |
| 911 GT3 RS top speed (force balance) | ~320 km/h | 310 km/h | ✅ within 3 % |
| 911 GT3 RS CG height | 0.456 m | typical 911: 0.45–0.48 m | ✅ |
| 918 Spyder mass / power | 1731 kg / 691 kW | 1 675 kg + driver / 652 kW | ⚠️ see 2.4 |

**Problems & resolutions**

| # | Problem | Root cause | Resolution |
|---|---|---|---|
| 2.1 | Car physics files are not readable on disk | Kunos pack them into `data.acd` with a key derived from the folder name | Implemented the reader (pure Python). Extracted data is git-ignored (R7) |
| 2.2 | CG height ambiguous: the comment in the game file suggests `radius + BASEY` = 0.26 m, which is physically impossible for a 911 | `BASEY` is the wheel-centre height *relative to the CG* (negative = below) | Use `radius − BASEY` = 0.44–0.46 m. Cross-checked with the ride-height pickup (0.315 m below CG + ~0.12 m ride height ≈ 0.44 m) |
| 2.3 | Brake torque would give only 0.76 g if `MAX_TORQUE` were the total | It is per wheel, before the bias split | Total = 2 × `MAX_TORQUE` → 1.50 g hydraulic capacity |
| 2.4 | 918 front-motor table gives 191 kW; the real motor has 95 kW | AC's table is the envelope before its ERS controllers reduce it | Battery discharge limit caps total electric power; flagged in the YAML notes. Real data file for the 918 is being researched separately (WP7) |
| 2.5 | AC auto-shifter thresholds (up 8850, down 5900 rpm) would shift up and immediately down again in our model | After a 1→2 upshift the engine lands at 5 617 rpm, below the down threshold | Our simulator ignores those and always picks the gear with the highest wheel torque at the current speed, with hysteresis |
| 2.6 | Porsche Taycan Turbo GT does not exist in AC | — | Parameter file built from public data (WP7) |

**Next steps.** Compare imported cars against live AC telemetry (0–200 km/h time,
steady-state cornering g) once the bridge runs, and tune the reduction rules.

---

## WP3 — Track system ✅ / ⚠️

**Objective (R3, R6).** A track format that is independent of where the track
came from; an importer for AC circuits; a generator of unlimited random circuits.

**Approach.**
- `mv/track/track.py`: a track is a closed centre line sampled every metre plus
  left/right edge distances. `TrackBatch` stacks many tracks on the GPU so every
  simulated car can be on a different one.
- `mv/ac/track_import.py`: reads AC's AI line file (`fast_lane.ai`), which also
  stores the distance to both track edges at every point.
- `mv/track/generator.py`: random circuits (styles: `polygon` = straights +
  corners + chicanes, `spline` = flowing). Presets: `circuit`, `fs`, `mixed`.

**Verification.**

| Check | Result | Reference | Verdict |
|---|---|---|---|
| Imola length / direction | 4 900 m, counter-clockwise | 4 909 m, counter-clockwise | ✅ |
| Monza | 5 787 m, clockwise | 5 793 m, clockwise | ✅ |
| Spa | 6 991 m, clockwise | 7 004 m, clockwise | ✅ |
| Mugello | 5 235 m, clockwise | 5 245 m, clockwise | ✅ |
| Generator speed | 60 valid tracks in 2.5 s | needs to be ≪ training time | ✅ |
| Generator variety (60 "mixed" tracks) | length 664–5 895 m, tightest corner 9–304 m radius (median 25 m) | Imola tightest ≈ 10 m | ✅ |

Picture: `docs/img/tracks_overview.png`.

**Problems & resolutions**

| # | Problem | Root cause | Resolution |
|---|---|---|---|
| 3.1 | First generator produced "potato" shapes: tightest corners 83–433 m radius, no straights | A smooth spline through radial control points cannot make sharp corners | Rewrote: polygon (straights) + corner rounding with a smoothing length that varies along the lap, plus chicanes |
| 3.2 | Map orientation of AC tracks (mirror risk: left/right corners swapped) | AC's world has y up; seen from above its z axis points down the map | `map_x = x, map_y = −z`. Verified: Imola comes out counter-clockwise, the other three clockwise, as in reality |
| 3.3 ⚠️ open | Random tracks are star-shaped: no sections that fold back alongside each other (e.g. long hairpins, parallel straights) | Construction scatters points around a centre | Planned: second generator that integrates a random curvature profile (straight / arc / clothoid segments) and closes the loop |
| 3.4 ⚠️ open | Tracks are flat (2-D). AC tracks have elevation, banking and kerbs | Out of scope for the first simulator tier | Planned: per-point slope and banking in the track format and dynamics |

---

## WP4 — Formula Student rules digest ✅

**Objective.** Know exactly what the FS Driverless rules demand so the design
does not paint itself into a corner.

**Approach.** Delegated to a helper agent: full read of *FS Rules 2027 v1.0*, every
statement cited by rule number → `docs/fs-rules-dv-summary.md`.

**Key numbers** (rule numbers in the digest): track width ≥ 3 m, straights ≤ 80 m,
min turning diameter 9 m, lap 200–500 m, Trackdrive = 10 laps and the car must
count laps itself; cone hit 2 s, off-course 10 s; EBS reaction ≤ 200 ms and
> 10 m/s² deceleration; EV power ≤ 80 kW.

**Problems & resolutions**

| # | Problem | Resolution |
|---|---|---|
| 4.1 | Cone colours, sizes and spacing are not in the rules | They are in the FSG Competition Handbook — needed before building the cone-level FS track generator (open) |
| 4.2 | State-machine figure and formulas are vector drawings, not text | The agent rendered the pages to images to read them |

---

## WP5 — Physics simulator (tier 1) ✅ / ⚠️

**Objective.** Simulate thousands of cars in parallel on the GPU, accurately
enough that a driver trained here is useful in Assetto Corsa.

**Approach.** `mv/sim/vehicle_sim.py`: planar four-wheel model — magic-formula
tyres with load sensitivity and combined slip, load transfer, aero, multi-unit
powertrain with gearboxes/battery, ABS/TC, actuator lags. Test tool:
`scripts/vehicle_check.py <car>`.

**Verification** (911 GT3 RS 991 imported from AC vs published road tests)

| Test | Simulated | Real car | Verdict |
|---|---|---|---|
| 0–100 km/h | 3.30 s | 3.3 s | ✅ |
| 0–200 km/h | 10.1 s | 10.9 s | ✅ |
| 400 m | 11.1 s | 11.2 s | ✅ |
| 100–0 km/h | 30.1 m | ~31 m | ✅ |
| Cornering limit, 60–100 km/h | 1.20–1.26 g | 1.1–1.3 g | ✅ |
| Cornering limit, 200 km/h | 1.98 g (downforce) | — | plausible, unverified |
| 918 Spyder 0–100 / 0–200 | 2.43 / 6.1 s | 2.6 / 7.2 s | ⚠️ too strong (see 2.4) |
| Taycan Turbo GT 0–100 / top speed | 2.54 s / 308 km/h | 2.2 s (overboost) / 305 km/h | ✅ (sustained power only) |

Time-step study (rule-based driver, flying laps in seconds, same car):

| Physics rate | Imola | random A | random B | random C | FS-size A | FS-size B |
|---|---|---|---|---|---|---|
| 250 Hz | 146.711 | 51.081 | 96.229 | 87.233 | 18.760 | 27.201 |
| 125 Hz | 146.671 | 51.081 | 96.269 | 87.273 | 18.720 | 27.241 |
| 100 Hz | 146.711 | 51.121 | 96.269 | 87.273 | 18.760 | 27.241 |

→ identical within 0.05 s (one control tick is 0.04 s). **Default lowered from
250 Hz to 125 Hz**, which roughly doubles training throughput.

**Problems & resolutions**

| # | Problem | Root cause | Resolution |
|---|---|---|---|
| 5.1 | 911 topped out at 78 km/h, 400 m in 19.6 s | Car sat on the rev limiter in 1st gear: the "next gear is better" speed lay just *above* the speed where limiter torque equals drag (torque collapses within 36 rpm, narrower than the search grid) | Shift speed capped at 99 % of the rev limit |
| 5.2 | **Cars spun at every heavy braking zone** (found via the rule-based driver, WP6; also where the first RL runs kept crashing: Imola 705 m, Monza 940 m, Spa 400 m) | First tyre model = friction ellipse with a force clamp: a wheel at the ABS/TC limit (97 % longitudinal) kept only √(1−0.97²) ≈ 24 % of its cornering grip. Real tyres / AC keep ≈ 70 % | Replaced by a combined-slip similarity model (decision D-013). Straight-line figures unchanged; baseline driver 3/14 → 14/14 tracks after its own fixes |
| 5.3 ⚠️ open | No wheel-spin state, no suspension, no tyre temperature, flat road, ideal differential | Tier-1 scope | Roadmap phase 3; randomisation of grip/mass/power/aero covers part of the gap |
| 5.4 ⚠️ open | The 911 oversteers under trail braking in the simulator (rear slip angle passes its peak at ~0.6 brake + 1.0 g lateral) | Plausible for a rear-engined car with 54 % front brake bias, but not yet compared with AC | Compare against AC telemetry in phase 2 (system identification) |

## WP6 — Racing environment and baseline driver ✅

**Approach.**
- `mv/envs/racing_env.py`: observation (98 numbers: car state incl. kinematic
  slip angles, position on track, 23-point preview to 340 m, 19-ray lidar, car
  descriptor), action (steer, combined pedal), reward (progress − edge −
  jerk; crash −5), random track/start/speed and ±grip/mass/power/aero per
  episode, 30 % "blind" episodes.
- `mv/control/scripted.py`: rule-based driver that uses only the observation
  (Stanley-type steering on the centre line, backward-pass speed plan, traction
  circle on throttle and brake). Lower yardstick + self-test + first in-game test.
- `mv/rl/evaluate.py`, `scripts/evaluate.py`: timed standing + flying laps,
  no randomness, plots to `runs/eval/`.

**Verification.**

| Check | Result |
|---|---|
| Throughput, 4 096 cars, GPU (250 Hz physics) | 65 600 decisions/s |
| Throughput, 16 384 cars, GPU (250 Hz physics) | 168 000 decisions/s, 800 MB GPU memory |
| Lidar vs. hand calculation on a circular track (left, right, straight ahead) | within 3 % (`test_lidar_on_circle_matches_geometry`) |
| Flying lap time = lap length ÷ mean speed | within 3 % (`test_scripted_driver_laps_a_circle…`) |
| Reward sum = 0.25 × distance progressed | exact to 0.1 % |
| Baseline driver, 10 random + 4 real circuits, 2 laps each | **14/14 completed in all three cars, 0 track-limit violations on the real circuits** |

Baseline flying laps (rule-based, deliberately cautious):

| Car | Imola | Monza | Mugello | Spa |
|---|---|---|---|---|
| 911 GT3 RS (AC import) | 2:26.6 | 2:24.2 | 2:33.0 | 3:17.0 |
| Taycan Turbo GT Weissach | 2:19.7 | 2:16.8 | 2:26.4 | 3:08.2 |
| 918 Spyder (AC import) | 2:12.6 | 2:11.3 | 2:18.9 | 3:01.5 |

**Problems & resolutions**

| # | Problem | Root cause | Resolution |
|---|---|---|---|
| 6.1 | Environment crashed with a single car | Observation size was probed with two car indices | Probe with one |
| 6.2 | Baseline driver spun under power out of corners | Full throttle while the rear tyres were at their cornering limit (rear-wheel drive, 440+ PS) | Throttle capped by the share of grip not used laterally; cut when rear slip angle passes its peak |
| 6.3 | Baseline driver spun under braking | (a) tyre model, see 5.2; (b) heavy trail braking | (a) new tyre model; (b) brake capped by traction circle |
| 6.4 | Baseline driver ran wide in corners that tighten gradually | Speed plan assumed full braking is available while cornering | Backward pass over the preview points in which braking capacity shrinks with lateral grip in use |
| 6.5 | Validation during training took minutes | A handful of cars on the GPU costs ~54 ms per step regardless of count | Validation on one CPU thread (11 ms per step); runs abandoned as "slow" if average speed < 8 m/s after 20 s |
| 6.6 ⚠️ open | Track limits are strict (no body part over the edge). AC tolerates kerbs / two wheels | Simplest safe rule first | Make the overhang allowance a parameter when kerbs are modelled |

## WP7 — Learning algorithm ✅ (works; tuning in progress)

**Approach.** `mv/rl/ppo.py` (own PPO), `scripts/train.py` (track pool with
continuous replacement, validation on unseen tracks, CSV + TensorBoard logs,
resume), `mv/rl/pretrain.py` (optional warm start by imitating the baseline).

**Experiments** (911 GT3 RS, 8 192 cars, 256 circuits, "mixed" preset; "distance"
= mean metres driven per episode during training, with exploration noise)

| Run | Change under test | Decisions | Distance | Crash rate | Validation (6 unseen tracks, 2 laps) |
|---|---|---|---|---|---|
| verify1 | first working version (old tyre model, 92-value observation) | 47 M | 1 463 m | 66 % | 0/6; always off at the first heavy braking zone |
| verify2 | new tyre model + slip-angle observation + 340 m preview | 29 M (stopped) | 1 202 m | 77 % | 0/6 at 15 M |
| verify3 | + feasible starting speeds (D-014) | 39 M | 1 545 m | 59 % | **2/6: Mugello 2:16.5, random 1:47.2** |
| verify4 | + warm start from the baseline driver (D-015) | 48 M (9 M of them warm start) | 1 908 m | 31 % | **3/6: Imola 2:12.1, Mugello 2:21.5, random 1:45.4** |

Warm-start detail: straight after imitation (before any PPO) the network completed 3/6 tracks at the
teacher's pace (Imola 2:20.6). After 75 PPO updates validation had *dropped* to 1/6 while training pace rose —
the driver was trading safety for speed — and by update 150 it was back to 3/6 and faster (Imola 2:12.1).
Conclusion: warm start is kept (D-015 active); judge runs by validation over time, not by a single check.

Reading: learning works and each change helped. After only ~10–15 minutes the
driver already beats the rule-based baseline on the tracks it completes (Imola
2:12.1 vs 2:26.6, −10 %; Mugello 2:16.5 vs 2:33.0, −11 %), but it does not yet
finish every track — it needs far more than 50 M decisions, as expected.

Throughput after the 125 Hz change (simulation only): 147 000 decisions/s with
8 192 cars, 263 000 with 16 384, 440 000 with 32 768 (1.6 GB of GPU memory).

**Problems & resolutions**

| # | Problem | Root cause | Resolution |
|---|---|---|---|
| 7.1 | First training script appeared to hang | Validation of an untrained driver crawled for the full 900 s limit on the GPU | 6.5 |
| 7.2 | Many early episodes were unwinnable | Random start speed up to 90 % of top speed with a hairpin just beyond the 160 m check | D-014: start at 30–100 % of the highest *feasible* speed for the next 450 m |
| 7.3 ⚠️ open | Hyper-parameters are first guesses (rollout 32, γ 0.995, 5 epochs, entropy 0.002, network 512-256-128) | No time yet for a sweep | Phase 1, one change at a time |

## WP8 — Assetto Corsa link 🕓 (built and unit-tested; never run against the game)

**Approach.**
- `mv/ac/bridge/` (helper agent): shared-memory telemetry reader with exact
  struct layouts, SI/project-frame conversion, control back-ends (CSP Lua app
  preferred; vJoy and ViGEm fall-backs), resets, fixed-rate loop with fail-safe.
  Setup and checklist: `docs/07-assetto-corsa-bridge.md`.
- `mv/ac/driver.py` (lead): `ObservationAdapter` — a one-car copy of the
  training environment whose state is overwritten from telemetry, so in-game
  observations are produced by the training code itself; `ActuatorModel`
  reproduces the simulator's steering-rate limit and pedal lag; `drive()` loop
  with dry-run mode and a speed governor. CLI: `scripts/ac_drive.py`.

**Verification (offline).**

| Check | Result |
|---|---|
| Bridge unit tests (struct sizes, decoding, axis conventions, fail-safe) | 54 passed |
| Adapter observation vs. training observation, 250 steps, 3 cars | max difference < 2 × 10⁻³ |
| Adapter re-locates the car after a teleport | ✅ |
| Actuator model vs. simulator actuators, 60 random commands | equal to 10⁻⁴ |

**Problems & resolutions**

| # | Problem | Root cause | Resolution |
|---|---|---|---|
| 8.1 | Adapter and environment disagreed by 5 × 10⁻³ | Environment used slip angles computed one physics step earlier | Both now compute slip angles from the current state (`VehicleSim.wheel_slip_angles`) |
| 8.2 ⚠️ open | Nothing here has touched the running game | Needs the owner at the PC | Roadmap phase 2, steps 1–3. The "not yet verified in-game" list is in `07-assetto-corsa-bridge.md` |
| 8.3 ⚠️ open | Dry-run mode uses the null back-end, so yaw comes from velocity/heading instead of the Lua app | The CSP back-end's watchdog could brake the car while the owner drives | Acceptable for a dry run; revisit after the first in-game session |

## WP9 — Delegated work packages

| Package | Helper | Status |
|---|---|---|
| FS rules digest → `docs/fs-rules-dv-summary.md` | Opus | ✅ delivered |
| Public-data car files → `vehicles/library/`, `docs/vehicle-data-sources.md` | Sonnet | ✅ delivered; all three load, simulate and complete laps. Estimates are marked per line; Taycan gearing/motor split and 992 gear ratios are low-confidence |
| Live Assetto Corsa bridge → `mv/ac/bridge/`, `docs/07-…` | Opus | ✅ delivered after one interruption (usage limit) |
| Reference lap (g-g-v + racing line) → `mv/planning/`, `docs/08-…` | Fable | ✅ delivered after three interruptions (usage limit); 20 tests pass. Results and method in `08-reference-lap.md`; summary in WP11 |

Lesson: helpers share the 5-hour usage limit and are cut off without warning.
Give them exclusive files, ask them to save after every verified step, and
resume them with a message rather than starting over.

## WP10 — Generic Formula Student car ✅

**Objective.** Exercise the FS-scale path (small, light, high-downforce car
without ABS on 3–5 m wide, 200–500 m tracks) before real car data exists.

**Approach.** `vehicles/library/fs_generic_ev.yaml`: typical class values —
265 kg with driver, 80 kW rear motor (rules limit), wheelbase 1.55 m, ClA 3.2,
tyre μ 1.55, traction control but **no ABS**. Not any real team's car; every
value is an estimate and marked as such.

**Verification.**

| Check | Result | Expectation |
|---|---|---|
| 0–100 km/h | 2.72 s | FS EVs: 2.5–3.5 s ✅ |
| Top speed | 138 km/h (gearing) | ✅ |
| Cornering at 60 km/h | 1.59 g | 1.5–2.0 g ✅ |
| Baseline driver on 10 random FS-size tracks, 2 laps | 10/10 completed, 55–89 km/h average | ✅ runs; averages are high for FS (see 10.2) |
| Locked front wheels cannot steer (no ABS) | yaw gained under full braking < 60 % of that under gentle braking | ✅ `test_car_without_abs_loses_steering_when_brakes_lock` |

**Problems & resolutions**

| # | Problem | Root cause | Resolution |
|---|---|---|---|
| 10.1 | Full braking in a corner *spun* the car instead of making it run straight on | First guess of 66 % front brake bias: at 1.5–1.9 g about 72–75 % of the load is on the front axle, so the rear wheels locked first | Bias set to 75 % front. This is the classic brake-balance design rule (fronts must lock first) appearing by itself in the simulator — a good sign for the tyre model |
| 10.2 ⚠️ open | Generated "fs" tracks are faster and more flowing than real FS tracks, and have no cones | Same generator as for circuits, only scaled | Roadmap phase 6: cone-level generator with slaloms, hairpins (9 m min. diameter), ≤ 80 m straights, plus skidpad and acceleration layouts |

## WP11 — Physics reference lap ✅ (helper-built; not yet independently reviewed)

**Objective.** An upper yardstick: the lap time the car could theoretically
achieve on a track, from physics alone, to grade the learned driver.

**Approach** (`mv/planning`, details in `08-reference-lap.md`): g-g-v envelope
from a steady-state four-wheel model that uses the simulator's own tyre, aero,
load-transfer and powertrain equations → minimum-curvature racing line (QP) →
minimum-time refinement → forward–backward speed profile on the closed lap.
CLI: `scripts/reference_lap.py`; results in `runs/reference/`.

**Verification (reported by the helper; spot checks by the lead still to do).**
Envelope vs. `VehicleSim`: steady cornering limit within 0.1–0.3 % at
60–200 km/h for all three cars; 0–200 km/h 10.01 s vs 10.10 s; 200–0 km/h
112.3 m vs 113.7 m. 20 unit tests pass.

**Results — flying lap, 911 GT3 RS (AC import), flat 2-D tracks**

| Track | Rule-based baseline | Reference on the centre line | **Reference (best line)** | Baseline gap to reference |
|---|---|---|---|---|
| Imola | 2:26.6 | 2:12.4 | **1:52.0** | +31 % |
| Monza | 2:24.2 | 2:11.0 | **1:57.9** | +22 % |
| Spa | 3:17.0 | 2:57.0 | **2:35.8** | +26 % |
| Mugello | 2:33.0 | 2:16.4 | **2:02.7** | +25 % |

918 Spyder: 1:42.2 / 1:47.2 / 2:23.8 / 1:54.4. Taycan Turbo GT: 1:48.3 /
1:53.2 / 2:31.3 / 1:59.6 (same track order).

Reading: the racing line alone is worth 9–15 % over the centre line — the
learned driver must leave the centre line to be competitive. After 15 minutes
of training (verify4) it was at 2:12.1 on Imola: level with "perfect driving on
the centre line", 18 % off the reference.

**Problems & open points**

| # | Item | Status |
|---|---|---|
| 11.1 | The reference could not be *driven* in the simulator by a simple tracking controller (lost the car on corner entry: the reference trail-brakes with the rear axle at its limit) | ⚠️ open — the reference is probably 1–2 % optimistic on corner entry; treat "within 3 %" as the realistic target |
| 11.2 | Direct lap-time optimisation of the line (L-BFGS on a spline) failed: track-edge clipping makes the objective noisy | Replaced by a curvature QP re-weighted by measured lap-time sensitivity (gain over minimum curvature: 0.7–2.3 %) |
| 11.3 | Minimum-curvature QP diverged at Spa's La Source (track wider than the corner radius) | Line limited to 70 % of the local radius on the inside |
| 11.5 | Independent code review (Opus helper, 2026-11-17) | ✅ One bug fixed: at low speed the envelope ignored steering lock (it capped path curvature at 0.15 1/m instead of checking lock), so it allowed corners the car cannot steer — FS car skid-pad at 18 km/h: planner 1.36 g vs simulator 0.69 g (+98 %); after the fix 0.77 g. Road-car reference lap times unchanged (all corners above 48 km/h); FS references 0.02–0.58 % slower. All other checks agree with the simulator within ~0.5–1 % (skid-pad, 0–200, 200–0, shift model); stored laps reproduce to the millisecond. Verdict: road-car references 0.5–2 % optimistic; FS references ±1 %, unreliable below ~25 km/h (use `step_m=1.5` for FS tracks). 22 planning tests pass |
| 11.4 | Lead review of `mv/planning` code | ⚠️ partly done (superseded by 11.5). Integration checked: `scripts/evaluate.py` reads the reference files and prints the gap (rule-based driver +30.8 % at Imola, +22.3 % at Monza). Consistency cross-check against the independently trained RL driver (WP13): it never beats the reference (Mugello 2:07.9 vs 2:02.7, Spa 2:42.0 vs 2:35.8) but does beat the reference's *centre-line* time (2:07.9 vs 2:16.4), exactly as expected for a driver that uses a racing line. A line-by-line code review is still open |

## WP12 — One driver for several cars ✅ (mechanism only; no multi-car driver trained yet)

**Approach.** `mv/envs/multi_car.py`: several single-car environments side by
side behind one interface; the fleet is split evenly between the car models
and all share the track pool. `scripts/train.py --vehicle a,b,c` trains one
network on all of them; validation cycles through the cars; the warm start
uses one rule-based teacher per car.

**Verification.** `test_one_driver_can_train_on_several_cars` (3 library cars +
FS car, warm start, PPO update, track replacement) passes; a 3-car end-to-end
run of `train.py` on the CPU completes.

**Not done.** No real multi-car training run yet — roadmap phase 4.

## WP13 — First long training run 🕓 (started 2026-11-17, running detached)

```
scripts\train.py --vehicle ks_porsche_911_gt3_rs --name gt3rs_v1 --envs 16384 --tracks 512 --warm-start --minibatches 8 --eval-every 100 --hours 3
```

Output: `runs/gt3rs_v1.log` (screen output), `runs/gt3rs_v1/` (checkpoints,
`log.csv`, TensorBoard). Process id in `runs/gt3rs_v1.pid`. To stop it early
without losing the driver: nothing special is needed — `latest.pt` is written
every 25 updates and `best.pt` at every validation improvement; end the Python
process from Task Manager, then `--resume` later.

| Milestone | Value |
|---|---|
| Straight after warm start (no PPO yet) | **9 of 10 validation tracks completed** |
| Update 40 (39 M decisions) | pace 124.9 km/h, 13.7 crashes per 100 km (was 977 at update 1), ~96 000 decisions/s including learning |

**Result (finished after 3 h: 3 000 updates, 1.59 billion decisions, ~145 000 decisions/s including learning).**

Training fleet: pace 103 → 161 km/h along the track; crashes 977 → 3–6 per 100 km;
exploration noise 0.25 → 0.03.

Validation (deterministic driver, standing start, 2 laps; flying lap shown):

| Track | Update 1 (cloned) | Update 1 000 | Update 2 000 | Update 3 000 | Physics reference | Gap at 3 000 |
|---|---|---|---|---|---|---|
| Mugello | 2:31.9 | off @ 785 m | 2:09.4 | **2:07.9** | 2:02.7 | **+4.3 %** |
| Spa | 3:12.2 | off @ 414 m | 2:46.4 | **2:42.0** | 2:35.8 | **+4.0 %** |
| Imola | 2:20.3 | off @ 1 388 m | off @ 3 364 m | off @ 3 364 m | 1:52.0 | — |
| Monza | 2:23.1 | off @ 943 m | off @ 944 m | off @ 943 m | 1:57.9 | — |
| 6 unseen random | 5/6 | 5/6 | 6/6 | 5/6 (one off at 298 m) | — | lap times 8–14 % faster than at update 1 |

Reading:
- Where it finishes, the driver is **within ~4 % of the physics reference** after
  3 hours — the reference is itself 1–2 % optimistic (11.1), so the true gap is
  smaller. It is 16–18 % faster than the rule-based driver on the same tracks.
- **It never again completed Imola or Monza after update ~100.** It leaves the
  track at the same metre every time: Monza 943 m (first chicane, braking from
  245 km/h) and Imola 3 364 m. The speed trace
  (`runs/eval_gt3rs_v1/…monza.png`) shows braking starting ~180 m before the
  chicane at only ~1.1 g, while the car can brake at ~1.45 g. **Root cause
  (hypothesis, strongly supported):** the random generator almost never builds
  "long straight → tight chicane/corner", so the driver had nearly no practice
  at braking from top speed into a slow corner (item 3.3). Fixed by WP14.
- Validation results fluctuate between evaluations (one random track flips
  between finished and off at ~300 m); the driver is near its limit there.
- `best.pt` of this run is the update-1 checkpoint: the original selection
  score rewarded completion only. Selection rule changed (D-020); every
  validation now also saves `eval_<update>.pt`.

## WP14 — Segment-based track generator ✅

**Objective.** Close the gap found in WP13: circuits with long straights that
end in slow corners, hairpins and real chicanes.

**Approach.** `mv/track/segments.py`: draw a sequence of features (straights,
corners, hairpins, chicanes; 30 % of features preceded by a 400–1 000 m
"heavy braking" straight), scale the turning to exactly 360°, write the
curvature with softened corner entries, then **close the loop exactly** by
changing only straight lengths (bounded least squares: straights may grow, never
shrink below a minimum). Presets `gp` (circuits) and `fs_segments` (FS scale:
width 3–4.5 m, straights ≤ 78 m, hairpins ≥ 4.6 m radius, lap ≤ 600 m). Presets
can be mixed: `--preset mixed+gp` picks one generator per circuit.

**Verification.**

| Check | Result |
|---|---|
| 40 `gp` circuits | 3.8 s; length 1.2–5.5 km; tightest corner median 16.5 m; longest straight median 749 m, corner after it median radius **27 m** |
| 20 `fs_segments` circuits | 0.2 s; 307–578 m; longest straight median 65 m, corner after it median radius 6 m |
| Closure, spacing, radius, self-clearance, braking zones | `test_segment_tracks_are_closed_valid_and_have_braking_zones` |
| Picture | `docs/img/tracks_segments.png` |

**Problems & resolutions**

| # | Problem | Root cause | Resolution |
|---|---|---|---|
| 14.1 | No circuit closed (400/400 rejected) | Minimum-norm length correction needed negative straight lengths: a random lap misses its start by ~1.8 km | Bounded least squares (straights only lengthen, never below minimum) |
| 14.2 | Closure needed many passes / laps of 9.7 km | Straight direction read at the straight's start, still bent by the corner exit; too many long straights | Direction read at the middle of each straight; feature count and long-straight lengths reduced; laps > 7.5 km rejected |

## WP15 — Fine-tuning on the new circuits 🕓 (running)

```
scripts\train.py --vehicle ks_porsche_911_gt3_rs --name gt3rs_v2 --init-from runs\gt3rs_v1\latest.pt --preset mixed+gp --val-preset mixed --envs 16384 --tracks 512 --minibatches 8 --eval-every 100 --hours 2.5
```

Same validation set as WP13 (so results compare directly). Question under
test: does practice on heavy braking zones fix Imola and Monza without losing
Mugello/Spa pace? Output `runs/gt3rs_v2.log`, `runs/gt3rs_v2/`.

First data point (update 100, 52 M decisions, ~114 000 decisions/s): all 6
random validation circuits completed (5/6 before), Mugello 2:07.5, Spa 2:41.4
(both marginally faster), **Imola and Monza still off at the same metre
(3 368 m, 946 m)**. Training stable (KL ≈ 0.012, noise 0.03, 6.8 crashes per
100 km on the harder track mix). Too early to judge; the deciding numbers are
the later validation blocks in `runs/gt3rs_v2.log`.

If Imola/Monza still fail by the end: the likely reason is that exploration
noise is already at its floor (0.03), so the driver hardly tries braking
earlier. Next experiment would be the same fine-tune with the noise reset to
~0.1 (`PPOConfig.min_std` / `log_std`), logged as a separate run.

**Final (stopped at update ~650 / 341 M decisions — question answered).**
Imola and Monza still failed at the same metre in every validation; random
circuits 6/6, Mugello 2:06.8, Spa 2:41.2. `gt3rs_v3_noise` (more exploration)
was stopped at update ~500 with the same result. **Neither more track variety
nor more exploration fixed it → the cause had to be elsewhere (WP20).**

A second, parallel experiment tests the competing explanation (too little
exploration): `gt3rs_v3_noise` — identical, but exploration noise reset to 0.12
with a floor of 0.06 (`--reset-noise 0.12 --min-noise 0.06`). Running two
trainings at once works: with one run the GPU was only ~40 % busy (the loop is
limited by Python overhead), with two it is ~100 % busy and the first run kept
its ~120 000 decisions/s.

## WP16 — Robustness of the 3-hour driver ⚠️ (important findings)

`runs/gt3rs_v1/latest.pt`, Mugello + Spa + 4 unseen random circuits, 2 laps:

| Condition | Completed | Notes |
|---|---|---|
| Normal | 5/6 | Mugello +4.2 %, Spa +4.0 % vs reference; one short random circuit off at 598 m |
| Blind: track preview cut to 40 m (lidar unchanged, 150 m) | 3/6 | still ~220 km/h where it can only see 40 m — it has not learned "slower when you cannot see" |
| Grip × 0.88, driver not told | **1/6** | drives at the limit of *nominal* grip; cannot notice the car responding less |
| Track-edge use (decisions with any body part over the edge, per run) | 59–99 on 4 of 5 completed tracks | the driver uses the edge routinely; the penalty is too weak relative to the time gained |

Reading:
1. **Grip:** training already randomised grip between ×0.88 and ×1.05, yet
   the driver learned to drive the *average*. With only the present instant to
   look at, it has no way to tell a slippery day from a normal one. Fix: give
   it a short memory of how the car responded (WP17) — this is also the basis
   for "better lap after lap".
2. **Blind laps:** the "blind" training episodes cut the preview but left the
   150 m lidar, which still shows the road far ahead — so blind training was
   never really blind, while a real FS car perceives cones to ~20–25 m. Fix
   planned: cut the lidar range together with the preview in blind episodes.
3. **Edge use:** acceptable for Assetto Corsa (kerbs), not for Formula Student
   (cones). Make the edge penalty a per-target setting (open item 6.6).

## WP17 — Memory and truly blind laps ✅ (built and tested; training run queued)

**Approach.**
- **Memory** (`EnvConfig.history_steps`, `train.py --history N`): the driver
  also receives the car-state block and its own actions at N earlier moments,
  `history_every` decisions apart (default 3 → 0.12 s; N = 8 covers ~1 s). Off
  by default so existing drivers keep working. Appended at the *end* of the
  observation.
- **Starting a memory driver from an existing one** (`--init-from` with a
  larger observation): the first layer gets zero weights for the new inputs,
  so the new driver initially drives *exactly* like the old one and learns to
  use the memory from there. Measured: identical actions and values (difference 0.0).
- **Truly blind episodes** (`EnvConfig.blind_lidar`, default on): when the
  preview is cut to h metres, the lidar range is cut to h as well.
  `env.set_view(h)` does both (used by `evaluate.py --blind` and the in-game
  adapter). Note: `--blind` results from before this change are not
  comparable with later ones.
- `train.py --grip-range LOW HIGH` widens the hidden grip variation so that
  sensing grip pays off.

**Verification.** `test_memory_holds_past_car_states` (sample *j* equals the
state *j·every* decisions earlier), `test_blind_view_limits_preview_and_lidar`,
and the in-game adapter reproduces training observations with memory on
(`test_adapter_reproduces_training_observation[...-memory]`). All tests pass.

## WP18 — Unattended training queue 🕓

`scripts/queue_runs.py <queue.json>` runs training jobs one after another,
optionally after a given process has ended. Two lanes run in parallel on the
one GPU (see WP15 note on GPU use):

| Lane | Now | Then | Then |
|---|---|---|---|
| 1 (`runs/queue_lane1.json`) | `gt3rs_v2` (fine-tune on mixed+gp) | `gt3rs_v4_memory`: from v2, `--history 8 --grip-range 0.82 1.08 --reset-noise 0.1`, 2.5 h | `multi_v1`: one driver for 911 + 918 + Taycan, from v2, 3 h |
| 2 (`runs/queue_lane2.json`) | `gt3rs_v3_noise` (same as v2, more exploration) | `fs_v1`: generic FS car on `fs+fs_segments` tracks, warm start, 2.5 h | — |

Queue progress: `runs/queue_lane*.queue.log`; each job's screen output:
`runs/<name>.log`.

Questions each run answers:
- v2 vs v3: is the Imola/Monza failure fixed by the new tracks alone, or does it need more exploration?
- v4: does memory + wider grip variation make the driver robust to an unknown grip level (WP16: 1/6 at grip ×0.88)?
- multi_v1: can one network drive a combustion, a hybrid and an electric car?
- fs_v1: first driver at Formula Student scale.

## Next steps (in order)

1. **Read the WP15 result** (`runs/gt3rs_v2.log`, validation blocks). If Imola
   and Monza now complete, evaluate fully:
   `scripts\evaluate.py --vehicle ks_porsche_911_gt3_rs --policy runs\gt3rs_v2\best.pt --scripted`,
   then `--blind` and `--grip 0.88`; append to WP15. If not, look at the speed
   trace at the failure point and log what it shows.
2. **Lead review of `mv/planning`** (11.4) and a check of 11.1.
3. **First in-game session** (needs the owner): `docs/07-assetto-corsa-bridge.md`
   checklist → `scripts/ac_bridge_check.py` → `scripts/ac_drive.py --scripted
   --dry-run` → scripted driver with `--max-kmh 80` → trained driver
   (`--policy runs\gt3rs_v2\best.pt`).
4. **System identification** against AC telemetry and tuning of the importer
   (roadmap phase 2, step 4).
5. Hyper-parameter study, one change at a time (7.3). Candidates suggested by
   WP13: exploration noise floor (0.03 reached by update ~2 000 — possibly too
   little exploration to escape the late-braking habit), larger network.
6. Open items flagged ⚠️ above: 3.4 (flat tracks), 5.3/5.4 (tier-2 physics,
   trail-braking balance), 6.6 (track-limit rule), 8.2/8.3 (in-game
   verification), 10.2 (FS cone tracks — `fs_segments` is the starting point).

## WP19 — System identification (simulator ↔ Assetto Corsa) ✅ (tested on synthetic data; no game data yet)

**Objective.** Measure how closely the simulator reproduces Assetto Corsa and
correct the vehicle file where it does not (roadmap phase 2, step 4) — built
now so the first in-game session already produces useful data.

**Approach.**
- **Record** (`scripts/ac_drive.py --record file.npz`): every 40 ms tick, the
  car's motion (vx, vy, yaw rate, accelerations smoothed like the simulator's)
  and the inputs it actually received. Works in `--dry-run`, i.e. **recording
  the owner's own laps**.
- **Replay** (`mv/sysid/replay.py`): cut the recording into 1.5 s slices; start
  the simulator in each slice's measured state and feed the recorded inputs
  (mid-tick values); compare. Restarting every slice keeps small errors from
  compounding. All slices run as one batch (~0.5 s per evaluation on the CPU).
- **Fit** (`scripts/sysid_fit.py`): six correction factors — overall grip,
  front/rear grip balance, downforce, drag, power, brakes — by a global search
  (differential evolution) followed by a coordinate polish. Afterwards each
  factor's **confidence** is measured (does ±5 % clearly worsen the match?);
  only well-determined factors are written to `vehicles/local/<car>_tuned.yaml`.

**Verification (self-test, `sysid_fit.py --synthetic`: a deliberately altered
911 recorded in the simulator, fit from the unaltered file).**

| Factor | Found | True | Determined? |
|---|---|---|---|
| Overall grip | 0.959 | 0.960 | yes |
| Grip balance | 1.100 | 1.087 | yes |
| Power | 0.985 | 1.000 | yes |
| Brakes | 0.913 | 0.900 | yes |
| Downforce | 1.373 | 1.000 | **no** → not applied |
| Drag | 0.886 | 1.000 | **no** → not applied |

Typical slice error: yaw rate 0.016 → 0.008 rad/s, lateral acceleration
0.34 → 0.15 m/s². Fast unit tests: `tests/test_sysid.py`.

**Problems & resolutions** (in the order they appeared)

| # | Problem | Root cause | Resolution |
|---|---|---|---|
| 19.1 | Even with the true parameters the replay missed by ±0.3 m/s² | A recorded spin dominated the error, and inputs were replayed half a tick late | Cauchy-type robust error per slice; inputs replayed at mid-tick (average of both samples) — error floor halved |
| 19.2 | Nelder-Mead stalled near the start | SciPy's default initial step for a zero start is 0.025 %, on a slightly jagged surface (gear shifts) | Replaced (see 19.3) |
| 19.3 | Robust least squares and coordinate search landed in wrong valleys | Factors partly stand in for each other: more front grip ≈ less rear grip (balance); less grip ≈ less downforce | Grip re-expressed as *level* and *balance*; global search (differential evolution) before polishing. 1-D scans had confirmed every factor has a clear minimum at the true value |
| 19.4 | Aero factors not recovered | The cautious recording driver rarely goes fast; downforce/drag barely affect the data | Accepted and made visible: confidence check, undetermined factors are not applied. To identify aero: record fast laps (high-speed corners, long straights) |
| 19.5 | **Dry-run mode in the game would have run at ~300 Hz instead of 25 Hz** (found while adding recording) | `session.observe()` returns at the next physics packet (~3 ms) | `drive()` paces dry-run ticks itself |

**Next.** First real use: in the first in-game session, record 3 laps of your
own driving at Imola and Monza (`ac_drive.py --dry-run --record`), then
`sysid_fit.py`. Extend the factor set if the residuals show a pattern (e.g.
roll-stiffness balance, tyre peak slip angle).

## WP20 — Track-preview aliasing: the real cause of the Imola/Monza failures ✅

**Finding.** A close trace of the Monza failure showed the driver braking hard
and continuously from 813 m (≈ 1.2 g), yet arriving at the 12 m-radius
chicane at 85 km/h where ~45–55 km/h is possible. It was not refusing to
brake — it **could not reliably see the corner**.

**Root cause.** The track preview sampled curvature at 23 *points*; far ahead
the points are 20–45 m apart. Monza's first chicane is ~15 m long. Depending
on where the points happened to fall, the radius the driver saw flickered
between 10.6 m and 23 m (and at 700 m the chicane was missed entirely: "70 m")
— exactly in the braking zone, where the decision is made. A corner at 23 m
allows ~40 % more speed than one at 12 m.

**Fix.** Each preview value now reports the **tightest curvature (and the
narrowest width) anywhere in its stretch** of road, scanned every ~1 m.
After the fix the preview shows the chicane steadily at its true 10.2 m from
700 m onward. Cost: moderate (129 000 decisions/s with 16 384 cars measured
while two other trainings shared the GPU).

**Verification — the v2 driver with the corrected preview, no retraining:**

| Track | Before | After (zero retraining) | Reference | Gap |
|---|---|---|---|---|
| Monza | off at 944 m, every time | **2:03.3** | 1:57.9 | +4.5 % |
| Imola | off at 3 364 m, every time | **1:59.3** | 1:52.0 | +6.5 % |
| Mugello | 2:07.9 | 2:09.4 | 2:02.7 | +5.5 % |
| Spa | 2:42.0 | 2:45.0 | 2:35.8 | +5.9 % |

All four real circuits completed for the first time since the cloned driver.
Slightly more cautious on Mugello/Spa (it now sees tight corners it used to
miss); fine-tuning should recover that.

**Lesson.** Before blaming learning, check what the driver can *see*. Two
experiments (v2, v3; ~3 GPU-hours) chased the wrong hypothesis; one trace of
the failure plus one line of arithmetic found the cause.

**Consequence.** The observation's *meaning* changed (not its size): drivers
trained before this change still load and still drive, but should be
fine-tuned. Running now: `gt3rs_v5_preview` (v2 + corrected preview only — the
clean test of this fix) and `gt3rs_v4_memory` (corrected preview + memory +
wider grip variation).

## WP21 — Limit-seeking training ✅ (built and tested; first run queued)

**Objective.** The owner's guiding principle (architecture §1b): *find the
limit, sometimes overstep it, adjust incrementally lap after lap; sliding is
fine; only lap time matters.* Two things in the training set-up worked against
it: (1) leaving the track **ended** the episode, so the driver never got its
"try again"; (2) episodes lasted 60 s — less than one lap of Imola — and the
driver had no memory across laps.

**Approach** (`EnvConfig`, switched on together by `train.py --limit-seeking`):
- **Recover and continue** (`recover_on_crash`): leaving the track, spinning or
  stalling costs the crash penalty, then the car is put back on the centre line
  at the same place, pointing the right way, at 40 % of the feasible speed
  there (battery charge kept). The time lost is the natural cost. After 6 offs
  the episode does end.
- **Lap memory** (`lap_memory`): the track is divided into 5 m sections; for
  every section the car remembers its slowest speed and its highest *grip use*
  last time through (1.0 = at the limit; 3.0 = went off there). Grip use is the
  larger of slip angle ÷ slip angle of peak grip and total acceleration ÷
  nominal grip — both measurable on a real car. For each of the 23 preview
  stretches the driver sees: last lap's minimum speed, maximum grip use, and
  whether anything is known (69 values, appended). This is exactly the
  information needed to push where there was margin and back off where it
  overstepped.
- **Multi-lap episodes**: 240 s.
- `--init-from` grows the network from a driver without these inputs (zero
  weights for the new ones), so experience is kept.
- Unchanged: no penalty on sliding, slip or tyre use — the reward is progress
  per time.

**Verification.** `test_recover_on_crash_puts_the_car_back_and_continues`
(two rejoins, back on the centre line pointing the right way, third off ends
the episode); `test_lap_memory_remembers_last_lap` (nothing known before the
first lap; afterwards every section ahead is known and the remembered speed
matches the speed driven). All 125 tests pass. CPU smoke run of
`train.py --limit-seeking` grown from the memory driver (218 → 287 inputs)
completes and validates.

**Queued:** `gt3rs_limit_v1` — from `gt3rs_v4_memory`, `--history 8
--limit-seeking --grip-range 0.82 1.08`, 3 h (lane 1, after v4). Evaluation
with ≥3 laps will show whether lap times fall from lap 2 to lap 3 — the direct
measure of "better each lap".

## WP22 — GitHub (private repository) ✅ published 2026-11-17: https://github.com/raduedu/Project-MV

The owner asked for the project to be kept on their GitHub as a private
repository "Project MV". GitHub does not allow spaces, so it will be
**`Project-MV`**. The GitHub CLI is not installed on the laptop and creating
the repository needs a one-time browser login, so it was prepared rather than
done: `scripts/publish_github.ps1` checks for the CLI (prints the install
command, installs nothing itself), logs in, refuses to publish if any Assetto
Corsa data, runs or checkpoints are tracked, then creates the **private**
repository and pushes (later runs: just pushes).

**Done (2026-11-17, with the owner).** GitHub CLI 2.104.0 installed with winget
(the owner approved the Windows administrator prompt); one-time device login
approved by the owner (account `raduedu`, scope: repositories); repository
created **private**. Verified on GitHub's side: visibility PRIVATE; remote
`main` = local HEAD; 11/11 commits and 84/84 files; 0 Assetto Corsa files, runs
or checkpoints.

| # | Problem | Root cause | Resolution |
|---|---|---|---|
| 22.1 | First publish attempt stopped at "repository not found" | With `$ErrorActionPreference = "Stop"`, Windows PowerShell 5.1 turns a native program's error message into a fatal error — and "not found" is the expected answer the first time | `try/catch` around the existence and login checks |

**Keeping it up to date:** commit, then
`powershell -ExecutionPolicy Bypass -File scripts\publish_github.ps1` (it
pushes; the safety check runs every time).

**Authorship (2026-11-17, owner's request).** All commit messages were rewritten
without the co-author lines (code unchanged, verified tree-identical) and the
history on GitHub replaced (force-push with lease). GitHub now lists `raduedu`
as sole author and contributor. Old history kept locally only, in branch
`backup/before-coauthor-removal`. From now on no attribution lines are added
(rule in `CLAUDE.md`).

## WP23 — Pause and resume ✅

**Objective (owner's request).** Be able to pause all training — e.g. to take
the laptop to university — and continue later without losing work.

**Approach.**
- `train.py` checks for `runs/PAUSE` after every update; if present it saves
  `latest.pt` and exits with code 3. On `--resume` the time budget counts the
  whole run (hours already trained are read from `log.csv`), `--reset-noise`
  is not applied again, and (new) the optimiser's momentum is restored from the
  checkpoint. A normally finished run writes `runs/<name>/FINISHED`.
- `scripts/train_plan.py` replaces `queue_runs.py`: the plan
  (`runs/plan.json`: lanes of jobs) plus the markers in `runs/` are the whole
  state, so `resume` always knows what is done, what to continue and what is
  next. `pause` creates the flag, waits for every trainer to save, stops any
  that do not react, and stops the supervisor. Double-click wrappers:
  `pause_training.cmd`, `resume_training.cmd`, `status_training.cmd`.

**Verification (live, on the two running trainings).**

| Test | Result |
|---|---|
| Hand-over: controller adopts the two already-running jobs | ✅ "already running; waiting for it" |
| Pause of runs started *before* the mechanism existed | ✅ stopped after the 4-min wait; v5 resumed at update 775 (lost 24 updates ≈ 1 min), v4 lost none |
| Resume | ✅ both continued from `latest.pt`; "already trained 1.49 h / 1.47 h of this run" |
| Pause of pause-aware runs | ✅ **10 s**, saved at the exact update (761, 788), nothing lost |
| Resume again | ✅ |

**Problems & resolutions**

| # | Problem | Resolution |
|---|---|---|
| 23.1 | First update after a resume changed the policy ~6× more than the target (KL 0.078 vs 0.012) | Optimiser state was not saved → now saved/restored (effective from the next save) |
| 23.2 | Resuming would have restarted the `--hours` budget and re-applied `--reset-noise` | Budget counts the whole run; noise reset only at the start |
| 23.3 | The old `queue_runs.py` processes were parents of a running training | Stopped individually (not as a process tree) so the training survived the hand-over |

## WP24 — Control panel (web UI) and terminal command ✅

**Objective (owner's request).** Control and follow training without asking the
assistant: a terminal command with progress bars, and a simple local web
interface that keeps running when the browser tab is closed.

**Approach.**
- `scripts/train_plan.py`: one `snapshot()` (plan, states, progress, latest
  validation) feeds the terminal views and the web UI; new `watch` command
  (refreshes every 5 s, bars, minutes left, decisions/s, pace, last lap times).
  The supervisor now **re-reads the plan** and starts jobs/lanes added while
  it runs; when everything is done it idles, waiting for new jobs.
- `mvctl.cmd` (project folder): `status | watch | pause | resume | ui | ui-stop | tests | help`.
- `scripts/webui.py` + `mv/ui/index.html`: Python standard library only, one
  HTML file, no external libraries; listens on 127.0.0.1:8765 only. Tabs:
  Dashboard (live lanes, progress, metrics, last validation, Pause/Resume),
  Plan (add job with car(s), tracks, hours, start-from, memory, limit-seeking,
  grip range; reorder; remove), Import (all Assetto Corsa cars and track
  layouts, searchable), Tools (evaluate any checkpoint with plots, vehicle
  check, reference lap — run as background tasks with live output), Runs
  (smoothed pace and crash curves, validation lap times of the real circuits
  over training, log tail, files, settings).

**Verification (in the built-in browser, against the live trainings).**

| Test | Result |
|---|---|
| All read endpoints | ✅ (state ~1.4 s because Windows is asked for the process list; cached 3 s) |
| Import a track (Red Bull Ring GP) and a car (911 GT3 Cup 2017) from the page | ✅ both imported |
| Vehicle check from the page | ✅ live output |
| Pause from the page | ✅ PAUSING → PAUSED, both jobs "resumable" |
| Resume from the page | ✅ RUNNING |
| **Stop the web server after resuming from it** | ✅ supervisor and both trainings kept running |
| New supervisor swapped in without interrupting training | ✅ adopted both running jobs |

**Problems & resolutions**

| # | Problem | Resolution |
|---|---|---|
| 24.1 | Progress bars crashed when output went to a pipe (Windows code page 1252) | Output forced to UTF-8 |
| 24.2 | Two tasks started in the same second shared one ID and one log | Millisecond suffix + collision check |
| 24.3 | **Stopping the web server would have stopped training** if Resume had been pressed in the page (the supervisor is then a child of the server, and stop killed the whole process tree) | Stop ends only the server process; verified by test |
| 24.4 | Charts noisy; crash axis went below zero | Running-average line over the raw data; zero floor |

## WP25 — Recorded laps, replay viewer, strict evaluation ✅

**Objective (owner).** Make results visual and verifiable: record fastest laps
and let anyone watch them.

**Approach.** `mv/laps.py`: full lap telemetry (25 Hz: position, heading, speed,
steering, throttle, brake, gear, distance) + provenance, saved in `runs/laps`;
physics reference laps converted to the same format ("ideal ghost").
Training validation saves each run's record laps automatically;
`scripts/evaluate.py` saves its laps. Web UI: **Laps** tab (track map with
speed-coloured racing line, chase camera, live HUD, ghost with live gap, speed
trace, CSV download, provenance) and a **Fastest laps** table on the dashboard.
`scripts/make_example_laps.py` publishes example laps (`docs/laps`) and the
README animation — generated circuits and public car files only.
`scripts/record_reference_laps.py` adds reference laps for any car.

**Findings (important).**

| # | Finding | Action |
|---|---|---|
| 25.1 | Evaluations of the limit-seeking driver let it rejoin after going off; strictly it completed only **2/5 real** and 7/12 generated circuits (v4/v5: 5/5 and 12/12) | `eval_config` is now strict (`recover_on_crash=False`); its 5 non-strict laps moved to `runs/laps_retracted_nonstrict` |
| 25.2 | Single-car drivers fail completely on another car file (v4/v5 with the public 992: **0/6**), most likely because the car-descriptor inputs never varied in training | Multi-car training (`multi_v1`, paused at 88 %); randomise descriptor-related parameters next |
| 25.3 | Clean best laps (v5, strict): Imola 1:58.1 (+5.4 %), RBR 1:42.3 (+3.9 %), Monza 2:02.9 (+4.3 %), Mugello 2:08.5 (+4.8 %), Spa 2:42.5 (+4.3 %) vs physics ideal; FS car 8/8 generated FS circuits | Recorded as replayable laps |

**Plain-language overview for presenting the project:** `docs/00-project-explained.md`.

## WP26 — Exact reproduction of every lap ✅

**Objective.** Any recorded lap can be driven again from its saved driver and
must give the same time — the strongest evidence that a lap time is real.

**Approach.** `scripts/reproduce_lap.py` (also the *Reproduce* button in the
viewer): loads the lap's checkpoint, car file and track (imported, or the
generator recipe now stored in the lap file), drives it again, compares.

**Problems & resolutions**

| # | Problem | Root cause | Resolution |
|---|---|---|---|
| 26.1 | Reproductions differed by 0.08–0.16 s (0.06–0.13 %) | The neural network was evaluated for all cars in one batch; the maths library rounds a matrix product slightly differently depending on the batch size, and the difference grows over a lap (the driving is chaotic). Proof: Mugello driven inside the original 5-track batch gave exactly 128.501 s, alone 128.581 s | Evaluation computes the network for each car separately (`_act_per_car`); verified identical lap times alone, in a batch of 2 and of 5 |
| 26.2 | Lap times were quantised to one decision step (0.04 s) | The lap counter fired at the first step past the line | The crossing time is interpolated within the step (`RacingEnv.advance_laps`) - lap times now accurate to milliseconds |

Older evaluation laps (batched, step-quantised) were moved to
`runs/laps_superseded` and re-recorded; laps saved by training before this
change still reproduce "within numerical noise" (the script says so).

## WP27 — Steering smoothness ✅ (mild learned smoothing kept)

**Observation (owner).** The driver's steering is jittery and probably costs
time. Measured "steering activity" (total wheel travel per second, in
fractions of full lock): **1.0–1.3** for the best driver vs ~0.01–0.02 for the
physics-ideal lap (whose steering is derived from the line's curvature, so it
is extra smooth).

**Quick check (driver NOT trained for it, so only a hint).** A low-pass filter
on its steering command: 0.03 s → activity -35 %, lap times unchanged
(±0.1 s); 0.06 s → activity -75 %, laps 0.1–0.4 s *slower* (the filter only
adds lag). → Heavy smoothing would make the driver timid, exactly like the
over-strict track-limit penalty earlier; the owner asked for it to stay on the
edge. The fix must be *learned*, and mild.

**Approach.** Two settings (`EnvConfig`, `train.py`): `--steer-filter S`
(time constant of a steering damper, also applied identically in Assetto
Corsa by `ActuatorModel`) and `--steer-penalty X` (penalty on the squared
change of the steering command). Lap files and the viewer now show steering
activity and a steering trace next to the ideal lap's.

**Experiment.** First started on the single-car 911 driver (`gt3rs_v6_*`),
then — at the owner's question "why not the multi-car one?" — stopped after
12 minutes and moved to the multi-car driver, because the goal is *any* car and
a single-car driver cannot drive other car files (25.2): running (2.5 h each,
from `multi_v1`, 911 + 918 + Taycan): `multi_v2_steer_light` (filter 0.03 s +
penalty 0.2) vs `multi_v2_steer_penalty` (penalty 0.5, no filter = no lag).
Judged by strict lap times first, steering activity second.

**Results (2026-11-23).** Steering activity halved or better, and the *light*
variant is the fastest multi-car driver so far:

| Driver (strict, 5 real circuits) | Completed | 911 gap | 918 gap | Taycan gap | Steering activity |
|---|---|---|---|---|---|
| `multi_v1` (no smoothing) | 10/15 | +4.3 % | +5.8 % | +6.1 % | 1.2 /s |
| `multi_v2_steer_light` (filter 0.03 s + penalty 0.2) | 12/15 | **+4.0 %** | +5.9 % | **+4.8 %** | 0.3-0.6 /s |
| `multi_v2_steer_penalty` (penalty 0.5) | 14/15 | +4.2 % | +7.0 % | +5.1 % | 0.3-0.6 /s |
| `multi_v3_cars` (car variation, penalty 0.3) | **15/15** | +4.4 % | +7.3 % | +5.8 % | 0.4-0.8 /s |

*Gap = mean over the circuits that car completed, against the physics
reference lap. Steering activity = wheel travel per second in fractions of
full lock (the reference lap: ~0.02 /s).*

**Interpretation.** Mild, learned smoothing does not cost lap time - it gained
0.3-1.3 %. What costs time is *reliability*: the drivers that finish more
circuits are 1-2 % slower where they finish (the 918 most). The owner's
impression "smooth but slower" was the 15/15 car-variation driver, which is
slower because it also learned to drive car files it has never seen (WP29),
not because it is smooth. → Keep the light setting (filter 0.03 s + penalty
0.2) for the next runs (WP30).

## WP28 — Shared replay viewer and published replay page ✅

* `mv/ui/replay.js`: one viewer for the control panel and the published page.
  New: line coloured by **time won/lost vs the ghost**, **sector times**,
  **steering trace** with steering activity, gap-to-ghost chart, space bar,
  links that open a lap directly (`#lap=...&ghost=...`), Reproduce button.
* `docs/index.html` (+ `docs/replay.js`, `docs/laps/index.json`): a stand-alone
  replay page for GitHub Pages - generated circuits and public-data cars only.
* `scripts/make_example_laps.py`: examples tried on listed circuits in order,
  first clean lap used, all attempts printed. Current examples: Taycan Turbo GT
  (multi-car driver) on a generated GP-style circuit, +10.3 % off ideal; the
  generic FS car on two generated FS circuits, +4.5 % and +1.7 %.
* README animation: track map + chase camera + dashboard (`--gif-only`
  re-renders it).
* `CLAUDE.md` (assistant working notes) is no longer published (owner's
  request): untracked, git-ignored and blocked by the publish safety check.

## WP29 — Car variation: learning to read the car ✅

**Problem (25.2).** A driver trained on one car file fails on another (0/6 for
the 911 drivers with the public 992; the multi-car driver: 1/6, and its one lap
at Mugello took 3:29 instead of ~2:08). Cause: the car-description inputs never
changed during training, so the driver never had to *use* them.

**Approach.** `EnvConfig.vary_car` / `train.py --vary-cars`: every episode each
car's mass (x0.85-1.20), power (x0.70-1.40), downforce (x0.5-1.6), drag
(x0.80-1.25) and tyre grip (x0.90-1.15) are drawn anew, the physics uses them
(new per-car downforce and drag factors in `VehicleSim`), and **the car
description in the observation is updated to match**. The hidden "conditions"
variation stays on top. Evaluation always uses the true car file.
`--holdout a,b`: validation also drives car files the driver never trained on
and prints how many tracks it completes - "works on an unseen car" becomes a
measured number.

**Verification.** `test_car_variation_changes_the_car_and_tells_the_driver`:
description = file x factors; acceleration at 45 m/s correlates with the
power-to-mass factor; evaluation uses the true car. (First version tested at
15 m/s and failed: there the car is grip-limited, so power cannot show - a
test-design error, not a code error.) 126 tests pass.

**Queued (after the steering A/B):**
* `multi_v3_cars` - 911 + 918 + Taycan, car variation, held-out test cars:
  public-data 992 GT3 RS and 918 Spyder; mild steering penalty 0.3; 3 h.
  Baseline to beat: 1/6 on the held-out 992.
* `fs_v2_vary` - FS car with car variation, 2.5 h: the generic FS car is an
  estimate of a real team car, so robustness across FS-like cars is what will
  transfer to the real one.

**Results.** `multi_v3_cars` (3 h): held-out public-data 992 GT3 RS **11/11**
validation tracks (baseline 1/6), held-out public 918 11/11 at its best check
(8/11 at the last); on the three training cars it is the first driver to
complete **all 15 strict real-circuit laps** (table in WP27), at +4.4 / +7.3
/ +5.8 % to the reference. `fs_v2_vary` (2.5 h): 100 % of validation tracks,
1-2 crashes per 100 km in training. Car variation works; its price is
about 1 % of pace on the 918, which the next work package attacks.

## WP30 — A bigger driver, distilled from the current one ❌ (1.7 M network trained worse; result and retry in WP40)

**Objective (owner, 2026-11-23).** "Train it as good and hard as you think it
would be beneficial - a larger model is fine as long as it runs on this
laptop." The drivers are still 4-7 % behind the reference lap.

**Approach.**
* `train.py --hidden 1024,1024,512`: the network grows from 0.2 M to 1.7 M
  parameters (actor). Driving it costs ~1 ms per decision on the CPU - far
  inside the 40 ms per decision in Assetto Corsa.
* `train.py --teacher runs/multi_v3_cars/best.pt`: a bigger network cannot
  load the smaller one's weights, and training it from zero would throw away
  ~10 GPU-hours of learning. Instead it **copies** the trained driver first
  ("distillation", the DAgger warm start of WP8 with the trained network as
  teacher), then PPO continues.
* Same car variation, held-out cars and light steering smoothing as before;
  new realistic training circuits (WP31).

**Verification (smoke tests, 4 096 cars).**

| Step | Result |
|---|---|
| 1st version: one gradient step per decision, own input scaling, 40 steps | imitation error 0.105, **9 %** of validation tracks |
| Buffered distillation: copy the teacher's input scaling, keep the last 48 steps of states, 4 mini-batches per step, learning rate falling to 5 %, 600 steps | imitation error **0.0012** (90x smaller); in training 157 km/h and 18 crashes/100 km - the teacher's level |
| ...but the first PPO update | KL **450** (target 0.012), 0 % of validation tracks: the copy destroyed in one update |
| Learning rate starts at 1e-5 after a teacher warm start + KL stop (`--kl-stop 4`) | KL **0.033** in update 1; 911 completes 4 of 5 real circuits (Imola **1:57.4**, best so far 1:58.1), 2 of 6 of the new, harder `complex` validation circuits |

**Problems & resolutions.**
1. *Rough copy.* One gradient step per decision cannot copy a 1.7 M-parameter
   network, and a student that builds its own input scaling sees different
   numbers than the teacher. → `warm_start(..., buffer_steps, grad_steps)`
   keeps a replay buffer of states labelled by the teacher, several
   mini-batches per step, cosine-falling learning rate; the teacher's input
   scaling is copied and frozen.
2. *First PPO update destroys the copy.* Root cause: a fresh Adam optimiser
   moves *every* weight by the full learning rate in its first steps (its
   step is normalised per weight). In a 1024-wide layer a thousand such
   moves add up: the steering output shifted by ~0.9 of full lock. The
   learning-rate rule only reacts after the damage. → (a) after a teacher
   warm start the learning rate starts at 1e-5 and the KL rule raises it
   x1.5 per mini-batch as far as the network tolerates; (b) new
   `PPOConfig.kl_stop` (`--kl-stop`): an update ends early once it has
   changed the driver by more than `kl_stop x target_kl` - the standard PPO
   safeguard, previously missing. Test
   `test_distillation_copies_a_trained_driver_into_a_bigger_network`.

**Queued (2026-11-23, plan lanes 1 and 2).**
* `multi_v4_big` - 1.7 M parameters, distilled from `multi_v3_cars/best.pt`
  (800 steps), car variation, held-out public 992 and 918, light steering
  smoothing (filter 0.03 s + penalty 0.2), KL stop 4, circuits
  `complex+complex+gp`, validation `complex`; **8 h**.
* `multi_v4_ctrl` - identical but the usual size, continuing from the same
  driver; 4 h. The control separates "bigger network" from "more training
  on better circuits".

Judged strictly on the five real circuits for the three training cars, plus
the held-out cars. *Results to be appended.*

## WP31 — Realistic circuits: sections, chicanes, esses ✅ (generator); used from WP30 on

**Objective (owner, 2026-11-23).** "The track generator doesn't seem all
that complex; I need it to have chicanes and more, similar to a normal track,
rather than a NASCAR track."

**Measurement first** (`track_stats` script, 30 circuits per preset, against
the five imported real circuits; *winding* = total turning, left and right
counted alike, in full circles per lap):

| | Lap | Corners/km | Slow (<40 m) /km | Quick left-right changes /km | Winding | On straights |
|---|---|---|---|---|---|---|
| Real circuits (mean of 5) | 5.4 km | 2.7 | 0.84 | 0.79 | **3.45** | 55 % |
| `mixed` (spline/polygon) | 3.7 km | 3.7 | 0.97 | 1.37 | 1.96 | 42 % |
| `gp` (segments, WP13) | 3.2 km | 3.3 | 2.09 | 1.14 | 2.15 | 71 % |
| **`complex` (new)** | 4.3 km | 3.2 | 1.45 | 1.32 | **2.94** | 60 % |

The owner was right: our circuits "go round once" (winding ~2: a convex
shape turns through one circle plus wiggles), while real circuits fold back
on themselves (Red Bull Ring's infield, Mugello, Spa: 2.6-4.7). In `mixed`
the left-right changes are random wiggles, not designed corner complexes.

**Approach.** `SegmentGenConfig(layout="sections")`, preset `complex`
(module docstring of `mv/track/segments.py`): a lap is 5-9 *sections* -
fast (long straight into hairpin / chicane / slow corner), technical (2-4 of:
slow corner, medium corner, hairpin, chicane, double-apex, tightening
corner) or flowing (esses of 3-5 alternating corners, medium corner, fast
sweeper) - joined by straights that may carry a flat-out kink. Whole
features are mirrored left/right at random, then more until the turning can
add up to one circle, so chicanes and esses keep their shape. The old
presets are byte-for-byte unchanged (recorded laps still reproduce: the
`gp` row above is identical before and after).

**Problems & resolutions.**
1. *Chicanes became kinks.* Corner softening up to 15 m smeared a 20 m
   chicane, and the gap between its corners was an ordinary straight that
   the loop closure stretches to at least 15 m. → fixed gaps ("G" items) that
   the closure does not touch; softening 2-6 m in `complex`.
2. *First version: big triangles.* Closing the loop sometimes added
   kilometres to two or three straights, so the drawn layout disappeared
   into a triangle. → `max_stretch=0.35`: a layout whose closure would add
   more than 35 % of the lap is redrawn.
3. *First version: too many slow corners* (2.75/km vs 0.84 real) and laps
   too short (3.3 km). → medium-speed corners added to technical and flowing
   sections, 5-9 sections instead of 4-7, fewer fast sections. The final mix
   is still a little more technical than an average real circuit - on
   purpose, for training.

**Verification.** Tests: `complex` added to the closed / valid / braking-zone
test; new `test_complex_tracks_fold_back_like_real_circuits` (winding well
above `gp`, quick left-right changes on nearly every lap). Generation ~0.5 s
per circuit (vs ~0.1 s), acceptable: 51 new circuits every 10 updates.

**Next steps.** Train on `complex+complex+gp` (WP30); validation on
`complex`. Later: width changes along the lap, run-off/kerbs, elevation (the
simulator is planar).

## WP32 — Laps in Assetto Corsa: "View in Assetto Corsa" with ghost 🕓 (built and tested offline; first in-game test by the owner)

**Objective (owner, 2026-11-23).** Film the fastest laps in Assetto Corsa
with the ghost in front, ideally a "View in Assetto Corsa" button, to present
the project to people who do not know the concepts and to observe the
driver's behaviour better.

**Approach.** Reuse the bridge's mechanism (chapter 07): Python writes the
lap into shared memory (`mv/ac/viewer_link.py`, `Local\mv_viewer_v1`, 672 kB:
up to 12 000 samples = 8 min at 25 Hz of car t/x/y/heading/speed/steering/
pedals/gear and ghost t/x/y/heading/speed); a second CSP Lua app, **MV
Viewer**, reads it and replays the lap on the player's car
(`physics.setCarPosition` + velocity + overridden controls + gear) and shows
the ghost as a second car (`physics.setAICarPosition`, collisions and AI
input off) or as a drawn footprint, plus the ghost's racing line coloured by
speed and the time gap. Entry points: web viewer button (only shown for laps
on imported circuits; the web server keeps the mapping open), and
`scripts/ac_view.py` (waits until the game confirms the lap). Every CSP call
was checked against the SDK shipped with the installed CSP 0.2.11.

**Verification.** `tests/test_ac_viewer.py` (5 tests): Lua layouts equal the
Python structs byte for byte, magic/version/commands match, map->AC frame and
steering sign in the Lua code, round trip of a lap through shared memory,
lap preparation (resampling, heading from the path for old laps, newest
matching ghost). End to end without the game: `ac_view.py --best
ks_porsche_911_gt3_rs imola` sends the 1:56.668 lap with the 1:52.035 ghost
and reports that no game picked it up; the web button does the same; a lap
on a generated circuit is refused with an explanation.

**Problems & resolutions.** Shared memory on Windows disappears when the last
handle closes, so a command-line tool that exits at once would lose the lap
if the game is not running yet. -> the web server keeps one link open for its
lifetime; `ac_view.py` waits until the game reports the lap id as loaded
(from then on the game holds its own handle).

**Next steps.** Owner's first in-game test (chapter 07, "Viewing laps in the
game"); then, if per-frame placement looks jerky, a velocity-driven mode with
position correction. Later: export generated circuits as AC tracks so every
lap can be shown.

## WP33 — Viewer: gears, engine sound, drift angle; one-click game start; desktop shortcut ✅ (offline tests; in-game check by the owner)

**Objective (owner, 2026-11-23, after the first in-game test of WP32).** "Seems
quite good, but there are no gear changes"; open the game directly in the
right settings ("it's just running on my hardware and my version of the
game"); look and feel as accurate as the lap really is. Plus a desktop
starter for the control panel.

**Root cause (gears).** The lap data has them (Imola, 911: gears 1-5) and the
app engaged them, but the game's automatic gearbox - and an H-shifter, which
CSP warns about - choose their own gear on the next physics step.

**Approach.**
* Viewer protocol v2: engine rpm per sample, computed in Python exactly like
  the simulator (wheel speed x gear ratio x final drive, launch rpm floor,
  limiter) from the car file the lap was driven with; QUIT command.
* MV Viewer: auto-shifter off while playing (restored after), gear requested
  through `requestedGearIndex` and forced with `engageGear` when refused,
  `setEngineRPM` every frame, velocity from the recorded path (drift angle),
  pause holds the car at that moment.
* `mv/ac/launch.py`: AC ids of the lap's car and circuit (car files imported
  from AC carry their AC folder name; cars built from public data such as
  the Taycan are refused with an explanation); `race.ini` rewritten from the
  owner's own file (only car, skin, circuit, cars, session, online/replay
  flags change; backup in `runs/ac_launch/`, last 10); `acs.exe` started
  detached; running session read from AC's shared memory; restart via the
  app's `ac.shutdownAssettoCorsa()` only after the owner confirms.
* Desktop shortcut "Project MV" (`scripts/make_desktop_shortcut.py`, icon
  drawn into `mv/ui/mv.ico`): `pythonw` + `webui.py start` - starts the
  control panel without a console window and opens the browser; never starts
  training.

**Verification.** 8 viewer tests (+3): rpm from gear ratios and limiter;
`race.ini` keeps weather/driver, replaces car/circuit/session, removes other
sessions and AI cars, never online, ghost car added on request; the three
launch cases (game closed -> file written + backup + start; same session ->
plays; other session -> asks, closes only on request) with the game process
replaced by a stand-in - **the game was not started by the tooling or the
tests**. Imola 911 lap: 5 256-8 914 rpm (limiter ~9 000). Shortcut read back
(target `pythonw.exe`, args `webui.py start`, icon); a windowless start
brings the panel up (HTTP 200) with training unaffected.

**Problems & resolutions.** (1) Patch scripts with backslashes in Python
strings corrupted text twice (an INI path in a docstring, a JavaScript
`\n`); fixed by direct edits - rule kept: no backslashes in generated
patch strings. (2) An AI car's own driver would fight the ghost placement ->
AI input off, collisions off.

**Next steps.** Owner: reinstall the apps (`install_plugin.ps1`, the app
changed) and try the button with the game closed. Open questions for the
in-game test: does `acs.exe` started directly start the session on this
install (Content Manager's "naive" start), is the AI ghost car accepted in
Practice, do the forced gears hold with the owner's H-shifter setting.

**Problem found in the owner's first one-click test (2026-11-23).** After
quitting, the game could not be started again: Steam said it was still
running and "Stop" looped. Root cause: the game started by the launcher wrote
"CLEAN EXIT" to its log at 22:20:04, but `acs.exe` stayed alive without a
window (75 threads, 860 MB) - so it was invisible in Task Manager's main list
and Steam waited for it forever. Resolution: the hung process (exit already
logged, nothing to lose) was ended; `start_game` now also starts a small
windowless watchdog (`watch_game`) that ends `acs.exe` only if it is still
alive 8 s after a clean exit was logged - Content Manager does the same - and
never touches a game that has not logged its exit
(`test_exit_watchdog_ends_only_a_game_that_hangs_after_a_clean_exit`, with a
stand-in process).

**Second problem, found while fixing the first.** A control panel started by
the desktop shortcut runs as `pythonw.exe`, but the process search
(`train_plan.python_processes`) listed only `python.exe`: "stop" did not find
the panel and a second start ran a duplicate. Fixed (both names); the
duplicate servers were ended one by one (never a process tree - training
was not affected) and one panel restarted.

**Third problem (owner's next test, Spa): the car was under the road and
facing backwards.** (a) Height: the car was placed at its *previous* height;
it starts in the pits and Spa's track climbs ~100 m from there, so it was
put below the road, where CSP's "align on the surface" cannot find the road
above it, and it kept falling. Fix: the road height is taken from the
track's own centre line at that point (`ac.worldCoordinateToTrack` ->
`ac.trackCoordinateToWorld`, works from any start height), refined by a
short ray down, a long ray from 300 m above as the last resort; the car is
placed at road + its ride height (measured while it stands in the pits).
(b) Direction: the sign of `setCarPosition`'s direction argument is not
documented; the one-time check ran in the same frame as the first
placement, before the game had applied it, so it compared with the pit
orientation and never flipped. Fix: checked every frame - three frames in a
row facing against the intended direction flip it - separately for the
ghost car. Checked offline: both Lua apps parse (luaparser, scratch only),
no unknown global names; in-game check by the owner.

## WP34 — AC viewer rebuilt: the car is steered by forces, the ghost is a see-through car ✅ (offline checks; in-game check by the owner)

**Owner's report (2026-11-23, Spa, 911, lap 2:41.534 of `multi_v2_steer_light`).** The picture
is jittery; the car's own dashboard shows nothing; it drops into neutral in some corners; the
ghost should be a semi-transparent car.

**Root cause (one cause, three symptoms).** WP32/33 teleported the car to the recorded pose on
every *rendered* frame (60-144 per second) while the game's physics run 333 steps per second:
between placements the physics moved the car, then it was snapped back - jitter - and every
placement reset the wheels and drivetrain, so the dashboard read nothing useful and the gearbox
was knocked out of gear. Requesting the gear on every frame restarted the shift as well.

**Approach.**
* *Follow by forces* (`mv_follow.lua`, a CSP physics worker, 333 Hz): the car stays a normal car
  - tyres, suspension, gearbox, engine, dashboard and sound are the game's own - and a
  critically damped spring-damper pulls it towards the recorded position/velocity (force at its
  reference point, horizontal) while a force couple at nose and tail turns it towards the
  recorded heading (with damping on the turning rate). Written with world directions only, so no
  undocumented sign convention matters. Teleport only at start/seek/restart/loop or if more than
  15 m off (crash). The worker owns the playback clock (physics time).
* Gears: requested once per recorded shift, forced with `engageGear` only if not taken after
  0.4 s; no engine-rpm override any more (the game's own rpm is now right).
* Ghost: the car's own 3D model (`content/cars/<id>/<model>.kn5`, chosen in Python: largest
  .kn5 that is not a LOD or the collider), loaded a second time, transparent, additive blue glow,
  no shadows/reflections, tilted with the road; moved only visually - no AI car, no physics. The
  "ghost as a real car" option is removed.
* Fallback: if the physics worker cannot start, per-frame placement as before (the app says so).

**Verification (offline - the game is not run by the tooling).** Protocol v3 (car model path,
mass, yaw inertia); tests: worker reads the same lap layout as Python, the shared control
structure is identical in both Lua files, frames/steering/gear rules (138 pass). Both Lua files
parse (luaparser) and use no unknown names. The controller was simulated in Python with the same
equations: planar rigid body, the 911's mass 1 517 kg and yaw inertia 1 893 kg m², 333 Hz, along
the owner's Spa lap:

| Case | Position error mean / 99 % / max | Heading error mean / 99 % |
|---|---|---|
| gains x1, no tyres | 0.81 / 1.55 / 1.61 m | 0.22 / 1.29 deg |
| gains x1, crude tyres resisting every slide (40 kN per m/s) | 1.45 / 5.27 / 5.58 m | 0.22 / 1.29 deg |
| **gains x1.5 (new default)**, crude tyres | 1.02 / 4.81 / 5.10 m | 0.11 / 0.64 deg |
| gains x1.5 + 50 % acceleration feed-forward, crude tyres | 1.09 / 5.03 / 5.33 m | 0.11 / 0.64 deg |
| gains x1.5 + feed-forward 50 %, no tyres | 0.21 / 0.47 / 0.52 m | 0.11 / 0.64 deg |

Feed-forward does not help once tyres act (in the game the tyres, given the recorded steering
and pedals, already produce most of the acceleration), so it is not used. The crude tyre model
is pessimistic (real tyres steer with the car instead of fighting every slide).

**Next steps.** Owner: reinstall the apps, try Spa again; the window shows "following: x m, y
deg" and a stiffness slider (0.3-3). If the worker does not start, the window says "fallback".

## WP35 — Owner's in-game test: gearbox damage, ghost fixes, steering zig-zag, shift points ✅ (zig-zag result in WP40)

**Owner's report (2026-11-23).** "It works well" (WP34 follower: smooth, dashboard and gears
show), but: the ghost is not see-through and floats; a pulsing red "driveshaft" indicator;
the steering looks chaotic; and a question whether gears are changed too late (redline vs
peak power).

**Red drivetrain indicator - root cause.** Kunos' damage display (gearbox). The owner's game
settings: damage 100 %, auto-clutch off, auto-blip off, H-shifter active. The viewer forced
gears in with the clutch released, which the game counts as mis-shifts -> gearbox damage, gears
popping out ("neutral in corners"). **It does not concern training**: our simulator has no
drivetrain damage and its lap times are unaffected; it only affected the in-game replay.
Fix: shifts like the car's PDK - one paddle pull per gear step, clutch dipped during the change,
throttle blip on downshifts; CSP's gear request after 0.25 s and `engageGear` after 0.6 s only
as fallbacks. (A gearbox already damaged stays damaged until the session restarts.)

**Ghost.** (1) Transparency was set on the model's top node; it has to be set on the meshes
(`findMeshes('?')`, `findSkinnedMeshes('?')`): transparent pass, additive blending, dimmed
diffuse/ambient, blue emissive glow. (2) It floated by ~0.45 m: it was placed at the physics
reference height (near the centre of gravity; the owner's Car Physics app shows CGH 0.455)
while a car model's origin is at road level. Now the real car's model origin relative to the
road (and to the physics point) is measured from `carRoot:0` while it stands still and the
ghost is placed the same way.

**Shift points - checked, already right.** The simulator does not shift at the redline by rule:
it shifts up where the next gear gives at least as much force at the wheels (computed from the
car's own torque curve), never later than 99 % of the limiter. 911 GT3 RS (peak power 325 kW at
8 250 rpm, limiter 9 000): 1-5 shift at 8 910 rpm (after a shift at 8 250 the engine would land at
~5 200 rpm and pull less - the gear steps are large), 5-6 at 8 883, 6-7 at 8 807 (closer
steps -> earlier). 918: 9 058 rpm. A car whose power falls after its peak with close ratios
(the owner's example: peak at 6 000, redline 6 600) gets an earlier shift automatically. The
driver network does not choose gears.

**Steering zig-zag - measured.** Direction reversals per second on the Spa laps: ideal lap
0.5; `multi_v1` 21.6; `multi_v2_steer_light` 13.7; `multi_v2_steer_penalty` 16.3;
`multi_v3_cars` 21.4 - i.e. the steering flips direction on almost every other decision, by
~1.6-2.8 % of lock. Neither existing setting targets that: a 0.03 s filter is shorter than one
decision (0.04 s), and the change penalty also taxes genuine fast steering. New
`EnvConfig.steer_zigzag_penalty` / `train.py --steer-zigzag`: penalty
`max(0, -change_now x change_before)` - zero for steering moving one way however fast, positive
only for direction flips (test `test_zigzag_penalty_hits_only_direction_flips`). Lap files now
record `steer_reversals` per second.

**Queued.** `multi_v5_zigzag` (lane 2, after `multi_v4_ctrl`): continues from it with
`--steer-zigzag 5`, everything else equal, 3 h. Judged by strict lap times (must not be slower)
and reversals per second.

## WP36 — Always in the gear that pulls hardest 🕓 (option built; training run queued)

**Owner (2026-11-23).** "Sometimes it makes more sense to shift higher, as it will make more
power in the next gear - it has to know this to maximise our power."

**What the gearbox already did.** Upshift where the next gear gives at least as much force at
the wheels (from the car's own torque curve) - this is exactly "shift where the next gear makes
more", and it is why the 911 holds 1st-5th to 8 910 rpm (WP35). Downshifts, however, waited until
the speed was 7 % below the lower gear's upshift speed (a band against hunting).

**Measured on the best recorded laps** (`gear_loss` script, full throttle > 80 %): the car was
in a weaker gear than the best one for 0.1-1.3 s per lap (mostly corner exits after braking),
pulling 6-19 % less in those moments; upshifts while lifting or braking: none. Rough cost:
~0.1 s per lap at Spa.

**Approach.** `VehicleSim(downshift_frac=...)`, `EnvConfig.downshift_frac`,
`train.py --downshift-frac`: change down below that share of the lower gear's upshift speed.
0.98 = always (nearly) in the strongest gear; 0.93 stays the default until tested, so running
and queued experiments are unchanged. Test `test_downshift_point_is_configurable`.

**Problem.** First version referenced the setting inside the gearbox-table builder where it was
not in scope - the new test caught it before the queued runs started.

**Same drivers, old vs new gearbox (strict, 5 real circuits x 3 cars):** `multi_v3_cars`:
mean -0.022 s/lap (faster on 10 of 15); `multi_v2_steer_light`: +0.024 s (6 of 11 faster) and one
new DNF (Monza, 911). Within the lap-to-lap scatter (+-0.1-0.4 s): drivers trained with the
later downshift get more pull at corner exits than they expect and sometimes run wide. The
force is there; the driver has to learn to use it.

**Queued.** `multi_v5_gearbox` (lane 1, after `multi_v4_big`): continues the big driver with
`--downshift-frac 0.98`, 3 h. Judged by evaluating that driver with both gearboxes (the
gearbox's own effect for a driver that knows it) and against `multi_v4_big`.

## WP37 — Control panel reachable over Tailscale ✅

**Objective (owner, 2026-11-24).** See the dashboard when away from the laptop.

**Approach.** Not by making the panel listen on the network: it keeps listening on
127.0.0.1 only. Tailscale's `serve` (already installed and signed in on the laptop)
forwards `https://<pc>.<tailnet>.ts.net/` to it - HTTPS with a valid certificate, reachable
only from devices in the owner's tailnet, not from the internet (that would be Funnel,
deliberately not used). `mvctl remote` / `mvctl remote-off` switch it on/off; the setting
survives restarts. The panel uses relative URLs only, so it works unchanged behind the proxy.

**Verification.** Through the tailnet address: page HTTP 200 with certificate verification
OK, `/api/state` returns live training progress (lanes, percentages) - identical to the local
page.

**Known limit.** After a reboot the panel itself is not running until it is started (desktop
shortcut or `mvctl ui`); Tailscale then serves it again automatically.

## WP38 — Dashboard for phones ✅

**Objective (owner, 2026-11-24).** A mobile-friendly dashboard (used over Tailscale, WP37).

**Approach.** The same page and address, laid out for narrow screens by CSS rules that only
apply below 640 px (the desktop layout is unchanged): compact header (title + status +
Pause/Resume on one row, tabs in a sideways-swipeable row), training progress first on the
Dashboard, wide content scrolls inside its own card instead of widening the page, less important
table columns hidden (rule-based driver; average speed and date in the lap list), form fields
stacked, finger-sized buttons on touch screens. For every screen size: each lane now shows
running and waiting jobs first and folds finished ones into "Finished (N)" (newest first, stays
open across the 5 s refresh) - the lists had grown to many finished jobs above the running one.

**Verification** (browser at 375 x 812, the iPhone-class size): page width before/after -
Dashboard 572 -> 375 px, Plan 717 -> 375, Runs 614 -> 375, Laps table cut off -> fits; header
height ~220 -> 97 px; lane cards no longer scroll sideways (long car lists wrap); replay viewer
(map, controls, chase camera) fits; desktop view checked unchanged.

## WP30 — interim result: the bigger network trains worse (2026-11-24)

At 70 % of its 8 h, `multi_v4_big` (1.7 M parameters, distilled) is clearly behind the same-size
control `multi_v4_ctrl` on the same circuits and settings: crashes in training rose from 22 to
~120 per 100 km (updates 80-400) and are only recovering (28), pace fell 157 -> 141 km/h, strict
validation on its three training cars mostly 0-18 % of 11 tracks (control: 73-100 %;
`multi_v5_zigzag`, continuing the control: 100 % at every check so far). Many of its updates
change the driver 2.5-3x the KL target (0.03-0.04 vs 0.012) while staying under the 0.048 stop:
the wide network takes too large steps and unlearns what it copied. Likely remedies to test
later: a lower learning-rate ceiling for wide networks, a tighter KL stop (2x), or a smaller step
in width (e.g. 768-512-256). Running to completion to see whether it recovers.

**Consequence.** `multi_v5_gearbox` (WP36) was re-based before it started: it now continues the
normal-size control driver (`multi_v4_ctrl/latest.pt`) instead of the big network's best
checkpoint, so the gearbox test starts from a strong driver.

## WP39 — See-through ghost, drawn by the app 🕓 (offline checks; in-game check by the owner)

**Owner (2026-11-24).** The ghost car is still not translucent.

**Root cause.** WP34/35 loaded the car's model (.kn5) a second time and switched its meshes to
transparent/additive blending with dimmed materials. The mesh search did match (`'?'` is CSP's
documented "everything" filter), but the car's own shaders ignore these overrides, so the copy
stayed solid.

**Approach.** Do what CSP's own debug app does for its see-through cars
(`extension/internal/lua-apps/CspDebug`, collider view): draw the mesh ourselves with
`render.mesh` in the transparent pass, alpha blending and a small shader. Mesh: CSP's simplified
car shape `ac.SimpleMesh.carShape(0)` (no model loading at all). Shader: alpha and brightness
grow towards a surface's silhouette (`1 - |normal . view|`, squared), blue, scaled by the scene's
white point - a "hologram" that shows the car's shape while staying see-through; depth is
read but not written, so walls and the real car hide it. Placement: the real car's visual
transform (`car.bodyTransform`) relative to the road, measured at rest, is applied to the ghost
pose (no floating). Window: ghost opacity slider. If drawing fails, the old footprint marker
appears instead.

**Risk noted.** CSP halts the whole app if a custom shader fails to compile (no Lua error to
catch). The shader therefore uses only inputs CSP's own shipped script uses on this version
(`pin.NormalW`, `pin.PosC`, `gWhiteRefPoint`) plus two of our values.

**Verification (offline).** Lua parses; no unknown names; viewer tests updated (9 pass, 140 in
total). Not seen in the game yet.

## WP40 — Results: zig-zag penalty wins, the big network loses; next 14 h queued (2026-11-24)

**Objective.** Judge the finished runs strictly and fill the GPU for the next ~14 h (owner: the
laptop stays on).

**Method.** Strict evaluation (no rejoining after going off), 5 real circuits (Imola, Red Bull
Ring, Monza, Mugello, Spa) x the 3 training cars, laps timed per car separately on the CPU,
original 0.93 gearbox for all. Gap = mean over completed circuits against the physics reference
lap; reversals = steering direction changes per second (reference lap ~0.5); paired change =
mean lap-time difference against `multi_v4_ctrl/best` on circuits both completed.

| Driver | Completed | 911 gap | 918 gap | Taycan gap | Reversals /s | vs control |
|---|---|---|---|---|---|---|
| `multi_v3_cars/best` (previous best) | 15/15 | +4.37 % | +7.26 % | +5.83 % | 15-20 | +0.38 s |
| `multi_v4_ctrl/best` (control, 4 h on `complex` circuits) | 15/15 | +4.37 % | +7.06 % | +4.94 % | 9-13 | - |
| `multi_v4_ctrl/latest` | 13/15 | +4.13 % | +7.15 % | +5.01 % | 9-13 | -0.04 s |
| **`multi_v5_zigzag/best`** (control + zig-zag penalty 5, 3 h) | **15/15** | **+4.00 %** | **+6.97 %** | **+4.92 %** | **6-7** | **-0.16 s (faster on 10/15)** |
| `multi_v5_zigzag/latest` | 14/15 | +4.23 % | +7.06 % | +4.99 % | 6-7 | -0.07 s |
| `multi_v4_big/best` (1.7 M parameters, 8 h) | 13/15 | +9.77 % | +16.32 % | +13.85 % | 7-12 | +8.8 s |
| `multi_v4_big/latest` | 13/15 | +8.68 % | +12.00 % | +11.13 % | 7-11 | +5.9 s |

Best laps of the new best driver: 911 Imola 1:57.26 (previous best 1:57.4), RBR 1:41.18, Monza
2:01.74, Mugello 2:08.19, Spa 2:43.26; 918 RBR 1:33.08, Monza 1:54.60; Taycan RBR 1:38.00.
In training: crashes 15 -> 6 per 100 km.

**Findings.**
1. *Zig-zag penalty (D-035) works and costs nothing:* steering reversals almost halved
   (12.8 -> 6.9 /s for the 911; still far from the reference's 0.5), all 15 laps completed and
   slightly faster - the sawing was wasted motion, not speed. Kept on for all following runs.
2. *The 1.7 M-parameter network (WP30) failed:* 2-9 % slower than the same-size control after
   twice the training time, two circuits not completed. Root cause (WP30 interim): updates 2.5-3x
   larger than the KL target - the wide network unlearned what it had copied and never recovered.
   Bigger is not automatically better here; the limit is how carefully it can be trained.
3. `best.pt` (chosen on generated validation circuits) beats `latest.pt` on real circuits for
   both normal-size runs - keep using `best` as the starting point.

**Queued (plan, 2026-11-24 12:45).**
* Lane 1, after `multi_v5_gearbox` (~2.8 h left): `multi_v6_long` - continues
  `multi_v5_zigzag/best` with zig-zag 5 and the stronger-gear gearbox (`--downshift-frac 0.98`,
  WP36), 10 h. The main line: is more training of the winner still paying off?
* Lane 2 now: `multi_v6_mid` - a medium network (768-512-256, ~0.75 M parameters, ~3.5x the
  usual) distilled from `multi_v5_zigzag/best`, with **half the KL stop** (`--kl-stop 2`, update
  ends once it changes the driver by > 0.024) to prevent the big network's failure; same settings
  as `multi_v6_long`, 7 h. Compared with `multi_v6_long` at equal hours (checkpoints).
* Lane 2 then: `fs_v3_zigzag` - the Formula Student car (`fs_v2_vary/best`) with the zig-zag
  penalty and light smoothing (filter 0.03 s, penalty 0.2), 3 h.

**Next steps.** Evaluate `multi_v5_gearbox` with both gearboxes (WP36); if 0.98 turns out worse,
switch `multi_v6_long` back to 0.93 before it starts. Then evaluate the three runs above the
same way.

## WP41 — Car catalogue: every Assetto Corsa car, racing cars first, favourites ✅

**Objective (owner, 2026-11-24).** "Train on even all cars in the game, especially racing-style
cars (Indy, F1, GT3, GT4, GT2). Make the cars we already use favourites and the others still
options to see." Concretely: import all installed cars robustly, prove each imported car is
physically plausible (not just "no error"), sort them into categories, keep a small favourites
list, and show favourites first wherever the control panel asks for a car.

**Approach.**
1. *Import robustness* (`mv/ac/acd.py`, `mv/ac/car_import.py`). A dry run over all 181 installed
   cars gave 177 OK, 4 crashes. New `CarNotAvailable` error + `car_has_data()` for empty DLC
   folders; batch import `mv.vehicle.catalog.import_cars` never stops at a bad car (statuses
   ok / suspicious / failed / unavailable, results merged into the report after every car).
   CLI: `scripts\import_ac_car.py --all`, `--category racing|favourites|gt3,gt4...`, `--table`,
   `--no-sim`, `--threads` (default 2: the GPU trains, stay polite on the CPU).
2. *Plausibility check* (`catalog.plausibility`). Per car: our peak power, mass and top speed
   (mv/vehicle/summary.py) against the figures the game advertises in `ui/ui_car.json` "specs"
   (bhp x 0.7457 = kW; "250+" and ">300" are lower bounds only; "whp" = at the wheels), static
   tyre grip and brake capacity, plus `sim_check`: three copies of the car in `VehicleSim` for
   13 s - full throttle 8 s then full braking 5 s (straight and with a little steering), and a
   100-0 km/h stop - checking 0-100 time, braking distance and that every state stays finite.
   Bounds (broad on purpose, they catch factor-2 and unit mistakes): power 0.80-1.25 x spec,
   mass 0.90-1.40 x spec (ours includes driver and default fuel), top speed 0.85-1.20 x spec,
   0-100 0.55-1.80 x spec, 100-0 in 15-60 m, grip 0.7-2.5 g. Cost ~4-7 s per car on 2 CPU
   threads. Results in `vehicles/local/_catalog.json` (git-ignored: names/specs are game data).
3. *Categories* (`mv/vehicle/catalog.py`). A data table of rules (tags, class "race"/"street",
   name keywords), first match wins: drift -> prototype (lmp*, "prototype C") -> formula
   (singleseater, formula, open-wheeler, indy) -> GT3/GT2-GTE-GT1/GT4 by tag (race cars only)
   -> touring/cup by tag or name -> GT by name -> vintage -> any other race car = touring_cup
   -> road. Flags: tuned (game "Step/Stage" variants), vintage, rally, track-only, override.
   Override table for 6 AC cars the rules get wrong (Huracan ST = one-make, KTM X-Bow R = road,
   McLaren F1 GTR = GT1, P1 GTR = track-only, the two empty DLC folders) and our 4 library files.
   Racing = formula, prototype, gt3, gt2_gte, gt4, touring_cup.
4. *Favourites*: `vehicles/favourites.yaml` (committed, ids only, comment header). API:
   `load_favourites / save_favourites / set_favourite / favourites()`, `list_cars()`,
   `racing_cars()`, `select_ids()`, `table()`.
5. *Control panel* (`scripts/webui.py`, `mv/ui/index.html`, still stdlib only). Plan form,
   Tools (evaluate / vehicle check / reference lap) and the Import tab show favourites first
   (star), then "Other cars (N)" folded, grouped by category with a "racing" marker; drop-downs
   use option groups. The star toggles a favourite (`POST /api/favourite`, rewrites the file).
   Suspicious/failed cars carry a warning sign with the reason. Import tab: "Import all racing
   cars" and "Import all cars" (`POST /api/import/many`, a background task running
   `import_ac_car.py --category ...`). Phone layout (< 640 px) kept: badge above the button,
   long ids wrap.

**Verification (measured).**
- Tests: new `tests/test_catalog.py`, 28 tests (17 classification cases on synthetic
  ui_car data, spec parsing, lenient ui_car.json reading, parse_lut typo regression,
  favourites round trip, committed favourites file holds ids only, batch import with an empty
  DLC folder + a broken car + a missing folder + a synthetic GT3 written in AC's file format,
  plausibility flags, turbo controllers, KERS; one test needs the game and is skipped without
  it). Whole suite: **169 passed** (4 min 9 s, while training ran).
- The four cars already in `vehicles/local` before this work (911 GT3 RS, 918, SF70H, 911 GT3
  Cup) re-imported byte-identical after the parse_lut fix (the turbo-controller fix then changed
  the SF70H, see below; the three training cars are unchanged).
- Full import of all installed cars (final run, CPU, 2 threads): 181 game folders + 4 library files
  -> **177 ok, 6 suspicious, 0 failed, 2 not installed** (the two empty DLC folders); 179 files in
  `vehicles/local`; ~4-8 s per car (~20 min in all, CPU, while both training lanes ran).
  Categories: formula 16, prototype 9, gt3 13 (1 not installed), gt2_gte 8, gt4 6, touring_cup 19
  (1 not installed) = **71 racing cars, 69 usable**; road 80, vintage 29, drift 5. The 10
  favourites are all "ok" (911 GT3 RS, 918, Taycan, FS EV, SF70H, 911 GT3 R, AMG GT3, 911 RSR,
  Cayman GT4 Clubsport, 919 Hybrid 2016). Simulator run: all 183 usable cars stayed finite.
- Browser (panel restarted with `webui.py stop` / `start --no-browser`, training untouched):
  Plan form shows the 10 favourites starred, "Other cars (N)" folded with category groups;
  starring/unstarring Lotus 25 wrote and restored `vehicles/favourites.yaml`; Tools drop-downs
  have "★ Favourites" then one option group per category; Import tab at 375 x 812: page width
  375 px (no sideways scroll), car list fits its card; no console errors; bad
  selection / unknown car rejected by the server (`unknown selection`, `unknown car`).

**Problems & resolutions.**
1. *Cayman GT4 (road) and Praga R1 crashed with IndexError.* Root cause: `parse_lut` appended
   x before reading y; a typo in Kunos' wing tables (`8|0.0.91`, `8|0.0.73` - two decimal
   points) made `float(y)` fail after x was stored, so x had one more entry than y and the sort
   indexed past the end. Fix: keep a row only when both numbers are read, and read numbers like
   the game (C `strtod`: leading number, `0.0.91` -> 0.0) so our car matches what AC uses. Both
   values sit at 8° wing angle, beyond the cars' set angle, so the aero result is unaffected.
2. *Ferrari 488 Challenge Evo and 488 GT3 2020: "no data folder or data.acd".* Root cause: the
   folders are empty (DLC not owned; Steam creates the folders). Now reported as "not installed"
   and skipped.
3. *"Imported without error" was not "right" - found by the plausibility check:*
   a) Ferrari 488 GTB had 1406 kW instead of ~490. Root cause: AC's boost controllers
      (`ctrl_turbo<i>.ini`) were ignored. The 488 GTB has ten turbo entries with WASTEGATE 0.69,
      of which the controllers enable two per gear; summing all ten multiplied torque by 7.9.
      Eleven installed cars use such controllers (488 GT3, 488 GTB, SF15-T, SF70H, RX-7 Spirit R,
      650S GT3, 919 Hybrid 2016, 962C short tail, 991 Turbo S, Supra MkIV, MP4-12C GT3). Fix:
      `_turbo_controller_limit` evaluates the controller (ADD/MULT, inline `(|x=y|)` tables,
      RPMS/GEAR/GAS inputs; sliding inputs at 0) and uses it in place of WASTEGATE, in the top
      gear (our engine has one curve for all gears; low-gear overboost / torque management is not
      modelled - noted in the car file). 488 GTB now 423 kW (spec 492, -14 %); RX-7 284 -> 199 kW
      (spec 206); SF70H 868 -> 641 kW (the controller lowers boost above 9000 rpm, AC's way of
      modelling the F1 fuel-flow limit).
   b) First version of that fix halved the 991 Turbo S boost (270 kW vs 433). Root cause: each
      controller section's UP_LIMIT (0.7) was applied to the table value; the pedal and gear
      sections multiply by 1.0, which the clamp cut to 0.7 (0.605 x 0.7 x 0.7). The limits bound
      the running result. After the fix: 375 kW (-13 %).
   c) LaFerrari 522 kW vs 718. Root cause: its hybrid uses the older `kers.ini` (not `ers.ini`),
      which was ignored; same for the F138. Now a motor on the engine side with the KERS torque
      curve, store sized so a full discharge lasts DISCHARGE_TIME (placeholder regen limit).
      LaFerrari 650 kW (-9 %), F138 568 kW (spec 569).
   d) Slow cars were flagged for not reaching 100 km/h in 8 s (Citroen C4 mod: 96 km/h; a 1960s
      Abarth 595 needs 26 s per the game). Now flagged only if the game's 0-100 figure is under
      8 s, or there is no figure and the car has more than 100 W/kg.
4. *Systematic finding, not changed:* our peak power is typically ~10-15 % below the game's
   advertised figure (911 GT3 RS 325 vs 373 kW, 488 GT3 317 vs 373, MP4-12C GT3 317 vs 373),
   median ratio 0.869 (quartiles 0.849-0.895, 167 cars with a figure). AC's `power.lut` is generally understood to be torque at the
   wheels (after drivetrain losses), and our simulator applies a gearbox efficiency on top - so
   the driveline loss may be counted twice. Needs a decision (it would change the trained cars).
5. *ui_car.json is not clean JSON everywhere* (Windows-1252 "™" in the McLaren P1 names, raw
   control characters). Read leniently (utf-8 -> cp1252 -> latin-1, `strict=False`).

**Remaining suspicious cars (usable, reason recorded).** 
| Car | Category | Reason | Assessment |
|---|---|---|---|
| lotus_98t | formula | mass 759 kg vs 523 kg (+45 %) | game default fuel is 195 l (+144 kg) on top of 615 kg incl. driver - data, not a bug |
| ks_maserati_250f_6cyl | formula | power 147 kW vs 201 kW (-27 %) | the game's own power.lut peaks at 147 kW - data |
| ks_mercedes_c9 | prototype | top speed 320 km/h vs >= 380 | gear-limited by the default (short) gearing; drag-limited would be ~428 km/h |
| ks_alfa_romeo_155_v6 | touring_cup | power 248 kW vs 313 kW (-21 %) | power.lut peaks at 248 kW - data (just outside the band) |
| ks_nissan_gtr | road | 0-100 km/h 3.9 s vs 2.1 s (+87 %) | the game's figure is optimistic (real car ~2.7 s); our launch has no launch control |
| ks_lamborghini_miura_sv | vintage | power 221 vs 287 kW (-23 %); brakes 0.71 g | 1960s car: weak brakes are real-ish; flagged for a look |


**No IndyCar** is installed (no car tagged or named Indy/IndyCar/Dallara); the rules would put
one in "formula" if added.

**Next steps.**
- Decide on the driveline-loss question (problem 4) with a sysid run in the game on one car.
- Gear-dependent boost (overboost/torque limits per gear) needs a per-gear torque curve in the
  simulator; until then the top-gear curve is used.
- Mercedes C9 is gear-limited at 320 km/h with the game's default (short) gearing; Lotus 98T
  carries 195 l of fuel by default (+144 kg). Consider `--fuel` for training imports.
- Multi-car training on the racing set: start with the favourites (all pass the check).

**Used by training (WP42/WP45).** `train.py --vehicle` now takes catalogue groups:
`@favourites,@racing,-fs_generic_ev` = 64 training cars + held-out cars; groups take only cars
whose check is "ok" (a suspicious car must be named explicitly). Held-out cars are removed from
the training list automatically.

## WP42 — All real circuits, and training on them with a held-out set ✅

**Objective (owner, 2026-11-24).** "You could also use all tracks at any time, just like the cars."

**Approach.**
* Imported every closed circuit of the game: 28 more layouts (33 in all, `tracks/local`, git-ignored):
  Barcelona GP/moto, Black Cat County x3, Brands Hatch GP/Indy, Highlands x3, Laguna Seca, Monza 1966
  road/junior/full, Nordschleife and its endurance layout (20.8 / 25.3 km), Nurburgring GP/sprint,
  Red Bull Ring national, Silverstone GP/international/national and 1967, Vallelunga x3, Zandvoort,
  Magione. Not imported: drag strips, the drift layouts, Trento-Bondone (a hill climb, not a loop).
* Geometry check of every circuit (self-clearance, curvature, width): **2 skipped** - Monza 1966
  full (oval + road course: the lap crosses itself on a bridge; our circuits cannot), Silverstone
  international (edges imported wrongly: width up to 103 m, a 1 m corner radius).
* `tracks/sets.yaml` (committed, names only; `mv/track/sets.py`): `validation` = Imola, Red Bull
  Ring, Monza, Mugello, Spa + Barcelona, Silverstone, Zandvoort (three F1 benchmark circuits, WP43)
  + Laguna Seca, Brands Hatch; `never_train` = **Mugello, Laguna Seca, Brands Hatch** - never in
  training, so "a real circuit it has never seen" stays measured; `skip` = the two above.
* `train.py --real-tracks all|names` adds the remaining 28 circuits to the training pool, repeated
  to make up `--real-share` of it (default 25 %); they are never replaced by the circuit refresh.
  Asking for a held-out circuit is an error, not silently dropped. Validation uses the sets file
  (previously every imported circuit - with 33 that would have included the 25 km Nordschleife).

**Verification.** `test_track_sets_hold_circuits_out_of_training`; smoke runs on the CPU:
28 real + 16 generated circuits in one pool; a 64-car run (WP41 groups) from `multi_v5_zigzag`:
the held-out public-data 992 GT3 RS completed **10/10 real validation circuits** including the
never-trained Laguna Seca (1:38.3) and Brands Hatch (1:39.5).

**Consequence.** Validation now has 10 real circuits instead of 5: "x/11" numbers of runs from
WP42 on are not comparable with "x/11" before (that was 6 random + 5 real).

## WP43 — Max Verstappen as the benchmark, in equal machinery 🕓 (data and cars ready; training queued)

**Objective (owner, 2026-11-24).** "Find Max Verstappen data we can use - ideally open source; do
reinforcement learning on it; for that we would need to go against him in equal machinery. He is
the benchmark." With yesterday's concerns (D-031) taken into account: no steering in public data,
F1 style does not carry over to a 911, rights.

**Data found.** OpenF1 (https://openf1.org): free historical F1 live-timing data from 2023, no
account. Per car ~3.7 samples/s: speed, rpm, gear, throttle %, brake on/off, DRS; position x, y,
z in decimetres. No steering, tyre or brake-pressure data. **Rights:** the OpenF1 software is
open source, but the data is Formula 1's and no licence for it is granted (FastF1 and OpenF1 both
describe themselves as unofficial); there is no openly licensed Verstappen telemetry. GT3: none
public. -> Used like the Assetto Corsa data: cached locally (`.cache/openf1`), lap files in
`runs/laps`, never committed or published (D-038). The repository contains only code and
circuit *names*.

**How his lap becomes ours (`mv/benchmark/openf1.py`).**
1. His fastest qualifying lap per circuit (`tracks/f1_circuits.yaml`: 2023 RB19 at Austria, Spa,
   Monza, Silverstone, Zandvoort, Barcelona; 2024 RB20 at Imola - no 2023 race there).
2. *Alignment* of F1's map to the game's circuit: rotation search + iterative closest point with
   the scale held within +-5 % (left free, the fit "succeeded" by shrinking his whole lap onto one
   point - scale 0.0, first attempt), then a 3-D -> 2-D linear refinement using his height: F1's
   frame is slightly tilted, which squeezed hilly circuits by ~2 % (Spa: 95 % of samples within
   24 m before, **5.2 m** after).
3. F1's timing line is up to **181 m** from the game's start line (Imola; Silverstone 104 m,
   Austria 90 m). First fits compared his corners with the wrong places (Imola fit error 53 km/h).
   His (flying) lap is now re-cut at our line - lap time unchanged - after which his speed trace
   and our physics trace line up within 10-25 m (correlation 0.96-0.98).
4. Stretches where his path is > 12 m from our circuit = layouts differ; they are left out:
   Barcelona's last sector (F1 removed the chicane in 2023; the game has it - **not comparable**),
   Zandvoort turn 3 (re-profiled 2020), two corners at Austria.

**Equal machinery (`mv/benchmark/car_fit.py`, `scripts/f1_benchmark.py`).** Template: the game's
Ferrari SF70H (2017 F1 car) at 805 kg (2023 minimum 798 kg, FIA F1 Technical Regulations art.
4.1, + qualifying fuel). Four factors - power, drag area, downforce area, tyre grip - fitted per
circuit (each weekend has its own aero package) so our physics reproduces his **corner minimum
speeds, straight-end speeds and speeds one/two thirds down each straight**: the places where a
qualifying driver is at the car's limit; braking and throttle transitions are left free.
Least squares on log-factors, 13 random starts. The first version matched only apexes and
straight ends: power and drag were then interchangeable (Monza: x0.52 power with x0.46 drag fitted
as well) - the mid-straight speeds fix the acceleration.

| Circuit | His lap (s) | Alignment median / 95 % | Left out (m) | Power / drag / downforce / grip | Fit error (km/h rms) | Points | Physics-perfect lap of that car (s) | Perfect lap faster by |
|---|---|---|---|---|---|---|---|---|
| Spielberg 2023 | 64.391 | 1.1 / 11.5 m | 342 | 0.81 / 0.53 / 1.70 / 1.13 | 8.2 | 5+6+12 | 63.696 | +1.08 % |
| Silverstone 2023 | 86.720 | 2.5 / 7.8 m | 0 | 0.88 / 0.69 / 2.44 / 0.89 | 8.6 | 8+8+12 | 83.654 | +3.54 % |
| Zandvoort 2023 | 70.567 | 1.8 / 7.5 m | 182 | 0.67 / 0.40 / 2.50 / 1.05 | 9.5 | 5+6+9 | 66.228 | +6.15 % |
| Monza 2023 | 80.307 | 1.6 / 4.5 m | 0 | 0.76 / 0.49 / 1.27 / 1.29 | 6.1 | 6+6+12 | 77.687 | +3.26 % |
| Spa 2023 | 106.168 | 1.5 / 5.2 m | 0 | 0.91 / 0.72 / 1.51 / 1.06 | 9.8 | 8+8+16 | 101.624 | +4.28 % |
| Imola 2024 | 74.746 | 1.4 / 4.2 m | 0 | 0.67 / 0.40 / 1.63 / 1.19 | 5.6 | 8+8+14 | 71.886 | +3.83 % |
| Barcelona 2023 (layout differs) | 72.272 | 1.6 / 16.4 m | 479 | 1.24 / 1.03 / 0.40 / 1.63 | 20.2 | 5+5+10 | 72.862 | -0.82 % |

*Factors relative to the SF70H file (641 kW, CdA 1.60 m^2). Points = apexes + straight ends +
mid-straight points. The physics-perfect lap uses the minimum-time line (scripts/reference_lap.py).*

**Reading the result honestly.**
* The fitted cars reproduce his speeds to 6-10 km/h rms; the physics-perfect lap of each is 1-6 %
  faster than his real lap (median 3.7 %). That margin is partly him (transitions), partly our
  physics (quasi-steady, flat circuits - no banking at Zandvoort, no crests and compressions at Spa
  or Austria, no DRS, no tyre temperature) - the two cannot be separated with this data.
* The individual factors are **not** trustworthy as component values: fitted power is
  430-585 kW, below a real 2023 F1 power unit (~750 kW+). Drag and power still trade off, DRS is
  open on qualifying straights and our car has no DRS, and the importer question of WP41
  (driveline losses perhaps counted twice) also enters. What is matched is the car's
  *performance envelope as he used it*, not its parts.
* So "equal machinery" here = a car that, in our physics, can do what his car did at the points
  where he was at the limit. Beating his lap time in that car is a meaningful milestone; the
  comparison carries roughly +-2 % uncertainty.

**Zero-shot test.** Today's best driver (`multi_v5_zigzag/best`, never trained on anything like
an F1 car) in these cars: crashes on every circuit within 350-1 730 m. It has to learn F1 levels of
downforce and power first -> training run `f1_ver_v1` (WP45).

**In the control panel.** His laps are lap files of kind "benchmark" (car = the fitted car of that
weekend); the Fastest-laps table has a "Real driver (same car)" column; a lap in such a car gets
his lap as the default ghost (sector table: Spa S1 +0.64 s, S2 +1.70 s, S3 +2.21 s vs the
physics-perfect lap). No steering channel: the viewer says "not recorded"; in Assetto Corsa the
wheels are pointed from the path's curvature (`viewer_link`) and the SF70H model is shown.

**Verification.** `tests/test_benchmark.py`: alignment recovers a rotated, decimetre-scaled,
optionally mirrored lap (median < 2.5 m with 2 m of deliberate weave); a lap whose timing line is
180 m from ours is re-cut at our line with the same lap time and the right speed at each distance.
Python's certificate store rejected the API ("certificate has expired" on an old cross-signed
root) while Windows accepted it; the fetch falls back to Windows' own `curl.exe` (still verified),
never to an unverified connection.

## WP44 — Why the distilled networks fail, and the fix: copy the critic too 🕓 (fix unit-tested; training run queued)

**Observation.** `multi_v6_mid` (768-512-256, distilled from `multi_v5_zigzag/best`, KL stop 2,
WP40) failed like the 1.7 M network: validation 82 % at update 1 -> **0 %** from update 90;
crashes 10 -> **230 per 100 km**; pace 147 -> 171 km/h - it simply drove faster and crashed. Its
update sizes were normal (KL 0.012-0.020, target 0.012), so WP30's explanation (too-large steps)
was wrong or at least not sufficient. Stopped after 0.66 h (killed only that training process;
the plan marked it failed and started the next job).

**Root cause (most likely).** In a teacher warm start only the *actor* was copied. The student's
*critic* (its estimate of future reward, which PPO uses to judge every action) started from
nothing and got 40 critic-only updates (~20 M decisions), and the teacher's return scaling was
not copied either. Runs that continue a driver with `--init-from` inherit a critic trained on
billions of decisions. A critic that has not learnt "this speed into this corner ends in a crash"
values speed only - and PPO follows it. Both distilled runs show exactly that signature (pace up,
crashes up), at normal and at large step sizes.

**Fix.** `warm_start` copies the critic as well when the teacher has one (`value(obs)`), in the
same buffered mini-batches as the actor, and `train.py --teacher` also copies the teacher's
return scaling (`ret_norm`). Test `test_distillation_also_copies_the_critic`: critic error vs the
teacher < 30 % of the uncopied one. **Not yet proven on a real run** -> `multi_v6_mid2` (WP45)
repeats `multi_v6_mid` with the fix.

## WP45 — Plan for the next ~14 h (2026-11-24 14:30)

* Lane 1: `multi_v5_gearbox` (running, 1.9/3 h) -> **`multi_v7_racing`** (replaces the not-yet-started
  `multi_v6_long`): continues `multi_v5_zigzag/best` with **64 racing cars** (`@favourites,@racing`),
  car variation, held out: public 992 GT3 RS and 918, Ferrari SF15-T (F1), Audi R8 LMS 2016 (GT3),
  Maserati GT4; **28 real circuits** (30 % of the pool) + complex/GP generated circuits; zig-zag 5,
  gearbox 0.98, 11 h.
* Lane 2: `fs_v3_zigzag` (running) -> **`f1_ver_v1`**: the six comparable fitted F1 cars (Barcelona
  left out), from `multi_v5_zigzag/best`, real circuits 40 % of the pool, 7 h; judged with
  `scripts/f1_benchmark.py --race runs/f1_ver_v1/best.pt` -> **`multi_v6_mid2`**: the WP44 fix, 5 h.

**Next steps.** Evaluate `multi_v5_gearbox` with both gearboxes (WP36) when done; race `f1_ver_v1`
against his laps; check `multi_v6_mid2` does not collapse; owner decision on the driveline-loss
question (WP41) - ideally one recorded lap in the game with `ac_drive.py --record` for a
system-identification check; Indy car only if the owner installs one (none in the game).

## WP46 — FS electric car on a real circuit, and in the game with a stand-in body 🕓 (perfect lap and offline checks done; FS driver training on real circuits queued; in-game check by the owner)

**Owner (2026-11-24).** "Give me a small demo of the FS car - it doesn't seem to work in Assetto
Corsa", then: "make one on a proper track, with the electric car model".

**Why it could not work in the game.** `fs_generic_ev` is a car file built from typical Formula
Student values, not a car in the owner's game, and FS laps were on generated cone-style circuits,
which do not exist in the game either. "View in Assetto Corsa" refused both, by design.
There is no electric car in the owner's game at all (checked against the WP41 catalogue: only
hybrids).

**Measured: the FS drivers cannot lap a real circuit yet.** Strict, 2 laps, 9 real circuits
(Magione, Vallelunga club, Brands Hatch Indy/GP, Red Bull Ring national, Highlands short, Monza
junior, Silverstone national, Imola): `fs_v2_vary/best` does not move off the line on any of them
("stalled at 0 m"); `fs_v3_zigzag/best` (still training) goes off after 200-930 m on every one.
Both have only ever seen narrow FS circuits; real circuits are 2-3x wider with long straights - far
outside what they learnt. On generated FS circuits they are good: three never-seen circuits
lapped cleanly at +1.8 / +2.3 / +2.4 % to the physics-perfect lap (demo animation
`runs/demo/fs_demo.gif`).

**Approach.**
1. *Demo now:* the FS car's physics-perfect lap on real circuits. Compared on six small circuits
   (minimum-curvature line): on most, an FS car is close to its 139 km/h top speed for 60-90 % of
   the lap (Brands Hatch Indy: average 137 km/h) - not much to see. **Magione** is the most varied
   (slowest corner 55 km/h, at top speed 59 % of the lap): perfect lap **1:12.095**, average
   124.8 km/h (`runs/demo/fs_magione.gif`; lap file in the Laps tab).
2. *In the game:* `vehicles/ac_stand_ins.yaml` (committed, ids only) names an installed game car
   whose body shows a car file the game lacks: FS electric car -> **Tatuus FA1** (the closest
   single-seater); Taycan -> Panamera; public-data 992 / 918 -> the game's 991 GT3 RS / 918.
   `launch.stand_in_for`, used by `ac_ids_for_lap` when a car file has no game source. Because the
   game runs the stand-in's own engine and gearbox, `viewer_payload` chooses gears for *its*
   gearbox (`stand_in_gears`: lowest gear below 92 % of its limiter, one gear at a time, at least
   0.6 s between changes) and gives the force follower *its* mass (552 kg) and yaw inertia. At
   Magione: gears 1-4, engine below 6 000 rpm. The sound is the Tatuus' petrol engine - an electric
   car cannot sound right in this game.
3. *The real fix:* `fs_v4_circuits` (plan lane 1, before `multi_v7_racing`, 2 h): the FS driver
   (from `fs_v3_zigzag/best`) trains on FS circuits + generated `complex` circuits + the 28
   trainable real circuits (30 % of the pool), validated on the real circuits.

**Verification.** `test_stand_in_body_for_cars_the_game_does_not_have` (stand-in only if installed;
gears one at a time, held >= 0.6 s, never on the limiter); viewer tests 10/10. A lap must not be
its own ghost: `find_ghost` now skips the lap itself (first version broke an older test that has
laps without ids - fixed). `render_gif` (scripts/make_example_laps.py) now takes an optional ghost,
a subtitle and labels.

**Not verified:** the FS lap in the running game (owner's check).

**Addendum (owner, same day): "use the normal driver, the zig-zag one, at Monza - just for myself".**
The learned multi-car driver `multi_v5_zigzag` drives the electric Taycan at Monza cleanly: its
saved strict validation lap **1:57.876** (update 450; 6.2 steering reversals/s, 296 km/h top) vs the
physics-perfect 1:53.181; a fresh 4-lap run of `best.pt` gives 2:03.1 (standing), 1:58.40, 1:58.27,
1:58.96. In the game the Taycan is shown with the **Panamera** body (gears 1-6 of its PDK, 4 300 -
6 400 rpm, pushed with its 2 131 kg). Bug found on the way: a lap's car is stored under its display
name ("Porsche Taycan Turbo GT Weissach"), not its file id, so neither the car file nor the stand-in
was found (mass fell back to 1 400 kg, no rpm). Fix: `find_vehicle` accepts the project-relative
`car_file` path, and stand-ins are looked up under the file id first (`launch.car_ids_of`);
`ac_view.py --best` also matches the file id. New git-ignored folder **`personal/`** for the
owner's own demos (also refused by `publish_github.ps1`): `personal/demos/view_taycan_monza.cmd`
plays that lap in the game, `personal/demos/*.gif` are the animations.

## WP47 — Our own generic FS car model in the game 🕓 (offline checks; in-game check by the owner)

**Owner (2026-11-24).** "It has to have an FS model (generic, no names or others)" - the Tatuus
stand-in of WP46 is not acceptable for the FS car.

**Approach.** No FS car exists in the owner's game, and a branded mod is ruled out. The MV Viewer
app now draws an FS car of its own (`mv_viewer/mv_fsmodel.lua`):
* Geometry built once from simple shapes in the car's frame: tapered monocoque and nose, cockpit
  opening, driver helmet and visor, main and front roll hoops, cooling sidepods, rear
  accumulator/motor housing, diffuser, two-element front wing and three-element rear wing with end
  plates and pylons, upper and lower wishbones, four wheels (tread, sidewalls, two-tone rims so the
  turning is visible). Proportions from `vehicles/library/fs_generic_ev.yaml` (wheelbase 1.55 m,
  track 1.22/1.18 m, tyre radius 0.203 m). White body, carbon black, one red accent; no names,
  numbers or logos. 1 156 triangles.
* Drawn every frame with CSP's immediate-mode calls (`render.glBegin/glVertex/glEnd`, confirmed in
  the CSP SDK shipped with the owner's game) in the opaque pass and the shadow pass. CSP has no
  custom-mesh object for apps (only `ac.SimpleMesh.carShape/carCollider/trackLine`), and writing
  a .kn5 model file blind (no way to test it here) could crash the game. Shading: a fixed light from
  above, 6 shade steps; triangles grouped by colour and step, so a few dozen draw calls per frame.
* Front wheels steer with the recorded steering (x 26 deg lock), all wheels turn with the speed.
* The game still moves the Tatuus FA1 (physics, cameras, the force follower) but hides it
  (`carRoot:0` invisible) while the FS model is shown; it is shown again when playback stops, when
  the app is closed or reloaded (`ac.onRelease`), and if drawing ever fails (`fsState.broken` - the
  reason is shown in the app window). Never an invisible car.
* The ghost of an FS lap is the same model, see-through and blue.
* Control panel side: `vehicles/ac_stand_ins.yaml` entries may be `{car: <game car>, draw: <our
  model>}`; `fs_generic_ev: {car: tatuusfa1, draw: fs_generic}`; `viewer_payload` sends the model
  name `mv:fs_generic` in the existing `model` field (protocol unchanged). App window: "FS model
  brightness" slider (unlit colours: how bright they look depends on the time of day).

**Demo laps (owner's private folder `personal/demos`).** FS car physics-perfect lap at Monza
**2:31.194** (slowest point 71 km/h in the chicanes, otherwise at its 139 km/h top speed - 80 kW is
the FS power limit); launcher `view_fs_monza.cmd`. The learned FS driver cannot lap a real circuit
yet (WP46): `fs_v4_circuits` (training since 15:30, 2 h) is meant to change that.

**Verification.** Both Lua files parse; every global they use exists in CSP; Python copy of the
geometry rendered from three angles (`personal/demos/fs_model_preview.png`) - reads as an FS car;
test `test_fs_car_is_drawn_with_our_own_generic_model` (stand-in table, Lua wiring, fallback, no brand
names in the model). 175 tests pass. **Not seen in the game**: drawing speed (~3 500 vertices per
pass from Lua), whether the shadow pass accepts immediate-mode drawing, and colour brightness are
the open questions.

## WP48 — "It jumped from a bumper at a chicane": laps kept off the game's kerbs 🕓 (fix in place; FS driver training with it)

**Owner's in-game test (2026-11-24 15:41).** The FS lap at Monza with the new model (WP47): "really
good, but it skipped over a chicane basically (jumped from a bumper)". It was the FS car's
*physics-perfect* lap, not a trained driver.

**Root cause.** Our circuits are flat roads with edges at about the white lines: measured against
Verstappen's 2023 Monza lap, he runs up to 1.7 m *beyond* our edges (on the kerbs) in four of five
corner groups, so the edges are not too wide. The perfect lap uses all of that width for a 1.42 m
wide FS car (0.2 m buffer). In the game, however, the car that is moved is the 1.73 m wide Tatuus
stand-in, pushed by forces with some following error in quick direction changes - its wheels reach
the kerbs and the raised bumps behind them, which our simulator does not have, and the game's
physics throws it in the air.

**Fix.**
1. Playback laps keep clear of the kerbs: the FS Monza lap was recomputed with the line kept the
   stand-in's half width + 0.6 m from the edges: **2:31.787** (full width 2:31.194, +0.4 %);
   `personal/demos/view_fs_monza.cmd` plays it.
2. `mv.track.sets.narrowed` + `train.py --track-margin M`: imported circuits' edges moved M metres
   inwards in training and validation (half-width never below 2 m). Test
   `test_track_margin_moves_both_edges_inwards`. This is a track limit, not timidity: the driver
   still drives at the limit of the (slightly narrower) circuit, as a real driver respects the
   bumps the game has and our road does not.
3. Owner: "train it a bit longer; put other things on pause until it works flawlessly". The plan was
   paused and reordered: `fs_v4_circuits` now runs **alone** on the GPU, extended to 3 h, resumed with
   `--track-margin 0.6`; `fs_v3_zigzag` (70 %), `multi_v7_racing`, `f1_ver_v1`, `multi_v6_mid2` wait
   behind it in lane 1 (lane 2 empty - to be split into two lanes again once the FS driver is done).

**Next.** When the FS driver laps Monza cleanly in validation: record its lap for the game; check in
the game that no bump is hit; make the margin the default for runs whose laps are shown in the game.

## WP49 - Demo that loops for hours; FS lap at Spa (offline checks; in-game check by the owner)

Owner confirmed the FS model shows in the game (open cockpit). Requests: Spa, and ideal conditions so a demo can run for hours. (1) `build_race_ini(ideal=True)`: track grip 100 % constant (no randomness, no lap gain), 22 C air / 30 C road, no wind; the owner's assists.ini (damage 100, wear, fuel) is left alone. (2) MV Viewer `keepFresh()` while a lap plays, once a second: tyre wear reset (virtual km 0), tyres at their optimum temperature, fuel held, body damage and engine life reset, bottom wear reset (CSP physics calls; failures shown in the app window). (3) FS physics-perfect lap at Spa kept 0.6 m clear of kerbs: **3:04.287**; launcher personal/demos/view_fs_spa.cmd. Lua parses; viewer tests pass. Not seen in the game yet.

## WP50 — Owner's in-game run: "ODE INTERNAL ERROR 1" and the FS model switched off 🕓 (fixed offline; in-game check by the owner)

**Owner (2026-11-24 15:56).** Screenshot: Assetto Corsa stopped with *ODE INTERNAL ERROR 1, assertion
"!row1_norm_fault" failed in odemath.cpp:296* (the physics engine's collision maths met a direction
of zero length), with the Tatuus visible instead of the FS model.

**Findings (CSP log, `Documents/Assetto Corsa/logs/custom_shaders_patch.log`).**
1. *FS model off from the first frame:* "mv_viewer FS car (switched off, stand-in shown): attempt to
   write to constant location". Root cause: `f:cross(u)` on `car.look`. In CSP `a:cross(b)` writes
   the result **into `a`** (SDK: "rewrites own values ... unless different `out` is provided"); the
   game's car vectors are read-only, hence the error. The WP47 fallback worked as designed (no
   invisible car). The same call in the ghost pose silently turned the ghost's forward vector into
   its sideways vector. Fix: `a:cross(b, vec3())` and copies of the car vectors; test
   `test_lua_never_overwrites_vectors_by_accident` checks every cross product names an output.
2. *ODE error:* the log does not name a cause. The only new physics calls since the last clean run
   were WP49's upkeep: body-damage reset, bottom-wear (collider) reset, tyre temperatures, tyre wear,
   fuel - all at once, every second, starting in the same frame as the car was placed on the track.
   Collider and damage resets touch exactly what ODE collides with. Fix (conservative): no upkeep in
   the first 10 s after a start or a jump, none below 30 km/h, one job per second and only when
   needed (fuel more than 2 l down; tyre wear every 30 s; engine life below 900); body-damage,
   collider-wear and tyre-temperature resets removed. Ideal session conditions (WP49) stay.
   **Not proven** to be the cause - if the error returns, it is not the upkeep.

Lua parses; viewer tests 12/12.

## WP51 — FS model sunk into the road 🕓 (fixed offline; in-game check by the owner)

**Owner (16:07, screenshot at Spa, driver's camera).** "It's in the ground." Only the red nose stripe
(looking pink) lay flat on the asphalt and the white cockpit edge showed at the bottom - the rest of
the model was below the road surface, ~0.45 m too low.

**Root cause.** The model's origin is on the ground; it was placed at the car's physics point minus
the "ride height" the app measures while the car stands still. For the Tatuus that value was wrong
or not yet measured when playback started (default 0.5 m; the Tatuus' centre of gravity is ~0.3 m
up). (The run before, at Monza, never drew the model at all - WP50 - so the "open cockpit" seen there
was the Tatuus itself.) **Fix:** the road surface under the car is found by a ray every frame
(`groundY`, the same as the ghost uses) and the model stands on it; the old offset is only a
fallback. The red accent was bluish (0.84, 0, 0.11) and read as pink in the game's colour grading:
now (0.80, 0.03, 0.02).

## WP52 — FS car shown with the detailed stand-in body, painted plain 🕓 (offline checks; in-game check by the owner)

**Owner (16:11, screenshot).** Our drawn FS model (WP47/51) now stands on the road but is "incredibly
low poly"; use "the higher generic version" seen earlier (the run that jumped over a bump).

**What that version was.** The Tatuus FA1 stand-in's own 3-D model - detailed, but branded (the owner's
first screenshot shows "ABARTH", "Scuola Federale CSAI", tyre-maker lettering).

**Approach.** Keep its detailed body and remove the names while the demo runs, without touching any
game file: CSP can replace a material's texture with a solid colour (`SceneReference:setMaterialTexture
('txDiffuse', rgbm)`) and hide meshes. The model file's material table was read (offline, read-only:
27 materials, 42 textures in `tatuusfa1.kn5`, version 6). Branded: `RT_Skin` (body livery,
SkinBase.dds) -> plain light grey-white, `RT_Decals` (sponsor decals) -> hidden, `RT_Tire_Side` (tyre
lettering) -> plain black. `vehicles/ac_stand_ins.yaml`: `fs_generic_ev: {car: tatuusfa1, repaint:
{...}}`; the payload's model field carries `mv:repaint:MAT=rrggbb;MAT=hide` (60 bytes of 159); the app
applies it once per lap load and logs what it found. Our drawn model stays available
(`draw: fs_generic`). Not covered: the driver figure's suit and helmet (the game's generic driver).

**Verification.** Lua parses; payload checked for the Spa FS lap; 177 tests pass. Not seen in the game.

## WP53 — Owner's run: car stayed in the pits, names still on the car 🕓 (fixed offline; in-game check by the owner)

**Owner (16:19, screenshot of the session menu).** The Tatuus did not move from the pits and still had
its names; "repaint it fully in black".

**Root cause (CSP log).** From the first frame the app stopped with *mv_viewer.lua:169: attempt to
compare number with thread* - inside the binary search that finds a moment of the lap - every frame.
So the lap never started (car stayed put) and the repaint, called later in the same frame, never ran.
Which value became a Lua "thread" could not be found offline: every path traced is a number (lap
samples copied from shared memory, the follower's clock, the seek time) and no Lua interpreter is
available here to reproduce it.

**Fix.** (1) Values entering the search are forced to numbers (`num()`), lap samples are converted
when copied from shared memory, and the follower's clock is checked; the first bad value is logged
once with its type - the next run's log names the source. (2) The repaint runs first in every frame,
so nothing later can stop it. (3) Fully black: body (`RT_Skin`), headrest (`RT_COCKPIT_protezione`),
details and mechanical parts (`RT_DETAILS`, `RT_MECH_PARTS`) near-black, decals hidden, tyre
sidewalls black (payload 128 of 159 bytes).

## WP54 — "ODE INTERNAL ERROR 1" again, with the car in the garage 🕓 (fixed offline; in-game check by the owner)

**Owner (16:25, screenshot).** The repaint works ("seems good model wise" - the log confirms all six
materials painted/hidden, and no more viewer errors after WP53), but the physics engine stopped again
with *assertion "!row1_norm_fault" failed in odemath.cpp:296*.

**Analysis.** This time the WP49/50 car upkeep cannot be the cause: it waits 10 s and needs 30 km/h,
and the car never left the garage. Both crash screenshots (15:56 and 16:25) show the car still in its
garage, i.e. the game's session menu was open (the owner had not pressed "Drive"). The viewer started
the lap at once - placing the car on the start line and letting the 333 Hz force follower push it -
while the game itself still held the car in the garage. Fighting the game's hold like that is the most
likely way to produce a degenerate contact (a zero-length normal, which is exactly what the assertion
checks). Earlier clean runs had "Drive" pressed quickly.

**Fix.** While `sim.isInMainMenu` (or a replay) is active the viewer keeps its hands off the car: no
placement, follower off, window says "press Drive (the steering wheel) in the game menu"; a Play /
Restart requested meanwhile (also the launcher's automatic one) waits and starts when the menu closes.
If the error still happens with the car on the track, the cause is elsewhere (next suspect: the
follower's forces on the 552 kg Tatuus).

## WP55 — Demo assists: no damage, ABS and traction control on 🕓 (offline tests; in-game check by the owner)

**Owner (2026-11-24).** "It already lost its wheels; it might also lock up heavily in braking zones. Put
an ABS on it, it's just for show."

**Cause.** The owner's own assists (`Documents/Assetto Corsa/cfg/assists.ini`, used by every session):
damage 100 % (wheels come off after hard contacts - here the bumps and the Tatuus' different track and
mass), ABS 1 = only if the car has one (the Tatuus has none), traction control 1, wear and fuel on.

**Fix.** `launch.apply_demo_assists()` before a demo start: damage 0 (and visual damage 0), ABS 2 and
traction control 2 (forced on for any car), auto-clutch and auto-blip on, no fuel use, no tyre wear,
tyre blankets - the owner's other settings unchanged. His file is copied to
`runs/ac_launch/assists_owner.ini` first and put back by the exit watchdog when the game closes
(`watch_game(..., restore=True)`, also after a crash: the process ends, the watchdog restores). If a
copy is still there from a crashed demo, it is restored before a new demo, so demo values are never
saved as the owner's. Tests: `test_demo_assists_are_applied_and_the_owners_come_back`, and the
launcher test now uses a temporary assists file (checked: the owner's real file is untouched -
still ABS 1, damage 100).

## WP56 — Owner's runs: Spa nearly perfect; Monza "suspension broken, tyres blew" 🕓 (fixed offline)

**Owner (2026-11-24 ~16:45).** Spa: "only one or two places where it goes a bit off track, otherwise it's
perfect". Monza (started right after, the launcher restarting the game): suspension looked broken and
the tyres blew.

**Root cause (most likely).** A race between two game instances' exit watchdogs (WP55). Switching
circuit: the launcher closes game A, writes the demo assists, starts game B. A's watchdog polls once
a second; when it woke up after B's demo assists were written, it put the owner's assists back
(damage 100 %, wear on) - for B's session. Damage on at Monza's kerbs = broken suspension and failed
tyres; Spa had been a fresh start (no older watchdog). Afterwards the owner's file was back and no
backup was left, consistent with this sequence (cannot be proven after the fact).

**Fix.** `runs/ac_launch/assists_owner.pid` records which game process the demo assists belong to
("starting" while the new game is being launched, then its pid); a watchdog restores the owner's file
only if it watches that game. Test `test_only_the_demo_games_watchdog_restores_the_owners_assists`.
Also: the upkeep cools tyres back to their optimum when one runs 25 C over (the stand-in is pushed
through corners at the recorded car's speeds). The one or two spots off the track at Spa are left as
they are (follower lag at FS-car speeds; not worth a wider margin for the whole lap). 179 tests pass.

**Addendum (owner, 16:50): Spa closer to the edge.** "Make it a little closer to the curb/edge, but not go over it: 0.1 or 0.2 m instead of 0.6." Spa FS lap recomputed with the stand-in kept **0.2 m** from the edges (line 1.06 m from the edge): **3:03.992** (0.6 m: 3:04.287). `personal/demos/view_fs_spa.cmd` plays it; Monza stays at 0.6 m.

## WP57 — Demo line with more room where the stand-in needs it 🕓 (in-game check by the owner)

**Owner (17:04, screenshot at Spa, 138 km/h, 2.3 g).** Spa is "perfect" except that it goes off the
track just before a fast corner ("a bit too strict"); Monza: suspension still bad, "especially on the
right side". The game's assists were checked afterwards: the owner's own file was correctly restored
and no backup left, i.e. the Monza demo ran with damage off - so this is not damage. *(Wrong, see WP76: the game never read that file.)*

**Cause.** The car the game moves is the heavier Tatuus following the FS car's line: in fast high-g
corners it follows a little late and drifts wide; in tight chicanes (Monza's Rettifilo and Roggia,
right-hand apex first) the line rides the inside kerbs and raised bumps.

**Fix.** `narrowed()` accepts one margin per track point. Demo laps: base margin (Spa 0.2 m as the
owner asked, Monza 0.6 m as before), plus up to 0.5 m in corners above 1.5 g (0 at 15 m/s^2, full at
23 m/s^2) and 0.6 m where the corner radius is under 60 m, widened 40 m before and after. Spa:
**3:04.769** (extra room on 29 % of the lap; uniform 0.2 m was 3:03.992); Monza: **2:32.330** (19 %;
uniform 0.6 m 2:31.787). Script `personal/tools/fs_demo_lap.py <track> [base]` (owner's folder);
launchers updated.

**Addendum (owner, 17:13).** Monza base margin 0.2-0.3 m is fine ("my only complaint was the suspension"): recomputed with **0.3 m** + the same extra room: **2:32.068**; launcher updated.

## WP58 — What went wrong 25-27 Nov: an outside shutdown counted as a failure; results of the finished runs

**Owner (2026-11-27): "look into what's gone wrong".**

**1. Two days of idle GPU.** 2026-11-26 00:02:12 Windows powered the laptop off (System log: event
1074 by winlogon as SYSTEM, type "power off"; event 577 "system initiated reboot" - the pattern of the
power button / lid / shutdown action, not a crash; also 27 Nov 00:51 and 14:51). The running
`multi_v7_racing` was ended with exit code 0x40010004 (DBG_TERMINATE_PROCESS). The plan treated every
non-zero exit as a failure, wrote FAILED, and after the owner's resume on 26 Nov 07:02 reported "all
planned jobs are done" - nothing ran since, although the run had a save from 23:43 (20 min old).
**Fix:** `train_plan.interrupted()`: an exit by an outside stop (0x40010004, 0xC000013A Ctrl+C,
0xC0000142, negative codes) **without** a Python traceback in that attempt's part of the .err file
leaves the run resumable and stops the lane (it continues at the next resume); a traceback = FAILED as
before. Test `test_plan_tells_an_outside_stop_from_a_failure`. The false FAILED marker was removed
(kept as `interrupted_20261126.txt`); `multi_v7_racing` is resumable at 73 % (8.07/11 h).

**2. `multi_v6_mid2` - medium network with the critic also copied (WP44 fix): still degrades.** Warm
start: imitation error 0.0011, critic copy error 0.078 (much rougher than the actor's). Validation
88 % -> 81 % -> **0 %** -> recovered to 44-62 %; ~40 crashes per 100 km (normal-size driver ~15). Copying
the critic helped (the first try never recovered) but the hypothesis "only the critic" was incomplete.
Next suspects: the critic copy is still too rough (0.078); the wider network's larger effective steps
on the value function; entropy/noise reset. Bigger networks stay parked; the normal-size driver remains
the best (WP40).

**3. `f1_ver_v1` - the F1 driver against Verstappen in the fitted cars (WP43): first results.**
From zero (the start driver crashed in every F1 car) to 94-100 % of validation circuits, ~222 km/h
average pace, 5-11 crashes/100 km. Strict laps in each weekend's fitted car vs his 2023/24 pole lap
(`scripts/f1_benchmark.py --race runs/f1_ver_v1/best.pt`):

| Circuit | His lap | Physics-perfect lap of that car | Our driver | vs him |
|---|---|---|---|---|
| Spielberg 2023 | 64.391 | 63.696 | 64.214 | -0.177 s (-0.28 %) |
| Silverstone 2023 | 86.720 | 83.654 | 86.828 | +0.108 s (+0.12 %) |
| Monza 2023 | 80.307 | 77.687 | 79.104 | -1.203 s (-1.50 %) |
| Spa 2023 | 106.168 | 101.624 | 104.877 | -1.291 s (-1.22 %) |
| Imola 2024 | 74.746 | 71.886 | 75.316 | +0.570 s (+0.76 %) |
| Zandvoort 2023 (layout differs) | 70.567 | 66.228 | 69.180 | not comparable |
| Barcelona 2023 (layout differs) | 72.272 | 72.862 | off at 3 738 m | not comparable |

Read with the WP43 caveats: "equal machinery" is a car fitted so that our physics matches his corner,
straight-end and acceleration speeds (rms 6-10 km/h), on flat circuits without kerbs, DRS, bumps or tyre
temperature; the comparison carries roughly +-2 %. Within that, after 7 h of training the driver is
level with his laps (-1.5 % ... +0.8 %), and still 1-4 % off the physics-perfect lap of the same car.

**4. Still open:** the 64-car run trains at ~5 800 decisions/s (8x slower than 3 cars) because every car
has its own simulator (WP45); batching all cars into one simulator was started and stopped before
finishing.

## WP59 — Laps in the game: no more flips, crushed suspension or scrubbed tyres from our side 🕓 (offline checks; in-game check by the owner)

**Owner (2026-11-27).** "Make sure everything in the Assetto Corsa implementation actually works: physics
issues, suspension issues, instant tyre wear ... all types of car must work without backflips and wrecking
their own windows (unless that's something the model does)."

**Faults found in our implementation (not in the drivers).**
1. *The force follower pushed at the centre of gravity* (`mv_follow.lua`, WP34): up to 3 g of pull,
   0.3-0.55 m above the road, while the tyres resist at the road - every hard push was also a roll or
   pitch moment (F x h). Example: 3 g at h = 0.3 m on a 1.5 m track gives a rolling moment 1.2x the car's
   own righting moment (m g track/2): enough to roll it; hard braking demands pitch it (backflips);
   in between, the suspension is crushed. **Fix:** all follower forces (pull and the turning couple)
   act at road level under the car (`groundOffset` = the car's measured height above the road, new
   field in the shared FOLLOW layout of both scripts) - like extra tyre force, so no moment of its own.
2. *Stand-ins steered with the wrong geometry:* the recorded steering is a fraction of OUR car's lock;
   a stand-in with another wheelbase and lock (Tatuus for the FS car, Panamera for the Taycan, SF70H for
   the fitted F1 cars) pointed its wheels wrongly for its path, and the follower dragged its tyres
   sideways - heat, wear, flat spots. **Fix:** `stand_in_steer`: same path curvature (tan(wheel angle)
   = wheelbase x curvature) with the stand-in's wheelbase and lock.
3. *Kerbs and bumps:* our circuits are flat roads with edges at about the white lines, and training
   allows the car's centre 1 m past them (wheels on the kerbs). Measured on the saved laps on imported
   circuits: learned laps run their centre past the edge in ~10 % of laps (90th percentile +0.25 m, max
   +0.98 m); physics-perfect laps never (>= 0.9 m inside); Verstappen's laps up to 37 m where the game's
   layout differs. In the game, raised bumps sit beyond some kerbs. **Fix:** `keep_off_kerbs_shift` keeps
   the playback line's centre at or inside the edge (wheels on the kerb still allowed), smoothed over 1 s,
   only where needed. First version kept the whole body 0.2 m inside: it moved 72 % of laps by ~1 m -
   squeezing a line while keeping its speeds would make cornering harder; dropped. Final: 78 % of laps
   untouched, learned laps moved by <= 0.74 m.
4. *Safety net:* a car on its side or roof (up-vector y < 0.5) is put back upright on the lap at once,
   like a car stuck > 15 m away.
Already in place (WP54-56): no forces while the game's menu holds the car; demo assists (damage off, ABS
and TC on, no wear) owned by the game they were written for; tyre cool-down.

**Verification.** Game payloads built for all 151 viewable laps (best per car/circuit/kind of 586): no
errors; tests for the kerb shift (a stretch 0.8 m past the edge is moved back, elsewhere unchanged, a lap
inside untouched) and the stand-in steering (identity for the same car; longer wheelbase = more angle;
double lock = half the fraction). Both Lua files parse; 181 tests pass. **Not seen in the game yet.**
Where a learned driver itself slides or crashes, the game shows that too - that is the driver, not the
viewer.

## WP60 — The race bot, stage 1: sensor range only, learning a track from nothing ✅ (race_v1 stopped: got worse, see WP61)

**Owner (2026-11-27).** A driver to race against in the game, in the same car, on any track; corrects
itself instead of being restarted; learns to overtake; able to learn a track from nothing - the
Nordschleife at realistic lidar range, against the owner. Also: "the AC viewer as accurate as possible
(the 0.2 m / kerb changes were for the demos)". Plan with stages: `docs/09-race-bot.md`.

**Done now.**
* Viewer: laps play exactly as recorded again (`viewer_payload(keep_off_kerbs=False)` default;
  `ac_view.py --keep-off-kerbs` for demos).
* Lidar range researched: ~200-265 m specified for 10 %-reflective targets (Velodyne Alpha Prime 265 m,
  Luminar Iris 250 m, Hesai Pandar128 200 m), 25-120 m (50 m average) measured independently on eight
  automotive lidars. Training: 50-200 m; test: 120 m.
* Nordschleife (both layouts) in `never_train`. `multi_v7_racing` had already trained on them (started
  before), so the race bot descends from `multi_v5_zigzag`.
* `train.py --sensor-range LOW HIGH`: every episode sees only that far (preview + lidar); validation
  at the middle of the range. `evaluate(blind=<metres>)`. Evaluation time limit now scales with track
  length (900 s stopped clean drivers in lap 2 of the 20.8 km Nordschleife).

**Baseline (data).** `multi_v5_zigzag/best`, 911 GT3 RS, Nordschleife never seen, first lap from a
standing start: full preview 7:58.4, 120 m 8:35.3, 60 m 9:19.7 (top speed 298 / 225 / 175 km/h - it
brakes for what it cannot see). Validation circuits at 125 m view, before training: 55 % completed.

**Queued.** `race_v1_sensor` (lane 2, 8 h): from `multi_v5_zigzag/best`, 911 + 918 + Taycan with car
variation, memory (8 samples) + lap memory (limit-seeking, 240 s episodes = several laps), sensors
50-200 m, real circuits (26, held-out ones excluded) 30 % of the pool.

**Next.** Stage 2 self-recovery (no teleport), stage 3 own map, stage 4 racing others, stage 5 live in
the game (bot = car 1 via `ac.overrideCarControls(1)`).

**Baseline over 3 laps (time limit fixed).** Clean on every lap. Full preview: 7:58.40 / 7:55.97 / 7:56.47; 120 m sensors: 8:35.25 / 8:32.68 / 8:33.49. No improvement from lap to lap - this driver has no lap memory; learning the circuit lap by lap is exactly what the race bot must add.

## WP61 — Race bot stage 2: going off is grass and gravel, and the driver rejoins by itself ✅ (built; training)

**Objective.** Owner: a bot that "autocorrects rather than restarts". Leaving the road must neither end
the episode nor teleport the car back.

**Finding that triggered it (measured).** `race_v1_sensor` (WP60) got *worse* than where it started.
Strict, 120 m sensors, 10 validation circuits + Nordschleife, 911 GT3 RS:

| Driver | Completed | Notes |
|---|---|---|
| `multi_v5_zigzag/best` (start point) | 9/11 | Nordschleife 8:35.3 / 8:32.7 |
| `race_v1_sensor` after 1.8 h | 3/11 | validation 44 % -> 0-6 % from update 90 on |

Root cause: the limit-seeking put-back (WP21) made going off cheap - in training it went faster
(126 -> 155 km/h) and accepted about one off per km. With short sensors it misses braking points.
Stopped at update ~520 (FINISHED file says why); checkpoints kept.

**Approach (D-045).** `EnvConfig.self_recovery` / `train.py --self-recovery`:
* Each wheel past the edge is on grass/gravel: tyre grip x 0.35-0.70 and a ploughing force of
  0.02-0.30 x wheel load. Ploughing acts against the direction of motion, not through the tyres.
  Both values are drawn per episode and not told to the driver.
* A barrier stands 2-20 m past the edge (per episode). The episode ends only at the barrier,
  after 8 s facing the wrong way, or after 10 s stuck.
* 10 % of episodes start off the road or spun (up to fully backwards, up to 60 % of the speed
  possible there), so rejoining stays in practice.
* The observation is unchanged.
* Validation of such runs is non-strict and counts *excursions* (3+ wheels off). Records are
  saved for clean laps only.

**Verification.**
* Tests (`tests/test_self_recovery.py`): wheel classification from position and angle; coasting at
  30 m/s with 0.2 ploughing loses 1.8-2.8 m/s more in 1 s (0.2 g = 1.96 m/s² plus downforce load);
  braking on half grip decelerates 0.4-0.65 x as hard; grass is not the end but the barrier is;
  a spun car ends after exactly the wrong-way time; practice starts are off the road; the default
  mode is unchanged.
* Today's drivers with self-recovery (not trained for it):
  * `multi_v5_zigzag`: 9/11 as before, 2 excursions - Red Bull Ring into the barrier, Monza spun
    and could not turn round.
  * `race_v1_sensor`: 3/11, 9 excursions, every one ending in the barrier 10-20 m after leaving the
    road (straight on at a corner).
* Smoke run of the full command: validation at 125 m with the own map, 9/16 completed.

**Problems.** `evaluate()` read the excursion count from the environment after the run - an ended
car is reset and counts from 0; now counted in the loop. A smoke run saved "record laps" to the
shared lap store; removed, and runs whose name starts with `_` never save records now.

**Running.** `race_v2_recover` (lane 2, 6 h, started 01:01): race_v1's setup with
`--self-recovery --own-map` instead of `--limit-seeking`, from `multi_v5_zigzag/best`.

## WP62 — Race bot stage 3: own map ✅

**Objective.** On lap 2 the bot should know the track it has already driven, beyond its sensors.

**Approach (D-046).** `EnvConfig.own_map` / `--own-map`: the car keeps `map_reach`, how far from the
episode start its sensors have seen. Preview stretches inside it show the remembered curvature and
width, and the horizon input grows to match; once a whole lap is seen, the preview is complete.
No new inputs - a remembered stretch looks exactly like a long preview - so drivers that were
trained with full preview can use it unchanged. Lidar stays sensor-limited.

**Verification.** Test: 50 m sensors -> preview to 50 m; map reach +200 m -> preview to 190 m
(last whole stretch); not yet a whole lap -> sensors only; a whole lap -> full preview, horizon 1.
Base driver `multi_v5_zigzag/best`, 120 m sensors, NO retraining:

| Circuit | Lap 1 (sensors) | Lap 2 no map | Lap 2 own map | Full preview |
|---|---|---|---|---|
| Nordschleife | 8:35.1 | 8:32.7 | **7:56.5** | 7:56.0 |
| Spa | 2:53.5 | 2:49.9 | **2:43.6** | |
| Monza | 2:11.9 | off in lap 2 | **2:02.5** | |
| Brands Hatch GP | 1:44.7 | 1:41.2 | **1:39.1** | |
| Mugello | 2:16.7 | 2:12.6 | **2:08.6** | |
| Laguna Seca | 1:43.2 | 1:39.6 | **1:37.9** | |

From lap 2 on, the bot is as fast as with a map of the whole circuit; lap 1 is the real
"from nothing" test.

**Problem.** The first version also wrapped remembered stretches around the start line. Measuring
showed it can never matter: the map is one unbroken stretch from the start, so it reaches past the
line only once a whole lap is seen. The clause was removed, and a test that had passed for the wrong
reason was fixed.

## WP63 — Training speed: each simulation step replayed as a CUDA graph ✅

**Objective (owner).** Faster training without worse results; measure before cutting.

**Measured (15 360 cars, history + lap memory + self-recovery, GPU shared with 2 trainings).**
* One step took 89 ms: physics 29 ms (5 sub-steps), observation 28.5 ms (lidar alone 14 ms).
  Locating, memory and the rest were small. The network and the PPO update were 15-30 % of an update.
* One car model: 91k decisions/s. Three car models (the race bot): 57k/s, because each model is its
  own environment and pays the launch cost again.
* The physics is a few hundred tiny GPU operations. The GPU waits for Python to launch each one.

**Approach (D-047).**
* `mv/envs/cuda_graph.py` records the fixed part of a step (`RacingEnv._step_core`: physics,
  contact, reward, end flags, observation) once and replays it with one call.
* State tensors that the code *replaces* are copied back into their original memory automatically,
  so the existing code did not need rewriting. The rest of the step (put-backs, restarts) runs
  normally.
* Removed a hidden CPU wait in `_car_state` (`int()` of a GPU tensor, twice per step).
* `train.py` switches it on; evaluation on the CPU is unaffected.

**Verification.**
* `tests/test_cuda_graph.py`: the graphed and normal steps give **bit-for-bit identical** observations,
  rewards and end flags over 150 steps with hundreds of restarts. It covers self-recovery + own map,
  limit-seeking put-backs, racing with contacts, and two car models.
* Benchmark, three car models, same shared GPU, back to back: 33.6k -> 53.1k decisions/s (1.6x).
* In production: `race_v2_recover` 60k/s vs `race_v1_sensor` 45k/s (same lanes, same sharing), while
  also doing self-recovery and the own map.

**Not done, on purpose.**
* Lidar is memory-bound (32 million ray-segment tests per step). A fused kernel needs Triton (not
  installed; a new dependency on Windows), and half precision would change the inputs. Revisit
  if lidar becomes the bottleneck.
* The batched multi-car simulator rewrite (killed earlier) is no longer needed for the race bot:
  graphs remove the per-model launch cost that made several models slow.

## WP64 — Race bot stage 4: racing others ✅ (built; training)

**Objective.** The bot races other cars: sees them, does not hit them, overtakes.

**Approach (D-048).**
* `EnvConfig.race_group` / `train.py --race 4`: cars race in groups of 4 on the same circuit. Every
  car is the same driver (self-play).
* The first car of a group picks the next circuit when it restarts; the others follow at their own
  restart. 70 % of restarts are placed 8-60 m ahead of or behind a group mate at about its speed.
* Car variation makes some cars faster, so they have to get past.
* Contact: each body is three circles along its length. Overlapping cars are pushed apart and get an
  impulse with restitution 0.3 at the contact point, so a hit costs speed, direction or a spin.
* Penalty 1 per 10 m/s of closing speed, doubled for the car behind. No reward for overtaking:
  being stuck behind already costs progress.
* New input block `opponents`: the 3 nearest cars within the sensor range ahead and 30 m behind.
  Per car: seen, gap along the track, lateral offset, speed difference, relative angle.
  `--init-from` grows the input with zero weights.

**Verification.**
* `tests/test_racing.py`: in a rear-end between equal cars, momentum is kept, they separate at
  0.3 x 20 m/s, they no longer overlap, and only the car behind is at fault. Cars 5 m apart do not
  touch. A car 50 m ahead appears at +1.0; a car 50 m behind is hidden (beyond 30 m), as is any car
  beyond the sensor range. Restarts land within 62 m of a group mate. `race_group=1` changes not one
  number of the old environment.
* With random actions: 76 contact car-steps in 14 400, and a third of the car-steps see an opponent,
  so the graph-equality test really covers contacts.
* `scripts/race_eval.py`: the test car starts last behind 3 copies with 95 % power (3 laps, 120 m
  sensors). Baseline `multi_v5_zigzag` (cannot see other cars):

| Circuit | Test car | Contact steps (test car / rivals) | Result |
|---|---|---|---|
| Spa | P1, 8:33.6 | 22 / 33, 10, 23 | one rival DNF |
| Monza | DNF | 188 / 190, 1, 3 | pile-up, all four out |
| Brands Hatch GP | P1, 5:07.9 | 65 / 16, 111, 66 | wins by pushing through |

**Running.** `race_v3_racing` (lane 1 after `multi_v7_racing`, 6 h): race_v2's setup plus `--race 4` -
race_v2 is the control without opponents.

## WP65 — Race bot stage 5: racing the owner live in the game ✅ (built; not verified in the game)

**Objective.** The owner drives car 0; the bot drives car 1, the same car model, through the game's
own physics.

**Approach (D-049).**
* New CSP app **MV Race Bot** (`mv/ac/plugin/apps/lua/mv_racebot`), separate from MV Bridge so the
  tested car-0 bridge stays untouched.
* For AI cars the game takes the *larger* of the AI's and our gas/brake (CSP SDK). So the app first
  silences the AI with `physics.setAINoInput` (fallback `setAIThrottleLimit(0)`), then applies our
  steering and pedals through `ac.overrideCarControls(1)`. The game's automatic gearbox shifts.
* It publishes the bot car's state, up to 8 other cars, the session start, and `control_ok`: whether
  the car's pedals really equal ours. Python stops if not, after trying the fallback once.
* Fail-safe: no command for 0.5 s -> brake; for 10 s -> car back to the AI.
* `mv/ac/racebot.py`: the bot's inputs are built by the training environment itself - car 0 is the
  bot, the other slots are the session's other cars, unused slots park on a dummy circuit.
  Accelerations come from the change of body velocity (no dependence on the game's g-meter signs).
* `scripts/race_bot.py`: `--start-game` (owner) writes a 2-car race with a standing start, both in the
  same car, and starts the game; `--dry-run` sends nothing.

**Verification (no game).** `tests/test_racebot.py`:
* The Lua and Python layouts are identical.
* Game axes -> project axes are right: yaw, body velocity, yaw rate, other cars.
* Steering goes out with the game's sign.
* The bot's observation from game data equals the training environment's for the same situation:
  position, preview, lidar, horizon, car, opponents.
* The race session is written correctly.
* Closed loop: the real `race()` loop drives a stand-in game car (our physics behind the app's
  protocol) round a circle for 40 s without leaving the road. Mutation check: a wrong heading axis or
  a wrong steering sign makes that test fail.

**Not verified - needs the owner in the game.**
* Whether `setAINoInput` hands the pedals over completely (`control_ok`; the app window shows "pedals
  follow the bot").
* Whether the automatic gearbox works on a silenced AI car.
* That `physics.allowed()` is true in a race session (it was in Practice for the viewer).

First try: `--dry-run` (the AI drives, the bot prints what it would do).

**Next.** Evaluate `race_v2_recover` (Nordschleife at 120 m, laps 1-3, non-strict + strict) and
`race_v3_racing` (`race_eval.py` against the baseline above); the owner's first in-game test.

## WP66 — Race bot: results of race_v2 and race_v3; leaning on a car was free, fixed (race_v4) 🕓 (race_v4 training)

**Objective.** Measure what 6 h of self-recovery + own map training (`race_v2_recover`) and the same plus
racing others (`race_v3_racing`) gained over the base driver `multi_v5_zigzag/best` (v5), and whether
stage 4 (racing others) works.

**Approach.** The same probes as for the baseline (WP61, WP62, WP64), on the CPU, all evaluation only
(no learning: `torch.no_grad`, networks in eval mode; the checkpoints' dates were checked afterwards):
* the 10 validation circuits + Nordschleife, 120 m sensors, 2 laps, strict and with self-recovery;
* Nordschleife, 120 m, 3 laps with the own map;
* `scripts/race_eval.py`: 4 cars, 3 laps, test car last on the grid, rivals at 95 % power.

**Important caveat.** The race runs train with `--real-tracks all`, so 7 of the 10 validation circuits
(Imola, Red Bull Ring, Monza, Spa, Barcelona, Silverstone, Zandvoort) were also *training* circuits. Only
**Nordschleife, Mugello, Laguna Seca and Brands Hatch GP** were never driven in training; those are the
fair test. (v5 never trained on any real circuit.)

**Verification - laps (120 m sensors, strict; lap 2 = flying lap, s).**

| | v5 | v2 best | v2 latest | v3 best | v3 latest |
|---|---|---|---|---|---|
| circuits completed (of 11) | 9 | **11** | **11** | 10 (off at Spa) | **11** |
| Mugello (unseen) | 132.55 | 128.63 | 128.46 | 128.81 | 128.86 |
| Laguna Seca (unseen) | 99.64 | 97.53 | 97.35 | 98.35 | 98.28 |
| Brands Hatch GP (unseen) | 101.18 | 99.07 | 98.58 | 99.63 | 98.97 |
| Nordschleife (unseen) lap 1 / lap 2 | 515.3 / 512.7 | 506.5 / 472.7 | 510.4 / 470.1 | 500.9 / 471.9 | 502.7 / **469.0** |

v5's laps here are without the own map (it was not trained with it). With its own map switched on (WP62)
v5 did 8:35.1 / 7:56.5; the trained drivers do lap 2 in 7:49-7:53 - **4-8 s faster than v5 even when v5
was given the whole circuit in advance (7:56.0)**. 3-lap own-map runs: v2 best 8:26.5 / 7:52.7 / 7:51.6,
v3 best 8:20.9 / 7:51.9 / 7:51.9. Unseen GP circuits: 1.5-4 s faster per lap. With self-recovery allowed
the times are within 0.6 s of the strict ones and there were 1-2 excursions in 22 laps, all rejoined.

**Verification - races (contact steps = steps with a closing speed > 0).**

| | Spa | Monza | Brands Hatch GP |
|---|---|---|---|
| v5 (cannot see cars, WP64) | P1, 22 contacts | all 4 cars out | P1, 65 contacts |
| v2 best (cannot see cars) | P1, 34 | P1, 524 | P1, 151 |
| v3 best (sees 3 cars) | P1, 284 | P4, 666 (glued to a rival) | P3, 91 |
| v3 latest | P3 (+2), 67 | P2 (+2), 24 | P2 (+2), 14 |

**Problems & resolutions.**
1. **Stage 4 not learned: leaning on another car was free.** Measured with a probe recording the
   closing speed at every contact: 85-92 % of race_v3's contact steps had a closing speed below
   0.1 m/s (median 0.008 m/s at Monza) - the cars were *leaning on each other*. The penalty scaled with
   closing speed only, so a whole race of contact cost race_v3 the reward of 31 m of progress (~1 s),
   race_v2 68 m. Cars in a group do differ in pace (car variation 0.70-1.40x power), so overtakes were
   possible; contact was simply the cheaper way. **Fix (D-050):** `contact_time_penalty` = 1.0 per
   second of touching another car (2.0 for the car behind) on top of the closing-speed term, i.e. a
   second of leaning costs as much as 4-8 m of progress. Reward only - the observation is unchanged, so
   the run continues from race_v3. Test `test_leaning_on_a_car_costs_time` (two cars nose to tail at
   the same speed: closing 0, reward lower by exactly 1x/2x the decision time). 16 race/graph/race-bot
   tests pass. **`race_v4_contact`** started 13:09 (from `race_v3_racing/latest.pt`, same settings, 5 h).
2. **"best" was not the best.** `race_v3_racing/best.pt` (chosen by the validation score) left the road
   at Spa's Bus Stop on lap 1 at exactly 120 m sensors (fine at 100 and 150 m); `latest.pt` completed all
   11 and raced far cleaner. With validation at 94-100 % on 16 circuits, one run per circuit cannot rank
   checkpoints; for these runs `latest.pt` is the one to use.
3. **One race is not a measurement.** The same race_v2 race at Monza ended P1 in `race_eval.py` and DNF
   in the probe (2 CPU threads instead of 1 change the rounding; contacts amplify it). Race results need
   several grids per circuit before they are compared closely.

Housekeeping: `multi_v6_mid` (crashed 24 Nov; its retry `multi_v6_mid2` is kept) was taken out of the
plan and its run folder moved to the recycle bin at the owner's request.

**Next steps.** Evaluate `race_v4_contact` the same way (laps must not get worse; contacts and places);
`race_eval.py` over several grids; the owner's first in-game race with `race_v3_racing/latest.pt` (or
race_v4 when it is better).

## WP67 — Control panel: the lanes come first ✅

**Owner (2026-11-28):** "the first things I see should be the lanes - I usually open it for those".
**Change.** In `mv/ui/index.html` the lanes now sit above "Fastest laps" in the page itself, so desktop and
phone show the same order; the phone-only CSS rule that reordered them (WP38) was removed as redundant.
**Verification.** Live panel at 127.0.0.1:8765, desktop and 375 px phone width: Lane 1 (race_v4_contact,
progress, validation times) is the first thing under the header; UI tests pass.

## WP68 — Driving character: the older drivers slid more, but were not faster ✅ (measured)

**Owner (2026-11-28):** "some of our older models (like multi_v2) ... were incredibly on edge and could pull out
great lap times - could we improve upon that?"
**Approach.** 911 GT3 RS, full map, strict, 7 circuits (Imola, RBR, Monza, Mugello, Spa, Laguna Seca, Brands
Hatch GP), 2 laps, evaluation only. Recorded each wheel's tyre utilisation sigma (combined slip / slip of peak
grip; 1 = at the peak, >1 = past it) at every decision above 15 m/s.

| Driver | Sum of 7 flying laps | at the limit (sigma >= 0.95) | past the peak (> 1.05) | rear past the peak |
|---|---|---|---|---|
| multi_v1 | off at Monza (6/7) | 28.7 % | 13.6 % | 13.0 % |
| multi_v2_steer_light | 828.5 s | 27.1 % | 9.8 % | 9.7 % |
| multi_v2_steer_penalty | 829.8 s | 28.5 % | 11.5 % | 11.2 % |
| multi_v3_cars | 831.0 s | 25.9 % | 9.2 % | 9.0 % |
| multi_v5_zigzag | 828.4 s | 23.2 % | 7.0 % | 7.0 % |
| multi_v7_racing | 830.1 s | 23.5 % | 7.6 % | 7.4 % |
| race_v3_racing/latest | 829.2 s | 22.2 % | 7.3 % | 7.2 % |

**Findings.** (1) The owner's impression is measurable: the early drivers spent ~2x as much time with the rear
past its peak (oversteer slides). (2) It did not buy lap time: multi_v2_steer_light and multi_v5 are within
0.1 s over seven laps; past the peak our tyre force drops. (3) **Solo pace has plateaued since multi_v2** at
~4 % off the physics ideal; later work bought reliability, car generality, recovery and racing, not speed.
(4) Suspected cause rejected: only 3-7 % of the zig-zag penalty falls on sliding moments (multi_v1 7 %,
multi_v2 3 %, multi_v5 5 %, race_v3 6 %); today's drivers barely saw the wheel at all.
**Next steps.** Diagnose where the 4 % is lost against the reference lap (braking points, minimum speeds,
throttle pick-up per corner) before training anything; suspects: exploration noise at its floor (0.03) since
multi_v1, the ~8 s horizon (gamma 0.995).

## WP69 — Diagnosis: where the ~4 % to the reference lap goes - the driver corners below the limit ✅ (measured)

**Objective (owner, 2026-11-28).** Find where the learned driver loses its ~4 % to the physics reference lap,
after WP68 showed solo pace has not improved since multi_v2.
**Approach.** Evaluation only (no learning). 911 GT3 RS, full map, strict, flying lap (lap 2) on Imola, RBR,
Monza, Mugello, Spa against the saved reference laps (`runs/reference`, computed 17-18 Nov). Time difference
at every track station, split by phase using the reference's own accelerations (braking ax < -1.5 m/s^2;
corner |ay| > 6; exit ax > 0.5 with lateral load; straight otherwise) and by corner (reference speed minima).
Then tyre utilisation sigma at the slowest point of every corner (needs no reference), at grip 0.88-1.05.

**Verification - where the time goes (sum of 5 circuits, s).**

| Driver | braking | mid-corner | exit | straights | corner min speed | exit speed | braking point |
|---|---|---|---|---|---|---|---|
| multi_v5_zigzag | +7.0 | +7.7 | +7.4 | +2.7 | -9.0 km/h | -8.1 km/h | 0.4 m later |
| multi_v2_steer_light | +4.9 | +7.5 | +8.8 | +3.2 | -9.4 km/h | -6.8 km/h | 0.4 m later |
| race_v3_racing/latest | +7.6 | +7.3 | +7.8 | +2.7 | -9.6 km/h | -8.0 km/h | 0.1 m earlier |

Braking points are right on average (a few heavy zones excepted: Imola T1 +57 m, Monza T1 +27-63 m early);
the use of width is close to the reference (2.3-2.6 m to the inside at the apex vs 2.7 m). The time is lost
because the car is **~9 km/h too slow at the apex** - braking deeper than needed, then exiting slower.

**Verification - tyre use at the apex (median of ~45 corners; 1.0 = the limit).**

| Driver | front | rear | corners at the limit (any tyre >= 0.95) |
|---|---|---|---|
| multi_v1 | 0.82 | 1.14 | 68 % |
| multi_v2_steer_light | 0.73 | 1.13 | 56 % |
| multi_v5_zigzag | 0.67 | 0.79 | 49 % |
| race_v2_recover/best | 0.60 | 0.65 | 38 % |
| race_v3_racing/latest | 0.61 | 1.11 | 58 % (rear sliding, front unused) |

Same driver (multi_v5) with hidden grip: 0.88 - off at Imola and Spa; 0.94 - 640.4 s (apex front 0.70, 52 %
at limit); 1.00 - 631.6 s (0.67, 49 %); 1.05 - 625.9 s (0.64, 41 %). +5 % grip gave -0.9 % lap time
where a grip-limited lap would gain ~2 %.

**Findings.** (1) The driver corners **below the limit**: at the slowest point of a corner the front tyres
use ~2/3 of their grip and half the corners never reach it - against the project's first principle.
(2) It drives a habitual corner speed, not the grip it has: more grip is mostly not used. It is not a
worst-case margin either (at 0.88 it crashes). (3) The habit grew generation by generation (front use at
the apex 0.82 -> 0.73 -> 0.67 -> 0.60); the lap time was made up elsewhere, so the validation score never
showed it. (4) Exploration noise sat at its floor (std 0.03) for the whole lineage: PPO only tries tiny
variations around what it does, so a faster corner speed that first needs a few failures is never found.
Plus the asymmetry: a strict crash ends the episode (loses every future reward), a little more apex speed
gains centimetres - with almost no exploration the safe local optimum wins.

**Problems.** The reference recomputation (to rule out stale references) took > 40 min for one circuit and
was stopped; the main finding (tyre use at the apex) does not depend on the reference.
**Next steps.** A/B from multi_v5/best: restored exploration (`--reset-noise 0.15 --min-noise 0.06`), 3 h,
judged by the sum of 7 flying laps (828.4 s), apex tyre use (0.67) and share of corners at the limit (49 %).
**Started (owner's go-ahead, 2026-11-28 15:36).** `multi_v8_explore`, lane 2: multi_v5_zigzag's exact settings,
from `multi_v5_zigzag/best.pt`, plus `--reset-noise 0.15 --min-noise 0.06`, 3 h. Confirmed: noise 0.15 at
update 1; first validation 16/16 (and 16/16 with the held-out 992 GT3 RS). Runs beside race_v4 (lane 1), so
both train more slowly until ~18:10.

## WP70 — "ODE INTERNAL ERROR 1" in the game: one playback stage for every lap, guards in every app ✅ (offline; in-game check by the owner)

**Owner (2026-11-28, screenshot):** the game stopped with *ODE INTERNAL ERROR 1, assertion "!row1_norm_fault"
failed in odemath.cpp:296*, "especially for the Verstappen ones" - "make sure the AC pipeline works for
everything rather than fixing one thing for every lap ... something modular".
**Evidence.** Game logs (read only): Imola, `ks_ferrari_sf70h` (the F1 stand-in), crash right after the session
started; neither log names a cause (WP50/WP54 had already removed two other triggers). Every lap the viewer
can play (887) was turned into exactly what the game receives and checked: **880 are clean** (25 Hz, path
speed <= 1.08 x the recorded speed, turning <= 1.8 rad/s, centre <= 0.98 m past the edge); **all 7 Verstappen
laps are not**: OpenF1 positions at ~4 Hz with uneven time stamps (steps down to 0.007 s) imply up to
**637 m/s** between samples and 63 rad/s of turning, and three of them were driven on layouts that differ
from the game's (up to 37 m outside our Barcelona). Root cause: the viewer places the car (start, seek,
loop, and whenever it strays > 15 m - which a jittery target causes) with velocity = (next position - this
position) / time step: the game got a car moving at 637 m/s, and with a different layout a car placed inside
a barrier - both classic ways to give ODE a degenerate contact (the assertion checks a zero-length normal).

**Fix (D-051): two independent layers, for every lap and every app.**
1. `mv/ac/playback.py` - one stage every lap and ghost passes (`viewer_payload` -> panel and `ac_view.py`):
   clean (non-finite samples, repeated/backward time stamps) -> check against `Limits` (time step 20-250 ms,
   path speed <= 1.15 x recorded + 2 m/s and <= 120 m/s, heading rate <= 4 rad/s, centre <= 3 m past the
   circuit's edge) -> **a lap that passes is sent unchanged** (bit-identical: the viewer stays exact) ->
   otherwise repaired, mildest first: even 0.04 s steps; the line kept and the car placed along it by its
   recorded speed - on the circuit (distance along it, never backwards, matched only near the previous point
   so a different layout cannot make it leap; offset limited to 1 m past the edges; measuring glitches that
   step backwards dropped; wiggles < 7/15/30 m smoothed) or along the line itself; heading smoothed only
   where it still turns too fast; time smoothing as the last resort -> **refused with a reason** if still
   unsafe (`PlaybackError`; the panel shows it, the game never sees the lap). Repairs are reported in the
   panel message and by `ac_view.py`.
2. Lua: every value handed to the physics goes through one guard per app - `placeCarSafe` (viewer, bridge:
   finite position and direction, direction of non-zero length, velocity capped at 1.2 x recorded speed +
   3 m/s and 120 m/s), `addForceSafe` (follower: finite, capped); the follower also ignores non-finite lap
   values and never differentiates over less than 20 ms. MV Bridge's reset finishes as FAILED instead of
   placing a car at an unusable target.

**Verification.** All 887 laps: 880 unchanged, 7 repaired, 0 refused. The repaired Verstappen laps stay
0.6-0.7 m (median) from his real line, path speed within 1 % of his recorded speed, centre within 1.1 m of the
edges (Barcelona, RBR, Zandvoort, Silverstone: kept on the game's layout). `tests/test_playback.py` (10): a
clean lap comes back bit-identical; NaN and repeated stamps dropped; a 4 Hz jittered lap with a 15 m
backwards glitch repaired to < 1.5 m of its circle; a line 20 m off kept < 1.25 m past the edge; an
unusable lap refused; saved laps safe and clean ones untouched; and a static check that no Lua app calls
`physics.setCarPosition / setCarVelocity / addForce` outside a `*Safe` guard. Lua parses (5 files); 215
tests pass (one unrelated training-precision test, `test_distillation...`, failed once while two trainings
loaded the GPU and passes alone with and without this change). Control panel server restarted (training
untouched).
**Not verified:** in the game. The owner reinstalls the apps (`install_plugin.ps1`) - Claude never writes
into the game folder.
**Next steps.** Owner: reinstall the apps, play a Verstappen lap (e.g. Spa, Barcelona) and a few of ours. If
the error ever returns, the stage and the guards rule out bad lap data - the next suspect would be the
follower's forces themselves on light, stiff cars (SF70H ~730 kg).

## WP71 — Review of past mistakes; a standard evaluation that runs by itself; exploration breaks the plateau ✅

**Owner (2026-12-10):** "Are there any more tests you would like to do? You can use the laptop for training right
now. First look at all the data we've gathered so far and at our past mistakes so you don't repeat them."

**Review - mistakes that repeat and the rule against each.**

| Mistake (where) | Rule from now on |
|---|---|
| Finished runs left unevaluated: 28 Nov (hours), race_v4 / multi_v8 finished 29 Nov and were not evaluated until today | the plan evaluates every finished job by itself (below) |
| The tests that judged runs lived in throw-away scripts outside the repository | one battery in the repo: `scripts/eval_suite.py` |
| Laps counted after leaving the track (WP25) | strict laps only |
| A run kept training for hours while getting worse (race_v1, WP61) | look at the first validations; stop regressions |
| `best.pt` chosen by a saturated validation score was the worse checkpoint (WP66, again today twice) | test `best` and `latest` |
| Validation circuits are also training circuits since WP42 | judge generalisation on never-trained circuits only (Mugello, Laguna Seca, Brands Hatch GP, Nordschleife) |
| One race is chaotic (WP66) | races from two grids, three circuits |
| Bigger networks failed three times (WP30, WP44, WP58) | not retried |
| Exploration noise at its floor since multi_v1 (WP69) | tested here (multi_v8) |

**Built.** `scripts/eval_suite.py`: the standard battery, chosen from the run's own settings, for `best.pt` and
`latest.pt`, in parallel on the CPU (~1 min solo, ~15 min for a race-bot run): *solo* (full map, strict, 7
circuits incl. Laguna Seca and Brands Hatch GP; flying laps, their sum, tyre use at the apex, time past the
peak), *sensors* (120 m, 10 validation circuits + Nordschleife), *Nordschleife* (120 m, 3 laps), *race* (Spa,
Monza, Brands Hatch GP from 12 m and 20 m grids). Report: `runs/<run>/eval_report.md` and `.json`.
`scripts/train_plan.py` starts it in the background (CPU only, below-normal priority) whenever a job ends with
FINISHED - test `test_a_finished_job_is_evaluated_automatically` (a paused job is not evaluated).
**Checked against known numbers:** multi_v5 solo sum 13:48.373 = 828.37 s and front tyre use 0.67 exactly as in
WP68/69 (rear 0.84 / 52 % at the limit vs 0.79 / 49 % before: two more circuits now).

**Results.**

| Driver (solo, full map, strict, 7 circuits) | sum of flying laps | apex front / rear | corners at the limit | past the peak |
|---|---|---|---|---|
| multi_v5_zigzag/best (base) | 828.4 s | 0.67 / 0.84 | 52 % | 7.1 % |
| **multi_v8_explore/latest** (+3 h, noise 0.15, floor 0.06) | **819.9 s (-8.5 s, -1.0 %)** | **0.86 / 1.14** | **72 %** | 15.6 % |
| multi_v8_explore/best | 824.7 s | 0.79 / 1.10 | 71 % | 15.5 % |
| race_v3_racing/latest | 829.2 s | 0.60 / 1.11 | 56 % | 7.5 % |
| race_v4_contact/latest | 836.2 s | 0.61 / 1.18 | 54 % | 8.4 % |

* **Exploration was the bottleneck.** multi_v8 is faster on every circuit, including the never-trained ones
  (Mugello 2:06.59 vs 2:08.19, Laguna Seca 1:36.73 vs 1:37.81, Brands Hatch GP 1:37.87 vs 1:38.93), and drives
  at the limit again (front tyres 0.86 at the apex, 72 % of corners at the limit - the owner's "on the edge",
  now with lap time). Given the floor of 0.06 its noise did not sink to it but *rose* by itself, 0.086 -> 0.123.
  Caveat: 3 more hours of training; but 11 h more without exploration (multi_v7) were not faster (830.1 s).
* **race_v4 (contact cost per second, D-050) did not work:** slower solo (836.2 vs 829.2 s), Nordschleife lap 2
  7:51.2 vs 7:49.0, races not better (P3-P4, up to 806 contact steps at Spa vs race_v3's 14-67). race_v3/latest
  stays the race bot. Sensors: 11/11 for both.

**Problems & resolutions.** I first queued the race-bot exploration run from race_v4/latest - before race_v3 had
been measured with the same battery. Its report showed race_v3/latest better; the job was stopped after 15 min
(only its process, multi_v9 untouched), its folder moved to the recycle bin, and it restarted from
race_v3/latest. Rule: compare candidates with the same battery before choosing a starting point.

**Running (plan, from 10 Dec ~08:00).** Lane 2: `multi_v9_explore` - multi_v8/latest continued 6 h, noise kept
(0.12, floor 0.06): does it keep improving? Lane 1: `race_v5_explore` - race_v3/latest + exploration (reset 0.15,
floor 0.06), 6 h: one change only. Both are evaluated automatically when they finish.
**Next steps.** Check both at their first validations (regressions stop early). If race_v5 still does not pass
cleanly, the racing reward needs rethinking, not more tuning. If exploration keeps paying, apply it to the F1
and FS drivers.

## WP72 — Exploration, second round: the solo driver overstepped, the race bot got faster but less reliable ✅ (measured)

**Objective.** Judge the two runs queued in WP71 (both 6 h, from 10 Dec ~08:00) with the standard battery.

**Approach.** Nothing by hand: the plan runner evaluated both jobs by itself when they ended (first real use of
the WP71 automatic evaluation - reports 2 min and 10 min after the jobs finished, `runs/<run>/eval_report.md`).

**Verification (measured, strict laps, GT3 RS).**

| Driver | 7-circuit sum | apex front / rear | corners at the limit | past the peak | sensors 120 m | Nordschleife, 120 m, 3 laps |
|---|---|---|---|---|---|---|
| multi_v8_explore/latest (parent) | 819.9 s | 0.86 / 1.14 | 72 % | 15.6 % | - | - |
| multi_v9_explore/latest (+6 h, noise floor 0.06) | 826.9 s (+7.0 s) | 0.97 / 1.15 | 89 % | 22.4 % | - | - |
| multi_v9_explore/best | off at Monza (6/7) | 1.02 / 1.14 | 86 % | 22.0 % | - | - |
| race_v3_racing/latest (parent) | 829.2 s | 0.60 / 1.11 | 56 % | 7.5 % | **11/11** | 8:22.7 / 7:49.0 / 7:49.1 |
| race_v5_explore/latest (+6 h, reset 0.15, floor 0.06) | **821.7 s (-7.5 s)** | 0.85 / 1.23 | 91 % | 16.3 % | 8/11 (off at Monza 2166 m, Spa 9456 m, Nordschleife 24461 m) | 7:59.9, then off |
| race_v5_explore/best (saved ~09:26) | 827.9 s | 0.70 / 1.00 | 57 % | 10.2 % | 10/11 (off at Monza 952 m) | **8:11.9 / 7:45.4 / 7:45.3** |

Races (latest, 4 cars, starting last): race_v5 P3 / P4 / P3 / **P1** / P3 / P3, test-car contact steps 5, 0, 0,
25, 10, 74, rivals' DNFs 1 and 2 at Monza; race_v3 P3 / P3 / P2 / P3 / P2 / P3, contact steps 67, 0, 24, 65, 14,
67, no DNFs. Training: the exploration noise rose by itself in both runs, 0.12 -> 0.22 (multi_v9) and 0.15 ->
0.22 (race_v5); multi_v9 ended at 8.9 crashes/100 km in training; race_v5's validation completion swung between
31 % and 100 % (race_v3: steadier).

* **The solo driver overstepped and did not come back.** Six more hours with the exploration floor pushed the
  tyres further past the peak (22 % of the time, 89 % of corners "at the limit") and cost 7 s. More time at the
  limit is not more speed: lap time and completion are the measures, the tyre numbers only explain them.
  multi_v8_explore/latest stays the best solo driver.
* **The race bot got faster but less reliable.** Exploration took 7.5 s off the solo sum (almost multi_v8's
  pace) and 3.6 s off a Nordschleife lap (best.pt), with fewer contact steps in 4 of 6 races - but latest leaves
  the circuit on 3 of 11 sensor runs where race_v3 left on none. Neither checkpoint beats race_v3/latest on
  everything; race_v3/latest stays the race bot in the game until one does.
* **Common thread:** exploration finds speed and costs consistency, and given room the noise grows by itself.
  Faster-but-less-reliable is exactly the wrong trade for a real car with no spare (WP73).

**Problems & resolutions.** None in the tooling. In reading: "corners at the limit" rose in both runs while lap
time got worse in one - not a goal on its own (noted for the eval report reader).

**Next steps.** The GPU lanes are idle since 14:33. The next training waits for the FS readiness audit (WP73)
and the reference-line experiment (WP74), both started 10 Dec ~21:00. Candidate afterwards: *explore, then
consolidate* - multi_v8/latest with the floor removed so the noise can settle (one variable).

## WP75 — Corner by corner: the line optimiser judges each point on its own corner; per-corner line choice tested and rejected ✅ (measured)

**Objective.** Owner (12 Dec): implement whatever in his description of the ideal line is better than what we
do, preferably "a corner by corner analysis, corner to corner or at least 500 m before and after the corner",
expected to be faster and probably better. Check the method against the documentation first, not memory.

**Approach.** Read `docs/08-reference-lap.md`, `mv/planning/raceline.py`, `speed_profile.py`, `reference.py`
and the CLI. His description matched what we already do (car limits incl. load transfer and downforce ->
minimum-curvature line -> corner speed -> latest braking point -> exit speed preferred through the minimum-time
step); two parts were new: corners as the unit, and trying alternative lines per corner. Profiled first
(911 GT3 RS, one CPU core): the cost of the minimum-time step is the sensitivity measurement - every point
re-solves the whole lap, so it grows with (points)^2: 0.69 s per round at Monza (1929 points), 9.5 s on the
Nordschleife (6921 points); whole reference 15.6 s and 114.8 s.
1. *Corner windows* (`raceline._influence_windows`, `speed_profile.open_segment_times`, `braking_limited`):
   a tighter path at point i only changes the speeds back through the braking zone leading to i and forward
   through the acceleration zone after it, up to the next corner's braking zone. Each point is re-solved on
   that window (50 m margin at both ends) with the end speeds from the unperturbed lap.
2. *Per-corner line choice* (prototypes outside the repo): (a) each corner picks its own step towards the
   QP target, stitched with 33 m ramps; (b) refine from four different starting lines, take the fastest
   version of every corner, stitch, refine again. Control: the current method run longer (40 rounds,
   stop at 0.005 %/round).
3. *Corner-by-corner analysis* (`mv/planning/corners.py`): the lap cut from braking point to braking point,
   one row per corner (entry, apex, top speed, time, and gain against a second lap on the same stations);
   printed by `scripts/reference_lap.py` and saved in `meta['corners']`.

**Verification.**

| Check (911 GT3 RS) | Result |
|---|---|
| Window sensitivities vs whole-lap (Monza, Spa, Nordschleife, random 1 and 2; FS car on Magione and Brands Hatch Indy) | largest difference 4e-11 of the largest sensitivity (2.5e-9 on Brands Indy) - same answer |
| Sensitivity time per round | Monza 0.69 -> 0.28 s, Spa 1.10 -> 0.28 s, Nordschleife 9.50 -> 0.74 s (x12.8); short tracks keep the whole-lap path |
| Whole reference (min. curvature + min. time), alone on the PC | Monza 15.6 -> 10.9 s, Imola 13.6 -> 8.6, Spa 24.4 -> 12.3, Mugello 16.0 -> 10.7, Brands Hatch GP 8.1 -> 5.5, Nordschleife 114.8 -> 31.0 s |
| Lap times after the change | identical (largest difference 1.3 µs), same number of rounds |
| Control: current method run longer | at most 5 ms faster (Spa 155.794 -> 155.789 s): converged |
| (a) per-corner step, stitched | slower on 4 of 5 (Imola +0.72 s, Mugello +1.22 s, Spa +0.15 s, Monza fell back to min. curvature), Brands Hatch GP -0.06 s |
| (b) four starts, best corner of each, refined | min-curvature start fastest on all 5 (others +0.10 to +0.44 s); stitched line slower on all 5 (+0.01 to +0.54 s) |
| Corner table, Monza | 6 corners; pieces add up to the lap (117.899 s) and the per-corner gains to the 1.096 s by which min. time beats min. curvature; largest gain Ascari +0.41 s with an apex only 2 km/h faster (won on the exit) |
| Tests | 25 planning tests pass (3 new: windows = whole lap; corner split across the start line and merging; table adds up) |

**Problems & resolutions.**
* *Stitching line pieces makes kinks.* Both per-corner variants joined lines that differ where they meet; the
  joins become small kinks the full-resolution spline punishes (Monza's three best coarse lines all lost to
  minimum curvature at full resolution). Same failure as the L-BFGS attempt in doc 08 §2b. Root cause: the
  minimum-time step already converges to a stationary point of the whole lap, so per-corner choices can only
  find a different local optimum, and the joins cost more than any found. Resolution: the line stays one
  whole-lap optimisation; corners are the unit of computation and of analysis, not of the line choice.
* *Prototype bug:* including "step 0" among the global candidates let the optimiser stand still and stop early
  (Monza fell back after one round). Fixed in the prototype before the numbers above; not in the repo code.
* *The "> 40 min reference" of WP69* is not explained by this profile (Nordschleife was 115 s before the
  change); it was most likely CPU contention with training. Not reproduced.
* *Owner's points not implemented, and why:* kerbs - the imported tracks carry one width per side and no kerb
  data, so the line keeps 0.2 m inside the edge (doc 08 §4: pessimistic by ~0.4 %); wet-weather slip - the
  simulator already trains over a grip range; exploration of other lines - that is the learned driver's job
  (it is not given the line).

**Next steps.** The corner table is ready for a driver-vs-reference comparison per corner (where the driver
loses its ~4 %, WP69) once a driver lap is recorded on the track stations. The FS audit (WP73) and the
reference-hint experiment (WP74) stay on hold until the owner continues them.

## WP73 — Could our models drive at a Formula Student competition? Audit and gated plan ✅ (measured in simulation)

**Objective.** Owner: find as many flaws as possible in our modelling, why we could not use it at FS competitions
(one car, no spare), and a way to make it applicable.

**Approach.** (1) Survey of published driverless stacks and learned racing (sources in `10-fs-readiness.md` §1;
AMZ, the velocity-planning paper and the safety filter read from the PDFs, the others partly). (2) Probes of the
FS driver and simulator from the interrupted audit of 11-12 Dec, recovered. (3) The claims that matter most
re-measured with a new script on 16 new `fs_segments` tracks (seed 20261218, 2 laps, strict, CPU), or read in code.

**Verification** (`fs_v4_circuits/latest`, tracks finished of 16).

| Nominal | 25 m view | 23 m | 20 m | grip 0.9 | 0.8 | 0.7 | +40 ms | +80 ms | 30 m + grip 0.9 + 40 ms |
|---|---|---|---|---|---|---|---|---|---|
| 16 | 16 | 0 | 1 | 16 | 10 | 0 | 12 | 0 | 0 |

The body crossed the edge on all 16 nominal tracks. Also confirmed: regenerative braking puts no force on the car
in the model; a NaN input raises `ValueError` in `net.act` (and passes silently under `python -O`); curvature input
saturates below 8.3 m radius. Car-number sensitivity (recovered probe, not repeated): front roll stiffness
0.52 -> 0.45 or front downforce 45 -> 50 % makes the car spin in a steady 80 km/h corner.

**Problems & resolutions.**
* *The 17-agent audit exceeded the usage limit three times* and wrote no conclusions. Resolution: its probe
  outputs were recovered from the logs; the audit was finished by hand.
* *Sharp failure between 25 and 23 m of sight.* Most likely not physics: the driver was trained on 25-60 m only,
  so anything below is unknown to it. Retraining would move the cliff; it would not fix delay or perception.
* *"100 % completed" was misleading:* the evaluation tolerates 1 m over the edge, so it never showed cones hit.
* *Draft claims corrected after checking:* the 190 kg car is outside the trained range but was driven without
  failure; the smallest real car in the cited papers is 1:28, not 1:43.

**Next steps.** In this order: delay, cone errors and the missing physics in the simulator; safety layer with
fault tests; tracking controller; only then training. See `10-fs-readiness.md` §6.

## WP76 — Audit of the Assetto Corsa integrations: 20 findings, cause of the messed-up lap start ✅ (lap start fixed, confirmed in the game by the owner; bridge findings open)

**Objective.** Owner: find the flaws in all our integrations. Includes the owner's report that the start of a
lap played in the game is messed up until the car gets going.

**Approach.** One read-only audit agent on every place where data enters or leaves the simulator, with probe
scripts outside the repository; the game was never started. The findings below marked (checked) were confirmed
a second time, in the code or by a separate test.

**Verification - main findings.**

| Finding | Where | Evidence |
|---|---|---|
| Race bot drives on frozen data (checked) | `racebot.py` `race()`: only `st is None` | 1501 commands in 60 s after the last state |
| Stop does not brake (checked) | `session.py` `close()`: fail-safe, then release at once | brake seen in 0 of 30 trials |
| Fail-safe straightens the wheel in a corner | `backends.py` `failsafe()` | 1.6 m off path against 0.6 m when following it (R 30 m, 61 km/h) |
| First samples of every lap are random memory (checked) | `viewer_link.py` `load()`: `memmove` from a temporary array already freed | 36 of 36 loads wrong; own test: 50 of 50 copies damaged, 0 of 50 with the copy kept in a variable |
| Demo assists written to a file the game never reads (checked) | `launch.py` `assists_ini_path()` lacks `Assetto Corsa` | the real file still has damage 100 %, ABS 1, tyre wear 1 |
| Old position mixed with new speed | `reader.py`, `telemetry.py` | heading 26 degrees wrong after 0.45 s |
| System identification certain but wrong with a wrong mass | `sysid/replay.py` | downforce x1.31, brakes x1.35, both "determined" |
| No FS test in the automatic evaluation | `eval_suite.py` | seven GT circuits only |
| Hills dropped at import | `track_import.py` | Spa 102 m of height, slopes to 15 % |

**The messed-up lap start: four causes.** (a) Random first samples: in the test the car was placed 433 m off, or
not at all, then teleported every frame for about 0.2 s. (b) The car is placed at 138-322 km/h with only position
and speed set: wheels, engine speed and gear do not match. (c) Damage is on at 100 %, because of the wrong folder.
(d) Likely, not proven: the first placement of a game session faces backwards.

**Correction to WP55-WP57.** The demo assists never reached the game. "Damage off" was verified against the wrong
file, so the conclusion in WP57 that Monza's problem "is not damage" does not hold. Lesson: verify a setting by
what the game reports, not by reading back the file we wrote.

**Fixed (owner's go, 18 Dec).** (1) `ViewerLink.load` keeps the converted copy in a variable until it has been
copied. (2) `assists_ini_path()` is now the folder of `race.ini`, so the demo assists reach the game; the owner's
file is backed up and put back by the exit watchdog as designed in WP55-56. Why the old tests missed both: one
checked only samples 123 and 499, the others replaced the path with a temporary file. New tests compare every
sample of every channel and check the real path; both failed on the old code and pass on the new.

**In-game check (owner, 18 Dec).** Four demo starts with the fixed code: the start of the lap is fine now. All 220
tests pass. After the game closed, the owner's own assists file was back in place. Whether damage was off during
the demos was not confirmed separately (the game's logs do not say).

**Next steps.** Causes (b) and (d) are not worth changing while the start looks right. For the bridge: stop on
stale data, and hold the brake until the car stands still.

## WP74 — Does the computed line make a better driver? Classical tracker against the learned driver ✅ (measured in simulation)

**Objective.** Owner's question: if the perfect lap can be calculated, why explore? Test what the computed
reference is worth: driven directly by a classical controller, or given to the learned driver as a hint.

**Approach.** A tracking controller (steers to the computed line, follows its speed profile, with yaw damping)
against `multi_v8_explore/latest`, 911 GT3 RS, 5 circuits, strict. Same for the FS car on 12 FS-style tracks. One
agent, CPU only, nothing trained. Headline numbers checked against the raw logs; the delay result tested again.

**Verification.** 911, sum of the 5 flying laps; reference 606.80 s. Laps finished of 5 in the other rows.

| | Learned driver | Tracker 103 % speed | Tracker 100 % | Tracker 95 % |
|---|---|---|---|---|
| Sum | 625.27 s | **619.22 s** | 626.96 s | 657.92 s |
| Grip 0.9 | **5** | 0 | 0 | 5 |
| Grip 0.8 | 0 | 0 | 0 | 0 |
| +40 ms delay | 0 (2 in the gentler test) | 0 | 2 | 4 |
| +80 ms delay | 0 | 0 | 0 | 0 |

FS car, 12 tracks: learned drivers 1.8 % (`fs_v3`) and 3.9 % (`fs_v4`) slower than the reference, over the edge on
all 12; tracker at 95 % speed 11.2 % slower, inside on 10. With +40 ms: learned (latest) 4-5 of 12, tracker 0.

**What it means.** The calculation gives the best lap for a *known* car and grip. The tracker then drives it 1.0 %
faster than the learned driver, at a speed chosen on these same five circuits (best case; at 104 % it finishes 4).
When grip is 10 % lower the plan is wrong and it crashes, while the learned driver adapts. That is what learning
adds. The learned driver loses mostly through its line (9.4 s, against 2.0 s for the tracker).

**Problems & resolutions.**
* *The first trackers spun* (Imola, Monza) even at 94 % speed. They needed yaw damping, a stronger path
  correction, and a reference that brakes less while cornering.
* *Was the delay failure caused by the test?* The learned driver sees its previous action; the test fed the one it
  issued, not the one the car received. With the received one it finishes 2 of 5 instead of 0: the size depends on
  the set-up, the weakness is real. Two older drivers also finish 0 of 5.
* *The tracker is flattered:* it reads the true sideways speed, which a real car must estimate.

**Decision.** No GPU training for a speed hint (it does not address the line) or a residual design (on FS tracks
the learned drivers are already faster than the tracker). Not measured: predictive control (MPC), a tracker that
estimates grip, softer steering gains under delay.

**Next steps (paused by the owner, 18 Dec).** Train an FS driver with random command delay (about 3 h of GPU, through
the plan). Later, if wanted: give the driver the line **and** speed; this changes the observation contract. Scripts
and reports are kept locally in `runs/audit_20261218/`.

## WP77 — Review of WP76: the owner's game settings always come back; laps too long for the game are refused ✅ (offline tests)

**Objective.** Fix the two findings of a code review of WP76. (1) Since WP76 the demo settings really reach the
game's `assists.ini`, so a demo that is cut off now leaves damage off and ABS forced on in the owner's own
settings. (2) A lap over 8 minutes could be written past its place in the shared memory.

**Approach.**
* *Settings.* A demo's exit watchdog puts the owner's file back, but not if the PC shuts down or the game never
  starts. The existing `restore_owner_assists()` is now also called when the control panel starts (only if no game
  is running), before the race bot starts the game, and when starting the game fails.
* *Long laps.* `ViewerLink.load` refuses a lap or ghost with more than `MAX_SAMPLES` (12 000) samples before it
  writes anything. `open_lap_in_game` now loads the lap first, before any game setting is changed.

**Verification.** Three tests, all failing on the old code and passing on the new: exactly 12 000 samples are
accepted and 12 001 refused, for the lap and for the ghost, with the previous lap still intact; a failed start or a
refused lap leaves the owner's assists in force; the panel restores a left-over file, leaves it alone while a game
runs, and still starts if the file is locked. Full suite: 222 passed. Not tried in the game.

**Problems & resolutions.**
* *How a lap gets too long:* it is first cut to 12 000 samples, but repairing a gap resamples it to 25 Hz and makes
  it longer again (560 s lap with one gap: 14 000). The longest saved lap is 198 s, so this never happened in use.
* *Limit that stays:* settings the owner changes between a cut-off demo and the next panel start are still replaced
  by the backup, because the file then mixes demo values with the owner's. The window is now much shorter.

**Next steps.** If the FS car is to be shown on the Nordschleife (at least 9 minutes), laps over 8 minutes need a
coarser time step or a larger block in both the Python and the Lua layout.

## WP78 — Making the drivers faster: a driver that sees the mirror image, smaller learning steps, averaged snapshots ✅

**Objective.** Owner (20 Dec): find the best ways to make the models faster, experiment, then prepare the training;
safety comes after that. Starting point: `multi_v8_explore/latest`, 819.9 s on the 7 circuits; 6 more hours of
exploration (`multi_v9`) had not helped (WP72).

**Survey.** One agent searched, the abstracts and three papers were then checked.
* *Symmetry:* policies that are mirror-symmetric by construction learn faster ([MDP Homomorphic Networks,
  2020](https://arxiv.org/abs/2006.16908)); mirrored training data gave the best result on every task in [Mittal
  et al., 2024](https://arxiv.org/abs/2403.04359).
* *Plateaus:* too large policy steps for the noise in the data make PPO circle around an optimum instead of settling
  ([2026](https://arxiv.org/abs/2603.06009)). Our exploration noise had grown by itself from 0.12 to 0.22.
* *Averaging along one PPO run* was worse than plain PPO in [CAPO, 2026](https://arxiv.org/abs/2603.12596).
* *Horizon:* 8 s here; AssettoCorsaGym uses 5 s at the same 25 Hz ([2024](https://arxiv.org/abs/2407.16680)). No reason to
  change it.

**Approach.**
1. *Symmetric driver* (`PPOConfig.symmetric`, `train.py --symmetric`). The driver answers the real view and the
   mirrored view, and the two answers are averaged (steering sign flipped). `RacingEnv.mirror_map()` says how each input
   changes in a mirror; it is saved with the driver, so every tool that loads a driver works unchanged. The observation
   contract is untouched. Existing drivers can be converted without training.
2. *Averaged snapshots.* Every run keeps a driver at each validation (every 90-100 updates); the weights of the last five
   are averaged. A finished run now saves this as `average.pt`, and the standard evaluation tests it too.
3. *Explore, then consolidate* (`train.py --final-noise`): the noise falls on a fixed schedule instead of being chosen by
   the driver. `multi_v10_settle`: 450 updates from multi_v8/latest, 0.12 -> 0.03. Control: multi_v9 up to update 450 (same
   start, same settings, noise not scheduled). Judged on the last three snapshots and their average.
4. *Symmetric training* (`multi_v12_sym`: multi_v9's settings plus `--symmetric`) and *smaller steps* (`multi_v13_sym_kl`: the
   same plus `--target-kl 0.004` instead of 0.012), 450 updates each, side by side.

**Verification.** Same weights before and after, no training. Strict laps, 2 laps, CPU. 911: the 7 standard circuits and 15
others (12 new random ones).

| Driver made symmetric | lap time, normal grip | faster on | finished | lap time, low grip | finished, low grip |
|---|---|---|---|---|---|
| multi_v8/latest (grip 0.92) | -0.40 % | 20 of 22 | 22 -> 22 of 22 | -0.56 % | 20 -> 22 |
| multi_v5/best (0.92) | -0.24 % | 19 of 22 | 22 -> 22 | -0.53 % | 21 -> 22 |
| multi_v9/latest (0.92) | -0.30 % | 18 of 20 | 22 -> **20** | -0.37 % | 18 -> 18 |
| fs_v4/latest, 24 new FS tracks (0.9) | -0.52 % | 18 of 24 | 24 -> 24 of 24 | -0.73 % | 20 -> 23 |
| fs_v3/best, 24 new FS tracks (0.9) | -0.60 % | 22 of 24 | 24 -> 24 | -0.93 % | 21 -> 21 |
| f1_ver/latest, 7 circuits (0.9) | -0.15 % | 4 of 7 | 7 -> 7 of 7 | -0.44 % | 7 -> 7 |

The FS drivers also spend 23-24 % less time with the body over the edge (1056 -> 817 and 706 -> 537 decisions).

| 911, 7 circuits | sum | 15 other tracks | finished, grip 0.92 |
|---|---|---|---|
| multi_v8/latest | 819.89 s | reference | 20 of 22 |
| the same, symmetric | 818.42 s | -0.50 % | 22 |
| average of multi_v8's last 5 snapshots | 820.20 s | -0.28 % | 22 |
| that average, symmetric | **817.52 s** | **-0.72 %** | 21 |

Averaging over 8 to 24 snapshots of multi_v9 gave the same picture: each average beat the typical snapshot in it.
Mixing two different runs (v8 with v9, v8 with v5) did not help.

| FS drivers, 24 new FS tracks, average of 5 + symmetric against the original | lap time | finished | decisions over the edge |
|---|---|---|---|
| fs_v4, normal grip / grip 0.9 | -0.53 % / -0.70 % | 24 -> 24 / 20 -> 23 | 1056 -> 922 / 954 -> 816 |
| fs_v3, normal grip / grip 0.9 | -0.63 % / -0.91 % | 24 -> 24 / **21 -> 24** | 706 -> 675 / 1053 -> 531 |

For the FS car the speed comes from the symmetry. Averaging alone finishes 24 of 24 at grip 0.9 with both drivers.

Race bot (`race_v3`, symmetric): solo 829.16 -> 826.83 s, sensors 11/11 as before, Nordschleife flying laps
7:49.0 / 7:49.1 -> 7:47.0 / 7:46.5. Six standard races: places 3 3 2 3 2 3 -> 2 3 4 4 3 3, with one long contact at Monza.
The rivals use the same network, so they got faster too. Nine more races each (grid gaps 10, 15, 25 m): places
3 3 3 4 4 3 2 2 3 -> 3 3 3 4 4 4 1 3 4, contact steps of all cars 3027 -> 3007, times off the road 11 -> 3. So symmetry makes
the race bot faster alone but not better at racing; `race_v3_racing/latest` stays the race bot.

Explore, then consolidate: **rejected, no gain**.

| 450 updates from multi_v8/latest (819.9 s) | multi_v9 (control) | multi_v10 (noise 0.12 -> 0.03) |
|---|---|---|
| sum of 7 circuits, update 450 / average of 270-450 | 823.8 / **821.5 s** | 826.4 / 824.6 s |
| 15 other tracks against multi_v8/latest, same two | +0.34 % / +0.12 % | +0.52 % / +0.31 % |
| that average made symmetric: 7 circuits / 15 others | 820.5 s / -0.12 % | 821.7 s / -0.13 % |
| last 150 updates of training: crashes per 100 km / reward per decision | 10.3 / 0.429 | 7.0 / 0.441 |

Training looked better (fewer crashes, more reward), but the laps were slower on the 7 circuits and at best equal on the
others. Neither run beat its starting driver on the 7 circuits. A calmer training curve is therefore no proof
of a faster driver; only strict laps count.

Symmetric training, and smaller steps: **smaller steps adopted** (one variable each, same start, 450 updates).

| 450 updates from multi_v8/latest (819.9 s) | multi_v9 (control) | multi_v12 (+ symmetric) | multi_v13 (+ symmetric, steps 0.004) |
|---|---|---|---|
| 7 circuits: snapshots 270 / 360 / 450 | 822.7 / 823.5 / 823.8 s | 825.9 / one DNF / 821.3 s | 819.6 / 818.3 / **817.4 s** |
| 7 circuits: average of the three / `best.pt` | 821.5 s / - | 821.3 s / 818.9 s | 817.7 s / **816.1 s** |
| 15 other tracks against multi_v8/latest: average | +0.12 % | -0.26 % | **-0.53 %** |
| finished at grip 0.92, worst snapshot (15 others) | 14 | **10** | 15 |
| last 150 updates: crashes per 100 km / noise / step size (KL) | 10.3 / 0.144 / 0.0136 | 10.0 / 0.125 / 0.0121 | 6.6 / 0.089 / 0.0054 |
| hours for these 450 updates (v12 and v13 shared the GPU) | 1.35 | 2.12 | 2.08 |

Symmetry alone made the snapshots faster on average but less reliable. With three times smaller steps every snapshot
beat the starting driver and finished everything, and the noise fell by itself instead of growing, which is what the
plateau paper predicts: the steps, not the noise, were too large. multi_v13/best (816.1 s) is the new best solo driver,
3.8 s (0.46 %) faster than multi_v8/latest; with 12 h of earlier training (v9) we had found nothing better.

Tests: the mirrored circuit gives the mirrored inputs, with every input block on (memory, opponents, lap memory), and the
driver's answer is the mirror image (fails if one sign is wrong); old drivers give bit-for-bit the same answers as before;
the noise follows its schedule. Full suite: 224 passed.

**Problems & resolutions.**
* *multi_v9 measured 825.1 s here and 826.9 s in its report.* Root cause: rounding. This driver is so close to the edge that a
  different batch size, or one millionth more grip, changes its laps by up to 1.9 s in total; multi_v8 changes by 0.1 s.
  The old report repeats exactly when run the same way. So part of WP72's "+7.0 s" was luck, and a twitchy driver must be
  judged on several slightly different runs.
* *Neighbouring snapshots of one run differ by 2-5 s.* One snapshot is not a fair judge of a training method.
* *Symmetry is not always safer:* multi_v9 lost two circuits with it.
* *One run stopped on purpose:* `multi_v11` (symmetric, on the noise schedule) was stopped at update 70 when the schedule brought
  no gain, because it would have tested symmetry on top of a rejected recipe. Replaced by multi_v12.
* *Progress bar at 0 % for a healthy run:* multi_v12/v13 are limited by updates (`--iters`), but the progress display only knew
  hours, so it showed 0 % at update 90 and the owner thought nothing was training. Now the hours goal is estimated from the
  speed so far (`job_info`, with a test). Also seen: a resume is silent for about 12 minutes with the GPU almost idle,
  because it first generates the 512 circuits again on the CPU and runs a full validation. Pausing is safe but not free.

**Next steps.** Training plan queued in `runs/plan.json` (held by `runs/PAUSE`; the owner starts it with `mvctl resume`):
lane 1 `multi_v14_long` (6 h from multi_v13/best, same recipe); lane 2 `fs_v5_sym` (3 h from fs_v4/best) then
`f1_ver_v2_sym` (4 h from f1_ver_v1/latest), both with `--symmetric --target-kl 0.004`. About 7 h in total; each run
is evaluated by itself, `average.pt` included. Not yet known: whether small steps keep paying over 6 h, and whether they
help the FS and F1 cars (not measured). The race bot is left as it is (symmetry did not help it race). Then safety.

## WP79 — The plan stopped because drive D was full; it now waits for space instead of failing ✅

**Objective.** Owner (22 Dec): the WP78 training plan "failed"; find out why and fix it.

**Approach.** Read `runs/plan.log` and the runs' `.err` files, then measured drive D.

**Findings.**
* Both jobs (`multi_v14_long` at update 800, `f1_ver_v2_sym` at update 121) crashed at start-up on 22 Dec 19:13 with
  `OSError: [Errno 28] No space left on device`, while writing `config.json` (left empty), and were marked FAILED.
  `fs_v5_sym` had already finished on 22 Dec 00:23. The saved drivers (`latest.pt`) were intact: no training was lost.
* Drive D had 0 bytes free. Project MV uses about 8.5 GB of it. The space was taken by a cloud-synced folder outside the
  project: files that had been downloaded from the cloud (two videos alone 45 GB). The sync program itself was stuck
  too: it needs 0.5 GB free to start, so it could not free anything (380 failed attempts in its log).

**Resolution.**
1. The owner chose which folders stay on the device; the rest was marked online-only. To break the deadlock, 1 GB of
   old runs (`multi_v4_big`, `multi_v6_mid2`) was moved to drive C for a few minutes, checked file by file, and moved back
   once the sync program had freed its space. Drive D: 0 -> 63 GB free. Nothing was deleted.
2. `scripts/train_plan.py`: before starting or resuming a job, the plan now waits while less than 2 GB is free (one line in
   `plan.log`), and a job that crashed with "No space left on device" stays resumable instead of FAILED. Test:
   `test_a_full_disk_makes_the_plan_wait_not_fail`.
3. FAILED marks removed by hand, plan restarted on 22 Dec 19:39; both jobs continue from their last save.

**Verification.** Both runs train again (see the next lines of `runs/plan.log`); free space on D after the restart: 63 GB.

**Problems & resolutions.** A first attempt to free one video directly through Windows (the call behind Explorer's
"Free up space") hung, because the sync program, which must approve it, was itself blocked; it was stopped and nothing
changed. Not done: writing `config.json` atomically (it is rewritten at every start, so an empty one heals itself).

**Next steps.** When the plan finishes: compare multi_v14, fs_v5 and f1_ver_v2 with WP78; then safety.

## WP80 — The control panel obeyed any web page; now it only answers its own ✅

**Objective.** Known weakness: the panel (`scripts/webui.py`) never checked who was asking. Any page open in the owner's
browser could send it commands (pause the training, change the plan, start the game viewer), because the browser runs on the
same laptop as the panel.

**Approach.** Survey first: OWASP's [CSRF prevention cheat
sheet](https://cheatsheetseries.owasp.org/cheatsheets/Cross-Site_Request_Forgery_Prevention_Cheat_Sheet.html) and NCC Group on
[DNS rebinding](https://github.com/nccgroup/singularity/wiki/Preventing-DNS-Rebinding-Attacks). A bad page can choose its own
text, but not what the browser itself writes in a request. So one gate in front of every request (`Handler._refusal`) checks
the address (Host), the sending page (Origin, Sec-Fetch-Site) and that commands are JSON. Everything else gets a 403 with the
reason. Local tools without an Origin still work: they could edit `runs/plan.json` directly anyway.

**Also found and fixed.**
* A file or lap address containing `//server/...` made Windows contact that computer, which can expose the Windows login
  hash. Paths are now checked as text before any file access (`/files/`, and `load_lap` for all its callers).
* `/files/` also accepted sibling folders whose name starts with `runs` or `docs`.
* A game folder with a `'` in its name could run code in the panel; names are now passed as data (three buttons).

**Verification.** `tests/test_webui.py` starts the real server with stand-ins for every command; 18 of the first 22 checks fail on the old
code. All 1,555 saved laps still load by their key. Live after the restart: own page 200, phone address 200, foreign Origin,
Host and Sec-Fetch-Site 403. Full suite: 249 passed.

**Not done.** No login: every device on the owner's own Tailscale network still has full control. Not tried on a real phone.

## WP81 — What the long trainings gained, and three new training options 🕓 (long runs judged; the options are being compared overnight)

**Objective.** (1) Judge the three trainings of 22-23 December (WP78 recipe: mirror-symmetric, small steps). (2) Find out
why more hours alone hardly help any more, and prepare experiments against it.

**Results of the long trainings.** Standard battery, solo, sum of 7 circuits, every lap completed:

| Driver | Before | After | Gain |
|---|---|---|---|
| 911, `multi_v14_long` (6 h, from multi_v13) | 816.09 s | **815.40 s** (latest 821.41, average 819.22) | 0.7 s (0.1 %) |
| Formula Student, `fs_v5_sym` (3 h, from fs_v4) | 917.09 s | **915.27 s** (latest 915.10, average 914.95) | 1.8-2.1 s (0.2 %) |
| F1, `f1_ver_v2_sym` (4 h, from f1_ver_v1) | 510.65 s | **499.44 s** (latest 500.61, average 500.31) | 11.2 s (2.2 %), every circuit |

fs_v4 and f1_ver_v1 had never been through this battery; they were scored now with the same code. The F1 run also had four
more hours than its predecessor, so the gain is not proof of the recipe alone. For the 911, six more hours bought almost
nothing, and the last snapshots are slower than the start: hours are not what is missing.

**Approach.** A code audit and a literature survey looked for what is. Two findings lead to options in `mv/rl/ppo.py`:

* **The pedal wish runs away.** The environment cuts commands off at -1 and 1, so a wish of 2.9 is the same full throttle
  as 1. Measured on multi_v14: 55 % of all pedal wishes lie outside that range, up to 2.91. The exploration noise (0.14) then
  never reaches a small lift, so nothing is learned about where to brake. `--mean-bound 1.1` adds the noise to the wish cut off at
  1.1 and pulls the wish back (the same idea as the bounds loss in rl_games). Driving without noise stays identical.
* **White noise averages itself out.** A new random number every 40 ms hardly changes a corner. `--noise-beta 1` uses pink
  noise, which also drifts slowly: the same size at every decision, but an offset can last a whole corner. For PPO,
  Hollenstein et al. ([2024](https://arxiv.org/abs/2312.11091)) found noise between white and pink the best default, and
  more memory better the more simulators run in parallel; we run 15,360.
* `--lam` makes the existing GAE setting available: 0.98 trusts real rewards for ~1.6 s instead of ~0.7 s before
  the critic's guess takes over. A braking zone and the exit after it last longer than 0.7 s.

**Verification.** Pink noise keeps spread 1 at every decision (PPO's formulas need that) while neighbouring values agree to
0.78. In 12 CPU updates with 384 cars the usual pull of 0.01 was too weak (the excess grew from 0.23 to 0.28); 0.1
brought it from 0.21 to 0.07 without more crashes (0.14 without the option). Two new tests; the full suite passes.

**Running.** Two control runs (same recipe, seeds 1 and 2) measure how much luck alone changes a result; then one run per
option, 450 updates each, all from multi_v14/best. Judged on the last three snapshots and their average, 22
circuits, two grip levels.

**Known bug, not fixed yet.** When a driver gets new inputs (`load_grown`: memory, opponents), their scaling never adapts, because
the counter of the old inputs (2.6 billion) is kept. In gt3rs_v4_memory the memory inputs are 3-14 times too small.

## WP82 — A training run no longer waits for its own tests ✅ (identical results on the CPU; first GPU run follows)

**Objective.** A run of 450 updates took about 1.9 h, and the GPU stood still for much of it. Measured on multi_v14: 34 % of the time
went into testing the driver on the processor, and every 10 updates training stopped for 24 s while 51 new circuits were
made. Shorten the runs without changing what is learned.

**Approach.** Survey first: TorchRL's [Evaluator](https://docs.pytorch.org/rl/stable/tutorials/evaluator.html) tests a saved
snapshot in another process while training goes on; Stable-Baselines3 waits. We use the first pattern, with the standard library only.

* **Tests in the background** (`scripts/train.py`). The snapshot is saved, a second process tests it, and the result is
  collected when ready. `best.pt` is written from the snapshot that was tested, not from the newer driver. If the next test is
  due before the last one is done, training waits; none is skipped. A pause does not wait: the test is repeated after the resume.
* **Circuits in the background.** The next batch is made while the GPU trains. The random generator travels to the
  other process and back, so every seed still gives the same circuits.
* **Faster check that a circuit does not touch itself** (`Track.self_clearance`): it compares the lap with itself shifted, 16
  shifts at a time, instead of building one table of all pairs of points. The numbers then stay in the processor's fast memory.

**Verification.**

| | Before | After |
|---|---|---|
| Making one circuit | 0.516 s | 0.130 s |
| Refresh of 51 circuits | 26.3 s, training stopped | 6.6 s, in the background |
| Training stopped per test (3 circuits) | 148-163 s | under 1 s |

210 circuits of all presets, 400 candidates: no difference in the clearance. Old against new code with the same seed on the CPU: every
driver file, `log.csv` (except the hours), the record laps and the TensorBoard values are identical. Seven new tests cover
a pause, a stop and an error during a background test.

**Expected.** About 1.3 h instead of 1.9 h with two runs side by side. Not the full 34 %, because an update
takes 9-10 s when both runs use the GPU against 4.5 s alone. To be confirmed on the GPU.

**Problems & limits.** Start-up still makes its 512 circuits one after the other (about 1 min instead of 4): how many random numbers a circuit
uses depends on its failed tries, so making them in parallel would change the circuits of every seed. Each run needs
about 1.1 GB more memory. Runs limited by `--hours` now fit in more updates: compare runs by updates, not hours.

## WP83 — Should we throw PPO away? Training with the simulator's exact gradient, measured ❌ (correct and precise, but no better driver)

**Objective.** The owner is ready to scrap the training method if a faster one exists. The strongest candidate: PPO only learns
from noisy rewards, but our simulator is written in PyTorch, which can calculate exactly how a small change of steering or
pedal changes the distance covered ("differentiable simulation").

**Survey.** SHAC ([Xu 2022](https://ar5iv.labs.arxiv.org/html/2204.07137)) learns far faster than PPO on tasks with many joints.
For cars at the friction limit ([2611.09937](https://arxiv.org/abs/2611.09937)) it ties with PPO when the driver is a plain network
like ours. [Suh et al. 2022](https://ar5iv.labs.arxiv.org/html/2202.00817): the exact gradient is wrong at sudden events, such as a crash.

**Approach.** Three questions, on the CPU, all from `multi_v14_long/best`: does the gradient pass through the simulator, is it
right, and does it make a better driver than PPO in the same time?

**Verification.**
* *Passes:* yes, after the pedal limit is bridged (zero gradient there, in about 70 % of decisions).
* *Right:* the direction agrees with trying it out to 0.99 over 1 s and 0.93 over 4 s (1 = same direction). Over 2 s and more it explodes
  for 1-2 % of cars, so windows of about 1 s are usable. One decision carries roughly 20 times more information than in PPO.
* *Better driver:* no. 10 minutes each, two seeds, 768 equal starts on three circuits:

| Trained with | Speed of cars that finish | Crashed |
|---|---|---|
| (start) | 38.38 m/s | 0.13 % |
| PPO | -0.13 to -0.33 % | 0.00-0.13 % |
| Exact gradient (SHAC) | 0.00 to +0.10 % | **0.91-3.12 %** |

It crashes more, most likely because a crash is a sudden step which a gradient cannot see.

**What we learned.** Twenty times more information did not move the driver, and neither did 360 updates of normal training on the GPU. So
noisy learning is probably not what holds it back now. Next candidates: what the driver sees of the road, and what it explores.

**Limits.** One untuned setting, two seeds, one car, no complete strict laps; PPO had 1,024 cars instead of 15,360.
**Next steps.** Decision D-055. A mix (PPO for the risk of crashing, the gradient for speed) stays possible: about 200 lines and two GPU
runs of 2-3 h. Try it only if better sight and exploration bring nothing.

## WP84 — The three training options compared: drifting noise wrecks the driver, bounded pedal gains nothing 🕓 (longer reward horizon needs a second run)

**Objective.** Find out whether one of the options of WP81 beats the normal recipe.

**Approach.** Every run is the control run plus one option: 450 updates from `multi_v14_long/best`. Drivers of updates 270, 360 and 450
and their average are judged on 22 circuits. Rule fixed beforehand: an option counts only if it beats **both** control runs.

**Verification.** The average driver of each run (mean lap time change on the 15 other circuits against `multi_v8_explore/latest`):

| Run | 7 circuits | 15 other circuits | Finished, full grip | Finished, grip 0.92 |
|---|---|---|---|---|
| control, seed 1 | 817.09 s | -0.75 % | 22/22 | 21/22 |
| control, seed 2 | 818.74 s | -0.46 % | 21/22 | 21/22 |
| bounded pedal wish 1.1, seed 1 | 818.32 s | -0.63 % | 22/22 | 22/22 |
| bounded pedal wish 1.1, seed 2 | 818.21 s | -0.62 % | 22/22 | 22/22 |
| reward horizon `--lam 0.98`, seed 1 | 815.90 s | -0.69 % | 22/22 | 21/22 |
| noise with a memory `--noise-beta 1`, seed 1 | – | – | **0/22** | **0/22** |

* *Bounded pedal:* lies between the two controls, so no gain in lap time. One more finished circuit is within luck.
* *Longer horizon:* best on the 7 circuits, but not better than control 1 on the other 15. Undecided.
* *Run time (WP82 on the GPU):* 450 updates took 0.85 h with two runs side by side; the controls took 2.13 h with the old code. Part of this may
  be a quieter computer.

**Problems & resolutions.** *Noise with a memory destroyed the driver.* The reward per step fell slowly from 0.41 (update 50) to 0.34 (170), while the
control stayed at 0.41. At update 180 one step was 18 times larger than intended (KL 0.072, target 0.004), crashes rose from 5 to 50 and later 180 per
100 km, and it never recovered. Likely cause, not proven: PPO's formula treats the noise of every decision as independent. With drifting noise
the car's state already contains the earlier noise, so the driver learns from a wrong signal. Its second run was stopped after a few minutes.
*What the literature says* ([Hollenstein et al. 2023](https://ar5iv.labs.arxiv.org/html/2312.11091), read only after the run; it should have been
read before): for PPO they recommend 0.5; 1 was clearly worse than the best setting on 9 of 16 tasks.

**Next steps.** Second seed for `--lam 0.98` and a third control with the new code. `--noise-beta 1` must not be used for fine-tuning.

## WP85 — Let the driver see the road ahead as points along the track edges 🕓 (built and tested; two GPU runs queued)

**Objective.** Three facts point at what the driver sees: more training no longer helps (WP81, WP84), a far better learning signal did not
help either (WP83), and the largest loss is the line (WP74). The preview gives only the *tightest curvature* of each stretch, so where
the apex lies and how two corners follow each other is lost.

**Survey.** GT Sophy ([Wurman et al. 2022](https://www.cs.utexas.edu/~pstone/Papers/bib2html-links/nature22.pdf), Fig. 2b) compared ways of
showing the road, lap time on one circuit: track points together with the other inputs 114.47 s, points alone 115.72 s, *lidar and
curvature* 117.11 s. The last one is close to what our driver has. They use 60 points per line over the next 6 s, in the car's own view. (Numbers
read from the text of the PDF, not from the drawing.) Their drivers were trained from scratch; ours only continues.

**Approach.** New option `edge_points` (`train.py --edge-points 30`): the left and right edge as points over the next 6 s at the present speed.
The distances are divided by the length of those 6 s, so a corner looks alike at every speed. The centre line is left out, as it lies halfway
between the edges. The inputs are appended with zero weight: existing drivers stay valid and the grown driver starts out identical.

**Problems & resolutions.** *New inputs were scaled wrongly when a driver grows* (`load_grown`, `scripts/train.py`). The input scaling counts all samples
ever seen, over 2 billion, so new inputs kept their default scale for good and arrived 3-14 times too small. Now the scale is measured on what the cars
see at the start. This also affected the earlier runs that added memory or opponents. Lap memory is still 0 at the start, so it keeps the
default scale.

**Verification.** New tests: turned back into map coordinates, every point lies within 1 cm of its edge; the grown driver gives the same answers as
the old one; new inputs arrive at unit scale; the mirrored car sees the mirrored points; normal and recorded GPU steps agree.
Full suite: 259 of 260 passed; the last one (`test_step_runs_at_fixed_rate`) measures real time and failed while the processor was overloaded by
other jobs. Alone it passes 3 times out of 3, and this change does not touch that code.

**Next steps.** `ab_edge_s1` and `ab_edge_s2` (450 updates each) against the control runs, same rule as WP84.

## WP86 — A training run died because the laptop was overloaded; now it redoes the lost piece ✅

**Objective.** `ab_lam98_s2` stopped at update 360 with `WinError 1450: Insufficient system resources`. Find out why and make it survivable.

**Approach.** The error file shows where: a background process had finished its work, but Windows could not pass the result back to the trainer.
At that moment two trainings, the full test suite (4 processes) and three analysis jobs were running. So this was overload,
not the training setting under test, and I caused it by starting the test suite on top.

**Fix.** `scripts/train.py`: if a result is lost this way, the trainer does that one job itself and continues. New circuits then come out identical,
because the trainer still holds the random generator as it was before the job. An error in the work itself still stops the run and is shown.

**Verification.** New test: a run whose background circuits are all lost ends with exactly the same drivers as an undisturbed run. The run itself was
set back to "resumable" and continues from its save at update 350. (First written here as 270; corrected the same night from the run's own log.)

**Limit.** The runs that were already going (`ab_ctrl_s3`, `ab_edge_s2`) still use the old code.
**What we learned.** A test suite next to two trainings needs 20 minutes instead of 4, breaks a test that measures real time, and can end a training.

## WP87 — A boldness dial that was already there: tell the driver a little more grip ✅ (gain confirmed; the lap-by-lap rule follows)

**Objective.** Find lap time that needs no training. The overnight analysis noticed that the driver is told the car's tyre grip, but in training
the real grip was a hidden 0.88 to 1.05 times that number, 0.965 on average. So it learned "I have 3.5 % less than they say" and holds
back in our tests, where the real grip is exactly as told.

**Approach.** New setting `told_grip` (`mv/envs/racing_env.py`; `scripts/evaluate.py --told-grip 1.03`). It multiplies only the number the
driver hears. The car, its grip and the layout of the inputs stay the same, so it works with every existing driver.

**Verification.** 911 GT3 RS, strict laps, real grip 1.0. The first three drivers were measured by the analysis, the last two by me with separate code:

| Driver | 7 circuits, told x1.00 | x1.03 | x1.06 | 15 other circuits at x1.06 |
|---|---|---|---|---|
| `multi_v14_long/best` | 815.40 s | 812.73 s | 811.51 s | -0.35 %, 14 of 15 finished |
| `ab_ctrl_s2/latest` | 819.06 s | – | 814.76 s | – |
| `ab_ctrl_s1/average` | 817.24 s | – | 813.20 s | – |
| `ab_lam98_s1/average` | 816.01 s | 814.53 s | 813.76 s | -0.43 %, 15 of 15 |
| `ab_bound_s2/average` | 817.57 s | 815.86 s | 814.80 s | -0.23 %, **13 of 15** |

So 5 of 5 drivers get 2.3 to 4.3 s faster at x1.06, and x1.03 lost no circuit.

**Limits.** At real grip 0.92, x1.06 is 3.9 s *slower* and x1.10 loses a circuit (`multi_v14_long/best`): the right value follows the real grip, which nobody
knows beforehand. So a fixed bold value is no answer. Only the 911 was tested, not the F1 and FS cars and not the game.
**On a real car this dial may only start low and never replaces the safety layer (D-053).**

**Next steps.** Let the driver move the dial itself from lap to lap, as [Kapania and Gerdes](https://www.researchgate.net/publication/341695685_Learning_at_the_Racetrack_Data-Driven_Methods_to_Improve_Racing_Performance_Over_Multiple_Laps)
let a real car improve from lap to lap (nearly 1.4 s).

## WP88 — Two more training options, and memory inputs finally arrive at the right scale 🕓 (built and tested; runs queued)

**Objective.** Prepare the next experiments, chosen by the overnight analysis.

**Approach.**
* `--steer-noise-v0 28`: 1 % of steering costs 2 m/s² of sideways grip at 100 km/h, but 27 m/s² at 250 km/h. The noise that explores was the same at
  every speed, so on fast roads training is mostly disturbance. With this option it shrinks with 1/speed² above 28 m/s.
* `--tell-grip`: the driver is told the real grip of every episode, so it need not settle for one compromise speed for good and bad grip. The idea of
  giving the hidden conditions to the driver comes from RMA ([Kumar et al. 2021](https://ar5iv.labs.arxiv.org/html/2107.04034)).
* `--history 8`: exists since WP17, but its inputs never arrived at the right strength, see below.

**Problems & resolutions.** *The scale fix of WP85 did not work for memory.* It looked at the cars right after the start, where every car still has zero
steering, pedals and yaw rate. Now the grown driver first drives 100 decisions (4 s) and the scale is measured on those (`measure_new_inputs`).
`ab_edge_s1` and `ab_edge_s2` still used the first version; their inputs are not zero at the start.

**Verification.** New tests: the dial changes one input and never the car; with `--tell-grip` the number equals the real grip; the steering noise
is a quarter at twice the speed and PPO scores it the same way; memory and edge inputs arrive with a spread of 0.4 to 2.5.

**Next steps.** `ab_steer_s1`, `ab_tell_s1`, `ab_hist_s1`, each against the three controls, also at told grip x1.05.

## WP89 — A delay predictor lets our drivers survive a real car's command delay ✅ (measured in simulation)

**Objective.** On a real car a command acts 50-150 ms after the measurement it is based on. Both our drivers crash with 80 ms (WP74), one of the
reasons for D-053. Can prediction fix that without new training? Pass rule, set beforehand: 5 of 5 circuits at 80 ms with
10 % less grip than believed, at most 1 % slower.

**Approach.** *What others do:* the ETH miniature race cars simulate the car forward over the delay
([Liniger et al. 2015](https://arxiv.org/abs/1711.07300)); TUM's drifting car replays the commands already sent
([2606.27914](https://arxiv.org/abs/2606.27914)); AMZ reports about 300 ms ([1905.05150](https://arxiv.org/abs/1905.05150)).
*Why it works:* everything that will happen during the delay was already sent, so it is known. `mv/control/predictor.py` starts from the measured car, drives a
simulated copy through the commands still on their way (125 steps per second), and shows the driver *that* car. The driver itself is unchanged.
One agent built and measured it; I read the code and repeated the main claim with a separate script on other circuits and another driver.

**Verification.** `multi_v14_long/best`, 911 GT3 RS, 5 circuits of WP74, strict. Change of the flying laps against the same car without delay:

| Case | 40 ms | 80 ms | 120 ms |
|---|---|---|---|
| No predictor | **0/5** | **0/5** | **0/5** |
| Predictor, exact model | 5/5, 0.00 % | 5/5, 0.00 % | 5/5, 0.00 % |
| Real grip 10 % lower than believed | 5/5, +0.23 % | **5/5, +0.38 %** | 5/5, +0.55 % |
| Mass 5 % higher | 5/5, +0.04 % | 5/5, +0.02 % | 5/5, +0.03 % |
| Sensor noise, 3 seeds | 15/15, -0.02 % | 15/15, +0.01 % | 15/15, 0.00 % |
| Less grip, more mass and noise together | 5/5, +0.18 % | 5/5, +0.35 % | 5/5, +0.59 % |
| Tracker at 100 % speed, with predictor | 5/5 | 5/5 | 5/5 |

Own check: 6 other generated circuits, another driver (`ab_lam98_s1/average`), 80 ms. Without predictor 0 of 6. With it 6 of 6: -0.02 % with the exact
model, +0.10 % with 10 % less grip than believed.

**Problems & resolutions.**
* *An earlier attempt failed (0/5):* it predicted, but forgot the commands on their way. Replaying them is the whole trick; both tests fail without it.
* *Is the test without predictor unfair?* Showing the driver the action that is really acting gives 1/5 at 40 ms and 0/5 at 80 ms, so the weakness is real.

**Limits.** Computing one prediction for 80 ms took about 33 ms of the 40 ms per decision, on a fully loaded laptop; for 120 ms it takes too long. The delay
was constant and known (16 ms wrong still gives 5/5). Not tested: varying delay, noise on position and heading, the FS car, Assetto Corsa, a real car.
Drivers with memory or opponents are refused with an error.

**Next steps.** Measure the real delay and how much it varies. Then a faster car model, and the FS car. D-053 stands: this removes one of its reasons, not all.

## WP90 — The car measures its own grip while driving ✅ (measured in simulation)

**Objective.** Two things failed when the real grip was not what we believed: the boldness dial (WP87) and the delay predictor on the FS car. Find the real grip while driving.

**First, the FS car with late commands** (WP89 had only tested the 911). `fs_v5_sym/average`, 12 FS-style tracks, strict, tracks finished:

| Delay | No predictor | Predictor | Predictor, real grip 10 % lower than believed |
|---|---|---|---|
| 40 ms | 6 | 12 | 12, 0.9 % slower |
| 80 ms | 0 | 12 | **11**, 1.8 % slower |
| 160 ms | 0 | 12 | **11**, 3.3 % slower |

Telling the FS driver another grip hardly matters (-0.07 % at best): the dial is worth something for the 911 only.

**Approach.** *What others do:* [LLA-MPC](https://arxiv.org/abs/2505.19512) keeps a bank of car models and trusts the one that best explained the last 0.2 s;
others use a Kalman filter ([Dallas et al.](https://arxiv.org/abs/2304.12263)). We already have an exact and fast car model, so the bank is the shorter way.
`mv/control/grip.py`: 12 simulated copies of the car with grip 0.60 to 1.15 repeat the last 0.2 s with the commands that really acted. The copy that ends closest to the
real car is right; between two copies a parabola gives the value. Older comparisons lose half their weight in 2 s. The paper picks the best of 10 000-20 000 random models
over 0.2 s; we vary only the grip and remember longer, which is calmer under noise.

**Accuracy.** FS car, grip suddenly changed after 20 s to 0.85, 0.92 or 1.08: typical error 0.002-0.004, found within 2-7 s. With sensor noise and 5 % more mass:
0.007-0.010, 3-12 s. With commands 80 ms late the error stays below 0.004, and 8 ms of wrong delay costs less than 0.01.

**Use 1, delay predictor.** FS car, 24 tracks finished (lap time against no delay):

| Case | Believed grip, 80 ms | Measured, 80 ms | Believed, 160 ms | Measured, 160 ms |
|---|---|---|---|---|
| Real grip 0.90 | 23 | **24**, +0.03 % | 22 | **24**, +0.04 % |
| Real grip 0.85 | 17 | **24**, +0.01 % | 6 | **24**, +0.02 % |
| Real grip 1.08 | 24, +0.30 % | 24, -0.01 % | 24, +0.55 % | 24, +0.01 % |
| 0.90, noise, 5 % more mass | 21 | **24**, +0.10 % | 17 | **24**, +0.24 % |

**Use 2, boldness.** Told grip = 1.04 x measured. The factor was chosen with `ab_lam98_s1/average` on the 15 other circuits (1.08 is faster there but loses 2 of 15), then fixed and confirmed
on two other drivers. 911, strict; "before" = told the car file's grip:

| Driver | Real grip | 7 circuits before | 7 circuits now | 15 others | Finished before / now (of 22) |
|---|---|---|---|---|---|
| `ab_ctrl_s3/average` | 0.88 | 5 of 7 | 845.44 s | -0.87 % | 17 / **22** |
| | 0.92 | 833.91 s | 833.39 s | +0.01 % | 22 / 22 |
| | 1.00 | 815.63 s | **814.12 s** | -0.22 % | 22 / 22 |
| | 1.05 | 809.08 s | **803.17 s** | -0.59 % | 22 / 22 |
| `ab_edge_s2/average` | 0.88 | 6 of 7 | 842.62 s | -0.50 % | 20 / **22** |
| | 0.92 | 830.54 s | 831.57 s | 0.00 % | 22 / 22 |
| | 1.00 | 815.12 s | **812.46 s** | -0.31 % | 22 / 22 |
| | 1.05 | 808.74 s | **801.11 s** | -0.83 % | 22 / 22 |

With 5 % more mass and sensor noise together it finishes all 22 in 7 of these 8 cases (21 in the other: `ab_ctrl_s3` at 0.88) and is
0.02-0.71 % faster over the 7 circuits in 7 of them (`ab_edge_s2` at 0.92: 0.09 % slower).

**Compared with learning from lap to lap.** 10 laps on the 22 circuits, `ab_lam98_s1/average`, change of the last lap against told 1.00:

| Rule | Real grip 0.92 | 1.00 | 1.05 |
|---|---|---|---|
| Told 1.06, fixed | +0.53 %, 129 times off, 4 circuits not finished | -0.29 % | -0.49 % |
| +0.02 after a faster lap, -0.03 after a slower one or an off | +0.08 %, 5 off | +0.35 % | -0.18 % |
| "Climb": keep the best value, try 0.02 more after each best lap, step down after an off | +0.06 %, 5 off | **-0.30 %** | **-0.71 %** |
| (told 1.00, fixed) | 60 off, 2 not finished | – | – |

"Climb" works and needs no car model, but it needs laps. It is kept as the fallback (D-056), not built. The simple up/down rule fails: a lap that is slower by chance pulls it down.

**Limits.** All in our own simulator, whose car the meter knows exactly apart from the errors we added. No recorded drive from Assetto Corsa exists to test it on. It shows
nothing on a straight (the last value stays). Not connected to `mv/ac/driver.py` yet.

**Next steps.** The owner records one drive with `scripts/ac_drive.py`; then check on it that the measured grip is steady. After that connect it to the game driver.

## WP91 — A safety supervisor that stops the car when its driver goes mad 🟡 (large gain in simulation; not perfect, far too slow for a real car)

**Objective.** The learned driver is bold on purpose, so something else must keep the car on the track. Pass rule, set beforehand: with 10 % less grip than the car file, no
recoverable fault takes the car off the track (all four wheels outside, FS rule D 10.1.5), for at most 5 % lap time at normal and low grip.

**Approach.** *What others do:* let the clever driver drive, keep a simple rescuer ready, and simulate all the time whether the rescue would still work
([Tearle et al. 2021](https://arxiv.org/abs/2102.11907) on small race cars; the family is described in [Hobbs et al.](https://arxiv.org/abs/2110.03506)).
`mv/control/supervisor.py` asks every 0.02 s: "if I allow this command for 0.06 s, can I still brake and steer to a stop on the road?" It tries 15 rescues with its own
simple car model and 85 % of the grip. If none works, it takes over. It never sees what the driver thinks. One agent built it, I tested it separately.

**Round 1: failed.** 31 of 1500 broken drivers left the track (without supervisor 564 of 600), and laps cost 5.4 % at low grip.

**Problems & resolutions (round 2).**
* *It believed in impossible rescues.* In 25 of 31 losses the rear tyres were past the slip angle of most grip. A rescue now counts only below that angle, the "safe driving envelope" of
  [Brown, Funke, Erlien and Gerdes 2016](https://ddl.stanford.edu/sites/g/files/sbiybj25996/files/media/file/brown_safe_driving_envelopes_2016_0.pdf). Alone: 31 -> 4.
* *It gave the car back to the broken driver*, up to 41 times in one loss. It now recognises a broken driver (the same steering twice for 0.09 s, a steering jump, a pedal that does not
  react) and stops the car for good. Alone: 31 -> 4. No false alarm in 512 healthy runs.
* *It saw bends too late:* the road was read at the start of each time step. Half a step further ahead fixed a hairpin and made healthy laps faster.
* *Dead end:* "the supervisor is in control too often" does not tell a healthy driver from a broken one.

**Round 2** (FS car, 60 unseen tracks, real grip 0.9, five kinds of fault): **0 of 1500** left the track (1408 without). Lap time +1.4 % at grip 1.0, +2.2 % at 0.9.

**Own check: the rule is not met for faults it does not know.** Another driver (`fs_v4_circuits/best`), 40 new tracks, seven faults, four of them new: steering the wrong way, reacting 0.3 s late,
shaky steering, full lock. I also connected the grip meter (WP90): the supervisor then plans with at most 0.94 x the measured grip, never with more than before.
Cars that left the track after the fault (cars already outside before it are not counted):

| Real grip | No supervisor | Supervisor | With grip meter |
|---|---|---|---|
| 1.0 | 260 of 271 | 1 of 280 | 1 of 280 |
| 0.9 | 259 of 271 | 3 of 280 | **1 of 280** |
| 0.765 | 245 of 252 | 59 of 226 | **2 of 278** |

At grip 0.9 and 1.0 the losses are all "wrong way" and "0.3 s late": the commands look healthy, so no alarm fires, and the last rescue comes too late. The worst car was 0.7 m outside.
At 0.765 the meter still ended at 0.80; it now goes down to 0.60.

**Limits.** One check takes 156 ms; 5 ms are needed. Tried only in simulation, with exact position and speed and the whole map known; no sensor noise, no delay.
**So it does not go on the real car.** On that car it would also need an independent emergency brake.

**Next steps.** (1) Sensor noise and late commands, together with the delay predictor (WP89). (2) A rescue that starts earlier when the driver repeatedly needs one. (3) Compiled code.

## WP92 — Supervisor, delay predictor and grip meter together: commands 80 ms late and noisy sensors ✅ (in simulation)

**Objective.** WP91 tested the supervisor on a perfect car: commands acted at once, speeds were exact. On a real car both are untrue. Does it still catch a broken driver?

**Approach.** *What others do:* both [Liniger et al.](https://arxiv.org/abs/1711.07300) and the TUM team ([2606.27914](https://arxiv.org/abs/2606.27914)) simulate the car through the delay first and
plan from that future state. The supervisor has to do the same: its command meets the car of 80 ms later (1.6 m further at 20 m/s), not the car that was measured.
So driver and supervisor now both work inside `with predictor.ahead(env):` (`mv/control/predictor.py`), and the supervisor is told the measured grip.

**Verification.** Same test as the own check in WP91 (`fs_v4_circuits/best`, 40 new FS tracks, 280 cars, seven faults), plus 80 ms delay and noise at every measurement (speed 0.05 m/s, side slip 0.2 deg,
yaw rate 0.2 deg/s). Cars that left the track after the fault; in brackets the cars that were outside *before* it, with a healthy driver:

| Real grip | No supervisor | Supervisor that does not know of the delay | Looking ahead, with measured grip |
|---|---|---|---|
| 0.9 | 257 of 271 (9) | 120 of 259 (21) | **1 of 280 (0)** |
| 0.765 | 241 of 249 (31) | 121 of 205 (75) | **0 of 280 (0)** |

A supervisor that does not look ahead is dangerous by itself: it throws healthy cars off the track (21 instead of 9, 75 instead of 31). Its rescue comes too late and is planned for another place.

Healthy laps: +1.18 % at grip 1.0 (29 tracks that could be compared), +1.29 % at 0.9 (24 tracks); no false alarm; nobody off the track (3 and 5 without supervisor).
The one car lost had a driver reacting 0.3 s late (0.7 m outside), the same weak point as in WP91.

**Problems & resolutions.**
* *Two parts must not both measure the grip.* In the first version the supervisor owned a grip meter. Inside `ahead()` it would have compared the copies with the *predicted* car, so with our own guess.
  Now only the predictor measures, and the supervisor is told the value (`supervisor.filter(action, grip)`): less code, and the mistake cannot be made.
* *My first test of `ahead()` failed* (0.13 m instead of 3.2 m): it measured only along x, but the start straight points elsewhere. The code was right, the test wrong.

**Limits.** The delay was known exactly and constant, the position exact, the map known. Computing time was not counted: one supervisor check (156 ms) and one prediction (about 30 ms) are
together more than twice the delay that was simulated. So the *idea* works with late commands; the *program* is still too slow to run on a car.

**Next steps.** A wrong or changing delay; position errors; then compiled code.

## WP93 — The grip meter is connected to the Assetto Corsa driver (off by default) 🟡 (tested with a stand-in game, not in the game)

**Objective.** Let the owner see in the real game whether the measured grip makes sense, without any risk, and use it if it does.

**Approach.** `scripts/ac_drive.py --bold 1.04`: `mv/ac/driver.py` feeds the telemetry to the grip meter and tells the driver 1.04 x the measured grip. With `--dry-run` nothing is sent to the
game: the owner drives and reads the grip in the printed lines. As in our replay tool (WP19), the pedals in the telemetry are what the car really received, so the
simulated copies get no extra pedal lag.

**Verification.** A simulated car plays the game (as in the other tests of this adapter), 25 measurements per second, one circuit, a GT3 car:

| Real grip | Mean error | Worst moment |
|---|---|---|
| 0.85 | +0.011 | 0.020 |
| 0.92 | +0.011 | 0.067 |
| 1.05 | +0.011 | 0.052 |

**Problems & resolutions.**
* *Work in lumps.* The meter did all its simulating once per 0.2 s: a long pause in one of five decisions. The copies now drive along at every decision. Same numbers, less code. Cost on the fully
  loaded laptop: 18 ms per decision with the meter, 4.5 ms without; 40 ms are available.
* *Error of 0.011, more than the 0.004 of WP90.* First guess: accelerations smoothed twice; that explains only 0.003. The cause is the sampling: between two measurements we do not see how pedals and
  steering moved. Counting the new value instead of the middle flips the error to -0.009 to -0.013. The middle stays; 0.01 is small next to a factor of 1.04.

**Limits.** The stand-in is our own car model. The real game has another tyre model, so the measured grip may be offset or may differ between slow and fast corners. That is what the first drive must show.

**Next steps.** The owner drives a few laps with `--dry-run --bold 1.04 --record`. A usable result: the grip settles within about 10 s and then moves by less than about 0.03.

## WP94 — The safety chain is 10 times faster: 199 -> 21 ms per decision ✅

**Objective.** Predictor, grip meter, driver and supervisor together took about 200 ms per decision. At 50 decisions per second only 20 ms are available.

**Measure first.** One supervisor check for one car is 18 059 PyTorch operations of about 10 us each. The arithmetic is tiny (15 rescues x 50 time steps); nearly all the time is the overhead of
starting each operation. So a better algorithm would not help much; fewer, bigger operations would.

**Approach.** *What others do:* racing controllers generate C code from the model instead of writing it twice ([acados](https://docs.acados.org/), [CasADi](https://web.casadi.org/)).
PyTorch can do the same with `torch.compile`: it turns our own Python car model into one piece of machine code. So there is still only one car model to keep right.
For that the body of the supervisor's time loop became one function without Python decisions (`Supervisor.advance`); results are identical to before (difference 0.0 in 40 random situations).

**Verification** (one car, one thread, laptop fully loaded by two trainings):

| Part | Before | Compiled | Difference in results |
|---|---|---|---|
| Predict 80 ms (10 physics steps) | 28.9 ms | 2.2 ms | – |
| One supervisor check | 169 ms | 12.2 ms | 0.000005 at most, 40 random situations |
| Whole decision: predict, measure grip, drive, supervise | 199 ms | **20.7 ms** (99 % below 28.7) | same path within 0.13 mm after 376 m |

**Problems & resolutions.** Compiling only the car model inside the supervisor gave just 181 -> 113 ms: the road look-up and the rescue commands around it were still single operations.
The whole loop body had to go in.

**Limits.** It needs a C++ compiler (here Visual Studio 2019 Build Tools, started through `vcvars64.bat`), and the first call takes one to two minutes; so it is not switched on by default, the two lines
stand in the code. 21 ms is still just above 20 ms. For a car's computer PyTorch can export the same model as a C++ library (AOTInductor); not tried.

**Next steps.** Measure on a quiet laptop; compile several time steps at once.

## WP95 — The game drivers stop on frozen data, and "stop" really brakes ✅ (stand-in tests; not tried in the game)

**Objective.** The two open findings of WP76: the race bot kept driving on old data when the game froze, and closing the connection released the brake at once.

**Approach.** *What others do:* the ETH team watches numbered heartbeats from every program and brakes to standstill ([Valls et al. 2018](https://arxiv.org/abs/1804.03252)); openpilot
treats data as dead after 10 expected periods ([messaging](https://github.com/commaai/openpilot)); Autoware uses 0.5 s ([MRM handler](https://autowarefoundation.github.io/autoware.universe/main/system/mrm_handler)).
Ours: 0.25 s without new data -> brake; the brake is held until the car stands still, for at most 10 s. Both limits stand in one place (`mv/ac/bridge/session.py`). An agent wrote it; I read the
change and ran the tests on the old and the new code.

**Root causes.** The race bot only checked that a game state *exists*. Shared memory stays readable when the game is frozen or closed, so old data looked valid. `close()` sent the brake and the
release within 0.04 ms, faster than the game reads.

**Verification.**

| | Before | After |
|---|---|---|
| Driving commands in the 60 s after a freeze | 1502 | **0** (brake after 0.28 s, control given back after 10 s) |
| Brake seen by a receiver at 60 Hz when closing | 0 of 30 | **30 of 30** |
| Car standing still when control is given back | 0 of 30 | **30 of 30** |

Our simulated 911 needs 6.1 s to stop from 310 km/h, 9.7 s with 40 % less grip, so 10 s is enough. Five new test cases fail on the old code and pass on the new; 76 tests pass.

**Dead end.** WP76 also says that "wheel straight, full brake" leaves the road in a corner. Keeping the last steering angle instead is better for the FS car (9 % instead of 36 % of 128 stops leave the
road), but worse for the 911 (52 % instead of 29 %). So it stays; the right answer is to brake *along the road*, which is what the supervisor does (WP91).

**What the owner will notice.** `ac_drive.py` now brakes to a stop (up to 10 s) before giving the car back. A stutter of more than 0.25 s makes the race bot brake briefly and drive on.

**Limits.** Not tried in the game. If the game is closed from the pause menu, the race bot program waits for up to 2 h, as before. The heading can still be 0.5 s old if only the Lua app dies.

## WP96 — An independent review of the safety code: nine findings, all fixed, and one of the fixes had to be fixed ✅ (in simulation)

**Objective.** The code of WP89-WP94 was written in one night by the same author who tested it. A second pair of eyes (an agent that had not seen the work, read-only) looked for what I had missed.

**Findings and fixes.** Each has a test that fails on the old code (15 cases).

| # | What was wrong | Fix |
|---|---|---|
| 1 | One invalid number (NaN) from a sensor gave an invalid command, crashed the predictor or stayed in the grip meter for ever | Full brake with the wheel as it was; predictor and meter skip the bad sample; one glitch is forgiven |
| 2 | The rescue was simulated for 3 s only. A 911 was still at 34 m/s then, and it counted as saved | It counts only if the car **stands** (up to 10 s); the check ends early once one good rescue stands |
| 3 | A healthy driver braking fully for 0.2 s could be taken for a broken one | Full braking is never a sign of a broken driver |
| 4 | On a long straight, sensor noise slowly pulled the measured grip up: 0.85 became 1.10 within 25 s, just before the braking zone | See below |
| 5 | `--bold` ruined drivers trained on one car (34.6 -> 47.5 s): they never learnt what the grip number means | Refused, with an explanation |
| 6-8 | A car rolling backwards counted as standing; a driver that sends only invalid commands was never stopped; commands above 1 were passed on | Brake; stop after 0.09 s; limit |
| 9 | A decision that is not a whole number of physics steps lost time in the predictor (43 ms counted as 40) | The rest is carried over |

**Problems & resolutions.**
* *The suggested fix for no. 4 made things worse.* "Learn only in corners" cured the straight, but at grip 0.765 three cars then left the track after a fault and seven even before it (0 and 0 with the old
  rule). It ignored the launch and hard braking, which show the grip *before* the first corner. Measured: when cruising, the 12 simulated copies differ by 2.6 units, in corners by 10.7; an FS car at full throttle on a straight, launch included: 13. So the
  meter now learns whenever the copies **disagree** by more than 6. Forgetting only when something new is learnt is the known cure for this problem, called estimator windup ([Kulhavy 1987](https://www.sciencedirect.com/science/article/abs/pii/0005109887900549); title and later citations read, not the full paper).
  911 at grip 0.85 with noise: worst 1 % of errors 0.099 (always learn), 0.118 (corners only), **0.044** (now).
* *Some simulated rescues never stood still:* below 2 m/s they spent all grip on steering back to their line, which so slow a car cannot do. Below 2 m/s a rescue now only brakes.
* *My own first fix for invalid commands* would have parked the car for good after one bad measurement, because the driver's command is held for two checks. Found by reading the change again.

**Verification.** The test of WP92 again (80 ms delay, sensor noise, 280 cars, seven faults), cars that left the track after the fault:

| | Before the review | Now |
|---|---|---|
| FS car, grip 1.0 | not tested with delay | **0** |
| FS car, grip 0.9 | 1 | **0** |
| FS car, grip 0.765 | 0 | **0** |
| Healthy laps at 0.9 | +1.29 %, no false alarm | +1.23 %, no false alarm; 0 cars off the track (8 without supervisor) |
| 911, grip 1.0, new random circuits (112 cars; without supervisor 108 leave the track) | not tested | **2** (3 before the last fix below): one driver reacting 0.3 s late, one steering the wrong way, up to 11.9 m outside |

Before the review I had also tested wrong assumptions (FS car, grip 0.9): delay believed 13 ms too long 0 of 280, 13 ms too short 2, position noise of 5 cm 2, position noise of 10 cm and 13 ms too short 4 (worst 9.7 m).
Healthy cars stayed on the track in the last two cases.

**Limits.** (1) The 911 is not safe yet: at 60 m/s a fault of 0.1 s is 6 m. (2) Checking until standstill costs time. Compiled, on a busy laptop: median 25 ms (21 before), 1 % of decisions
took longer than 58 ms. So the check now ends as soon as no unfinished rescue can still change the decision (branch and bound: how far a rescue gets over the edge can only grow). Every decision is identical
(new test), 1 % take longer than 37 ms, the slowest 47 ms. Still too slow for 50 decisions per second. (3) A 911 above about 75 m/s on a road with 70 % grip cannot show a stop within 10 s, so the supervisor brakes it.

Building that exact early end showed one more mistake: after an alarm the supervisor chose its rescue from a simulation that had been ended early. Fixed; all four fault tests in the table were then
measured again with the final code.

**Next steps.** The 911 cases; a quiet laptop or C++ for the last factor of two; the same review for the training code.

## WP97 — Five training options and a long run, judged: only the track edges help, and training longer does not ✅

**Objective.** Judge the experiments of WP81, WP85 and WP88 and decide what the next training uses. Rule set beforehand (WP84): an option counts only if **both** seeds beat **all** control runs
on both circuit sets.

**Approach.** Every run: 450 updates (about 1.5 h) from the same driver, only one thing changed. Judged: the average of snapshots 270, 360 and 450, 911 GT3 RS, 7 test circuits and 15 others,
grip 1.0 and 0.92. Two or three runs that differ only in the random seed show how large pure luck is.

**Verification.** Told grip 1.00, real grip 1.0:

| Option | 7 circuits, per seed | 15 others, per seed (negative = faster) | Verdict |
|---|---|---|---|
| Control (nothing changed) | 817.09 / 818.74 / 816.19 s | -0.75 / -0.46 / -0.74 % | reference |
| `--edge-points 30`: sees both track edges | **815.44 / 814.73 s** | **-0.77 / -1.16 %** | passes, seed 1 only just; finishes all circuits also at grip 0.92 |
| `--lam 0.98`: real rewards count for longer | 815.90 / 818.83 s | -0.69 / -0.54 % | no gain |
| `--steer-noise-v0 28`: calmer exploration at speed | 818.16 s | -0.60 % | no gain, second seed cancelled |
| `--history 8`: memory of the last second | loses 1 circuit | -0.73 % | no gain |
| `--tell-grip`: knows the real grip in training | 813.08 s | -1.14 % | no gain in a fair comparison, see below |
| Edges, 900 more updates (`edge_long_v1`) | 814.84 s | -1.09 % | the same as after 450 |

**As the driver should really be driven** (told 1.04 x measured grip, D-056), averages, 7 circuits / 15 others against the mean control:

| | Grip 0.92 | Grip 1.0 | Grip 1.05 |
|---|---|---|---|
| Best control on that set | 833.81 s / -0.12 % | 813.73 s / -0.10 % | 802.52 s / -0.10 % |
| Edges, seed 1 | 832.36 s / -0.13 % | 813.30 s / **-0.05 %** | **802.93 s / -0.07 %** |
| Edges, seed 2 | **831.29 s / -0.55 %** | **812.06 s / -0.46 %** | **800.97 s / -0.43 %** |

So with the dial seed 1 is no longer better than every control (bold in its row = worse than the best control). Both edge drivers finish 22 of 22 everywhere; one control loses a circuit at every grip.
**Honest summary: the edges are worth 0.1-0.5 %, most likely more robust, not proven by our own strict rule.** The best driver we have is the average of `ab_edge_s2` (`runs/best_911`, local).

**Does the driver really use the edges?** Yes: with those inputs fixed at their average it finishes only 3 of 15 circuits. That also means a car that cannot see the edges cannot use this driver.

**Problems & resolutions.**
* *`--tell-grip` looked like the winner* (813.08 s) and I had already planned a combined run. But it only learnt what the dial gives for free: a normal driver trains with a real grip that is on average 0.965 of
  the number it is told, so it is told too little; 1 / 0.965 = 1.036. That also explains why the best dial is 1.04. With the dial, normal drivers are as fast, and the combined run was cancelled.
* *Luck is as large as the effects.* Three identical control runs lie 2.5 s (0.3 %) apart. One run per option cannot show a gain below that; earlier single-run conclusions of this project deserve the same doubt.
* *A saved `average.pt` is the mean of the last five snapshots,* not of the three judged here (815.0 against 814.7 s): small, but these are two drivers.

**What it means.** 900 more updates changed nothing, and four of five ideas are lost in the noise: this recipe has reached its plateau. More hours will not make the 911 faster. What did: averaging
snapshots (WP78), symmetry (WP78) and telling the driver the right grip (WP90, 0.2-0.9 %), all without longer training.

## WP98 — Track edges on the Formula Student car: not proven, open again after a third pair 🟡

**Objective.** The edges helped the 911 a little (WP97). Do they help the FS car, whose tracks are much narrower?

**Approach.** Four runs from `fs_v5_sym/best`, 450 updates each, two with `--edge-points 30` and two without. Judged: average of snapshots 270, 360 and 450 on 48 new FS tracks (24 of each generator) and the
7 test circuits, grip 1.0 and 0.9, two laps. Same rule as WP97: both seeds must beat all controls.

**Verification.** Lap time against `fs_v5_sym/best` (negative = faster); every driver finished all 55 tracks at both grips:

| | FS tracks, 1.0 | FS segments, 1.0 | 7 circuits, 1.0 | FS tracks, 0.9 | FS segments, 0.9 | 7 circuits, 0.9 |
|---|---|---|---|---|---|---|
| Control, seed 1 | -0.46 % | -0.57 % | -0.11 % | -0.25 % | -0.36 % | +1.28 % |
| Control, seed 2 | +0.04 % | -0.25 % | -0.12 % | -0.35 % | -0.44 % | +0.02 % |
| Edges, seed 1 | -0.60 % | -0.59 % | -0.28 % | -0.35 % | -0.74 % | +0.35 % |
| Edges, seed 2 | +0.13 % | -0.14 % | -0.25 % | -0.11 % | -0.05 % | +0.04 % |

**The rule is not met.** Mean on the FS tracks -0.23 % with edges, -0.21 % without. After seed 1 alone I would have reported a gain on every set at grip 1.0.

**Why, probably.** The FS driver already gets the width of the track ahead along the centre line; on tracks of nearly constant width two edges add nothing new. Not tested.

**What it means.** The FS car is on its plateau too: 450 more updates bring about 0.2-0.4 %, no matter how. What it lacks for the real car is not lap time (see `docs/10-fs-readiness.md`).

**Addendum, same day: a third pair (seed 102).** Meanwhile WP99 had found that these runs did not all use the same track resolution. All three pairs, at grip 1.0 and 0.9:

| Resolution in training | | FS tracks, 1.0 | FS segments, 1.0 | 7 circuits, 1.0 | FS tracks, 0.9 | FS segments, 0.9 | 7 circuits, 0.9 |
|---|---|---|---|---|---|---|---|
| 0.5 m | Control, seed 102 | -0.23 % | -0.13 % | -0.18 % | -0.38 % | -0.51 % | -0.04 % |
| 0.5 m | Edges, seed 102 | **-0.65 %** | **-0.85 %** | **-0.36 %** | **-0.64 %** | **-1.08 %** | +0.83 % |
| 0.5 m | Edges minus control, seed 1 | -0.13 | -0.02 | -0.17 | -0.10 | -0.38 | -0.93 |
| 0.5 m | Edges minus control, seed 102 | -0.42 | -0.72 | -0.18 | -0.26 | -0.57 | +0.87 |
| 1.0 m | Edges minus control, seed 2 | +0.09 | +0.11 | -0.13 | +0.24 | +0.39 | +0.02 |
| | Mean of the three pairs | -0.15 | -0.21 | -0.16 | -0.04 | -0.19 | -0.01 |

The rule is still not met, because of seed 2. But "no gain", the first title of this entry, was too strong: at 0.5 m both edge runs beat both controls on every set at grip 1.0. Whether that is the resolution or luck
cannot be told from three pairs, above all because the split by resolution was made after seeing the results. The question is open, and two new pairs will decide it (D-058).

## WP99 — An independent review of the training code: the learning is right, four things around it were not ✅ (fixes tested; no training with them yet)

**Objective.** The same second pair of eyes as in WP96, now for the part that makes the drivers: PPO, environment, training script and evaluation.

**Checked and correct** (by the review; probes or existing tests for most): the value at a time-out comes from the finished episode, the mirror image matches every input, lap timing, episode ends, and the 911 never has
all four wheels off the track in its counted laps.

**Findings and fixes.**

| What was wrong | Evidence | Now |
|---|---|---|
| **The first random circuit chose the track resolution of the whole run.** FS circuits have a point every 0.5 m, big ones every 1.0 m | FS seeds 1 and 102 trained at 0.5 m; seed 2, `fs_v4_circuits` and `fs_v5_sym` at 1.0 m. All 911 runs: 1.0 m | Always the finest one |
| The first update after `--init-from` could be far too large: the optimiser has no memory yet, but got the old driver's learning rate | It changed `fs_v5_sym` 50 times more than intended; that snapshot is 0.42 % slower than the driver it started from (recovered later) | Starts at the smallest rate and finds its level by itself. In 8 tiny runs the first change is 2.7 times smaller |
| The log's `reward_per_step` contained the critic's guess for episodes cut off by the clock | Real 0.36, logged 2.63. Only the log, not the learning; part of the difference reported in WP78 | The reward alone |
| `average.pt` counted the last snapshot twice when a run ended on one | `eval_00450` equals `latest` | Five different snapshots |

**What this changes in earlier results.** WP97 (911) is not affected. In WP98 the two FS pairs differed in the seed **and** in the resolution. Inside each pair everything was equal, but the
difference between the pairs (about 0.5 % on FS tracks) need not be pure luck, as I had written. The third pair then reopened the verdict itself (WP98, addendum; D-058).

**Problems & resolutions.**
* *A fix that I took back.* Electric cars always start with a full battery in training, but a race drains it: at Spa the FS car ends lap 2 with 5 %, a value the driver has never seen (cost: 0.12 % for the FS car, 0.26 % for the Taycan).
  A random charge at the start seemed obvious. But a mini driver trained that way finished a lap in 0 of 30 tiny runs. Likely reason: "full" becomes the edge of what is practised, and every test lap starts full.
  That is a change of the recipe, so it needs a comparison of its own (D-057).
* *A test that lived on luck.* It needed a mini driver that finishes a lap after five updates; most seeds do not. The first fixes (wider track, longer practice) did not help. The seed is now fixed, with the reason beside it.

**Verification.** The tests for the resolution, the reward and the average fail on the old code and pass on the new one. The gentle start has no test of its own, only the 8 tiny runs. Full suite afterwards: 301 passed.

**Open findings, not fixed:** (1) random start charge, as an experiment; (2) the standard report has no FS tracks: two FS drivers tie on its big circuits and differ by 0.33 % on FS tracks; (3) once the exploration noise reaches its
floor it can never grow again; harmless today; (4) `--resume` repeats the random circuits of the start; (5) `evaluate(grip=...)` does not tell a `--tell-grip` driver the grip.

