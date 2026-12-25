# 10 - Can this drive a real Formula Student car?

**Short answer (18 Dec 2026): no, the learned driver must not control a real car.** Parts of the project are
useful to a team today, as tools on a laptop. This document says what is wrong, how we measured it, and the
steps with pass/fail gates that would make it usable **without ever risking the car**: there is one car and no
spare, so "it usually works" is a fail.

Two words used throughout: the **driver** is our neural network; the **stack** is everything on a driverless
car between the sensors and the actuators.

## 1. What the best teams do

| Who | What they run | What we take from it |
|---|---|---|
| [AMZ, ETH Zurich](https://arxiv.org/abs/1905.05150) (won FSG 2018) | Two independent cone detectors (LiDAR, cameras) -> SLAM (builds the map while locating the car in it) -> slow first lap with pure pursuit (steer at a point ahead) -> model predictive control on the map. Up to 1.5 g | Delay from seeing a cone to the command reaching the car: **about 300 ms**. They call delays one of their biggest bottlenecks and limited top speed and torque because of it. They size the free space around the test track with a "safety calculator" |
| [KA-RaceIng, KIT](https://arxiv.org/abs/2210.10933) | LiDAR cones to about 35 m, minimum-curvature line, predictive steering control plus a simple speed controller. Above 70 km/h, up to 1.6 g | The line we already compute is the line they drive. A supervisor program checks that every part is alive |
| [Adaptive velocity planning](https://arxiv.org/abs/2606.10733) (real FS car) | Starts slow and raises the speed place by place, from how stable the car was there on the last lap: 37.2 s on lap 1, 24.3 s on lap 10 | This is "find the limit lap after lap", done on a real car. They still capped speed at 14 m/s for safety |
| [Predictive safety filter](https://arxiv.org/abs/2102.11907) (miniature car) | Before each command, checks that a safe path still exists; if not, replaces the command | The right place for a learned driver: **behind** a filter. Its guarantee depends on the car model being right |
| [Residual learning, RLPP](https://arxiv.org/abs/2501.17311) (1:10 car) | A network adds a small correction to a classical controller | Faster than the classical controller alone, and the classical one still works without it |

We found **no** published case of a learned driver controlling a full-size Formula Student car; the real-car
results we found are on 1:8 to 1:28 models. That does not prove nobody has done it.

## 2. What is wrong with our models

Test: `fs_v4_circuits/latest`, 16 new FS-sized tracks, 2 laps each, in our own simulator. "Finished" means the
car was never more than 1 m off the track.

| Condition | Finished | Comment |
|---|---|---|
| Perfect world | 16/16 | but the body crossed the track edge on **all 16** tracks: cones hit |
| Sees 25 m ahead | 16/16 | |
| Sees 23 m ahead | **0/16** | trained on 25-60 m only; below that it has never learnt what to do |
| Grip 0.9 / 0.8 / 0.7 | 16 / **10** / **0** | trained on 0.88-1.05; a damp or dusty car park is below that |
| Commands 40 ms late | 12/16 | |
| Commands 80 ms late | **0/16** | AMZ's real delay was about 300 ms |
| Sees 30 m, grip 0.9, 40 ms late | **0/16** | three mild problems together |

### Ranked by what it could do to the car

**A. Would probably crash it**

1. **Delay.** The simulator applies each command in the same 40 ms step, and the driver has learnt to rely on
   that. At 15 m/s, 300 ms is 4.5 m of travel: more than the 3 m minimum track width [D 8.1.1].
2. **No perception.** The driver is given the exact track edges. A real car gets cones with position errors,
   missed cones and false ones. None of that is in training.
3. **Grip is told, not measured.** Two of the driver's inputs describe the car's grip and downforce. On a real
   car nobody knows them to 10 %, and at 20 % less grip than usual it leaves the track.
4. **It drives with no margin, by design.** At the limit any surprise becomes an excursion. That is right in a
   simulator and wrong on the first day with a real car.
5. **No independent safety layer.** It exists only as a line in the roadmap.
6. **One bad number removes control.** A NaN ("not a number", what a failed sensor calculation gives) stops the
   driver program. The fail-safe that follows is "wheel straight, full brake": in a corner that means leaving
   the track, with front wheels that may lock (no ABS).

**B. The simulated car is not the real car**

7. **Every number of `fs_generic_ev` is an estimate.** Small errors matter: moving the roll stiffness from 52 %
   to 45 % front, or the downforce from 45 % to 50 % front, turns a stable car into one that **spins** in a
   steady corner at 80 km/h.
8. **Wrong mass.** 265 kg includes a 75 kg driver. A driverless car has none, about 190 kg plus equipment,
   which is outside the trained range (218-337 kg). In simulation the driver coped (12 of 12 tracks), so this is
   cheap to fix rather than dangerous.
9. **Motor braking has no force in the model;** it only charges the battery. On a rear-motor car it adds braking
   to the rear axle only. At 30 km/h it could be about 3600 N, three times the rear hydraulic force: the rear
   locks and the car spins.
10. **Ideal traction control.** Rear tyres sat exactly at the modelled traction limit 27 % of the time. Real
    traction control overshoots.
11. **Missing:** tyre temperature and wear, bumps and slope, suspension movement, steering free play, brake
    temperature.

**C. Inputs and software**

12. **Tight hairpins look alike.** The curvature input saturates below 8.3 m radius; the rules allow a 9 m
    turning diameter. It failed every test hairpin of 12 m outer diameter or less.
13. **Steering reverses about 5 times per second.** The steps are small (about 0.1 degree at the wheel), smaller
    than the free play a steering system has, so a real actuator would wear without following them.
14. **Timing.** One decision took 5.7 ms typically but up to 46 ms at worst, longer than the 40 ms it has (laptop,
    possibly busy with other work: to be measured again on a quiet one). Nothing detects a late answer.
15. **No missions.** No acceleration, skidpad, lap counting or stopping in the stop zone (not stopping there is
    a penalty or disqualification [D 10.1.7]).

**D. How we judged it**

16. **"Finished" hid the cones.** Our score ignored crossing the edge by less than 1 m. The rules charge 2 s per
    cone [D 10.1.7], often more than the driver gains by cutting.
17. **Too few laps.** 16 tracks without a failure sounds good, but statistically it only shows that the failure
    rate per track is probably below 17 %. To claim under 1 % takes **299** laps in a row without a failure.
18. **Same simulator for training and testing.** It cannot show an error that is in the simulator itself.

**E. Habits in our Assetto Corsa programs that must not be copied to a car** (19 and 20 fixed on 25 Dec, log WP95)

19. **Driving on frozen data.** The race bot checks that a game state exists, not that it is new. With the game
    frozen it kept sending commands for 60 s, the last one full throttle.
20. **The stop command is lost.** Closing the connection sends full brake and then releases the controls at once
    (0.04 ms later). The receiver saw the brake in 0 of 30 trials.
21. **The fail-safe leaves the road.** "Wheel straight, full brake" at 61 km/h in a 30 m corner ends 1.6 m off the
    path; braking while following the path, 0.6 m (our simulator).
22. **Old position with new speed.** After 0.45 s without position data the heading was 26 degrees wrong, and no
    error was raised.
23. **Nobody checks that the car obeyed.** The race bot never compares the steering it asked for with the steering
    it got, and the driving script does not refuse a wrong track.
24. **Fitting hides a wrong mass.** Logs of a 200 kg car fitted with a 265 kg file gave 31 % too much downforce and
    35 % too much braking, both reported as certain. **Weigh the car first.**

ETH's 2017 car handled 19 and 20 with numbered heartbeats from every program to a safety system, and brakes that
close by themselves unless actively held open ([Valls et al. 2018](https://arxiv.org/abs/1804.03252)).

### What has changed since (25 Dec 2026, all in simulation)

The verdict stays **no**. But four of the problems above now have an answer that is built and measured:

| Problem | What we built | Result | Still open |
|---|---|---|---|
| 1. Delay | Delay predictor: the driver sees the car as it will be when the command arrives (log WP89, WP90) | 12 of 12 FS tracks at 40, 80 and 160 ms; before 6, 0 and 0 | The delay must be measured; 13 ms wrong is harmless, more is not tested |
| 3. Grip is told, not measured | Grip meter: finds the grip from how the car moves (WP90) | Error 0.002-0.010, found within 2-12 s, also with sensor noise and 5 % more mass | Needs a car model that fits the real car |
| 5. No safety layer | Supervisor: takes over when a command would make it impossible to stop on the road (WP91, WP92) | Driver broken in seven ways, 80 ms delay, sensor noise, 10 % less grip: 0 of 280 cars left the track (257 of 271 without it) (WP96) | **Gate 2 is still not passed:** with 10 cm position noise and a wrong delay it was 4 of 280, the worst 9.7 m outside |
| 14. Timing | The whole chain compiled to machine code (WP94) | 25 ms per decision on a busy laptop, 199 ms before | 20 ms are available at 50 decisions per second, and 1 % of decisions take more than 58 ms (WP96) |

Untouched: no perception (2), a car made of estimates (7), motor braking (9), missions (15). They need the real car's data or real cones, not more training.

## 3. What can be used now, at no risk

All of these run on a laptop and advise people; nothing touches the car.

| Tool | Use for a team |
|---|---|
| Reference lap (`scripts/reference_lap.py`) | Ideal line and speed for a mapped track in seconds; where time is lost, corner by corner |
| Car comparison | "What is 5 kg, 5 % downforce or another gear ratio worth per lap?" Trust the order, not the absolute times, until the car is measured |
| System identification (`mv/sysid`) | Fit the car's numbers to logs of a person driving it |
| Simulator | Test bench for the team's **own** controller: delay, low grip, wrong parameters |

## 4. The design that makes it applicable

```
cones -> map and position -> line and speed -> tracking controller --(+)--> SAFETY LAYER -> actuators
                                                     learned correction --^         |
                                                     (last step, small, optional)   +-> emergency brake (EBS)
```

Why this shape:

* **The classical controller drives.** Every part can be tested alone, and when something goes wrong you can see
  which part did it. A network cannot be checked that way.
* **The learned part only corrects**, within a fixed small limit. Switch it off and the car still drives.
* **The safety layer is separate, simple and not learned.** It does not need to be fast, only right.

**Our first tracking controller is not ready either** (WP74). On 12 FS-style tracks at 95 % of the computed speed it
finished all 12 and stayed inside the edges on 10, where the learned drivers crossed the edge on all 12. But it
finished **none** with 40 ms of extra delay, and unlike the learned driver it does not slow down when grip drops.
So the shape above is the target, and delay is the first thing to solve, for both.

### The safety layer's rules

| Check, every step | If it fails |
|---|---|
| All inputs finite, in range, fresh (younger than 100 ms) | brake **along the planned path**, then EBS |
| The answer arrived in time | keep the previous plan for one step, then brake |
| Can the car stop within the track it can **see**? `v <= sqrt(2 * a * distance seen)`, after removing the distance travelled during the delay | reduce speed |
| Will the car stay between the cones for the next second, with the lowest plausible grip? | replace the command with the braking one |
| Speed and cornering below the limit of the current test step | reduce speed |
| Any of these programs stopped | hardware watchdog opens the shutdown circuit -> EBS |

Not inventing a new emergency brake matters: the rules already require one that reacts within 200 ms
[T 15.4.1] and brakes at more than 10 m/s² in the dry [T 15.4.2].

### The free space that really protects the car

Statistics cannot protect a single car on its first run; **empty space** can. It works even if every line of our
software is wrong. Distance = speed x reaction time + speed² / (2 x braking). Here: 1.4 s for a person to notice
and press the remote stop, and poor braking on purpose (4 m/s², damp).

| Speed | Free space needed in every direction the car could leave |
|---|---|
| 3 m/s (11 km/h) | 6 m |
| 5 m/s (18 km/h) | 11 m |
| 8 m/s (29 km/h) | 20 m |
| 11 m/s (40 km/h) | 31 m |
| 14 m/s (50 km/h) | 45 m |
| 17 m/s (61 km/h) | 60 m |

**Rule: the place sets the speed.** Measure the distance to the nearest wall, kerb, pole or person, read the
speed from the table, and set it as a hard limit in the motor controller, not only in our software.

## 5. The steps, with gates

A step starts only when the gate before it has passed, in writing, signed by someone who did not write the code.
Any change to code or car goes back to step 2. Thresholds without a source are our proposals; the team decides.

| Step | What happens | Gate to pass | Risk to the car |
|---|---|---|---|
| **0. Adviser** | The tools of section 3 | none | none |
| **1. Honest simulator** | Weigh the car, measure the centre of gravity, steering and brake delay; fit tyres to logs of a person driving. Add: command delay, cone errors, motor braking, driverless mass | On logs **not** used for the fit: yaw rate and lateral acceleration within 10 %; steering and brake delay within 10 ms | none (a person drives) |
| **2. Whole stack in simulation** | The real programs, with the simulator in place of the car | **299 laps in a row** without leaving the track, with delay up to 400 ms, grip 0.6-1.1, 10 % of cones missed, car numbers +/-10 %. Every injected fault (frozen sensor, NaN, crash of each program, lost cones) ends in a stop inside the free space of section 4 | none |
| **3. Passenger** | Runs on the real car while **a person drives**. Its commands are only recorded, with the actuator wires unplugged | 2 hours without a late answer or an invalid number; no wrong emergency stop; its commands agree with what the person did where both drove the same speed | none |
| **4. On stands** | Wheels off the ground, torque limited | Every fault from step 2, 20 times each: the brakes work 20 times out of 20, within 200 ms | small |
| **5. Walking pace** | Empty area, 3 m/s, free space from section 4, one person whose only job is the remote stop | 10 runs, 0 cones, 0 stops by the person; emergency brake tested at the start of **every** day | low |
| **6. Speed ladder** | 5 -> 8 -> 11 -> 14 m/s, one step at a time; cornering 0.3 -> 0.5 -> 0.7 -> 0.9 of the grip **measured that day** | At each step: 10 runs, 0 cones, path error below half of the free room, simulator predicted the lap within 5 % | controlled by the free space |
| **7. Find the limit** | Raise the speed place by place from last lap's measured stability, as in the adaptive velocity paper | the team's decision | known and accepted |
| **8. Learned correction** | Small bounded correction behind the safety layer | Beats step 7 in step 2's full test, with no extra failure; then repeats steps 3-6 | known and accepted |

**This does not give up on "race at the limit".** Step 7 *is* that goal: the car still finds the limit, lap after
lap. The difference is that it comes up to it from below, because here an overstep costs the season, not a reset.

**Stop rules:** any contact, any unexplained behaviour, or any emergency stop nobody can explain ends the day.
Find the cause in the logs before driving again.

## 6. What this project should build next, in order

1. Command delay, cone errors, driverless mass and motor-braking force in the simulator (step 1).
2. The safety layer and its fault tests (step 2). It is useful in every later step and needs no real car.
3. The tracking controller for the computed line.
4. Only then, training with delay and the learned correction.

Training a faster FS driver before 1-3 would improve the wrong thing.
