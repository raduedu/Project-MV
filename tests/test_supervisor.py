"""Tests for the safety supervisor: a mad driver stays on the road, a sensible one is left alone.

Run from the project root:  .venv\\Scripts\\python.exe -m pytest tests/test_supervisor.py -q
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from mv.control.grip import GripMeter
from mv.control.predictor import DelayPredictor
from mv.control.scripted import ScriptedDriver
from mv.control.supervisor import Supervisor
from mv.envs.racing_env import EnvConfig, RacingEnv
from mv.rl.evaluate import eval_config
from mv.track.generator import random_tracks
from mv.track.track import TrackBatch
from mv.vehicle.params import load_vehicle

CAR = Path(__file__).resolve().parents[1] / "vehicles" / "library" / "fs_generic_ev.yaml"
CARS = 4


def drive(supervised: bool, seconds: float, mad: bool):
    """The scripted driver on small random tracks, on a road with 10 % less grip than the car file says.  ``mad``:
    after 2 s half of the cars get full throttle and the other half random commands.  Returns how far the car's
    centre got over the edge (m, one value per car, negative = inside) and the share of steps in which the
    supervisor took over."""
    torch.manual_seed(0)
    cfg = replace(eval_config(EnvConfig(), max_time_s=600.0), control_dt=0.02, substeps=3,
                  off_track_margin_m=1e3, max_heading_error_rad=1e3, stall_time_s=1e6)      # never end the run
    env = RacingEnv(load_vehicle(CAR), TrackBatch(random_tracks(CARS, 5, "fs"), ds=1.0), CARS, cfg, device="cpu", seed=0)
    env.fixed_start = (0, 5.0)
    env.reset(torch.arange(CARS))
    driver, supervisor = ScriptedDriver(env), Supervisor(env)
    obs, out, taken = env.observe(), torch.full((CARS,), -9.0), 0.0
    for k in range(int(seconds / 0.02)):
        env.sim.grip[:] = 0.9
        action = driver.act(obs)[0]
        if mad and k >= 100:
            action = action.clone()
            action[::2, 1] = 1.0
            action[1::2] = 2 * torch.rand(CARS // 2, 2) - 1
        if supervised:
            action, over = supervisor.filter(action)
            taken += float(over.float().mean())
        obs = env.step(torch.nan_to_num(action))[0]
        out = torch.maximum(out, torch.maximum(env.lat - env.w_left, -env.lat - env.w_right))
    return out, taken / (k + 1)


def test_mad_driver_is_kept_on_the_road():
    half_width = 0.5 * load_vehicle(CAR).chassis.width_m
    # centre more than half a car width over the edge = all four wheels outside = "off course" in the FS rules
    alone = drive(False, 5.0, mad=True)[0]
    assert (alone[::2] > half_width).any() and (alone[1::2] > half_width).any(), "both faults must be dangerous"
    assert (drive(True, 5.0, mad=True)[0] < half_width).all()


def test_sensible_driver_is_left_alone():
    out, taken = drive(True, 2.5, mad=False)
    assert taken < 0.02 and (out < 0).all()


def one_car(speed: float):
    env = RacingEnv(load_vehicle(CAR), TrackBatch(random_tracks(1, 5, "fs"), ds=1.0), 1,
                    replace(eval_config(EnvConfig(), max_time_s=60.0), control_dt=0.02, substeps=3), device="cpu", seed=0)
    env.fixed_start = (0, speed)
    env.reset(torch.arange(1))
    return env, Supervisor(env)


def test_broken_command_never_reaches_the_car():
    command, over = one_car(10.0)[1].filter(torch.tensor([[float("nan"), 1.0]]))
    assert bool(over) and torch.isfinite(command).all() and float(command[0, 1]) <= 0.0      # brakes, never throttle


@pytest.mark.parametrize("fault", ["frozen", "jump"])
def test_after_an_alarm_control_is_never_given_back(fault):
    env, supervisor = one_car(8.0)
    for k in range(20):
        # harmless small commands; "frozen" repeats one from step 5 to 11, "jump" throws the wheel over once at step 5
        steer = 0.001 * (5 if fault == "frozen" and 5 <= k < 12 else k)
        steer = 0.95 if fault == "jump" and k == 5 else steer
        over = bool(supervisor.filter(torch.tensor([[steer, 0.0]]))[1])
        env.step(torch.tensor([[steer, 0.0]]))
        assert not (over and k < 5), "false alarm on a healthy command"
    assert over and bool(supervisor.stop)


def test_a_rescue_that_slides_too_far_does_not_count():
    env = one_car(15.0)[0]
    command = torch.tensor([[0.3, 0.0]])                                   # a turn that is fine for the normal limit ...
    assert not Supervisor(env).filter(command)[1].any()
    assert Supervisor(env, slip_k=0.0).filter(command)[1].all()            # ... but not when no slide at all is allowed


@pytest.mark.parametrize("measured, planned", [(0.7, 0.94 * 0.7), (1.1, 0.85)])
def test_a_measured_grip_can_only_make_the_supervisor_more_careful(measured, planned):
    supervisor = one_car(10.0)[1]
    supervisor.filter(torch.zeros(1, 2), grip=torch.tensor([measured]))
    assert supervisor.grip.tolist() == pytest.approx([planned])


def test_with_late_commands_the_supervisor_judges_the_car_that_the_command_will_meet():
    # 20 m/s, full throttle and 0.16 s of straight-on commands still on their way: the car will be 3 m further
    env, supervisor = one_car(20.0)
    predictor = DelayPredictor(env, 0.16)
    place = lambda: torch.stack([env.sim.x, env.sim.y]).clone()
    here, where = place(), []
    supervisor.check = lambda action, tid, idx, along, lat, head, vx, *rest: (
        where.append(place()), (torch.zeros(1), torch.zeros(1, 15), torch.zeros(1, 15), torch.zeros(1, 15, 2)))[1]
    with predictor.ahead(env):
        supervisor.filter(torch.zeros(1, 2))
    assert float((where[0] - here).norm()) == pytest.approx(3.2, abs=0.2)      # judged 0.16 s ahead
    assert torch.equal(place(), here)                                          # then put back


@pytest.mark.parametrize("name", ["vx", "vy", "r", "ax", "x", "yaw"])
def test_an_invalid_measurement_brakes_instead_of_breaking_the_chain(name):
    env, supervisor = one_car(15.0)
    predictor = DelayPredictor(env, 0.08, GripMeter(env))

    def decide():
        predictor.observe(env)                                             # must not crash either
        with predictor.ahead(env):
            command, over = supervisor.filter(torch.zeros(1, 2), predictor.meter.grip)
        predictor.sent(command[:, 0], command[:, 1].clamp(min=0), (-command[:, 1]).clamp(min=0), 0.02)
        return command, bool(over)

    decide()
    good = getattr(env.sim, name).clone()
    setattr(env.sim, name, good * float("nan"))
    command, over = decide()
    assert over and torch.isfinite(command).all() and float(command[0, 1]) == -1.0
    setattr(env.sim, name, good)
    command, over = decide()                                               # one bad value is forgiven
    assert not over and torch.isfinite(command).all() and torch.isfinite(predictor.meter.grip).all()


def test_an_invalid_grip_changes_nothing():
    supervisor = one_car(10.0)[1]
    command, _ = supervisor.filter(torch.zeros(1, 2), grip=torch.tensor([float("nan")]))
    assert torch.isfinite(command).all() and torch.isfinite(supervisor.grip).all()


def test_a_driver_that_only_gives_invalid_commands_is_stopped_for_good():
    supervisor = one_car(10.0)[1]
    stopped = [bool(supervisor.filter(torch.full((1, 2), float("nan"))) and supervisor.stop) for _ in range(6)]
    assert not stopped[1] and stopped[-1]                                  # 0.04 s can be one bad measurement, 0.12 s not


def test_a_command_is_limited_to_what_was_checked():
    command, over = one_car(3.0)[1].filter(torch.tensor([[0.0, 3.0]]))
    assert not over and float(command[0, 1]) == 1.0


@pytest.mark.parametrize("grip, stands", [(0.6, True), (0.1, False)])
def test_a_rescue_counts_only_when_the_car_stands_at_its_end(grip, stands):
    # 25 m/s: a wet road needs more than 3 s of braking, ice more than the 10 s simulated: where the car ends is then unknown
    env, supervisor = one_car(25.0)
    supervisor.road.kappa = torch.zeros_like(supervisor.road.kappa)        # a straight, so only the stopping matters
    supervisor.grip = torch.tensor([grip])
    speeds, step = [], supervisor.advance
    supervisor.advance = lambda state, *rest: (lambda out: (speeds.append(float(out[0][3].min())), out)[1])(step(state, *rest))
    _, over = supervisor.filter(torch.zeros(1, 2))
    assert (speeds[-1] < 0.5) == stands and bool(over) != stands


def test_full_braking_is_not_a_broken_driver():
    env, supervisor = one_car(20.0)
    env.sim.vy[:] = 6.0                                                    # a big slide: the supervisor is in control
    for k in range(12):
        _, over = supervisor.filter(torch.tensor([[0.001 * k, -1.0]]))
        assert over
    assert not supervisor.stop


def test_a_car_that_rolls_backwards_is_braked():
    env, supervisor = one_car(5.0)
    env.sim.vx[:] = -5.0
    command, over = supervisor.filter(torch.tensor([[0.0, 0.2]]))
    assert over and float(command[0, 1]) == -1.0


def test_ending_the_check_early_changes_no_decision():
    # the same broken drivers twice: checked to the end, and only until the decision is certain
    def run(early):
        n = 24
        env = RacingEnv(load_vehicle(CAR), TrackBatch(random_tracks(n, 77, "fs"), ds=1.0), n,
                        replace(eval_config(EnvConfig(), max_time_s=60.0), control_dt=0.02, substeps=3), device="cpu", seed=0)
        env.fixed_start = (0, 14.0)
        env.reset(torch.arange(n))
        supervisor, noise, steps, seen = Supervisor(env), torch.Generator().manual_seed(4), [0], []
        if not early:
            supervisor._decided = lambda *_: False
        advance = supervisor.advance
        supervisor.advance = lambda *x: (steps.__setitem__(0, steps[0] + 1), advance(*x))[1]
        wish = torch.zeros(n, 2)
        for _ in range(60):
            wish = (wish + 0.15 * torch.randn(n, 2, generator=noise)).clamp(-1, 1)
            command, over = supervisor.filter(wish)
            seen.append(torch.cat([command, over[:, None].float()], 1))
            env.step(command)
        return torch.stack(seen), steps[0]

    (short, few), (full, many) = run(True), run(False)
    assert torch.equal(short, full) and few < 0.9 * many and 0.05 < float(full[:, :, 2].mean()) < 0.95
