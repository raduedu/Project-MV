"""Tests for the delay predictor: a car whose commands arrive late, driven through it.

Run from the project root:  .venv\\Scripts\\python.exe -m pytest tests/test_predictor.py -q
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import pytest
import torch

from mv.control.grip import GripMeter
from mv.control.predictor import DelayPredictor
from mv.control.scripted import ScriptedDriver
from mv.envs.racing_env import EnvConfig, RacingEnv
from mv.rl.evaluate import eval_config, evaluate
from mv.rl.ppo import ActorCritic, PPOConfig
from mv.sim.vehicle_sim import VehicleSim
from mv.track.generator import random_tracks
from mv.track.track import TrackBatch
from mv.vehicle.params import load_vehicle

ROOT = Path(__file__).resolve().parents[1]


class LateSim(VehicleSim):
    """A car whose commands spend ``len(pipe)`` physics steps on their way to the wheels."""

    def step(self, *command):
        self.pipe.append(command)
        super().step(*self.pipe.popleft())


def make_env(delay_steps: int) -> RacingEnv:
    car = load_vehicle(next((ROOT / "vehicles" / "library").glob("*gt3*.yaml")))
    env = RacingEnv(car, TrackBatch(random_tracks(3, seed=5), device="cpu"), 3, eval_config(EnvConfig()))
    env.fixed_start = (0, 20.0)
    env.reset(torch.arange(3))
    env.sim.__class__ = LateSim
    env.sim.pipe = deque([(torch.zeros(3),) * 3] * delay_steps)
    return env


def drive(env: RacingEnv, predictor: DelayPredictor | None, seconds: float) -> list[torch.Tensor]:
    """Rule-based driver; returns x, y, yaw, speed of every car after each decision (stops at a crash)."""
    driver, path = ScriptedDriver(env), []
    for _ in range(round(seconds / env.cfg.control_dt)):
        action = driver.act(predictor.observe(env) if predictor else env.observe())[0].clamp(-1, 1)
        if predictor:
            predictor.sent(action[:, 0], action[:, 1].clamp(min=0), (-action[:, 1]).clamp(min=0), env.cfg.control_dt)
        done = env.step(action)[2]
        if done.any():
            break
        path.append(torch.stack([env.sim.x, env.sim.y, env.sim.yaw, env.sim.vx], 1))
    return path


def test_predicted_observation_is_the_one_seen_when_the_command_arrives():
    # 64 ms: not a whole number of decisions (40 ms), and at speed the car moves past several track points
    env = make_env(8)
    predictor = DelayPredictor(env, 0.064)
    drive(env, predictor, 6.0)
    place = env.idx.clone(), env.lat.clone(), env.sim.x.clone()
    seen = predictor.observe(env)
    assert torch.equal(place[0], env.idx) and torch.equal(place[1], env.lat) and torch.equal(place[2], env.sim.x)
    now = env.observe()
    for _ in range(8):                                   # let the commands on their way arrive
        env.sim.step(*(torch.zeros(3),) * 3)
    for _ in range(3):
        env._locate()
    later = env.observe()
    assert (now - later).abs().max() > 0.05              # the car really moved on in the meantime
    assert torch.allclose(seen, later, atol=2e-3)


def test_with_a_predictor_a_late_car_drives_like_one_without_delay():
    # Same car, same driver, 160 ms = 4 decisions.  The reference has no delay, but coasts for the same 4
    # decisions first (that is when a late car's first command arrives), so the two paths must coincide.
    reference = make_env(0)
    for _ in range(4):
        reference.step(torch.zeros(3, 2))
    path = drive(reference, None, 7.84)
    late = make_env(20)
    with_predictor = drive(late, DelayPredictor(late, 0.16), 8.0)
    without = drive(make_env(20), None, 8.0)
    assert len(path) == 196 and len(with_predictor) == 200
    apart = max(float((a[:, :2] - b[:, :2]).norm(dim=1).max()) for a, b in zip(with_predictor[4:], path))
    assert apart < 0.05                                  # metres; a predictor that forgets the sent commands: 17 m
    assert len(without) < 200                            # without prediction the same driver leaves the track


def test_the_grip_is_found_while_driving_even_with_late_commands():
    env = make_env(10)                                   # 80 ms
    env.sim.grip[:] = torch.tensor([0.72, 0.97, 1.06])
    meter = GripMeter(env)
    drive(env, DelayPredictor(env, 0.08, meter), 14.0)
    assert (meter.grip - env.sim.grip).abs().max() < 0.004     # commands taken 8 ms too early or too late give 0.005-0.009


def test_the_evaluation_tells_the_driver_the_measured_grip():
    env = make_env(0)
    at, heard = env.obs_layout["car_desc"].start + 2, []

    class Listener(ScriptedDriver):
        def act(self, obs, *a, **k):
            heard.append(obs[:, at].clone())
            return super().act(obs, *a, **k)

    evaluate(Listener(env), env.vp, env.tracks.tracks, "cpu", laps=1, cfg=EnvConfig(), grip=0.93, bold=1.04)
    told = heard[375] / float(env.car_desc[2])           # after 15 s, as a share of the car file's grip
    assert (told - 1.04 * 0.93).abs().max() < 0.01


def test_noise_on_a_long_straight_does_not_change_the_measured_grip():
    env = make_env(0)
    env.sim.grip[:] = 0.85
    meter = GripMeter(env)
    drive(env, DelayPredictor(env, 0.0, meter), 14.0)
    known, noise, nothing = meter.grip.clone(), torch.Generator().manual_seed(1), torch.zeros(3)
    assert (known - 0.85).abs().max() < 0.01
    env.sim.vy, env.sim.r, env.sim.ay, env.sim.steer = nothing, nothing, nothing, nothing
    for _ in range(500):                                 # 20 s straight ahead with sensor noise
        true = env.sim.vx, env.sim.vy, env.sim.r
        env.sim.vx, env.sim.vy, env.sim.r = (v + s * torch.randn(3, generator=noise) for v, s in zip(true, (0.05, 0.2, 0.0035)))
        meter.look(env.sim)
        env.sim.vx, env.sim.vy, env.sim.r = true
        for _ in range(5):
            env.sim.step(nothing, nothing + 0.3, nothing)
        meter.acted(nothing, nothing + 0.3, nothing, 0.04)
    assert (meter.grip - known).abs().max() < 0.01


def test_no_time_is_lost_when_a_decision_is_not_a_whole_number_of_physics_steps():
    env = make_env(0)
    predictor, arrived = DelayPredictor(env, 0.08), []
    predictor.meter = type("Meter", (), {"acted": staticmethod(lambda *command: arrived.append(1))})
    for _ in range(100):
        predictor.sent(torch.zeros(3), torch.zeros(3), torch.zeros(3), 0.043)
    assert abs(len(arrived) * 0.008 - 4.3) < 0.01


def test_boldness_is_refused_for_a_driver_that_never_learnt_what_the_grip_means():
    env = make_env(0)
    net = ActorCritic(env.num_obs, 2, PPOConfig())
    net.obs_norm.var[:] = 1.0
    net.obs_norm.var[env.obs_layout["car_desc"].start + 2] = 0.0     # trained on one car: this input never changed
    with pytest.raises(ValueError, match="one car"):
        evaluate(net, env.vp, env.tracks.tracks, "cpu", laps=1, cfg=EnvConfig(), bold=1.04)
