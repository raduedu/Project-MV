"""Tests for the delay predictor: a car whose commands arrive late, driven through it.

Run from the project root:  .venv\\Scripts\\python.exe -m pytest tests/test_predictor.py -q
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import torch

from mv.control.predictor import DelayPredictor
from mv.control.scripted import ScriptedDriver
from mv.envs.racing_env import EnvConfig, RacingEnv
from mv.rl.evaluate import eval_config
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
