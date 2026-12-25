"""Tests for the core of Project MV: parameters, tracks, physics, sensors, environment, learning.

Run from the project root:  .venv\\Scripts\\python.exe -m pytest tests/test_core.py -q

Each test checks one thing against a number that can be worked out by hand,
so a failure points at a specific piece of the simulator.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from mv.ac.acd import derive_key
from mv.ac.car_import import parse_ini, parse_lut
from mv.control.scripted import ScriptedDriver
from mv.envs.racing_env import EnvConfig, RacingEnv
from mv.rl.evaluate import eval_config, evaluate
from mv.rl.ppo import PPO, PPOConfig, load_policy
from mv.sim.vehicle_sim import VehicleSim, _pacejka_bc
from mv.track.generator import PRESETS, random_tracks
from mv.track.track import Track, TrackBatch
from mv.vehicle.params import G, load_vehicle

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = sorted((ROOT / "vehicles" / "library").glob("*.yaml"))


def circle_track(radius: float = 100.0, half_width: float = 6.0, ds: float = 1.0, clockwise: bool = False) -> Track:
    a = np.linspace(0, 2 * np.pi, 2000, endpoint=False)
    if clockwise:
        a = -a
    xy = np.stack([radius * np.cos(a), radius * np.sin(a)], axis=1)
    return Track.from_centerline(xy, half_width, half_width, ds=ds, name="circle")


@pytest.fixture(scope="module")
def car():
    assert LIBRARY, "no vehicle files in vehicles/library"
    path = next((p for p in LIBRARY if "gt3" in p.name), LIBRARY[0])
    return load_vehicle(path)


def quiet_config(**kw) -> EnvConfig:
    """Environment config without randomness, for repeatable tests."""
    from dataclasses import replace
    # eval_config is strict (no rejoining); settings given explicitly by a test win
    return replace(eval_config(EnvConfig(**kw), max_time_s=kw.get("max_episode_s", 600.0)), **kw)


# ---------------------------------------------------------------- data import
def test_acd_key_is_stable():
    # This key decodes the real archive (checked by reading car.ini from the game).
    assert derive_key("ks_porsche_911_gt3_rs") == "220-73-230-18-22-143-15-116"


def test_ini_and_lut_parsers():
    ini = parse_ini("[A]\nX=1 ; comment\nY = 2,3\n\n[B]\nZ=hello // other comment\n")
    assert ini == {"A": {"X": "1", "Y": "2,3"}, "B": {"Z": "hello"}}
    x, y = parse_lut("1000|50\n0|10 ; c\nbad line\n2000|80\n")
    assert x.tolist() == [0, 1000, 2000] and y.tolist() == [10, 50, 80]


# ---------------------------------------------------------------- vehicles
@pytest.mark.parametrize("path", LIBRARY, ids=lambda p: p.stem)
def test_library_vehicle_loads_and_simulates(path):
    vp = load_vehicle(path)
    sim = VehicleSim(vp, 4, "cpu")
    ids = torch.arange(4)
    from mv.vehicle.summary import top_speed
    v_top = top_speed(vp)                                    # speeds scaled to what the car can do
    sim.reset(ids, torch.zeros(4), torch.zeros(4), torch.zeros(4), torch.tensor([0.0, 0.12, 0.35, 0.7]) * v_top)
    steer = torch.tensor([0.0, 0.2, -0.1, 0.02])
    for _ in range(500):                                     # 2 s of driving
        sim.step(steer, torch.ones(4) * 0.7, torch.zeros(4))
    for a in (sim.x, sim.y, sim.vx, sim.vy, sim.r, sim.soc):
        assert torch.isfinite(a).all()
    assert (sim.vx > 1.0).all(), "every car should be moving forward"


def test_pacejka_shape_factors():
    b, c = _pacejka_bc(peak_slip_deg=8.0, falloff=0.9)
    f = lambda a: math.sin(c * math.atan(b * a))             # noqa: E731
    assert f(math.radians(8.0)) == pytest.approx(1.0, abs=1e-6)       # peak where we asked for it
    assert f(math.radians(89.0)) == pytest.approx(0.9, abs=0.02)      # sliding grip = falloff level


def test_sign_conventions(car):
    """Positive steering = left turn = positive yaw rate, car moves towards +y."""
    sim = VehicleSim(car, 1, "cpu")
    sim.reset(torch.arange(1), torch.zeros(1), torch.zeros(1), torch.zeros(1), torch.tensor([20.0]))
    for _ in range(250):
        sim.step(torch.tensor([0.15]), torch.tensor([0.2]), torch.zeros(1))
    assert float(sim.r) > 0 and float(sim.y) > 0 and float(sim.yaw) > 0
    assert float(sim.ay) > 0


def test_braking_matches_tyre_grip(car):
    """A full stop from 100 km/h should average close to the tyre friction limit."""
    sim = VehicleSim(car, 1, "cpu")
    v0 = 100 / 3.6
    sim.reset(torch.arange(1), torch.zeros(1), torch.zeros(1), torch.zeros(1), torch.tensor([v0]))
    while float(sim.vx) > 0.5:
        sim.step(torch.zeros(1), torch.zeros(1), torch.ones(1))
    decel_g = v0 ** 2 / (2 * float(sim.x)) / G
    mu = 0.5 * (car.tire_front.mu_long + car.tire_rear.mu_long)
    assert 0.75 * mu < decel_g < 1.25 * mu, f"mean deceleration {decel_g:.2f} g vs tyre mu {mu:.2f}"
    assert abs(float(sim.y)) < 0.05, "straight-line braking must stay straight"


def test_standstill_is_stable(car):
    sim = VehicleSim(car, 1, "cpu")
    sim.reset(torch.arange(1), torch.zeros(1), torch.zeros(1), torch.zeros(1), torch.zeros(1))
    for _ in range(1000):
        sim.step(torch.tensor([0.5]), torch.zeros(1), torch.ones(1))
    assert abs(float(sim.vx)) < 0.05 and abs(float(sim.x)) < 0.05 and abs(float(sim.r)) < 0.01


def test_energy_bookkeeping(car):
    """Kinetic energy gained can never exceed the energy the powertrain could deliver."""
    from mv.vehicle.summary import unit_peak_power_kw
    sim = VehicleSim(car, 1, "cpu")
    sim.reset(torch.arange(1), torch.zeros(1), torch.zeros(1), torch.zeros(1), torch.zeros(1))
    t = 0.0
    while t < 8.0:
        sim.step(torch.zeros(1), torch.ones(1), torch.zeros(1))
        t += sim.dt
    kinetic = 0.5 * car.chassis.mass_kg * float(sim.vx) ** 2
    available = sum(unit_peak_power_kw(u) for u in car.powertrain.units) * 1000.0 * t
    assert kinetic < available


def test_car_without_abs_loses_steering_when_brakes_lock():
    """No ABS (the generic FS car): stamping on the brakes mid-corner locks the wheels,
    and locked wheels cannot steer - the car must run wider than with gentle braking."""
    vp = load_vehicle(ROOT / "vehicles" / "library" / "fs_generic_ev.yaml")
    assert not vp.electronics.abs
    sim = VehicleSim(vp, 2, "cpu")
    ids = torch.arange(2)
    sim.reset(ids, torch.zeros(2), torch.zeros(2), torch.zeros(2), torch.full((2,), 12.0))    # slow enough that downforce is small
    steer = torch.full((2,), 0.35)
    brake = torch.tensor([1.0, 0.3])                       # car 0 stamps on the pedal, car 1 brakes gently
    for _ in range(int(0.6 / sim.dt)):
        sim.step(steer, torch.zeros(2), brake)
    assert float(sim.yaw[0]) < 0.6 * float(sim.yaw[1]), "locked wheels should turn the car far less"
    assert torch.isfinite(sim.x).all() and torch.isfinite(sim.yaw).all()


# ---------------------------------------------------------------- tracks
def test_circle_track_geometry():
    t = circle_track(100.0, 6.0)
    assert t.length == pytest.approx(2 * math.pi * 100, rel=1e-3)
    assert np.allclose(t.kappa, 1 / 100, rtol=0.01)
    assert t.turning_direction() == "counter-clockwise"
    # counter-clockwise: the left edge is the inside of the circle
    assert np.allclose(np.linalg.norm(t.left_xy, axis=1), 94.0, atol=0.05)
    assert np.allclose(np.linalg.norm(t.right_xy, axis=1), 106.0, atol=0.05)
    cw = circle_track(100.0, 6.0, clockwise=True)
    assert cw.turning_direction() == "clockwise" and np.allclose(cw.kappa, -1 / 100, rtol=0.01)


@pytest.mark.parametrize("preset", ["circuit", "fs", "mixed"])
def test_generated_tracks_are_valid(preset):
    cfg = PRESETS[preset]
    for t in random_tracks(6, seed=3, cfg=preset):
        assert cfg.length_m[0] * 0.7 < t.length < cfg.length_m[1] * 1.15
        assert t.min_radius() >= cfg.min_radius_m[0] * 0.99
        assert t.self_clearance() >= cfg.min_clearance_m
        assert np.isfinite(t.xy).all() and (t.w_left > 0).all()
        # closed and evenly sampled
        seg = np.linalg.norm(np.diff(np.vstack([t.xy, t.xy[:1]]), axis=0), axis=1)
        assert np.allclose(seg, t.ds, rtol=0.05)


def test_track_save_load(tmp_path):
    t = random_tracks(1, seed=1, cfg="fs")[0]
    t.save(tmp_path / "t.npz")
    u = Track.load(tmp_path / "t.npz")
    assert np.allclose(t.xy, u.xy) and np.allclose(t.kappa, u.kappa) and u.ds == pytest.approx(t.ds)


def test_track_batch_replace_and_wrap():
    a, b = circle_track(50.0), circle_track(120.0)
    batch = TrackBatch([a, a], ds=1.0, min_points=b.n)
    batch.replace(1, b)
    assert int(batch.n[1]) == b.n and float(batch.length[1]) == pytest.approx(b.length)
    tid = torch.tensor([0, 1])
    idx = torch.tensor([a.n + 3, -1])
    assert batch.wrap(tid, idx).tolist() == [3, b.n - 1]


# ---------------------------------------------------------------- sensors + environment
def make_env(car, track, n=1, **kw) -> RacingEnv:
    env = RacingEnv(car, TrackBatch([track], ds=track.ds), n, quiet_config(**kw), device="cpu")
    env.fixed_start = (0, 0.0)
    env.reset(torch.arange(n))
    return env


def test_observation_layout(car):
    env = make_env(car, circle_track(), n=3)
    obs = env.observe()
    assert obs.shape == (3, env.num_obs) and torch.isfinite(obs).all()
    assert sum(s.stop - s.start for s in env.obs_layout.values()) == env.num_obs
    assert torch.allclose(obs[:, env.obs_layout["kappa"]], torch.full((3, len(env.cfg.lookahead_m)), 0.25), atol=0.01)


def test_lidar_on_circle_matches_geometry(car):
    """Car on the centre line of a circular track, pointing along it."""
    radius, half = 100.0, 6.0
    env = make_env(car, circle_track(radius, half))
    d = env._lidar(torch.arange(1))[0]
    ang = list(env.cfg.lidar_angles_deg)
    assert float(d[ang.index(90)]) == pytest.approx(half, rel=0.03)        # straight left: inner edge
    assert float(d[ang.index(-90)]) == pytest.approx(half, rel=0.03)       # straight right: outer edge
    ahead = math.sqrt((radius + half) ** 2 - radius ** 2)                  # tangent ray meets the outer edge
    assert float(d[ang.index(0)]) == pytest.approx(ahead, rel=0.03)
    assert (d <= env.cfg.lidar_range_m + 1e-3).all() and (d > 0).all()


def test_blind_mode_hides_far_preview(car):
    env = make_env(car, circle_track())
    env.horizon[:] = 40.0
    k = env.observe()[0, env.obs_layout["kappa"]]
    far = torch.tensor(env.cfg.lookahead_m) > 40.0
    assert (k[far] == 0).all() and (k[~far] != 0).all()


def test_scripted_driver_laps_a_circle_and_timing_is_consistent(car):
    track = circle_track(80.0, 6.0)
    env = make_env(car, track)
    res = evaluate(ScriptedDriver(env), car, [track], "cpu", laps=2, record=True)[0]
    assert res.finished, f"scripted driver failed: {res.end_reason} after {res.distance_m:.0f} m"
    assert res.off_track_steps == 0
    # flying lap time must equal lap length / mean speed over that lap
    tr = res.trace
    lap2 = tr["t"] > res.lap_times[0]
    mean_speed = tr["speed"][lap2].mean()
    assert res.flying_lap == pytest.approx(track.length / mean_speed, rel=0.03)
    # and the speed must respect the grip limit: v^2 / R below the tyre limit (plus downforce margin)
    assert tr["speed"].max() ** 2 / 80.0 < 1.6 * car.tire_rear.mu_lat * G


def test_scripted_driver_completes_random_tracks(car):
    tracks = random_tracks(3, seed=11, cfg="mixed")
    env = make_env(car, tracks[0])
    res = evaluate(ScriptedDriver(env), car, tracks, "cpu", laps=1)
    assert all(r.finished for r in res), [(r.track, r.end_reason, round(r.distance_m)) for r in res]


def test_leaving_the_track_ends_the_episode(car):
    env = make_env(car, circle_track(80.0, 6.0))
    env.sim.vx[:] = 30.0
    terminated = torch.zeros(1, dtype=torch.bool)
    total = 0.0
    for _ in range(200):                                     # full throttle, no steering, on a circle
        _, rew, terminated, _, info = env.step(torch.tensor([[0.0, 1.0]]))
        total += float(rew)
        if terminated.any():
            break
    assert terminated.any() and bool(info["off"][0])
    assert float(rew) < -env.cfg.crash_penalty * 0.9


def test_progress_reward_equals_distance(car):
    track = circle_track(200.0, 8.0)
    env = make_env(car, track, smooth_penalty=0.0)
    env.sim.vx[:] = 20.0
    driver = ScriptedDriver(env)
    obs, total = env.observe(), 0.0
    for _ in range(100):
        a, _, _ = driver.act(obs)
        obs, rew, *_ = env.step(a)
        total += float(rew)
    assert total == pytest.approx(env.cfg.progress_scale * float(env.s_total[0]), rel=1e-3)
    # 100 decisions = 4 s starting at 20 m/s: somewhere between coasting and hard acceleration
    assert 60.0 < float(env.s_total[0]) < 140.0


# ---------------------------------------------------------------- learning
def test_ppo_runs_and_checkpoints(car, tmp_path):
    tracks = TrackBatch(random_tracks(4, seed=2, cfg="mixed"), ds=1.0)
    env = RacingEnv(car, tracks, 32, EnvConfig(), device="cpu", seed=1)
    ppo = PPO(env, PPOConfig(rollout_steps=8, epochs=2, minibatches=2, hidden=(32, 32)))
    for _ in range(2):
        stats = ppo.collect()
        out = ppo.update()
    assert math.isfinite(out["kl"]) and math.isfinite(out["value_loss"]) and stats["speed"] >= 0
    ppo.save(tmp_path / "m.pt")
    before = ppo.net.act(ppo.obs, deterministic=True)[0]
    other = PPO(env, ppo.cfg)
    other.load(tmp_path / "m.pt")
    assert torch.allclose(before, other.net.act(ppo.obs, deterministic=True)[0], atol=1e-5)



def test_distillation_copies_a_trained_driver_into_a_bigger_network(car):
    """WP30: a wider network copies an existing driver (same input scaling, buffered
    distillation) far more closely than one gradient step per decision does, and the
    KL stop ends an update that would change the copied driver too much."""
    from mv.rl.pretrain import warm_start
    tracks = TrackBatch(random_tracks(4, seed=2, cfg="mixed"), ds=1.0)
    env = RacingEnv(car, tracks, 64, EnvConfig(), device="cpu", seed=1)
    teacher = PPO(env, PPOConfig(rollout_steps=8, epochs=1, minibatches=2, hidden=(32, 32)))
    warm_start(teacher, env.scripted_teacher(), steps=30, critic_updates=1, printer=lambda *_: None)
    tnet = teacher.net

    class T:
        obs_norm = tnet.obs_norm

        def act(self, obs, deterministic=True):
            return tnet.act(obs, deterministic=True)

    def copy_error(**kw):
        torch.manual_seed(0)
        student = PPO(env, PPOConfig(rollout_steps=8, epochs=4, minibatches=4, hidden=(128, 128), kl_stop=1.5))
        warm_start(student, T(), steps=40, noise=0.05, critic_updates=0, printer=lambda *_: None, **kw)
        obs = env.observe()
        err = float((student.net.act(obs, True)[0] - tnet.act(obs, True)[0]).pow(2).mean())
        return err, student

    plain, _ = copy_error()
    distilled, student = copy_error(buffer_steps=20, grad_steps=8, batch=512, lr=1e-3)
    assert distilled < 0.7 * plain                 # ~2x here; 90x at full scale (log WP30)
    assert torch.equal(student.net.obs_norm.mean, tnet.obs_norm.mean)
    # an absurd learning rate must trip the KL stop instead of running all 16 mini-batches
    student.lr = 1.0
    for g in student.opt.param_groups:
        g["lr"] = 1.0
    student.collect()
    assert student.update().get("stopped_early") == 1.0


def test_evaluate_gives_up_on_a_driver_that_does_not_move(car):
    env = make_env(car, circle_track())

    class Parked:
        def act(self, obs, deterministic=True):
            z = torch.zeros(obs.shape[0])
            return torch.zeros(obs.shape[0], 2), z, z

    res = evaluate(Parked(), car, [circle_track()], "cpu")[0]
    assert not res.finished and res.end_reason in ("stalled", "slow")


def test_one_driver_can_train_on_several_cars():
    """MultiCarEnv presents several car models as one environment to PPO."""
    from mv.envs.multi_car import MultiCarEnv
    from mv.rl.pretrain import warm_start
    vps = [load_vehicle(p) for p in LIBRARY]
    tracks = TrackBatch(random_tracks(4, seed=8, cfg="mixed"), ds=1.0)
    env = MultiCarEnv(vps, tracks, 8 * len(vps), EnvConfig(), device="cpu", seed=3)
    obs = env.observe()
    assert obs.shape == (env.n, env.num_obs)
    desc = obs[:, env.obs_layout["car_desc"]]
    assert not torch.allclose(desc[0], desc[-1]), "different cars must have different descriptors"
    ppo = PPO(env, PPOConfig(rollout_steps=8, epochs=1, minibatches=2, hidden=(32, 32)))
    info = warm_start(ppo, env.scripted_teacher(), steps=20, critic_updates=1, printer=lambda *_: None)
    assert math.isfinite(info["imitation_error"])
    ppo.collect()
    out = ppo.update()
    assert math.isfinite(out["value_loss"])
    env.tracks_replaced(torch.tensor([0, 1]))
    assert torch.isfinite(env.observe()).all()


@pytest.mark.parametrize("preset", ["gp", "fs_segments", "complex"])
def test_segment_tracks_are_closed_valid_and_have_braking_zones(preset):
    from mv.track.segments import SEGMENT_PRESETS, segment_track
    cfg = SEGMENT_PRESETS[preset]
    rng = np.random.default_rng(5)
    long_straights = 0
    for _ in range(6):
        t = segment_track(rng, preset)
        assert t.min_radius() >= cfg.min_radius_m * 0.99
        assert t.self_clearance() >= cfg.min_clearance_m
        assert t.length <= cfg.max_length_m * 1.02
        seg = np.linalg.norm(np.diff(np.vstack([t.xy, t.xy[:1]]), axis=0), axis=1)
        assert np.allclose(seg, t.ds, rtol=0.05)            # closed: last point joins the first
        straight = np.abs(t.kappa) < 1 / 800.0
        run = best = 0
        for s in np.concatenate([straight, straight]):
            run = run + 1 if s else 0
            best = max(best, run)
        long_straights += min(best, t.n) * t.ds >= cfg.long_straight_m[0] * 0.8
    assert long_straights >= 3, "most circuits should contain a long straight"



def test_complex_tracks_fold_back_like_real_circuits():
    """WP31: the section layout turns more in total (left AND right) than the
    feature layout - real circuits fold back on themselves (winding about 3.5
    full circles per lap, against about 2 for a convex "go round once" shape) -
    and every lap has quick left-right changes (chicanes or esses)."""
    from mv.track.segments import segment_track

    def winding(t):
        return float(np.abs(t.kappa).sum() * t.ds / (2 * np.pi))

    def quick_switches(t):                      # sign change of clear curvature within 60 m
        k = np.where(np.abs(t.kappa) > 1 / 150.0, np.sign(t.kappa), 0.0)
        idx = np.flatnonzero(k)
        sg = k[idx]
        gaps = np.diff(idx) * t.ds
        return int(((sg[1:] != sg[:-1]) & (gaps < 60.0)).sum())

    cx = [segment_track(100 + i, "complex") for i in range(6)]
    gp = [segment_track(100 + i, "gp") for i in range(6)]
    assert np.mean([winding(t) for t in cx]) > np.mean([winding(t) for t in gp]) + 0.4
    assert sum(quick_switches(t) > 0 for t in cx) >= 5


def test_preset_mix_draws_from_both_generators():
    ts = random_tracks(12, seed=4, cfg="mixed+gp")
    kinds = {t.meta.get("generator") for t in ts}
    assert "segments" in kinds and kinds & {"polygon", "spline"}


def test_blind_view_limits_preview_and_lidar(car):
    env = make_env(car, circle_track(300.0, 6.0))
    env.set_view(30.0)
    obs = env.observe()[0]
    lidar_m = (obs[env.obs_layout["lidar"]] ** 2) * env.cfg.lidar_range_m       # undo the sqrt scaling
    assert float(lidar_m.max()) <= 30.0 + 1e-3
    far = torch.tensor(env.cfg.lookahead_m) > 30.0
    assert (obs[env.obs_layout["kappa"]][far] == 0).all()
    env.set_view(None)
    assert float(((env.observe()[0][env.obs_layout["lidar"]] ** 2) * env.cfg.lidar_range_m).max()) > 30.0


def test_memory_holds_past_car_states(car):
    cfg = quiet_config(history_steps=4, history_every=2)
    env = RacingEnv(car, TrackBatch([circle_track()]), 1, cfg, device="cpu")
    env.fixed_start = (0, 0.0)
    env.reset(torch.arange(1))
    lay = env.obs_layout
    assert lay["history"].stop == env.num_obs and lay["history"].stop - lay["history"].start == 4 * 15
    cores = []
    for i in range(12):
        cores.append(env._core(torch.arange(1))[0].clone())     # state before this decision's physics...
        obs, *_ = env.step(torch.tensor([[0.0, 1.0]]))
    cores.append(env._core(torch.arange(1))[0].clone())         # ...and the current one
    hist = obs[0, lay["history"]].reshape(4, 15)
    # sample j (1-based) is the state j*every decisions before the current one
    for j in range(1, 5):
        assert torch.allclose(hist[j - 1], cores[-1 - 2 * j].clamp(-5, 5), atol=1e-5)


def test_edge_points_lie_on_the_track_edges(car):
    """WP85: turned back into map coordinates, every point is on its edge, evenly spread over 6 s of road."""
    tracks = TrackBatch(random_tracks(3, seed=4, cfg="circuit"))
    env = RacingEnv(car, tracks, 16, quiet_config(edge_points=10), device="cpu", seed=1)
    env.sim.vx[:8] = 3.0                                                            # slow cars still see 60 m
    for view in (None, 100.0):
        env.set_view(view)
        p = env.observe()[:, env.obs_layout["edge_points"]].view(16, 2, 2, 10)      # car, edge, ahead/left, point
        span = 6.0 * env.sim.vx.clamp(min=10.0)
        dist = span[:, None] * torch.arange(1, 11) / 10
        ahead, left = (p * span.view(-1, 1, 1, 1)).unbind(2)
        c, s = torch.cos(env.sim.yaw).view(-1, 1, 1), torch.sin(env.sim.yaw).view(-1, 1, 1)
        world = torch.stack([env.sim.x.view(-1, 1, 1) + ahead * c - left * s,
                             env.sim.y.view(-1, 1, 1) + ahead * s + left * c], -1)
        at = tracks.wrap(env.tid, env.idx[:, None] + torch.round(dist / tracks.ds).long())
        edges = torch.stack([e[env.tid[:, None], at] for e in (tracks.left, tracks.right)], 1)
        hidden = dist > (view or 1e9)
        assert (world - edges).norm(dim=-1).transpose(1, 2)[~hidden].max() < 0.01
        assert (p.permute(0, 3, 1, 2)[hidden] == 0).all() and bool(hidden.any()) == (view is not None)


def test_a_grown_driver_drives_the_same_and_reads_the_new_inputs_at_unit_scale(car):
    """WP85: extra inputs start with zero weight, scaled by what the cars see (not frozen at the default scale)."""
    spec = importlib.util.spec_from_file_location("train_script", Path(__file__).parent.parent / "scripts" / "train.py")
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    small = PPOConfig(rollout_steps=8, epochs=1, minibatches=2, hidden=(32, 32), symmetric=True)
    old, new = (PPO(RacingEnv(car, TrackBatch(random_tracks(3, seed=4, cfg="circuit")), 256, EnvConfig(**more),
                              device="cpu", seed=1), small) for more in ({}, dict(edge_points=10, history_steps=3)))
    old.collect(), old.update()
    old.net.obs_norm.count.fill_(2e9)                                               # a driver with billions of decisions
    n = old.env.num_obs
    assert train.load_grown(old.net, old.net.state_dict()) is None
    assert train.load_grown(new.net, old.net.state_dict()) == n
    train.measure_new_inputs(new, n)
    obs = new.obs
    assert torch.allclose(new.net.wish(obs), old.net.wish(obs[:, :n]), atol=1e-5)
    assert torch.allclose(new.net.value(obs), old.net.value(obs[:, :n]), atol=1e-5)
    moving = obs[:, n:].std(0) > 1e-3                                                # not: battery of a petrol car
    scaled = new.net.obs_norm(obs)[:, n:].std(0)[moving]
    assert moving.float().mean() > 0.9 and 0.4 < scaled.min() and scaled.max() < 2.5
    new.collect(), new.update()
    assert new.net.actor[0].weight[:, n:].abs().max() > 0                           # and it starts to use them


def test_told_grip_changes_what_the_driver_hears_not_the_car(car):
    """WP87/WP88: the boldness dial moves one input only; with tell_grip that input follows the real grip."""
    track = TrackBatch([circle_track()])
    plain, bold = (RacingEnv(car, track, 4, quiet_config(told_grip=k), device="cpu", seed=1) for k in (1.0, 1.06))
    at = plain.obs_layout["car_desc"].start + 2
    a, b = plain.observe(), bold.observe()
    assert torch.allclose(b[:, at], a[:, at] * 1.06) and torch.equal(plain.sim.grip, bold.sim.grip)
    a[:, at] = b[:, at]
    assert torch.equal(a, b)
    env = RacingEnv(car, track, 64, EnvConfig(vary_car=True, tell_grip=True), device="cpu", seed=1)
    assert torch.allclose(env.observe()[:, at] / a[0, at] * 1.06, env.sim.grip, atol=1e-5) and env.sim.grip.std() > 0.02


def test_steering_noise_shrinks_with_speed(car):
    """WP88: a quarter of the noise at twice the speed, none of it on the pedal, and PPO scores it the same way."""
    env = RacingEnv(car, TrackBatch([circle_track()]), 3, quiet_config(), device="cpu", seed=1)
    net = PPO(env, PPOConfig(rollout_steps=4, hidden=(16, 16), steer_noise_v0=28.0)).net
    obs = env.observe()
    obs[:, 0] = torch.tensor([10.0, 28.0, 56.0]) / 50.0
    std = net.dist(net.wish(obs), obs).stddev
    assert torch.allclose(std[:, 0] / std[0, 0], torch.tensor([1.0, 1.0, 0.25])) and (std[:, 1] == std[0, 1]).all()
    action, logp, _ = net.act(obs)
    assert torch.allclose(net.dist(net.wish(obs), obs).log_prob(action).sum(-1), logp)


def test_recover_on_crash_puts_the_car_back_and_continues(car):
    cfg = quiet_config(recover_on_crash=True, max_recoveries=2)
    env = RacingEnv(car, TrackBatch([circle_track(80.0, 6.0)]), 1, cfg, device="cpu")
    env.fixed_start = (0, 0.0)
    env.reset(torch.arange(1))
    env.sim.vx[:] = 35.0                                     # far too fast for an 80 m circle, no steering
    recovered, terminated = 0, False
    for _ in range(600):
        _, rew, term, _, info = env.step(torch.tensor([[0.0, 1.0]]))
        if bool(info["recovered"][0]):
            recovered += 1
            assert float(rew[0]) < -env.cfg.crash_penalty * 0.9          # the mistake still costs
            assert abs(float(env.lat[0])) < 0.5 and abs(float(env.head_err[0])) < 0.05   # back on, pointing the right way
        if bool(term[0]):
            terminated = True
            break
    assert recovered == 2 and terminated, "two rejoins, then the third off ends the episode"


def test_lap_memory_remembers_last_lap(car):
    track = circle_track(120.0, 8.0)
    cfg = quiet_config(lap_memory=True)
    env = RacingEnv(car, TrackBatch([track]), 1, cfg, device="cpu")
    env.fixed_start = (0, 0.0)
    env.reset(torch.arange(1))
    lay = env.obs_layout["lap_memory"]
    n = len(env.cfg.lookahead_m)
    driver = ScriptedDriver(env)
    obs = env.observe()
    assert (obs[0, lay][2 * n:] == 0).all(), "nothing is known before the first lap"
    speeds = []
    while int(env.lap_count[0]) < 2:
        a, _, _ = driver.act(obs)
        obs, *_ = env.step(a)
        speeds.append(float(env.sim.vx[0]))
    block = obs[0, lay]
    known = block[2 * n:]
    assert (known == 1).all(), "after a full lap every section ahead has a memory"
    v_last = block[:n] * 50.0
    # on a constant circle the remembered speed ahead is close to the speed actually driven
    assert float(v_last[:10].mean()) == pytest.approx(float(np.mean(speeds[-50:])), rel=0.1)
    u_last = block[n:2 * n]
    assert 0.2 < float(u_last.mean()) < 1.5                  # a cautious driver: below the limit, but not idle


def test_car_variation_changes_the_car_and_tells_the_driver(car):
    """vary_car: the physics changes AND the car description in the observation changes to match."""
    from dataclasses import replace
    tracks = TrackBatch([circle_track(300.0, 8.0)])
    env = RacingEnv(car, tracks, 64, replace(EnvConfig(), vary_car=True, rand_grip=(1, 1), rand_mass=(1, 1),
                                             rand_power=(1, 1), rand_aero=(1, 1)), device="cpu", seed=4)
    lay = env.obs_layout["car_desc"]
    desc = env.observe()[:, lay]
    assert desc[:, 0].std() > 0.01, "mass entry must differ between cars"
    # the description matches the physics actually simulated
    assert torch.allclose(desc[:, 0], env.car_desc[0] * env.sim.mass_scale, rtol=1e-5)
    assert torch.allclose(desc[:, 1], env.car_desc[1] * env.sim.power_scale / env.sim.mass_scale, rtol=1e-5)
    # more power per kg -> more acceleration, full throttle, straight on.  At 45 m/s acceleration is
    # power-limited (at low speed it is grip/traction-limited, where extra power cannot show).
    ids = torch.arange(64)
    env.sim.reset(ids, env.sim.x.clone(), env.sim.y.clone(), env.tracks.psi[env.tid, env.idx], torch.full((64,), 45.0))
    v0 = env.sim.vx.clone()
    for _ in range(25):
        env.sim.step(torch.zeros(64), torch.ones(64), torch.zeros(64))
    gain = env.sim.vx - v0
    pw = env.sim.power_scale / env.sim.mass_scale
    assert torch.corrcoef(torch.stack([gain, pw]))[0, 1] > 0.8
    # evaluation always drives the true car file
    ev = RacingEnv(car, tracks, 8, eval_config(replace(EnvConfig(), vary_car=True)), device="cpu")
    assert torch.allclose(ev.observe()[:, lay], ev.car_desc[None].expand(8, -1))


def test_zigzag_penalty_hits_only_direction_flips(car):
    """WP35: steering that keeps moving one way (even fast) costs nothing; flipping direction every
    decision (the 25 Hz sawing seen on recorded laps) costs exactly c x (-change_now x change_before)."""
    from dataclasses import replace
    from mv.laps import steer_reversals

    def rewards(penalty, steers):
        tracks = TrackBatch(random_tracks(1, seed=3, cfg="mixed"), ds=1.0)
        env = RacingEnv(car, tracks, 1, replace(quiet_config(), steer_zigzag_penalty=penalty), device="cpu", seed=5)
        out = []
        for sv in steers:
            _, r, term, trunc, _ = env.step(torch.tensor([[sv, 0.3]]))
            assert not (term | trunc).any()
            out.append(float(r[0]))
        return np.array(out)

    ramp = [0.0, 0.05, 0.15, 0.30, 0.40, 0.42]                  # fast but one way
    saw = [0.0, 0.04, 0.0, 0.04, 0.0, 0.04]                     # direction flips every step
    assert np.allclose(rewards(5.0, ramp), rewards(0.0, ramp))
    diff = rewards(0.0, saw) - rewards(5.0, saw)
    d = np.diff([0.0] + saw)                                    # changes of the command (first from 0)
    expect = 5.0 * np.maximum(0.0, -d[1:] * d[:-1])
    assert np.allclose(diff[1:], expect, atol=1e-6) and diff[1:].sum() > 0
    assert steer_reversals([0, 1, 2, 1, 2, 1], 1.0) == 3.0 and steer_reversals([0, 1, 2, 3], 1.0) == 0.0


def test_downshift_point_is_configurable(car):
    """WP36: the gearbox changes down below downshift_frac x (the lower gear's upshift speed);
    0.98 keeps the car in (nearly) its strongest gear, 0.93 is the original 7 % band."""
    old = VehicleSim(car, 1, "cpu")
    new = VehicleSim(car, 1, "cpu", downshift_frac=0.98)
    assert torch.equal(old.gb_up_v, new.gb_up_v)                       # upshifts unchanged
    up = old.gb_up_v[0]
    n = int(old.gb_ngears[0])
    assert torch.allclose(old.gb_dn_v[0, 1:n], up[:n - 1] * 0.93)
    assert torch.allclose(new.gb_dn_v[0, 1:n], up[:n - 1] * 0.98)
    env = RacingEnv(car, TrackBatch([circle_track()], ds=1.0), 1, EnvConfig(downshift_frac=0.98), device="cpu")
    assert torch.allclose(env.sim.gb_dn_v, new.gb_dn_v)


def test_distillation_also_copies_the_critic(car):
    """WP44: a teacher with a critic (``value``) has it copied too - a student whose critic
    starts from nothing rewards speed it has not learnt is dangerous (log WP40/41)."""
    from mv.rl.pretrain import warm_start
    tracks = TrackBatch(random_tracks(4, seed=3, cfg="mixed"), ds=1.0)
    env = RacingEnv(car, tracks, 64, EnvConfig(), device="cpu", seed=2)
    teacher = PPO(env, PPOConfig(rollout_steps=8, epochs=1, minibatches=2, hidden=(32, 32)))
    warm_start(teacher, env.scripted_teacher(), steps=30, critic_updates=3, printer=lambda *_: None)
    tnet = teacher.net

    class T:
        obs_norm = tnet.obs_norm

        def act(self, obs, deterministic=True):
            return tnet.act(obs, deterministic=True)

    class TV(T):
        def value(self, obs):
            return tnet.critic(tnet.obs_norm(obs)).squeeze(-1)

    def value_error(teacher_obj):
        torch.manual_seed(0)
        student = PPO(env, PPOConfig(rollout_steps=8, epochs=1, minibatches=2, hidden=(64, 64)))
        info = warm_start(student, teacher_obj, steps=40, noise=0.05, critic_updates=0, printer=lambda *_: None,
                          buffer_steps=20, grad_steps=8, batch=512, lr=1e-3)
        obs = env.observe()
        with torch.no_grad():
            err = float((student.net.value(obs) - tnet.value(obs)).pow(2).mean())
        return err, info

    without, info0 = value_error(T())
    with_copy, info1 = value_error(TV())
    assert info0["value_error"] is None and info1["value_error"] is not None
    assert with_copy < 0.3 * without


def test_final_noise_lowers_the_exploration_noise_over_the_run(tmp_path, monkeypatch):
    """Explore, then consolidate (WP78): the noise follows the schedule, not what the driver would choose."""
    import csv
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import train

    monkeypatch.setattr(train, "ROOT", tmp_path)                       # the run folder must not land in the project
    monkeypatch.setattr(train, "PAUSE_FLAG", tmp_path / "PAUSE")
    monkeypatch.setattr(train, "validation_tracks", lambda *a: random_tracks(1, seed=1, cfg="circuit"))
    monkeypatch.setattr(train, "keep_awake", lambda: None)
    common = ["train.py", "--vehicle", "fs_generic_ev", "--preset", "fs", "--device", "cpu", "--envs", "8", "--tracks", "2",
              "--rollout", "4", "--iters", "5", "--eval-every", "1", "--name", "t"]
    monkeypatch.setattr(sys, "argv", [*common, "--reset-noise", "0.16", "--final-noise", "0.01"])
    train.main()
    noise = [float(r["std"]) for r in csv.DictReader(open(tmp_path / "runs" / "t" / "log.csv"))]
    expected = [0.16 * (0.01 / 0.16) ** (i / 5) for i in range(5)]     # equal ratios; 0.01 is reached at the end of the budget
    assert noise == pytest.approx(expected, rel=0.03)
    run = tmp_path / "runs" / "t"                                      # the finished run also gets its averaged driver
    assert (run / "eval_00005.pt").exists()                            # it ended on a snapshot: latest.pt is no fifth driver
    parts = [torch.load(p, weights_only=False)["model"] for p in sorted(run.glob("eval_*.pt"))]
    mean = torch.load(run / "average.pt", weights_only=False)["model"]
    key = "actor.0.weight"
    assert not torch.equal(parts[0][key], parts[-1][key])
    assert len(parts) == 5 and torch.allclose(mean[key], sum(p[key] for p in parts) / 5, atol=1e-7)
    load_policy(run / "average.pt")
    assert train.scheduled_noise(0.16, 0.01, 1.0) == pytest.approx(0.01)
    monkeypatch.setattr(sys, "argv", [*common, "--final-noise", "0.01"])
    with pytest.raises(SystemExit):                                    # no start value
        train.main()


def test_noise_with_a_memory_keeps_its_size_but_changes_slowly():
    """WP81: PPO's formulas need spread 1 at every decision; only the link between decisions may change."""
    from mv.rl.ppo import coloured_noise
    torch.manual_seed(0)
    white, pink = (coloured_noise(beta, 1024, (400, 2), "cpu") for beta in (0.0, 1.0))
    for noise in (white, pink):
        assert noise.shape == (1024, 400, 2)
        assert abs(float(noise.mean())) < 0.02 and abs(float(noise.std()) - 1) < 0.02
        assert abs(float(noise[0].std()) - 1) < 0.08 and abs(float(noise[500].std()) - 1) < 0.08
    link = lambda x: float((x[1:] * x[:-1]).mean())
    assert abs(link(white)) < 0.02 and link(pink) > 0.6


def test_a_bounded_wish_drives_the_same_but_explores_again(car):
    """WP81: a pedal wish of 2.9 is full throttle, and noise never reaches a small lift.  With the bound it does."""
    track = random_tracks(1, seed=4, cfg="circuit")[0]
    env = RacingEnv(car, TrackBatch([track], device="cpu", ds=track.ds), 64, EnvConfig(), device="cpu", seed=3)
    torch.manual_seed(0)
    free, bound = (PPO(env, PPOConfig(rollout_steps=8, epochs=5, minibatches=2, hidden=(32, 32), init_std=0.15, lr=1e-3,
                                      mean_bound=b, noise_beta=1.0)) for b in (0.0, 1.1))
    with torch.no_grad():
        free.net.actor[-1].bias[1] = 2.9
    bound.net.load_state_dict(free.net.state_dict())
    obs = env.observe()
    limits = lambda action: action.clamp(-1, 1)                                    # what the environment does
    assert torch.equal(limits(free.net.act(obs, True)[0]), limits(bound.net.act(obs, True)[0]))
    lifts = lambda ppo: float((ppo.net.act(obs.repeat(20, 1))[0][:, 1] < 1).float().mean())
    assert lifts(free) == 0.0 and lifts(bound) > 0.15
    for ppo in (free, bound):
        for _ in range(8):
            ppo.collect(), ppo.update()
    wish = lambda ppo: float(ppo.net.wish(obs)[:, 1].mean())
    assert wish(bound) < 2.7 < 2.8 < wish(free)                                    # and the wish comes back

def test_symmetric_driver_sees_and_drives_the_mirror_image(car, tmp_path):
    """WP78: on a mirrored circuit every input must be the mirror image, and so must the driver's answer."""
    tracks, mirrored = random_tracks(3, seed=4, cfg="circuit"), []
    for t in tracks:
        m = Track(name=t.name, xy=t.xy * [1, -1], w_left=t.w_right.copy(), w_right=t.w_left.copy(), ds=t.ds)
        m._derive()
        mirrored.append(m)
    cfg = EnvConfig(history_steps=4, self_recovery=True, lap_memory=True, race_group=4, opponents=3,
                    spawn_near_prob=1.0, vary_car=True, edge_points=5)             # every input block there is
    a, b = (RacingEnv(car, TrackBatch(t, device="cpu", ds=tracks[0].ds), 32, cfg, device="cpu", seed=3)
            for t in (tracks, mirrored))
    a.reset(torch.arange(32)), b.reset(torch.arange(32))                           # again: now group mates exist
    b.sim.x[:], b.sim.y[:], b.sim.yaw[:] = a.sim.x, -a.sim.y, -a.sim.yaw           # same cars, mirrored places
    b.lat[:], b.head_err[:] = -a.lat, -a.head_err
    b.reset_history(torch.arange(32)), a.reset_history(torch.arange(32))
    order, sign = a.mirror_map()
    flip = torch.tensor([-1.0, 1.0])
    torch.manual_seed(0)
    opponents_seen, same = 0, torch.ones(32, dtype=torch.bool)
    for step in range(40):
        oa, ob = a.observe(), b.observe()
        assert torch.allclose((oa[:, order] * sign)[same], ob[same], atol=2e-3), step
        opponents_seen += int((oa[same][:, a.obs_layout["opponents"]] != 0).any())
        act = torch.rand(32, 2) * 0.6 - torch.tensor([0.3, 0.1])
        done_a, done_b = a.step(act)[2:4], b.step(act * flip)[2:4]
        done = done_a[0] | done_a[1] | done_b[0] | done_b[1]                        # a restart draws a new random place:
        same &= ~done.view(8, 4).any(1).repeat_interleave(4)                       # stop comparing that race
    assert same.sum() >= 8 and opponents_seen >= 30

    ppo = PPO(a, PPOConfig(rollout_steps=4, epochs=1, minibatches=2, hidden=(32, 32), symmetric=True))
    ppo.collect(), ppo.update()
    ppo.save(tmp_path / "d.pt")
    net = load_policy(tmp_path / "d.pt")                                           # the mirror is saved with the driver
    obs = a.observe()
    act, _, value = net.act(obs, deterministic=True)
    act_m, _, value_m = net.act(obs[:, order] * sign, deterministic=True)
    assert act.abs().max() > 1e-4
    assert torch.allclose(act_m, act * flip, atol=1e-5) and torch.allclose(value_m, value, atol=1e-5)


def test_the_random_seed_does_not_choose_the_track_resolution(monkeypatch, tmp_path):
    """WP99: the first circuit of the pool used to decide it, so two seeds trained on different circuits AND resolutions."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import train

    class Enough(Exception):
        pass

    def batch(pool, ds, **_):
        seen.append((pool[0].ds, ds))
        raise Enough

    seen = []
    monkeypatch.setattr(train, "ROOT", tmp_path)
    monkeypatch.setattr(train, "PAUSE_FLAG", tmp_path / "PAUSE")
    monkeypatch.setattr(train, "keep_awake", lambda: None)
    monkeypatch.setattr(train, "TrackBatch", batch)
    for seed in range(4):
        monkeypatch.setattr(sys, "argv", ["train.py", "--vehicle", "fs_generic_ev", "--preset", "fs+circuit", "--device", "cpu",
                                          "--envs", "8", "--tracks", "8", "--name", f"t{seed}", "--seed", str(seed)])
        with pytest.raises(Enough):
            train.main()
    assert max(first for first, _ in seen) > 0.9                       # a coarse circuit did come first
    assert all(ds == pytest.approx(0.5, abs=0.01) for _, ds in seen)


def test_the_logged_reward_is_the_reward(car):
    """WP99: the value added to episodes cut off by the clock went into the log as if it had been earned."""
    env = RacingEnv(car, TrackBatch(random_tracks(2, seed=2, cfg="fs"), ds=0.5), 16, EnvConfig(max_episode_s=0.2), device="cpu", seed=1)
    ppo, earned, step = PPO(env, PPOConfig(rollout_steps=12, epochs=1, minibatches=1, hidden=(16, 16))), [], env.step

    def spy(action):
        out = step(action)
        earned.append(float(out[1].mean()))
        return out

    env.step = spy
    ppo.net.value = lambda obs: torch.full((len(obs),), 50.0)
    assert ppo.collect()["reward"] == pytest.approx(sum(earned) / 12, abs=1e-5)
