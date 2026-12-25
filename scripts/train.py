"""Train the Project MV driver.

Typical use (from the project root)::

    python scripts/train.py --vehicle ks_porsche_911_gt3_rs --name gt3rs_v1 --hours 2
    python scripts/train.py --vehicle ks_porsche_911_gt3_rs --name gt3rs_v1 --resume      # continue later

What happens
------------
* ``--envs`` cars drive at the same time, each on one of ``--tracks`` random
  circuits.  A share of the circuits is replaced by brand-new ones every few
  updates, so the driver never gets to memorise a layout.
* Every ``--eval-every`` updates the driver is tested, without exploration
  noise, on validation tracks: fixed random circuits plus the imported real
  circuits listed in ``tracks/sets.yaml`` (see scripts/import_ac_track.py).
* Testing drivers and making new circuits need the processor, not the GPU, so two
  background processes do both while the GPU keeps training: save the driver, hand over the
  file, collect the result when it is ready (the pattern of TorchRL's ``Evaluator``,
  https://docs.pytorch.org/rl/stable/tutorials/evaluator.html).
* ``--real-tracks all`` adds imported real circuits to the training pool, except
  the ones ``tracks/sets.yaml`` holds out (so "unseen real circuit" stays measured).
* Progress is printed, written to ``runs/<name>/log.csv`` and to TensorBoard
  (``tensorboard --logdir runs``).  ``runs/<name>/latest.pt`` is the newest
  driver, ``best.pt`` the one with the best validation result so far; a finished
  run also gets ``average.pt``, the mean of its last snapshots (log WP78).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import multiprocessing
import os
import signal
import sys
import threading
import time
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
# Pausing: scripts/train_plan.py pause creates this file; the trainer saves and exits with
# EXIT_PAUSED after the current update, so the run can later continue with --resume.
PAUSE_FLAG = ROOT / "runs" / "PAUSE"
EXIT_PAUSED = 3
sys.path.insert(0, str(ROOT))

from mv.envs.multi_car import MultiCarEnv  # noqa: E402
from mv.envs.racing_env import EnvConfig, RacingEnv  # noqa: E402
from mv.rl.evaluate import evaluate  # noqa: E402
from mv.rl.ppo import PPO, PPOConfig, average_drivers, load_policy  # noqa: E402
from mv.rl.pretrain import warm_start  # noqa: E402
from mv.control.scripted import ScriptedDriver  # noqa: E402
from mv.track.generator import max_length_m, random_track, random_tracks, replacement_tracks  # noqa: E402
from mv.track.track import Track, TrackBatch  # noqa: E402
from mv.track.sets import narrowed, trainable_names, validation_names  # noqa: E402
from mv.vehicle.params import find_vehicle, load_vehicle  # noqa: E402


def resolve_cars(spec: str) -> list[str]:
    """Car ids from ``--vehicle``/``--holdout``: names, catalogue groups (``@racing``) and removals (``-name``).

    Groups only take cars whose plausibility check passed ("ok"): a car whose
    imported numbers look wrong (e.g. the game loads 195 l of fuel) would teach the
    driver wrong physics. Name such a car explicitly to use it anyway.
    """
    out: list[str] = []
    drop: set[str] = set()
    for word in [w.strip() for w in spec.split(",") if w.strip()]:
        if word.startswith("-"):
            drop.add(word[1:])
        elif word.startswith("@"):
            from mv.vehicle.catalog import list_cars, select_ids
            cars = list_cars()
            ok = {c.id for c in cars if c.imported and c.status == "ok"}
            out += [i for i in select_ids(word[1:], cars) if i in ok and i not in out]
        elif word not in out:
            out.append(word)
    return [i for i in out if i not in drop]


def validation_tracks(preset: str, count: int, margin_m: float = 0.0) -> list[Track]:
    """Fixed random circuits (seed never used in training) + imported real circuits."""
    tracks = random_tracks(count, seed=987_654, cfg=preset)
    for i, t in enumerate(tracks):
        t.name = f"val_random_{i}"
    local = ROOT / "tracks" / "local"
    if not preset.startswith("fs") and local.is_dir():          # real circuits only for full-size cars
        tracks += [narrowed(Track.load(local / f"{n}.npz"), margin_m) for n in validation_names(local)]   # tracks/sets.yaml
    return tracks


def save_record_laps(res, tracks, vp, run_name: str, it: int, best: dict) -> list[str]:
    """Save the full telemetry of a lap whenever this run beats its own record on a real circuit.

    Updates ``best`` and returns one line of text per new record.

    Only imported circuits (tracks/local) - the random validation circuits change
    meaning between presets.  Lap files go to runs/laps (see mv/laps.py) and can
    be replayed in the web interface.
    """
    from mv.laps import best_lap_time, laps_from_result, save_lap
    news: list[str] = []
    if run_name.startswith("_"):              # throw-away test runs (e.g. _smoke_...) never write records
        return news
    car_files = {load_vehicle(p).name: p for p in (ROOT / "vehicles").glob("*/*.yaml")}
    car_file = str(car_files[vp.name].relative_to(ROOT)).replace(chr(92), "/") if vp.name in car_files else ""
    for r, t in zip(res, tracks):
        if not r.finished or t.name.startswith("val_random") or r.excursions:   # records are clean laps only
            continue
        key = (vp.name, t.name)
        if key not in best:
            best[key] = best_lap_time(vp.name, t.name, run_name)
        laps = laps_from_result(r, t, vp.name, run_name, "learned",
                                f"training validation of {run_name}, update {it}", f"runs/{run_name}/eval_{it:05d}.pt",
                                car_file=car_file)
        if laps:
            lap = min(laps, key=lambda l: l["meta"]["lap_time"])
            if lap["meta"]["lap_time"] < best[key] - 1e-3:
                save_lap(lap)
                best[key] = lap["meta"]["lap_time"]
                news.append(f"    new record lap for {run_name} at {t.name}: {lap['meta']['lap_time']:.3f} s (saved for replay)")
    return news


def validate_snapshot(snapshot: Path, vp, holdout_vp, tracks: list[Track], cfg: EnvConfig, view, strict: bool,
                      run_name: str, best: dict) -> tuple[list, list, dict, list[str]]:
    """Test a saved driver (``eval_XXXXX.pt``) - runs in a background process while the GPU trains on.

    Returns the results of the training car and of the held-out car, the record times (``best``,
    changed here on a copy) and the news about records.  Doing it twice is harmless: a lap is only
    saved when it beats the saved ones.
    """
    net = load_policy(snapshot)
    res = evaluate(net, vp, tracks, "cpu", laps=2, cfg=cfg, record=True, blind=view, strict=strict)
    news = save_record_laps(res, tracks, vp, run_name, int(snapshot.stem.split("_")[1]), best)
    hres = evaluate(net, holdout_vp, tracks, "cpu", laps=2, cfg=cfg, blind=view, strict=strict) if holdout_vp else []
    return res, hres, best, news


def fill_validation(log_path: Path, update: int, finished: float, score: float) -> list[int]:
    """Write a validation's result into log.csv, from the row of the tested update on.

    Why: the result arrives some updates after the driver was saved.  Those rows were written with the
    previous result; corrected, the file reads as if training had waited.  Returns the rows' decision counts.
    """
    with open(log_path, "r+", newline="") as f:
        rows = list(csv.reader(f))
        k = rows[0].index("val_finished")
        # after a crash the file may hold some updates twice: only the rows after the LAST earlier update count
        first = 1 + max(i for i, r in enumerate(rows) if i == 0 or int(r[0]) < update)
        for r in rows[first:]:
            r[k:k + 2] = f"{finished:.5g}", f"{score:.5g}"
        f.seek(0)
        csv.writer(f).writerows(rows)
        f.truncate()
    return [int(r[1]) for r in rows[first:]]


def worker_setup() -> None:
    """Start of every background process: leave Ctrl+C to the trainer, and never outlive it.

    A process whose parent was killed (Task Manager, a crash) is not ended by Windows; it would
    keep its memory for ever.  So a thread waits for the end of the trainer and then ends this process.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    trainer = multiprocessing.parent_process()
    threading.Thread(target=lambda: (trainer.join(), os._exit(1)), daemon=True).start()


@contextlib.contextmanager
def background_stopped():
    """End the background processes together with training: finished, paused or crashed, without waiting for them."""
    try:
        yield
    finally:
        workers = multiprocessing.active_children()
        for p in workers:
            p.terminate()
        for p in workers:
            p.join(10)


def finished(job: Future) -> bool:
    """Wait for a background job; False if a pause was asked for before it was ready."""
    while not job.done():
        if PAUSE_FLAG.exists():
            return False
        time.sleep(0.2)                       # short naps: Ctrl+C works in between (Windows ignores it in job.result())
    return True


def in_background(workers: ProcessPoolExecutor, work, *args) -> Future:
    job = workers.submit(work, *args)
    job.again = partial(work, *args)
    return job


def result_of(job: Future):
    """The result of a background job (waits for it).  An error in the job is raised here, with its own traceback."""
    try:
        return job.result()
    except OSError as e:
        # A laptop short of memory could not pass the result on and lost a run at update 360 (WinError 1450, log WP86).
        # Both kinds of job may be done twice; if the cause is a real one, the error comes back here.
        print(f"  background job failed ({e}): doing it again in the trainer", flush=True)
        return job.again()
    except BrokenProcessPool:
        # The process itself was ended.  When Windows shuts down it ends programs one by one, so we are next: be
        # ended silently, because after an error message train_plan.py would mark the run FAILED (log WP58).
        time.sleep(20)
        raise


def load_grown(net, state: dict) -> int | None:
    """Load a driver's weights, allowing the new observation to have EXTRA inputs at the end.

    Example: adding a memory block (``--history``) appends inputs.  The first layer
    of both networks gets zero weights for the new inputs, so the new driver
    starts out driving exactly like the old one and learns to use the new
    inputs from there - instead of throwing away billions of decisions of
    experience.  Anything else that does not match is an error.  Returns where the new inputs begin
    (None if there are none), for :func:`measure_new_inputs`.
    """
    own = net.state_dict()
    grown = []
    for key, old in state.items():
        if key.startswith("mirror_"):             # describes the inputs, not a skill: the new one is right
            continue
        new = own[key]
        if old.shape == new.shape:
            own[key] = old
        elif key.endswith("0.weight") and old.shape[0] == new.shape[0] and old.shape[1] < new.shape[1]:
            w = torch.zeros_like(new)
            w[:, : old.shape[1]] = old
            own[key] = w
            grown.append(key)
        elif key.startswith("obs_norm.") and old.dim() == 1 and old.shape[0] < new.shape[0]:
            own[key] = torch.cat([old, new[old.shape[0]:]])
            grown.append(key)
        else:
            raise ValueError(f"cannot load {key}: checkpoint {tuple(old.shape)} vs network {tuple(new.shape)}")
    net.load_state_dict(own)
    if grown:
        print(f"observation grew: new inputs start with zero weight ({', '.join(grown)})", flush=True)
        return state["obs_norm.mean"].shape[0]


def measure_new_inputs(ppo: PPO, first: int, decisions: int = 100) -> None:
    """Set the scale of the inputs from number ``first`` on, by driving for a few seconds and looking at them.

    Why: the input scaling is an average over all samples ever seen, billions for an existing driver, so its new
    inputs would keep the default scale for good and arrive up to 14 times too small (log WP85, WP88).  Looking
    only at the start is not enough: there every car still has zero steering, pedals and yaw rate in its memory.
    shortcut: what stays 0 for these 4 s (lap memory needs a whole lap) keeps the default scale.
    """
    norm, seen = ppo.net.obs_norm, []
    for t in range(decisions):
        ppo.obs = ppo.env.step(ppo.net.act(ppo.obs)[0])[0]
        if t % 10 == 9:
            seen.append(ppo.obs[:, first:].clone())
    new = torch.cat(seen)
    ok = new.var(0) > 1e-6
    norm.mean[first:] = torch.where(ok, new.mean(0), norm.mean[first:])
    norm.var[first:] = torch.where(ok, new.var(0), norm.var[first:])


def scheduled_noise(start: float, final: float, done: float) -> float:
    """Exploration noise after a share ``done`` (0-1) of the run: from ``start`` to ``final`` in equal ratios."""
    return start * (final / start) ** min(max(done, 0.0), 1.0)


def keep_awake() -> None:
    """Ask Windows not to go to sleep while this process is running.

    The same request a video player makes; it ends automatically when the
    process exits and changes no system setting.  Closing the lid or choosing
    Sleep still suspends the machine.
    """
    if sys.platform == "win32":
        import ctypes
        es_continuous, es_system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)


@background_stopped()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vehicle", default="ks_porsche_911_gt3_rs",
                    help="car file name; several names separated by commas train ONE driver for all of them; "
                         "groups from the car catalogue start with @: @favourites, @racing, @gt3, @formula ... "
                         "(only cars whose plausibility check is ok; a name with a leading - removes it)")
    ap.add_argument("--name", default=None, help="run name (folder under runs/)")
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--tracks", type=int, default=256, help="size of the pool of training circuits")
    ap.add_argument("--preset", default="mixed",
                    help="track generator preset(s): circuit, mixed, fs, gp, fs_segments; combine with + (e.g. mixed+gp)")
    ap.add_argument("--val-preset", default=None,
                    help="preset for the random validation tracks (default: the first one in --preset)")
    ap.add_argument("--init-from", type=Path, default=None,
                    help="start from the weights of an existing driver (.pt) instead of from scratch")
    ap.add_argument("--reset-noise", type=float, default=None,
                    help="set the exploration noise to this value at the start (e.g. 0.1 after --init-from)")
    ap.add_argument("--history", type=int, default=0,
                    help="memory: number of past car-state samples in the observation (0 = off; e.g. 8 = last ~1 s)")
    ap.add_argument("--edge-points", type=int, default=0,
                    help="extra inputs: this many points along each track edge over the next 6 s (0 = off; e.g. 30, log WP85)")
    ap.add_argument("--limit-seeking", action="store_true",
                    help="going off costs time (car is put back on) instead of ending the episode, the driver "
                         "remembers last lap per track section, and episodes span several laps (log WP21)")
    ap.add_argument("--self-recovery", action="store_true",
                    help="race bot stage 2 (log WP61): past the edge is grass/gravel (less grip, ploughing drag) up "
                         "to a barrier; going off is NOT the end and the car is NOT put back - the driver must rejoin "
                         "by itself. Includes lap memory and 240 s episodes; replaces the put-back of --limit-seeking. "
                         "Validation then lets the car rejoin too and reports how often it left the road")
    ap.add_argument("--own-map", action="store_true",
                    help="race bot stage 3 (log WP62): the car remembers the track its sensors have seen; on later "
                         "laps the preview shows that remembered shape beyond the sensor range (no new inputs)")
    ap.add_argument("--race", type=int, default=0, metavar="N",
                    help="race bot stage 4 (log WP64): cars race in groups of N on the same circuit (self-play), "
                         "touch each other, and the driver sees the 3 nearest cars within its sensor range "
                         "(adds an input block: start from a driver without it via --init-from)")
    ap.add_argument("--episode-s", type=float, default=None, help="episode length in seconds (default 60; 240 with --limit-seeking)")
    ap.add_argument("--grip-range", type=float, nargs=2, default=None, metavar=("LOW", "HIGH"),
                    help="tyre grip multiplier range for training cars (default 0.88 1.05)")
    ap.add_argument("--vary-cars", action="store_true",
                    help="vary each car (mass, power, downforce, drag, tyre grip) per episode and tell the driver, so it "
                         "learns to read the car description and handles new car files (engineering log WP29)")
    ap.add_argument("--holdout", default="",
                    help="comma-separated car files NOT trained on; validation also drives them (one per check, in turn)")
    ap.add_argument("--steer-filter", type=float, default=None,
                    help="steering smoothing: time constant (s) of a low-pass filter on the steering command, e.g. 0.05")
    ap.add_argument("--steer-penalty", type=float, default=None,
                    help="penalty on steering jerks (change of the steering command per step, squared), e.g. 0.5")
    ap.add_argument("--steer-zigzag", type=float, default=None,
                    help="penalty on steering zig-zag only (direction flips from one decision to the next), e.g. 5; "
                         "fast steering in one direction stays free (engineering log WP35)")
    ap.add_argument("--downshift-frac", type=float, default=None,
                    help="gearbox: change down below this share of the lower gear's upshift speed; 0.98 = always "
                         "(nearly) in the gear that pulls hardest, default 0.93 (engineering log WP36)")
    ap.add_argument("--min-noise", type=float, default=None,
                    help="floor for the exploration noise (default 0.03)")
    ap.add_argument("--symmetric", action="store_true",
                    help="the driver looks at every situation twice, once mirrored left-right, and averages (log WP78); "
                         "kept automatically when --init-from is already such a driver")
    ap.add_argument("--final-noise", type=float, default=None,
                    help="explore, then consolidate (log WP78): lower the exploration noise on a fixed schedule from "
                         "--reset-noise to this value over the run, instead of letting the driver choose it")
    ap.add_argument("--real-tracks", default="",
                    help="also train on imported real circuits: 'all' or comma-separated names; circuits held out in "
                         "tracks/sets.yaml (never_train) are always excluded (engineering log WP42)")
    ap.add_argument("--sensor-range", type=float, nargs=2, default=None, metavar=("LOW", "HIGH"),
                    help="metres: in EVERY episode the driver sees the track (preview and lidar) only this far "
                         "ahead, drawn per episode from LOW-HIGH - like a real car's sensors, no map. "
                         "Automotive lidars: ~200-265 m on paper for dark targets, 25-120 m measured "
                         "independently (log WP60)")
    ap.add_argument("--track-margin", type=float, default=0.0,
                    help="metres: move the edges of imported real circuits inwards (training and validation), "
                         "so laps stay off the game's kerbs and bumps when played in Assetto Corsa (log WP48)")
    ap.add_argument("--real-share", type=float, default=0.25,
                    help="with --real-tracks: share of the training pool that is real circuits (they are repeated "
                         "to reach it and are never replaced by the refresh)")
    ap.add_argument("--refresh-every", type=int, default=10, help="replace circuits every N updates")
    ap.add_argument("--refresh-frac", type=float, default=0.1, help="share of circuits replaced each time")
    ap.add_argument("--hours", type=float, default=None, help="stop after this much wall-clock time")
    ap.add_argument("--steps", type=float, default=None, help="stop after this many driver decisions (e.g. 2e8)")
    ap.add_argument("--iters", type=int, default=None, help="stop after this many updates")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--val-tracks", type=int, default=6)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--allow-sleep", action="store_true", help="do not keep the computer awake during training")
    ap.add_argument("--warm-start", action="store_true",
                    help="first imitate the rule-based driver, then train (see mv/rl/pretrain.py)")
    ap.add_argument("--warm-steps", type=int, default=600)
    ap.add_argument("--teacher", type=Path, default=None,
                    help="warm start by copying an existing trained driver (.pt) - e.g. to give a BIGGER network "
                         "today's skill before PPO continues (engineering log WP30)")
    ap.add_argument("--target-kl", type=float, default=None,
                    help="how much one update may change the driver (default 0.012); smaller = it wanders less around "
                         "its best point but learns more slowly (log WP78)")
    ap.add_argument("--lam", type=float, default=None,
                    help="how far ahead real rewards are trusted before the critic's guess takes over (default 0.95: "
                         "~0.7 s; 0.98: ~1.6 s)")
    ap.add_argument("--mean-bound", type=float, default=0.0,
                    help="keep the wished steering and pedal within about this value (1.1), so that noise can still "
                         "try a small lift at full throttle (default 0 = off; log WP81)")
    ap.add_argument("--noise-beta", type=float, default=0.0,
                    help="exploration noise with a memory: 0 = white (default), 1 = pink (log WP81)")
    ap.add_argument("--steer-noise-v0", type=float, default=0.0,
                    help="above this speed (m/s, e.g. 28) the steering noise shrinks with 1/speed^2 (default 0 = off; log WP88)")
    ap.add_argument("--tell-grip", action="store_true",
                    help="tell the driver the real grip of every episode, not only the car's own (log WP88)")
    ap.add_argument("--kl-stop", type=float, default=0.0,
                    help="end a PPO update early once it changed the driver by more than this many times "
                         "the target (e.g. 4); protects a good driver from one oversized step")
    ap.add_argument("--hidden", default=None,
                    help="network size: neurons per hidden layer, e.g. 1024,1024,512 (default 512,256,128)")
    ap.add_argument("--minibatches", type=int, default=None, help="PPO minibatches per epoch (default 4)")
    ap.add_argument("--rollout", type=int, default=None, help="decisions per car between updates (default 32)")
    args = ap.parse_args()
    if args.hours is None and args.steps is None and args.iters is None:
        args.iters = 300

    if args.final_noise is not None and not args.reset_noise:
        ap.error("--final-noise needs --reset-noise (the value it starts from)")

    if not args.allow_sleep:
        keep_awake()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    vps = [load_vehicle(find_vehicle(v)) for v in resolve_cars(args.vehicle)]
    vp = vps[0]
    name = args.name or f"{vp.name}_{time.strftime('%Y%m%d_%H%M%S')}"
    run = ROOT / "runs" / name
    run.mkdir(parents=True, exist_ok=True)

    env_cfg, ppo_cfg = EnvConfig(), PPOConfig()
    if args.minibatches:
        ppo_cfg.minibatches = args.minibatches
    if args.hidden:
        ppo_cfg.hidden = tuple(int(x) for x in args.hidden.split(","))
    if args.target_kl:
        ppo_cfg.target_kl = args.target_kl
    if args.lam:
        ppo_cfg.lam = args.lam
    ppo_cfg.mean_bound, ppo_cfg.noise_beta = args.mean_bound, args.noise_beta
    ppo_cfg.steer_noise_v0 = args.steer_noise_v0
    if args.kl_stop:
        ppo_cfg.kl_stop = args.kl_stop
    if args.rollout:
        ppo_cfg.rollout_steps = args.rollout
    ppo_cfg.symmetric = args.symmetric or bool(args.init_from and torch.load(
        args.init_from, map_location="cpu", weights_only=False)["cfg"].get("symmetric"))
    if args.min_noise:
        ppo_cfg.min_std = args.min_noise
    if args.final_noise is not None:
        ppo_cfg.min_std = min(ppo_cfg.min_std, args.final_noise)       # the floor must not cut the schedule short
    if args.history:
        env_cfg.history_steps = args.history
    env_cfg.edge_points, env_cfg.tell_grip = args.edge_points, args.tell_grip
    if args.grip_range:
        env_cfg.rand_grip = tuple(args.grip_range)
    if args.vary_cars:
        env_cfg.vary_car = True
    holdout_vps = [load_vehicle(find_vehicle(v)) for v in resolve_cars(args.holdout)]
    held = {v.name for v in holdout_vps}
    if held & {v.name for v in vps}:                      # a held-out car must never be trained on
        vps = [v for v in vps if v.name not in held]
    print(f"{len(vps)} training car(s): {', '.join(v.name for v in vps)}", flush=True)
    if args.steer_filter is not None:
        env_cfg.steer_filter_s = args.steer_filter
    if args.steer_penalty is not None:
        env_cfg.steer_penalty = args.steer_penalty
    if args.steer_zigzag is not None:
        env_cfg.steer_zigzag_penalty = args.steer_zigzag
    if args.downshift_frac is not None:
        env_cfg.downshift_frac = args.downshift_frac
    # validation sees as far as the sensors do (the middle of the range), so it measures the real task
    val_view = 0.5 * (args.sensor_range[0] + args.sensor_range[1]) if args.sensor_range else False
    if args.sensor_range:
        env_cfg.blind_prob = 1.0
        env_cfg.blind_horizon_m = (float(args.sensor_range[0]), float(args.sensor_range[1]))
        env_cfg.blind_lidar = True
    if args.limit_seeking:
        env_cfg.recover_on_crash = True
        env_cfg.lap_memory = True
        env_cfg.max_episode_s = 240.0
    if args.self_recovery:
        env_cfg.self_recovery = True
        env_cfg.recover_on_crash = False          # no put-back: rejoining is the driver's job now
        env_cfg.lap_memory = True
        env_cfg.max_episode_s = 240.0
    if args.own_map:
        env_cfg.own_map = True
    if args.race > 1:
        env_cfg.race_group = args.race
        env_cfg.opponents = 3
    if args.episode_s:
        env_cfg.max_episode_s = args.episode_s
    print(f"generating {args.tracks} training circuits ({args.preset}) ...", flush=True)
    # One after the other in this process: how many random numbers a circuit uses up depends on how many tries it
    # needs, so circuit 2 cannot start before circuit 1 is done - not without changing the circuits of every seed.
    pool = []
    for i in range(args.tracks):
        pool.append(random_track(rng, args.preset, name=f"train_{i}"))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1} of {args.tracks} circuits ready", flush=True)
    ds = min(t.ds for t in pool)                  # the finest one: the first would leave it to the random seed (log WP99)
    n_generated = len(pool)                       # ids >= n_generated are real circuits: never refreshed
    if args.real_tracks:
        names = trainable_names(args.real_tracks)
        real = [narrowed(Track.load(ROOT / "tracks" / "local" / f"{n}.npz"), args.track_margin) for n in names]
        # repeat them so they make up about --real-share of the pool (each car picks a pool entry at random)
        copies = max(1, round(args.real_share / max(1e-6, 1 - args.real_share) * n_generated / max(len(real), 1)))
        pool += [t for t in real for _ in range(copies)]
        print(f"  + {len(real)} real circuits x {copies} = {len(pool) - n_generated} of {len(pool)} pool entries: "
              f"{', '.join(names)}", flush=True)
    # reserve room for the longest circuit the generator can produce, so replacements always fit
    from mv.track.generator import PRESETS
    print(f"building the simulator ({args.envs} cars on {args.device}) ...", flush=True)
    batch = TrackBatch(pool, device=args.device, ds=ds, min_points=int(max_length_m(args.preset) / ds) + 8)
    if len(vps) == 1:
        env = RacingEnv(vp, batch, args.envs, env_cfg, device=args.device, seed=args.seed)
    else:
        env = MultiCarEnv(vps, batch, args.envs, env_cfg, device=args.device, seed=args.seed)
        args.envs = env.n
    env.use_cuda_graph()                      # GPU: replay each step as one recorded graph (same results; WP63)
    ppo = PPO(env, ppo_cfg)
    print("preparing the validation circuits ...", flush=True)
    val = validation_tracks(args.val_preset or args.preset.split("+")[0], args.val_tracks, args.track_margin)
    best_score, it0 = -1e9, 0
    val_finished, val_score = "", ""          # newest validation result; empty (not NaN: the control panel cannot read it) = none yet
    if args.resume and (run / "latest.pt").is_file():
        ck = ppo.load(run / "latest.pt")
        best_score, it0 = ck.get("best_score", -1e9), ck.get("iteration", 0)
        if (run / "best.pt").is_file():       # after a crash best.pt can be newer than latest.pt: never replace it by a worse one
            best = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
            best_score = max(best_score, best.get("best_score", -1e9))
        print(f"resumed {run / 'latest.pt'} at update {it0}, {ppo.total_steps:,} decisions", flush=True)
        # the time budget (--hours) counts the whole run, not only this session
        hours_before = 0.0
        try:
            last = (run / "log.csv").read_text().strip().splitlines()[-1].split(",")
            hours_before = float(last[2])
            val_finished, val_score = (float(v) if v else "" for v in last[12:14])
        except Exception:
            pass
        print(f"already trained {hours_before:.2f} h of this run", flush=True)
    else:
        hours_before = 0.0
    if args.init_from is not None and it0 == 0:
        ck = torch.load(args.init_from, map_location=args.device, weights_only=False)
        first_new = load_grown(ppo.net, ck["model"])
        if first_new is not None:
            measure_new_inputs(ppo, first_new)
        ppo.ret_norm.load_state_dict(ck["ret_norm"])
        # Start with tiny steps: the optimiser has no memory yet, so its first steps are as large as the learning
        # rate allows, and a converged driver has very little noise. The rate finds its level within one update.
        ppo.lr = 1e-5
        for g in ppo.opt.param_groups:
            g["lr"] = ppo.lr
        print(f"initialised from {args.init_from} ({ck.get('total_steps', 0):,} decisions of experience)", flush=True)
        args.warm_start = False
    if args.reset_noise is not None and it0 == 0:          # not again when resuming
        import math as _math
        with torch.no_grad():
            ppo.net.log_std.fill_(_math.log(args.reset_noise))
        print(f"exploration noise reset to {args.reset_noise}", flush=True)
    if args.teacher is not None and it0 == 0:
        from mv.rl.ppo import load_policy as _load_policy
        tnet = _load_policy(args.teacher, args.device)

        class _Teacher:                                   # the teacher's best guess, no exploration noise
            obs_norm = tnet.obs_norm                      # same input scaling -> student copies it
            def act(self, obs, deterministic=True):
                return tnet.act(obs, deterministic=True)
            def value(self, obs):                         # its critic too (log WP44)
                return tnet.value(obs)

        # the copied critic's numbers are in the teacher's return scale - use the same scale
        ppo.ret_norm.load_state_dict(torch.load(args.teacher, map_location=args.device, weights_only=False)["ret_norm"])

        n_params = sum(p.numel() for p in ppo.net.actor.parameters())
        t_std = float(tnet.log_std.detach().exp().mean())
        print(f"warm start: a {n_params:,}-parameter driver copies {args.teacher} "
              f"(teacher noise {t_std:.3f}) ...", flush=True)
        info = warm_start(ppo, _Teacher(), steps=args.warm_steps, noise=0.1, critic_updates=40,
                          start_std=args.reset_noise or t_std, buffer_steps=48, grad_steps=4, lr=5e-4)
        print(f"warm start done: imitation error {info['imitation_error']:.5f}, "
              f"critic copy error {info['value_error']:.5f}", flush=True)
        # A fresh optimiser's first steps move EVERY weight by the full learning rate; in a wide
        # network that rewrites the copied driver in one update (smoke test: KL 450, 0 % of
        # tracks after update 1).  Start tiny; the KL rule raises it x1.5 per step as allowed.
        ppo.lr = 1e-5
        for g in ppo.opt.param_groups:
            g["lr"] = ppo.lr
    elif args.warm_start and it0 == 0:
        print("warm start: imitating the rule-based driver ...", flush=True)
        info = warm_start(ppo, env.scripted_teacher(), steps=args.warm_steps)
        print(f"warm start done: imitation error {info['imitation_error']:.4f}", flush=True)
    (run / "config.json").write_text(json.dumps({
        "vehicle": args.vehicle, "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, "env": asdict(env_cfg), "ppo": asdict(ppo_cfg),
        "num_obs": env.num_obs, "num_actions": env.num_actions}, indent=2))
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(str(run))
    except Exception:                                   # TensorBoard is optional
        tb = None
    log_path = run / "log.csv"
    new_log = not log_path.is_file()
    log_f = open(log_path, "a", newline="")
    log = csv.writer(log_f)
    if new_log:
        log.writerow(["iteration", "decisions", "hours", "ep_return", "ep_len_s", "ep_dist_m", "crash_rate",
                      "mean_speed_kmh", "kl", "std", "lr", "value_loss", "val_finished", "val_score",
                      "crashes_per_100km", "pace_kmh", "reward_per_step"])

    print(f"{' + '.join(v.name for v in vps)}: {args.envs} cars, {batch.num_tracks} circuits, obs {env.num_obs}, "
          f"device {args.device}", flush=True)
    print(f"validation tracks: {[t.name for t in val]}", flush=True)
    t_start = time.time()
    it = it0
    record_laps: dict[tuple[str, str], float] = {}     # (car, track) -> this run's fastest saved lap
    paused = False
    hours = hours_before

    workers = ProcessPoolExecutor(2, multiprocessing.get_context("spawn"), worker_setup)     # one job of each kind at a time
    checking: tuple | None = None                      # the validation in progress: (job, snapshot file, car, held-out car)

    def order_circuits(update: int) -> Future:
        """Have the circuits for the refresh after ``update`` made in the background."""
        return in_background(workers, replacement_tracks, rng, n_generated, max(int(n_generated * args.refresh_frac), 1),
                             args.preset, f"train_{update}")

    def start_validation(snapshot: Path, nth: int) -> None:
        """Have a saved driver tested in the background; with several cars, they take turns."""
        nonlocal checking
        car, hv = vps[nth % len(vps)], holdout_vps[nth % len(holdout_vps)] if holdout_vps else None
        # self-recovery runs are validated the way they race: going off is allowed, rejoining is the job
        job = in_background(workers, validate_snapshot, snapshot, car, hv, val, env_cfg, val_view,
                            not args.self_recovery, name, record_laps)
        checking = job, snapshot, car, hv

    def finish_validation() -> None:
        """Collect a validation (waits for it): print and log it, and keep the driver if it is the best so far."""
        nonlocal checking, best_score, val_finished, val_score, record_laps
        job, snapshot, car, hv = checking
        res, hres, record_laps, news = result_of(job)
        checking = None
        ck = torch.load(snapshot, map_location="cpu", weights_only=False)      # the driver that was tested, not today's
        steps = ck["total_steps"]
        val_finished = sum(r.finished for r in res) / len(res)
        # score: average speed over the distance covered, zero credit beyond 2 laps
        val_score = float(np.mean([min(r.distance_m / (2 * r.length_m), 1.0) for r in res]))
        lines = [f"  validating with {car.name}"] * (len(vps) > 1) + news
        lines.append(f"  validation: {val_finished * 100:.0f} % of tracks completed")
        for r in res:
            lap = f"{r.flying_lap:7.2f} s" if r.finished else f"-- ({r.end_reason} at {r.distance_m:.0f} m)"
            exc = f"  ({r.excursions} off-road excursion{'s' * (r.excursions != 1)})" if r.excursions else ""
            lines.append(f"    {r.track:<22} flying lap {lap}{exc}")
            if tb and r.finished:
                tb.add_scalar(f"lap/{r.track}", r.flying_lap, steps)
        if hv:                                         # a car file the driver never trained on
            hdone = sum(r.finished for r in hres)
            lines.append(f"  held-out car {hv.name}: {hdone}/{len(hres)} completed  " +
                         " ".join(f"{r.track}:{r.flying_lap:.2f}" for r in hres if r.finished and not r.track.startswith("val_")))
            if tb:
                tb.add_scalar(f"holdout/{hv.name}", hdone / len(hres), steps)
        # the control panel takes the next "update" line as the update that was tested, so say it here
        lines.append(f"update {ck['iteration']:5d} | validated: result above")
        print("\n".join(lines), flush=True)
        for s in fill_validation(log_path, ck["iteration"], val_finished, val_score):
            if tb:
                tb.add_scalar("train/val_finished", val_finished, s)
                tb.add_scalar("train/val_score", val_score, s)
        # "best" = most validation tracks completed; among equals, the highest average
        # speed over the completed tracks (km/h / 1000 can never outweigh one track)
        speeds = [r.length_m / r.flying_lap * 3.6 for r in res if r.finished]
        score = sum(r.finished for r in res) + (float(np.mean(speeds)) / 1000.0 if speeds else 0.0)
        if score > best_score:
            best_score = score
            torch.save({**ck, "best_score": best_score}, run / "best.pt")
        # Last, because it means "done": a snapshot without a score is validated again after --resume.
        torch.save({**ck, "score": score}, snapshot.with_suffix(".tmp"))
        with contextlib.suppress(PermissionError):     # somebody is reading the file right now: it stays without a score
            os.replace(snapshot.with_suffix(".tmp"), snapshot)

    def budget_spent() -> bool:
        """Budgets count the whole run (a resumed run continues towards the same totals)."""
        return ((args.iters is not None and it >= args.iters) or (args.steps is not None and ppo.total_steps >= args.steps)
                or (args.hours is not None and hours >= args.hours))

    if args.refresh_every > 0:
        circuits = order_circuits(it0 - it0 % args.refresh_every + args.refresh_every)
    snapshots = [p for p in sorted(run.glob("eval_[0-9]*.pt")) if int(p.stem.split("_")[1]) <= it0]     # none in a new run
    n_evals = len(snapshots)
    for nth, snapshot in list(enumerate(snapshots))[-2:]:                      # stopped while one ran (and one waited)?
        if "score" not in torch.load(snapshot, map_location="cpu", weights_only=False):
            if checking:
                finish_validation()
            print(f"the validation of {snapshot.name} was interrupted: doing it again in the background", flush=True)
            start_validation(snapshot, nth)
    # a new run also validates its first update (the starting point); a resumed one only if its last validation is missing
    last_due = run / f"eval_{max(it0 - it0 % args.eval_every, 1):05d}.pt"
    validate_now = it0 == 0 or not last_due.is_file()
    try:
        while validate_now or not budget_spent():
            it += 1
            if args.final_noise is not None:
                done = max(hours / args.hours if args.hours else 0.0, ppo.total_steps / args.steps if args.steps else 0.0,
                           (it - 1) / args.iters if args.iters else 0.0)
                with torch.no_grad():
                    ppo.net.log_std.fill_(float(np.log(scheduled_noise(args.reset_noise, args.final_noise, done))))
            stats = ppo.collect()
            upd = ppo.update()

            # ---- keep the circuits fresh -------------------------------------------------
            if args.refresh_every > 0 and it % args.refresh_every == 0:
                ids, fresh, rng = result_of(circuits)      # ready long ago; real circuits stay in the pool
                for tid, t in zip(ids, fresh):
                    batch.replace(int(tid), t)
                env.tracks_replaced(torch.as_tensor(ids, device=env.device))
                ppo.obs = env.observe()
                circuits = order_circuits(it + args.refresh_every)

            # ---- validation -----------------------------------------------------------------
            if validate_now or it % args.eval_every == 0:
                validate_now = False
                snapshot = run / f"eval_{it:05d}.pt"
                ppo.save(snapshot, {"iteration": it, "vehicle": args.vehicle})       # finish_validation adds the score
                # one at a time: wait if the previous one still runs.  A pause does not wait: --resume does both
                if checking and finished(checking[0]):
                    finish_validation()
                if checking:
                    paused = True
                else:
                    start_validation(snapshot, n_evals)
                n_evals += 1
            elif checking and checking[0].done():
                finish_validation()

            # ---- logging ------------------------------------------------------------------------
            hours = hours_before + (time.time() - t_start) / 3600.0
            cat = lambda k: torch.cat(stats[k]).mean().item() if stats[k] else float("nan")  # noqa: E731
            row = [it, ppo.total_steps, round(hours, 4), cat("ep_return"), cat("ep_len") * env_cfg.control_dt, cat("ep_dist"),
                   stats["crashes"] / max(stats["episodes"], 1), stats["speed"] * 3.6, upd["kl"], upd["std"], upd["lr"],
                   upd["value_loss"], val_finished, val_score]
            # Unbiased whole-fleet numbers.  (The per-episode figures above only count
            # episodes that ENDED in this rollout, which over-represents short, crashed ones.)
            km = max(stats["progress_m"], 1.0) / 1000.0
            crashes_100km = stats["crashes"] / km * 100.0
            pace = stats["progress_m"] / (args.envs * ppo_cfg.rollout_steps * env_cfg.control_dt) * 3.6
            row += [crashes_100km, pace, stats["reward"]]
            log.writerow([f"{v:.5g}" if isinstance(v, float) else v for v in row]); log_f.flush()
            if tb:
                for k, v in zip(["ep_return", "ep_len_s", "ep_dist_m", "crash_rate", "mean_speed_kmh", "kl", "std", "lr",
                                 "value_loss", "val_finished", "val_score", "crashes_per_100km", "pace_kmh",
                                 "reward_per_step"], row[3:]):
                    if k.startswith("val_") and (checking or v == ""):
                        continue                       # not known yet: finish_validation adds it
                    tb.add_scalar(f"train/{k}", v, ppo.total_steps)
            if it % 10 == 0 or it == it0 + 1:
                sps = (it - it0) * ppo_cfg.rollout_steps * args.envs / max(time.time() - t_start, 1e-6)
                print(f"update {it:5d} | {ppo.total_steps / 1e6:7.1f} M decisions | {sps:,.0f}/s | "
                      f"pace {pace:5.1f} km/h | {crashes_100km:6.1f} crashes/100 km | reward/step {stats['reward']:+.3f} | "
                      f"ended episodes: {row[5]:6.0f} m | noise {upd['std']:.2f} | kl {upd['kl']:.4f}", flush=True)
            if it % 25 == 0:
                ppo.save(run / "latest.pt", {"iteration": it, "best_score": best_score, "vehicle": args.vehicle})

            paused = paused or (PAUSE_FLAG.exists() and not budget_spent())       # scripts/train_plan.py pause
            if paused:
                break
        ppo.save(run / "latest.pt", {"iteration": it, "best_score": best_score, "vehicle": args.vehicle})   # safe before waiting
        if checking and not paused:
            print("training is over: waiting for the last validation ...", flush=True)
        if checking and finished(checking[0]):
            finish_validation()
        paused = paused or checking is not None
    except KeyboardInterrupt:
        print("\nstopped by user - saving the current driver", flush=True)
        paused = True
    ppo.save(run / "latest.pt", {"iteration": it, "best_score": best_score, "vehicle": args.vehicle})
    log_f.close()
    if paused:
        print(f"paused at update {it}: driver saved to {run / 'latest.pt'}; continue with --resume", flush=True)
        sys.exit(EXIT_PAUSED)
    snapshots = sorted(run.glob("eval_[0-9]*.pt"))
    if len(snapshots) >= 5:
        # latest.pt is the fifth, unless the run ended on a snapshot (then it would count twice)
        same = snapshots[-1].stem == f"eval_{it:05d}"
        average_drivers(snapshots[-5:] if same else [*snapshots[-4:], run / "latest.pt"], run / "average.pt")
    (run / "FINISHED").write_text(f"update {it}, {ppo.total_steps} decisions, {hours:.2f} h\n")
    print(f"done: {run}", flush=True)


if __name__ == "__main__":
    main()
