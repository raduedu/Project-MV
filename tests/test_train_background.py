"""Training leaves validation and new circuits to background processes - and must learn exactly the same as before.

The functions at the top (``slow_validation`` ...) are run INSIDE those processes, so they talk to the
test through files whose folder is in the environment variable ``MV_TEST_DIR``.
"""

import csv
import json
import multiprocessing
import os
import pickle
import subprocess
import sys
import time
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import mv.laps  # noqa: E402
import train  # noqa: E402
from mv.envs.racing_env import EnvConfig, RacingEnv  # noqa: E402
from mv.rl.ppo import PPO, PPOConfig  # noqa: E402
from mv.rl.pretrain import warm_start  # noqa: E402
from mv.track.generator import PRESETS, random_track, random_tracks, replacement_tracks  # noqa: E402
from mv.track.segments import SEGMENT_PRESETS  # noqa: E402
from mv.track.track import Track, TrackBatch  # noqa: E402
from mv.vehicle.params import find_vehicle, load_vehicle  # noqa: E402

CAR = "fs_generic_ev"
real_setup, real_validation = train.worker_setup, train.validate_snapshot


def setup_with_test_laps():
    mv.laps.LAP_DIR = Path(os.environ["MV_TEST_DIR"]) / "laps"
    real_setup()


def slow_validation(snapshot, *args):
    """Note the call, then wait for the file "go"."""
    folder = Path(os.environ["MV_TEST_DIR"])
    with open(folder / "calls", "a") as f:
        f.write(snapshot.stem + "\n")
    while not (folder / "go").exists():
        time.sleep(0.05)
    return real_validation(snapshot, *args)


def broken_job(*args):
    raise ValueError("this went wrong in the background")


def lost_circuits(*args):
    """Makes circuits as usual, but a background process cannot hand them over (Windows short of memory, WP86)."""
    if multiprocessing.parent_process():
        raise OSError(22, "Insufficient system resources exist")
    return replacement_tracks(*args)


class Inline:
    """Stand-in for the process pool: every job is done at once, in this process, while training waits."""

    def __init__(self, *args):
        pass

    def submit(self, fn, *args):
        job = Future()
        with torch.random.fork_rng(devices=[]):        # loading a driver draws random numbers; not from the training's
            job.set_result(fn(*args))
        return job


@pytest.fixture(scope="module")
def start_driver(tmp_path_factory):
    """A small driver that can follow an easy circuit (otherwise there would be no lap times to compare)."""
    torch.manual_seed(0)
    car = load_vehicle(find_vehicle(CAR))
    env = RacingEnv(car, TrackBatch(random_tracks(4, seed=1, cfg="fs")), 32, EnvConfig(), seed=0)
    ppo = PPO(env, PPOConfig(rollout_steps=8, hidden=(32, 32)))
    warm_start(ppo, env.scripted_teacher(), steps=100)
    path = tmp_path_factory.mktemp("driver") / "start.pt"
    ppo.save(path)
    return path


@pytest.fixture
def training(tmp_path, monkeypatch, start_driver):
    """Returns run(folder, *options): a tiny training on the CPU in its own folder; gives back the exit code."""
    a = np.linspace(0, 2 * np.pi, 300, endpoint=False)
    ring = Track.from_centerline(np.stack([25 * np.cos(a), 25 * np.sin(a)], 1), np.full(300, 6.0), np.full(300, 6.0),
                                 ds=0.5, name="ring")
    monkeypatch.setattr(train, "validation_tracks", lambda *a: [ring, *random_tracks(1, seed=1, cfg="fs")])
    monkeypatch.setattr(train, "keep_awake", lambda: None)
    monkeypatch.setattr(train, "worker_setup", setup_with_test_laps)

    def run(folder, *options):
        home = tmp_path / folder
        home.mkdir(exist_ok=True)
        monkeypatch.setenv("MV_TEST_DIR", str(home))
        monkeypatch.setattr(mv.laps, "LAP_DIR", home / "laps")
        monkeypatch.setattr(train, "ROOT", home)                              # nothing may land in the project
        monkeypatch.setattr(train, "PAUSE_FLAG", home / "PAUSE")
        monkeypatch.setattr(sys, "argv", [
            "train.py", "--vehicle", CAR, "--preset", "fs", "--device", "cpu", "--envs", "16", "--tracks", "6",
            "--rollout", "8", "--hidden", "32,32", "--init-from", str(start_driver), "--name", "t", *options])
        try:
            train.main()
            return 0
        except SystemExit as e:
            return e.code
        finally:
            assert not multiprocessing.active_children()                       # nobody is left behind, whatever happened
    return run


def log_rows(home):
    rows = list(csv.DictReader(open(home / "runs" / "t" / "log.csv", newline="")))
    return [{k: v for k, v in r.items() if k != "hours"} for r in rows]


def drivers(home):
    return {p.name: torch.load(p, weights_only=False) for p in sorted((home / "runs" / "t").glob("*.pt"))}


def same(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(same, a, b))
    return a == b


def test_self_clearance_is_the_same_number_as_the_table_of_all_pairs(monkeypatch):
    """Every candidate the generators try, also the rejected ones that cross themselves."""
    fast, seen = Track.self_clearance, []

    def table(t, stride_m=4.0):
        step = max(int(round(stride_m / t.ds)), 1)
        p, half = t.xy[::step], np.maximum(t.w_left, t.w_right)[::step]
        d = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=2) - half[:, None] - half[None, :]
        i = np.arange(len(p))
        sep = np.abs(i[:, None] - i[None, :])
        d[np.minimum(sep, len(p) - sep) * step * t.ds < max(10.0 * float(half.max()), 40.0)] = np.inf
        return float(d.min())

    def both(t):
        seen.append(fast(t))
        assert seen[-1] == table(t)
        return seen[-1]

    monkeypatch.setattr(Track, "self_clearance", both)
    rng = np.random.default_rng(0)
    for preset in (*PRESETS, *SEGMENT_PRESETS):
        for _ in range(3):
            random_track(rng, preset)
    assert min(seen) < 0 < max(seen)
    a = np.linspace(0, 2 * np.pi, 30, endpoint=False)                          # so short that nothing is far apart
    assert both(Track.from_centerline(np.stack([5 * np.cos(a), 5 * np.sin(a)], 1), np.ones(30), np.ones(30), ds=1.0)) == np.inf


def test_background_circuits_are_the_ones_the_training_loop_used_to_make():
    old, expected = np.random.default_rng(7), []
    for it in (10, 20):                                                        # the loop as it was, two refreshes
        for tid in old.choice(12, size=3, replace=False):
            expected.append((int(tid), random_track(old, "mixed+fs", name=f"train_{it}_{tid}")))
    rng, got = np.random.default_rng(7), []
    for it in (10, 20):
        ids, tracks, rng = pickle.loads(pickle.dumps(                          # to another process and back
            replacement_tracks(pickle.loads(pickle.dumps(rng)), 12, 3, "mixed+fs", f"train_{it}")))
        got += zip(ids, tracks)
    for (i, a), (j, b) in zip(expected, got, strict=True):
        assert i == j and a.name == b.name and np.array_equal(a.xy, b.xy) and np.array_equal(a.w_left, b.w_left)


def test_background_training_equals_training_that_waits(training, tmp_path, monkeypatch, capsys):
    # seed 7: the mini driver finishes a lap, which the last checks need (most seeds do not; same result every time)
    options = ["--iters", "5", "--eval-every", "3", "--refresh-every", "2", "--refresh-frac", "0.4", "--seed", "7"]
    said = {}
    assert training("background", *options) == 0
    said["background"] = capsys.readouterr().out
    monkeypatch.setattr(train, "ProcessPoolExecutor", Inline)
    assert training("inline", *options) == 0
    said["inline"] = capsys.readouterr().out
    a, b = tmp_path / "background", tmp_path / "inline"
    da, db = drivers(a), drivers(b)
    assert sorted(da) == ["best.pt", "eval_00001.pt", "eval_00003.pt", "latest.pt"]
    assert same(da, db)
    assert da["best.pt"]["best_score"] == max(d["score"] for n, d in da.items() if n.startswith("eval")) == da["latest.pt"]["best_score"]
    rows = log_rows(a)
    assert rows == log_rows(b) and all(r["val_score"] for r in rows)
    assert (a / "runs" / "t" / "FINISHED").is_file() and (b / "runs" / "t" / "FINISHED").is_file()
    results = [[x for x in said[k].splitlines() if "flying lap" in x or "validation:" in x or "record lap" in x] for k in said]
    assert results[0] == results[1] and sum("record lap" in x for x in results[0]) >= 1
    laps = [[json.loads(p.read_text()) for p in sorted((h / "laps").rglob("*.json")) if "meta" not in p.name] for h in (a, b)]
    assert [(x["samples"], x["meta"]["lap_time"]) for x in laps[0]] == [(x["samples"], x["meta"]["lap_time"]) for x in laps[1]]


def test_pause_during_a_validation_neither_loses_nor_repeats_it(training, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(train, "validate_snapshot", slow_validation)
    options = ["--iters", "4", "--eval-every", "3", "--refresh-every", "0"]
    home = tmp_path / "p"
    home.mkdir()
    (home / "PAUSE").touch()                                                   # pause after update 1, while its validation runs
    assert training("p", *options) == train.EXIT_PAUSED
    assert drivers(home)["latest.pt"]["iteration"] == 1 and "score" not in drivers(home)["eval_00001.pt"]
    (home / "PAUSE").unlink()
    (home / "go").touch()
    (home / "calls").unlink(missing_ok=True)
    capsys.readouterr()
    assert training("p", *options, "--resume") == 0
    assert (home / "calls").read_text().split() == ["eval_00001", "eval_00003"]             # and none at update 2
    found = drivers(home)
    assert all("score" in found[f"eval_{i:05d}.pt"] for i in (1, 3)) and "eval_00002.pt" not in found
    assert [r["iteration"] for r in log_rows(home)] == ["1", "2", "3", "4"] and all(r["val_score"] for r in log_rows(home))
    # the control panel must connect each result with the driver that was tested, not with today's update
    out = capsys.readouterr().out
    assert [b.split("\nupdate")[1].split()[0] for b in out.split("  validation:")[1:]] == ["1", "3"]
    (home / "calls").unlink()                                                  # stopped after a finished validation:
    (home / "runs" / "t" / "FINISHED").unlink()
    assert training("p", *options, "--resume", "--iters", "5") == 0            # nothing is validated twice
    assert not (home / "calls").exists()


@pytest.mark.parametrize("job", ["validate_snapshot", "replacement_tracks"])
def test_an_error_in_the_background_stops_training_and_is_shown(training, monkeypatch, job):
    monkeypatch.setattr(train, job, broken_job)
    with pytest.raises(ValueError, match="went wrong in the background") as e:
        training("e", "--iters", "4", "--eval-every", "50", "--refresh-every", "2")
    assert "in broken_job" in str(e.value.__cause__)                           # the child's own traceback, for the .err file


def test_a_lost_background_result_is_made_again_and_changes_nothing(training, tmp_path, monkeypatch, capsys):
    options = ["--iters", "4", "--eval-every", "50", "--refresh-every", "2", "--refresh-frac", "0.4"]
    assert training("fine", *options) == 0
    assert "doing it again" not in capsys.readouterr().out
    monkeypatch.setattr(train, "replacement_tracks", lost_circuits)
    assert training("lost", *options) == 0
    assert capsys.readouterr().out.count("doing it again") == 2
    assert same(drivers(tmp_path / "fine"), drivers(tmp_path / "lost"))


def test_background_processes_end_when_the_trainer_is_killed(tmp_path):
    script = tmp_path / "trainer.py"
    script.write_text(f"""
import multiprocessing, os, sys, time
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, {str(ROOT / 'scripts')!r})
import train
if __name__ == "__main__":
    pool = ProcessPoolExecutor(1, multiprocessing.get_context("spawn"), train.worker_setup)
    print(pool.submit(os.getpid).result(), os.getpid(), flush=True)
    pool.submit(time.sleep, 600).result()
""")
    p = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, text=True)
    child, trainer = map(int, p.stdout.readline().split())
    assert _alive(child)
    os.kill(trainer, 9)                                                        # on Windows: ended at once, no clean-up
    p.wait(20)
    t0 = time.time()
    while _alive(child) and time.time() - t0 < 20:
        time.sleep(0.1)
    assert not _alive(child)


def _alive(pid: int) -> bool:
    if os.name != "nt":
        return subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()[:1] not in ("", "Z")
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return str(pid) in out
