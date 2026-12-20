"""The standard evaluation of a finished training run - the same tests every time, written into the run.

Why (engineering log WP71): finished runs were twice left unevaluated for hours or days (28 Nov, and
race_v4 / multi_v8 from 29 Nov to 10 Dec), and the tests that judged them lived in throw-away scripts.
This script is the one battery; ``scripts/train_plan.py`` starts it by itself when a job finishes (CPU,
low priority, the next GPU job is not slowed), and it can be run by hand::

    python scripts/eval_suite.py runs/race_v4_contact          # writes runs/race_v4_contact/eval_report.{md,json}

``best.pt``, ``latest.pt`` and ``average.pt`` are tested (``best`` is picked by a validation score that saturates at
94-100 % and has chosen the worse one before, WP66). Tests are chosen from the run's own settings:

* **solo** (always): the run's first car, full map, strict laps (leaving the track ends the run - only clean
  laps count, WP25), 2 laps on 7 circuits: the 5 classic validation circuits plus Laguna Seca and Brands
  Hatch GP, which no driver has ever trained on. Flying laps, their sum, and how close to the grip limit
  it drives: tyre utilisation at the slowest point of every corner (1.0 = the limit, WP69) and the share
  of time the tyres are past their peak (WP68).
* **sensors** (runs trained with a sensor range): 120 m sensors, strict, 2 laps on the 10 validation
  circuits + the Nordschleife (never trained on), and the Nordschleife over 3 laps (lap-by-lap learning).
* **race** (runs trained to race others): ``race_eval`` on Spa, Monza and Brands Hatch GP from two grids
  (12 m and 20 m apart) - one race is chaotic, so never judge on one (WP66).

Evaluation never changes a driver (no learning, ``torch.no_grad``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

SOLO = ["imola", "ks_red_bull_ring__layout_gp", "monza", "mugello", "spa", "ks_laguna_seca", "ks_brands_hatch__gp"]
CHECKPOINTS = ("best.pt", "latest.pt", "average.pt")       # average: mean of the last snapshots (WP78)
NEVER_TRAINED = {"mugello", "ks_laguna_seca", "ks_brands_hatch__gp", "ks_nordschleife__nordschleife"}
SENSOR_VIEW_M = 120.0
RACE_TRACKS = ["spa", "monza", "ks_brands_hatch__gp"]
RACE_GRIDS_M = [12.0, 20.0]


def _config(run: Path) -> dict:
    return json.loads((run / "config.json").read_text())


def _env_cfg(run: Path):
    from mv.envs.racing_env import EnvConfig
    raw = _config(run)["env"]
    return EnvConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items() if k in EnvConfig.__dataclass_fields__})


def _vehicle(run: Path) -> str:
    """The run's first named car (car groups like @racing fall back to the 911 GT3 RS)."""
    for v in str(_config(run).get("vehicle", "")).split(","):
        v = v.strip()
        if v and not v.startswith(("@", "-")):
            return v
    return "ks_porsche_911_gt3_rs"


def _tracks(names):
    from mv.track.track import Track
    out = []
    for n in names:
        f = ROOT / "tracks" / "local" / f"{n}.npz"
        if f.is_file():
            out.append(Track.load(f))
    return out


def _setup_worker():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    torch.set_num_threads(1)


# ------------------------------------------------------------------------------------------- the tests
def test_solo(run: str, ck: str) -> dict:
    """Full map, strict: lap times and how close to the grip limit (tyre utilisation recorded per step)."""
    _setup_worker()
    import numpy as np
    from mv.envs.racing_env import RacingEnv
    from mv.rl.evaluate import evaluate
    from mv.rl.ppo import load_policy
    from mv.vehicle.params import find_vehicle, load_vehicle
    run_p = Path(run)
    rec = []
    orig = RacingEnv.step

    def step(self, a):                     # record each wheel's utilisation; this process only
        out = orig(self, a)
        u = self.sim.tire_util
        rec.append((self.s_total.numpy().copy(), u[:, :2].max(1).values.numpy().copy(),
                    u[:, 2:].max(1).values.numpy().copy(), out[4]["speed"].numpy().copy(),
                    (out[2] | out[3]).numpy().copy()))
        return out

    RacingEnv.step = step
    tracks = _tracks(SOLO)
    res = evaluate(load_policy(run_p / ck, "cpu"), load_vehicle(find_vehicle(_vehicle(run_p))), tracks, "cpu",
                   laps=2, cfg=_env_cfg(run_p))
    S = np.array([r[0] for r in rec]); F = np.array([r[1] for r in rec]); R = np.array([r[2] for r in rec])
    V = np.array([r[3] for r in rec]); D = np.array([r[4] for r in rec])
    alive = np.cumsum(D, 0) == 0
    apex_f, apex_r, past, moving = [], [], 0, 0
    for k, tr in enumerate(tracks):
        m = alive[:, k] & (S[:, k] >= tr.length) & (S[:, k] < 2 * tr.length) & (V[:, k] > 5)   # flying lap
        v, f, r = V[m, k], F[m, k], R[m, k]
        fast = v > 15
        past += int((np.maximum(f, r)[fast] > 1.05).sum())
        moving += int(fast.sum())
        for i in range(50, len(v) - 50):                       # slowest point of a corner = apex
            w = v[i - 50:i + 51]
            if v[i] == w.min() and w.max() - v[i] > 4:
                apex_f.append(float(f[i - 3:i + 4].max())); apex_r.append(float(r[i - 3:i + 4].max()))
    laps = {r.track: (r.flying_lap if r.finished else None) for r in res}
    done = [x for x in laps.values() if x is not None]
    return {"test": "solo", "ck": ck, "vehicle": _vehicle(run_p), "laps": laps,
            "completed": len(done), "of": len(laps), "sum": float(sum(done)) if len(done) == len(laps) else None,
            "apex_front": float(np.median(apex_f)) if apex_f else None,
            "apex_rear": float(np.median(apex_r)) if apex_r else None,
            "apex_at_limit": float(np.mean(np.maximum(apex_f, apex_r) >= 0.95)) if apex_f else None,
            "past_peak": past / max(moving, 1)}


def test_sensors(run: str, ck: str) -> dict:
    """120 m sensors, strict, 2 laps on the validation circuits + the Nordschleife."""
    _setup_worker()
    from mv.rl.evaluate import evaluate
    from mv.rl.ppo import load_policy
    from mv.track.sets import validation_names
    from mv.vehicle.params import find_vehicle, load_vehicle
    run_p = Path(run)
    tracks = _tracks(validation_names() + ["ks_nordschleife__nordschleife"])
    res = evaluate(load_policy(run_p / ck, "cpu"), load_vehicle(find_vehicle(_vehicle(run_p))), tracks, "cpu",
                   laps=2, cfg=_env_cfg(run_p), blind=SENSOR_VIEW_M)
    return {"test": "sensors", "ck": ck, "view_m": SENSOR_VIEW_M,
            "laps": {r.track: [round(t, 2) for t in r.lap_times] for r in res},
            "ended": {r.track: (None if r.finished else f"{r.end_reason} at {r.distance_m:.0f} m") for r in res},
            "completed": sum(r.finished for r in res), "of": len(res)}


def test_nordschleife(run: str, ck: str) -> dict:
    """The Nordschleife from nothing, 120 m sensors, 3 laps: how much it learns lap by lap."""
    _setup_worker()
    from mv.rl.evaluate import evaluate
    from mv.rl.ppo import load_policy
    from mv.vehicle.params import find_vehicle, load_vehicle
    run_p = Path(run)
    tracks = _tracks(["ks_nordschleife__nordschleife"])
    if not tracks:
        return {"test": "nordschleife", "ck": ck, "skipped": "circuit not imported"}
    r = evaluate(load_policy(run_p / ck, "cpu"), load_vehicle(find_vehicle(_vehicle(run_p))), tracks, "cpu",
                 laps=3, cfg=_env_cfg(run_p), blind=SENSOR_VIEW_M)[0]
    return {"test": "nordschleife", "ck": ck, "laps": [round(t, 2) for t in r.lap_times],
            "ended": None if r.finished else f"{r.end_reason} at {r.distance_m:.0f} m"}


def test_race(run: str, ck: str, track: str, grid_gap: float) -> dict:
    """4 cars, 3 laps, test car last, rivals at 95 % power (scripts/race_eval.py)."""
    _setup_worker()
    import race_eval
    from mv.rl.ppo import load_policy
    from mv.vehicle.params import find_vehicle, load_vehicle
    run_p = Path(run)
    tr = _tracks([track])
    if not tr:
        return {"test": "race", "ck": ck, "track": track, "skipped": "circuit not imported"}
    r = race_eval.race(load_policy(run_p / ck, "cpu"), load_vehicle(find_vehicle(_vehicle(run_p))), tr[0],
                       race_eval.run_config(run_p / ck), grid_gap=grid_gap)
    t = r["test"]
    return {"test": "race", "ck": ck, "track": track, "grid_gap": grid_gap,
            "place": None if r["out"][t] else r["order"].index(t) + 1, "gained": r["gained"], "lost": r["lost"],
            "contacts": r["contacts"][t], "contacts_all": int(sum(r["contacts"])),
            "dnf_all": int(sum(r["out"])), "excursions": r["excursions"][t]}


# ------------------------------------------------------------------------------------------- report
def _fmt(t):
    if t is None or (isinstance(t, float) and math.isnan(t)):
        return "-"
    return f"{int(t // 60)}:{t % 60:06.3f}" if t >= 60 else f"{t:.2f}"


def report_md(run: Path, results: list[dict], seconds: float) -> str:
    cfg = _config(run)
    lines = [f"# Evaluation of `{run.name}`", "",
             f"Standard battery (scripts/eval_suite.py, WP71), {time.strftime('%Y-%m-%d %H:%M')}, "
             f"{seconds / 60:.0f} min. Car: `{_vehicle(run)}`. Started from: `{cfg['args'].get('init_from')}`. "
             "Strict laps only. Never-trained circuits are marked *.", ""]
    for ck in CHECKPOINTS:
        rs = [r for r in results if r.get("ck") == ck]
        if not rs:
            continue
        lines += [f"## {ck}", ""]
        for r in rs:
            if r["test"] == "solo":
                lines += ["**Solo, full map** - flying laps (s):", "",
                          "| " + " | ".join(t.replace("ks_", "").split("__")[0] + ("*" if t in NEVER_TRAINED else "")
                                            for t in r["laps"]) + " | sum |",
                          "|" + "---|" * (len(r["laps"]) + 1),
                          "| " + " | ".join(_fmt(v) for v in r["laps"].values()) + f" | {_fmt(r['sum'])} |", "",
                          f"Completed {r['completed']}/{r['of']}. At the apex: front tyres {r['apex_front']:.2f}, "
                          f"rear {r['apex_rear']:.2f} of their grip; {100 * r['apex_at_limit']:.0f} % of corners at "
                          f"the limit; tyres past their peak {100 * r['past_peak']:.1f} % of the time.", ""]
        for r in rs:
            if r["test"] == "sensors":
                lines += [f"**Sensors {r['view_m']:.0f} m** - completed {r['completed']}/{r['of']}:", ""]
                for t, laps in r["laps"].items():
                    end = r["ended"][t]
                    lines.append(f"- {t}{'*' if t in NEVER_TRAINED else ''}: " + " / ".join(_fmt(x) for x in laps)
                                 + (f" (ended: {end})" if end else ""))
                lines.append("")
            if r["test"] == "nordschleife" and "laps" in r:
                lines += ["**Nordschleife*, 120 m, 3 laps:** " + " / ".join(_fmt(x) for x in r["laps"])
                          + (f" (ended: {r['ended']})" if r["ended"] else ""), ""]
        races = [r for r in rs if r["test"] == "race" and "place" in r]
        if races:
            lines += ["**Races** (4 cars, test car starts last, rivals 95 % power):", "",
                      "| circuit | grid | place | gained / lost | contact steps (test / all) | DNFs |", "|---|---|---|---|---|---|"]
            for r in races:
                lines.append(f"| {r['track']} | {r['grid_gap']:.0f} m | {r['place'] or 'DNF'} | {r['gained']} / {r['lost']} "
                             f"| {r['contacts']} / {r['contacts_all']} | {r['dnf_all']} |")
            lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="run folder, e.g. runs/race_v4_contact")
    ap.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--only", default="", help="comma list of tests: solo,sensors,nordschleife,race")
    a = ap.parse_args()
    run = a.run if a.run.is_absolute() else ROOT / a.run
    args = _config(run)["args"]
    want = set(a.only.split(",")) if a.only else {"solo", "sensors", "nordschleife", "race"}
    cks = [c for c in CHECKPOINTS if (run / c).is_file()]
    jobs = []
    for ck in cks:
        if "solo" in want:
            jobs.append((test_solo, (str(run), ck)))
        if args.get("sensor_range") and "sensors" in want:
            jobs.append((test_sensors, (str(run), ck)))
        if args.get("sensor_range") and "nordschleife" in want:
            jobs.append((test_nordschleife, (str(run), ck)))
        if (args.get("race") or 0) > 1 and "race" in want:
            jobs += [(test_race, (str(run), ck, t, g)) for t in RACE_TRACKS for g in RACE_GRIDS_M]
    t0 = time.time()
    print(f"{run.name}: {len(jobs)} tests on {a.workers} CPU workers", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = [pool.submit(fn, *ar) for fn, ar in jobs]
        results = []
        for (fn, ar), f in zip(jobs, futs):
            try:
                results.append(f.result())
            except Exception as e:                       # one broken test must not lose the others
                results.append({"test": fn.__name__, "ck": ar[1], "error": repr(e)})
            print(f"  done: {fn.__name__} {ar[1:]}", flush=True)
    (run / "eval_report.json").write_text(json.dumps(results, indent=1))
    (run / "eval_report.md").write_text(report_md(run, results, time.time() - t0), encoding="utf-8")
    print(f"report: {run / 'eval_report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
