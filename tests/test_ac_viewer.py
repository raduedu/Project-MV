"""Tests for the Assetto Corsa lap viewer (mv/ac/viewer_link.py + the MV Viewer Lua app, log WP32).

The game itself cannot run in tests; what can go wrong on our side is tested:
the shared-memory layouts must match the Lua file byte for byte, the lap must
arrive intact, and the lap preparation (ghost choice, resampling, heading)
must be right.
"""

from __future__ import annotations

import ctypes
import math
import re
import uuid
from pathlib import Path

import numpy as np
import pytest

from mv.ac.viewer_link import (MAX_SAMPLES, VIEWER_STATE_MAGIC, VIEWER_VERSION, Command, ViewerData, ViewerLink,
                               ViewerState, find_ghost, lap_arrays, viewer_layout)

ROOT = Path(__file__).resolve().parents[1]
LUA = ROOT / "mv" / "ac" / "plugin" / "apps" / "lua" / "mv_viewer" / "mv_viewer.lua"
WORKER = LUA.with_name("mv_follow.lua")


def _lua_block(name: str, path: Path = LUA) -> str:
    m = re.search(rf"local {name} = \[\[\n(.*?)\]\]", path.read_text(encoding="utf-8"), re.S)
    assert m, name
    return m.group(1).strip()


def _lua_table(name: str, path: Path) -> list[str]:
    m = re.search(rf"local {name} = \{{\n(.*?)\n\}}", path.read_text(encoding="utf-8"), re.S)
    assert m, name
    return [re.sub(r"\s*--.*$", "", line).strip() for line in m.group(1).splitlines()]


def test_lua_layouts_match_python():
    assert _lua_block("DATA_LAYOUT") == viewer_layout(ViewerData)
    assert _lua_block("STATE_LAYOUT") == viewer_layout(ViewerState)
    # the physics worker reads the same lap memory and shares one control structure with the app (WP34)
    assert _lua_block("DATA_LAYOUT", WORKER) == viewer_layout(ViewerData)
    assert _lua_table("FOLLOW_LAYOUT", WORKER) == _lua_table("FOLLOW_LAYOUT", LUA)
    text = LUA.read_text(encoding="utf-8")
    assert f"VIEWER_VERSION = {VIEWER_VERSION}" in text
    assert "0x3157564D" in text and "0x3153564D" in text
    for name in ("PLAY", "PAUSE", "STOP", "RESTART", "QUIT"):
        assert f"{name} = {getattr(Command, name)}" in text


def test_lua_uses_the_documented_frames():
    """map -> AC world: AC x = map_x, AC z = -map_y; steering negated once (ours: +1 = left)."""
    text = LUA.read_text(encoding="utf-8")
    assert "vec3(s.x, lastGround + rideHeight + 0.05, -s.y)" in text      # placed ON the road (WP33 fix)
    assert "groundY(s.x, -s.y," in text and "ac.trackCoordinateToWorld" in text
    assert "dirSign = -dirSign" in text                                    # direction verified after placing
    assert "vec3(math.cos(yaw), 0, -math.sin(yaw))" in text
    assert "controls.steer = math.max(-1, math.min(1, -s.steer))" in text
    worker = WORKER.read_text(encoding="utf-8")
    assert "return x0 + (x1 - x0) * fr, -(y0 + (y1 - y0) * fr)" in worker  # same map -> AC frame in the worker
    assert "math.cos(yaw), -math.sin(yaw)" in worker
    # WP33/34: recorded gears with the game's own gearbox switched off meanwhile, the gear requested once
    # per shift (not every frame); engine rpm is the game's own (no override: the car is not teleported)
    assert "physics.setCarAutoShifter(0, false)" in text and "controls.requestedGearIndex = g" in text
    assert "setEngineRPM" not in text
    # WP34: forces from a physics worker, ghost = see-through copy of the car model
    assert "physics.startPhysicsWorker, 'mv_follow'" in text and "physics.addForce" in worker
    assert "ac.SimpleMesh.carShape(0" in text and "render.mesh(ghostDraw)" in text   # WP39: drawn see-through
    assert "render.BlendMode.AlphaBlend" in text and "pin.NormalW" in text


def _payload(n=500, ghost=True):
    t = np.linspace(0, 50, n)
    car = {"t": t, "x": 100 * np.cos(t / 8), "y": 100 * np.sin(t / 8), "yaw": t / 8 + math.pi / 2,
           "speed": np.full(n, 12.5), "steer": np.full(n, 0.2), "thr": np.full(n, 0.7), "brk": np.zeros(n),
           "gear": np.full(n, 3.0), "rpm": np.full(n, 6000.0)}
    g = {k: car[k] for k in ("t", "x", "y", "yaw", "speed")}
    return {"meta": {"lap_time": 50.0}, "label": "test lap | ghost", "car": car,
            "ghost": g if ghost else None, "ghost_meta": {"lap_time": 49.0} if ghost else None}


def test_lap_round_trip_through_shared_memory():
    tag = "mv_viewer_test_" + uuid.uuid4().hex[:8]
    link = ViewerLink(tag, tag + "_state")
    try:
        p = _payload()
        lap_id = link.load(p, speed=0.5, loop=False)
        d = link.data
        assert d.seq % 2 == 0 and d.lap_id == lap_id and d.n_car == 500 and d.n_ghost == 500
        assert d.command == Command.PLAY and abs(d.speed - 0.5) < 1e-6 and d.loop == 0
        assert abs(d.car_x[123] - p["car"]["x"][123]) < 1e-3 and abs(d.ghost_yaw[499] - p["ghost"]["yaw"][499]) < 1e-5
        for who in ("car", "ghost"):                      # every sample, the first ones too (WP76: were random memory)
            for f, want in p[who].items():
                got = np.array(getattr(d, f"{who}_{f}")[:500], np.float32)
                assert np.array_equal(got, want.astype(np.float32)), (who, f)
        assert bytes(d.label).rstrip(b"\0").decode() == "test lap | ghost"
        seq0 = d.command_seq
        link.command(Command.PAUSE)
        assert d.command == Command.PAUSE and d.command_seq == seq0 + 1
        assert link.load(_payload(ghost=False)) == lap_id + 1 and d.n_ghost == 0
        assert link.state() is None                       # the game has not written yet
        # what the Lua side writes
        st = ViewerState.from_buffer(link._state_mm)
        st.magic, st.version, st.lap_id_loaded, st.playing, st.physics_allowed = VIEWER_STATE_MAGIC, 1, lap_id, 1, 1
        st.gap_s = 0.42
        s = link.state()
        assert s["lap_id_loaded"] == lap_id and s["playing"] and abs(s["gap_s"] - 0.42) < 1e-6
        del st, d
    finally:
        link.close()


def test_a_lap_longer_than_the_shared_memory_is_refused():
    """WP77: a repaired lap can have more samples than the arrays hold; it used to overwrite the next channel."""
    tag = "mv_viewer_test_" + uuid.uuid4().hex[:8]
    link = ViewerLink(tag, tag + "_state")
    try:
        link.load(_payload(MAX_SAMPLES))                  # exactly full is fine
        assert link.data.n_car == link.data.n_ghost == MAX_SAMPLES
        lap_id, long = int(link.data.lap_id), _payload(MAX_SAMPLES + 1)
        for p in (long, dict(_payload(), ghost=long["ghost"])):      # the lap too long, then only its ghost
            with pytest.raises(ValueError, match="too long"):
                link.load(p)
            assert link.data.lap_id == lap_id and link.data.seq % 2 == 0      # the lap before is still intact
    finally:
        link.close()


def test_lap_preparation():
    n = MAX_SAMPLES + 3000
    t = np.linspace(0, 600, n)
    lap = {"samples": {"t": t.tolist(), "x": np.cos(t).tolist(), "y": np.sin(t).tolist(),
                       "speed": np.ones(n).tolist()}}
    a = lap_arrays(lap)
    assert len(a["t"]) == MAX_SAMPLES and a["t"][0] == 0 and a["t"][-1] == 600
    assert np.all(a["gear"] == 0)                         # missing fields become zeros
    # no recorded heading: derived from the path (CCW circle -> heading = angle + 90 deg)
    lap = {"samples": {"t": [0, 1, 2, 3], "x": [1, 0, -1, 0], "y": [0, 1, 0, -1], "speed": [1, 1, 1, 1]}}
    yaw = lap_arrays(lap)["yaw"]
    assert abs(math.cos(yaw[1]) - (-1)) < 1e-6

    metas = [{"kind": "reference", "car": "A", "track": "imola", "created": "2026-11-18", "key": "old"},
             {"kind": "reference", "car": "A", "track": "imola", "created": "2026-11-20", "key": "new"},
             {"kind": "reference", "car": "B", "track": "imola", "created": "2026-11-21", "key": "other car"},
             {"kind": "learned", "car": "A", "track": "imola", "created": "2026-11-22", "key": "not a ghost"}]
    assert find_ghost({"car": "A", "track": "imola"}, metas)["key"] == "new"
    assert find_ghost({"car": "A", "track": "monza"}, metas) is None


def test_structs_have_no_padding_surprises():
    """Lua's FFI lays the struct out like C with 4-byte alignment; so does ctypes with _pack_ = 4."""
    size = 4 * 12 + 96 + 160 + 4 * 2 + 4 * MAX_SAMPLES * 15
    assert ctypes.sizeof(ViewerData) == size
    assert ctypes.sizeof(ViewerState) == 4 * 12


# ---------------------------------------------------------------- engine speed (WP33)
def test_engine_rpm_follows_gear_ratios():
    from mv.ac.viewer_link import engine_rpm
    from mv.vehicle.params import find_vehicle, load_vehicle
    vp = load_vehicle(find_vehicle("porsche_911_gt3_rs_992"))
    gb = next(iter(vp.powertrain.gearboxes.values()))
    u = vp.powertrain.units[0]
    r = u.front_frac * vp.tire_front.radius_m + (1 - u.front_frac) * vp.tire_rear.radius_m
    v = np.array([30.0, 30.0, 200.0])
    rpm = engine_rpm(v, [3, 4, 1], vp)
    expect = 30.0 / r * gb.ratios[2] * gb.final_drive * 30 / math.pi
    assert abs(rpm[0] - expect) < 1e-6 and rpm[1] < rpm[0]           # higher gear, lower rpm
    assert rpm[2] == u.rpm_max                                         # never above the limiter


# ---------------------------------------------------------------- launcher (WP33) - the game is never started here
OWNER_INI = """[RACE]
TRACK=monza
CONFIG_TRACK=
MODEL=ks_porsche_918_spyder
CARS=6
AI_LEVEL=98
SKIN=old

[LIGHTING]
SUN_ANGLE=50.16
__CM_WEATHER_TYPE=15

[REMOTE]
ACTIVE=1

[SESSION_0]
NAME=Qualifying
TYPE=2

[SESSION_1]
NAME=Race
TYPE=3

[CAR_0]
MODEL=-
SKIN=old
DRIVER_NAME=Owner Name
NATIONALITY=Planet Earth

[CAR_3]
MODEL=some_ai_car
"""


def _ini(text):
    from mv.ac.launch import _parse_ini
    return {n: dict(k) for n, k in _parse_ini(text)}


def test_race_ini_keeps_personal_settings_and_sets_the_session():
    from mv.ac.launch import build_race_ini
    d = _ini(build_race_ini(OWNER_INI, "ks_porsche_911_gt3_rs", "00_lava", "ks_red_bull_ring", "layout_gp"))
    assert d["RACE"]["TRACK"] == "ks_red_bull_ring" and d["RACE"]["CONFIG_TRACK"] == "layout_gp"
    assert d["RACE"]["MODEL"] == "ks_porsche_911_gt3_rs" and d["RACE"]["CARS"] == "1" and d["RACE"]["SKIN"] == "00_lava"
    assert d["LIGHTING"]["SUN_ANGLE"] == "50.16" and d["LIGHTING"]["__CM_WEATHER_TYPE"] == "15"   # weather kept
    assert d["CAR_0"]["DRIVER_NAME"] == "Owner Name" and d["CAR_0"]["SKIN"] == "00_lava"
    assert d["SESSION_0"]["NAME"] == "Practice" and d["SESSION_0"]["TYPE"] == "1"
    assert "SESSION_1" not in d and "CAR_3" not in d and "CAR_1" not in d
    assert d["REMOTE"]["ACTIVE"] == "0"                                   # never online
    g = _ini(build_race_ini(OWNER_INI, "ks_porsche_911_gt3_rs", "00_lava", "imola", "", ghost_car=True,
                            ghost_skin="01_violet"))
    assert g["RACE"]["CARS"] == "2" and g["CAR_1"]["MODEL"] == "ks_porsche_911_gt3_rs"
    assert g["CAR_1"]["SKIN"] == "01_violet"


def test_open_lap_in_game_starts_restarts_or_plays(tmp_path, monkeypatch):
    """Three cases: game closed -> race.ini written (backup kept) + game started; running in the right
    session -> plays at once; running elsewhere -> asks first, closes it only when told to."""
    import mv.ac.launch as L
    ini = tmp_path / "race.ini"
    ini.write_text(OWNER_INI)
    ac_root = tmp_path / "ac"
    (ac_root / "content" / "cars" / "ks_porsche_911_gt3_rs" / "skins" / "00_lava").mkdir(parents=True)
    started, running, session = [], [False], [None]
    monkeypatch.setattr(L, "race_ini_path", lambda: ini)
    monkeypatch.setattr(L, "BACKUP_DIR", tmp_path / "backups")
    monkeypatch.setattr(L, "ac_ids_for_lap", lambda meta: ("ks_porsche_911_gt3_rs", "imola", ""))
    monkeypatch.setattr(L, "game_running", lambda: running[0])
    monkeypatch.setattr(L, "steam_running", lambda: True)
    monkeypatch.setattr(L, "running_session", lambda: session[0])
    monkeypatch.setattr(L, "start_game", lambda root: started.append(root))
    assists = tmp_path / "assists.ini"                 # never the owner's real file
    assists.write_text("[ASSISTS]\nABS=1\nDAMAGE=100\n")
    monkeypatch.setattr(L, "assists_ini_path", lambda: assists)
    monkeypatch.setattr(L, "ASSISTS_BACKUP", tmp_path / "backups" / "assists_owner.ini")
    monkeypatch.setattr(L, "ASSISTS_OWNER", tmp_path / "backups" / "assists_owner.pid")

    class Link:
        def __init__(self):
            self.loaded, self.cmds = 0, []

        def load(self, payload, **kw):
            self.loaded += 1

        def command(self, c, **kw):
            self.cmds.append(c)
            running[0] = False                        # the app closes the game

    link, payload = Link(), {"meta": {}, "label": "lap"}
    r = L.open_lap_in_game(payload, link, ac_root=ac_root)
    assert r["started"] and started == [ac_root] and link.loaded == 1
    assert _ini(ini.read_text())["RACE"]["TRACK"] == "imola"
    assert len(list((tmp_path / "backups").glob("race_*.ini"))) == 1       # the owner's file was kept
    assert _ini(assists.read_text())["ASSISTS"]["DAMAGE"] == "0"            # demo assists (WP55)

    running[0], session[0] = True, {"car": "ks_porsche_911_gt3_rs", "track": "imola", "layout": ""}
    r = L.open_lap_in_game(payload, link, ac_root=ac_root)
    assert "started" not in r and link.loaded == 2 and len(started) == 1   # same session: just play

    session[0] = {"car": "ks_porsche_918_spyder", "track": "monza", "layout": ""}
    r = L.open_lap_in_game(payload, link, ac_root=ac_root)
    assert r["needs_restart"] and not link.cmds and len(started) == 1      # asks, does nothing yet
    r = L.open_lap_in_game(payload, link, restart=True, ac_root=ac_root)
    assert link.cmds == [Command.QUIT] and r["started"] and len(started) == 2

    # the game fails to start, or the lap is refused: the owner's own assists stay in force (WP77)
    def fail(*a, **kw):
        raise OSError("no game")
    L.restore_owner_assists()
    running[0] = False
    with monkeypatch.context() as m:
        m.setattr(L, "start_game", fail)
        with pytest.raises(OSError):
            L.open_lap_in_game(payload, link, ac_root=ac_root)
    assert "DAMAGE=100" in assists.read_text() and not L.ASSISTS_BACKUP.exists()
    link.load = fail
    with pytest.raises(OSError):
        L.open_lap_in_game(payload, link, ac_root=ac_root)
    assert "DAMAGE=100" in assists.read_text() and len(started) == 2


def test_exit_watchdog_ends_only_a_game_that_hangs_after_a_clean_exit(tmp_path):
    """A stand-in process plays the game: untouched while no clean exit is logged, ended after one."""
    import subprocess
    import sys
    import threading
    import time as _t
    from mv.ac.launch import watch_game
    log = tmp_path / "log.txt"
    log.write_text("loading...\n")
    since = _t.time() - 1
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        # no "CLEAN EXIT" in the log: the watchdog must leave it alone
        assert watch_game(proc.pid, since, log, grace_s=0.3, poll_s=0.1, max_hours=1.5 / 3600, restore=False) == "gave up"
        assert proc.poll() is None
        threading.Timer(0.5, lambda: log.write_text("...\nCLEAN EXIT\n")).start()
        assert watch_game(proc.pid, since, log, grace_s=0.5, poll_s=0.1, max_hours=0.01, restore=False) == "ended after clean exit"
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()


def test_stand_in_body_for_cars_the_game_does_not_have(tmp_path):
    """WP46: a car file with no counterpart in the game (the FS electric car) is shown with the body
    listed in vehicles/ac_stand_ins.yaml - only if that car is installed - and the gears follow the
    stand-in's own gearbox: high revs, never over the limiter, one gear at a time, no hunting."""
    from mv.ac.launch import stand_in_for
    from mv.ac.viewer_link import engine_rpm, stand_in_gears
    from mv.vehicle.params import find_vehicle, load_vehicle

    (tmp_path / "content" / "cars" / "tatuusfa1").mkdir(parents=True)
    assert stand_in_for("fs_generic_ev", ac_root=tmp_path) == "tatuusfa1"
    assert stand_in_for("porsche_taycan_turbo_gt_weissach", ac_root=tmp_path) is None   # Panamera not installed here
    assert stand_in_for("no_such_car", ac_root=tmp_path) is None

    body = load_vehicle(find_vehicle("porsche_911_gt3_rs_992"))      # any multi-gear car file from the library
    t = np.arange(0.0, 40.0, 0.04)
    v = 10.0 + 30.0 * (1 - np.cos(t / 40.0 * 2 * np.pi)) / 2           # 36 -> 144 -> 36 km/h
    g = stand_in_gears(t, v, body)
    rpm = engine_rpm(v, g, body)
    u = next(u for u in body.powertrain.units if u.kind == "ice")
    assert g.min() >= 1 and np.all(np.abs(np.diff(g)) <= 1)           # one gear at a time
    changes = np.flatnonzero(np.diff(g))
    assert np.all(np.diff(t[changes + 1]) >= 0.6 - 1e-9)              # held at least 0.6 s
    assert rpm.max() < u.rpm_max                                      # never on the limiter
    assert g[np.argmax(v)] > g[0]                                     # up through the gears and back down


def test_fs_car_is_drawn_with_our_own_generic_model():
    """WP47: the FS car's stand-in entry asks the viewer to hide the game car and draw MV's own
    unbranded FS model; the Lua side has the model, loads it, hides/restores the stand-in, and
    falls back to the visible stand-in if drawing fails."""
    from mv.ac.launch import stand_in_model, stand_in_repaint
    # WP52: the owner preferred the stand-in's detailed body, painted plain, to our drawn model
    assert stand_in_model("fs_generic_ev") is None
    rp = stand_in_repaint("fs_generic_ev")
    assert rp and all(v == "hide" or re.fullmatch(r"[0-9a-fA-F]{6}", v) for v in rp.values())
    assert stand_in_repaint("porsche_taycan_turbo_gt_weissach") == {}         # plain stand-in
    app = ROOT / "mv" / "ac" / "plugin" / "apps" / "lua" / "mv_viewer"
    model = (app / "mv_fsmodel.lua").read_text(encoding="utf-8")
    viewer = (app / "mv_viewer.lua").read_text(encoding="utf-8")
    assert "render.glBegin(render.GLPrimitiveType.Triangles)" in model and "return M" in model
    assert re.search(r"pcall\(require, 'mv_fsmodel'\)", viewer)
    assert "lap.model == 'mv:fs_generic'" in viewer
    assert "setVisible(visible)" in viewer and "ac.onRelease" in viewer        # never left invisible
    assert "fsState.broken" in viewer                                          # failure -> stand-in shown
    assert "mv:repaint:" in viewer and "setMaterialTexture('txDiffuse'" in viewer   # WP52 plain repaint
    assert "sim.isInMainMenu" in viewer and "pendingStart" in viewer      # WP54: hands off in the game menu
    # nothing branded in the model: only generic names in the file
    for word in ("tatuus", "ferrari", "porsche", "dallara", "red bull"):
        assert word not in model.lower()


def test_lua_never_overwrites_vectors_by_accident():
    """WP50: in CSP, ``a:cross(b)`` and ``a:normalize()`` overwrite ``a``. On the game's read-only car
    vectors that is an error ("attempt to write to constant location" - the FS model switched itself
    off in the first in-game run), elsewhere it silently corrupts a direction. Every cross product in
    the viewer must name its own output vector."""
    app = ROOT / "mv" / "ac" / "plugin" / "apps" / "lua" / "mv_viewer"
    for f in ("mv_viewer.lua", "mv_fsmodel.lua"):
        src = (app / f).read_text(encoding="utf-8")
        for m in re.finditer(r":cross\(([^()]*)\)", src):
            assert "," in m.group(1), f"{f}: {m.group(0)} overwrites its own vector"
        assert not re.search(r"car\.\w+:(normalize|cross|scale|add|sub)\(", src), f"{f}: writes into a game vector"



def test_demo_assists_are_applied_and_the_owners_come_back(tmp_path):
    """WP55: a demo gets no damage, forced ABS/TC, no wear; the owner's assists.ini is restored after,
    and a backup left by a crashed demo is never overwritten with demo values."""
    import mv.ac.launch as L
    path, backup = tmp_path / "assists.ini", tmp_path / "b" / "assists_owner.ini"
    owner = "[ASSISTS]\nIDEAL_LINE=0\nABS=1\nTRACTION_CONTROL=1\nDAMAGE=100\nTYRE_WEAR=1\nFUEL_RATE=1\n"
    path.write_text(owner)
    L.apply_demo_assists(path, backup)
    a = _ini(path.read_text())["ASSISTS"]
    assert (a["DAMAGE"], a["ABS"], a["TRACTION_CONTROL"], a["TYRE_WEAR"], a["FUEL_RATE"]) == ("0", "2", "2", "0", "0")
    assert a["IDEAL_LINE"] == "0"                                   # the owner's other settings stay
    L.apply_demo_assists(path, backup)                              # a second demo (first never restored)
    assert backup.read_text() == owner                              # still the owner's, not demo values
    assert L.restore_owner_assists(path, backup) and path.read_text() == owner and not backup.exists()
    assert not L.restore_owner_assists(path, backup)                # nothing left to restore



def test_assists_and_race_settings_are_in_the_folder_the_game_reads():
    """WP76: the demo assists went to Documents/cfg, which the game never reads."""
    import mv.ac.launch as L
    assert L.assists_ini_path() == L.documents_dir() / "Assetto Corsa" / "cfg" / "assists.ini"
    assert L.assists_ini_path().parent == L.race_ini_path().parent


def test_only_the_demo_games_watchdog_restores_the_owners_assists(tmp_path, monkeypatch):
    """WP56: restarting a demo closes game A and starts game B; A's watchdog wakes up late and must not
    put the owner's damage-100 assists back under B's demo."""
    import subprocess
    import sys
    import mv.ac.launch as L
    path, backup, marker = tmp_path / "assists.ini", tmp_path / "assists_owner.ini", tmp_path / "owner.pid"
    monkeypatch.setattr(L, "assists_ini_path", lambda: path)
    monkeypatch.setattr(L, "ASSISTS_BACKUP", backup)
    monkeypatch.setattr(L, "ASSISTS_OWNER", marker)
    path.write_text("[ASSISTS]" + chr(10) + "DAMAGE=100" + chr(10))
    L.apply_demo_assists()
    L.set_assists_owner(999999)                      # game B (still running) owns the demo assists
    log = tmp_path / "log.txt"
    log.write_text("")
    done = subprocess.run([sys.executable, "-c", "pass"])            # game A: already gone
    assert done.returncode == 0
    L.watch_game(123456789, 0.0, log, poll_s=0.01, max_hours=0.001)  # A's watchdog, A not alive
    assert "DAMAGE=0" in path.read_text() and backup.exists()        # B's demo assists untouched
    L.set_assists_owner(123456789)
    L.watch_game(123456789, 0.0, log, poll_s=0.01, max_hours=0.001)  # now it is the owner: restores
    assert "DAMAGE=100" in path.read_text() and not backup.exists() and not marker.exists()


def test_control_panel_restores_assists_a_lost_demo_left_behind(tmp_path, monkeypatch):
    """WP77: PC switched off during a demo = no watchdog. The next start of the panel puts the owner's file
    back, but not while a game (perhaps a demo) is running; a locked file must not stop the panel."""
    import mv.ac.launch as L
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import webui
    path, running = tmp_path / "assists.ini", [True]
    path.write_text("[ASSISTS]\nDAMAGE=100\n")
    monkeypatch.setattr(L, "assists_ini_path", lambda: path)
    monkeypatch.setattr(L, "ASSISTS_BACKUP", tmp_path / "assists_owner.ini")
    monkeypatch.setattr(L, "game_running", lambda: running[0])
    monkeypatch.setattr(webui, "PID_FILE", tmp_path / "webui.pid")
    served = []

    class Server:
        def __init__(self, *a):
            pass

        def serve_forever(self):
            served.append(1)

    monkeypatch.setattr(webui, "ThreadingHTTPServer", Server)
    L.apply_demo_assists()
    webui.serve()
    assert "DAMAGE=0" in path.read_text()                  # a game is running: hands off
    running[0] = False
    with monkeypatch.context() as m:
        m.setattr(L.shutil, "copy2", lambda *a: (_ for _ in ()).throw(PermissionError("locked")))
        webui.serve()
    assert len(served) == 2 and L.ASSISTS_BACKUP.exists()  # still serves; the backup is kept for the next try
    webui.serve()
    assert "DAMAGE=100" in path.read_text() and not L.ASSISTS_BACKUP.exists()


def test_playback_keeps_the_car_centre_inside_the_edges_and_stand_ins_steer_for_their_own_geometry():
    """WP59: a lap that runs its centre past the edge is moved back to the edge (smoothly, only there);
    a lap inside is untouched; a stand-in steers for the same path with its own wheelbase and lock."""
    import copy
    from mv.ac.viewer_link import keep_off_kerbs_shift, stand_in_steer
    from mv.track.generator import random_tracks
    from mv.vehicle.params import find_vehicle, load_vehicle
    tr = random_tracks(1, seed=5, cfg="mixed")[0]
    m = len(tr.xy)
    idx = np.arange(0, m, 2)
    base = {"t": np.arange(len(idx)) * 0.04, "x": tr.xy[idx, 0].copy(), "y": tr.xy[idx, 1].copy()}
    inside = copy.deepcopy(base)
    assert keep_off_kerbs_shift(inside, tr) == 0.0 and np.allclose(inside["x"], base["x"])
    wide = copy.deepcopy(base)
    k = slice(len(idx) // 3, len(idx) // 3 + 40)                  # a stretch 0.8 m past the left edge
    off = tr.w_left[idx[k]] + 0.8
    wide["x"][k] += off * tr.normal[idx[k], 0]
    wide["y"][k] += off * tr.normal[idx[k], 1]
    shift = keep_off_kerbs_shift(wide, tr)
    assert 0.7 < shift < 1.0
    n = (wide["x"][k] - tr.xy[idx[k], 0]) * tr.normal[idx[k], 0] + (wide["y"][k] - tr.xy[idx[k], 1]) * tr.normal[idx[k], 1]
    assert np.all(n <= tr.w_left[idx[k]] + 0.02)                   # centre back at or inside the edge
    far = slice(0, len(idx) // 6)
    assert np.allclose(wide["x"][far], base["x"][far])              # elsewhere unchanged

    ours = load_vehicle(find_vehicle("fs_generic_ev"))
    assert np.allclose(stand_in_steer([0.0, 0.3, -0.5], ours, ours), [0.0, 0.3, -0.5], atol=1e-6)
    body = copy.deepcopy(ours)
    body.chassis.wheelbase_m *= 2.0                                  # longer car: more wheel angle, same path
    assert stand_in_steer([0.3], ours, body)[0] > 0.3
    body = copy.deepcopy(ours)
    body.steering.max_wheel_angle_deg *= 2.0                         # more lock: smaller fraction of it
    assert abs(stand_in_steer([0.3], ours, body)[0] - 0.15) < 0.01
