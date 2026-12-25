"""Delay predictor: let any driver decide from where the car WILL be, not from where it was measured.

Why it is needed
----------------
On a real car a command does not reach the wheels at once.  Sensors, computer, network and actuators
together take roughly 50-150 ms; at 250 km/h the car travels 3.5-10 m in that time.  A driver trained
without delay then steers for a place it has already left, corrects too late, over-corrects, and spins.

How it works
------------
We cannot remove the delay, but we know what will happen during it: every command that will act before
the next one arrives has *already been sent*.  So, at each decision:

1. start from the measured state of the car (now),
2. drive a simulated copy of the car through exactly the commands that are still on their way,
3. show the driver the observation of that future car.

The command the driver then chooses arrives just when the real car is (nearly) in the state the driver
saw.  For the driver the delay has disappeared.  This is the idea of the Smith predictor (1957); racing
and drifting cars use this non-linear form of it (Liniger et al. 2015, arXiv 1711.07300; Werner et al.
2026, arXiv 2606.27914).

What limits it: the simulated car is never quite the real one.  But every decision starts again from a
fresh measurement, so an error only grows for the length of the delay, never over a whole lap.
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager

import torch

from mv.envs.racing_env import RacingEnv
from mv.sim.vehicle_sim import VehicleSim

__all__ = ["DelayPredictor"]

# Everything that decides how the car moves next, plus the engine speed the driver sees.
_CAR_STATE = ("x", "y", "yaw", "vx", "vy", "r", "ax", "ay", "steer", "thr", "brk", "gear", "shift_timer", "soc", "rpm_frac")
_PLACE_ON_TRACK = ("idx", "along", "lat", "head_err", "w_left", "w_right")


def measured_well(car: VehicleSim) -> torch.Tensor:
    """Per car: is every number of its measured motion a number?  A failed sensor calculation gives NaN."""
    return torch.stack([getattr(car, name) for name in _CAR_STATE[:11]]).isfinite().all(0)


class DelayPredictor:
    """Use at every decision: ``obs = p.observe(env)``, let the driver act, then ``p.sent(...)``.

    ``env`` holds the *measured* car in ``env.sim``: the simulator itself, or the shadow environment that
    a game or a real car fills with its telemetry (as ``mv/ac/driver.py`` does).
    ``delay_s`` is the whole delay, from the moment the sensors measure to the moment the wheels get the
    command; it must be measured on the real system.
    ``self.car`` is the car we *believe* in (its ``grip``, ``mass_scale``, ... may be set to better estimates).
    ``meter``: a :class:`mv.control.grip.GripMeter` that keeps the believed grip right while driving.
    """

    def __init__(self, env: RacingEnv, delay_s: float, meter=None):
        if env.hist_len or env.cfg.lap_memory or env.cfg.opponents:
            raise ValueError("DelayPredictor predicts the car, not a driver's memory or its opponents")
        self.car = VehicleSim(env.vp, env.n, env.device, env.sim.dt, env.cfg.downshift_frac)
        # shortcut: the delay is rounded to whole physics steps (8 ms); interpolate if 4 ms ever matters
        steps = round(delay_s / env.sim.dt)
        nothing = torch.zeros(env.n, device=env.device)
        self.on_the_way = deque([(nothing, nothing, nothing)] * steps)     # oldest first
        self.meter = meter
        self.rest = 0.0                                                    # part of a physics step not yet counted

    def sent(self, steer: torch.Tensor, throttle: torch.Tensor, brake: torch.Tensor, held_s: float) -> None:
        """Remember a command that was just sent and stays the same for ``held_s`` seconds.

        One value per car, exactly as the car gets them: steering -1..1, pedals 0..1, after any filter."""
        command = steer.clone(), throttle.clone(), brake.clone()           # the caller may change its own later
        self.rest += held_s / self.car.dt
        while self.rest >= 0.5:
            self.rest -= 1.0
            self.on_the_way.append(command)
            arrives = self.on_the_way.popleft()                    # the oldest one reaches the wheels in the meantime
            if self.meter:
                self.meter.acted(*arrives, self.car.dt)

    def state_ahead(self, measured: VehicleSim) -> VehicleSim:
        """The believed car at the moment the next command will arrive; its speed is NaN after an invalid measurement."""
        good = measured_well(measured)
        for name in _CAR_STATE:                                   # NaN would crash the physics
            setattr(self.car, name, torch.nan_to_num(getattr(measured, name), posinf=0.0, neginf=0.0))
        # shortcut: PyTorch physics, 2-3 ms per step for one car on a fully loaded laptop CPU (32 ms for a delay of
        # 80 ms). That time is itself delay: measure it. Compiled it is 13 times faster (log WP94):
        # ``predictor.car.step = torch.compile(predictor.car.step, dynamic=False)``
        for command in self.on_the_way:
            self.car.step(*command)
        self.car.vx = torch.where(good, self.car.vx, float("nan"))    # nobody may take a guess for a measurement
        return self.car

    def observe(self, env: RacingEnv) -> torch.Tensor:
        """The driver's usual observation, but of the car at the moment its command will arrive."""
        with self.ahead(env):
            return env._observe(torch.arange(env.n, device=env.device))

    @contextmanager
    def ahead(self, env: RacingEnv):
        """Inside ``with p.ahead(env):`` the environment shows the car at the moment the next command arrives.

        For everything that has to judge that command, not only the driver: a safety supervisor that looks at the
        measured car instead lost 120 of 259 cars with a delay of 80 ms, one that looks ahead 1 of 280 (log WP92)."""
        measured, place = env.sim, {name: getattr(env, name) for name in _PLACE_ON_TRACK}
        if self.meter:
            self.car.grip = self.meter.look(measured)
        env.sim = self.state_ahead(measured)
        try:
            # the track search looks one decision ahead at a time, so repeat it for a longer delay
            for _ in range(1 + len(self.on_the_way) // env.cfg.substeps):
                env._locate()
            yield
        finally:
            env.sim = measured
            for name, value in place.items():
                setattr(env, name, value)
