"""Grip meter: how much grip is there right now?  Found from how the car moves, while it drives.

Why it is needed
----------------
Dust, temperature and tyre wear change the grip by several percent, and no sensor shows it.  A driver
that believes in too much grip runs wide; one that believes in too little is slow.

How it works
------------
We know which commands acted on the car, and how it moved.  So several simulated copies of the car,
each with a different grip, drive the last 0.2 s again from the state measured back then.  The copy that
ends closest to the real car has the right grip.  Older comparisons slowly lose weight (half after 2 s),
so the answer follows a change within a few seconds, but a single bad measurement hardly moves it.
Trusting the best of a bank of models is the idea of LLA-MPC (Al-Sunni et al. 2025, arXiv 2505.19512).

What limits it: only a car near its limit shows its grip.  Cruising down a straight all copies move the same;
then nothing is learnt and the last answer is kept, or noise alone would slowly pull it away.  And any
other error of the simulated car (mass, downforce) is partly mistaken for grip: 5 % more mass gave 0.01.
"""

from __future__ import annotations

import torch

from mv.control.predictor import _CAR_STATE, measured_well
from mv.sim.vehicle_sim import VehicleSim

__all__ = ["GripMeter", "check_driver"]

# shortcut: grip of the car file x 0.60 to 1.15 (tested: 0.70 to 1.08); add lower values before driving on ice
BANK = (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15)
STEP = 0.05                                          # distance between two neighbours in the bank
WINDOW_S = 0.2                                       # the copies drive this long before they are compared
HALF_LIFE_S = 2.0                                    # after this time a comparison counts half
SCALE = {"vx": 0.1, "vy": 0.1, "r": 0.02}            # m/s, m/s, rad/s: differences that count the same
TELLS = 6.0                                          # in these units: copies closer together say nothing about grip (log WP96)


def check_driver(net, env) -> None:
    """Refuse a driver that never learnt what its grip input means: any other value than in training ruins it."""
    if hasattr(net, "obs_norm") and float(net.obs_norm.var[env.obs_layout["car_desc"].start + 2]) < 1e-6:
        raise ValueError("this driver was trained on one car with one grip number; drive it without --bold")


class GripMeter:
    """At every decision: ``grip = meter.look(env.sim)``, then ``meter.acted(...)`` for the commands that acted.

    ``grip`` is a share of the grip in the car file (1.0 = as in the file), one value per car."""

    def __init__(self, env):
        self.n, self.k, dev = env.n, len(BANK), env.device
        self.bank = torch.tensor(BANK, device=dev)
        self.copies = VehicleSim(env.vp, self.n * self.k, dev, env.sim.dt, env.cfg.downshift_frac)
        self.copies.grip[:] = self.bank.repeat(self.n)
        self.steps = round(WINDOW_S / env.sim.dt)
        # start with a weak belief in the car file: any real evidence outweighs it
        self.error = 1e-3 * ((self.bank - 1.0) / STEP).pow(2).repeat(self.n, 1)
        self.grip = torch.ones(self.n, device=dev)
        self.driven = None                           # physics steps since the copies were last set to the measured car

    def acted(self, steer: torch.Tensor, throttle: torch.Tensor, brake: torch.Tensor, held_s: float) -> None:
        """A command that acted on the car for ``held_s`` seconds (as the car got it, see ``DelayPredictor.sent``)."""
        if self.driven is not None:
            command = [torch.nan_to_num(x).repeat_interleave(self.k) for x in (steer, throttle, brake)]
            self.held_s += held_s                    # a game's ticks are not whole physics steps: the rest counts next time
            while self.driven + 0.5 < self.held_s / self.copies.dt:
                self.copies.step(*command)
                self.driven += 1

    def look(self, measured: VehicleSim) -> torch.Tensor:
        """Compare with the measured car (once per window) and return the grip."""
        if self.driven is None or self.driven >= self.steps:
            good = measured_well(measured)
            if self.driven is not None:
                self._compare(measured, self.good & good)
            for name in _CAR_STATE:                  # NaN would crash the copies; "good" remembers it
                value = torch.nan_to_num(getattr(measured, name), posinf=0.0, neginf=0.0)
                setattr(self.copies, name, value.repeat_interleave(self.k, 0))
            self.good, self.driven, self.held_s = good, 0, 0.0
        return self.grip

    def _compare(self, measured: VehicleSim, use: torch.Tensor) -> None:
        copies = torch.stack([getattr(self.copies, name).view(self.n, self.k) / unit for name, unit in SCALE.items()])
        real = torch.stack([getattr(measured, name) / unit for name, unit in SCALE.items()])
        miss = (copies - real[:, :, None]).pow(2).sum(0)
        use = use & ((copies.amax(2) - copies.amin(2)).amax(0) > TELLS)
        error = self.error * 0.5 ** (WINDOW_S / HALF_LIFE_S) + miss.clamp(max=100.0)          # a jolt must not count for ever
        self.error = torch.where(use[:, None], error, self.error)
        # the lowest point of a parabola through the best copy and its two neighbours lies between the bank's values
        best, car = self.error.argmin(1).clamp(1, self.k - 2), torch.arange(self.n, device=self.error.device)
        below, at, above = (self.error[car, best + j] for j in (-1, 0, 1))
        self.grip = self.bank[best] + STEP * (0.5 * (below - above) / (below - 2 * at + above).clamp(min=1e-9)).clamp(-1, 1)
