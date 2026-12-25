"""A safety supervisor: it keeps the car on the track when its driver goes mad.

The driver (a neural network, or anything else) is bold on purpose, so it must not be the thing that
keeps the car safe.  This is a second, separate program between the driver and the car.  It lets every
command through unchanged as long as the car could still be saved afterwards.

The question it asks, every 0.02 s
----------------------------------
"If I let this command act for a moment (0.06 s) and then take over - brake and steer along the road -
does the car stay on the road until it stands still?"  If yes, the command passes.  If no, the
supervisor takes over right now, while it still can.  This is a *backup manoeuvre* safety filter: the
simplex idea (a clever driver, a simple rescuer, a switch), checked by simulating the rescue
(Wabersich & Zeilinger 2018; Tearle et al. 2021 on small race cars; Hobbs et al. 2022 for the family).

What makes it independent of the driver
---------------------------------------
* Its own car model: a *single-track* model (both front wheels as one, both rear wheels as one),
  built from the car file.  It never sees what the driver thinks.
* Its own grip: the grip of the car file minus a ``reserve``.  With the reserve at 15 % it plans the
  rescue with 85 % of the grip, a little less than a road that is 10 % worse than the file really has.

How it rescues
--------------
Several rescues are simulated side by side.  They differ in where across the road the car should go
(``OFFSETS``) and in how the grip is split: a tyre has one budget for cornering and braking, so a rescue
may corner hard and brake with the rest, or brake hard and give up the line (``SHARES``).  One good rescue
is enough to let the driver's command pass; if none is left, the best one is driven.

A rescue that slides too far does not count
-------------------------------------------
Beyond a certain slip angle the rear tyres hold less the more they slide: the way into a spin.  The car model
is too optimistic there, so a rescue only counts while the rear stays at or below that angle (``slip_k`` = 1), the
"stable handling envelope" of Beal & Gerdes (Brown, Funke, Erlien & Gerdes 2016).  As in their paper the limit is
soft: a car that already slides more than that must only not slide further.

A mad driver does not get the car back
--------------------------------------
A network never repeats a steering command exactly, never throws the wheel over in one step, and moves its pedal
when the supervisor brakes.  A driver that breaks one of these rules is broken: the supervisor then brakes the car
to a standstill and keeps it there.  For a new run make a new ``Supervisor``.

Limits
------
* It only protects as far as its grip assumption holds.  With 10 % less grip than the car file no car was lost
  (1500 faults of the five kinds it was built for).  With 23 % less, 59 of 226 were; with a grip meter 2 of 278.
* Faults whose commands look healthy are the hardest: with a driver that steers the wrong way or reacts 0.3 s late,
  up to 3 of 80 cars left the road by up to 0.7 m (log WP91).
* Commands that act late must be looked ahead of: 80 ms late and with noisy sensors 120 of 259 cars left the road,
  1 of 280 with the delay predictor (log WP92).
* Tried in simulation only, with the exact position of the car and the whole map known.
* One check takes about 170 ms for one car.  Compiled it takes 12 ms, with the same results (log WP94):
  ``supervisor.advance = torch.compile(supervisor.advance, dynamic=False)``; the first call then takes a minute.
"""

from __future__ import annotations

import math

import torch

from mv.vehicle.summary import drive_force_at_speed, unit_peak_power_kw

__all__ = ["Supervisor"]

OFFSETS = (-1.0, -0.5, 0.0, 0.5, 1.0)   # where to go: -1 = right edge, 0 = middle, +1 = left edge
SHARES = (0.95, 0.7, 0.4)               # most of the grip that cornering may take
FULL = 0.95                             # use of the planned grip by cornering and braking together
HOLD_S = (0.02, 0.04)                   # the driver's command acts this long before the rescue starts
ROLLOUT_S = (0.04,) * 20 + (0.08,) * 120  # then the rescue until the car stands, at most 10 s: fine steps first
CRAWL = 2.0                             # below this speed (m/s) a rescue only brakes: too slow to steer anywhere
W_LAT = 3.0                             # how fast the rescue moves to its offset (rad/s, critically damped)
K_YAW = 16.0                            # how hard it damps the car's rotation (1/s): prevents spins
PREVIEW_S = 0.2                         # steer for the bend this far ahead (steering and car react late)
STUCK_S = (0.09, 0.19)                  # alarm: same steering for this long; same pedal for this long of supervisor control
SURE = 0.94                             # with a measured grip: plan with at most this share of the measured grip
JUMP = 0.8                              # alarm: steering jump between two commands (full lock to full lock = 2)


class Supervisor:
    def __init__(self, env, reserve: float = 0.15, edge_m: float = 0.3, slip_k: float = 1.0,
                 view_m: float = 1e6, hold_s=HOLD_S):
        """``env``: a :class:`mv.envs.racing_env.RacingEnv`; only the car file, the map and the car's measured
        state are read.  ``reserve``: share of the car file's grip that is not counted on.  ``edge_m``: how
        far the body may hang over the edge in a rescue (racing drivers touch the edge all the time).
        ``slip_k``: how far the rear may slide in a rescue, 1 = the slip angle of most grip.
        ``view_m``: the rescue must end within this distance (the mapped or visible road)."""
        vp = env.vp
        c, aero, brakes, front, rear = vp.chassis, vp.aero, vp.brakes, vp.tire_front, vp.tire_rear
        self.env, self.road = env, env.tracks
        self.edge_m, self.slip_k, self.view_m = edge_m, slip_k, view_m
        self.most = self.grip = torch.full((env.n,), 1.0 - reserve, device=env.device)     # one value per car
        self.m, self.iz, self.a, self.b, self.wheelbase = c.mass_kg, c.yaw_inertia_kgm2, c.a, c.b, c.wheelbase_m
        self.half_width = 0.5 * c.width_m
        q = 0.5 * aero.air_density
        self.drag = q * aero.cda_m2 / self.m
        # per axle (front, rear): load at rest, downforce, load moved by braking and by cornering, tyre, brake force
        self.fz0 = (2 * vp.static_fz_front, 2 * vp.static_fz_rear)
        self.down = (q * aero.cla_front_m2, q * aero.cla_rear_m2)
        self.pitch = c.mass_kg * c.cg_height_m / c.wheelbase_m
        self.roll = (c.mass_kg * c.cg_height_m / c.track_front_m * c.roll_stiffness_front_frac,
                     c.mass_kg * c.cg_height_m / c.track_rear_m * (1 - c.roll_stiffness_front_frac))
        self.tyre = (front, rear)
        self.peak = (math.radians(front.peak_slip_angle_deg), math.radians(rear.peak_slip_angle_deg))
        # magic formula: force share = sin(C atan(B slip)), with slip = 1 at the peak
        self.C = [2 / math.pi * (math.pi - math.asin(t.falloff_level)) for t in self.tyre]
        self.B = [math.tan(math.pi / (2 * k)) for k in self.C]
        self.brake_n = (brakes.max_torque_nm * brakes.front_share / front.radius_m,
                        brakes.max_torque_nm * (1 - brakes.front_share) / rear.radius_m)
        self.t_brake, self.t_throttle = brakes.response_time_s, vp.powertrain.throttle_response_time_s
        self.t_steer = env.cfg.steer_filter_s
        self.steer_max, self.steer_rate = env.sim.steer_max, env.sim.steer_rate
        self.power, self.pull = 1000.0 * sum(unit_peak_power_kw(u) for u in vp.powertrain.units), drive_force_at_speed(vp, 5.0)
        self.steps = tuple(hold_s) + ROLLOUT_S
        self.n_hold = len(hold_s)
        dev = env.device
        self.offset = torch.tensor(OFFSETS, device=dev).repeat(len(SHARES))
        self.share = torch.tensor(SHARES, device=dev).repeat_interleave(len(OFFSETS))
        # memory of the driver check, one row per car
        self.last = torch.full((env.n, 2), math.nan, device=dev)
        self.stuck_s = torch.zeros(env.n, 2, device=dev)
        self.stop = torch.zeros(env.n, dtype=torch.bool, device=dev)
        self.steering = torch.zeros(env.n, device=dev)                                     # the last one sent

    @torch.no_grad()
    def filter(self, action: torch.Tensor, grip: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """The command to send to the car, and for which cars the supervisor took over.

        ``action``: the driver's (steering, pedal) in [-1, 1], one row per car.
        ``grip``: the grip measured by a :class:`mv.control.grip.GripMeter`, so that a rescue on a slippery road is
        planned with less.  With late commands call this inside ``with predictor.ahead(env):`` (delay predictor)."""
        env, sim = self.env, self.env.sim
        if grip is not None:
            planned = torch.minimum(self.most, SURE * grip)                          # never more than without a meter
            self.grip = torch.where(planned.isfinite(), planned, self.grip)
        clean, valid = torch.nan_to_num(action).clamp(-1, 1), action.isfinite().all(1)
        measured = torch.stack([env.lat, env.head_err, sim.vx, sim.vy, sim.r, sim.steer, sim.thr, sim.brk, sim.ax, sim.ay]).isfinite().all(0)
        backwards = sim.vx < -0.5                                                    # the car model only rolls forwards
        now, off_after, off_now, rescue = self.check(
            clean, env.tid, env.idx, env.along, env.lat, env.head_err, sim.vx, sim.vy, sim.r,
            sim.steer, sim.thr, sim.brk, sim.ax, sim.ay, env.steer_cmd)
        # A car that is already further out may drive on as long as that does not take it further still; else
        # the supervisor would brake every small excursion down to walking pace.
        ok = (off_after.amin(1) <= now.clamp(min=self.edge_m)) & valid & measured & ~backwards
        self.stop |= self._driver_is_mad(action, ~ok) & measured                     # without a measurement nobody can drive well
        ok = ok & ~self.stop
        rescue = rescue[torch.arange(len(ok)), off_now.argmin(1)]
        rescue[:, 1] = torch.where(backwards | ~measured, -1.0, rescue[:, 1])
        rescue[:, 0] = torch.where(measured, rescue[:, 0], self.steering)            # blind: wheel as it was, full brake
        command = torch.where(ok[:, None], clean, rescue)
        self.steering = command[:, 0]
        return command, ~ok

    def _driver_is_mad(self, action, took_over):
        """Signs that a healthy network never shows.  One sign ends the run: the supervisor stops the car for good.

        Largest values of the healthy driver (hours of laps): same steering 0.02 s, same pedal 0.06 s of supervisor
        control, steering jump 0.45.
        shortcut: a network output is never exactly equal twice; allow a small difference when commands are rounded
        on their way (CAN bus)."""
        moving, jump = self.env.sim.vx > 1.0, (action[:, 0] - self.last[:, 0]).abs() > JUMP
        same = (action == self.last) & moving[:, None]
        same[:, 0] &= action[:, 0].abs() < 1.0                    # at full lock a healthy command repeats as well
        same[:, 0] |= ~action.isfinite().all(1) & moving          # one invalid command can come from one bad measurement
        # a pedal flat on the floor is normal, but a healthy driver moves it when the supervisor brakes for it;
        # full braking is what the supervisor wants too, so it is never a sign
        same[:, 1] &= action[:, 1] > -1.0
        time = torch.stack([torch.ones_like(took_over), took_over], 1) * self.env.cfg.control_dt
        self.stuck_s = torch.where(same, self.stuck_s + time, 0.0)
        self.last = action.clone()
        return (self.stuck_s > torch.tensor(STUCK_S, device=action.device)).any(1) | (jump & moving)

    def check(self, action, tid, idx, along, lat, head, vx, vy, r, steer, thr, brk, ax, ay, steer_cmd):
        """Simulate every rescue twice per car: after the driver's command, and starting right now.

        Returns how far the body is over the edge now (m, negative = inside), how far it gets at worst for both
        cases (one column per rescue), and the first command of each rescue."""
        n, k = len(tid), len(self.offset)
        rows = lambda x: x.repeat_interleave(2 * k, 0)  # noqa: E731
        offset, share = self.offset.repeat(2 * n), self.share.repeat(2 * n)
        held = (torch.arange(2 * k, device=tid.device) < k).repeat(n)      # rows that begin with the driver's command
        place = rows(tid), rows(idx), self.road.n[rows(tid)], self.road.ds_each[rows(tid)]
        d_steer, d_thr = rows(action[:, 0]) * self.steer_max, rows(action[:, 1].clamp(min=0))
        d_brk = rows((-action[:, 1]).clamp(min=0))
        s0, grip = rows(along), rows(self.grip)
        state = tuple(rows(x) for x in (along, lat, head, vx, vy, r, steer, thr, brk, ax, ay, steer_cmd * self.steer_max))
        now = self._over(state, *self._road(place, state[0], state[3], self.steps[0])[2:]).view(n, -1)[:, 0]
        worst, first, nobody = torch.full_like(s0, -1e3), None, torch.zeros_like(held)
        slip = slip_now = self._rear_slip(state)
        for i, dt in enumerate(self.steps):
            state, worst, slip, command = self.advance(state, worst, slip, grip, place, offset, share,
                                                       held if i < self.n_hold else nobody, (d_steer, d_thr, d_brk), dt)
            if i == 0:
                first = torch.stack([command[0] / self.steer_max, -command[1]], 1).view(n, 2, k, 2)[:, 1]
            # looking at every 8th step keeps the look itself cheap
            if i % 8 == 7 and self._decided(*self._cost(state, worst, slip, slip_now, s0, grip), state[3] <= 0.3, now.clamp(min=self.edge_m)):
                break
        cost = self._cost(state, worst, slip, slip_now, s0, grip)[0].view(n, 2, k)
        return now, cost[:, 0], cost[:, 1], first

    def _decided(self, cost, least, stands, limit):
        """True when simulating further cannot change any car's decision.  ``least``: what a rescue costs at the very least."""
        cost, least, stands = (x.view(len(limit), 2, -1) for x in (cost, least, stands))
        good = cost[:, 0].amin(1) <= limit                                 # the command may pass
        lost = least[:, 0].amin(1) > limit                                 # it may not, whatever comes
        best = torch.where(stands, cost, math.inf)[:, 1].amin(1)           # the best finished rescue from now ...
        found = best <= torch.where(stands, math.inf, least)[:, 1].amin(1)  # ... beats all unfinished ones
        return bool((good & ~self.stop | (good | lost) & found).all())

    def _cost(self, state, worst, slip, slip_now, s0, grip):
        """How bad each rescue is (m over the edge), with penalties that make it count as failed; and the part that can only grow."""
        too_far = (state[0] - s0 + state[3] ** 2 / (grip * 9.81) - self.view_m).clamp(min=0.0)   # not stopped in view
        sideways = 5.0 * (state[2].abs() > 1.2).float()                    # ended across the road: a spin, never a rescue
        # Do not believe in catching a big slide: 0.1 x the peak slip beyond the limit counts like 0.5 m off the road.
        # A car that slides more already must at least not slide further (else nothing would ever be allowed).
        slide = 5.0 * (slip - slip_now.clamp(min=self.slip_k)).clamp(min=0.0)
        moving = 5.0 * (state[3] > 0.3).float()                            # where a car that still rolls ends is unknown
        return worst + too_far + sideways + slide + moving, worst + slide

    def advance(self, state, worst, slip, grip, place, offset, share, held, driver, dt):
        """One time step of every rescue; the rows in ``held`` still get the driver's command.

        One function without decisions in Python, so that a compiler can turn it into machine code (log WP94)."""
        bend, bend_ahead, w_left, w_right = self._road(place, state[0], state[3], dt)
        limits = self._limits(state[3], state[9], state[10], grip)
        command = self._rescue(state, limits, bend_ahead, w_left, w_right, offset, share)
        to_steer, to_brk = torch.where(held, driver[0], command[0]), torch.where(held, driver[2], command[1])
        state = self._step(state, limits, to_steer, torch.where(held, driver[1], 0.0), to_brk, bend, dt)
        return (state, torch.maximum(worst, self._over(state, w_left, w_right)),
                torch.maximum(slip, self._rear_slip(state)), command)

    # ---- the car model ----------------------------------------------------------------------------------
    def _road(self, place, s, v, dt):
        """Bend (1/m) here and a little ahead, and the distance from the centre line to both edges.

        "Here" is the middle of the coming step: read at its start, a bend would be felt up to 1.5 m too late."""
        tid, idx, n, ds = place
        here = torch.remainder(idx + ((s + 0.5 * v * dt) / ds).floor().long(), n)
        ahead = torch.remainder(idx + ((s + v * PREVIEW_S) / ds).floor().long(), n)
        return self.road.kappa[tid, here], self.road.kappa[tid, ahead], self.road.w_left[tid, here], self.road.w_right[tid, here]

    def _over(self, state, w_left, w_right):
        """How far the body hangs over the track edge at its worse axle (m, negative = inside)."""
        _s, lat, head, *_ = state
        nose, tail = lat + self.a * torch.sin(head), lat - self.b * torch.sin(head)
        return torch.maximum(torch.maximum(nose, tail) - w_left, -torch.minimum(nose, tail) - w_right) + self.half_width

    def _rear_slip(self, state):
        """Rear slip angle, 1 = the angle of most grip.  Beyond it the rear holds less and less: the way into a spin."""
        return ((state[4] - self.b * state[5]) / state[3].clamp(min=5.0)).abs() / self.peak[1]

    def _limits(self, v, ax, ay, grip):
        """Most force (N) each axle can give: sideways front, along front, sideways rear, along rear."""
        out = []
        for i, sign in ((0, -1.0), (1, 1.0)):
            t = self.tyre[i]
            fz = (0.5 * (self.fz0[i] + self.down[i] * v * v + sign * self.pitch * ax)).clamp(min=50.0)     # one wheel
            # Cornering loads the outer wheel and unloads the inner one.  Grip grows less than load does, so
            # the pair loses a little (second-order term of load^e).
            moved = ((self.roll[i] * ay / fz) ** 2).clamp(max=0.8)
            for mu, e in ((t.mu_lat, t.load_exp_lat), (t.mu_long, t.load_exp_long)):
                out.append(2 * grip * mu * t.fz_ref_n * (fz / t.fz_ref_n) ** e * (1 - 0.5 * e * (1 - e) * moved))
        return out

    def _force(self, i, slip):
        """Share of the peak force at ``slip`` (1 = the slip of most grip)."""
        return torch.sin(self.C[i] * torch.atan(self.B[i] * slip))

    def _slip(self, i, force):
        """The other way round: the slip that gives this share of the peak force."""
        return torch.tan(torch.asin(force) / self.C[i]) / self.B[i]

    def _rescue(self, state, limits, bend, w_left, w_right, offset, share):
        """One rescue command: steering angle (rad) and brake (0-1)."""
        _s, lat, head, vx, vy, r, *_ = state
        side_f, along_f, side_r, along_r = limits
        v = vx.clamp(min=2.0)
        room = torch.where(offset > 0, w_left, w_right) - self.half_width
        aim = offset * room.clamp(min=0.0)
        want = v * v * bend - 2 * W_LAT * (v * torch.sin(head) + vy) - W_LAT ** 2 * (lat - aim)   # sideways acceleration
        # never more than BOTH axles can hold: if one gives up first, the other one turns the car round
        most = share * torch.minimum(side_f * self.wheelbase / self.b, side_r * self.wheelbase / self.a) / self.m
        want = torch.minimum(torch.maximum(want, -most), most)
        side = (self.b * self.m * want + self.iz * K_YAW * (want / v - r)) / self.wheelbase / side_f   # share, front axle
        side = side.clamp(-FULL, FULL)
        # brake with what cornering leaves on each axle; a brake-first rescue also brakes through a slide
        used_r = torch.minimum(self._force(1, ((vy - self.b * r) / v / self.peak[1]).clamp(-1, 1)).abs(), share)
        brake = torch.minimum(torch.sqrt((FULL ** 2 - side * side).clamp(min=0.0)) * along_f / self.brake_n[0],
                              torch.sqrt((FULL ** 2 - used_r * used_r).clamp(min=0.0)) * along_r / self.brake_n[1]).clamp(max=1.0)
        along = brake * self.brake_n[0] / along_f
        total = torch.sqrt(along * along + side * side).clamp(1e-3, 0.98)
        slip = self._slip(0, total) / total                                # one slip gives both forces
        angle = (vy + self.a * r) / v + slip * side * self.peak[0]
        brake = torch.where(vx < CRAWL, 1.0, self._force(0, slip * along) * along_f / self.brake_n[0])
        return angle.clamp(-self.steer_max, self.steer_max), brake

    def _step(self, state, limits, to_steer, to_thr, to_brk, bend, dt):
        """Advance the single-track model by ``dt``; position is measured along and across the road."""
        s, lat, head, vx, vy, r, steer, thr, brk, ax, ay, smooth = state
        side_f, along_f, side_r, along_r = limits
        v = vx.clamp(min=2.0)
        rolls = (vx > 0.3).float()
        # actuators: steering is smoothed, then limited in speed; pedals lag (mean over the step, value at its end)
        smooth = smooth + (to_steer - smooth) * (1 - math.exp(-dt / self.t_steer) if self.t_steer > 0 else 1.0)
        steer = steer + (smooth - steer).clamp(-self.steer_rate * dt, self.steer_rate * dt)
        eb, et = math.exp(-dt / self.t_brake), math.exp(-dt / self.t_throttle)
        brake = (to_brk + (brk - to_brk) * self.t_brake / dt * (1 - eb)) * rolls
        drive = (to_thr + (thr - to_thr) * self.t_throttle / dt * (1 - et)) * (self.power / v).clamp(max=self.pull)
        brk, thr = to_brk + (brk - to_brk) * eb, to_thr + (thr - to_thr) * et
        # tyres: braking slip and slip angle share one curve, so each force shrinks when both act.
        # shortcut: all drive on the rear axle; split it by front_frac when a four-wheel-drive car is supervised
        slip_f = self._slip(0, (brake * self.brake_n[0] / along_f).clamp(max=0.999))
        along_n = drive - brake * self.brake_n[1]
        slip_r = self._slip(1, (along_n.abs() / along_r).clamp(max=0.999))
        angle_f, angle_r = (steer - (vy + self.a * r) / v) / self.peak[0], -(vy - self.b * r) / v / self.peak[1]
        total_f = torch.sqrt(slip_f ** 2 + angle_f ** 2).clamp(min=1e-2)
        total_r = torch.sqrt(slip_r ** 2 + angle_r ** 2).clamp(min=1e-2)
        per_f, per_r = self._force(0, total_f) / total_f, self._force(1, total_r) / total_r
        cf, cr = side_f * per_f / self.peak[0], side_r * per_r / self.peak[1]                 # N per rad
        # sideways speed and rotation react faster than dt, so solve for their new values (implicit step)
        im, iz = dt / (self.m * v), dt / (self.iz * v)
        turn = self.a * cf - self.b * cr
        m11, m12 = 1 + (cf + cr) * im, turn * im + dt * vx
        m21, m22 = turn * iz, 1 + (self.a ** 2 * cf + self.b ** 2 * cr) * iz
        q1, q2 = vy + dt * cf * steer / self.m, r + dt * self.a * cf * steer / self.iz
        det = m11 * m22 - m12 * m21
        vy1, r1 = (q1 * m22 - m12 * q2) / det, (m11 * q2 - m21 * q1) / det
        ax1 = (along_r * per_r * slip_r * torch.sign(along_n) - along_f * per_f * slip_f
               - side_f * per_f * angle_f * torch.sin(steer)) / self.m - self.drag * vx * vx
        ay1 = (vy1 - vy) / dt + vx * r1
        vx1 = (vx + dt * (ax1 + vy * r)).clamp(min=0.0)
        rolls = (vx1 > 0.3).float()
        along_v = (vx1 * torch.cos(head) - vy1 * torch.sin(head)) / (1 - lat * bend).clamp(min=0.2)
        return (s + dt * along_v, lat + dt * rolls * (vx1 * torch.sin(head) + vy1 * torch.cos(head)),
                head + dt * rolls * (r1 - bend * along_v), vx1, vy1 * rolls, r1 * rolls, steer, thr, brk, ax1, ay1, smooth)
