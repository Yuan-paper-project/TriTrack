"""a2e agent with optional TriTrack-side fixes: primed ego history and
pure-pursuit steering. Both off by default; each is independent.

=== 1. PRIMED EGO HISTORY (A2E_PRIME_HISTORY) ===

The stage-2 student conditions each plan on 16 ego-history poses
(`a2e_common.PoseTracker.history`). Standing still makes every one of them
(0, 0, 0) with identity rotation, which is the training set's "standing"
signature — so a stopped ego is fed the strongest possible evidence that it is
stopped, and the flow head keeps planning a standstill. Measured on
`cs3_bench100` route 2 (2026-10-31): the CoC read *"Turn right at the
intersection since the intersection is clear"* while the flow head planned
+0.02 m over the next second and the PID turned that into brake 1.00. The ego
moved 14.5 cm in 25 s under five creeps.

This shim replaces that history, while the ego is stationary, with a
straight-line approach at `A2E_PRIME_SPEED` m/s — i.e. the model is told it was
rolling, so that the standstill prior is not also coming from its own
proprioception. Everything else (images, route hint, CoC, PID) is untouched.

    A2E_PRIME_HISTORY=1     enable (this module is only used when it is set)
    A2E_PRIME_SPEED=3.0     m/s the fabricated approach is travelling
    A2E_PRIME_BELOW=0.1     only prime while the real speed is under this (m/s)

**This fabricates proprioceptive input.** It is a deviation from what the
checkpoint is given in its own closed-loop harness, in the same family as the
creep recovery (which fabricates a throttle) but acting on an observation
rather than an actuator. A scored run using it is not directly comparable with
one that does not, and it must be reported. Default off.

The bundle is NOT modified: its `a2e_agent.py` is loaded from
`$A2E_BUNDLE` under a different module name (the two files share a basename)
and subclassed here.
"""
from __future__ import annotations

import collections
import importlib.util
import math
import os
import pathlib
import re
import sys

import numpy as np

_BUNDLE = os.environ.get("A2E_BUNDLE", "")
if not _BUNDLE:
    raise RuntimeError("A2E_BUNDLE is not set; baselines/run_a2e.sh exports it")
_CL = pathlib.Path(_BUNDLE) / "code" / "src" / "distill" / "closed_loop"
if not (_CL / "a2e_agent.py").is_file():
    raise RuntimeError(f"no a2e_agent.py under {_CL} (A2E_BUNDLE wrong?)")

# The bundle dir must be importable for the bundle agent's own `import
# a2e_common`; the leaderboard only puts THIS file's directory on sys.path.
if str(_CL) not in sys.path:
    sys.path.insert(0, str(_CL))

import a2e_common as cm  # noqa: E402  (resolved via the path inserted above)

# Loaded under an explicit module name: this file is also called *_agent and a
# plain `import a2e_agent` would find whichever of the two came first.
_spec = importlib.util.spec_from_file_location("a2e_agent_bundle", _CL / "a2e_agent.py")
_bundle_agent = importlib.util.module_from_spec(_spec)
sys.modules["a2e_agent_bundle"] = _bundle_agent
_spec.loader.exec_module(_bundle_agent)

PRIME_SPEED = float(os.environ.get("A2E_PRIME_SPEED", "3.0"))
PRIME_BELOW = float(os.environ.get("A2E_PRIME_BELOW", "0.1"))


PURE_PURSUIT = os.environ.get("A2E_PURE_PURSUIT", "0") != "0"
PP_K = float(os.environ.get("A2E_PP_K", "1.2"))          # look-ahead seconds of travel
# Fraction of the PLAN'S OWN arc length to aim at. Measured 2026-10-31: a purely
# speed-scaled look-ahead is wrong for this model. L_d = clip(1.2*v, 3, 12) only
# clears the 3 m floor above 2.5 m/s, which it never sustains -- 93.3% of 3755
# records sat exactly on the floor. Aiming 3 m along a ~17 m plan samples it
# before any curvature develops, so alpha ~ 0 and steering was ~0 (p90 |steer|
# 0.010) even though 30% of plans curved >1 m (p90 20 m lateral). The car tracked
# straight through curves, mounted the kerb and wedged: 89% of routes left their
# lane, 94% ended "vehicle_blocked". The plan already encodes intended speed, so
# scale off it instead and keep the speed term only as a floor-raiser.
PP_FRAC = float(os.environ.get("A2E_PP_FRAC", "0.35"))
# Aim mode. "time" (default) takes the aim point at a fixed TIME along the plan
# rather than a fixed distance, because that is the part of the prediction the
# checkpoint was actually selected on: BUNDLE_INFO.txt gates on
# t0_ade_3s = 1.10 m, while the full 6.4 s t0_ade is 3.48 m -- 3x worse. Steering
# off the far end of the plan therefore tracks the least reliable part of it.
# A2E_PP_T is seconds ahead of NOW (the plan's age is accounted for).
PP_MODE = os.environ.get("A2E_PP_MODE", "time").strip().lower()
PP_T = float(os.environ.get("A2E_PP_T", "2.0"))
# Lateral-acceleration cap. Route 3, 2026-10-31: the model planned a 40 m
# lateral left turn, `desired_speed` is derived from the PLAN'S OWN length so
# the PID commanded full throttle to 9.16 m/s into it, and nothing anywhere
# slowed for curvature -- the car understeered into a building wall (v 8.82 ->
# 2.03 in one step). Cap the target speed at sqrt(a_lat / kappa), and shorten
# the look-ahead in a curve: a long L_d is the classic pure-pursuit understeer,
# and L_d sat clamped at its 12 m ceiling right through that turn.
PP_ALAT = float(os.environ.get("A2E_PP_ALAT", "2.0"))      # m/s^2
# The speed cap must read curvature over the WHOLE plan, not just the aim
# point. Route 3, 2026-10-31: at step 110 the t+2s point was still straight
# (kappa 0.0006 -> v_curve 71 m/s, no reason to slow) while the full plan
# already ended 40 m to the left. The turn only became visible at the aim
# point at step 120, by which time the car was at 6.3 m/s and accelerating;
# it braked at 130 from 8.41 m/s and hit the wall at 140. Scanning the plan
# out to PP_CURV_T seconds sees the same turn ~1 s earlier, while the car is
# still slow enough to settle. Points nearer than PP_CURV_RMIN are skipped:
# 2y/(x^2+y^2) blows up close to the ego and is pure noise there.
PP_CURV_T = float(os.environ.get("A2E_PP_CURV_T", "4.0"))     # s of plan to scan
PP_CURV_RMIN = float(os.environ.get("A2E_PP_CURV_RMIN", "2.0"))   # m
PP_CURV_STRIDE = int(os.environ.get("A2E_PP_CURV_STRIDE", "5"))   # plan pts (0.5 s)
# Hard ceiling on the target speed, independent of plan and curvature (user,
# 2026-10-31). The curvature cap alone still let the car overshoot badly --
# route 3 hit 7.84 m/s against a 5.45 target, because the speed PID carries an
# integral from the preceding straight. Capping the target outright means there
# is far less speed to shed when a turn appears. This model also never drives
# well fast, so the ceiling costs little. A2E_PP_VMAX=0 disables it.
PP_VMAX = float(os.environ.get("A2E_PP_VMAX", "5.0"))   # m/s
# Steering gain on top of the geometric command. Measured 2026-10-31: the
# vehicle is a lincoln.mkz_2020 whose front wheels have max_steer_angle 70 deg,
# so steer = delta/70 IS the correct Ackermann mapping -- route 3's turn
# (kappa 0.085, R 11.8 m) needs atan(2.85/11.8) = 13.6 deg = steer 0.194, and
# that is roughly what was commanded. The commands are small because full lock
# is 70 deg, not because the mapping is wrong. What pure pursuit lacks is any
# cross-track feedback (nothing pulls the car back once it has drifted) and any
# allowance for tyre slip, which needs MORE than the Ackermann angle at speed.
# This gain is the blunt compensation for both; >1 oversteers deliberately.
PP_GAIN = float(os.environ.get("A2E_PP_GAIN", "1.0"))

# Cancel the creep as soon as the car is actually moving. The bundle's
# Creeper applies `max(throttle, 0.75), brake = 0` for the WHOLE creep window
# regardless of speed, which with the 2.5 s window this model needs becomes a
# 2.5 s full-throttle launch that the speed cap cannot touch: route 3 went
# 1.21 -> 6.12 m/s with brake forced off, and only braked at 8.16 once the
# creep expired. The creep exists to break a standstill, not to set cruising
# speed, so it is ended the moment that job is done.
CREEP_CANCEL_V = float(os.environ.get("A2E_CREEP_CANCEL_V", "1.0"))  # m/s

# Do not creep while the model is deliberately stopping. The bundle's creep is
# blind (its own docstring says so), which is why a long stuck_s was what kept
# it out of legitimate waits -- and we shortened stuck_s to 4 s. The CoC gives
# a clean signal: across 4813 samples the model's action grammar starts with
# Stop (1758: "Stop for/since/to/due/because ..."), Keep lane, Keep distance,
# Turn, Adapt speed or Slow down. At a red light it always says "Stop for the
# red traffic light", never "wait". So ^Stop is the discriminator.
#
# Deliberately NOT keyed on "Keep distance to the lead vehicle ... stopped
# ahead" (user, 2026-10-31): the model says that even when the lead vehicle is
# far away, so it is too conservative to pin the car on. When it really means
# to hold station it says so explicitly -- "Stop to keep distance to the lead
# vehicle since it is stopped ahead" -- and that starts with Stop, so it is
# still caught.
#
# OFF by default (user, 2026-10-31): route 3 completed with DS 64 / RC 100
# without it, and with the rest of the stack working the creep now fires very
# rarely (0 times on that route), so there is little for it to guard. The model
# also already reasons about the light correctly on its own.
#   Residual exposure, accepted knowingly: with TRITRACK_LIGHT_CYCLE=fast a red
#   can hold ~21 s, so a car legitimately waiting WILL pass the 4 s stuck timer
#   and get pushed into the junction. The overnight run logged only 2 red-light
#   infractions across 18 routes, so the cost is small.
#   A2E_CREEP_RESPECT_STOP=1 turns it back on; when enabled, a wrong "stop"
#   belief cannot pin the car forever -- on cs3_devtest the model held a
#   red-light CoC for 24 s past the cycle's worst case -- so the suppression
#   expires after A2E_CREEP_STOP_GRACE, still inside the 60 s ActorBlockedTest.
CREEP_RESPECT_STOP = os.environ.get("A2E_CREEP_RESPECT_STOP", "0") != "0"
CREEP_STOP_GRACE = float(os.environ.get("A2E_CREEP_STOP_GRACE", "30.0"))  # s sim
_STOP_RE = re.compile(r"^\s*stop\b", re.I)

# Plan-outlier rejection. Measured on route 3, 2026-10-31: at a standstill the
# model FLIP-FLOPS -- most plans run a healthy ~16.7 m over the horizon, but
# intermittently one comes back at 0.5-1.6 m. Bench2DriveZoo's PID takes
# desired_speed from the first second of plan, so a degenerate plan reads
# desired 0.04 m/s and commands a FULL BRAKE, which kills the little momentum
# the good plans had just built. That alternation -- not an inability to plan
# motion -- is why the car cannot pull away, and it is what the creep was
# really working around. Once moving the plans are consistent (29-48 m), so
# this only ever fires near standstill.
#
# A short plan can also be CORRECT (a red light, a lead vehicle). The
# discriminator is persistence, not length: an outlier is held off for at most
# A2E_PLAN_HOLD ticks, so a model that genuinely means to stop gets its way
# after ~0.5 s, while a one-off glitch is ignored.
PLAN_REJECT = os.environ.get("A2E_PLAN_REJECT", "1") != "0"
PLAN_REJECT_FRAC = float(os.environ.get("A2E_PLAN_REJECT_FRAC", "0.35"))
PLAN_REJECT_MIN_REF = float(os.environ.get("A2E_PLAN_REJECT_MIN_REF", "5.0"))  # m
PLAN_HOLD = int(os.environ.get("A2E_PLAN_HOLD", "10"))   # sim ticks (0.5 s)

# Cross-track term. Pure pursuit steers along an arc to a point on the PLAN,
# and the plan originates at the ego -- so its cross-track error is zero by
# construction and nothing pulls the car back once it has drifted out of lane.
# That is the structural gap behind every failure on this map: drift -> hit
# terrain/kerb/pole -> wedge -> blocked. The missing absolute reference is the
# ROUTE, which the agent already computes as `route_xy` (near + far target in
# the ego frame) and hands to the model. The near point is ~4-5 m ahead on the
# dense route, so its lateral offset is a combined heading + cross-track error.
# Stanley-style: delta_ct = atan2(k * e, max(v, v0)), added to the geometric
# command. k=0 disables it.
PP_CT_GAIN = float(os.environ.get("A2E_PP_CT_GAIN", "0.6"))
PP_CT_V0 = float(os.environ.get("A2E_PP_CT_V0", "2.0"))    # m/s, softens it at rest
PP_R_FRAC = float(os.environ.get("A2E_PP_R_FRAC", "0.5"))  # L_d <= this * turn radius
PP_MIN = float(os.environ.get("A2E_PP_MIN", "5.0"))      # m, floor
# 7 m, not 12. Route 3 step 430: L_d 11.63 m put the aim point in the part of
# the plan that is still straight, while the bend developed 2-3 m further on,
# so steer came out -0.041 against a plan that clearly curved left. A long
# look-ahead is the classic pure-pursuit corner-cut, and the time-based aim
# makes it worse with speed (2 s at 4.9 m/s IS 11 m).
PP_MAX = float(os.environ.get("A2E_PP_MAX", "7.0"))     # m, ceiling
PP_WHEELBASE = float(os.environ.get("A2E_PP_WHEELBASE", "2.85"))   # Lincoln MKZ
PP_MAX_STEER_DEG = float(os.environ.get("A2E_PP_MAX_STEER_DEG", "70.0"))
PP_SMOOTH = float(os.environ.get("A2E_PP_SMOOTH", "0.2"))  # 0=raw, ->1 = heavier low-pass

# Creep "still" threshold. The bundle hardcodes v_still=0.1 m/s and does not
# expose it (a2e_agent builds Creeper(stuck_s, creep_s, throttle) positionally).
# That interacts badly with A2E_PRIME_HISTORY: priming produces just enough
# motion (0.1-0.4 m/s observed on route 1) to hold the ego ABOVE 0.1, so the
# creeper's still-counter keeps resetting and the safety net never fires --
# the worst of both, too slow to progress but not slow enough to recover.
# Raising this to ~0.5 makes a crawl count as stuck.
CREEP_V_STILL = float(os.environ.get("A2E_CREEP_V_STILL", "0.1"))


def get_entry_point():
    return "A2ETunedAgent"


class _PrimedTracker:
    """Wraps `PoseTracker`, forwarding everything except `history()`.

    A wrapper, not a subclass or a patch, so the bundle's own dead reckoning
    still runs untouched — `to_current()` keeps re-expressing the live plan in
    the current ego frame off the REAL poses. Only the history handed to the
    model is substituted, and only while the ego is actually stopped.
    """

    def __init__(self, inner, speed: float, below: float):
        self._inner = inner
        self._speed = speed
        self._below = below
        self._last_speed = 0.0
        self.primed = 0

    def __getattr__(self, name):          # to_current, pose, poses, ...
        return getattr(self._inner, name)

    def update(self, speed: float, compass: float) -> None:
        self._last_speed = float(speed)
        self._inner.update(speed, compass)

    def history(self):
        xyz, rot = self._inner.history()
        if self._last_speed >= self._below:
            return xyz, rot
        # Straight-line approach at `self._speed`: the pose at index i is
        # (N_HISTORY-1-i) * DT seconds old, so it sits that far BEHIND the ego
        # (x forward). Rotation stays identity - a straight approach, no turn.
        n = xyz.shape[0]
        for i in range(n):
            xyz[i] = (-self._speed * (n - 1 - i) * cm.DT, 0.0, 0.0)
            rot[i] = np.eye(3, dtype=rot.dtype)
        xyz[-1] = 0.0
        rot[-1] = np.eye(3, dtype=rot.dtype)
        self.primed += 1
        return xyz, rot


# === 2. PURE-PURSUIT STEERING (A2E_PURE_PURSUIT) ============================
#
# Bench2DriveZoo's PID steers at whichever of its 6 waypoints (0.5 s apart, so
# 2.5 m apart at 5 m/s) has a norm nearest a FIXED aim_dist of 3.5 m. Two costs
# on the digital twin's tight curves: the aim distance does not grow with speed,
# and the aim point is quantised to a coarse grid even though the model's plan
# is 64 points on a 0.1 s grid.
#
# This replaces ONLY the steering with a pure-pursuit law on the dense plan:
#
#     L_d = clip(PP_K * v, PP_MIN, PP_MAX)          look-ahead grows with speed
#     goal = point at arc length L_d along the plan (linear interp, not nearest)
#     delta = atan2(2 * W * sin(alpha), L_d)        alpha = bearing to goal
#     steer = -delta / max_steer                    CARLA: +steer = right
#
# Throttle and brake are untouched: they still come from the bundle's PID, so
# only the lateral behaviour changes. The longitudinal PID also still consumes
# its own 6 waypoints, unchanged.
#
#     A2E_PP_K=1.2            look-ahead = this many seconds of travel
#     A2E_PP_MIN / _MAX       look-ahead clamp, metres (3.0 / 12.0)
#     A2E_PP_WHEELBASE=2.85   m
#     A2E_PP_MAX_STEER_DEG=70 the steer command is delta / this
#     A2E_PP_SMOOTH=0.5       low-pass on the steer command (0 = raw)
#
# Like the creep and the priming, this is a deviation from the bundle's own
# closed-loop stack -- and that PID is the one behind the published UniAD / VAD
# / ORION numbers -- so a scored run using it must say so.


class _DensePlanHolder:
    """`a2e_agent.run_step` hands the PID only the 6 sparse waypoints, so the
    dense plan is captured where it is still available: `controller_waypoints`
    is wrapped at module level (the agent calls it as `cm.controller_waypoints`,
    i.e. looked up on the module at call time)."""

    traj = None
    elapsed = 0.0
    route_xy = None


_dense = _DensePlanHolder()


def _install_route_capture():
    """`route_xy` is built in the agent's tick() and never reaches the PID, so
    capture it where it is made: the agent calls `cm.route_points_ego(...)`,
    looked up on the module at call time."""
    if getattr(cm.route_points_ego, "_tritrack_wrapped", False):
        return
    original = cm.route_points_ego

    def wrapped(*args, **kwargs):
        out = original(*args, **kwargs)
        try:
            _dense.route_xy = np.asarray(out, dtype=np.float64)
        except Exception:
            _dense.route_xy = None
        return out

    wrapped._tritrack_wrapped = True
    cm.route_points_ego = wrapped


def _install_dense_plan_capture():
    if getattr(cm.controller_waypoints, "_tritrack_wrapped", False):
        return
    original = cm.controller_waypoints

    def wrapped(traj_xy, *args, **kwargs):
        _dense.traj = np.asarray(traj_xy, dtype=np.float64)
        # a2e_agent calls this as controller_waypoints(traj, elapsed_s=age/SIM_HZ)
        el = kwargs.get("elapsed_s")
        if el is None and args:
            el = args[0]
        _dense.elapsed = float(el or 0.0)
        return original(traj_xy, *args, **kwargs)

    wrapped._tritrack_wrapped = True
    wrapped._original = original
    cm.controller_waypoints = wrapped


def _goal_at_arclength(traj_xy, dist):
    """Point at arc length `dist` along the plan, measured from the ego (the
    plan does not include the origin). Returns None if the plan is shorter than
    `dist` by more than its last segment, or is degenerate."""
    pts = np.concatenate([np.zeros((1, 2)), np.asarray(traj_xy, dtype=np.float64)])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-3:
        return None                      # a standstill plan: nothing to steer to
    d = min(dist, s[-1])                 # short plan -> aim at its end
    i = int(np.searchsorted(s, d))
    i = max(1, min(i, len(s) - 1))
    span = s[i] - s[i - 1]
    t = 0.0 if span < 1e-9 else (d - s[i - 1]) / span
    return pts[i - 1] + t * (pts[i] - pts[i - 1])


class _CutoffCreeper:
    """Wraps `Creeper` so a creep stops as soon as the ego is moving.

    Everything else is forwarded, including `left`, which the agent reads to
    set its `creeping` flag.
    """

    def __init__(self, inner, v_cancel: float):
        self._inner = inner
        self._v_cancel = v_cancel
        self.cancelled = 0
        self.suppressed = 0
        self.agent = None            # set by setup(), for the live CoC
        self._stop_ticks = 0

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def _wants_stop(self) -> bool:
        coc = getattr(self.agent, "coc", None) or ""
        return bool(_STOP_RE.match(coc))

    def step(self, speed: float, throttle: float, brake: float):
        if CREEP_RESPECT_STOP:
            if self._wants_stop() and abs(float(speed)) < 0.1:
                self._stop_ticks += 1
            else:
                self._stop_ticks = 0
            grace = CREEP_STOP_GRACE * cm.SIM_HZ
            if self._stop_ticks and self._stop_ticks <= grace and self._inner.left == 0:
                # Hold the stillness counter down so no creep can start while
                # the model is deliberately stopped.
                self._inner.still = 0
                self.suppressed += 1
                return throttle, brake, None
        if self._inner.left > 0 and float(speed) >= self._v_cancel:
            self._inner.left = 0        # job done - hand control back
            self._inner.still = 0
            self.cancelled += 1
            return throttle, brake, None
        return self._inner.step(speed, throttle, brake)


class PurePursuitController(cm.PIDController):
    """The bundle's PID with the steering replaced. Longitudinal control is the
    parent's, verbatim."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._steer = 0.0

    def control_pid(self, waypoints, speed):
        """Pure-pursuit steering + a curvature-limited target speed.

        The longitudinal law is the parent's, with one change: the target speed
        is also capped at what the planned curve can be taken at. Implemented
        here rather than by calling super() so the parent's speed PID is stepped
        exactly once, with the capped error.
        """
        wp = np.asarray(waypoints, dtype=np.float64)
        desired_speed = (0.75 * np.linalg.norm(wp[0]) * 2.0
                         + 0.25 * np.linalg.norm(wp[1] - wp[0]) * 2.0)
        traj = _dense.traj
        meta = dict(speed=float(speed), desired_speed=float(desired_speed))

        if traj is None or traj.shape[0] < 2:
            steer = 0.0
            kappa = 0.0
        else:
            # Curvature from the t+2s point: the horizon the checkpoint was
            # gated on (t0_ade_3s 1.10 m vs 3.48 m over the full 6.4 s). A point
            # (x, y) ahead lies on an arc of curvature 2y / (x^2 + y^2).
            i = int(round((PP_T + _dense.elapsed) / cm.DT)) - 1
            i = max(0, min(i, traj.shape[0] - 1))
            rx, ry = float(traj[i][0]), float(traj[i][1])
            r2 = rx * rx + ry * ry
            kappa = (2.0 * ry / r2) if r2 > 1e-6 else 0.0

            # Curvature for the SPEED cap: the sharpest bend anywhere in the
            # next PP_CURV_T seconds of plan, so an approaching turn is seen
            # while there is still room to slow for it.
            # LOCAL curvature (Menger) on triples spaced PP_CURV_STRIDE apart.
            # Not 2y/(x^2+y^2): that is the curvature of the arc from the EGO to
            # a point, which badly understates a turn that begins late in the
            # plan -- on route 3 it read 0.02 where the real bend was 0.07.
            j_end = min(traj.shape[0], int(round((PP_CURV_T + _dense.elapsed) / cm.DT)))
            kappa_max = 0.0
            st = max(1, PP_CURV_STRIDE)
            for j in range(0, j_end - 2 * st, st):
                ax, ay = float(traj[j][0]), float(traj[j][1])
                bx, by = float(traj[j + st][0]), float(traj[j + st][1])
                cx_, cy_ = float(traj[j + 2 * st][0]), float(traj[j + 2 * st][1])
                if ax * ax + ay * ay < PP_CURV_RMIN * PP_CURV_RMIN:
                    continue
                d_ab = math.hypot(bx - ax, by - ay)
                d_bc = math.hypot(cx_ - bx, cy_ - by)
                d_ac = math.hypot(cx_ - ax, cy_ - ay)
                if d_ab < 1e-3 or d_bc < 1e-3 or d_ac < 1e-3:
                    continue
                cross = abs((bx - ax) * (cy_ - ay) - (by - ay) * (cx_ - ax))
                k = 2.0 * cross / (d_ab * d_bc * d_ac)
                if k > kappa_max:
                    kappa_max = k

            ld_cap = PP_MAX
            if abs(kappa) > 1e-4:
                ld_cap = float(np.clip(PP_R_FRAC / abs(kappa), PP_MIN, PP_MAX))
            if PP_MODE == "time" and math.hypot(rx, ry) >= PP_MIN:
                ld = min(math.hypot(rx, ry), ld_cap)
            else:
                pts = np.concatenate([np.zeros((1, 2)), traj])
                plan_len = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
                ld = float(np.clip(max(PP_K * max(float(speed), 0.0),
                                       PP_FRAC * plan_len), PP_MIN, ld_cap))
            goal = _goal_at_arclength(traj, ld)
            if goal is None:
                steer = 0.0
                self._steer = 0.0
                meta.update(pp_steer=0.0, pp_ld=ld, pp_goal=None, pp_kappa=kappa)
            else:
                gx, gy = float(goal[0]), float(goal[1])
                alpha = math.atan2(gy, gx)
                delta = math.atan2(2.0 * PP_WHEELBASE * math.sin(alpha), max(ld, 1e-3))
                raw = float(np.clip(-PP_GAIN * math.degrees(delta) / PP_MAX_STEER_DEG,
                                    -1.0, 1.0))
                # Cross-track correction toward the ROUTE (not the plan).
                ct = 0.0
                ct_e = None
                rxy = _dense.route_xy
                if PP_CT_GAIN > 0 and rxy is not None and rxy.shape[0] >= 1:
                    ct_e = float(rxy[0][1])        # near target, +y = LEFT
                    d_ct = math.atan2(PP_CT_GAIN * ct_e,
                                      max(float(speed), PP_CT_V0))
                    ct = -math.degrees(d_ct) / PP_MAX_STEER_DEG
                raw = float(np.clip(raw + ct, -1.0, 1.0))
                self._steer = PP_SMOOTH * self._steer + (1.0 - PP_SMOOTH) * raw
                steer = float(np.clip(self._steer, -1.0, 1.0))
                meta.update(pp_steer=steer, pp_raw=raw, pp_ld=ld, pp_goal=[gx, gy],
                            pp_alpha_deg=math.degrees(alpha), pp_kappa=kappa,
                            ct_err=ct_e, ct_steer=ct)

        # --- target speed, capped for the curve -----------------------------
        k_speed = max(abs(kappa), float(locals().get("kappa_max", 0.0)))
        v_curve = float("inf")
        if k_speed > 1e-4:
            v_curve = math.sqrt(PP_ALAT / k_speed)
        target = min(float(desired_speed), v_curve)
        if PP_VMAX > 0:
            target = min(target, PP_VMAX)
        meta.update(v_curve=(None if v_curve == float("inf") else v_curve),
                    target_speed=target, pp_kappa=kappa, pp_kappa_max=k_speed,
                    pp_vmax=PP_VMAX)

        brake = bool(target < self.brake_speed
                     or (speed / max(target, 1e-6)) > self.brake_ratio)
        err = float(np.clip(target - speed, 0.0, self.clip_delta))
        throttle = float(np.clip(self.speed_controller.step(err), 0.0, self.max_throttle))
        if brake:
            throttle = 0.0
        meta.update(angle=0.0, aim=meta.get("pp_goal"), delta=err)
        return steer, throttle, float(brake), meta


class A2ETunedAgent(_bundle_agent.A2EAgent):

    def setup(self, path_to_conf_file):
        super().setup(path_to_conf_file)
        if os.environ.get("A2E_PRIME_HISTORY", "0") != "0":
            self.tracker = _PrimedTracker(self.tracker, PRIME_SPEED, PRIME_BELOW)
            print(f"[a2e] ego history PRIMED while v < {PRIME_BELOW} m/s: fabricating a "
                  f"{PRIME_SPEED} m/s straight-line approach (A2E_PRIME_HISTORY)", flush=True)
        if getattr(_bundle_agent, "CREEP", False) and self.creeper is not None:
            self.creeper = cm.Creeper(_bundle_agent.CREEP_STUCK_S, _bundle_agent.CREEP_S,
                                      _bundle_agent.CREEP_THROTTLE, v_still=CREEP_V_STILL)
            print(f"[a2e] creep still-threshold v_still={CREEP_V_STILL} m/s "
                  f"(bundle hardcodes 0.1; A2E_CREEP_V_STILL)", flush=True)
        if getattr(self, "creeper", None) is not None and CREEP_CANCEL_V > 0:
            self.creeper = _CutoffCreeper(self.creeper, CREEP_CANCEL_V)
            self.creeper.agent = self
            print(f"[a2e] creep cancels at v >= {CREEP_CANCEL_V} m/s; "
                  + (f"suppressed while the CoC says Stop, for up to "
                     f"{CREEP_STOP_GRACE:.0f} s" if CREEP_RESPECT_STOP else "stop-intent ignored"),
                  flush=True)
        self._plan_lens = collections.deque(maxlen=10)
        self.n_plan_rejected = 0
        if PLAN_REJECT:
            print(f"[a2e] plan-outlier rejection: hold the previous plan when a new one "
                  f"is < {PLAN_REJECT_FRAC:.0%} of the recent median, for up to "
                  f"{PLAN_HOLD} ticks (A2E_PLAN_REJECT)", flush=True)
        if PURE_PURSUIT:
            _install_dense_plan_capture()
            _install_route_capture()
            self.pid = PurePursuitController()
            law = (f"aim at the plan's t+{PP_T}s point (floor {PP_MIN} m)"
                   if PP_MODE == "time" else
                   f"L_d = clip(max({PP_K}*v, {PP_FRAC}*plan_len), {PP_MIN}, {PP_MAX}) m")
            print(f"[a2e] PURE-PURSUIT steering [{PP_MODE}]: {law}, "
                  f"wheelbase {PP_WHEELBASE} m, max steer {PP_MAX_STEER_DEG} deg, gain {PP_GAIN}, "
                  f"smooth {PP_SMOOTH}, cross-track gain {PP_CT_GAIN} (A2E_PURE_PURSUIT)", flush=True)

    @staticmethod
    def _plan_len(plan):
        if plan is None or len(plan) == 0:
            return 0.0
        pts = np.concatenate([np.zeros((1, 2)), np.asarray(plan, dtype=np.float64)[:, :2]])
        return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())

    def _request_plan(self, tick):
        prev, prev_step = self.plan, self.plan_step
        super()._request_plan(tick)
        if not PLAN_REJECT or prev is None or self.plan is None:
            if self.plan is not None:
                self._plan_lens.append(self._plan_len(self.plan))
            return
        new_len = self._plan_len(self.plan)
        ref = float(np.median(self._plan_lens)) if self._plan_lens else new_len
        held = self.step - prev_step
        if (ref >= PLAN_REJECT_MIN_REF and new_len < PLAN_REJECT_FRAC * ref
                and held <= PLAN_HOLD):
            # Keep following the previous plan; the agent re-expresses it in the
            # current ego frame every tick, so holding costs nothing.
            self.plan, self.plan_step = prev, prev_step
            self.n_plan_rejected += 1
            return
        self._plan_lens.append(new_len)

    def destroy(self):
        cr = getattr(self, "creeper", None)
        if getattr(cr, "suppressed", 0):
            print(f"[a2e] creep suppressed on {cr.suppressed} tick(s) by a Stop intent", flush=True)
        if getattr(self, "n_plan_rejected", 0):
            print(f"[a2e] {self.n_plan_rejected} degenerate plan(s) rejected", flush=True)
        n = getattr(getattr(self, "tracker", None), "primed", 0)
        if n:
            print(f"[a2e] ego history primed on {n} plans", flush=True)
        super().destroy()
