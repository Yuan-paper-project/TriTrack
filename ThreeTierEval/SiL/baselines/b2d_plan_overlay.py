"""Trajectory overlay for the Bench2DriveZoo-family agents (ORION, MindDrive).

Mixed into ``TriTrackOrionAgent`` / ``TriTrackMinddriveAgent`` in front of the
upstream class. It draws on the CAM_FRONT frame that the agents' own mp4
writers already tap, so nothing is added to the simulator or the sensor rig and
the run drives exactly as without it.

What is drawn (image only):

* **reference route** (cyan) -- the dense global plan the route is scored on,
  placed with the hero's true pose (CarlaDataProvider), next ~60 m;
* **predicted path** (red) -- MindDrive's ``pw_ego_fut_pred`` path waypoints;
* **predicted speed waypoints** (green dots) -- ``ego_fut_preds``, the timed
  0.5 s-spaced positions (ORION has only these);
* **target point** (orange ring) -- the navigation point fed to the PID.

Capture. The plan is a local of upstream ``run_step``; the cleanest place to
see it is the call into ``self.pidcontroller.control_pid``, which receives
exactly the waypoints and target that steer the car. That method is wrapped on
the per-route PID instance (built fresh in every ``setup()``).

Geometry. Both models plan in the Bench2Drive *lidar* frame: x RIGHT, y
FORWARD, z up, origin at the lidar mount (actor x=-0.39, z=1.84) -- confirmed by
the PID (``atan2(aim[1], aim[0])`` measured from +y, and MindDrive's
``aim[1] > 0.02`` forward gate) and by upstream's CAM_FRONT ``lidar2img``,
whose depth row is ``y - 1.19``. Points are projected with that same
``lidar2img`` (1600x900, fov 70), on the ground plane z = -1.84.
"""

from __future__ import annotations

import numpy as np

import carla
import cv2

_REF_AHEAD_M = 60.0
_GROUND_Z_LIDAR = -1.84
_SRC_W, _SRC_H = 1600, 900

CYAN, RED, GREEN, ORANGE = (255, 255, 0), (60, 60, 255), (80, 255, 80), (0, 140, 255)
_LEGEND = (("reference route", CYAN), ("predicted path", RED),
           ("predicted speed wps", GREEN), ("target point", ORANGE))


class B2DPlanOverlayMixin:
    """Subclass must define ``_OV_LABEL`` and ``_ov_unpack(args) ->
    (path | None, speed_wps | None, target | None)``, each (N,2) lidar xy."""

    _OV_LABEL = "agent"

    @staticmethod
    def _ov_unpack(args):
        raise NotImplementedError

    # -- capture ----------------------------------------------------------- #

    def set_global_plan(self, global_plan_gps, global_plan_world_coord, *a, **kw):
        # Before the base class downsamples it to 50 m keypoints.
        self._ov_dense = [(t.location.x, t.location.y, t.location.z)
                          for t, _ in global_plan_world_coord]
        self._ov_ref_idx = 0
        return super().set_global_plan(global_plan_gps, global_plan_world_coord, *a, **kw)

    def _ov_arm(self):
        self._ov_last = None
        pid = getattr(self, "pidcontroller", None)
        if pid is None or getattr(pid, "_ov_wrapped", False):
            return
        orig = pid.control_pid

        def control_pid(*args, **kwargs):
            try:
                path, wps, tgt = self._ov_unpack(args)
                self._ov_last = tuple(None if p is None else np.asarray(p, np.float64).reshape(-1, 2)
                                      for p in (path, wps, tgt))
            except Exception:
                self._ov_last = None
            return orig(*args, **kwargs)

        pid.control_pid = control_pid
        pid._ov_wrapped = True

    # -- geometry ---------------------------------------------------------- #

    def _ov_project(self, pts_lidar, scale):
        """(N,3) lidar-frame points -> (N,2) pixels in the video, + front mask."""
        P = np.asarray(self.lidar2img["CAM_FRONT"], np.float64)
        homo = np.c_[pts_lidar, np.ones(len(pts_lidar))].T
        q = P @ homo
        ok = q[2] > 0.5
        uv = q[:2] / np.where(ok, q[2], 1.0)
        return np.clip(uv.T * scale, -1e4, 1e4), ok

    def _ov_ground(self, xy):
        return np.c_[xy, np.full(len(xy), _GROUND_Z_LIDAR)]

    def _ov_reference(self):
        dense = getattr(self, "_ov_dense", None)
        if not dense:
            return None
        from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
        hero = CarlaDataProvider.get_hero_actor()
        if hero is None:
            return None
        tf = hero.get_transform()
        loc = np.array([tf.location.x, tf.location.y, tf.location.z])
        lo = max(0, self._ov_ref_idx - 5)
        hi = min(len(dense), self._ov_ref_idx + 300)
        d = np.linalg.norm(np.asarray(dense[lo:hi]) - loc, axis=1)
        self._ov_ref_idx = best = lo + int(np.argmin(d))
        pts, dist = [dense[best]], 0.0
        for p in dense[best + 1:]:
            dist += float(np.linalg.norm(np.subtract(p, pts[-1])))
            if dist > _REF_AHEAD_M:
                break
            pts.append(p)
        world = np.c_[np.asarray(pts), np.ones(len(pts))].T
        act = np.array(tf.get_inverse_matrix()) @ world            # CARLA actor: x fwd, y right
        ego = np.stack([act[0], -act[1], act[2], act[3]])          # B2D ego: y left
        lid = np.linalg.inv(np.asarray(self.lidar2ego, np.float64)) @ ego
        return lid[:3].T

    @staticmethod
    def _ov_polyline(img, uv, ok, color, thick):
        run = []
        for p, good in zip(uv, ok):
            if good:
                run.append(p)
                continue
            if len(run) > 1:
                cv2.polylines(img, [np.int32(run)], False, color, thick, cv2.LINE_AA)
            run = []
        if len(run) > 1:
            cv2.polylines(img, [np.int32(run)], False, color, thick, cv2.LINE_AA)

    # -- drawing ----------------------------------------------------------- #

    def _ov_draw(self, frame, control=None, speed=None):
        """frame: BGR at video size (already resized from 1600x900)."""
        img = np.ascontiguousarray(frame)
        h, w = img.shape[:2]
        scale = np.array([w / _SRC_W, h / _SRC_H])
        layer = img.copy()
        try:
            ref = self._ov_reference()
            if ref is not None and len(ref) > 1:
                uv, ok = self._ov_project(ref, scale)
                self._ov_polyline(layer, uv, ok, CYAN, 6)
        except Exception:
            pass
        path, wps, tgt = getattr(self, "_ov_last", None) or (None, None, None)
        if path is not None:
            uv, ok = self._ov_project(self._ov_ground(np.vstack([[0.0, 0.0], path])), scale)
            self._ov_polyline(layer, uv, ok, RED, 4)
            for p, g in zip(uv[1:], ok[1:]):
                if g:
                    cv2.circle(layer, tuple(np.int32(p)), 4, RED, -1, cv2.LINE_AA)
        if wps is not None:
            if path is None:      # ORION: the speed waypoints are the only path
                uv, ok = self._ov_project(self._ov_ground(np.vstack([[0.0, 0.0], wps])), scale)
                self._ov_polyline(layer, uv, ok, RED, 4)
            uv, ok = self._ov_project(self._ov_ground(wps), scale)
            for p, g in zip(uv, ok):
                if g:
                    cv2.circle(layer, tuple(np.int32(p)), 7, GREEN, -1, cv2.LINE_AA)
        if tgt is not None:
            uv, ok = self._ov_project(self._ov_ground(tgt), scale)
            for p, g in zip(uv, ok):
                if g:
                    cv2.circle(layer, tuple(np.int32(p)), 10, ORANGE, 3, cv2.LINE_AA)
        img = cv2.addWeighted(layer, 0.8, img, 0.2, 0)

        cv2.rectangle(img, (0, 0), (430, 30 + 22 * len(_LEGEND)), (0, 0, 0), -1)
        hud = self._OV_LABEL
        if speed is not None:
            hud += f"  v={speed:4.1f} m/s"
        if control is not None:
            hud += (f"  thr={control.throttle:.2f} brk={control.brake:.2f} "
                    f"str={control.steer:+.2f}")
        cv2.putText(img, hud, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        for i, (name, color) in enumerate(_LEGEND):
            y = 42 + 22 * i
            cv2.line(img, (10, y), (36, y), color, 4, cv2.LINE_AA)
            cv2.putText(img, name, (44, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
        return img
