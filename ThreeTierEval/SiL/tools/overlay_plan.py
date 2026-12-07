#!/usr/bin/env python3
"""Draw the model's predicted trajectory onto an FPV route video.

    python tools/overlay_plan.py \
        --video results/video/<run>/route_13_*.mp4 \
        --meta  results/a2e_viz/<run>_c5/RouteScenario_13_*/meta \
        --out   results/video/overlay/route_13.mp4

Geometry. The saved `plan` is in the agent's ego frame (x forward, +y LEFT),
whose origin is the dead-reckoned **rear axle** (`a2e_common.PoseTracker`). The
recorder's front camera sits at `Location(x=0.8, z=1.6)` relative to the ACTOR
origin, and the rear axle is `REAR_AXLE_OFFSET_M` = 1.25 m behind that, so in
the plan's own frame the camera is 2.05 m ahead and 1.6 m up, pitched -5 deg.

    dx = px - 2.05        forward from the camera
    dy = -py              CARLA +y is RIGHT, the plan's +y is LEFT
    dz = -1.6             the plan lies on the ground, the camera is above it
    pitch about Y, then pinhole with f = W / (2 tan(fov/2))

Time base. The camera runs at `sensor_tick` 0.1 s and the simulator at 0.05 s,
so video frame i is sim step 2i; meta is written every `A2E_SAVE_EVERY` (10)
steps, i.e. every 5th video frame. The recorder attaches its camera when the
hero appears, which is within a frame or two of agent step 0 -- close, but
treat the alignment as approximate, not exact.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os

import cv2
import numpy as np

REAR_AXLE_TO_CAM_X = 0.8 + 1.25      # 2.05 m
CAM_Z = 1.6
CAM_PITCH_DEG = -5.0


def project(pts_ego, w, h, fov_deg):
    """(n,2) plan points (x fwd, y left) -> (n,2) pixel coords + validity mask."""
    f = w / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    cx, cy = w / 2.0, h / 2.0
    p = math.radians(CAM_PITCH_DEG)
    cp, sp = math.cos(p), math.sin(p)
    out, ok = [], []
    for px, py in pts_ego:
        dx = px - REAR_AXLE_TO_CAM_X
        dy = -py
        dz = -CAM_Z
        x_c = cp * dx - sp * dz
        y_c = dy
        z_c = sp * dx + cp * dz
        if x_c <= 0.3:                     # behind / too close to the lens
            out.append((0, 0)); ok.append(False); continue
        u = cx + f * (y_c / x_c)
        v = cy - f * (z_c / x_c)
        out.append((int(round(u)), int(round(v))))
        ok.append(-5000 < u < 5000 and -5000 < v < 5000)
    return out, ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--meta", required=True, help="the route's meta/ directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fov", type=float, default=90.0)
    ap.add_argument("--frames-per-meta", type=int, default=5,
                    help="video frames between meta records (10 sim steps / 2)")
    ap.add_argument("--frame-offset", type=int, default=0,
                    help="shift the meta lookup by this many video frames")
    a = ap.parse_args()

    metas = []
    for f in sorted(glob.glob(os.path.join(a.meta, "*.json"))):
        try:
            metas.append(json.load(open(f)))
        except Exception:
            pass
    if not metas:
        print(f"no meta json under {a.meta}"); return 2

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        print(f"cannot open {a.video}"); return 2
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    i = n_drawn = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx = int(round((i + a.frame_offset) / a.frames_per_meta))
        m = metas[min(max(idx, 0), len(metas) - 1)]
        plan = m.get("plan") or []
        if plan:
            pix, good = project(plan, w, h, a.fov)
            pts = [p for p, g in zip(pix, good) if g]
            if len(pts) > 1:
                cv2.polylines(frame, [np.array(pts, np.int32)], False, (0, 255, 255), 3,
                              cv2.LINE_AA)
                for p in pts:
                    cv2.circle(frame, p, 4, (0, 200, 255), -1, cv2.LINE_AA)
                n_drawn += 1
        goal = m.get("pp_goal")
        if goal:
            gp, gok = project([goal], w, h, a.fov)
            if gok[0]:
                cv2.circle(frame, gp[0], 11, (0, 0, 255), 2, cv2.LINE_AA)
                cv2.drawMarker(frame, gp[0], (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
        bar = [
            f"step {m.get('step','?')}  v {m.get('speed',0):.2f} m/s  des {m.get('desired_speed',0):.2f}",
            f"thr {m.get('throttle',0):.2f}  brk {m.get('brake',0):.2f}  steer {m.get('steer',0):+.3f}"
            + (f"  (pid {m.get('steer_pid'):+.3f})" if m.get('steer_pid') is not None else "")
            + ("  CREEP" if m.get("creeping") else ""),
            f"L_d {m.get('pp_ld','-')}  {str(m.get('coc',''))[:78]}",
        ]
        cv2.rectangle(frame, (0, 0), (w, 74), (0, 0, 0), -1)
        for k, t in enumerate(bar):
            cv2.putText(frame, t, (10, 22 + k * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, "yellow = predicted trajectory (6.4 s)   red = pure-pursuit aim",
                    (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        vw.write(frame)
        i += 1

    cap.release(); vw.release()
    print(f"{a.out}: {i} frames, plan drawn on {n_drawn}, {len(metas)} meta records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
