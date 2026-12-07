#!/usr/bin/env python3
"""Move CARLA's traffic lights onto the RoadRunner poles they belong to.

RoadRunner exports two unrelated kinds of record for one physical traffic light,
distinguishable only by their ``userData``::

    <vectorSignal signalId="{uuid}"/>                       # the pole you place
    <vectorSignal gateId="{uuid}" turnRelation="Left"/>     # a junction gate

The *pole* carries the pose you set in the RoadRunner viewport (``t`` up to
2.9 m of lateral offset, ``zOffset`` 1.3-3.0 m of mast height).  The *gate* is a
lane manoeuvre, not an object, so it has no pose at all: every gate in this map
is written ``t="0" zOffset="0"``.

CARLA builds its lights from the ``<controller>`` elements, and the controllers
reference **gates**.  So ``MapBuilder::ComputeSignalTransform`` places each light
at ``GetDirectedPointInNoLaneOffset(s)`` with zero lateral offset and zero
height — in the middle of the carriageway, lying on the road surface.  That is
the whole reason the lights do not sit where RoadRunner shows them.  The poles
are never spawned at all: ``SpawnTrafficLights`` only takes signals that either
belong to a controller or sit on a non-junction road, and the poles are neither.

Nothing in any exported file links a pole to a gate — that pairing lives only in
the ``.rrscene`` — so it is spelled out in ``PAIRING`` below and is the one thing
here you may need to correct by eye.

This tool, for each gate, solves for the ``(s, t)`` on the gate's own road that
lands on its pole's world position, and rewrites ``s``/``t``/``zOffset``/
``hOffset``.  The maths mirrors ``ComputeSignalTransform`` exactly, including
``ApplyLateralOffset(-t)``, so the light lands where this tool reports it.

Moving ``s`` does not move the stop line.  ``UTrafficLightComponent::
InitializeSign`` builds the trigger box from ``Map.GetWaypoint(road, lane, s)``
and then, for a signal on a junction road with a single non-junction
predecessor, replaces it with that predecessor waypoint -- which is lane
topology, independent of ``s``.  All eight gates here are on junction roads with
exactly one non-junction predecessor, so their trigger boxes are unaffected.

It also drops the 12 pole records CARLA never spawns, so the file stops
advertising 21 traffic lights for a junction that builds 8.

Like ``strip_orphan_lights.py`` this edits the *installed* ``.xodr``.  Traffic
lights are not baked into the ``.umap`` -- they are respawned from these records
on every world load -- so a server restart is enough, no re-import.  **The edit
does not survive a re-export/re-import of the map**; re-run it afterwards.

    python tools/fix_light_poses.py                     # report only
    python tools/fix_light_poses.py --apply             # edit, keeping a .bak
    python tools/fix_light_poses.py --restore           # undo from the .bak
    python tools/fix_light_poses.py --keep-poles        # move lights, keep pole records
    python tools/fix_light_poses.py --fold-144          # also wire 155 into controller 188
"""

from __future__ import annotations

import argparse
import math
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tritrack import config  # noqa: E402

try:
    from scipy.special import fresnel
except ImportError:  # pragma: no cover
    fresnel = None

#: gate signal id -> pole signal id whose pose it should take.
#:
#: Derived geometrically: the poles sit at the eight corners of junction 56, the
#: gates at the four arm entries, and each gate is paired with the pole a driver
#: entering on that arm meets first.  Unambiguous for phases 0 and 2 (2.2 m and
#: 2.5 m); phases 1 and 3 are a judgement call at 9.2 m and 5.3 m.  Signals
#: 137-141 are five duplicate records of 136 on one mast.
PAIRING = {
    "179": "155",   # phase 0, controller 188 -- north arm (road 23)
    "180": "155",
    "181": "157",   # phase 1, controller 189 -- west arm  (road 0)
    "182": "157",
    "185": "157",
    # Phase 2, controller 190 -- south arm (road 24).  Pole 159 is nearer to the
    # gate (2.5 m vs 8.0 m) but sits on the driver's LEFT at x=14.33, while the
    # approach lane is at x=20.29.  CARLA's RHT traffic-light blueprint models a
    # mast standing to the driver's right with the arm reaching left over the
    # carriageway, so a left-side pole can never aim its head at the traffic no
    # matter what hOffset says -- the head and arm are rigid in the mesh.
    # Pole 158 at x=22.54 is 2.25 m to the driver's right: the correct side.
    "183": "158",
    "184": "147",   # phase 3, controller 191 -- east arm  (road 5)
    "186": "147",
    # Gate 187 (new in the 2026-08-25 export, on new junction road 88, wired into
    # controller 191) is deliberately absent: there is no pole record paired with
    # it, so it keeps its exported pose.  Add it here once you have eyeballed
    # which mast it should sit on.
}

#: Per-gate manual overrides applied after the pole-derived pose is computed.
#:
#: ``MapBuilder::CheckSignalsOnRoads`` only overwrites a signal's *rotation* when
#: it actually displaces it, and it displaces whenever the signal sits closer
#: than ``lane_width * 0.7`` to a driving/shoulder lane.  A displaced signal
#: therefore loses its ``hOffset`` and inherits the nearest lane's heading --
#: which for gate 172 was a junction connecting road running across the south
#: approach, leaving the light facing away from the traffic it controls.
#:
#: Nudging ``t`` so the light clears that threshold stops the displacement, and
#: the exported ``hOffset`` (already ~180 deg here) then aims it correctly.
#: Gate 172 measured: t=-0.66 sits 2.41 m from road 83 lane -1 (threshold 2.45,
#: displaced); t=-1.25 sits 3.00 m (clear), moving the light 0.27 m.
#: ``hOffset`` here is only honoured because the ``t`` nudge stops the
#: displacement.  Client-side ``actor.set_transform()`` does NOT work on traffic
#: lights (they are not Movable -- the call is silently ignored), so the angle
#: can only be changed here, followed by a world reload.
#:
#: actor_yaw_deg = 179.35 - degrees(hOffset)   for gate 172 on road 82 at s=14.756
TWEAKS: dict[str, dict[str, float]] = {
    # (gate 172's t/hOffset overrides removed -- they were compensating for the
    # wrong pole.  Re-pairing it to pole 147 puts the mast on the correct side,
    # so the exported pose should stand on its own.  Re-add a t nudge here if
    # the displacement threshold turns out to clip it.)
}

#: Pole records to delete once their pose has been transplanted.  Signal 155 is
#: deliberately NOT here: CARLA does spawn it (non-junction road, no
#: controller), so removing it is strip_orphan_lights.py's job, not this one.
STRIP_POLES = ["147", "148", "149", "150", "151", "152", "153", "154",
               "156", "157", "158", "159"]


# --------------------------------------------------------------------------- #
# OpenDRIVE reference-line geometry
# --------------------------------------------------------------------------- #

def _spiral(g: ET.Element, ds: float) -> tuple[float, float, float]:
    """Clothoid via Fresnel integrals.  57 of this map's 316 segments are spirals."""
    x0, y0 = float(g.get("x")), float(g.get("y"))
    hdg = float(g.get("hdg"))
    sp = g.find("spiral")
    k0, k1 = float(sp.get("curvStart")), float(sp.get("curvEnd"))
    length = float(g.get("length"))
    dk = (k1 - k0) / length if length > 0 else 0.0

    if abs(dk) < 1e-12:                       # degenerate: constant curvature
        if abs(k0) < 1e-12:
            return x0 + ds * math.cos(hdg), y0 + ds * math.sin(hdg), hdg
        r, th = 1.0 / k0, ds * k0
        return (x0 + r * (math.sin(hdg + th) - math.sin(hdg)),
                y0 - r * (math.cos(hdg + th) - math.cos(hdg)), hdg + th)

    if fresnel is None:
        raise RuntimeError("scipy is required: this map's roads use spiral geometry")

    a = 1.0 / math.sqrt(abs(dk))
    sgn = 1.0 if dk > 0 else -1.0
    s0 = k0 / dk                              # arclength of the k=0 point
    root_pi = math.sqrt(math.pi)

    def unit(s: float) -> tuple[float, float]:
        S, C = fresnel(s / (a * root_pi))
        return a * root_pi * C, sgn * a * root_pi * S

    x_a, y_a = unit(s0)
    x_b, y_b = unit(s0 + ds)
    rot = hdg - sgn * (s0 * s0) * abs(dk) / 2.0
    dx, dy = x_b - x_a, y_b - y_a
    c, s_ = math.cos(rot), math.sin(rot)
    return (x0 + dx * c - dy * s_,
            y0 + dx * s_ + dy * c,
            hdg + k0 * ds + 0.5 * dk * ds * ds)


def _eval_geom(g: ET.Element, ds: float) -> tuple[float, float, float]:
    x0, y0 = float(g.get("x")), float(g.get("y"))
    hdg = float(g.get("hdg"))

    if g.find("spiral") is not None:
        return _spiral(g, ds)

    arc = g.find("arc")
    if arc is not None:
        k = float(arc.get("curvature"))
        if abs(k) > 1e-12:
            r, th = 1.0 / k, ds * k
            return (x0 + r * (math.sin(hdg + th) - math.sin(hdg)),
                    y0 - r * (math.cos(hdg + th) - math.cos(hdg)), hdg + th)

    pp = g.find("paramPoly3")
    if pp is not None:
        aU, bU, cU, dU = (float(pp.get(k)) for k in ("aU", "bU", "cU", "dU"))
        aV, bV, cV, dV = (float(pp.get(k)) for k in ("aV", "bV", "cV", "dV"))
        length = float(g.get("length"))
        p = ds / length if pp.get("pRange") == "normalized" else ds
        u = aU + bU * p + cU * p * p + dU * p ** 3
        v = aV + bV * p + cV * p * p + dV * p ** 3
        du = bU + 2 * cU * p + 3 * dU * p * p
        dv = bV + 2 * cV * p + 3 * dV * p * p
        ch, sh = math.cos(hdg), math.sin(hdg)
        return (x0 + u * ch - v * sh, y0 + u * sh + v * ch,
                hdg + math.atan2(dv, du))

    return x0 + ds * math.cos(hdg), y0 + ds * math.sin(hdg), hdg


class RefLine:
    """Road reference lines, matching ``Road::GetDirectedPointInNoLaneOffset``."""

    def __init__(self, root: ET.Element) -> None:
        self.roads = {}
        for rd in root.findall("road"):
            self.roads[rd.get("id")] = dict(
                el=rd,
                geoms=sorted(rd.findall("./planView/geometry"),
                             key=lambda g: float(g.get("s"))),
                length=float(rd.get("length")),
            )

    def pose(self, road_id: str, s: float) -> tuple[float, float, float]:
        r = self.roads[road_id]
        s = max(0.0, min(s, r["length"]))
        seg = r["geoms"][0]
        for g in r["geoms"]:
            if float(g.get("s")) <= s + 1e-9:
                seg = g
            else:
                break
        return _eval_geom(seg, s - float(seg.get("s")))

    def world(self, road_id: str, s: float, t: float) -> tuple[float, float, float]:
        """``ApplyLateralOffset(-t)``: x += -t*sin(h), y += t*cos(h)."""
        x, y, h = self.pose(road_id, s)
        return x - t * math.sin(h), y + t * math.cos(h), h

    def project(self, road_id: str, px: float, py: float,
                samples: int = 4000) -> tuple[float, float, float]:
        """Nearest ``(s, t)`` on this road's reference line to world ``(px, py)``.

        Returns ``(s, t, residual)``.  A non-zero residual means the target lies
        off the end of the road and ``s`` had to be clamped, so the light will
        land short of the pole by that many metres.
        """
        length = self.roads[road_id]["length"]
        best = (0.0, 1e18)
        for i in range(samples + 1):
            s = length * i / samples
            x, y, _ = self.pose(road_id, s)
            d = (x - px) ** 2 + (y - py) ** 2
            if d < best[1]:
                best = (s, d)
        s = best[0]
        # Golden-section refine around the sampled minimum.
        step = length / samples
        lo, hi = max(0.0, s - step), min(length, s + step)
        for _ in range(80):
            m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
            x1, y1, _ = self.pose(road_id, m1)
            x2, y2, _ = self.pose(road_id, m2)
            if (x1 - px) ** 2 + (y1 - py) ** 2 < (x2 - px) ** 2 + (y2 - py) ** 2:
                hi = m2
            else:
                lo = m1
        s = (lo + hi) / 2
        x, y, h = self.pose(road_id, s)
        t = -(px - x) * math.sin(h) + (py - y) * math.cos(h)
        rx, ry, _ = self.world(road_id, s, t)
        return s, t, math.hypot(rx - px, ry - py)


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


# --------------------------------------------------------------------------- #
# Planning
# --------------------------------------------------------------------------- #

def collect_signals(root: ET.Element) -> dict[str, dict]:
    out = {}
    for road in root.findall("road"):
        for sig in road.findall("./signals/signal"):
            ud = sig.find("userData/vectorSignal")
            out[sig.get("id")] = dict(
                id=sig.get("id"), road=road.get("id"), el=sig,
                s=float(sig.get("s")), t=float(sig.get("t")),
                z=float(sig.get("zOffset")), h=float(sig.get("hOffset")),
                # RoadRunner writes its static road signs (Yield_DE, MaxSpeed_*,
                # ...) with a signalId too, so "pole" alone does not mean
                # traffic light -- filter on dynamic as well.
                dynamic=sig.get("dynamic") == "yes",
                kind=("gate" if (ud is not None and ud.get("gateId"))
                      else "pole" if (ud is not None and ud.get("signalId"))
                      else "other"),
            )
    return out


def plan(root: ET.Element, pairing: dict[str, str]) -> list[dict]:
    ref = RefLine(root)
    sigs = collect_signals(root)
    ctrl = {c.get("signalId"): (ctl.get("id"), int(ctl.get("sequence")))
            for ctl in root.findall("controller")
            for c in ctl.findall("control")}

    moves = []
    for gate_id, pole_id in pairing.items():
        if gate_id not in sigs:
            raise KeyError(f"gate signal {gate_id} not in this map")
        if pole_id not in sigs:
            raise KeyError(f"pole signal {pole_id} not in this map")
        gate, pole = sigs[gate_id], sigs[pole_id]

        px, py, ph = ref.world(pole["road"], pole["s"], pole["t"])
        target_heading = ph + pole["h"]          # world heading = tangent + hOffset

        new_s, new_t, residual = ref.project(gate["road"], px, py)
        _, _, gate_h = ref.pose(gate["road"], new_s)

        new_z = pole["z"]
        new_h = _wrap(target_heading - gate_h)
        tweak = TWEAKS.get(gate_id, {})
        if tweak:
            new_s = tweak.get("s", new_s)
            new_t = tweak.get("t", new_t)
            new_z = tweak.get("zOffset", new_z)
            if "hOffset" in tweak:
                new_h = tweak["hOffset"]
            else:                       # keep the light aimed as the pole was
                _, _, gate_h = ref.pose(gate["road"], new_s)
                new_h = _wrap(target_heading - gate_h)
            residual = math.dist(ref.world(gate["road"], new_s, new_t)[:2], (px, py))

        ox, oy, _ = ref.world(gate["road"], gate["s"], gate["t"])
        nx, ny, _ = ref.world(gate["road"], new_s, new_t)

        moves.append(dict(
            tweaked=bool(tweak),
            gate=gate_id, pole=pole_id, road=gate["road"],
            ctrl=ctrl.get(gate_id),
            old=(ox, oy, gate["z"]), new=(nx, ny, new_z),
            target=(px, py, pole["z"]),
            old_s=gate["s"], new_s=new_s, new_t=new_t,
            new_z=new_z, new_h=new_h,
            residual=residual,
            moved=math.dist((ox, oy, gate["z"]), (nx, ny, new_z)),
        ))
    moves.sort(key=lambda m: (m["ctrl"][1] if m["ctrl"] else 99, int(m["gate"])))
    return moves


# --------------------------------------------------------------------------- #
# Text-wise editing
# --------------------------------------------------------------------------- #
# ElementTree would rewrite formatting, attribute order and float precision of
# the whole 570 KB file, making the diff against the RoadRunner export
# unreadable.  Same reasoning as strip_orphan_lights.py.

def _signal_tag(text: str, sid: str) -> re.Match:
    m = re.search(r"<signal\b[^>]*\bid=\"%s\"[^>]*>" % re.escape(sid), text)
    if m is None:
        raise LookupError(f"signal id={sid} not found")
    return m


def set_attrs(text: str, sid: str, attrs: dict[str, float]) -> str:
    m = _signal_tag(text, sid)
    tag = m.group(0)
    for key, val in attrs.items():
        new = f'{key}="{val:.16e}"'
        tag, n = re.subn(r'\b%s="[^"]*"' % re.escape(key), new, tag, count=1)
        if n != 1:
            raise LookupError(f"attribute {key} not found on signal {sid}")
    return text[:m.start()] + tag + text[m.end():]


def strip_signals(text: str, ids: list[str]) -> tuple[str, int]:
    removed = 0
    for sid in ids:
        pat = re.compile(
            r"[ \t]*<signal\b[^>]*\bid=\"%s\"(?:\s*/>|.*?</signal>)\s*?\n" % re.escape(sid),
            re.DOTALL)
        text, n = pat.subn("", text)
        removed += n
    return text, removed


def fold_into_controller(text: str, sid: str, controller_id: str) -> str:
    """Add ``<control signalId=.../>`` to a controller so the signal joins its phase."""
    m = re.search(r'(<controller\b[^>]*\bid="%s"[^>]*>)' % re.escape(controller_id), text)
    if m is None:
        raise LookupError(f"controller id={controller_id} not found")
    indent = "        "
    return (text[:m.end()] + f'\n{indent}<control signalId="{sid}" type=""/>'
            + text[m.end():])


# --------------------------------------------------------------------------- #

def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--map", default="complete_scene_3",
                   help="default: complete_scene_3 (config.DEFAULT_MAP is still cs2)")
    p.add_argument("--apply", action="store_true", help="write the change")
    p.add_argument("--restore", action="store_true", help="put the .bak back")
    p.add_argument("--keep-poles", action="store_true",
                   help="move the lights but keep the non-spawning pole records")
    p.add_argument("--fold-144", action="store_true",
                   help="also add signal 155 to controller 188 so it stops "
                        "spawning as its own permanently-red group")
    args = p.parse_args()

    spec = config.get_map(args.map)
    xodr = Path(spec.xodr)
    backup = xodr.with_suffix(".xodr.bak")     # shared with strip_orphan_lights.py

    if args.restore:
        if not backup.is_file():
            print(f"no backup at {backup}")
            return 1
        shutil.copy2(backup, xodr)
        print(f"restored {xodr} from {backup}")
        return 0

    text = xodr.read_text()
    root = ET.fromstring(text)
    moves = plan(root, PAIRING)

    print(f"map  : {spec.name}")
    print(f"xodr : {xodr}\n")
    print(f"{'gate':>5} {'ph':>3} {'road':>5} {'pole':>5} "
          f"{'from (x,y,z)':>24} {'to (x,y,z)':>24} {'moved':>7} {'ds':>7} "
          f"{'new t':>7} {'resid':>7}")
    for m in moves:
        ph = m["ctrl"][1] if m["ctrl"] else "-"
        print(f"{m['gate']:>5} {ph:>3} {m['road']:>5} {m['pole']:>5} "
              f"({m['old'][0]:7.2f},{m['old'][1]:7.2f},{m['old'][2]:5.2f}) "
              f"({m['new'][0]:7.2f},{m['new'][1]:7.2f},{m['new'][2]:5.2f}) "
              f"{m['moved']:7.2f} {m['new_s'] - m['old_s']:+7.2f} "
              f"{m['new_t']:+7.2f} {m['residual']:7.3f}")

    bad = [m for m in moves if m["residual"] > 0.05]
    if bad:
        print(f"\n! {len(bad)} gate(s) could not reach their pole -- the pole lies off "
              f"the end of the gate's road, so s was clamped:")
        for m in bad:
            print(f"    gate {m['gate']} short by {m['residual']:.2f} m")

    # A pole far from its gate's road needs a big lateral offset.  Legal, and
    # ComputeSignalTransform honours it, but it is worth distinguishing "PAIRING
    # picked the wrong pole" from "this gate's road runs nowhere near any pole",
    # so report the smallest |t| any light pole could have given this gate.
    wide = [m for m in moves if abs(m["new_t"]) > 4.0]
    if wide:
        ref = RefLine(root)
        sigs = collect_signals(root)
        poles = [s for s in sigs.values() if s["kind"] == "pole" and s["dynamic"]]
        print(f"\n! {len(wide)} gate(s) need a lateral offset over 4 m:")
        for m in wide:
            best = min(
                (abs(ref.project(m["road"], *ref.world(p["road"], p["s"], p["t"])[:2])[1]), p["id"])
                for p in poles)
            verdict = ("unavoidable -- no light pole is near this road"
                       if best[0] > 4.0 else
                       f"pole {best[1]} would only need t={best[0]:+.2f} m")
            print(f"    gate {m['gate']} (phase {m['ctrl'][1]}) t={m['new_t']:+.2f} m "
                  f"on road {m['road']} (len {ref.roads[m['road']]['length']:.1f} m), "
                  f"pole {m['pole']}\n        best possible |t| = {best[0]:.2f} m -> {verdict}")

    shared: dict[str, list[str]] = {}
    for m in moves:
        shared.setdefault(m["pole"], []).append(m["gate"])
    stacked = {k: v for k, v in shared.items() if len(v) > 1}
    if stacked:
        print("\nnote: gates sharing one pole spawn coincident light actors. They are "
              "always the\n      same colour (same controller), so this reads as one "
              "light, but the meshes\n      overlap exactly:")
        for pole, gates in stacked.items():
            print(f"    pole {pole} <- gates {', '.join(gates)}")

    if not args.keep_poles:
        print(f"\nalso stripping {len(STRIP_POLES)} pole record(s) CARLA never spawns: "
              f"{', '.join(STRIP_POLES)}")
    if args.fold_144:
        print("also folding signal 155 into controller 188 (phase 0)")
    else:
        print("\nnote: signal 155 is left in place and still spawns as its own "
              "permanently-red group.\n      Gates 168/169 now sit exactly on it -- "
              "pass --fold-144, or run strip_orphan_lights.py --apply.")

    if not args.apply:
        print("\ndry run -- re-run with --apply to write it")
        return 0

    if not backup.is_file():
        shutil.copy2(xodr, backup)
        print(f"\nbackup -> {backup}")

    for m in moves:
        text = set_attrs(text, m["gate"], {
            "s": m["new_s"], "t": m["new_t"],
            "zOffset": m["new_z"], "hOffset": m["new_h"],
        })
    if args.fold_144:
        text = fold_into_controller(text, "155", "188")
    if not args.keep_poles:
        text, removed = strip_signals(text, STRIP_POLES)
        if removed != len(STRIP_POLES):
            print(f"\n! matched {removed} of {len(STRIP_POLES)} pole record(s); "
                  f"nothing written")
            return 1

    # A bad regex edit must not leave an unloadable map.
    new_root = ET.fromstring(text)

    # Re-derive the positions from the written text: the light must actually be
    # where the table above claims.
    check = RefLine(new_root)
    written = collect_signals(new_root)
    worst = 0.0
    for m in moves:
        g = written[m["gate"]]
        x, y, _ = check.world(g["road"], g["s"], g["t"])
        worst = max(worst, math.dist((x, y, g["z"]), m["new"]))
    if worst > 1e-6:
        print(f"\n! readback mismatch of {worst:.6f} m; nothing written")
        return 1

    xodr.write_text(text)
    print(f"\nmoved {len(moves)} traffic light(s) -> {xodr}")
    print(f"readback max error {worst * 1000:.4f} mm")
    print("restart the CARLA server to pick it up (no re-import needed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
