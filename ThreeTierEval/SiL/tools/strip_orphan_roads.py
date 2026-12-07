#!/usr/bin/env python3
"""Remove degenerate roads that CARLA's nearest-lane lookups keep tripping over.

``complete_scene_3`` contains RoadRunner artifacts like **road 18**: 31.3 m long,
``junction="-1"``, no ``<link>`` at all, referenced by no junction and by no other
road's predecessor/successor, carrying a single ``driving`` lane of width
**0.00** that runs straight through the middle of junction 56.

Nothing can drive on a zero-width lane, but CARLA still indexes it, and
``Map::GetClosestWaypointOnRoad`` happily returns it because it filters on lane
*type*, not width.  Two consequences seen on this map:

* ``MapBuilder::CheckSignalsOnRoads`` takes ``road_transform.rotation`` from the
  closest waypoint and writes it onto the signal.  For the junction-56 phase-2
  light that closest waypoint is road 18 (0.50 m away, yaw -91.2 deg) instead of
  road 24, the actual south approach -- so the light ends up facing across the
  carriageway at the grass rather than at the traffic it controls.
* It previously hosted the orphan traffic light 144 (see
  ``strip_orphan_lights.py``).

A road is treated as removable only when **all** of these hold, so a real road is
never dropped:

* ``junction == -1``
* no ``<link>`` children, and nothing else links to it
* not named as ``incomingRoad``/``connectingRoad`` by any junction
* no ``<signal>`` children
* every non-``center`` lane is either non-driving or has width ``a == 0``

Edits the *installed* ``.xodr``.  Road geometry is baked into the ``.umap`` mesh,
so removing the record changes what CARLA's map graph knows about, not what you
see -- the (invisible, zero-width) road never had a surface of its own.  Restart
the server to pick it up.  **Does not survive a re-export/re-import**; re-run it
afterwards, together with the other two tools.

    python tools/strip_orphan_roads.py                    # report only
    python tools/strip_orphan_roads.py --apply            # edit, keeping a .bak
    python tools/strip_orphan_roads.py --restore          # undo from the .bak
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tritrack import config  # noqa: E402


def find_degenerate(root: ET.Element) -> list[dict]:
    linked: set[str] = set()
    for j in root.findall("junction"):
        for conn in j.findall("connection"):
            linked.add(conn.get("incomingRoad"))
            linked.add(conn.get("connectingRoad"))
    for rd in root.findall("road"):
        for tag in ("predecessor", "successor"):
            el = rd.find(f"./link/{tag}")
            if el is not None and el.get("elementType") == "road":
                linked.add(el.get("elementId"))

    out = []
    for rd in root.findall("road"):
        rid = rd.get("id")
        if rd.get("junction", "-1") != "-1":
            continue
        if rid in linked:
            continue
        if rd.find("link") is not None:
            continue
        if rd.findall("./signals/signal"):
            continue

        lanes, degenerate = [], True
        for sec in rd.findall("./lanes/laneSection"):
            for side in ("left", "right"):
                el = sec.find(side)
                if el is None:
                    continue
                for ln in el.findall("lane"):
                    w = ln.find("width")
                    a = float(w.get("a")) if w is not None else 0.0
                    lanes.append((ln.get("id"), ln.get("type"), a))
                    if ln.get("type") == "driving" and a > 1e-9:
                        degenerate = False
        if not lanes or not degenerate:
            continue
        out.append({"id": rid, "length": float(rd.get("length")), "lanes": lanes})
    return out


def strip(text: str, ids: list[str]) -> tuple[str, int]:
    """Drop whole <road id=...> elements text-wise, to keep the diff readable."""
    removed = 0
    for rid in ids:
        pat = re.compile(r'[ \t]*<road\b[^>]*\bid="%s"[^>]*>.*?</road>\s*?\n'
                         % re.escape(rid), re.DOTALL)
        text, n = pat.subn("", text)
        removed += n
    return text, removed


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--map", default="complete_scene_3")
    p.add_argument("--apply", action="store_true")
    p.add_argument("--restore", action="store_true")
    p.add_argument("--road", action="append", default=None,
                   help="explicit road id(s) instead of the detected ones")
    args = p.parse_args()

    spec = config.get_map(args.map)
    xodr = Path(spec.xodr)
    backup = xodr.with_suffix(".xodr.bak")   # shared with the other two tools

    if args.restore:
        if not backup.is_file():
            print(f"no backup at {backup}")
            return 1
        shutil.copy2(backup, xodr)
        print(f"restored {xodr} from {backup}")
        return 0

    text = xodr.read_text()
    found = find_degenerate(ET.fromstring(text))

    print(f"map  : {spec.name}\nxodr : {xodr}\n")
    if not found:
        print("no degenerate orphan roads")
        return 0
    print(f"{len(found)} degenerate orphan road(s):")
    for r in found:
        print(f"  road {r['id']:>4}  length {r['length']:7.2f} m  "
              f"lanes: {', '.join(f'{i}:{t}(w={a:.2f})' for i, t, a in r['lanes'])}")

    ids = args.road if args.road else [r["id"] for r in found]
    if not args.apply:
        print("\ndry run -- re-run with --apply to remove them")
        return 0

    if not backup.is_file():
        shutil.copy2(xodr, backup)
        print(f"\nbackup -> {backup}")

    new_text, removed = strip(text, ids)
    if removed != len(ids):
        print(f"\n! matched {removed} of {len(ids)} road(s); nothing written")
        return 1

    root = ET.fromstring(new_text)          # must still parse
    left = {r.get("id") for r in root.findall("road")}
    assert not (set(ids) & left), "road still present after strip"

    xodr.write_text(new_text)
    print(f"\nremoved {removed} road(s) -> {xodr}")
    print(f"roads remaining: {len(left)}")
    print("restart the CARLA server to pick it up (no re-import needed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
