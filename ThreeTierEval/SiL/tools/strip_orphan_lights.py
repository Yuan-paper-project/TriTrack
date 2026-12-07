#!/usr/bin/env python3
"""Remove traffic-light signals that CARLA would spawn as permanently-red lights.

CARLA builds one traffic light per OpenDRIVE ``<signal type="1000011">`` and
groups it by the ``<controller>`` that references it
(``TrafficLightManager.cpp``, ``RegisterLightComponentFromOpenDRIVE``).  A light
signal that **no controller references** gets a group of its own with no phase
times at all: ``green=0s yellow=0s red=0s``, stuck on red forever.  It ignores
``set_state()`` / ``set_green_time()`` / ``freeze()`` from the client API, so it
cannot be worked around at runtime — it has to go out of the map.

On ``complete_scene_3`` that is signal 144 at (13.8, 3.7), a RoadRunner light
pole that landed on road 18 (``junction="-1"``, no ``<link>``, and the signal's
own ``<validity fromLane="0" toLane="0"/>`` covers no driving lane) instead of
being wired into junction 56's signal phases.

Only signals on non-junction roads are considered: CARLA never spawns lights for
signals sitting on a junction's connecting roads, so those are left alone even
though they have no controller either.

Traffic lights are not baked into the ``.umap`` — they are spawned from these
records on every world load — so editing the installed ``.xodr`` and restarting
the server is enough.  **This edit does not survive a re-export/re-import of the
map**; re-run this tool after one, or fix the pole in RoadRunner for good.

    python tools/strip_orphan_lights.py                       # report only
    python tools/strip_orphan_lights.py --apply               # edit, keeping a .bak
    python tools/strip_orphan_lights.py --restore             # undo from the .bak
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

TRAFFIC_LIGHT_TYPE = "1000011"


def find_orphans(xodr_text: str) -> list[dict]:
    """Light signals on ordinary roads that no <controller> references."""
    root = ET.fromstring(xodr_text)

    controlled = {
        ctrl.get("signalId")
        for controller in root.findall("controller")
        for ctrl in controller.findall("control")
    }

    orphans = []
    for road in root.findall("road"):
        if road.get("junction", "-1") != "-1":
            continue  # CARLA does not spawn lights for signals inside junctions
        for signal in road.findall(".//signal"):
            if signal.get("type") != TRAFFIC_LIGHT_TYPE:
                continue
            if signal.get("id") in controlled:
                continue
            orphans.append({
                "id": signal.get("id"),
                "name": signal.get("name"),
                "road": road.get("id"),
                "s": float(signal.get("s")),
                "t": float(signal.get("t")),
            })
    return orphans


def strip(xodr_text: str, ids: set[str]) -> tuple[str, int]:
    """Drop whole ``<signal id=...>`` elements, text-wise to keep the file byte-stable.

    ElementTree would rewrite formatting, attribute order and float precision of
    the entire 570 KB file, which makes the diff against the RoadRunner export
    unreadable.  A signal element is either self-closing or has children, so
    match both forms.
    """
    removed = 0
    for sid in ids:
        pattern = re.compile(
            r"[ \t]*<signal\b[^>]*\bid=\"%s\"(?:\s*/>|.*?</signal>)\s*?\n" % re.escape(sid),
            re.DOTALL,
        )
        xodr_text, n = pattern.subn("", xodr_text)
        removed += n
    return xodr_text, removed


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--map", default=None, help=f"default: {config.DEFAULT_MAP}")
    p.add_argument("--apply", action="store_true", help="write the change")
    p.add_argument("--restore", action="store_true", help="put the .bak back")
    p.add_argument("--signal", action="append", default=None,
                   help="explicit signal id(s) to remove instead of the detected orphans")
    args = p.parse_args()

    spec = config.get_map(args.map)
    xodr = Path(spec.xodr)
    backup = xodr.with_suffix(".xodr.bak")

    if args.restore:
        if not backup.is_file():
            print(f"no backup at {backup}")
            return 1
        shutil.copy2(backup, xodr)
        print(f"restored {xodr} from {backup}")
        return 0

    text = xodr.read_text()
    orphans = find_orphans(text)

    print(f"map  : {spec.name}")
    print(f"xodr : {xodr}")
    if not orphans:
        print("\nno orphan traffic-light signals — every light belongs to a controller")
        return 0

    print(f"\n{len(orphans)} orphan traffic-light signal(s) — CARLA spawns these "
          f"permanently red:")
    for o in orphans:
        print(f"  signal {o['id']:>4s}  {o['name']}  road {o['road']}  "
              f"s={o['s']:.2f} t={o['t']:.2f}")

    ids = set(args.signal) if args.signal else {o["id"] for o in orphans}

    if not args.apply:
        print("\ndry run — re-run with --apply to remove them")
        return 0

    if not backup.is_file():
        shutil.copy2(xodr, backup)
        print(f"\nbackup -> {backup}")

    new_text, removed = strip(text, ids)
    if removed != len(ids):
        print(f"\n! matched {removed} of {len(ids)} signal(s); nothing written")
        return 1

    # Parse before writing: a bad regex edit must not leave an unloadable map.
    ET.fromstring(new_text)
    xodr.write_text(new_text)
    print(f"\nremoved {removed} signal(s) -> {xodr}")
    print("restart the CARLA server to pick it up (no re-import needed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
