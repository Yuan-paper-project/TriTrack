# TriTrack scenarios — put your scenario classes here

**This folder is the placeholder. Drop your scenario `.py` files directly in
`TriTrack/scenarios/`.** Nothing else needs to be touched: TriTrack imports
every non-underscore `.py` in this directory at evaluation time and merges the
`BasicScenario` subclasses it finds into the leaderboard's scenario registry
(`tritrack/patches.py`, patch 2). You do **not** have to copy files into
`Bench2Drive/scenario_runner/srunner/scenarios/`.

```
TriTrack/
  scenarios/               <-- here
    _template_scenario.py  (copy this, don't edit in place)
    my_pedestrian_dash.py  <-- your file
  routes/
    tritrack_routes.xml    <-- reference it from here
```

Files whose name starts with `_` are ignored by the loader, which is why the
template and `__init__.py` are named the way they are.

## The contract

A scenario is a Python class that

1. subclasses `srunner.scenarios.basic_scenario.BasicScenario`,
2. is **defined** (not merely imported) in a file in this folder,
3. has a constructor signature
   `(self, world, ego_vehicles, config, randomize=False, debug_mode=False, criteria_enable=True, timeout=60)`,
4. implements `_initialize_actors(config)`, `_create_behavior()` and
   `_create_test_criteria()`.

The **class name is the contract with the route file**. A class named
`PedestrianDash` is referenced as `type="PedestrianDash"`.

## Wiring a scenario into a route

Add a `<scenario>` entry to the route in `routes/*.xml`:

```xml
<route id="0" town="complete_scene_2">
   <waypoints>
      <position x="..." y="..." z="..." />
      ...
   </waypoints>
   <scenarios>
      <scenario name="PedestrianDash_1" type="PedestrianDash">
         <distance value="25" />            <!-- your own parameters -->
         <direction value="right" />
         <trigger_point x="16.75" y="16.24" z="0.0" yaw="90.5" />
      </scenario>
   </scenarios>
   <weathers>...</weathers>
</route>
```

* `name` — free-form, must be unique within the run; it is what appears in
  `results.json` and in the per-scenario success table.
* `type` — the class name.
* every child element other than `trigger_point` lands in
  `config.other_parameters[tag]` as a dict of its attributes, e.g.
  `config.other_parameters['distance']['value'] == '25'` (strings — cast them).
* `trigger_point` — where along the route the scenario arms.

### Trigger points must be *on* the route

The leaderboard drops any scenario whose trigger is more than **2 m** or **10°**
from the interpolated route, printing only a warning — the run then silently
measures nothing. Get a legal trigger with:

```bash
python tools/inspect_map.py --route-points --routes routes/tritrack_routes.xml --route-id 0
# ...pick a pose from the table, or snap an approximate one:
python tools/inspect_map.py --snap 16.5,16.0 --routes routes/tritrack_routes.xml --route-id 0
```

and check the whole file afterwards with:

```bash
python tools/validate_setup.py --routes routes/tritrack_routes.xml
```

which reports unknown `type=`s and off-route triggers before you spend
simulator time.

## Writing one

Copy `_template_scenario.py` to a new name and edit it. Useful building blocks
already in the vendored scenario_runner:

| what | where |
| --- | --- |
| spawn/kill actors | `srunner.scenariomanager.carla_data_provider.CarlaDataProvider.request_new_actor` |
| behaviours (drive, brake, wait, teleport) | `srunner.scenariomanager.scenarioatomics.atomic_behaviors` |
| trigger conditions (distance, TTC, speed) | `srunner.scenariomanager.scenarioatomics.atomic_trigger_conditions` |
| criteria (collision, red light, stop sign) | `srunner.scenariomanager.scenarioatomics.atomic_criteria` |
| geometry helpers along a route | `srunner.tools.scenario_helper` |
| steering the background traffic | `srunner.tools.background_manager` |

The 35 stock CARLA-leaderboard-2 scenarios in
`Bench2Drive/scenario_runner/srunner/scenarios/` are the reference
implementations — `hard_break.py` is the shortest, `pedestrian_crossing.py` and
`object_crash_vehicle.py` show actor spawning, `cut_in.py` shows an actor that
interacts with the ego. You can also reference any of those stock classes by
name from a route without writing anything: they are already registered.

Note this map has **no pedestrian navmesh** (the cooked
`Nav/complete_scene_2.bin` is empty), so walkers cannot use CARLA's AI
navigation. Drive them with explicit transforms/controllers
(`ActorTransformSetter`, `KeepVelocity`, `WaypointFollower` on a fixed plan)
rather than `BasicAgent`-style navigation.

## Grouping scenarios into abilities

`tritrack/report.py` aggregates per-scenario success into ability buckets
(Overtaking / Merging / Emergency_Brake / Give_Way / Traffic_Signs, the
Bench2Drive taxonomy). Add your class names to `ABILITY_MAP` there — or to
`configs/abilities.json`, which overrides it — so your scenarios show up in the
ability table instead of the "Unassigned" row.

## Checklist

- [ ] file in `TriTrack/scenarios/`, name does not start with `_`
- [ ] class subclasses `BasicScenario`, constructor signature as above
- [ ] `<scenario type="ClassName">` added to a route in `routes/`
- [ ] `trigger_point` snapped onto that route
- [ ] class name added to `ABILITY_MAP` in `tritrack/report.py`
- [ ] `python tools/validate_setup.py` clean
