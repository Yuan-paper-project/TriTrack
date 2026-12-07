"""Runtime patches for SimLingo's ``leaderboard_autopilot``, used *only* during
dataset collection.

This is the collection-time sibling of :mod:`tritrack.patches`, and it exists
because the two runs go through two different leaderboards:

* **Evaluation** runs through TriTrack's vendored ``Bench2Drive/leaderboard``.
* **Collection** runs through SimLingo's own ``leaderboard_autopilot`` +
  ``scenario_runner_autopilot``, because that is what the PDM-Lite expert
  (``team_code/autopilot.py``) and the data agent are written against — they
  read scenario internals the stock leaderboard does not expose.  Mixing the
  two trees is how you get an import that resolves but behaves differently.

So the same "load a custom map" fix has to be applied twice, to two different
classes.  Keep the two modules separate rather than generalising one over both:
they patch different code, and evaluation must not inherit collection's traffic
light override.

Two patches are applied here:

1. ``LeaderboardEvaluator._load_and_wait_for_world`` calls
   ``client.load_world(town)`` with the raw ``town`` attribute of the route XML,
   then asserts ``get_map().name.split('/')[-1] == town``.  A packaged custom
   map must be loaded by its full ``/Game/...`` path, which then fails that
   equality test.  -> resolve the name, compare basenames.

2. Traffic light phase durations are shortened after the world loads.  **This
   changes the simulated world**, which is exactly why it lives here and not in
   :mod:`tritrack.patches` — see ``DATA_COLLECTION.md`` for the reasoning.  In
   short: the map's own signal plan leaves each approach red for ~47 s, and at
   4 saved frames/s that would make "stopped at a red light" the single largest
   category in the dataset.  Benchmark scores must still be measured against
   the map's real signal plan, so evaluation never applies this.

Call :func:`apply_all` before instantiating the evaluator.
"""

from __future__ import annotations

_APPLIED = False


def apply_all(green_time: float, yellow_time: float,
              red_time: float | None = None) -> None:
    """Apply every collection-time patch.  Idempotent."""
    global _APPLIED
    if _APPLIED:
        return
    patch_map_loading(green_time, yellow_time, red_time)
    _APPLIED = True


# --------------------------------------------------------------------------- #
# 1. custom map loading  (+ 2. light timing, applied on the same hook)
# --------------------------------------------------------------------------- #

def patch_map_loading(green_time: float, yellow_time: float,
                      red_time: float | None) -> None:
    """Tolerate ``/Game/...`` map paths, then retime the lights.

    The light retiming rides on this hook because it is the one place that is
    guaranteed to run after ``load_world`` and after the leaderboard's own
    ``reset_all_traffic_lights()`` — setting the times any earlier would be
    undone by that reset.
    """
    from leaderboard.leaderboard_evaluator_local import LeaderboardEvaluator
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

    from tritrack.config import resolve_town

    if getattr(LeaderboardEvaluator, "_tritrack_collect_patch", False):
        return

    original = LeaderboardEvaluator._load_and_wait_for_world

    def _load_and_wait_for_world(self, args, town):
        resolved = resolve_town(town)
        if resolved != town:
            print(f"[collect] town {town!r} -> {resolved!r}", flush=True)

        try:
            original(self, args, resolved)
        except Exception as exc:  # noqa: BLE001 - upstream raises bare Exception
            # The upstream name assertion is the *last* statement in the
            # method, so the world, the CarlaDataProvider and the seeds are all
            # already set up by the time it fires.  Anything else is real.
            if "wrong map" not in str(exc):
                raise
            loaded = CarlaDataProvider.get_map().name.split("/")[-1]
            wanted = town.rstrip("/").split("/")[-1]
            if loaded != wanted:
                raise Exception(
                    f"The CARLA server uses the wrong map! Loaded {loaded!r}, "
                    f"wanted {wanted!r}.") from exc
            print(f"[collect] map {loaded!r} loaded (name check relaxed)",
                  flush=True)

        retime_traffic_lights(self.world, green_time, yellow_time, red_time)

    LeaderboardEvaluator._load_and_wait_for_world = _load_and_wait_for_world
    LeaderboardEvaluator._tritrack_collect_patch = True


# --------------------------------------------------------------------------- #
# 2. traffic light retiming
# --------------------------------------------------------------------------- #

def retime_traffic_lights(world, green_time: float, yellow_time: float,
                          red_time: float | None = None) -> int:
    """Shorten every traffic light's phase.  Returns the number retimed.

    Why green+yellow is the lever that matters
    ------------------------------------------
    ``complete_scene_3``'s junction 56 exports four signal controllers
    (``ctrl176``-``ctrl179``, ``sequence`` 0-3).  CARLA drives a signal group by
    handing each controller the road in turn, so one full cycle is

        cycle = n_controllers * (green + yellow)

    and any one approach is red for ``cycle - green``, i.e. the sum of the
    *other* phases.  That is why the map shows a 47 s red off a 10 s green: it
    is not a red duration anyone configured, it is three other phases elapsing.

    Consequently ``set_red_time`` is the weak lever and ``set_green_time`` /
    ``set_yellow_time`` are the strong ones — shortening the phases shortens
    everybody's red.  ``red_time`` is still forwarded when given, because
    CARLA does honour it for lights that are *not* in a group (there are none
    on this map today, but a re-export could add one).

    With the defaults (green 6 s, yellow 2 s) the four-phase cycle drops from
    ~60 s to 32 s, so an approach waits ~24 s worst case and ~12 s on average.
    """
    lights = list(world.get_actors().filter("traffic.traffic_light*"))
    if not lights:
        print("[collect] no traffic lights in this world - nothing to retime",
              flush=True)
        return 0

    for light in lights:
        light.set_green_time(float(green_time))
        light.set_yellow_time(float(yellow_time))
        if red_time is not None:
            light.set_red_time(float(red_time))

    # Read back rather than trusting the setters: a value CARLA declined to
    # apply is otherwise invisible until you are staring at a dataset full of
    # stationary frames.
    observed = {(round(l.get_green_time(), 1),
                 round(l.get_yellow_time(), 1),
                 round(l.get_red_time(), 1)) for l in lights}
    cycle_hint = len(lights) and (green_time + yellow_time)
    print(f"[collect] retimed {len(lights)} traffic lights -> "
          f"green={green_time}s yellow={yellow_time}s "
          f"red={red_time if red_time is not None else 'derived'}; "
          f"read back {sorted(observed)} "
          f"(one phase = {cycle_hint:.1f}s)", flush=True)
    return len(lights)
