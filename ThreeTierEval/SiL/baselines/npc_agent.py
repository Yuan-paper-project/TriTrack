#!/usr/bin/env python
"""CARLA's NPC autopilot, with the route planner resolution the leaderboard uses.

Identical to ``leaderboard/autoagents/npc_agent.py`` except for one line: the
``BasicAgent`` is built with ``sampling_resolution=1.0`` instead of its 2.0 m
default.

Why: ``GlobalRoutePlanner`` samples each road into graph nodes every
``sampling_resolution`` metres, and a connecting road shorter than that sampling
step can end up with no edge at all.  This digital twin has several such roads
(junction 56's connecting roads are 4-25 m and the graph loses road 44 at >=1.5
m), so at 2.0 m the planner raises ``NetworkXNoPath: Node 2 not reachable from
58`` and the agent crashes on its first ``run_step``.  The leaderboard itself
interpolates the reference route at 1.0 m (``route_manipulation.py:146``), which
is why the routes validate but the stock npc agent still dies on them.

Kept here rather than as a patch to the vendored Bench2Drive copy, which stays
unmodified on purpose.  The directory is ``baselines/``, not ``agents/``, because
TriTrack's root is first on PYTHONPATH and an ``agents`` package here would race
CARLA's own ``agents`` package.

    ./run_eval.sh --agent baselines/npc_agent.py --routes routes/cs3_routes.xml
"""

from __future__ import print_function

import carla
from agents.navigation.basic_agent import BasicAgent
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

from leaderboard.autoagents.autonomous_agent import AutonomousAgent, Track

#: Metres between graph nodes.  Must be <= the shortest connecting road in the
#: map, and matches the leaderboard's own route interpolation.
SAMPLING_RESOLUTION = 1.0


def get_entry_point():
    return 'NpcAgent'


class NpcAgent(AutonomousAgent):

    """NPC autonomous agent to control the ego vehicle."""

    _agent = None
    _route_assigned = False

    def setup(self, path_to_conf_file):
        self.track = Track.SENSORS
        self._agent = None

    def sensors(self):
        return [
            {'type': 'sensor.camera.rgb', 'x': 0.7, 'y': -0.4, 'z': 1.60,
             'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
             'width': 300, 'height': 200, 'fov': 100, 'id': 'Left'},
        ]

    def run_step(self, input_data, timestamp):
        if not self._agent:

            hero_actor = None
            for actor in CarlaDataProvider.get_world().get_actors():
                if 'role_name' in actor.attributes and actor.attributes['role_name'] == 'hero':
                    hero_actor = actor
                    break

            if not hero_actor:
                return carla.VehicleControl()

            self._agent = BasicAgent(
                hero_actor, 30,
                opt_dict={'sampling_resolution': SAMPLING_RESOLUTION})

            plan = []
            prev_wp = None
            for transform, _ in self._global_plan_world_coord:
                wp = CarlaDataProvider.get_map().get_waypoint(transform.location)
                if prev_wp:
                    plan.extend(self._agent.trace_route(prev_wp, wp))
                prev_wp = wp

            self._agent.set_global_plan(plan)

            return carla.VehicleControl()

        return self._agent.run_step()
