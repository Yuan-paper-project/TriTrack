#!/usr/bin/env python
"""TriTrack scenario template — copy, rename, edit.

    cp scenarios/_template_scenario.py scenarios/my_scenario.py

Files starting with '_' are ignored by the loader, so this template never runs
as-is. Rename the class too: the class name is what a route references via
``type="..."``.

What this template does: parks a stationary vehicle ``distance`` metres ahead of
the trigger point, on the ego's lane or an adjacent one, and holds the scenario
open until the ego has driven past it. It is the smallest scenario that still
touches every part of the API you need — parameters from XML, actor spawning,
a behaviour tree, criteria, cleanup.
"""

import carla
import py_trees

from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.scenarioatomics.atomic_behaviors import ActorDestroy, Idle
from srunner.scenariomanager.scenarioatomics.atomic_criteria import CollisionTest
from srunner.scenariomanager.scenarioatomics.atomic_trigger_conditions import DriveDistance
from srunner.scenarios.basic_scenario import BasicScenario
from srunner.tools.scenario_helper import get_waypoint_in_distance


class TemplateObstacle(BasicScenario):
    """Reference it from a route as ``type="TemplateObstacle"``."""

    #: Hard cap on how long this scenario may keep the route alive.
    timeout = 120

    def __init__(self, world, ego_vehicles, config, randomize=False,
                 debug_mode=False, criteria_enable=True, timeout=60):
        self.timeout = timeout
        self._world = world
        self._map = CarlaDataProvider.get_map()

        # --- parameters from the route XML -------------------------------- #
        # <distance value="30" />  ->  config.other_parameters['distance']['value']
        # Everything arrives as a string; cast and always provide a default so a
        # route that omits the tag still works.
        params = config.other_parameters
        self._distance = float(params.get('distance', {}).get('value', 30))
        self._direction = params.get('direction', {}).get('value', 'same')  # same|left|right
        self._blueprint = params.get('model', {}).get('value', 'vehicle.tesla.model3')
        self._end_distance = float(params.get('end_distance', {}).get('value', 40))

        # The pose where the leaderboard armed this scenario.
        self._trigger_location = config.trigger_points[0].location
        self._reference_waypoint = self._map.get_waypoint(self._trigger_location)

        super().__init__("TemplateObstacle", ego_vehicles, config, world,
                         debug_mode, criteria_enable=criteria_enable)

    # ------------------------------------------------------------------ #
    # 1. actors
    # ------------------------------------------------------------------ #
    def _initialize_actors(self, config):
        """Spawn everything the scenario needs and append it to self.other_actors."""
        waypoint, _ = get_waypoint_in_distance(self._reference_waypoint, self._distance)

        if self._direction == 'left' and waypoint.get_left_lane() is not None:
            waypoint = waypoint.get_left_lane()
        elif self._direction == 'right' and waypoint.get_right_lane() is not None:
            waypoint = waypoint.get_right_lane()

        spawn_transform = carla.Transform(
            waypoint.transform.location + carla.Location(z=0.3),
            waypoint.transform.rotation)

        actor = CarlaDataProvider.request_new_actor(self._blueprint, spawn_transform)
        if actor is None:
            # Raising here makes the leaderboard skip this scenario and carry on
            # with the route instead of killing the whole run.
            raise RuntimeError(f"Could not spawn '{self._blueprint}' at {spawn_transform}")

        actor.set_simulate_physics(True)
        actor.apply_control(carla.VehicleControl(hand_brake=True))
        self.other_actors.append(actor)

        # Tell the framework this parking slot is taken so the leaderboard's own
        # parked-vehicle filler does not drop a second car on top of ours.
        self.parking_slots.append(spawn_transform.location)

    # ------------------------------------------------------------------ #
    # 2. behaviour
    # ------------------------------------------------------------------ #
    def _create_behavior(self):
        """py_trees tree. It runs once the ego reaches the trigger point and
        must terminate on its own — the route ends when the ego finishes, but a
        scenario that never returns SUCCESS keeps its criteria armed forever."""
        root = py_trees.composites.Sequence("TemplateObstacle")

        # Hold the obstacle in place until the ego has driven past it.
        parallel = py_trees.composites.Parallel(
            "WaitForEgoToPass",
            policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE)
        parallel.add_child(Idle())
        parallel.add_child(DriveDistance(self.ego_vehicles[0],
                                         self._distance + self._end_distance))
        root.add_child(parallel)

        # Clean up so the obstacle does not linger for the rest of the route.
        for actor in self.other_actors:
            root.add_child(ActorDestroy(actor))
        return root

    # ------------------------------------------------------------------ #
    # 3. criteria
    # ------------------------------------------------------------------ #
    def _create_test_criteria(self):
        """Extra criteria on top of the route-level ones.

        In route mode the leaderboard already applies collision, red-light,
        stop-sign, off-road, route-deviation and blocked criteria to the whole
        route, so most scenarios return []. Add one only when you want a
        scenario-specific check.
        """
        if self.route_mode:
            return []
        return [CollisionTest(self.ego_vehicles[0])]

    def __del__(self):
        self.remove_all_actors()
