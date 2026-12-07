#!/usr/bin/env python
"""TriTrack scenarios: motorcycles as vulnerable road users.

Bench2Drive's stock route scenarios never produce a motorised two-wheeler. The
adversaries are pedestrians (``walker.*``) and pedal bicycles
(``vehicle.bh.crossbike``, ``vehicle.diamondback.century``,
``vehicle.gazelle.omafiets``), and background traffic is filtered to
``{'base_type': 'car'}`` in ``srunner/scenarios/background_activity.py``, which
excludes both ``motorcycle`` and ``bicycle`` base types. So without this file a
route set has no motorcycles in it at all.

``MotorcycleAtSideLane`` reuses ``HazardAtSideLane`` unchanged — two two-wheelers
riding near the right edge of the ego's lane, which the ego must overtake with
clearance — and only swaps the adversary blueprints and their speed. Reusing the
parent's geometry means the placement rules in ``tools/place_scenarios.py`` are
identical to ``HazardAtSideLane``'s, and the behaviour tree is code that already
runs on this map.

``MotorcycleAtSideLaneTwoWays`` is the same encounter on a road where the
overtake has to borrow the oncoming lane.

Blueprints are resolved from the live blueprint library by ``base_type`` rather
than hard-coded, so this keeps working across CARLA builds that rename or add
motorcycle assets.

Route XML:

    <scenario name="MotorcycleAtSideLane_1" type="MotorcycleAtSideLane">
       <distance value="100" />
       <bicycle_speed value="30" />          <!-- parent's parameter name -->
       <bicycle_drive_distance value="50" />
    </scenario>
"""

from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenarios.route_obstacles import (HazardAtSideLane,
                                               HazardAtSideLaneTwoWays,
                                               get_value_parameter)

#: Used only if the blueprint library exposes no ``base_type`` motorcycle. This
#: id is the one CARLA's own ``CarlaDataProvider`` hard-codes for 'motorbike'.
FALLBACK_MOTORCYCLE_BPS = ["vehicle.kawasaki.ninja"]

#: A motorcycle keeps up with traffic in a way a pedal bicycle does not, so the
#: parent's 10 km/h default would make it behave like a slow obstacle. Overridden
#: by a <bicycle_speed> element in the route XML.
DEFAULT_MOTORCYCLE_SPEED = 25.0


def motorcycle_blueprints():
    """Every ``base_type == 'motorcycle'`` blueprint the running server has."""
    library = CarlaDataProvider.get_world().get_blueprint_library()
    ids = []
    for bp in library.filter("vehicle.*"):
        if not bp.has_attribute("base_type"):
            continue
        if bp.get_attribute("base_type").as_str() == "motorcycle":
            ids.append(bp.id)
    return sorted(ids) or list(FALLBACK_MOTORCYCLE_BPS)


class _MotorcycleMixin(object):
    """Swap the parent's pedal-bicycle adversaries for motorcycles.

    Both values are set inside ``_initialize_actors`` rather than ``__init__``:
    ``BasicScenario.__init__`` calls ``_initialize_actors`` (which spawns from
    ``_bicycle_bps``) and only then ``_create_behavior`` (which reads
    ``_bicycle_speed``), so assigning here lands before either is used, without
    duplicating the parent's constructor.
    """

    def _initialize_actors(self, config):
        self._bicycle_bps = motorcycle_blueprints()
        self._bicycle_speed = get_value_parameter(
            config, "bicycle_speed", float, DEFAULT_MOTORCYCLE_SPEED)
        super(_MotorcycleMixin, self)._initialize_actors(config)


class MotorcycleAtSideLane(_MotorcycleMixin, HazardAtSideLane):
    """Motorcycles riding at the edge of the ego's lane; overtake with clearance."""


class MotorcycleAtSideLaneTwoWays(_MotorcycleMixin, HazardAtSideLaneTwoWays):
    """Same, where the overtake has to borrow the oncoming lane."""
