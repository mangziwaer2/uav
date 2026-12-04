"""Single fixed-altitude mission, public geometry, GP and hard constraints."""
from dataclasses import replace
import numpy as np
from .config import AircraftConfig,MapConfig,BeliefConfig
from .environment import Geometry
from .gp import FixedPriorPosterior
from .path_metrics import path_length
NOMINAL=[[10.,50.],[16.,57.],[26.,57.],[46.,60.],[64.,60.],[110.,50.]]
def settings():
    building=dict(id="B1",footprint_m=[[48,42],[62,42],[62,58],[48,58]],height_m=40)
    near=dict(id="B0",footprint_m=[[18,45],[24,45],[24,55],[18,55]],height_m=40)
    layout=MapConfig(columns=31,rows=26,resolution_m=4,start_m=(10,50),goal_m=(110,50),obstacles_m=(),buildings=(building,near),geometry_mode="fixed_altitude")
    aircraft=replace(AircraftConfig(),speed_mps=5,clearance_m=1)
    belief=replace(BeliefConfig(),gp_length_scale_m=18)
    return layout,aircraft,belief
def geometry():
    layout, aircraft, _ = settings()
    return Geometry(layout, aircraft.clearance_m, aircraft.altitude_m, aircraft.vertical_clearance_m)


def fit(history, now):
    return FixedPriorPosterior(history, geometry(), now, settings()[2], exact_segment=True)


def legal(route, position, now, flown):
    duration = path_length(route) / 5
    aircraft = settings()[1]
    return (len(route) >= 2 and np.allclose(route[0], position, atol=1e-8, rtol=0)
        and tuple(route[-1]) == (110, 50) and flown + 5 * duration <= 125 + 1e-8 and now + duration <= 90
        and aircraft.initial_energy_wh - (now + duration) * aircraft.flight_power_w / 3600 >= aircraft.reserve_energy_wh
        and all(geometry().edge_free(first, second) for first, second in zip(route, route[1:])))


def menu_routes(position, incumbent):
    routes = [incumbent, [position, [110., 50.]]]
    for height in (22., 28., 34., 38., 62., 66., 72., 78.):
        gates = [[east, height] for east in (45., 65.) if east > position[0] + 1e-8]
        routes.append([position, *gates, [110., 50.]])
    return list({tuple(map(tuple, route)): route for route in routes}.values())
