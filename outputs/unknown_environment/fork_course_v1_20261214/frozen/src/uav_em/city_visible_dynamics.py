"""A stronger profile for the existing three bounded sinusoidal changes.

The pinned author city, endpoints and initial Gaussian components are retained.
``bounded_visible_v2`` only changes the existing schedule: displacement x1.5,
periods 600--900 s mapped to 300--480 s, amplitude fraction .30 and radius
fraction .15.  Directions and the selected moving components are unchanged.
No background, activation envelope, source, obstacle or new mechanism is added.
This remains synthetic dimensionless planning risk, not calibrated propagation.
"""
from copy import deepcopy
import math

import numpy as np

from .city_paper_dynamics import PaperDynamicRisk, make_paper_scene
from .city_risk_dynamics import SlowRisk
from .voxel_city import author_modules


PROFILE = "bounded_visible_v2"
DISPLACEMENT_MULTIPLIER = 1.5
MAX_HORIZONTAL_DISPLACEMENT = 3.
AMPLITUDE_FRACTION = .30
RADIUS_FRACTION = .15
MIN_PERIOD_S = 300.
MAX_PERIOD_S = 480.


def visible_schedules(schedules):
    """Deterministically transform the already sampled paper-v1 schedule."""
    transformed = deepcopy(list(schedules))
    for schedule in transformed:
        displacement = np.asarray(schedule["displacement"], dtype=float)
        if (displacement.shape != (3,) or not np.isfinite(displacement).all()
                or displacement[2] != 0 or np.any(np.abs(displacement[:2]) > 2.)):
            raise ValueError("source displacement must satisfy the original horizontal 2-voxel cap")
        schedule["displacement"] = (DISPLACEMENT_MULTIPLIER * displacement).tolist()
        for key in ("motion_period_s", "amplitude_period_s", "radius_period_s"):
            original = float(schedule[key])
            if not math.isfinite(original) or not 600. <= original <= 900.:
                raise ValueError("source periods must lie in [600, 900] seconds")
            schedule[key] = MIN_PERIOD_S + (original - 600.) * (MAX_PERIOD_S - MIN_PERIOD_S) / 300.
        schedule["amplitude_fraction"] = AMPLITUDE_FRACTION
        schedule["radius_fraction"] = RADIUS_FRACTION
        if schedule.get("activation_fraction") != 0:
            raise ValueError("source activation must remain disabled")
    return transformed


class VisibleDynamicRisk(PaperDynamicRisk):
    """The same signed/no-center-clipping formula with separate v2 caps.

    Initialization deliberately calls SlowRisk after validating v2 bounds;
    PaperDynamicRisk and its stricter v1 constructor remain unchanged.
    Inherited point and full-field queries share fixed initial normalization.
    """

    profile = PROFILE

    def __init__(self, shape, components, schedules, scale=None):
        schedules = deepcopy(list(schedules))
        for schedule in schedules:
            for key in ("amplitude_direction", "radius_direction"):
                direction = schedule.get(key)
                if isinstance(direction, (bool, np.bool_)) or direction not in (-1, 1):
                    raise ValueError(f"{key} must be either -1 or +1")
            if schedule.get("activation_fraction") != 0:
                raise ValueError("activation_fraction must remain zero")
            displacement = np.asarray(schedule["displacement"], dtype=float)
            if (displacement.shape != (3,) or not np.isfinite(displacement).all()
                    or displacement[2] != 0 or np.any(np.abs(displacement[:2]) > MAX_HORIZONTAL_DISPLACEMENT)):
                raise ValueError("displacement must be horizontal with each axis magnitude at most 3 voxels")
            for key in ("motion_period_s", "amplitude_period_s", "radius_period_s"):
                value = float(schedule[key])
                if not math.isfinite(value) or not MIN_PERIOD_S <= value <= MAX_PERIOD_S:
                    raise ValueError(f"{key} must lie in [300, 480] seconds")
            for key, cap in (("amplitude_fraction", AMPLITUDE_FRACTION), ("radius_fraction", RADIUS_FRACTION)):
                value = float(schedule[key])
                if not math.isfinite(value) or not 0 <= value <= cap:
                    raise ValueError(f"{key} must lie in [0, {cap}]")
        SlowRisk.__init__(self, shape, components, schedules, scale=scale)

    def dynamics_metadata(self):
        metadata = PaperDynamicRisk.dynamics_metadata(self)
        metadata.update(profile=PROFILE, temporal_mechanisms=["horizontal center sinusoid",
                        "signed amplitude sinusoid", "signed radius sinusoid"],
                        displacement_cap_per_axis_voxels=MAX_HORIZONTAL_DISPLACEMENT,
                        amplitude_fraction_cap=AMPLITUDE_FRACTION, radius_fraction_cap=RADIUS_FRACTION,
                        period_range_s=[MIN_PERIOD_S, MAX_PERIOD_S],
                        initial_radius_multiplier=1., added_mechanisms=False)
        return metadata


def make_visible_scene(city_seed, risk_seed, schedule_seed, shape=(96, 96, 24)):
    """Reuse one unchanged paper scene, then apply the deterministic v2 profile.

    The existing geometry feasibility result is returned unchanged, including
    failure.  No draws, route-quality selection, resampling or retries are added.
    """
    shape = tuple(shape)
    occupancy, start, goal, original, geometry, original_metadata = make_paper_scene(
        city_seed=city_seed, risk_seed=risk_seed, schedule_seed=schedule_seed, shape=shape)
    schedules = visible_schedules(original.schedules)
    world = VisibleDynamicRisk(shape, original.components, schedules, scale=original.scale)
    reference = author_modules()["data.interference_generator"].generate_interference_field(
        shape, np.random.default_rng(risk_seed), start=start, goal=goal, scenario="dense", split="test")
    discrepancy = float(np.max(np.abs(reference - world.field(0.))))
    if discrepancy > 1e-6:
        raise AssertionError(f"visible profile t=0 author field discrepancy: {discrepancy}; scene not resampled")
    metadata = deepcopy(original_metadata)
    metadata.update(profile=PROFILE, source_profile="paper_bounded_dynamics_v1",
                    source="unchanged pinned author dense/test city and initial Gaussian components; stronger existing sinusoidal schedule only",
                    radius_multiplier=1., initial_components_modified=False,
                    author_t0_risk_equivalent=True, t0_author_max_error=discrepancy,
                    base_paper_t0_author_max_error=original_metadata.get("t0_author_max_error"),
                    background_risk_added=False, obstacles_modified=False, source_locations_resampled=False,
                    activation_enabled=False, added_temporal_mechanisms=False,
                    profile_transform=dict(displacement_multiplier=DISPLACEMENT_MULTIPLIER,
                        source_period_range_s=[600., 900.], period_range_s=[MIN_PERIOD_S, MAX_PERIOD_S],
                        period_mapping="300 + (old_period - 600) * 180 / 300",
                        amplitude_fraction=AMPLITUDE_FRACTION, radius_fraction=RADIUS_FRACTION,
                        directions_preserved=True, moving_component_selection_preserved=True),
                    temporal_extension="existing center sinusoid <=3 voxels per horizontal axis, signed amplitude +/-30%, signed radius +/-15%; periods 300-480 s",
                    moving_component_indices=[i for i, settings in enumerate(schedules) if any(settings["displacement"])],
                    activating_component_indices=[], schedule_selected_without_route_feedback=True,
                    route_based_scene_selection=False, dynamics=world.dynamics_metadata())
    return occupancy, start, goal, world, geometry, metadata
