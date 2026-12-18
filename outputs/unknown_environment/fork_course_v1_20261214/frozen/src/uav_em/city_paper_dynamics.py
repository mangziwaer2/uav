"""Small temporal perturbations of the unchanged author Gaussian risk scene.

The base centers, intensities, radii, city and sampled endpoints are retained.
Only the public deterministic time schedule is new. Risk remains the author's
dimensionless synthetic planning layer, not measured power, SINR or outage.
"""
from copy import deepcopy
import math

import numpy as np

from .city_risk_dynamics import SlowRisk
from .voxel_city import author_modules, make_scene


AMPLITUDE_FRACTION = .2
RADIUS_FRACTION = .1
MAX_HORIZONTAL_DISPLACEMENT = 2.
MIN_PERIOD_S = 600.
MAX_PERIOD_S = 900.


class PaperDynamicRisk(SlowRisk):
    """Unchanged base Gaussian components with slow signed sinusoidal changes.

    Every temporal phase starts at zero. ``amplitude_direction`` and
    ``radius_direction`` are each +1 or -1 and do not alter the t=0 parameters.
    Activation is disabled. Normalization uses one fixed initial peak.

    A Gaussian center is allowed outside the observation domain, as in the
    author's barrier formula. Clipping its center would change the original
    field, including at t=0 for an initially outside center. Point queries are
    still restricted to locations inside the fixed voxel grid.
    """

    def __init__(self, shape, components, schedules, scale=None):
        schedules = deepcopy(list(schedules))
        for settings in schedules:
            for key in ('amplitude_direction', 'radius_direction'):
                value = settings.get(key)
                if isinstance(value, (bool, np.bool_)) or value not in (-1, 1):
                    raise ValueError(f'{key} must be either -1 or +1')
            if settings.get('activation_fraction') != 0:
                raise ValueError('activation_fraction must be zero for the paper-preserving extension')
            displacement = np.asarray(settings['displacement'], dtype=float)
            if (displacement.shape != (3,) or not np.isfinite(displacement).all()
                    or displacement[2] != 0 or np.any(np.abs(displacement[:2]) > MAX_HORIZONTAL_DISPLACEMENT)):
                raise ValueError('displacement must be horizontal with each axis magnitude at most 2 voxels')
            for key in ('motion_period_s', 'amplitude_period_s', 'radius_period_s'):
                value = float(settings[key])
                if not math.isfinite(value) or not MIN_PERIOD_S <= value <= MAX_PERIOD_S:
                    raise ValueError(f'{key} must lie in [600, 900] seconds')
            for key, limit in (('amplitude_fraction', AMPLITUDE_FRACTION),
                               ('radius_fraction', RADIUS_FRACTION)):
                value = float(settings[key])
                if not math.isfinite(value) or not 0 <= value <= limit:
                    raise ValueError(f'{key} must lie in [0, {limit}]')
        super().__init__(shape, components, schedules, scale=scale)

    def _parameters(self, component, schedule, time_s):
        times = np.asarray(time_s, dtype=np.float64)
        center = (np.asarray(component['center'])
                  + np.sin(2. * np.pi * times / schedule['motion_period_s'])[..., None]
                  * np.asarray(schedule['displacement']))
        radius = component['radius'] * (1. + schedule['radius_direction']
                 * schedule['radius_fraction']
                 * np.sin(2. * np.pi * times / schedule['radius_period_s']))
        amplitude = component['intensity'] * (1. + schedule['amplitude_direction']
                    * schedule['amplitude_fraction']
                    * np.sin(2. * np.pi * times / schedule['amplitude_period_s']))
        return center, radius, amplitude

    def dynamics_metadata(self):
        metadata = super().dynamics_metadata()
        metadata.update(activation_enabled=False, phase_at_t0=0.,
                        amplitude_direction='per-component signed sinusoid',
                        radius_direction='per-component signed sinusoid',
                        centers_clipped_to_domain=False,
                        initial_components_modified=False,
                        measured_or_calibrated=False)
        for component, settings, bounds in zip(self.components, self.schedules,
                                                metadata['component_bounds']):
            bounds['amplitude_range'] = [component['intensity'] * (1. - settings['amplitude_fraction']),
                                         component['intensity'] * (1. + settings['amplitude_fraction'])]
            bounds['amplitude_direction'] = int(settings['amplitude_direction'])
            bounds['radius_direction'] = int(settings['radius_direction'])
        return metadata


def make_paper_scene(city_seed, risk_seed, schedule_seed, shape=(96, 96, 24)):
    """Use the author's original scene once, then add a route-independent schedule.

    No new source draws, radius multiplier, background risk, obstacle changes,
    endpoint changes or route-based scene selection are performed. A failed
    geometric feasibility result is returned unchanged rather than resampled.
    """
    shape = tuple(shape)
    occupancy, start, goal, original, geometric, original_error = make_scene(
        shape=shape, city_seed=city_seed, risk_seed=risk_seed, schedule_seed=schedule_seed)
    rng = np.random.default_rng(schedule_seed)
    schedules = []
    for index in range(len(original.components)):
        displacement = [float(rng.uniform(-2., 2.)), float(rng.uniform(-2., 2.)), 0.]
        if (index + 1) % 3:
            displacement = [0., 0., 0.]
        direction = 1 if index % 2 == 0 else -1
        schedules.append(dict(displacement=displacement,
                              motion_period_s=float(rng.uniform(MIN_PERIOD_S, MAX_PERIOD_S)),
                              amplitude_fraction=AMPLITUDE_FRACTION,
                              amplitude_period_s=float(rng.uniform(MIN_PERIOD_S, MAX_PERIOD_S)),
                              amplitude_direction=direction,
                              radius_fraction=RADIUS_FRACTION,
                              radius_period_s=float(rng.uniform(MIN_PERIOD_S, MAX_PERIOD_S)),
                              radius_direction=direction,
                              activation_fraction=0., activation_mid_s=0., activation_width_s=1.))
    world = PaperDynamicRisk(shape, original.components, schedules, scale=original.scale)
    reference = author_modules()['data.interference_generator'].generate_interference_field(
        shape, np.random.default_rng(risk_seed), start=start, goal=goal,
        scenario='dense', split='test')
    discrepancy = float(np.max(np.abs(reference - world.field(0.))))
    if discrepancy > 1e-6:
        raise AssertionError(f't=0 author field discrepancy: {discrepancy}; scene not resampled')
    metadata = dict(
        source='pinned author dense/test geometry, endpoints and unchanged Gaussian components; temporal extension only',
        city_seed=int(city_seed), risk_seed=int(risk_seed), schedule_seed=int(schedule_seed),
        shape=list(shape), density=2., radius_multiplier=1.,
        initial_components_modified=False, author_t0_risk_equivalent=True,
        t0_author_max_error=discrepancy, original_make_scene_t0_max_error=float(original_error),
        background_risk_added=False, obstacles_modified=False, source_locations_resampled=False,
        scenario_is_synthetic=True, measured_or_calibrated=False,
        temporal_extension='signed amplitude +/-20%, radius +/-10%, selected horizontal centers <=2 voxels per axis; periods 600-900 s',
        moving_component_indices=[i for i, s in enumerate(schedules) if any(s['displacement'])],
        activating_component_indices=[], known_global_schedule=True,
        schedule_selected_without_route_feedback=True, route_based_scene_selection=False,
        dynamics=world.dynamics_metadata())
    return occupancy, start, goal, world, geometric, metadata
