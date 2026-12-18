"""Slow, mixed dynamics for the paper-derived urban planning-risk scene.

The city geometry is reused from the pinned author generator.  Wider Gaussian
hotspots, changing radii, slow amplitudes, and gradual activation are explicit
scenario modifications; the initial risk is not claimed to equal the paper's.
Risk is dimensionless and is not a calibrated transmitter-power/SINR model.
"""
from copy import deepcopy
import math
from numbers import Integral

import numpy as np
from scipy.special import expit

from .voxel_city import author_modules, risk_components


RADIUS_MULTIPLIER = 3.5


def _finite_scalar(value, label, *, positive=False):
    value = float(value)
    if not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"{label} must be finite" + (" and positive" if positive else ""))
    return value


def _fraction(value, label, *, allow_one=False):
    value = _finite_scalar(value, label)
    if value < 0 or value > 1 or (value == 1 and not allow_one):
        raise ValueError(f"{label} must lie in [0,1" + ("]" if allow_one else ")"))
    return value


class SlowRisk:
    """Known deterministic risk with fixed initial-peak normalization.

    Centers, sinusoidal amplitude, and radius equal their initial parameters at
    t=0.  Gradual activation additionally multiplies amplitude by
    ``1-f + f*sigmoid((t-mid)/width)``.  Every field and point query uses the
    same fixed ``scale``, never a fresh frame maximum.
    """

    def __init__(self, shape, components, schedules, scale=None):
        self.shape = tuple(shape)
        if len(self.shape) != 3 or any(isinstance(n, (bool, np.bool_)) or
                                        not isinstance(n, Integral) or n <= 0 for n in self.shape):
            raise ValueError("shape must contain three positive integers")
        self.shape = tuple(int(n) for n in self.shape)
        self.components = deepcopy(list(components))
        self.schedules = deepcopy(list(schedules))
        if not self.components or len(self.components) != len(self.schedules):
            raise ValueError("components and schedules must have the same nonzero length")
        for component, schedule in zip(self.components, self.schedules):
            center = np.asarray(component["center"], dtype=float)
            displacement = np.asarray(schedule["displacement"], dtype=float)
            if center.shape != (3,) or not np.isfinite(center).all():
                raise ValueError("component center must contain three finite coordinates")
            if displacement.shape != (3,) or not np.isfinite(displacement).all():
                raise ValueError("displacement must contain three finite coordinates")
            component["center"] = center.tolist()
            component["radius"] = _finite_scalar(component["radius"], "radius", positive=True)
            component["intensity"] = _finite_scalar(component["intensity"], "intensity", positive=True)
            schedule["displacement"] = displacement.tolist()
            for name in ("motion_period_s", "amplitude_period_s", "radius_period_s", "activation_width_s"):
                schedule[name] = _finite_scalar(schedule[name], name, positive=True)
            for name in ("amplitude_fraction", "radius_fraction"):
                schedule[name] = _fraction(schedule[name], name)
            schedule["activation_fraction"] = _fraction(schedule["activation_fraction"],
                                                        "activation_fraction", allow_one=True)
            schedule["activation_mid_s"] = _finite_scalar(schedule["activation_mid_s"], "activation_mid_s")
        self.coordinates = np.indices(self.shape, dtype=np.float64)
        self.scale = (float(self.raw(0.0).max()) if scale is None else
                      _finite_scalar(scale, "scale", positive=True))
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("initial risk peak must be finite and positive")

    def _parameters(self, component, schedule, time_s):
        time_s = np.asarray(time_s, dtype=np.float64)
        phase = np.sin(2.0 * np.pi * time_s / schedule["motion_period_s"])
        center = np.asarray(component["center"]) + phase[..., None] * np.asarray(schedule["displacement"])
        center = np.clip(center, 0.0, np.asarray(self.shape) - 1.0)
        radius = component["radius"] * (1.0 + schedule["radius_fraction"] *
                                          np.sin(2.0 * np.pi * time_s / schedule["radius_period_s"]))
        activation = 1.0 - schedule["activation_fraction"] + schedule["activation_fraction"] * expit(
            (time_s - schedule["activation_mid_s"]) / schedule["activation_width_s"])
        amplitude = component["intensity"] * (1.0 + schedule["amplitude_fraction"] *
                                                np.sin(2.0 * np.pi * time_s / schedule["amplitude_period_s"])) * activation
        return center, radius, amplitude

    def parameters(self, time_s):
        """Return scalar-time ``(center, radius, amplitude)`` tuples for replay."""
        time_s = _finite_scalar(time_s, "time_s")
        return [(center, float(radius), float(amplitude))
                for center, radius, amplitude in
                (self._parameters(component, schedule, time_s)
                 for component, schedule in zip(self.components, self.schedules))]

    def raw(self, time_s):
        field = np.zeros(self.shape, dtype=np.float64)
        for center, radius, amplitude in self.parameters(time_s):
            squared = sum((axis - center[i]) ** 2 for i, axis in enumerate(self.coordinates))
            field += amplitude * np.exp(-squared / (2.0 * radius ** 2))
        return field

    def field(self, time_s):
        return np.clip(self.raw(time_s) / self.scale, 0.0, 1.0).astype(np.float32)

    def points(self, points, time_s):
        """Evaluate (...,3) points at scalar or per-point broadcastable times.

        This evaluates only the requested positions, without constructing any
        full risk volume.  Continuous positions inside the voxel grid are also
        accepted; integer positions agree with corresponding ``field`` samples.
        """
        locations = np.asarray(points, dtype=np.float64)
        if locations.ndim == 0 or locations.shape[-1] != 3:
            raise ValueError("points must have shape (...,3)")
        if not np.isfinite(locations).all() or np.any(locations < 0) or np.any(locations > np.asarray(self.shape) - 1):
            raise ValueError("points must be finite and inside the voxel grid")
        times = np.asarray(time_s, dtype=np.float64)
        if not np.isfinite(times).all():
            raise ValueError("time_s must contain finite times")
        try:
            times = np.broadcast_to(times, locations.shape[:-1])
        except ValueError as exc:
            raise ValueError("time_s must broadcast to the point shape") from exc
        values = np.zeros(locations.shape[:-1], dtype=np.float64)
        for component, schedule in zip(self.components, self.schedules):
            center, radius, amplitude = self._parameters(component, schedule, times)
            # Keep the same three-term arithmetic order as raw(), including
            # before float32 rounding at the downstream risk-band thresholds.
            squared = sum((locations[..., i] - center[..., i]) ** 2 for i in range(3))
            values += amplitude * np.exp(-squared / (2.0 * radius ** 2))
        return np.clip(values / self.scale, 0.0, 1.0).astype(np.float32)

    def dynamics_metadata(self):
        """Conservative derivative bounds, before clipping/normalization."""
        bounds = []
        for index, (component, schedule) in enumerate(zip(self.components, self.schedules)):
            axis_speed = 2.0 * np.pi * np.abs(schedule["displacement"]) / schedule["motion_period_s"]
            activation_rate = schedule["activation_fraction"] / (4.0 * schedule["activation_width_s"])
            sine_rate = schedule["amplitude_fraction"] * 2.0 * np.pi / schedule["amplitude_period_s"]
            bounds.append(dict(
                component_index=index,
                max_axis_speed_voxels_per_s=axis_speed.tolist(),
                max_center_speed_voxels_per_s=float(np.linalg.norm(axis_speed)),
                radius_range_voxels=[component["radius"] * (1.0 - schedule["radius_fraction"]),
                                     component["radius"] * (1.0 + schedule["radius_fraction"])],
                max_radius_rate_voxels_per_s=component["radius"] * schedule["radius_fraction"] *
                                              2.0 * np.pi / schedule["radius_period_s"],
                max_activation_rate_per_s=activation_rate,
                max_amplitude_rate_per_s=component["intensity"] *
                    (sine_rate + (1.0 + schedule["amplitude_fraction"]) * activation_rate)))
        return dict(normalization="fixed t=0 raw peak, clipped [0,1]", scale=self.scale,
                    time_unit="seconds", position_unit="voxels", risk_unit="dimensionless",
                    bounds_are_conservative=True, component_bounds=bounds,
                    max_center_speed_voxels_per_s=max(row["max_center_speed_voxels_per_s"] for row in bounds))


def make_slow_scene(city_seed, risk_seed, schedule_seed, shape=(96, 96, 24)):
    """Create one seeded scene without selecting schedules based on its route.

    Author dense/test geometry and endpoint sampling are retained.  Base risk
    radii are multiplied by 3.5 in all three axes.  Every third component moves
    horizontally; every fourth gradually activates.  All components also vary
    smoothly in amplitude and radius.  No route-quality retry is performed.
    """
    shape = tuple(shape)
    modules = author_modules()
    generator = modules["data.grid_generator"]
    city_rng = np.random.default_rng(city_seed)
    occupancy = generator._generate_dense(shape, city_rng, "test", density_scale=2.0)
    pair = generator._force_long_distance_pair(occupancy, city_rng)
    start, goal = pair if pair is not None else generator._sample_free_voxels(occupancy, city_rng)
    geometric = modules["planners.astar_3d"].astar_3d(
        occupancy, np.zeros(shape, dtype=np.float32), start, goal, beta=0.0, connectivity=6)
    components = risk_components(shape, np.random.default_rng(risk_seed), start, goal)
    for component in components:
        component["author_radius"] = float(component["radius"])
        component["radius"] *= RADIUS_MULTIPLIER
    schedule_rng = np.random.default_rng(schedule_seed)
    schedules = []
    for index in range(len(components)):
        displacement = [float(schedule_rng.uniform(-8.0, 8.0)), float(schedule_rng.uniform(-8.0, 8.0)), 0.0]
        if (index + 1) % 3:
            displacement = [0.0, 0.0, 0.0]
        schedules.append(dict(
            displacement=displacement,
            motion_period_s=float(schedule_rng.uniform(600.0, 900.0)),
            amplitude_fraction=float(schedule_rng.uniform(0.35, 0.65)),
            amplitude_period_s=float(schedule_rng.uniform(360.0, 720.0)),
            radius_fraction=float(schedule_rng.uniform(0.15, 0.30)),
            radius_period_s=float(schedule_rng.uniform(480.0, 900.0)),
            activation_fraction=0.4 if (index + 1) % 4 == 0 else 0.0,
            activation_mid_s=90.0, activation_width_s=35.0))
    world = SlowRisk(shape, components, schedules)
    metadata = dict(
        source="pinned author dense/test city and Gaussian parameter draws; modified risk dynamics",
        city_seed=int(city_seed), risk_seed=int(risk_seed), schedule_seed=int(schedule_seed),
        shape=list(shape), density=2.0, radius_multiplier=RADIUS_MULTIPLIER,
        author_t0_risk_equivalent=False,
        radius_modification="isotropic base radius multiplied by 3.5 before temporal variation",
        moving_component_indices=[i for i, row in enumerate(schedules) if any(row["displacement"])],
        activating_component_indices=[i for i, row in enumerate(schedules) if row["activation_fraction"]],
        schedule_selected_without_route_feedback=True, known_global_schedule=True,
        dynamics=world.dynamics_metadata())
    return occupancy, start, goal, world, geometric, metadata
