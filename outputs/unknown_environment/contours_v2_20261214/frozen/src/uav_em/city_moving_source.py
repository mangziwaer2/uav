"""One predetermined constant-velocity Gaussian added to an unchanged base field.

This wrapper adds synthetic dimensionless planning risk.  It does not alter the
base city's occupancy, original components, temporal schedules or fixed scale.
The new source is present at t=0, so the *total* initial field is intentionally
not claimed equivalent to the author's original static field.  Its trajectory
is supplied before flight and has no UAV-position, activation, reflection or
boundary-following input.
"""
from copy import deepcopy
import math

import numpy as np


def _finite(value, label, *, positive=False):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label} must be a finite real number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite real number") from exc
    if not math.isfinite(result) or (positive and result <= 0):
        raise ValueError(f"{label} must be finite" + (" and positive" if positive else ""))
    return result


def _vector(value, label):
    if np.iscomplexobj(value):
        raise ValueError(f"{label} must contain three finite real values")
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(f"{label} must contain three finite real values")
    return vector.copy()


class MovingSourceRisk:
    """Preserve ``base_world`` and add a Gaussian along a fixed straight line.

    ``source`` contains ``center0``, ``velocity_voxels_s``, ``radius_voxels``,
    ``intensity`` and optional ``t_start=0``.  ``intensity`` is in the base raw
    field's units: a desired isolated normalized peak of 1.1 uses
    ``intensity=1.1*base_world.scale``.  The supplied source may retain extra
    caller provenance fields, such as a predeclared crossing point.

    The source center is c(t)=center0+velocity*t for every queried time.  Centers
    may leave the domain; their Gaussian tails remain in the field.  Radius and
    amplitude stay constant.  Only the final sum is divided by the original
    base scale and clipped.  The base object is never modified.

    ``components`` and ``schedules`` are descriptive copies for export/replay;
    the appended component records the source's initial center, and its paired
    schedule explicitly identifies constant velocity rather than a sinusoid.
    ``raw`` and vectorized ``points`` always use the preserved base formulas.
    """

    def __init__(self, base_world, source):
        if not isinstance(source, dict):
            raise ValueError("source must be a dictionary")
        self.base_world = base_world
        self.shape = tuple(base_world.shape)
        self.coordinates = base_world.coordinates
        self.scale = _finite(base_world.scale, "base scale", positive=True)
        if len(base_world.components) != len(base_world.schedules):
            raise ValueError("base components and schedules must have equal length")
        if not callable(getattr(base_world, "_parameters", None)):
            raise ValueError("base world must expose its Gaussian parameter formula")
        self._center0 = _vector(source["center0"], "center0")
        self._velocity = _vector(source["velocity_voxels_s"], "velocity_voxels_s")
        self._radius = _finite(source["radius_voxels"], "radius_voxels", positive=True)
        self._intensity = _finite(source["intensity"], "intensity", positive=True)
        t_start = _finite(source.get("t_start", 0.), "t_start")
        if t_start != 0.:
            raise ValueError("t_start must be zero; this source has no activation or delayed start")
        self._center0.flags.writeable = self._velocity.flags.writeable = False
        self._source = deepcopy(source)
        self._source.update(center0=self._center0.tolist(), velocity_voxels_s=self._velocity.tolist(),
                            radius_voxels=self._radius, intensity=self._intensity, t_start=0.)
        self.base_component_count = len(base_world.components)
        self.components = deepcopy(base_world.components)
        self.components.append(dict(center=self._center0.tolist(), radius=self._radius,
                                    intensity=self._intensity, kind="added_constant_velocity_source"))
        self.schedules = deepcopy(base_world.schedules)
        self.schedules.append(dict(kind="constant_velocity", center0=self._center0.tolist(),
                                   velocity_voxels_s=self._velocity.tolist(), t_start=0.,
                                   radius_constant=True, amplitude_constant=True,
                                   centers_clipped_to_domain=False, activation_enabled=False,
                                   boundary_reflection=False, uav_dependent=False))

    @property
    def source(self):
        """Return export metadata without exposing mutable trajectory inputs."""
        return deepcopy(self._source)

    def _source_parameters(self, times):
        times = np.asarray(times, dtype=np.float64)
        return self._center0 + times[..., None] * self._velocity, self._radius, self._intensity

    def parameters(self, time_s):
        """Return base parameters followed by the new source at scalar time."""
        time_s = _finite(time_s, "time_s")
        center, radius, amplitude = self._source_parameters(time_s)
        return list(self.base_world.parameters(time_s)) + [(center, radius, amplitude)]

    def raw(self, time_s):
        time_s = _finite(time_s, "time_s")
        center, radius, amplitude = self._source_parameters(time_s)
        squared = sum((axis - center[i]) ** 2 for i, axis in enumerate(self.coordinates))
        added = amplitude * np.exp(-squared / (2. * radius ** 2))
        return self.base_world.raw(time_s) + added

    def field(self, time_s):
        return np.clip(self.raw(time_s) / self.scale, 0., 1.).astype(np.float32)

    def points(self, points, time_s):
        """Evaluate (...,3) positions at scalar or per-point times, without a grid.

        The base raw sum is evaluated before clipping.  Adding to an already
        clipped/float32 base ``points`` result would lose information and could
        disagree with full-field samples at the risk-bin boundaries.
        """
        if np.iscomplexobj(points) or np.iscomplexobj(time_s):
            raise ValueError("points and times must be real")
        locations = np.asarray(points, dtype=np.float64)
        if locations.ndim == 0 or locations.shape[-1] != 3:
            raise ValueError("points must have shape (...,3)")
        if (not np.isfinite(locations).all() or np.any(locations < 0)
                or np.any(locations > np.asarray(self.shape) - 1)):
            raise ValueError("points must be finite and inside the voxel grid")
        times = np.asarray(time_s, dtype=np.float64)
        if not np.isfinite(times).all():
            raise ValueError("time_s must contain finite times")
        try:
            times = np.broadcast_to(times, locations.shape[:-1])
        except ValueError as exc:
            raise ValueError("time_s must broadcast to the point shape") from exc
        values = np.zeros(locations.shape[:-1], dtype=np.float64)
        for component, schedule in zip(self.base_world.components, self.base_world.schedules):
            center, radius, amplitude = self.base_world._parameters(component, schedule, times)
            squared = sum((locations[..., i] - center[..., i]) ** 2 for i in range(3))
            values += amplitude * np.exp(-squared / (2. * radius ** 2))
        center, radius, amplitude = self._source_parameters(times)
        squared = sum((locations[..., i] - center[..., i]) ** 2 for i in range(3))
        values += amplitude * np.exp(-squared / (2. * radius ** 2))
        return np.clip(values / self.scale, 0., 1.).astype(np.float32)

    def dynamics_metadata(self):
        base_metadata = deepcopy(self.base_world.dynamics_metadata())
        speed = float(np.linalg.norm(self._velocity))
        source_metadata = self.source
        source_metadata.update(motion="constant velocity on one predeclared straight line",
            speed_voxels_s=speed, normalized_isolated_peak=self._intensity / self.scale,
            centers_clipped_to_domain=False, boundary_reflection=False,
            activation_enabled=False, radius_constant=True, amplitude_constant=True,
            uav_dependent=False, intensity_unit="base raw risk units")
        source_bound = dict(component_index=self.base_component_count,
                            max_axis_speed_voxels_per_s=np.abs(self._velocity).tolist(),
                            max_center_speed_voxels_per_s=speed,
                            radius_range_voxels=[self._radius, self._radius],
                            amplitude_range=[self._intensity, self._intensity],
                            max_radius_rate_voxels_per_s=0., max_amplitude_rate_per_s=0.,
                            max_activation_rate_per_s=0., constant_velocity=True)
        return dict(profile="bounded_visible_v2_plus_constant_velocity_source",
                    shape=list(self.shape), scale=self.scale,
                    normalization="fixed base_world.scale, clipped [0,1] after raw summation",
                    normalization_reference="base field before new source addition",
                    per_frame_normalization=False, base_components_preserved=True,
                    base_schedules_preserved=True, base_scale_preserved=True,
                    base_component_count=self.base_component_count, added_component_count=1,
                    total_initial_field_author_equivalent=False,
                    total_t0_changed_by_added_source=True,
                    source=source_metadata, base_dynamics=base_metadata,
                    component_bounds=base_metadata.get("component_bounds", []) + [source_bound],
                    max_center_speed_voxels_per_s=max(speed, base_metadata.get("max_center_speed_voxels_per_s", 0.)),
                    time_unit="seconds", position_unit="voxels", risk_unit="dimensionless",
                    measured_or_calibrated=False, bounds_are_conservative=True)
