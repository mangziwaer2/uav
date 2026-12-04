"""Causal local constant-mean space-time GP; support is not a sensor or safety guarantee."""
import math
import numpy as np

def space_time_kernel(first_xy, first_t, second_xy, second_t, settings):
    """Matérn-3/2空间核乘指数时间核，协方差单位dB²。"""
    distance = np.linalg.norm(np.asarray(first_xy)[:, None, :] - np.asarray(second_xy)[None, :, :], axis=-1)
    radius = np.sqrt(3.) * distance / settings.gp_length_scale_m
    elapsed = np.abs(np.asarray(first_t)[:, None] - np.asarray(second_t)[None, :])
    return settings.unknown_error_db ** 2 * (1. + radius) * np.exp(
        -radius - elapsed / settings.gp_time_scale_seconds)


def validate_points(points, geometry, now):
    if not math.isfinite(now) or now < 0:
        raise ValueError('nonnegative finite decision time required')
    last = -1.
    result = []
    for p in points:
        xy, t, y = p['position_m'], p['time_seconds'], p['interference_dbm']
        if len(xy) != 2 or not np.all(np.isfinite([*xy, t, y])) or not 0 <= t <= now or t < last:
            raise ValueError('future, unordered or nonfinite point')
        if not geometry.free(xy):
            raise ValueError('point outside free geometry')
        result.append(dict(position_m=list(xy), time_seconds=float(t), interference_dbm=float(y)))
        last = t
    return result


def training_points(points, geometry, now, settings):
    """按因果时间窗选点，每网格保留最新读数，再限制总点数。"""
    points = validate_points(points, geometry, now)
    cached = {}
    for p in points:
        if now-p['time_seconds'] <= settings.max_age_seconds:
            cached[geometry.node(p['position_m'])] = p
    return sorted(cached.values(), key=lambda p:p['time_seconds'])[-settings.gp_max_points:]
