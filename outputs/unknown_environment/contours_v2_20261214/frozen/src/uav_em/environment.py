"""Known 2.5D geometry and public measurement record."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .config import MapConfig
from .buildings import Building
@dataclass(frozen=True)
class Measurement:
    """位置m、时间s、含噪总功率dBm；不是远处场的直接测量。"""

    position_m: tuple[float, float]
    time_seconds: float
    interference_dbm: float


class Geometry:
    """矩形平面禁入区与已知多边形楼体；定高切片含水平／竖直净空，不优化高度。"""

    def __init__(self, config: MapConfig, clearance_m: float = 0.0,
                 altitude_m: float | None = None, vertical_clearance_m: float = 0.0):
        self.config = config
        self.high = np.array([(config.columns - 1) * config.resolution_m,
                              (config.rows - 1) * config.resolution_m])
        self.boxes = [(np.array(box[:2]) - clearance_m, np.array(box[2:]) + clearance_m)
                      for box in config.obstacles_m]
        if config.geometry_mode == "fixed_altitude" and altitude_m is None:
            raise ValueError("fixed_altitude geometry requires aircraft altitude")
        self.clearance_m = clearance_m
        self.buildings = tuple(Building.from_dict(item) for item in config.buildings)
        self.blocking_buildings = tuple(item for item in self.buildings if config.geometry_mode == "planar"
                                       or item.blocks_altitude(altitude_m, vertical_clearance_m))
        self.building_bounds = tuple((np.min(item.footprint_m, axis=0) - clearance_m,
                                      np.max(item.footprint_m, axis=0) + clearance_m)
                                     for item in self.blocking_buildings)

    def free(self, point) -> bool:
        point = np.asarray(point, dtype=float)
        return bool(point.shape == (2,) and np.all(np.isfinite(point))
                    and np.all(point >= 0) and np.all(point <= self.high)
                    and not any(np.all(point >= low) and np.all(point <= high) for low, high in self.boxes)
                    and not any(np.all(point >= low) and np.all(point <= high)
                                and item.segment_blocked(point, point, self.clearance_m)
                                for item, (low, high) in zip(self.blocking_buildings, self.building_bounds)))

    def edge_free(self, start, end) -> bool:
        if not self.free(start) or not self.free(end):
            return False
        start, end = np.asarray(start), np.asarray(end)
        direction = end - start
        for low, high in self.boxes:
            enter, leave = 0.0, 1.0
            for axis in range(2):
                if abs(direction[axis]) < 1e-12:
                    if start[axis] < low[axis] or start[axis] > high[axis]:
                        enter, leave = 1.0, 0.0
                        break
                else:
                    first = (low[axis] - start[axis]) / direction[axis]
                    second = (high[axis] - start[axis]) / direction[axis]
                    enter = max(enter, min(first, second))
                    leave = min(leave, max(first, second))
            if enter <= leave:
                return False
        for item, (low, high) in zip(self.blocking_buildings, self.building_bounds):
            if np.any(np.maximum(start, end) < low) or np.any(np.minimum(start, end) > high):
                continue
            if item.segment_blocked(start, end, self.clearance_m):
                return False
        return True

    def node(self, point) -> tuple[int, int]:
        column, row = np.rint(np.asarray(point) / self.config.resolution_m).astype(int)
        return int(column), int(row)

    def position(self, node) -> np.ndarray:
        return np.asarray(node, dtype=float) * self.config.resolution_m

    def grid(self) -> np.ndarray:
        columns, rows = np.meshgrid(np.arange(self.config.columns), np.arange(self.config.rows))
        return np.stack((columns, rows), axis=-1) * self.config.resolution_m
