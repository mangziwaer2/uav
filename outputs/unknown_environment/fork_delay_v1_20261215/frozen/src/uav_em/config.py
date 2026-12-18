"""Configuration types used by the current fixed-altitude mission and GP."""
from dataclasses import dataclass
@dataclass(frozen=True)
class AircraftConfig:
    """定高平面运动的研究假设，不对应经过标定的实际机型。

    altitude_m为相对统一地面高度m，正数，用于传播距离；不开放高度优化。
    vertical_clearance_m为上下净空m，非负；仅逐栋建筑高度碰撞使用，等于净空边界也视为不可通行。
    """

    # 沿折线航路的恒定速度，m/s；暂不模拟转弯加速度和风。
    speed_mps: float = 15.0
    altitude_m: float = 30.0
    vertical_clearance_m: float = 5.0
    # 固定飞行功率，W。
    flight_power_w: float = 350.0
    # 初始能量和不得用于普通任务飞行的余量，Wh。
    initial_energy_wh: float = 100.0
    reserve_energy_wh: float = 15.0
    # 几何障碍膨胀距离，m；不是电磁安全距离。
    clearance_m: float = 5.0


@dataclass(frozen=True)
class MapConfig:
    """二维定高航路，节点坐标为列／行号乘resolution_m（米）。

    geometry_mode为planar或fixed_altitude；前者禁止所有楼体轮廓，后者按逐栋高度和上下净空筛选。
    buildings为局部米制简单多边形棱柱，含id/footprint_m/height_m，可选庭院holes_m、基底base_m、损耗loss_db。
    obstacles_m始终为额外的平面矩形禁入区，不用其统一传播高度推断可否飞越。
    """

    # 已知几何地图的列数、行数，以及节点间距m。
    columns: int = 41
    rows: int = 31
    resolution_m: float = 20.0
    # 起终点位置；必须位于边界内且不与膨胀障碍相交。
    start_m: tuple[float, float] = (40.0, 300.0)
    goal_m: tuple[float, float] = (760.0, 300.0)
    # 已知矩形障碍，每项为[xmin,ymin,xmax,ymax]，m。
    obstacles_m: tuple[tuple[float, float, float, float], ...] = (
        (280.0, 240.0, 360.0, 360.0),
        (520.0, 100.0, 580.0, 260.0),
    )
    geometry_mode: str = "planar"
    buildings: tuple[dict, ...] = ()


@dataclass(frozen=True)
class BeliefConfig:
    """当前固定先验GP的支持、噪声、核与容量参数。"""

    # 点观测可支持局部估计的最大距离；不是传感器能直接观测一个圆盘。
    support_radius_m: float = 40.0
    # 超过此年龄的测量不再支持当前估计，位置重新标记为未知。
    max_age_seconds: float = 35.0
    # 测量位置的误差下限及未知位置的误差尺度，dB。
    measured_error_db: float = 1.0
    unknown_error_db: float = 15.0
    # GP空间Matérn-3/2长度尺度m、时间指数核尺度s；均为正，非探测范围或已标定性能。
    gp_length_scale_m: float = 60.0
    gp_time_scale_seconds: float = 20.0
    # 每次拟合最多使用最近这些已访问网格的测量；整数[1,256]，限制CPU开销。
    gp_max_points: int = 64
