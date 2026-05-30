"""Central configuration for the PyBullet SLAM demo."""

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class WorldConfig:
    room: tuple[float, float, float, float] = (0.0, 0.0, 10.0, 7.0)
    boxes: np.ndarray = field(
        default_factory=lambda: np.array(
            [
                [2.0, 1.5, 1.6, 1.0],
                [6.6, 1.2, 1.2, 1.4],
                [4.5, 4.2, 1.6, 1.0],
                [2.0, 4.0, 1.0, 2.0],
                [8.0, 4.0, 1.0, 2.0],
            ],
            dtype=np.float32,
        )
    )

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        xmin, ymin, width, height = self.room
        return xmin, xmin + width, ymin, ymin + height


@dataclass(frozen=True)
class TimingConfig:
    physics_hz: float = 240.0
    control_dt: float = 0.005
    minimap_dt: float = 0.05
    slam_dt: float = 0.12
    camera_dt: float = 1.0 / 30.0
    print_dt: float = 0.08

    @property
    def physics_dt(self) -> float:
        return 1.0 / self.physics_hz


@dataclass(frozen=True)
class RobotConfig:
    start_position: tuple[float, float, float] = (1.0, 1.0, 0.15)
    wheel_radius: float = 0.165
    wheel_base: float = 0.555
    base_speed: float = 0.28
    turn_rate: float = 0.95


@dataclass(frozen=True)
class LidarConfig:
    max_range: float = 8.0
    range_sigma: float = 0.01
    bearing_sigma_rad: float = np.deg2rad(0.1)
    angles_rad: np.ndarray = field(
        default_factory=lambda: np.deg2rad(np.arange(-135, 136, 1)).astype(np.float32)
    )


@dataclass(frozen=True)
class CameraConfig:
    default_mode: int = 3
    names: tuple[str, str, str, str] = ("Free Mouse", "Third Person", "First Person", "Chase")
    pos_smooth_speed: float = 10.0
    yaw_smooth_speed: float = 12.0

