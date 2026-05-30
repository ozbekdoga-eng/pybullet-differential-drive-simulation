"""Simple odometry/localization helpers."""

import math

from .geometry import wrap_rad


class DifferentialDriveLocalizer:
    def __init__(self, x: float, y: float, yaw: float):
        self.x = x
        self.y = y
        self.yaw = yaw

        self.v_filt = 0.0
        self.w_filt = 0.0

        self.alpha_v = 0.18
        self.alpha_w = 0.22
        self.alpha_yaw_meas = 0.08

    def update_from_base_velocity(self, lin_vel_world, ang_vel_world, yaw_meas: float, dt: float):
        vx_w, vy_w, _ = lin_vel_world
        _, _, wz = ang_vel_world

        cy = math.cos(yaw_meas)
        sy = math.sin(yaw_meas)
        v_forward = vx_w * cy + vy_w * sy

        self.v_filt = (1.0 - self.alpha_v) * self.v_filt + self.alpha_v * v_forward
        self.w_filt = (1.0 - self.alpha_w) * self.w_filt + self.alpha_w * wz

        self.yaw = wrap_rad(self.yaw + self.w_filt * dt)

        yaw_err = wrap_rad(yaw_meas - self.yaw)
        self.yaw = wrap_rad(self.yaw + self.alpha_yaw_meas * yaw_err)

        self.x += self.v_filt * math.cos(self.yaw) * dt
        self.y += self.v_filt * math.sin(self.yaw) * dt

    def pose(self):
        return {"x": self.x, "y": self.y, "yaw": self.yaw}

