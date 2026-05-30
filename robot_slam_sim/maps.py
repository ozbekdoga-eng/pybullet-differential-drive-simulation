"""OpenCV visualizations for ground truth, odometry, and occupancy grid maps."""

import math

import cv2
import numpy as np

from .geometry import bresenham_line, wrap_rad


class MiniMapCV:
    def __init__(self, width, height, xmin, xmax, ymin, ymax, room, boxes):
        self.width = width
        self.height = height
        self.xmin = xmin
        self.xmax = xmax
        self.ymin = ymin
        self.ymax = ymax
        self.room = room
        self.boxes = boxes
        self.window_name = "MiniMap"

        self.static_map = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self._draw_background()
        self._draw_static_map()

        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, self.width, self.height)

    def world_to_pixel(self, x: float, y: float):
        px = int((x - self.xmin) / (self.xmax - self.xmin) * self.width)
        py = int((self.ymax - y) / (self.ymax - self.ymin) * self.height)
        return px, py

    def _draw_background(self):
        self.static_map[:] = (18, 18, 18)
        cv2.rectangle(self.static_map, (8, 8), (self.width - 8, self.height - 8), (70, 70, 70), 2)

    def _draw_rect_world(self, x: float, y: float, w: float, h: float, color):
        p0 = self.world_to_pixel(x, y + h)
        p1 = self.world_to_pixel(x + w, y)
        left, right = min(p0[0], p1[0]), max(p0[0], p1[0])
        top, bottom = min(p0[1], p1[1]), max(p0[1], p1[1])
        cv2.rectangle(self.static_map, (left, top), (right, bottom), color, -1)
        cv2.rectangle(self.static_map, (left, top), (right, bottom), (130, 130, 130), 1)

    def _draw_static_map(self):
        x, y, w, h = self.room
        self._draw_rect_world(x, y, w, h, (40, 40, 42))
        cv2.rectangle(
            self.static_map,
            self.world_to_pixel(x, y + h),
            self.world_to_pixel(x + w, y),
            (180, 180, 180),
            2,
        )
        for bx, by, bw, bh in self.boxes:
            self._draw_rect_world(float(bx), float(by), float(bw), float(bh), (90, 130, 180))

    def _draw_robot(self, img, pose, color_bgr):
        px, py = self.world_to_pixel(pose["x"], pose["y"])
        hx = pose["x"] + 0.35 * math.cos(pose["yaw"])
        hy = pose["y"] + 0.35 * math.sin(pose["yaw"])
        hpx, hpy = self.world_to_pixel(hx, hy)
        cv2.circle(img, (px, py), 5, color_bgr, -1)
        cv2.line(img, (px, py), (hpx, hpy), color_bgr, 2)

    def update(self, gt_pose, odom_pose, status_text):
        img = self.static_map.copy()
        self._draw_robot(img, gt_pose, (0, 255, 0))
        self._draw_robot(img, odom_pose, (0, 0, 255))

        pos_err = math.hypot(gt_pose["x"] - odom_pose["x"], gt_pose["y"] - odom_pose["y"])
        yaw_err = abs(math.degrees(wrap_rad(gt_pose["yaw"] - odom_pose["yaw"])))

        cv2.putText(img, "GT=Green  ODOM=Red", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, f"PosErr={pos_err:.2f} m  YawErr={yaw_err:.1f} deg", (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, status_text, (10, self.height - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.imshow(self.window_name, img)


class SlamMapCV:
    def __init__(self, width, height, xmin, xmax, ymin, ymax, grid_res):
        self.width = width
        self.height = height
        self.xmin = xmin
        self.xmax = xmax
        self.ymin = ymin
        self.ymax = ymax
        self.grid_res = grid_res
        self.window_name = "SLAM Map"

        self.grid_w = int(math.ceil((self.xmax - self.xmin) / self.grid_res))
        self.grid_h = int(math.ceil((self.ymax - self.ymin) / self.grid_res))

        self.log_odds = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self.lo_occ = 2.0
        self.lo_free = -1.0
        self.lo_min = -6.0
        self.lo_max = 6.0

        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, self.width, self.height)

    def world_to_grid(self, x: float, y: float):
        gx = int(math.floor((x - self.xmin) / self.grid_res))
        gy = int(math.floor((y - self.ymin) / self.grid_res))
        gx = max(0, min(self.grid_w - 1, gx))
        gy = max(0, min(self.grid_h - 1, gy))
        return gx, gy

    def update_cell(self, gx: int, gy: int, delta: float):
        if 0 <= gx < self.grid_w and 0 <= gy < self.grid_h:
            self.log_odds[gy, gx] = np.clip(self.log_odds[gy, gx] + delta, self.lo_min, self.lo_max)

    def integrate_scan(self, sensor_pose, ranges, rel_angles, max_range):
        rgx, rgy = self.world_to_grid(sensor_pose["x"], sensor_pose["y"])

        for r, angle in zip(ranges, rel_angles):
            world_angle = sensor_pose["yaw"] + float(angle)
            hx = sensor_pose["x"] + float(r) * math.cos(world_angle)
            hy = sensor_pose["y"] + float(r) * math.sin(world_angle)
            hgx, hgy = self.world_to_grid(hx, hy)

            cells = bresenham_line(rgx, rgy, hgx, hgy)
            if len(cells) < 2:
                continue

            is_nohit = r >= (max_range - 1e-6)
            free_cells = cells[1:] if is_nohit else cells[1:-1]
            occ_cell = None if is_nohit else cells[-1]

            for cx, cy in free_cells:
                self.update_cell(cx, cy, self.lo_free)

            if occ_cell is not None:
                self.update_cell(occ_cell[0], occ_cell[1], self.lo_occ)

    def grid_to_image(self):
        prob = 1.0 / (1.0 + np.exp(-self.log_odds))
        img = (255.0 * (1.0 - prob)).astype(np.uint8)
        img = np.flipud(img)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        img = cv2.resize(img, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
        return img

    def _draw_robot(self, img, pose, color_bgr):
        px = int((pose["x"] - self.xmin) / (self.xmax - self.xmin) * self.width)
        py = int((self.ymax - pose["y"]) / (self.ymax - self.ymin) * self.height)

        hx = pose["x"] + 0.35 * math.cos(pose["yaw"])
        hy = pose["y"] + 0.35 * math.sin(pose["yaw"])
        hpx = int((hx - self.xmin) / (self.xmax - self.xmin) * self.width)
        hpy = int((self.ymax - hy) / (self.ymax - self.ymin) * self.height)

        cv2.circle(img, (px, py), 4, color_bgr, -1)
        cv2.line(img, (px, py), (hpx, hpy), color_bgr, 2)

    def update(self, pose, status_text):
        img = self.grid_to_image()
        self._draw_robot(img, pose, (0, 0, 255))
        cv2.putText(img, "Occupancy grid (smoothed odom frame)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, status_text, (10, self.height - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.imshow(self.window_name, img)

