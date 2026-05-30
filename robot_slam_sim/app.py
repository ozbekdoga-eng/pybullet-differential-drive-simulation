"""Application loop for the PyBullet Husky SLAM simulation."""

import math
import time

import cv2
import numpy as np
import pybullet as p
from pynput import keyboard

from .config import CameraConfig, LidarConfig, RobotConfig, TimingConfig, WorldConfig
from .geometry import wrap_rad
from .input import GlobalKeyState, movement_from_keys
from .localization import DifferentialDriveLocalizer
from .maps import MiniMapCV, SlamMapCV
from .pybullet_helpers import (
    connect_and_configure,
    get_base_velocity_measurements,
    get_ground_truth_pose,
    load_world_and_robot,
    set_diffdrive_command,
    simulate_lidar_scan,
    update_camera,
)


def velocity_command_from_keys(forward: bool, backward: bool, left: bool, right: bool, robot_config: RobotConfig):
    v_cmd = 0.0
    w_cmd = 0.0

    if forward and not backward:
        v_cmd = robot_config.base_speed
    elif backward and not forward:
        v_cmd = -robot_config.base_speed

    if left and not right:
        w_cmd = robot_config.turn_rate
    elif right and not left:
        w_cmd = -robot_config.turn_rate

    return v_cmd, w_cmd


def build_visualizers(world_config: WorldConfig):
    xmin, xmax, ymin, ymax = world_config.bounds
    minimap = MiniMapCV(
        width=460,
        height=360,
        xmin=xmin,
        xmax=xmax,
        ymin=ymin,
        ymax=ymax,
        room=world_config.room,
        boxes=world_config.boxes,
    )
    slam_map = SlamMapCV(
        width=520,
        height=360,
        xmin=xmin,
        xmax=xmax,
        ymin=ymin,
        ymax=ymax,
        grid_res=0.05,
    )
    return minimap, slam_map


def run():
    world_config = WorldConfig()
    timing = TimingConfig()
    robot_config = RobotConfig()
    lidar_config = LidarConfig()
    camera_config = CameraConfig()

    key_state = GlobalKeyState(echo_events=True)
    listener = keyboard.Listener(
        on_press=key_state.on_press,
        on_release=key_state.on_release,
    )
    listener.start()

    client = connect_and_configure(timing.physics_dt)
    robot = load_world_and_robot(world_config, robot_config)

    gt0 = get_ground_truth_pose(robot)
    localizer = DifferentialDriveLocalizer(gt0["x"], gt0["y"], gt0["yaw"])
    minimap, slam_map = build_visualizers(world_config)

    camera_mode = camera_config.default_mode
    camera_state = {
        "smooth_pos": None,
        "smooth_yaw": None,
        "pos_smooth_speed": camera_config.pos_smooth_speed,
        "yaw_smooth_speed": camera_config.yaw_smooth_speed,
    }

    slam_pose = {"x": gt0["x"], "y": gt0["y"], "yaw": gt0["yaw"]}
    slam_pose_alpha_xy = 0.20
    slam_pose_alpha_yaw = 0.22

    last_wheel_cmd = None
    cmd_left_w = 0.0
    cmd_right_w = 0.0
    v_cmd = 0.0
    w_cmd = 0.0
    last_print_text = ""

    print("Global pynput input active.")
    print("Drive with WASD or IJKL.")
    print("C: camera | Q or ESC: quit")

    last_time = time.perf_counter()
    physics_acc = 0.0
    control_acc = 0.0
    minimap_acc = 0.0
    slam_acc = 0.0
    camera_acc = 0.0
    print_acc = 0.0

    try:
        while p.isConnected(client):
            now = time.perf_counter()
            frame_dt = min(now - last_time, 0.05)
            last_time = now

            physics_acc += frame_dt
            control_acc += frame_dt
            minimap_acc += frame_dt
            slam_acc += frame_dt
            camera_acc += frame_dt
            print_acc += frame_dt

            snap = key_state.snapshot()
            if snap["quit_requested"]:
                print("Quit requested.")
                break

            if key_state.consume_camera_toggle():
                camera_mode = (camera_mode + 1) % len(camera_config.names)
                print(camera_config.names[camera_mode])

            forward, backward, left, right, active_keys = movement_from_keys(snap["down"])

            while control_acc >= timing.control_dt:
                v_cmd, w_cmd = velocity_command_from_keys(forward, backward, left, right, robot_config)
                last_wheel_cmd, cmd_left_w, cmd_right_w = set_diffdrive_command(
                    robot,
                    v_cmd,
                    w_cmd,
                    robot_config.wheel_radius,
                    robot_config.wheel_base,
                    last_wheel_cmd,
                )
                control_acc -= timing.control_dt

            substeps = 0
            max_substeps = 24
            while physics_acc >= timing.physics_dt and substeps < max_substeps:
                p.stepSimulation()
                lin_vel_world, ang_vel_world, yaw_meas = get_base_velocity_measurements(robot)
                localizer.update_from_base_velocity(lin_vel_world, ang_vel_world, yaw_meas, timing.physics_dt)
                physics_acc -= timing.physics_dt
                substeps += 1

            gt_pose = get_ground_truth_pose(robot)
            odom_pose = localizer.pose()

            slam_pose["x"] = (1.0 - slam_pose_alpha_xy) * slam_pose["x"] + slam_pose_alpha_xy * odom_pose["x"]
            slam_pose["y"] = (1.0 - slam_pose_alpha_xy) * slam_pose["y"] + slam_pose_alpha_xy * odom_pose["y"]
            yaw_err = wrap_rad(odom_pose["yaw"] - slam_pose["yaw"])
            slam_pose["yaw"] = wrap_rad(slam_pose["yaw"] + slam_pose_alpha_yaw * yaw_err)

            key_text = ",".join(active_keys) if active_keys else "-"
            status_text = f"Keys={key_text}  v={v_cmd:+.2f}  w={w_cmd:+.2f}"

            while camera_mode != 0 and camera_acc >= timing.camera_dt:
                update_camera(robot, camera_mode, frame_dt, camera_state)
                camera_acc -= timing.camera_dt

            while minimap_acc >= timing.minimap_dt:
                minimap.update(gt_pose, odom_pose, status_text)
                minimap_acc -= timing.minimap_dt

            while slam_acc >= timing.slam_dt:
                ranges_gt = simulate_lidar_scan(gt_pose, lidar_config.angles_rad, lidar_config.max_range)
                ranges_noisy = np.clip(
                    ranges_gt + lidar_config.range_sigma * np.random.randn(len(ranges_gt)),
                    0.0,
                    lidar_config.max_range,
                )
                angles_noisy = lidar_config.angles_rad + lidar_config.bearing_sigma_rad * np.random.randn(len(lidar_config.angles_rad))
                slam_map.integrate_scan(slam_pose, ranges_noisy, angles_noisy, lidar_config.max_range)
                slam_map.update(slam_pose, status_text)
                slam_acc -= timing.slam_dt

            while print_acc >= timing.print_dt:
                print_text = (
                    f"Keys={key_text} | v_cmd={v_cmd:+.2f} m/s | w_cmd={w_cmd:+.2f} rad/s | "
                    f"wheel_cmd=({cmd_left_w:+.2f},{cmd_right_w:+.2f}) rad/s | "
                    f"odom=({odom_pose['x']:.2f},{odom_pose['y']:.2f},{math.degrees(odom_pose['yaw']):.1f}deg)"
                )
                if print_text != last_print_text:
                    print(print_text)
                    last_print_text = print_text
                print_acc -= timing.print_dt

            cv2.waitKey(1)

    finally:
        try:
            listener.stop()
        except Exception:
            pass

        if p.isConnected(client):
            p.disconnect(client)
        cv2.destroyAllWindows()

