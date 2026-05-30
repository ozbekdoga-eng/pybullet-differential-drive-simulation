"""PyBullet setup, dynamics, robot control, camera, and lidar helpers."""

import math

import numpy as np
import pybullet as p
import pybullet_data

from .geometry import angle_lerp_deg, lerp_vec3


def connect_and_configure(physics_dt: float) -> int:
    client = p.connect(p.GUI)
    if client < 0:
        raise RuntimeError("Could not connect to the PyBullet GUI.")

    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.resetSimulation()

    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 0)

    p.setPhysicsEngineParameter(
        fixedTimeStep=physics_dt,
        numSolverIterations=140,
        numSubSteps=1,
        enableConeFriction=1,
    )
    p.setGravity(0, 0, -9.8)
    p.setRealTimeSimulation(0)
    p.setTimeStep(physics_dt)
    return client


def get_ground_truth_pose(body_id: int):
    pos, orn = p.getBasePositionAndOrientation(body_id)
    _, _, yaw = p.getEulerFromQuaternion(orn)
    return {"x": pos[0], "y": pos[1], "z": pos[2], "yaw": yaw}


def get_heading_and_position(body_id: int):
    pos, orn = p.getBasePositionAndOrientation(body_id)
    rot = p.getMatrixFromQuaternion(orn)
    forward_x = rot[0]
    forward_y = rot[3]
    heading_yaw_deg = math.degrees(math.atan2(forward_y, forward_x))
    return pos, orn, heading_yaw_deg


def get_base_velocity_measurements(robot: int):
    lin_vel_world, ang_vel_world = p.getBaseVelocity(robot)
    _, orn = p.getBasePositionAndOrientation(robot)
    _, _, yaw = p.getEulerFromQuaternion(orn)
    return lin_vel_world, ang_vel_world, yaw


def apply_world_dynamics(body_id: int):
    p.changeDynamics(
        body_id,
        -1,
        lateralFriction=1.2,
        spinningFriction=0.02,
        rollingFriction=0.002,
        restitution=0.0,
    )


def apply_robot_dynamics(robot_id: int):
    for joint_index in range(-1, p.getNumJoints(robot_id)):
        p.changeDynamics(
            robot_id,
            joint_index,
            lateralFriction=1.1,
            spinningFriction=0.02,
            rollingFriction=0.002,
            restitution=0.0,
        )


def create_box(center_xyz, half_extents, rgba=(0.7, 0.7, 0.7, 1.0), mass=0.0):
    collision_shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
    visual_shape = p.createVisualShape(
        p.GEOM_BOX,
        halfExtents=half_extents,
        rgbaColor=rgba,
    )
    body_id = p.createMultiBody(
        baseMass=mass,
        baseCollisionShapeIndex=collision_shape,
        baseVisualShapeIndex=visual_shape,
        basePosition=center_xyz,
    )
    apply_world_dynamics(body_id)
    return body_id


def build_world(room, boxes, wall_thickness=0.18, wall_height=0.8, box_height=0.8):
    xmin, ymin, width, height = room
    xmax = xmin + width
    ymax = ymin + height

    wall_color = (0.45, 0.45, 0.48, 1.0)
    create_box(
        center_xyz=[xmin - wall_thickness / 2.0, (ymin + ymax) / 2.0, wall_height / 2.0],
        half_extents=[wall_thickness / 2.0, height / 2.0 + wall_thickness, wall_height / 2.0],
        rgba=wall_color,
    )
    create_box(
        center_xyz=[xmax + wall_thickness / 2.0, (ymin + ymax) / 2.0, wall_height / 2.0],
        half_extents=[wall_thickness / 2.0, height / 2.0 + wall_thickness, wall_height / 2.0],
        rgba=wall_color,
    )
    create_box(
        center_xyz=[(xmin + xmax) / 2.0, ymin - wall_thickness / 2.0, wall_height / 2.0],
        half_extents=[width / 2.0 + wall_thickness, wall_thickness / 2.0, wall_height / 2.0],
        rgba=wall_color,
    )
    create_box(
        center_xyz=[(xmin + xmax) / 2.0, ymax + wall_thickness / 2.0, wall_height / 2.0],
        half_extents=[width / 2.0 + wall_thickness, wall_thickness / 2.0, wall_height / 2.0],
        rgba=wall_color,
    )

    for bx, by, bw, bh in boxes:
        create_box(
            center_xyz=[bx + bw / 2.0, by + bh / 2.0, box_height / 2.0],
            half_extents=[bw / 2.0, bh / 2.0, box_height / 2.0],
            rgba=(0.35, 0.65, 0.85, 1.0),
        )


def load_world_and_robot(world_config, robot_config):
    plane_id = p.loadURDF("plane.urdf")
    p.changeDynamics(
        plane_id,
        -1,
        lateralFriction=1.3,
        spinningFriction=0.02,
        rollingFriction=0.002,
    )

    build_world(world_config.room, world_config.boxes)

    robot = p.loadURDF(
        "husky/husky.urdf",
        robot_config.start_position,
        p.getQuaternionFromEuler([0.0, 0.0, 0.0]),
    )
    apply_robot_dynamics(robot)
    return robot


def set_diffdrive_command(robot: int, v_cmd: float, w_cmd: float, wheel_radius: float, wheel_base: float, last_cmd):
    v_l = v_cmd - 0.5 * w_cmd * wheel_base
    v_r = v_cmd + 0.5 * w_cmd * wheel_base

    left_w = v_l / wheel_radius
    right_w = v_r / wheel_radius
    cmd = (left_w, right_w)

    if last_cmd is not None and abs(last_cmd[0] - cmd[0]) < 1e-9 and abs(last_cmd[1] - cmd[1]) < 1e-9:
        return last_cmd, left_w, right_w

    wheel_joints = [2, 3, 4, 5]
    left_joints = [2, 4]
    right_joints = [3, 5]

    for joint_index in wheel_joints:
        p.setJointMotorControl2(
            bodyUniqueId=robot,
            jointIndex=joint_index,
            controlMode=p.VELOCITY_CONTROL,
            targetVelocity=0.0,
            force=0.0,
        )

    for joint_index in left_joints:
        p.setJointMotorControl2(
            bodyUniqueId=robot,
            jointIndex=joint_index,
            controlMode=p.VELOCITY_CONTROL,
            targetVelocity=float(left_w),
            force=30.0,
        )

    for joint_index in right_joints:
        p.setJointMotorControl2(
            bodyUniqueId=robot,
            jointIndex=joint_index,
            controlMode=p.VELOCITY_CONTROL,
            targetVelocity=float(right_w),
            force=30.0,
        )

    return cmd, left_w, right_w


def simulate_lidar_scan(robot_pose, rel_angles, max_range, lidar_z=0.55):
    ray_from = []
    ray_to = []

    rx = robot_pose["x"]
    ry = robot_pose["y"]
    yaw = robot_pose["yaw"]

    for a_rel in rel_angles:
        angle = yaw + float(a_rel)
        ray_from.append([rx, ry, lidar_z])
        ray_to.append([rx + max_range * math.cos(angle), ry + max_range * math.sin(angle), lidar_z])

    results = p.rayTestBatch(ray_from, ray_to)

    ranges = np.full(len(rel_angles), max_range, dtype=np.float32)
    for i, result in enumerate(results):
        hit_object_id = result[0]
        hit_fraction = result[2]
        if hit_object_id != -1:
            ranges[i] = float(max_range * hit_fraction)
    return ranges


def update_camera(robot, mode, frame_dt, camera_state):
    pos, _, heading_yaw_deg = get_heading_and_position(robot)

    if camera_state["smooth_pos"] is None:
        camera_state["smooth_pos"] = pos
    if camera_state["smooth_yaw"] is None:
        camera_state["smooth_yaw"] = heading_yaw_deg

    pos_alpha = 1.0 - math.exp(-camera_state["pos_smooth_speed"] * frame_dt)
    yaw_alpha = 1.0 - math.exp(-camera_state["yaw_smooth_speed"] * frame_dt)

    camera_state["smooth_pos"] = lerp_vec3(camera_state["smooth_pos"], pos, pos_alpha)
    camera_state["smooth_yaw"] = angle_lerp_deg(camera_state["smooth_yaw"], heading_yaw_deg, yaw_alpha)

    sp = camera_state["smooth_pos"]
    sy = camera_state["smooth_yaw"]

    if mode == 1:
        p.resetDebugVisualizerCamera(
            cameraDistance=2.8,
            cameraYaw=sy - 90.0,
            cameraPitch=-20.0,
            cameraTargetPosition=(sp[0], sp[1], sp[2] + 0.22),
        )
    elif mode == 2:
        cam_base = (sp[0], sp[1], sp[2] + 0.50)
        yaw_rad = math.radians(sy)
        look_target = (
            cam_base[0] + 1.0 * math.cos(yaw_rad),
            cam_base[1] + 1.0 * math.sin(yaw_rad),
            cam_base[2] - 0.04,
        )
        p.resetDebugVisualizerCamera(
            cameraDistance=0.08,
            cameraYaw=sy - 90.0,
            cameraPitch=-7.0,
            cameraTargetPosition=look_target,
        )
    elif mode == 3:
        p.resetDebugVisualizerCamera(
            cameraDistance=2.9,
            cameraYaw=sy - 90.0,
            cameraPitch=-15.0,
            cameraTargetPosition=(sp[0], sp[1], sp[2] + 0.28),
        )

