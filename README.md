# PyBullet Husky SLAM Demo

A small PyBullet simulation with a Husky differential-drive robot, keyboard control, a ground-truth/odometry minimap, and a simple lidar-based occupancy grid.

## Features

- PyBullet Husky robot in a boxed indoor environment
- WASD or IJKL keyboard driving
- Camera modes: free, third-person, first-person, and chase
- OpenCV minimap comparing ground truth against odometry
- Simple ray-cast lidar and log-odds occupancy grid mapping

## Setup

This project is expected to run inside the existing conda environment:

```bash
conda activate pybullet_env
pip install -r requirements.txt
```

## Run

```bash
conda activate pybullet_env
python main.py
```

## Controls

- `W` / `I`: forward
- `S` / `K`: backward
- `A` / `J`: turn left
- `D` / `L`: turn right
- `C`: cycle camera mode
- `Q` or `Esc`: quit

## Project Structure

```text
main.py                  # Thin entry point
robot_slam_sim/
  app.py                 # Main simulation loop
  config.py              # Dataclass-based configuration
  geometry.py            # Angle and grid-line helpers
  input.py               # Keyboard state handling
  localization.py        # Differential-drive odometry
  maps.py                # OpenCV minimap and SLAM map
  pybullet_helpers.py    # PyBullet setup, world, robot, camera, lidar
```
