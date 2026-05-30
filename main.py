"""Command-line entry point for the PyBullet Husky SLAM demo.

Run this from the project root after activating the conda environment:

    conda activate pybullet_env
    python main.py
"""

from robot_slam_sim.app import run


def main() -> None:
    run()


if __name__ == "__main__":
    main()
