"""Small geometry helpers used by the simulator."""

import math


def wrap_rad(x: float) -> float:
    """Wrap an angle in radians to [-pi, pi)."""
    return ((x + math.pi) % (2.0 * math.pi)) - math.pi


def wrap_deg(x: float) -> float:
    """Wrap an angle in degrees to [-180, 180)."""
    return ((x + 180.0) % 360.0) - 180.0


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_vec3(a, b, t: float):
    return (
        lerp(a[0], b[0], t),
        lerp(a[1], b[1], t),
        lerp(a[2], b[2], t),
    )


def angle_lerp_deg(current: float, target: float, t: float) -> float:
    delta = wrap_deg(target - current)
    return current + delta * t


def bresenham_line(x0: int, y0: int, x1: int, y1: int):
    """Return grid cells touched by a line segment."""
    points = []
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    x, y = x0, y0

    while True:
        points.append((x, y))
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy
    return points

