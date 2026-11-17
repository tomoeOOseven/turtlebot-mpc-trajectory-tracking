"""Obstacle layout and test scenarios shared by the Python simulator and Gazebo."""
import math

# arena: walls of a 6 m x 5 m room centred on the origin
ARENA_HALF = (3.0, 2.5)

# cylinders (x, y, radius) -- one on the figure eight, two beside it, one in the open
OBSTACLES = [
    (1.0607, 0.75, 0.12),
    (-1.0607, -0.85, 0.12),
    (1.65, -0.30, 0.10),
    (-0.20, 1.20, 0.15),
]

# name -> (trajectory kind, parameters, start pose, world)
SCENARIOS = {
    "fig8_offset": ("figure8", {"size": 1.5, "connector": False, "e_replan": 100.0,
                                "align_threshold": 4.0}, (-0.4, -0.3, math.radians(100)), "empty"),
    "fig8_obstacles": ("figure8", {"size": 1.5}, (-0.5, -1.4, 0.3), "arena"),
    "random_obstacles": ("random", {"seed": 3, "segments": 6, "bounds": (-2.3, 2.3, -1.9, 1.9)},
                         (-2.2, -1.6, 0.6), "arena"),
    "goal_obstacles": ("goal", {"goal_x": 2.2, "goal_y": 1.5, "goal_yaw": 0.5},
                       (-2.2, -1.5, 0.3), "arena"),
}
