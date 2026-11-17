"""Write the Gazebo arena world from simulation/scenarios.py (single source of geometry)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "simulation"))
from scenarios import ARENA_HALF, OBSTACLES  # noqa: E402

HEAD = """<?xml version="1.0"?>
<sdf version="1.6">
  <world name="default">
    <include><uri>model://ground_plane</uri></include>
    <include><uri>model://sun</uri></include>
    <scene><shadows>false</shadows></scene>
    <physics type="ode">
      <real_time_update_rate>1000.0</real_time_update_rate>
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1</real_time_factor>
    </physics>
"""


def cylinder(i, x, y, r, h=0.4):
    return f"""    <model name="obstacle_{i}">
      <static>true</static>
      <pose>{x} {y} {h / 2} 0 0 0</pose>
      <link name="link">
        <collision name="c"><geometry><cylinder><radius>{r}</radius><length>{h}</length></cylinder></geometry></collision>
        <visual name="v"><geometry><cylinder><radius>{r}</radius><length>{h}</length></cylinder></geometry>
          <material><ambient>0.8 0.3 0.1 1</ambient><diffuse>0.8 0.3 0.1 1</diffuse></material></visual>
      </link>
    </model>
"""


def wall(name, x, y, lx, ly, h=0.3):
    return f"""    <model name="{name}">
      <static>true</static>
      <pose>{x} {y} {h / 2} 0 0 0</pose>
      <link name="link">
        <collision name="c"><geometry><box><size>{lx} {ly} {h}</size></box></geometry></collision>
        <visual name="v"><geometry><box><size>{lx} {ly} {h}</size></box></geometry>
          <material><ambient>0.6 0.6 0.6 1</ambient><diffuse>0.6 0.6 0.6 1</diffuse></material></visual>
      </link>
    </model>
"""


def main(out):
    hx, hy = ARENA_HALF
    t = 0.05
    body = [cylinder(i, *o) for i, o in enumerate(OBSTACLES)]
    body += [wall("wall_s", 0, -hy - t / 2, 2 * hx + 2 * t, t), wall("wall_n", 0, hy + t / 2, 2 * hx + 2 * t, t),
             wall("wall_w", -hx - t / 2, 0, t, 2 * hy), wall("wall_e", hx + t / 2, 0, t, 2 * hy)]
    with open(out, "w") as f:
        f.write(HEAD + "".join(body) + "  </world>\n</sdf>\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else
         os.path.join(HERE, "..", "turtlebot3_smc", "worlds", "smc_arena.world"))
