"""List the installed DPRL training tasks without loading the robot model."""

import gymnasium as gym
import locolab.tasks  # noqa: F401

if __name__ == "__main__":
    tasks = sorted(name for name in gym.registry if name.startswith("DPRL-") and not name.endswith("-Play"))
    if not tasks:
        raise SystemExit("No DPRL tasks found. Install both packages from source/ in this environment.")
    print("\n".join(tasks))
