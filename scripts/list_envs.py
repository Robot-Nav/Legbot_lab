"""List the installed Proof++ training tasks without loading the robot model."""

import gymnasium as gym
import locolab.tasks  # noqa: F401

if __name__ == "__main__":
    tasks = sorted(name for name in gym.registry if name.startswith("ProofPlusPlus-") and not name.endswith("-Play"))
    if not tasks:
        raise SystemExit("No Proof++ tasks found. Install both packages from source/ in this environment.")
    print("\n".join(tasks))
