"""List the Proof-WF and Proof-MoE training tasks without loading the robot model."""

import gymnasium as gym
import locolab.tasks  # noqa: F401

if __name__ == "__main__":
    tasks = sorted(
        name
        for name in gym.registry
        if name.startswith(("Proof-WF-", "Proof-MoE-")) and not name.endswith("-Play")
    )
    if not tasks:
        raise SystemExit("No Proof-WF or Proof-MoE tasks found. Install both packages from source/.")
    print("\n".join(tasks))
