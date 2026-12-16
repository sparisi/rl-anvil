"""Print the undiscounted return of the uniform random policy on a Gymnasium environment.

The script plays `--episodes` episodes of the environment `--env`, sampling
every action uniformly from its action space, and prints the mean, standard
deviation, minimum and maximum of the undiscounted episode returns. It depends
only on Gymnasium.

    python random_baseline.py --env CartPole-v1
    python random_baseline.py --env LunarLander-v3 --episodes 100 --seed 0
"""

import argparse

import gymnasium
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--env", required=True, help="Gymnasium environment id.")
parser.add_argument("--episodes", type=int, default=100, help="Number of episodes.")
parser.add_argument("--seed", type=int, default=0, help="Seed of the environment and of the action sampling.")
args = parser.parse_args()

env = gymnasium.make(args.env)
env.action_space.seed(args.seed)
returns = np.zeros(args.episodes)
for episode in range(args.episodes):
    env.reset(seed=args.seed if episode == 0 else None)
    done = False
    while not done:
        _, reward, terminated, truncated, _ = env.step(env.action_space.sample())
        returns[episode] += reward
        done = terminated or truncated
env.close()

print(
    f"{args.env}, {args.episodes} episodes: "
    f"mean {returns.mean():.2f}, std {returns.std():.2f}, min {returns.min():.2f}, max {returns.max():.2f}"
)
