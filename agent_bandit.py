"""
agent_bandit.py  --  PHASE 1 (Multi-Armed Bandit)
==================================================
Idea: "Forgetting" epsilon-greedy  (Lecture 6 + Lecture 5 slide 34)

Problem with the baseline:
    The baseline averages ALL past rewards (step size = 1/n).
    After 60 good weeks of buy_hold, one bad week barely changes the average,
    so when the market turns bear, the agent keeps picking buy_hold.

Our fix:
    Use a CONSTANT step size (alpha), e.g. 0.1.
    -> new rewards always get 10% weight
    -> old rewards slowly fade away
    -> the agent notices quickly when a good arm stops being good.

Run:  python test_locally.py agent_bandit.py bandit
"""

import numpy as np
from agent_base import BanditAgent


class Agent(BanditAgent):

    def __init__(self, n_arms):
        super().__init__(n_arms)

        # ---- hyperparameters (try changing these!) ----
        self.alpha = 0.1      # step size: how much weight a NEW reward gets
        self.epsilon = 0.1    # exploration rate: 10% of the time pick a random arm

        # ---- what the agent remembers ----
        self.values = np.zeros(n_arms)   # estimated reward of each arm
        self.counts = np.zeros(n_arms)   # how many times each arm was pulled

        # random number generator (harness fixes the seed for fairness)
        self.rng = np.random.default_rng()

    # ------------------------------------------------------------------
    def select_arm(self) -> int:
        """Choose which strategy (arm) to use this week."""

        # Step 1: try every arm at least once first
        for arm in range(self.n_arms):
            if self.counts[arm] == 0:
                return arm

        # Step 2: EXPLORE -- with probability epsilon, pick a random arm
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_arms))

        # Step 3: EXPLOIT -- otherwise pick the arm with the best estimate
        return int(np.argmax(self.values))

    # ------------------------------------------------------------------
    def update(self, arm: int, reward: float) -> None:
        """Learn from the reward we just got."""

        self.counts[arm] += 1

        # error = how wrong our estimate was
        error = reward - self.values[arm]

        # Move the estimate a FIXED fraction (alpha) towards the new reward.
        # Baseline used (1 / count) here -> that never forgets.
        # Constant alpha -> recent rewards matter more (good for changing markets).
        self.values[arm] += self.alpha * error
