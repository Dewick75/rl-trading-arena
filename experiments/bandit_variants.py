"""
experiments/bandit_variants.py
================================
Five simple Phase-1 bandit agents, used only for comparison in
experiments/compare_bandit.py. These do NOT replace agent_bandit.py --
agent_bandit.py is untouched; variant (b) below is just a copy of its idea
so it can sit next to the others in the same comparison chart.

All five implement the same BanditAgent interface from agent_base.py:
    select_arm() -> int        choose which arm (strategy) to pull next
    update(arm, reward) -> None   learn from the reward just observed
"""

import numpy as np
from agent_base import BanditAgent


# NOTE: a plain "1/n average" epsilon-greedy baseline already exists in the
# starter kit as baseline_agents.EpsilonGreedyBanditAgent -- compare_bandit.py
# uses that class directly rather than a re-implementation here, so the
# lecturer's exact baseline score (0.2070) is what shows up on the chart.


# --------------------------------------------------------------------- #
# (b) Constant-alpha epsilon-greedy = the same idea as agent_bandit.py.
#     A fixed step size means recent rewards always matter more than old
#     ones, so the value estimate "forgets" a stale regime on its own.
# --------------------------------------------------------------------- #
class ConstantAlphaEpsilonGreedy(BanditAgent):
    def __init__(self, n_arms, alpha: float = 0.1, epsilon: float = 0.1):
        super().__init__(n_arms)
        self.alpha = alpha
        self.epsilon = epsilon
        self.counts = np.zeros(n_arms)
        self.values = np.zeros(n_arms)
        self.rng = np.random.default_rng()

    def select_arm(self) -> int:
        for arm in range(self.n_arms):
            if self.counts[arm] == 0:
                return arm
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_arms))
        return int(np.argmax(self.values))

    def update(self, arm, reward) -> None:
        self.counts[arm] += 1
        error = reward - self.values[arm]
        # fixed step size alpha -> new rewards always get the same weight
        self.values[arm] += self.alpha * error


# --------------------------------------------------------------------- #
# (c) Sliding-window epsilon-greedy: the value of an arm is just the mean
#     of its last `window` rewards. Anything older than that is dropped
#     completely, so a stale good arm is forgotten fast and deliberately.
# --------------------------------------------------------------------- #
class SlidingWindowEpsilonGreedy(BanditAgent):
    def __init__(self, n_arms, epsilon: float = 0.1, window: int = 20):
        super().__init__(n_arms)
        self.epsilon = epsilon
        self.window = window
        # one list of recent rewards per arm
        self.reward_history = [[] for _ in range(n_arms)]
        self.rng = np.random.default_rng()

    def _value(self, arm) -> float:
        history = self.reward_history[arm]
        return float(np.mean(history)) if history else 0.0

    def select_arm(self) -> int:
        for arm in range(self.n_arms):
            if len(self.reward_history[arm]) == 0:
                return arm
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_arms))
        values = [self._value(a) for a in range(self.n_arms)]
        return int(np.argmax(values))

    def update(self, arm, reward) -> None:
        history = self.reward_history[arm]
        history.append(reward)
        if len(history) > self.window:
            history.pop(0)  # drop the oldest reward


# --------------------------------------------------------------------- #
# (d) UCB1: no epsilon at all. Picks the arm with the highest
#     "optimistic" estimate = mean reward + a confidence bonus that
#     shrinks the more that arm has been tried. This naturally explores
#     under-tried arms without any random coin flip.
#
#     The classic formula is bonus = c * sqrt(2 * ln(t) / n), with c = 1.
#     Our weekly rewards are tiny (roughly +-0.01), but that bonus is of
#     order 1 for most of the run -- it completely swamps the actual
#     reward signal, so the agent just cycles through arms round-robin
#     and never really exploits. Smaller c (e.g. 0.01-0.05) shrinks the
#     bonus down to the same scale as the rewards it's supposed to be
#     nudging, which is what compare_bandit.py tunes.
# --------------------------------------------------------------------- #
class UCB1(BanditAgent):
    def __init__(self, n_arms, c: float = 1.0):
        super().__init__(n_arms)
        self.c = c  # how big the confidence bonus is
        self.counts = np.zeros(n_arms)
        self.values = np.zeros(n_arms)
        self.total_pulls = 0

    def select_arm(self) -> int:
        for arm in range(self.n_arms):
            if self.counts[arm] == 0:
                return arm
        bonus = self.c * np.sqrt(2 * np.log(self.total_pulls) / self.counts)
        return int(np.argmax(self.values + bonus))

    def update(self, arm, reward) -> None:
        self.counts[arm] += 1
        self.total_pulls += 1
        n = self.counts[arm]
        self.values[arm] += (reward - self.values[arm]) / n


# --------------------------------------------------------------------- #
# (e) Sliding-window UCB: same confidence-bonus idea as UCB1, but both the
#     mean and the pull count only look at the last `window` pulls of
#     each arm. This lets UCB track a non-stationary market the same way
#     the sliding-window epsilon-greedy agent does.
# --------------------------------------------------------------------- #
class SlidingWindowUCB(BanditAgent):
    def __init__(self, n_arms, c: float = 1.0, window: int = 20):
        super().__init__(n_arms)
        self.c = c
        self.window = window
        self.reward_history = [[] for _ in range(n_arms)]

    def select_arm(self) -> int:
        for arm in range(self.n_arms):
            if len(self.reward_history[arm]) == 0:
                return arm
        # counts/means based only on each arm's recent window
        counts = np.array([len(h) for h in self.reward_history], dtype=float)
        means = np.array([np.mean(h) for h in self.reward_history])
        total_recent_pulls = counts.sum()
        bonus = self.c * np.sqrt(2 * np.log(total_recent_pulls) / counts)
        return int(np.argmax(means + bonus))

    def update(self, arm, reward) -> None:
        history = self.reward_history[arm]
        history.append(reward)
        if len(history) > self.window:
            history.pop(0)


# Name -> class, used by compare_bandit.py and tune_hyperparams.py
BANDIT_VARIANTS = {
    "ConstantAlphaEpsilonGreedy": ConstantAlphaEpsilonGreedy,
    "SlidingWindowEpsilonGreedy": SlidingWindowEpsilonGreedy,
    "UCB1": UCB1,
    "SlidingWindowUCB": SlidingWindowUCB,
}
