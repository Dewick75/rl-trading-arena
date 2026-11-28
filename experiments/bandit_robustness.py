"""
experiments/bandit_robustness.py
==================================
The leaderboard score only looks at eval_harness.BANDIT_EVAL_SEEDS
(5 fixed seeds: 7, 17, 27, 37, 47). compare_bandit.py's ranking is based on
exactly those 5 -- which is fair for grading, but it's worth checking
whether a variant that looks best on those 5 is still best on seeds it
has never been tuned against. If a ranking flips on a fresh set of seeds,
that is a sign of (mild) overfitting to the 5 eval seeds rather than a
genuinely better algorithm.

This script re-scores the strongest candidates from compare_bandit.py on
30 NEW seeds (1000..1029), using the exact same evaluation method as
eval_harness.run_bandit_eval (pin agent randomness once per agent, fresh
agent + fresh env per seed, 200 pulls), just with a different seed list.

Output: results/tables/bandit_robustness.csv (mean, std, standard error
per agent over the 30 seeds).

Run from the project root:
    python experiments/bandit_robustness.py
"""

import numpy as np

from common import BANDIT_N_PULLS, RESULTS_TABLES, save_csv, _pin_agent_randomness
from bandit_env import TradingBanditEnv, STRATEGIES
from baseline_agents import RandomBanditAgent, EpsilonGreedyBanditAgent
from bandit_variants import UCB1, SlidingWindowUCB, BANDIT_VARIANTS

ROBUSTNESS_SEEDS = list(range(1000, 1030))  # 30 seeds, disjoint from BANDIT_EVAL_SEEDS

AGENTS_TO_CHECK = [
    ("Random (lecturer baseline)", RandomBanditAgent, {}),
    ("EpsilonGreedy (lecturer baseline)", EpsilonGreedyBanditAgent, {}),
    ("ConstantAlphaEpsilonGreedy", BANDIT_VARIANTS["ConstantAlphaEpsilonGreedy"], {}),
    ("SlidingWindowEpsilonGreedy", BANDIT_VARIANTS["SlidingWindowEpsilonGreedy"], {}),
    ("UCB1 (c=0.005)", UCB1, {"c": 0.005}),
    ("SlidingWindowUCB (c=0.005)", SlidingWindowUCB, {"c": 0.005}),
    ("SlidingWindowUCB (c=0.01)", SlidingWindowUCB, {"c": 0.01}),
    ("SlidingWindowUCB (c=0.02)", SlidingWindowUCB, {"c": 0.02}),
    ("SlidingWindowUCB (c=0.05)", SlidingWindowUCB, {"c": 0.05}),
]


def run_bandit_eval_on_seeds(agent_class, agent_kwargs, seeds):
    """Same method as eval_harness.run_bandit_eval, but on a caller-supplied
    seed list: pin agent randomness ONCE for the whole set of seeds (so a
    bare np.random.default_rng() behaves identically to the real harness),
    then run one fresh agent + fresh env per seed."""
    _pin_agent_randomness()
    per_seed_rewards = []
    for seed in seeds:
        agent = agent_class(n_arms=len(STRATEGIES), **agent_kwargs)
        env = TradingBanditEnv(total_pulls=BANDIT_N_PULLS)
        env.reset(seed=seed)
        cumulative_reward = 0.0
        for _ in range(BANDIT_N_PULLS):
            arm = agent.select_arm()
            reward = env.pull(arm)
            agent.update(arm, reward)
            cumulative_reward += reward
        per_seed_rewards.append(cumulative_reward)
    return per_seed_rewards


def main():
    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)

    print(f"Evaluating {len(AGENTS_TO_CHECK)} agents on {len(ROBUSTNESS_SEEDS)} new seeds "
          f"({ROBUSTNESS_SEEDS[0]}..{ROBUSTNESS_SEEDS[-1]}) ...\n")

    rows = []
    summaries = []  # (name, mean) for ranking at the end
    for name, cls, kwargs in AGENTS_TO_CHECK:
        rewards = run_bandit_eval_on_seeds(cls, kwargs, ROBUSTNESS_SEEDS)
        mean = float(np.mean(rewards))
        std = float(np.std(rewards, ddof=1))
        stderr = std / np.sqrt(len(rewards))
        rows.append([name, mean, std, stderr, len(rewards)])
        summaries.append((name, mean))
        print(f"  {name:38s} mean={mean:.4f}  std={std:.4f}  stderr={stderr:.4f}")

    save_csv(
        RESULTS_TABLES / "bandit_robustness.csv",
        ["agent", "mean", "std", "stderr", "n_seeds"],
        rows,
    )

    # Ranking on the 30 new seeds, most to least robust.
    summaries.sort(key=lambda row: row[1], reverse=True)
    print("\nRanking on the 30 new seeds (best first):")
    for rank, (name, mean) in enumerate(summaries, start=1):
        print(f"  {rank}. {name} (mean={mean:.4f})")


if __name__ == "__main__":
    main()
