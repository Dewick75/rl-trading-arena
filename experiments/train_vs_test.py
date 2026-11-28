"""
experiments/train_vs_test.py
===============================
Checks for over/under-fitting: after training exactly like the real
harness (agent_mdp.py, both algorithms, default agent-RNG seed), freeze
exploration and score on FOUR seed sets, using the exact same score
formula as eval_harness.py (score = mean_return - 0.5 * mean_max_drawdown,
computed per episode then averaged):

  (a) seeds 0-49         --  50  episodes, a SUBSET of the 300 training seeds
  (b) seeds 0-299        -- 300  episodes, ALL of the training seeds
  (c) seeds 100000-100049 --  50  episodes, the OFFICIAL held-out eval set
  (d) seeds 200000-200299 -- 300  episodes, a LARGE FRESH unseen set

(b) vs (d) is the main overfitting check: both are 300 episodes, so
sample size can't explain a gap between "seen" and "unseen" the way it
could for the smaller 50-episode sets.

To tell "the agent did badly because this seed set happens to be a run
of hard markets" apart from "the agent generalizes badly", BuyAndHoldMDPAgent
and RandomMDPAgent are scored on the exact same seed sets, and an "excess
score" column (agent score - buy-and-hold score, same seeds, paired per
episode) factors out how hard each seed set's markets were.

Outputs:
    results/tables/train_vs_test.csv
    results/figures/train_vs_test.png          -- grouped bar chart, raw score
    results/figures/train_vs_test_excess.png   -- grouped bar chart, excess vs buy-and-hold

Run from the project root:
    python experiments/train_vs_test.py
"""

import numpy as np
import matplotlib.pyplot as plt

from common import RESULTS_TABLES, RESULTS_FIGURES, save_csv, save_figure, MDP_TRAIN_SEED_START, MDP_EVAL_SEED_START
from eval_harness import AGENT_RNG_SEED
from baseline_agents import BuyAndHoldMDPAgent, RandomMDPAgent
from mdp_common import load_agent_mdp_module, run_mdp_eval_logged, eval_on_seeds

# (label, seed_start, n_episodes)
SEED_SETS = [
    ("train_50 (seeds 0-49)", MDP_TRAIN_SEED_START, 50),
    ("train_300 (seeds 0-299, ALL training seeds)", MDP_TRAIN_SEED_START, 300),
    ("heldout_50 (seeds 100000-100049, official)", MDP_EVAL_SEED_START, 50),
    ("unseen_300 (seeds 200000-200299, fresh)", 200_000, 300),
]


def episode_scores(returns, drawdowns):
    """Per-episode score = return - 0.5*drawdown (same weights as
    eval_harness.DRAWDOWN_PENALTY_LAMBDA). Averaging this elementwise is
    identical to eval_harness's mean_return - 0.5*mean_max_drawdown by
    linearity, so this is just the harness formula with per-episode detail
    kept around for a standard error."""
    returns = np.asarray(returns)
    drawdowns = np.asarray(drawdowns)
    return returns - 0.5 * drawdowns


def mean_and_stderr(values):
    values = np.asarray(values, dtype=float)
    mean = float(np.mean(values))
    stderr = float(np.std(values, ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0
    return mean, stderr


def get_trained_agent_env(agent_class):
    """Train (same procedure as eval_harness.run_mdp_eval, default
    agent-RNG seed) and return (agent, env) with exploration frozen, ready
    to be evaluated on any seed set via eval_on_seeds."""
    result = run_mdp_eval_logged(agent_class, agent_rng_seed=AGENT_RNG_SEED, log_training=False)
    return result["agent"], result["env"]


def main():
    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    RESULTS_FIGURES.mkdir(parents=True, exist_ok=True)

    module = load_agent_mdp_module()

    module.USE_SARSA = True
    sarsa_agent, sarsa_env = get_trained_agent_env(module.Agent)
    module.USE_SARSA = False
    qlearning_agent, qlearning_env = get_trained_agent_env(module.Agent)
    bah_agent, bah_env = get_trained_agent_env(BuyAndHoldMDPAgent)
    random_agent, random_env = get_trained_agent_env(RandomMDPAgent)

    agents = [
        ("SARSA", sarsa_agent, sarsa_env),
        ("Q-learning", qlearning_agent, qlearning_env),
        ("BuyAndHold", bah_agent, bah_env),
        ("Random", random_agent, random_env),
    ]

    # scores_by[(agent_name, seed_set_label)] = per-episode score array
    scores_by = {}
    rows = []

    for seed_set_label, seed_start, n_episodes in SEED_SETS:
        # Pass 1: evaluate every agent on this seed set first, so BuyAndHold's
        # scores (needed for every agent's excess-vs-BuyAndHold column) are
        # already available no matter which order `agents` lists them in.
        returns_drawdowns = {}
        for agent_name, agent, env in agents:
            returns, drawdowns = eval_on_seeds(agent, env, seed_start, n_episodes)
            scores = episode_scores(returns, drawdowns)
            scores_by[(agent_name, seed_set_label)] = scores
            returns_drawdowns[agent_name] = (returns, drawdowns, scores)

        # Pass 2: now that BuyAndHold's scores for this seed set exist, build
        # each agent's row (including its excess score vs BuyAndHold).
        bah_scores = scores_by[("BuyAndHold", seed_set_label)]
        for agent_name, agent, env in agents:
            returns, drawdowns, scores = returns_drawdowns[agent_name]
            mean_return, _ = mean_and_stderr(returns)
            mean_drawdown, _ = mean_and_stderr(drawdowns)
            mean_score, stderr_score = mean_and_stderr(scores)

            excess = scores - bah_scores  # paired per episode (same seeds)
            mean_excess, stderr_excess = mean_and_stderr(excess)

            rows.append([
                agent_name, seed_set_label, n_episodes,
                mean_return, mean_drawdown, mean_score, stderr_score,
                mean_excess, stderr_excess,
            ])
            print(f"{agent_name:12s} | {seed_set_label:45s} "
                  f"score={mean_score:+.4f}+-{stderr_score:.4f}  "
                  f"excess_vs_BAH={mean_excess:+.4f}+-{stderr_excess:.4f}")
        print()

    save_csv(
        RESULTS_TABLES / "train_vs_test.csv",
        ["agent", "seed_set", "n_episodes", "mean_return", "mean_max_drawdown",
         "mean_score", "stderr_score", "mean_excess_score_vs_buy_and_hold", "stderr_excess_score"],
        rows,
    )

    # ---- Figure 1: grouped bars, raw score, SARSA / Q-learning / BuyAndHold ----
    make_grouped_bar_chart(
        scores_by, agent_names=["SARSA", "Q-learning", "BuyAndHold"],
        title="Phase 2: score by seed set\n(train_300 vs unseen_300 = the real overfitting test, same sample size)",
        ylabel="Score (return - 0.5*drawdown)",
        out_path=RESULTS_FIGURES / "train_vs_test.png",
        use_excess=False,
    )

    # ---- Figure 2: grouped bars, excess score vs buy-and-hold ----
    excess_by = {
        (name, seed_set_label): scores_by[(name, seed_set_label)] - scores_by[("BuyAndHold", seed_set_label)]
        for name in ["SARSA", "Q-learning", "Random"]
        for seed_set_label, _, _ in SEED_SETS
    }
    make_grouped_bar_chart(
        excess_by, agent_names=["SARSA", "Q-learning", "Random"],
        title="Phase 2: excess score vs Buy & Hold, by seed set\n(factors out how hard each seed set's markets were)",
        ylabel="Excess score (agent - buy-and-hold, same seeds)",
        out_path=RESULTS_FIGURES / "train_vs_test_excess.png",
        use_excess=True,
    )

    print("Done.")


def make_grouped_bar_chart(scores_dict, agent_names, title, ylabel, out_path, use_excess):
    seed_set_labels = [label for label, _, _ in SEED_SETS]
    x = np.arange(len(seed_set_labels))
    width = 0.8 / len(agent_names)

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, name in enumerate(agent_names):
        means, stderrs = [], []
        for label in seed_set_labels:
            values = scores_dict[(name, label)]
            mean, stderr = mean_and_stderr(values)
            means.append(mean)
            stderrs.append(stderr)
        offset = (i - (len(agent_names) - 1) / 2) * width
        ax.bar(x + offset, means, width, yerr=stderrs, capsize=3, label=name)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(seed_set_labels, rotation=15, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    save_figure(fig, out_path)
    plt.close(fig)


if __name__ == "__main__":
    main()
