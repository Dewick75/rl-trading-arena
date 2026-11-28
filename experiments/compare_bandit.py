"""
experiments/compare_bandit.py
===============================
Compares the bandit variants in bandit_variants.py, plus the starter
kit's own RandomBanditAgent and EpsilonGreedyBanditAgent baselines, using
the SAME scoring logic and SAME 5 fixed seeds as eval_harness.py (via
run_bandit_eval), so the scores here match what test_locally.py /
submit_agent.py would report.

It also re-runs the same seeds "by hand" (not through run_bandit_eval) to
record cumulative reward after every single pull, and which arm was
picked every pull -- run_bandit_eval only returns the FINAL score, so this
extra detail is needed for the two plots below.

IMPORTANT (agent randomness): eval_harness._pin_agent_randomness() creates
ONE pinned random generator and hands it out to every bare
np.random.default_rng() call for the rest of that run_bandit_eval() call --
including calls made by later replicates on later seeds. So to reproduce
the exact same arm choices here, we must call _pin_agent_randomness()
exactly ONCE per agent (matching one run_bandit_eval call), BEFORE looping
over its 5 seeds -- not once per seed, which would wrongly reset the
stream every replicate and desync from the real harness.

Outputs:
    results/tables/bandit_scores.csv
    results/figures/bandit_cumulative_reward.png
    results/figures/bandit_arm_choices.png

Run from the project root:
    python experiments/compare_bandit.py
"""

import numpy as np
import matplotlib.pyplot as plt

from common import (
    BANDIT_EVAL_SEEDS, BANDIT_N_PULLS, RESULTS_TABLES, RESULTS_FIGURES,
    save_csv, save_figure, _pin_agent_randomness,
)
from bandit_env import TradingBanditEnv, STRATEGIES
from baseline_agents import RandomBanditAgent, EpsilonGreedyBanditAgent
from eval_harness import run_bandit_eval
from bandit_variants import UCB1, SlidingWindowUCB, BANDIT_VARIANTS

# UCB's bonus is of the same order as the rewards only for a small c --
# compare the classic c=1 (way too much exploration here) against a grid
# of much smaller values.
UCB_C_GRID = [1.0, 0.05, 0.02, 0.01, 0.005]

# name -> (agent_class, agent_kwargs). Using an explicit list (not just the
# BANDIT_VARIANTS dict) so we can attach different `c` values to UCB1 /
# SlidingWindowUCB and keep the lecturer's own baseline classes for the
# two baseline rows.
AGENTS_TO_COMPARE = [
    ("Random (lecturer baseline)", RandomBanditAgent, {}),
    ("EpsilonGreedy (lecturer baseline)", EpsilonGreedyBanditAgent, {}),
    ("ConstantAlphaEpsilonGreedy", BANDIT_VARIANTS["ConstantAlphaEpsilonGreedy"], {}),
    ("SlidingWindowEpsilonGreedy", BANDIT_VARIANTS["SlidingWindowEpsilonGreedy"], {}),
]
for c in UCB_C_GRID:
    AGENTS_TO_COMPARE.append((f"UCB1 (c={c})", UCB1, {"c": c}))
for c in UCB_C_GRID:
    AGENTS_TO_COMPARE.append((f"SlidingWindowUCB (c={c})", SlidingWindowUCB, {"c": c}))


def run_one_pull_by_pull(agent_class, agent_kwargs, seed: int):
    """Run one full 200-pull replicate, returning per-pull reward and which
    arm was chosen every pull (needed for the plots; run_bandit_eval only
    gives the final total). Does NOT touch agent randomness itself -- the
    caller is responsible for pinning it exactly like run_bandit_eval does."""
    agent = agent_class(n_arms=len(STRATEGIES), **agent_kwargs)
    env = TradingBanditEnv(total_pulls=BANDIT_N_PULLS)
    env.reset(seed=seed)

    rewards = np.zeros(BANDIT_N_PULLS)
    arms_chosen = np.zeros(BANDIT_N_PULLS, dtype=int)
    for t in range(BANDIT_N_PULLS):
        arm = agent.select_arm()
        reward = env.pull(arm)
        agent.update(arm, reward)
        rewards[t] = reward
        arms_chosen[t] = arm
    return rewards, arms_chosen


def phase_boundaries(total_pulls: int = BANDIT_N_PULLS, epoch_length: int = 20, n_phases: int = 3):
    """Work out (from the env's own logic) which pull indices are where the
    market phase actually changes, instead of guessing that it's an even
    split of the total pulls."""
    n_epochs = max(1, total_pulls // epoch_length)
    boundaries = []
    last_phase = 0
    for epoch in range(n_epochs):
        phase = min(int(epoch / n_epochs * n_phases), n_phases - 1)
        if phase != last_phase:
            boundaries.append(epoch * epoch_length)
            last_phase = phase
    return boundaries


def main():
    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    RESULTS_FIGURES.mkdir(parents=True, exist_ok=True)

    # ---- 1. scores, via the exact same harness function used for grading ----
    print("Scoring each agent with eval_harness.run_bandit_eval ...")
    harness_scores = {}  # name -> score, kept to cross-check the plots below
    rows = []
    for name, cls, kwargs in AGENTS_TO_COMPARE:
        result = run_bandit_eval(cls, agent_kwargs=kwargs)
        harness_scores[name] = result["score"]
        rows.append([name, result["score"]] + result["per_seed_rewards"])
        print(f"  {name:38s} score={result['score']:.4f}")

    header = ["agent", "score"] + [f"seed_{s}" for s in BANDIT_EVAL_SEEDS]
    save_csv(RESULTS_TABLES / "bandit_scores.csv", header, rows)

    # ---- 2. pull-by-pull detail for the two plots ----
    # One _pin_agent_randomness() call per agent, BEFORE its seed loop --
    # this matches run_bandit_eval exactly (see module docstring above).
    print("\nRe-running pull-by-pull (for the plots) ...")
    cumulative_by_agent = {}   # name -> array[N_PULLS], avg over 5 seeds
    arm_choices_first_seed = {}  # name -> arms chosen over the first eval seed

    for name, cls, kwargs in AGENTS_TO_COMPARE:
        _pin_agent_randomness()
        per_seed_cumulative = []
        for i, seed in enumerate(BANDIT_EVAL_SEEDS):
            rewards, arms_chosen = run_one_pull_by_pull(cls, kwargs, seed)
            per_seed_cumulative.append(np.cumsum(rewards))
            if i == 0:
                arm_choices_first_seed[name] = arms_chosen
        cumulative_by_agent[name] = np.mean(per_seed_cumulative, axis=0)

        # Sanity check: the last point of this curve (mean cumulative reward
        # after all 200 pulls, averaged over the 5 seeds) must equal the
        # score run_bandit_eval reported above -- same seeds, same agent
        # randomness, same math. If this ever fails, the two code paths
        # have gone out of sync.
        final_mean = cumulative_by_agent[name][-1]
        assert abs(final_mean - harness_scores[name]) < 1e-9, (
            f"{name}: plotted final cumulative reward ({final_mean}) != "
            f"harness score ({harness_scores[name]})"
        )

    print("All curves match their eval_harness score (within 1e-9). OK.")

    boundaries = phase_boundaries()
    print(f"Phase changes happen at pulls: {boundaries}")

    # ---- Plot A: cumulative reward vs pull number, averaged over 5 seeds ----
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, curve in cumulative_by_agent.items():
        ax.plot(curve, label=name, linewidth=1.2)
    for b in boundaries:
        ax.axvline(b, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("Pull number")
    ax.set_ylabel("Cumulative reward (avg over 5 seeds)")
    ax.set_title("Phase 1: cumulative reward over time\n(dashed lines = market phase changes)")
    ax.legend(loc="upper left", fontsize=7, ncol=2)
    save_figure(fig, RESULTS_FIGURES / "bandit_cumulative_reward.png")
    plt.close(fig)

    # ---- Plot B: which arm each agent picked, over one seed ----
    fig, axes = plt.subplots(len(AGENTS_TO_COMPARE), 1, figsize=(9, 1.6 * len(AGENTS_TO_COMPARE)), sharex=True)
    for ax, (name, arms_chosen) in zip(axes, arm_choices_first_seed.items()):
        ax.scatter(range(len(arms_chosen)), arms_chosen, s=6)
        ax.set_yticks(range(len(STRATEGIES)))
        ax.set_yticklabels(STRATEGIES, fontsize=6)
        ax.set_ylabel(name, fontsize=7)
        for b in boundaries:
            ax.axvline(b, color="gray", linestyle="--", linewidth=1)
    axes[-1].set_xlabel(f"Pull number (seed={BANDIT_EVAL_SEEDS[0]})")
    fig.suptitle("Phase 1: which arm each agent chose, pull by pull")
    save_figure(fig, RESULTS_FIGURES / "bandit_arm_choices.png")
    plt.close(fig)

    # ---- "main" versions: just the 6 headline agents, for the report ----
    # The single best SlidingWindowUCB here is picked by its score on the
    # actual 5 eval_harness seeds (c=0.02, see bandit_scores.csv) -- that's
    # the number the leaderboard uses. bandit_robustness.py checks 30 other
    # seeds and finds c=0.005 holds up slightly better there, which is worth
    # a mention in the report, but this chart reflects the real score.
    main_names = [
        "Random (lecturer baseline)",
        "EpsilonGreedy (lecturer baseline)",
        "ConstantAlphaEpsilonGreedy",
        "SlidingWindowEpsilonGreedy",
        "UCB1 (c=1.0)",
        "SlidingWindowUCB (c=0.02)",
    ]
    make_main_figures(main_names, cumulative_by_agent, arm_choices_first_seed, boundaries)

    print("\nDone.")


# Phase mix order in bandit_env.TradingBanditEnv.PHASE_MIXES.
PHASE_NAMES = ["bull", "choppy", "bear"]


def make_main_figures(main_names, cumulative_by_agent, arm_choices_first_seed, boundaries):
    """A clean, 6-line version of each plot (the full 14-line ones stay as
    they are) -- easier to read for the report, with the 3 market phases
    labelled instead of just marked with dashed lines."""
    region_edges = [0] + boundaries + [BANDIT_N_PULLS]
    colors = plt.cm.tab10(np.linspace(0, 1, len(main_names)))

    # ---- clean cumulative reward plot ----
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, color in zip(main_names, colors):
        ax.plot(cumulative_by_agent[name], label=name, linewidth=1.8, color=color)
    y_bottom, y_top = ax.get_ylim()
    ax.set_ylim(y_bottom, y_top + 0.12 * (y_top - y_bottom))  # headroom for phase labels
    label_y = y_top + 0.03 * (y_top - y_bottom)
    for i, phase_name in enumerate(PHASE_NAMES):
        mid = (region_edges[i] + region_edges[i + 1]) / 2
        ax.text(mid, label_y, phase_name, ha="center", va="bottom", fontsize=10, style="italic")
    for b in boundaries:
        ax.axvline(b, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("Pull number")
    ax.set_ylabel("Cumulative reward (avg over 5 seeds)")
    ax.set_title("Phase 1: cumulative reward over time (headline agents)")
    ax.legend(loc="lower left", fontsize=8)
    save_figure(plt.gcf(), RESULTS_FIGURES / "bandit_cumulative_reward_main.png")
    plt.close(fig)

    # ---- clean arm-choice plot ----
    fig, axes = plt.subplots(len(main_names), 1, figsize=(9, 1.8 * len(main_names)), sharex=True)
    for ax, name, color in zip(axes, main_names, colors):
        ax.scatter(range(len(arm_choices_first_seed[name])), arm_choices_first_seed[name],
                    s=8, color=color)
        ax.set_yticks(range(len(STRATEGIES)))
        ax.set_yticklabels(STRATEGIES, fontsize=7)
        ax.set_ylabel(name, fontsize=8)
        for b in boundaries:
            ax.axvline(b, color="gray", linestyle="--", linewidth=1)
    for i, phase_name in enumerate(PHASE_NAMES):
        mid = (region_edges[i] + region_edges[i + 1]) / 2
        axes[0].text(mid, len(STRATEGIES) - 0.3, phase_name, ha="center", fontsize=9, style="italic")
    axes[-1].set_xlabel(f"Pull number (seed={BANDIT_EVAL_SEEDS[0]})")
    fig.suptitle("Phase 1: which arm each agent chose (headline agents)")
    save_figure(fig, RESULTS_FIGURES / "bandit_arm_choices_main.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
