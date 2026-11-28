"""
experiments/tune_mdp.py
=========================
Hyperparameter grid search for agent_mdp.py's SARSA and Q-learning, done
the way that avoids fooling ourselves: hyperparameters are SELECTED using
a VALIDATION set (seeds 200000-200099) that is NOT the official eval set
(100000-100049) and NOT the training seeds (0-299). Only after picking
the best config per algorithm is it scored ONCE on the official
eval_harness.run_mdp_eval -- that's the number that would actually appear
on the leaderboard, and it's deliberately looked at only once so it can't
leak back into the selection process.

Grid (both algorithms, set as INSTANCE attributes after construction --
agent_mdp.py itself is never edited):
    epsilon_decay: [0.98, 0.985, 0.99, 0.995]
    alpha:         [0.01, 0.02, 0.05]
    gamma:         [0.9, 0.95, 0.99]
    epsilon_min:   0.05 (fixed for this grid)
4 x 3 x 3 x 2 algorithms = 72 configs, each averaged over 3 agent-RNG
seeds (216 training+eval runs total). Training is always exactly like the
harness: 300 episodes on seeds 0-299.

Outputs:
    results/tables/mdp_tuning.csv
    results/figures/mdp_tuning_decay.png

Run from the project root:
    python experiments/tune_mdp.py
"""

import time
import numpy as np
import matplotlib.pyplot as plt

from common import RESULTS_TABLES, RESULTS_FIGURES, save_csv, save_figure
from eval_harness import run_mdp_eval
from mdp_common import load_agent_mdp_module, run_mdp_eval_logged, eval_on_seeds

VALIDATION_SEED_START = 200_000
VALIDATION_N_EPISODES = 100  # disjoint from both training (0-299) and official eval (100000-100049)

EPSILON_DECAY_GRID = [0.98, 0.985, 0.99, 0.995]
ALPHA_GRID = [0.01, 0.02, 0.05]
GAMMA_GRID = [0.9, 0.95, 0.99]
EPSILON_MIN = 0.05  # fixed for this grid

TUNING_AGENT_SEEDS = [1, 2, 3]  # 3 agent-RNG seeds per config, averaged


def make_configure(alpha, gamma, epsilon_decay, epsilon_min):
    def configure(agent):
        agent.alpha = alpha
        agent.gamma = gamma
        agent.epsilon_decay = epsilon_decay
        agent.epsilon_min = epsilon_min
    return configure


def make_configured_class(base_class, overrides):
    """A tiny subclass that applies `overrides` as instance attributes
    right after __init__ -- lets eval_harness.run_mdp_eval (which only
    calls agent_class(n_states, n_actions)) score a specific hyperparameter
    setting without agent_mdp.py itself ever being edited."""
    class Configured(base_class):
        def __init__(self, n_states, n_actions):
            super().__init__(n_states, n_actions)
            for key, value in overrides.items():
                setattr(self, key, value)
    return Configured


def mean_and_stderr(values):
    values = np.asarray(values, dtype=float)
    mean = float(np.mean(values))
    stderr = float(np.std(values, ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0
    return mean, stderr


def main():
    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    RESULTS_FIGURES.mkdir(parents=True, exist_ok=True)

    module = load_agent_mdp_module()

    configs = [
        (algo, decay, alpha, gamma)
        for algo in ["SARSA", "Q-learning"]
        for decay in EPSILON_DECAY_GRID
        for alpha in ALPHA_GRID
        for gamma in GAMMA_GRID
    ]
    total_runs = len(configs) * len(TUNING_AGENT_SEEDS)
    print(f"Grid: {len(configs)} configs x {len(TUNING_AGENT_SEEDS)} agent-RNG seeds "
          f"= {total_runs} training+eval runs.")

    # Time a handful of runs first, to print an honest ETA before committing
    # to the whole grid.
    probe_start = time.time()
    module.USE_SARSA = True
    probe_class = make_configured_class(module.Agent, {"alpha": 0.02, "gamma": 0.95,
                                                         "epsilon_decay": 0.99, "epsilon_min": EPSILON_MIN})
    run_mdp_eval_logged(probe_class, agent_rng_seed=1, log_training=False)
    per_run_seconds = time.time() - probe_start
    eta_seconds = per_run_seconds * total_runs
    print(f"Probe run took {per_run_seconds:.2f}s -> estimated total time: {eta_seconds / 60:.1f} minutes\n")
    if eta_seconds > 15 * 60:
        print("WARNING: estimated time exceeds 15 minutes -- consider shrinking the grid before continuing.")

    rows = []
    start_time = time.time()
    for i, (algo, decay, alpha, gamma) in enumerate(configs):
        module.USE_SARSA = (algo == "SARSA")
        configure = make_configure(alpha, gamma, decay, EPSILON_MIN)

        scores, returns, drawdowns = [], [], []
        for seed in TUNING_AGENT_SEEDS:
            result = run_mdp_eval_logged(module.Agent, agent_rng_seed=seed, log_training=False,
                                          configure=configure)
            agent, env = result["agent"], result["env"]
            val_returns, val_drawdowns = eval_on_seeds(agent, env, VALIDATION_SEED_START, VALIDATION_N_EPISODES)
            val_scores = np.asarray(val_returns) - 0.5 * np.asarray(val_drawdowns)
            scores.append(float(np.mean(val_scores)))
            returns.append(float(np.mean(val_returns)))
            drawdowns.append(float(np.mean(val_drawdowns)))

        mean_score, stderr_score = mean_and_stderr(scores)
        rows.append([algo, decay, alpha, gamma, EPSILON_MIN,
                     mean_score, stderr_score,
                     float(np.mean(returns)), float(np.mean(drawdowns)),
                     len(TUNING_AGENT_SEEDS)])

        if (i + 1) % 12 == 0 or (i + 1) == len(configs):
            elapsed = time.time() - start_time
            remaining = elapsed / (i + 1) * (len(configs) - (i + 1))
            print(f"  [{i + 1}/{len(configs)}] configs done "
                  f"(elapsed {elapsed:.0f}s, ~{remaining:.0f}s remaining)")

    save_csv(
        RESULTS_TABLES / "mdp_tuning.csv",
        ["algorithm", "epsilon_decay", "alpha", "gamma", "epsilon_min",
         "val_mean_score", "val_stderr_score", "val_mean_return", "val_mean_drawdown", "n_agent_rng_seeds"],
        rows,
    )

    # ---- top 10 per algorithm ----
    best_config_per_algo = {}
    for algo in ["SARSA", "Q-learning"]:
        algo_rows = [r for r in rows if r[0] == algo]
        algo_rows.sort(key=lambda r: r[5], reverse=True)
        print(f"\nTop 10 configs for {algo}:")
        for r in algo_rows[:10]:
            print(f"  decay={r[1]:<6} alpha={r[2]:<6} gamma={r[3]:<6} "
                  f"val_score={r[5]:+.4f} +- {r[6]:.4f}")
        best_config_per_algo[algo] = algo_rows[0]

    # ---- figure: validation score vs epsilon_decay (best alpha/gamma per decay) ----
    fig, ax = plt.subplots(figsize=(8, 5))
    for algo in ["SARSA", "Q-learning"]:
        decays, means, stderrs = [], [], []
        for decay in EPSILON_DECAY_GRID:
            candidates = [r for r in rows if r[0] == algo and r[1] == decay]
            best = max(candidates, key=lambda r: r[5])
            decays.append(decay)
            means.append(best[5])
            stderrs.append(best[6])
        ax.errorbar(decays, means, yerr=stderrs, marker="o", capsize=3, label=algo)
    ax.set_xlabel("epsilon_decay")
    ax.set_ylabel("Validation score (best alpha/gamma per decay)")
    ax.set_title("Phase 2 tuning: validation score vs epsilon_decay\n"
                  f"(validation = seeds {VALIDATION_SEED_START}-"
                  f"{VALIDATION_SEED_START + VALIDATION_N_EPISODES - 1}, held out from tuning)")
    ax.legend()
    save_figure(fig, RESULTS_FIGURES / "mdp_tuning_decay.png")
    plt.close(fig)

    # ---- final check: score the single best config per algorithm ONCE on
    #      the official eval_harness, and compare to "as submitted" ----
    print("\nScoring best configs on the OFFICIAL eval_harness (looked at once) ...")
    for algo, (_, decay, alpha, gamma, epsilon_min, val_score, *_rest) in best_config_per_algo.items():
        module.USE_SARSA = (algo == "SARSA")
        overrides = {"alpha": alpha, "gamma": gamma, "epsilon_decay": decay, "epsilon_min": epsilon_min}
        configured_class = make_configured_class(module.Agent, overrides)

        t0 = time.time()
        official_result = run_mdp_eval(configured_class)
        runtime = time.time() - t0

        as_submitted_result = run_mdp_eval(module.Agent)  # module.Agent itself, no overrides

        print(f"\n{algo}: best config = alpha={alpha} gamma={gamma} "
              f"epsilon_decay={decay} epsilon_min={epsilon_min}")
        print(f"  validation score (selection criterion): {val_score:+.4f}")
        print(f"  OFFICIAL harness score (tuned):         {official_result['score']:+.4f}")
        print(f"  OFFICIAL harness score (as submitted):  {as_submitted_result['score']:+.4f}")
        print(f"  runtime of one full harness run (tuned config): {runtime:.2f}s "
              f"({'OK' if runtime < 90 else 'TOO SLOW'}, budget is 90s)")

    print("\nDone. agent_mdp.py was NOT modified.")


if __name__ == "__main__":
    main()
