"""
experiments/compare_q_vs_sarsa.py
====================================
Compares the two algorithms already implemented in agent_mdp.py --
Q-learning and SARSA, switched via that file's module-level USE_SARSA
flag -- without editing agent_mdp.py itself (see mdp_common.py for how
the flag gets flipped on a freshly loaded copy of the module).

agent_mdp.py's SARSA and Q-learning use DIFFERENT hyperparameters
(alpha=0.02/eps_min=0.05 for SARSA, alpha=0.05/eps_min=0.1 for
Q-learning), so comparing their "as submitted" scores alone can't tell us
whether SARSA wins because it's SARSA, or just because of its alpha/
eps_min. This script reports BOTH:
  - "(as submitted)": each algorithm with its own file's hyperparameters.
  - "(fair, alpha=X eps_min=Y)": both algorithms forced to the SAME
    alpha/eps_min (set as instance attributes after construction -- see
    mdp_common.run_mdp_eval_logged's `configure` argument -- agent_mdp.py
    itself is never edited).

Outputs:
    results/tables/q_vs_sarsa.csv        -- score/return/drawdown, mean +- std
                                             over 10 agent-RNG seeds, for every
                                             row described above
    results/tables/policy_sarsa.csv       -- greedy policy + Q-value gap
    results/tables/policy_qlearning.csv
    results/figures/mdp_learning_curves.png  -- training score + epsilon vs episode
    results/figures/mdp_policies.png         -- policy heatmaps (resulting position)

Run from the project root:
    python experiments/compare_q_vs_sarsa.py
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from common import (
    RESULTS_TABLES, RESULTS_FIGURES, save_csv, save_figure,
    MDP_N_TRAIN_EPISODES, MDP_TRAIN_SEED_START, MDP_EPISODE_LENGTH,
    DRAWDOWN_PENALTY_LAMBDA,
)
from eval_harness import run_mdp_eval, AGENT_RNG_SEED, _max_drawdown
from trading_env import TradingEnv
from baseline_agents import BuyAndHoldMDPAgent, QLearningReferenceAgent
from mdp_common import (
    load_agent_mdp_module, run_mdp_eval_logged, greedy_policy_table,
    resulting_position, policy_resulting_positions,
)

# 10 different agent-RNG seeds for the robustness table (deliberately NOT
# including eval_harness.AGENT_RNG_SEED=12345, which is the one the real
# leaderboard scoring always uses -- that score is checked separately,
# below, against the two numbers we were given to expect).
ROBUSTNESS_AGENT_SEEDS = list(range(1, 11))

# The two settings agent_mdp.py currently splits between SARSA/Q-learning.
# We re-run BOTH algorithms under BOTH settings so the comparison isn't
# confounded by which setting happens to belong to which algorithm.
HYPERPARAM_SETTINGS = [
    ("alpha=0.02 eps_min=0.05", {"alpha": 0.02, "epsilon_min": 0.05}),
    ("alpha=0.05 eps_min=0.1", {"alpha": 0.05, "epsilon_min": 0.1}),
]

MOVING_AVG_WINDOW = 20


def moving_average(values, window):
    values = np.asarray(values, dtype=float)
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def make_configure(overrides: dict):
    """Returns a configure(agent) callback that sets the given instance
    attributes right after construction -- e.g. {"alpha": 0.02} sets
    agent.alpha = 0.02. Used for the fair, matched-hyperparameter runs."""
    def configure(agent):
        for key, value in overrides.items():
            setattr(agent, key, value)
    return configure


def buy_and_hold_training_scores():
    """Buy-and-hold's score (same formula as everything else: return -
    0.5*drawdown) on each of the 300 TRAINING seeds, as a model-free
    reference for "how good/bad was this particular price path",
    independent of anything either agent learned. No agent randomness
    involved -- BuyAndHoldMDPAgent is deterministic."""
    env = TradingEnv(episode_length=MDP_EPISODE_LENGTH)
    agent = BuyAndHoldMDPAgent(TradingEnv.N_STATES, TradingEnv.N_ACTIONS)
    scores = []
    for ep in range(MDP_N_TRAIN_EPISODES):
        seed = MDP_TRAIN_SEED_START + ep
        state = env.reset(seed=seed)
        done = False
        while not done:
            action = agent.act(state)
            next_state, reward, done, info = env.step(action)
            state = next_state
        summary = env.episode_summary()
        ep_return = env.portfolio_value - 1.0
        ep_drawdown = _max_drawdown(summary.portfolio_values)
        scores.append(ep_return - DRAWDOWN_PENALTY_LAMBDA * ep_drawdown)
    return scores


def main():
    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    RESULTS_FIGURES.mkdir(parents=True, exist_ok=True)

    module = load_agent_mdp_module()

    # ---- 1. Confirm the official harness scores before anything else ----
    print("Confirming official eval_harness.run_mdp_eval scores (agent_mdp.py 'as submitted') ...")
    module.USE_SARSA = True
    sarsa_official = run_mdp_eval(module.Agent)
    module.USE_SARSA = False
    qlearning_official = run_mdp_eval(module.Agent)

    print(f"  SARSA      score={sarsa_official['score']:.4f}  (expected 0.0471)")
    print(f"  Q-learning score={qlearning_official['score']:.4f}  (expected 0.0409)")
    assert abs(sarsa_official["score"] - 0.0471) < 1e-3, "SARSA score drifted from expected value"
    assert abs(qlearning_official["score"] - 0.0409) < 1e-3, "Q-learning score drifted from expected value"
    print("  Both match. OK.\n")

    # ---- 2. Default run (harness agent-RNG seed) WITH per-episode logging,
    #         used for the learning-curve plot and the policy tables ----
    print("Running default (agent_rng_seed=harness default) training run, with logging ...")
    module.USE_SARSA = True
    sarsa_default = run_mdp_eval_logged(module.Agent, agent_rng_seed=AGENT_RNG_SEED, log_training=True)
    module.USE_SARSA = False
    qlearning_default = run_mdp_eval_logged(module.Agent, agent_rng_seed=AGENT_RNG_SEED, log_training=True)

    # Both agents never reach their epsilon_min within 300 episodes:
    # 1.0 * 0.995**300 ~= 0.222, well above eps_min (0.05/0.1). So the
    # epsilon curve is still falling, not flattened out, when training ends.
    eps_after_300 = 1.0 * 0.995 ** MDP_N_TRAIN_EPISODES
    print(f"Note: epsilon after {MDP_N_TRAIN_EPISODES} episodes = {eps_after_300:.3f} "
          f"(started at 1.0, decay=0.995) -- still above both eps_min values, "
          f"so training ends mid-decay, not at the floor. STEP 6 tunes this.\n")

    bah_training_scores = buy_and_hold_training_scores()

    # ---- 3. Learning curves: moving-avg training score + epsilon, plus a
    #         buy-and-hold reference curve on the SAME training seeds ----
    # Both algorithms' training curves move almost in lockstep because they
    # train on the IDENTICAL 300 seeds (identical price paths) while epsilon
    # is still high (mostly-random actions for most of this window) -- so
    # which seed's market was good or bad that episode dominates the score,
    # not which algorithm is being used. The buy-and-hold line below makes
    # that market-luck component visible directly.
    fig, (ax_score, ax_eps) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for label, result in [("SARSA", sarsa_default), ("Q-learning", qlearning_default)]:
        log = result["training_log"]
        episodes = [row[0] for row in log]
        scores = [row[3] for row in log]
        epsilons = [row[4] for row in log]
        smoothed = moving_average(scores, MOVING_AVG_WINDOW)
        smoothed_episodes = episodes[MOVING_AVG_WINDOW - 1:]
        ax_score.plot(smoothed_episodes, smoothed, label=label)
        ax_eps.plot(episodes, epsilons, label=label)

    bah_smoothed = moving_average(bah_training_scores, MOVING_AVG_WINDOW)
    bah_episodes = list(range(MDP_N_TRAIN_EPISODES))[MOVING_AVG_WINDOW - 1:]
    ax_score.plot(bah_episodes, bah_smoothed, label="Buy & hold (reference)",
                  color="gray", linestyle="--")

    ax_score.set_ylabel(f"Training score\n(moving avg, window={MOVING_AVG_WINDOW})")
    ax_score.set_title("Phase 2: training learning curves (score = return - 0.5*drawdown)\n"
                        "SARSA/Q-learning track each other mainly because both see the same\n"
                        "training seeds while epsilon is still high -- market luck dominates")
    ax_score.legend()
    ax_eps.set_xlabel("Training episode")
    ax_eps.set_ylabel("Epsilon")
    ax_eps.legend()
    save_figure(fig, RESULTS_FIGURES / "mdp_learning_curves.png")
    plt.close(fig)

    # ---- 4. Robustness: "as submitted" AND fair (matched-hyperparameter)
    #         comparisons, 10 agent-RNG seeds each, mean +- std ----
    print(f"Running robustness checks over {len(ROBUSTNESS_AGENT_SEEDS)} agent-RNG seeds ...")
    rows = []

    def score_agent(name, get_class, configure=None):
        agent_class = get_class()
        scores, returns, drawdowns = [], [], []
        for seed in ROBUSTNESS_AGENT_SEEDS:
            result = run_mdp_eval_logged(agent_class, agent_rng_seed=seed, log_training=False,
                                          configure=configure)
            scores.append(result["score"])
            returns.append(result["mean_return"])
            drawdowns.append(result["mean_max_drawdown"])
        n = len(ROBUSTNESS_AGENT_SEEDS)
        mean_score, std_score = float(np.mean(scores)), float(np.std(scores))
        stderr_score = std_score / np.sqrt(n)
        rows.append([
            name, mean_score, std_score, stderr_score,
            float(np.mean(returns)), float(np.std(returns)),
            float(np.mean(drawdowns)), float(np.std(drawdowns)),
            n,
        ])
        print(f"  {name:45s} score={mean_score:.4f} +- {std_score:.4f} (stderr={stderr_score:.4f})")

    # -- "as submitted": each algorithm keeps its own file's hyperparameters --
    score_agent("SARSA (as submitted)", lambda: _with_use_sarsa(module, True))
    score_agent("Q-learning (as submitted)", lambda: _with_use_sarsa(module, False))

    # -- fair: both algorithms forced to the SAME alpha/eps_min, both settings --
    for setting_label, overrides in HYPERPARAM_SETTINGS:
        configure = make_configure(overrides)
        score_agent(f"SARSA (fair, {setting_label})", lambda: _with_use_sarsa(module, True), configure)
        score_agent(f"Q-learning (fair, {setting_label})", lambda: _with_use_sarsa(module, False), configure)

    # -- lecturer baselines, for context --
    score_agent("BuyAndHold (lecturer baseline)", lambda: BuyAndHoldMDPAgent)
    score_agent("QLearningReference (lecturer baseline)", lambda: QLearningReferenceAgent)

    save_csv(
        RESULTS_TABLES / "q_vs_sarsa.csv",
        ["agent", "mean_score", "std_score", "stderr_score", "mean_return", "std_return",
         "mean_max_drawdown", "std_max_drawdown", "n_agent_rng_seeds"],
        rows,
    )

    # ---- 5. Greedy policy tables (+ Q-value gap) and heatmap ----
    print("\nWriting greedy policy tables ...")
    sarsa_policy = greedy_policy_table(sarsa_default["agent"])
    qlearning_policy = greedy_policy_table(qlearning_default["agent"])

    policy_header = ["momentum_bucket", "vol_bucket",
                      "best_action_if_flat", "q_gap_if_flat",
                      "best_action_if_long", "q_gap_if_long"]
    save_csv(RESULTS_TABLES / "policy_sarsa.csv", policy_header, sarsa_policy)
    save_csv(RESULTS_TABLES / "policy_qlearning.csv", policy_header, qlearning_policy)

    GAP_THRESHOLD = 1e-4
    for name, policy in [("SARSA", sarsa_policy), ("Q-learning", qlearning_policy)]:
        gaps = [row[3] for row in policy] + [row[5] for row in policy]
        n_tiny = sum(1 for g in gaps if g < GAP_THRESHOLD)
        print(f"  {name}: {n_tiny}/{len(gaps)} states have a Q-value gap < {GAP_THRESHOLD} "
              f"-- a somewhat arbitrary cutoff (many other gaps are only 2e-4 to 9e-4), "
              f"so take this as 'very weak signal in a handful of states', not a sharp count")

    make_policy_heatmap(sarsa_policy, qlearning_policy)

    # ---- 6. Policy stability across agent-RNG seeds ----
    # Retrains each algorithm once per robustness seed (10 runs each) and
    # checks, slot by slot (15 states x 2 current-position columns = 30
    # slots), how often the resulting position agrees with the slot's most
    # common answer across those 10 seeds. A low number means the greedy
    # policy itself is unstable from one training run to the next -- a
    # sign the underlying Q-values for that slot are too close together to
    # pin down a real preference (consistent with the small Q-value gaps
    # seen above).
    print("\nChecking policy stability across agent-RNG seeds ...")
    for name, use_sarsa in [("SARSA", True), ("Q-learning", False)]:
        module.USE_SARSA = use_sarsa
        all_positions = []
        for seed in ROBUSTNESS_AGENT_SEEDS:
            result = run_mdp_eval_logged(module.Agent, agent_rng_seed=seed, log_training=False)
            all_positions.append(policy_resulting_positions(result["agent"]))
        all_positions = np.array(all_positions)  # shape (10 seeds, 30 slots)

        agreement_per_slot = []
        for slot in range(all_positions.shape[1]):
            values, counts = np.unique(all_positions[:, slot], return_counts=True)
            agreement_per_slot.append(counts.max() / len(ROBUSTNESS_AGENT_SEEDS))
        stability_pct = 100 * float(np.mean(agreement_per_slot))
        print(f"  {name}: {stability_pct:.1f}% average agreement with the per-slot majority "
              f"position across {len(ROBUSTNESS_AGENT_SEEDS)} agent-RNG seeds")

    print("\nDone.")


def _with_use_sarsa(module, use_sarsa: bool):
    """Flip the module flag and hand back the (same) Agent class -- a tiny
    helper so score_agent's `get_class` callback can defer the flag flip
    until the class is actually needed."""
    module.USE_SARSA = use_sarsa
    return module.Agent


def make_policy_heatmap(sarsa_policy, qlearning_policy):
    """Two heatmaps (SARSA, Q-learning), rows = (momentum, vol) combos,
    columns = [currently flat, currently long]. Colour shows the
    RESULTING POSITION (cash vs invested) after taking the greedy action
    in that state -- not the raw action name -- since "hold" means
    "stay flat" in the flat column but "stay invested" in the long
    column, so the raw action alone doesn't say what the agent actually
    ends up doing. Only 2 colours, with a legend (no colorbar needed)."""
    row_labels = [f"m={m} v={v}" for m in range(5) for v in range(3)]
    cmap = ListedColormap(["#440154", "#fde725"])  # [cash, invested]

    fig, axes = plt.subplots(1, 2, figsize=(7, 9))
    for ax, policy, title in zip(axes, [sarsa_policy, qlearning_policy], ["SARSA", "Q-learning"]):
        grid = np.array([
            [resulting_position(row[2], 0), resulting_position(row[4], 1)]
            for row in policy
        ])
        ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["currently flat", "currently long"])
        ax.set_yticks(range(len(row_labels)))
        ax.set_yticklabels(row_labels, fontsize=7)
        ax.set_title(f"{title} greedy policy")
        for r, row in enumerate(policy):
            ax.text(0, r, row[2], ha="center", va="center", fontsize=6)
            ax.text(1, r, row[4], ha="center", va="center", fontsize=6)

    legend_handles = [
        Patch(facecolor="#440154", label="Resulting position: cash"),
        Patch(facecolor="#fde725", label="Resulting position: invested"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=2, fontsize=8)
    fig.suptitle("Phase 2: greedy policy by state\n(cell text = raw action; colour = resulting position)")
    fig.subplots_adjust(bottom=0.12)
    save_figure(fig, RESULTS_FIGURES / "mdp_policies.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
