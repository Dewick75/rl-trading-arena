"""
experiments/mdp_common.py
===========================
Shared Phase 2 (MDP) helpers used by compare_q_vs_sarsa.py and
train_vs_test.py. Both scripts need to:
  - load agent_mdp.py's Agent class WITHOUT editing agent_mdp.py itself,
    and flip its module-level USE_SARSA flag to get Q-learning vs SARSA
    out of the same file,
  - run the exact training-then-eval procedure eval_harness.run_mdp_eval
    uses, but with extra logging (per-episode return/drawdown/score/epsilon)
    that run_mdp_eval itself doesn't expose.

Nothing here changes agent_mdp.py or eval_harness.py.
"""

import importlib.util
import numpy as np

from common import (
    PROJECT_ROOT, MDP_N_TRAIN_EPISODES, MDP_TRAIN_SEED_START,
    MDP_N_EVAL_EPISODES, MDP_EVAL_SEED_START, MDP_EPISODE_LENGTH,
    DRAWDOWN_PENALTY_LAMBDA, _pin_agent_randomness,
)
from trading_env import TradingEnv
from eval_harness import _max_drawdown, AGENT_RNG_SEED

ACTION_NAMES = {0: "flat", 1: "hold", 2: "long"}


def load_agent_mdp_module():
    """Load agent_mdp.py as a fresh module object (not via a normal import,
    so re-running this gives an independent copy of its module globals).
    Returns the module; `module.Agent` is the class, and setting
    `module.USE_SARSA = True/False` before creating an Agent instance
    switches the algorithm (the class's methods read USE_SARSA as a
    module global every time they run, so this works without editing the
    file)."""
    path = PROJECT_ROOT / "agent_mdp.py"
    spec = importlib.util.spec_from_file_location("agent_mdp_module", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_mdp_eval_logged(agent_class, agent_rng_seed: int = AGENT_RNG_SEED, log_training: bool = False,
                         configure=None):
    """Same training-then-eval procedure as eval_harness.run_mdp_eval, with
    three differences used by the experiment scripts:
      - the agent-randomness seed is a parameter (so we can repeat the
        whole run with several different agent RNG seeds), instead of
        always being eval_harness.AGENT_RNG_SEED;
      - if log_training is True, records per-episode training return,
        drawdown, score and epsilon, for the learning-curve plot;
      - `configure`, if given, is called as configure(agent) right after
        construction and before any training -- used to override instance
        attributes (e.g. agent.alpha, agent.epsilon_min) for a fair,
        apples-to-apples comparison WITHOUT editing agent_mdp.py.

    Returns a dict with the same score/mean_return/mean_max_drawdown keys
    as run_mdp_eval, plus "agent" (the trained agent, for policy
    inspection) and "training_log" (empty list unless log_training=True).
    """
    _pin_agent_randomness(agent_rng_seed)
    env = TradingEnv(episode_length=MDP_EPISODE_LENGTH)
    agent = agent_class(TradingEnv.N_STATES, TradingEnv.N_ACTIONS)
    if configure is not None:
        configure(agent)

    training_log = []
    for ep in range(MDP_N_TRAIN_EPISODES):
        seed = MDP_TRAIN_SEED_START + ep
        state = env.reset(seed=seed)
        agent.start_episode()
        done = False
        while not done:
            action = agent.act(state)
            next_state, reward, done, info = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state

        if log_training:
            summary = env.episode_summary()
            ep_return = env.portfolio_value - 1.0
            ep_drawdown = _max_drawdown(summary.portfolio_values)
            ep_score = ep_return - DRAWDOWN_PENALTY_LAMBDA * ep_drawdown
            # agent.epsilon is how QLearningReferenceAgent/agent_mdp.py's
            # Agent both name their exploration rate; fall back to NaN if a
            # future agent doesn't track it under that name.
            epsilon = getattr(agent, "epsilon", float("nan"))
            training_log.append((ep, ep_return, ep_drawdown, ep_score, epsilon))

    agent.set_eval_mode(True)
    final_returns, max_drawdowns = eval_on_seeds(agent, env, MDP_EVAL_SEED_START, MDP_N_EVAL_EPISODES)

    mean_return = float(np.mean(final_returns))
    mean_drawdown = float(np.mean(max_drawdowns))
    score = mean_return - DRAWDOWN_PENALTY_LAMBDA * mean_drawdown

    return {
        "score": score,
        "mean_return": mean_return,
        "mean_max_drawdown": mean_drawdown,
        "agent": agent,
        "env": env,  # same trained env, re-reset()-able for extra eval seed sets
        "training_log": training_log,
    }


def eval_on_seeds(agent, env, seed_start: int, n_episodes: int):
    """Run `agent` (exploration already frozen by the caller, if desired)
    on n_episodes starting at seed_start, returning (final_returns,
    max_drawdowns) lists -- used both for the official held-out eval set
    and, in train_vs_test.py, for scoring on the training seeds too."""
    final_returns = []
    max_drawdowns = []
    for ep in range(n_episodes):
        seed = seed_start + ep
        state = env.reset(seed=seed)
        done = False
        while not done:
            action = agent.act(state)
            next_state, reward, done, info = env.step(action)
            state = next_state
        summary = env.episode_summary()
        final_returns.append(env.portfolio_value - 1.0)
        max_drawdowns.append(_max_drawdown(summary.portfolio_values))
    return final_returns, max_drawdowns


def _top_two_gap(q_row):
    """Gap between the best and second-best Q-value in one state's Q-row.
    A tiny gap means argmax is picking almost arbitrarily between actions
    that look equally good to the agent -- not a confident choice."""
    sorted_q = np.sort(q_row)[::-1]
    return float(sorted_q[0] - sorted_q[1])


def greedy_policy_table(agent):
    """Read agent.Q (shape [30, 3]) and return a list of rows:
    (momentum_bucket, vol_bucket, best_action_if_flat, gap_if_flat,
     best_action_if_long, gap_if_long)
    -- the readable policy table asked for in the report. The gap columns
    are Q[best] - Q[second_best] for that state; a gap below ~1e-4 means
    the "best" action there is effectively noise, not a real preference."""
    rows = []
    for momentum in range(5):
        for vol in range(3):
            state_flat = momentum * 6 + vol * 2 + 0
            state_long = momentum * 6 + vol * 2 + 1
            best_flat = ACTION_NAMES[int(np.argmax(agent.Q[state_flat]))]
            best_long = ACTION_NAMES[int(np.argmax(agent.Q[state_long]))]
            gap_flat = _top_two_gap(agent.Q[state_flat])
            gap_long = _top_two_gap(agent.Q[state_long])
            rows.append((momentum, vol, best_flat, gap_flat, best_long, gap_long))
    return rows


def policy_resulting_positions(agent):
    """Flatten an agent's greedy policy into a list of 30 resulting
    positions (15 (momentum,vol) rows x 2 current-position columns, same
    order as greedy_policy_table) -- used to compare policies ACROSS
    different trained agents (e.g. one per agent-RNG seed) slot by slot."""
    policy = greedy_policy_table(agent)
    positions = []
    for momentum, vol, best_flat, gap_flat, best_long, gap_long in policy:
        positions.append(resulting_position(best_flat, 0))
        positions.append(resulting_position(best_long, 1))
    return positions


def resulting_position(action_name: str, current_position: int) -> int:
    """What position (0=cash, 1=invested) this action leads to, given the
    position the agent is currently in -- matches trading_env.py's own
    target_position logic (flat/sell always goes to 0, long/buy always
    goes to 1, hold keeps whatever position you already had)."""
    if action_name == "flat":
        return 0
    if action_name == "long":
        return 1
    return current_position  # "hold"
