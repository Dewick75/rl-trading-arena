"""
experiments/common.py
======================
Small shared helpers used by every script in experiments/. Keeping this
logic in one place means every experiment script agrees on project paths,
seed lists, and how CSVs/figures get saved.

NOT part of the lecturer's starter kit -- safe to import matplotlib here.
"""

import sys
import csv
import importlib.util
from pathlib import Path

# experiments/ -> project root (one level up)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_TABLES = PROJECT_ROOT / "results" / "tables"
RESULTS_FIGURES = PROJECT_ROOT / "results" / "figures"

# Make the root modules (agent_base, eval_harness, trading_env, ...)
# importable from any script in experiments/, when run as
# `python experiments/<name>.py` from the project root.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Re-export the harness's own fixed seeds, so every experiment script
# uses exactly the same seeds as the real evaluation -- never redefine
# these numbers by hand in an experiment script.
from eval_harness import (  # noqa: E402
    BANDIT_EVAL_SEEDS,
    BANDIT_N_PULLS,
    MDP_N_TRAIN_EPISODES,
    MDP_TRAIN_SEED_START,
    MDP_N_EVAL_EPISODES,
    MDP_EVAL_SEED_START,
    MDP_EPISODE_LENGTH,
    DRAWDOWN_PENALTY_LAMBDA,
    _pin_agent_randomness,
)


def load_agent_class(path: str):
    """Load the `Agent` class out of a student agent file, e.g. agent_mdp.py.
    Same approach as test_locally.py so results match the real harness."""
    spec = importlib.util.spec_from_file_location("loaded_agent", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Agent


def save_csv(path, header, rows):
    """Write `rows` (a list of lists/tuples) to a CSV file with `header`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"Saved table -> {path}")


def save_figure(fig, path):
    """Save a matplotlib figure, creating results/figures/ if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved figure -> {path}")
