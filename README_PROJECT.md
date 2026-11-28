# Project notes (on top of the lecturer's README.md)

This file documents the extra `experiments/`, `results/`, and `report/`
work built on top of the unmodified starter kit (see `README.md` and
`RL_Trading_Arena_Project_Spec.docx` for the assignment itself). It exists
so every table and figure in the final report can be regenerated from
scratch, in order, with the commands below.

`agent_bandit.py` and `agent_mdp.py` are the actual submissions (Phase 1:
sliding-window UCB, c=0.02; Phase 2: SARSA/Q-learning switch via
`USE_SARSA`). Both still live in the project root (required by
`test_locally.py` / `submit_agent.py`), use only `numpy`, and do not
import anything from `experiments/`.

## Folder structure

```
.
├── agent_bandit.py          # Phase 1 submission (sliding-window UCB, c=0.02)
├── agent_mdp.py              # Phase 2 submission (SARSA / Q-learning, USE_SARSA flag)
├── agent_base.py             # lecturer starter kit (unmodified)
├── bandit_env.py             # lecturer starter kit (unmodified)
├── trading_env.py            # lecturer starter kit (unmodified)
├── baseline_agents.py        # lecturer starter kit (unmodified)
├── eval_harness.py           # lecturer starter kit (unmodified)
├── student_template.py       # lecturer starter kit (unmodified)
├── test_locally.py           # lecturer starter kit (unmodified)
├── submit_agent.py           # lecturer starter kit (unmodified)
├── README.md                  # lecturer starter kit (unmodified)
├── RL_Trading_Arena_Project_Spec.docx  # lecturer starter kit (unmodified)
├── requirements.txt           # numpy, matplotlib
├── experiments/                # all analysis code (matplotlib allowed here)
│   ├── common.py                  # shared paths/seeds/CSV+figure helpers
│   ├── mdp_common.py               # Phase 2 shared helpers (load agent_mdp.py, logged training/eval)
│   ├── bandit_variants.py          # Phase 1 bandit algorithm variants
│   ├── compare_bandit.py           # Phase 1: score + plot all variants
│   ├── bandit_robustness.py        # Phase 1: 30-unseen-seed robustness check
│   ├── compare_q_vs_sarsa.py       # Phase 2: SARSA vs Q-learning, fair comparison, policies
│   ├── train_vs_test.py            # Phase 2: train-seed vs held-out vs fresh-unseen scoring
│   └── tune_mdp.py                 # Phase 2: validation-based hyperparameter grid search
├── results/
│   ├── tables/                 # every CSV these scripts produce
│   └── figures/                # every PNG these scripts produce
└── report/
    └── notes.md                # working findings, written up as each script ran
```

## Reproducing everything, in order

Run from the project root. Each script is independent once the ones before
it in this list have been run (none of them depend on another script's
*output files* -- they just happen to be listed in the order the project
was actually built, and later ones reuse earlier ones' code via imports).

```bash
# Sanity checks (lecturer starter kit, unmodified)
python3 trading_env.py
python3 bandit_env.py
python3 eval_harness.py
python3 test_locally.py agent_bandit.py bandit   # expect score = 1.3260
python3 test_locally.py agent_mdp.py mdp         # expect score = 0.0471

# Phase 1 (bandit) analysis
python3 experiments/compare_bandit.py
python3 experiments/bandit_robustness.py

# Phase 2 (MDP) analysis
python3 experiments/compare_q_vs_sarsa.py
python3 experiments/train_vs_test.py
python3 experiments/tune_mdp.py
```

### Approximate runtime (reference machine: this dev environment)

| Script | Approx. runtime | What it does |
|---|---|---|
| `trading_env.py` / `bandit_env.py` | < 1s | smoke test |
| `test_locally.py` (either phase) | < 5s | one harness run |
| `eval_harness.py` | < 5s | scores all baseline agents |
| `experiments/compare_bandit.py` | ~30-60s | scores 14 bandit variants x 5 seeds, both pull-by-pull (for plots) and via the harness; writes `bandit_scores.csv` + 4 figures |
| `experiments/bandit_robustness.py` | ~20-40s | scores 9 bandit agents x 30 unseen seeds; writes `bandit_robustness.csv` |
| `experiments/compare_q_vs_sarsa.py` | ~2-3 min | trains SARSA/Q-learning (as-submitted + 2 fair-comparison settings) x 10 agent-RNG seeds, plus 2 baselines, plus a 10-seed policy-stability check; writes `q_vs_sarsa.csv`, `policy_*.csv`, `mdp_learning_curves.png`, `mdp_policies.png` |
| `experiments/train_vs_test.py` | ~20-40s | trains 4 agents once each, evaluates each on 4 seed sets (50-1300 episodes total); writes `train_vs_test.csv` + 2 figures |
| `experiments/tune_mdp.py` | ~5 min | 72-config x 3-agent-RNG-seed grid search (216 training runs) + 2 one-off official-harness checks; writes `mdp_tuning.csv` + figure |

None of these scripts modify `agent_bandit.py`, `agent_mdp.py`, or any
file in the lecturer's starter kit.

## Where each table/figure comes from

| File | Produced by |
|---|---|
| `results/tables/bandit_scores.csv` | `experiments/compare_bandit.py` |
| `results/figures/bandit_cumulative_reward.png` / `bandit_arm_choices.png` | `experiments/compare_bandit.py` |
| `results/figures/bandit_cumulative_reward_main.png` / `bandit_arm_choices_main.png` | `experiments/compare_bandit.py` |
| `results/tables/bandit_robustness.csv` | `experiments/bandit_robustness.py` |
| `results/tables/q_vs_sarsa.csv` | `experiments/compare_q_vs_sarsa.py` |
| `results/tables/policy_sarsa.csv` / `policy_qlearning.csv` | `experiments/compare_q_vs_sarsa.py` |
| `results/figures/mdp_learning_curves.png` / `mdp_policies.png` | `experiments/compare_q_vs_sarsa.py` |
| `results/tables/train_vs_test.csv` | `experiments/train_vs_test.py` |
| `results/figures/train_vs_test.png` / `train_vs_test_excess.png` | `experiments/train_vs_test.py` |
| `results/tables/mdp_tuning.csv` | `experiments/tune_mdp.py` |
| `results/figures/mdp_tuning_decay.png` | `experiments/tune_mdp.py` |

`report/notes.md` has the write-up and interpretation for all of the
above, organized by phase, plus a "Report outline" section mapping each
piece of analysis to the final report's requirements (spec Section 8).
