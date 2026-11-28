"""
agent_mdp.py  --  PHASE 2 (Q-learning / SARSA)
===============================================
Lecture 5: Model-Free Control

One file, two algorithms. Change USE_SARSA below to switch:
    USE_SARSA = False  -> Q-learning (off-policy, uses max Q of next state)
    USE_SARSA = True   -> SARSA      (on-policy,  uses the action we REALLY take next)

Improvements over the baseline (QLearningReferenceAgent):
    1. Epsilon starts at 1.0 (fully random) and DECAYS after every episode
       -> lots of exploration early, mostly greedy later.
    2. Smaller alpha (rewards are tiny and noisy, so learn slowly and stably).
    3. Higher gamma (0.99) -> agent cares about the whole 60-day episode.
    4. Epsilon = 0 during evaluation (set_eval_mode).

Run:  python test_locally.py agent_mdp.py mdp
"""

import numpy as np
from agent_base import MDPAgent

USE_SARSA = True   # <-- True = SARSA, False = Q-learning


class Agent(MDPAgent):

    def __init__(self, n_states, n_actions):
        super().__init__(n_states, n_actions)

        # ---- hyperparameters (try changing these!) ----
        if USE_SARSA:
            self.alpha = 0.02     # learning rate
        else:
            self.alpha = 0.05
        self.gamma = 0.99         # discount factor (how much we care about the future)
        self.epsilon = 1.0        # start fully exploring
        self.epsilon_min = 0.05 if USE_SARSA else 0.1   # never go below this while training
        self.epsilon_decay = 0.995                      # multiply epsilon by this after each episode

        # ---- the "brain": Q-table, 30 states x 3 actions, all zeros ----
        self.Q = np.zeros((n_states, n_actions))

        self.rng = np.random.default_rng()
        self.is_eval = False

        # SARSA only: the next action we already chose inside update()
        self.next_action = None

    # ------------------------------------------------------------------
    def choose_action(self, state):
        """Epsilon-greedy action selection (Lecture 5, slide 16)."""
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))   # explore
        return int(np.argmax(self.Q[state]))                    # exploit

    # ------------------------------------------------------------------
    def start_episode(self):
        """Called by the harness at the start of every training episode."""
        self.next_action = None   # new episode -> forget the old 'next action'
        # NOTE: do NOT reset self.Q here! Learning must continue across episodes.

    # ------------------------------------------------------------------
    def act(self, state) -> int:
        """Harness asks: what do you do in this state?"""

        # SARSA: we already picked A' in the previous update() -> use exactly that.
        # (Lecture 5 slide 31: "don't choose A' twice")
        if USE_SARSA and self.next_action is not None and not self.is_eval:
            action = self.next_action
            self.next_action = None
            return action

        return self.choose_action(state)

    # ------------------------------------------------------------------
    def update(self, state, action, reward, next_state, done) -> None:
        """Update Q-table after one step."""

        if done:
            # Episode finished -> no future, target is just the reward.
            # (next_state is None here, so we must not use it!)
            target = reward

            # end of episode -> reduce exploration a bit
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        elif USE_SARSA:
            # SARSA target: R + gamma * Q(S', A')  where A' is what we WILL do next
            self.next_action = self.choose_action(next_state)
            target = reward + self.gamma * self.Q[next_state, self.next_action]

        else:
            # Q-learning target: R + gamma * max_a Q(S', a)  (best possible next action)
            target = reward + self.gamma * np.max(self.Q[next_state])

        # Move Q(S,A) a little bit (alpha) towards the target
        td_error = target - self.Q[state, action]
        self.Q[state, action] += self.alpha * td_error

    # ------------------------------------------------------------------
    def set_eval_mode(self, is_eval: bool) -> None:
        """Called once before the 50 test episodes."""
        self.is_eval = is_eval
        if is_eval:
            self.epsilon = 0.0     # no random moves during the test -> pure greedy
