# Two-Player Poker RL Agent

A Reinforcement Learning project developed in Python, focused on building a custom two-player simplified poker environment and evaluating **Policy Iteration** (model-based) against **Q-Learning** (model-free) agents.

Built on top of components from the [RLCard](https://rlcard.org/) library, the project explores agent decision-making under imperfect information, hyperparameter sensitivity across opponent archetypes, and the trade-offs between tailored dynamic programming and model-free learning.

## Environment & Architecture

The environment implements a simplified two-player poker game using a **20-card deck** (ranks `10`, `J`, `Q`, `K`, `A` across suits `S`, `H`, `D`, `C`) with a `0.5` chip ante, `1` chip bet size, and `2` rounds of play.

* **`PokerDealer` & Deck:** Manages deck initialization, shuffling, and dealing cards to players.
* **`PokerJudger`:** Evaluates player hands alongside public cards to determine winners and compute payoffs.
* **`PokerGame`:** Orchestrates game flow, turn order, and state transitions via the `playGame()` loop.
* **Modular Agent Interface:** Designed so any agent type can compete against any other via a unified `step()` interface:
  * `HumanAgent`: Interactive CLI agent displaying hands and public cards, accepting `call`, `fold`, `check`, or `raise`.
  * `PolicyAgent`: Follows an optimal policy derived via Policy Iteration, conditioned on player position (P1/P2) and opponent type.
  * `QLearningAgent`: Learns state-action values via Q-Learning without explicit knowledge of the opponent's policy.
  * `RandomAgent`: Baseline agent selecting uniformly random legal actions.
  * `ThresholdAgent`: Rule-based tight opponent that calls or raises based on hand-rank thresholds.

## Implementation & Experiments

### 1. Policy Iteration (Model-Based)
* Implemented Policy Iteration with two strict convergence controls:
  1. **Policy Evaluation:** Stops when the value function delta falls below threshold $\epsilon$.
  2. **Policy Improvement:** Terminates only when the newly generated policy exactly matches the previous iteration.
* Tuned discount factor ($\gamma$) and convergence threshold ($\epsilon$) for both opponent types and player positions:
  * **vs. Random:** $\gamma = 0.9$, $\epsilon = 10^{-7}$
  * **vs. Threshold:** $\gamma = 0.1$, $\epsilon = 10^{-7}$ (aggressive short-term play exploits the tight opponent's tendency to fold).

### 2. Q-Learning (Model-Free)
* Implemented tabular Q-Learning to learn optimal actions directly from gameplay episodes without modeling the opponent.
* Performed sequential hyperparameter sweeps for learning rate ($\alpha$), discount factor ($\gamma$), and exploration rate ($\epsilon$):
  * **vs. Random (P1 & P2):** $\alpha = 0.1$, $\gamma = 0.99$, $\epsilon = 0$
  * **vs. Threshold (P1):** $\alpha = 0.1$, $\gamma = 0.1$, $\epsilon = 0.05$
  * **vs. Threshold (P2):** $\alpha = 0.5$, $\gamma = 0.5$, $\epsilon = 0.01$

### 3. Performance Evaluation & Results

Both agents were evaluated using cumulative and mean rewards per game against the `Random` and `Threshold` baselines across both seat positions.

| Agent | Position | Opponent | Mean Reward |
| :--- | :---: | :---: | :---: |
| **Policy Iteration** | Player 1 | Random | **0.6235** |
| **Policy Iteration** | Player 1 | Threshold | **0.5923** |
| **Policy Iteration** | Player 2 | Random | **1.0940** |
| **Policy Iteration** | Player 2 | Threshold | **0.6231** |
| **Q-Learning** | Player 1 | Random | 0.3894 |
| **Q-Learning** | Player 1 | Threshold | 0.4901 |
| **Q-Learning** | Player 2 | Random | 0.6814 |
| **Q-Learning** | Player 2 | Threshold | 0.5566 |

#### Key Findings
* **Policy Iteration vs. Q-Learning:** The Policy Iteration agent consistently outperformed Q-Learning across all matchups because it leverages exact policies tailored to each opponent without needing exploration overhead. Q-Learning still achieved positive cumulative rewards across every configuration, demonstrating strong model-free adaptability.
* **Position Advantage (P1 vs. P2):** Both agents achieved noticeably higher rewards as Player 2 against the `Random` opponent, as Player 1 can act twice per round and therefore folds more frequently when acting randomly.
* **Opponent Exploitation:** Against the deterministic `Threshold` agent, lower discount factors ($\gamma = 0.1$) favored aggressive, short-horizon strategies that forced frequent folds.

## Technologies & Concepts

* **Programming Language:** Python
* **Libraries:** RLCard
* **Algorithms:** Policy Iteration, Q-Learning
* **Core Concepts:** Reinforcement Learning, Dynamic Programming, Value Function Convergence, Temporal-Difference Learning, Hyperparameter Tuning, Multi-Agent Evaluation, Object-Oriented Design

## Key Learning Outcomes

* Designing a modular, extensible multi-agent game environment in Python using OOP principles.
* Implementing and verifying convergence for both model-based (Policy Iteration) and model-free (Q-Learning) RL algorithms.
* Analyzing how hyperparameter choices ($\alpha$, $\gamma$, $\epsilon$) directly shape risk tolerance and opponent exploitation.
* Quantifying and comparing agent performance across varying game positions and opponent strategies.
