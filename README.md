# MCTS-Perturbation

This repository contains the core learning code for our paper [**Robust Decision-Making for Autonomous Vehicles Based on Monte Carlo Tree Search Under Adversarial Perturbations**](https://doi.org/10.1109/TVT.2026.3735034), published in *IEEE Transactions on Vehicular Technology* (TVT, 2026).

## Overview

How much should a vehicle's decision change when its observations change slightly? We train an adversary to find small, bounded changes to the observation that shift the policy's action probabilities. The agent learns to favor high-value actions while limiting that shift, measured by the Jensen–Shannon divergence. The resulting policy provides action priors for Monte Carlo tree search (MCTS).

[**MCTS-Perturbation.py**](./MCTS-Perturbation.py) implements the agent, adversarial training, and the interface for expanding search nodes. Running the full experiments also requires a driving simulator, a tree search loop, and training and evaluation scripts. These components are outside the scope of this release.

## Related work and code

### OARL · IEEE Transactions on Intelligent Vehicles

Our simulation environment and approach to adversarial observation perturbations draw on [**OARL**](https://github.com/TMIS-Turbo/OARL) and the accompanying paper by Xiangkun He, Haohan Yang, Zhongxu Hu, and Chen Lv.

> [**Robust Lane Change Decision Making for Autonomous Vehicles: An Observation Adversarial Reinforcement Learning Approach**](https://doi.org/10.1109/TIV.2022.3165178)  
> *IEEE Transactions on Intelligent Vehicles*, vol. 8, no. 1, pp. 184–193, 2023.

We recommend this paper to readers studying how observation errors affect lane changes. It shows how to use Bayesian optimization to find perturbations that challenge a driving policy. See the [simulation environment](https://github.com/TMIS-Turbo/OARL/tree/master/Environment) and [OARL implementation](https://github.com/TMIS-Turbo/OARL/blob/master/oarl.py) for details.

### Monte Carlo tree search

For a practical example of how a search tree uses policy priors, see [junxiaosong/AlphaZero_Gomoku](https://github.com/junxiaosong/AlphaZero_Gomoku). Its [MCTS implementation](https://github.com/junxiaosong/AlphaZero_Gomoku/blob/master/mcts_alphaZero.py) illustrates node selection, expansion, and value backup. For driving, the simulator must supply the state transitions, rewards, and termination conditions.

## Source guide

| Component | Where to start |
| --- | --- |
| Action probabilities and value estimates | [`ActorNet` and `CriticNet`](./MCTS-Perturbation.py#L17-L39) |
| Bounded observation perturbations | [`AdversaryNet`](./MCTS-Perturbation.py#L40-L53) |
| Policy divergence and perturbed observations | [`Agent.js_divergence` and `generate_optimal_perturbation`](./MCTS-Perturbation.py#L111-L131) |
| Action priors for tree expansion | [`Agent.policy_expand`](./MCTS-Perturbation.py#L155-L160) |
| Adversary, actor, and critic updates | [`Agent.train_model`](./MCTS-Perturbation.py#L175) |

## Quick start

Install the Python dependencies and run the example from the repository root.

```bash
python -m pip install numpy torch
```

The example uses an untrained agent and a synthetic observation to compare action priors before and after a perturbation. The dimensions and perturbation bound are illustrative.

```python
import runpy
import numpy as np

Agent = runpy.run_path("MCTS-Perturbation.py")["Agent"]
agent = Agent(state_dim=4, action_dim=3, action_numb=3, alpha=0.05)

state = np.array([0.2, 0.4, 0.6, 0.8], dtype=np.float32)
perturbed = agent.apply_adversarial_perturbation(state)

print("Original priors:", list(agent.policy_expand(state)))
print("Perturbed priors:", list(agent.policy_expand(perturbed)))
```

Each pair contains an action index and its prior probability. In this example, `action_dim` and `action_numb` match so that `policy_expand` returns all three actions.

## Citation

If you use this code in your research, please cite our paper.

```bibtex
@article{hu2026robust,
  title   = {Robust Decision-Making for Autonomous Vehicles Based on {Monte Carlo Tree Search} Under Adversarial Perturbations},
  author  = {Hu, Xingyu and Han, Ye and Zhu, Zhehui and Weng, Songyu and Yang, Mingfei and Zhang, Lijun},
  journal = {IEEE Transactions on Vehicular Technology},
  year    = {2026},
  doi     = {10.1109/TVT.2026.3735034}
}
```
