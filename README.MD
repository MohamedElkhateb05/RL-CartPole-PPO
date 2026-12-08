# ⚖️ CartPole-v1 Reinforcement Learning Benchmark (PPO vs. DQN)

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-CartPole--v1-0081A5?style=for-the-badge&logo=openai&logoColor=white)
![Stable Baselines3](https://img.shields.io/badge/Stable--Baselines3-PPO%20%26%20DQN-4B0082?style=for-the-badge)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

A comparative Deep Reinforcement Learning implementation benchmarking **Proximal Policy Optimization (`PPO`)** against **Deep Q-Network (`DQN`)** using Multi-Layer Perceptron policies (`MlpPolicy`) on the classic **CartPole-v1** control environment.

---

## 🛠️ Tech Stack & Skills Demonstrated
- **Deep Reinforcement Learning:** On-policy actor-critic (`PPO`) vs. off-policy value-based (`DQN`) algorithms with `MlpPolicy`.
- **Environment & Training Engineering:** Gymnasium (`CartPole-v1`), vectorized environments (`DummyVecEnv`), automated checkpointing via `EvalCallback`, and early stopping via `StopTrainingOnRewardThreshold`.
- **Experiment Tracking & Persistence:** TensorBoard event log extraction (`EventAccumulator`), Matplotlib multi-run comparative visualization, and serialized `.zip` model checkpoints (`Training/Models`).

---
```mermaid
flowchart LR
    A[CartPole-v1] --> B[DummyVecEnv]
    B --> C[PPO with MlpPolicy]
    B --> D[DQN with MlpPolicy]

    C --> E[Plain PPO: train 20k timesteps]
    E --> F[evaluate_policy, 10 episodes<br/>500.0 ± 0.0]

    C --> G[PPO_3: EvalCallback<br/>eval_freq=10000<br/>StopTrainingOnRewardThreshold 190]
    G --> H[Stopped at 10,000 timesteps]
    H --> I[Evaluation result<br/>408.00 ± 117.74]

    D --> J[Train 20k timesteps]
    J --> K[evaluate_policy<br/>9.3 ± 0.64]

    F --> L[PPO vs PPO_3 vs DQN comparison]
    I --> L
    K --> L
```

## 📊 Training & Evaluation Results

| Metric / Stage | Configuration / Details | Result |
| :--- | :--- | :--- |
| **PPO Training (`PPO_1` & `PPO_2`)** | `PPO("MlpPolicy")`, `20,000` timesteps | Value loss stabilized around **39–53** |
| **PPO Early Stopping (`PPO_3`)** | `PPO("MlpPolicy")` + `EvalCallback` (`eval_freq=10000`) | **408.0** `eval/mean_reward` (stopped early at **10,000** steps) |
| **DQN Baseline (`DQN_1`)** | `DQN("MlpPolicy")`, default hyperparameters, `20,000` timesteps | **9.3** `eval/mean_reward` (TD loss converged near **0.01**) |
| **Key Takeaway** | On-policy vs. Off-policy sample efficiency within 20k steps | **PPO** solved CartPole within 10k steps, whereas **DQN** requires smaller `target_update_interval` and longer exploration to converge |

### 📈 Training Progression
![Training Curves](assets/training_curves.png)

### 🏆 Evaluation Results
![Evaluation Results](assets/evaluation_results.png)

---

## 📂 Repository Structure

```text
Code/
├── Main Course_RL.ipynb                 # Training, TensorBoard log parsing & evaluation notebook
├── Training/
│   ├── Logs/                         # TensorBoard event logs
│   │   ├── PPO_1/
│   │   ├── PPO_2/
│   │   ├── PPO_3/
│   │   └── DQN_1/
│   └── Models/                       # Saved Stable-Baselines3 checkpoints
│       ├── PPO_CartPole.zip
│       ├── best_model.zip
│       └── DQN_model.zip
└── README.md
