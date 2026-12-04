# Experiment K Comparison Tables

## 1. Knowledge Tracing (ASSISTments 2009–2010 Test Set: 44,589 interactions, 604 unseen students)
| Model | Accuracy | AUROC (95% Student CI) | Log Loss | Brier Score | ECE |
|---|---:|---|---:|---:|---:|
| K-BKT0: Global correctness | 66.81% | 0.5000 [0.5000, 0.5000] | 0.6358 | 0.2219 | 0.0101 |
| K-BKT1: Skill correctness | 67.66% | 0.6258 [0.6126, 0.6372] | 0.6127 | 0.2114 | 0.0105 |
| K-BKT2: Student history | 69.76% | 0.6689 [0.6501, 0.6867] | 0.5912 | 0.2015 | 0.0230 |
| K-BKT3: Existing production BKT | 61.37% | 0.6430 [0.6300, 0.6544] | 0.6489 | 0.2272 | 0.1335 |
| K-BKT4: Fitted global BKT | 70.71% | 0.6839 [0.6681, 0.7005] | 0.5838 | 0.1983 | 0.0268 |
| **K-BKT5: Skill-specific BKT** | **71.57%** | **0.7192 [0.7044, 0.7363]** | **0.5636** | **0.1903** | **0.0093** |
| K-BKT6: PFA Logistic | 70.90% | 0.7073 [0.6923, 0.7241] | 0.5712 | 0.1935 | 0.0128 |

## 2. Stationary Bandit Simulation (`separated_4_arms`, 100 seeds × 500 decisions)
| Policy | Mean Reward | Cumulative Reward | Pseudo-Regret | Optimal Arm | Decision Latency |
|---|---:|---:|---:|---:|---:|
| Random | 0.5347 | 267.35 | 131.06 | 25.09% | 0.00056 ms |
| Greedy | 0.6160 | 307.99 | 91.17 | 35.94% | 0.00328 ms |
| Epsilon-Greedy (`0.10`) | 0.7479 | 373.93 | 24.84 | 79.97% | 0.00319 ms |
| UCB1 | 0.7100 | 355.02 | 42.01 | 67.14% | 0.00525 ms |
| **Thompson Sampling** | **0.7767** | **388.35** | **12.87** | **89.13%** | 0.01003 ms |

## 3. Simulated Learner Progression (`logistic_irt`, 40 synthetic learners × 45 steps)
| Policy | Final Latent Mastery | Mastery Gain | Topic Coverage | Repetition Rate | Difficulty Oscillation |
|---|---:|---:|---:|---:|---:|
| Random eligible | 0.6769 | +0.4835 | 100.0% | 0.00% | 0.2216 |
| Existing production (Angry bias) | 0.4873 | +0.2939 | 63.33% | 0.00% | 0.0000 |
| Standard Thompson Sampling | 0.6217 | +0.4282 | 100.0% | 0.00% | 0.1080 |
| **Mastery-constrained Thompson** | **0.6871** | **+0.4937** | **100.0%** | **0.00%** | **0.0227** |
| **Contextual assistance variant** | **0.6871** | **+0.4937** | **100.0%** | **0.00%** | **0.0227** |
