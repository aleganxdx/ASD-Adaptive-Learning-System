# Experiment G — Cross-Dataset Comparison (FER2013 + KDEF + JAFFE; RAF-DB Pending)

| Model | FER2013 Acc (Dev) | FER2013 F1 (Dev) | KDEF Acc (Dev) | KDEF F1 (Dev) | JAFFE G3-A Acc (Ext) | JAFFE G3-A F1 (Ext) | JAFFE G3-B E2E Acc | Mean CPU Latency | Equal-Domain Mean Acc | Equal-Domain Mean F1 | Worst-Domain Acc | Worst-Domain F1 | RAF-DB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Production CNN | 73.43% | 0.7170 | 74.33% | 0.7090 | 58.20% | 0.5467 | 63.93% | 15.18 ms | 68.65% | 0.6576 | 58.20% | 0.5467 | Pending |
| `residual_cnn_sad_boost` | 73.70% | 0.7201 | 68.66% | 0.6635 | 54.10% | 0.4822 | 57.38% | — | 65.49% | 0.6219 | 54.10% | 0.4822 | Pending |
| D2: `residual_cnn_l2` | 74.46% | 0.7285 | 71.64% | 0.6821 | 50.82% | 0.4607 | 56.56% | 15.96 ms | 65.64% | 0.6238 | 50.82% | 0.4607 | Pending |
| E1: `kdef_residual_cnn_ft` | 62.66% | 0.6003 | 93.73% | 0.9368 | 63.93% | 0.6077 | 59.84% | — | 73.44% | 0.7149 | 62.66% | 0.6003 | Pending |
| F1: `joint_fer_kdef_natural` | 73.83% | 0.7205 | 94.03% | 0.9398 | 50.82% | 0.4582 | 57.38% | — | 72.89% | 0.7062 | 50.82% | 0.4582 | Pending |
| **F2: `joint_fer_kdef_75_25`** | **74.31%** | **0.7254** | 93.73% | 0.9373 | **60.66%** | **0.5866** | 59.84% | **15.25 ms** | **76.23%** | **0.7498** | **60.66%** | **0.5866** | Pending |
| F3: `joint_fer_kdef_50_50` | 73.23% | 0.7135 | **94.93%** | **0.9491** | 58.20% | 0.5308 | 59.02% | 15.51 ms | 75.45% | 0.7311 | 58.20% | 0.5308 | Pending |

> **Notes**:
> - `Equal-Domain Mean Acc/F1` and `Worst-Domain Acc/F1` are custom cross-domain summary metrics across `(FER2013, KDEF, JAFFE G3-A)` — not standard benchmark accuracy.
> - JAFFE contains only 122 4-class images across 10 Japanese female posers; RAF-DB remains pending institutional approval.
