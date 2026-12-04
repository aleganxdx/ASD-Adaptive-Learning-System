# Research Paper Evidence Index (Phase L22)

| Research Claim | Experiment | Primary Evidence Artifact | Key Limitation / Scope |
|---|---|---|---|
| Joint FER2013/KDEF Residual CNN (F2) retains in-the-wild & lab accuracy | F / G | `model/experiment_f/joint_fer_kdef_75_25/evaluation_results.json` | Repeated dev evals; JAFFE external `60.66%` |
| Joint CREMA-D/RAVDESS Wav2Vec2 (H3) improves cross-corpus voice SER | H | `model/experiment_h/comparison_summary.json` | Acted adult speech; 18 CREMA-D / 6 RAVDESS speakers |
| Confidence-weighted multimodal fusion (I4) outperforms unimodal models | I | `model/experiment_i/statistical_comparison.json` | Paired CREMA-D dev eval (`+2.68 pp`, CI `[+0.10, +5.26 pp]`) |
| Canonical engagement removes expression/gaze penalties | J | `model/experiment_j/behavioural_scenario_results.json` | Functional/counterfactual only; DAiSEE/EngageNet blocked |
| BKT equations verified & predictive on real KT benchmark | K | `model/experiment_k/bkt_test_results.json` | ASSISTments math domain (`0.7192` AUROC), not ASD learners |
| Mastery-constrained TS + binary reward avoids emotion-bias stall | K | `model/experiment_k/learner_simulation_results.json` | Synthetic learner simulations, not clinical outcome |
| Full production integration, persistence & runtime stability | L | `model/experiment_l/production_runtime_benchmark.json` | Physical webcam/mic walkthrough pending manual run |
