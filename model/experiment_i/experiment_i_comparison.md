# Experiment I Strategy Comparison (`development_eval`: 970 paired CREMA-D clips, 18 speakers)

| Strategy | Accuracy | Macro-F1 | Balanced Accuracy | ECE | Coverage | Fusion Latency |
|---|---:|---:|---:|---:|---:|---:|
| I1: Facial only (`f2`) | 51.75% | 0.5010 | 0.5306 | 0.1280 | 100.0% | 0.0067 ms |
| I2: Vocal only (`h3`) | 79.59% | 0.7923 | 0.7989 | 0.0977 | 100.0% | 0.0081 ms |
| I3: Equal-weight fusion | 82.16% | 0.8194 | 0.8265 | 0.1773 | 100.0% | 0.0083 ms |
| **I4: Confidence-weighted fusion** | **82.27%** | **0.8206** | **0.8275** | 0.1208 | 100.0% | 0.0094 ms |
| I5: Quality-aware fusion | 80.82% | 0.8053 | 0.8136 | 0.1031 | 100.0% | 0.0093 ms |
| I6: Validation-optimised fusion (`w_f=0.5`) | 82.16% | 0.8194 | 0.8265 | 0.1773 | 100.0% | 0.0088 ms |
| Existing production fusion (`fuse_emotion`) | 81.03% | 0.8079 | 0.8148 | — | 100.0% | 0.0000 ms |
