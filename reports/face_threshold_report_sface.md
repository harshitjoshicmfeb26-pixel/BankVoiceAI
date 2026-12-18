# Face Verification Threshold Evaluation Report

## Run & Dataset Summary

| Metric | Value |
| --- | --- |
| Backend | `sface` |
| Model version | `SFace2021dec+YuNet2023mar@3d708243+3cc26e7f` (rev `3d7082438a6e4551e840c9b2bb60b71e8da4b524 / 3cc26e7f1014a5ee5d74a42acee58bafc9d0a310`) |
| LFW images folder | `C:\Users\HARSH\AI_Work\BankVoiceAI\data\lfw\lfw_home\lfw_funneled` |
| LFW pairs file | `C:\Users\HARSH\AI_Work\BankVoiceAI\data\lfw\lfw_home\pairs.txt` |
| Standard pairs in pairs.txt | 3000 same-person, 3000 different-person |
| Pair limit applied (`--limit`) | None (full dataset) |
| Genuine pairs evaluated / skipped (no face) | 3000 / 0 |
| Impostor pairs evaluated / skipped (no face) | 3000 / 0 |
| Embedding speed | 0.0161s/img |
| Total runtime | 116.68s |

> **Measurement note:** With 3000 evaluated impostor pairs (standard LFW 10_folds has 3,000 different-person pairs), FAR below ~0.1% (~3 false accepts; resolution = 0.0333% per pair) cannot be measured reliably.

## Cosine Similarity Score Distributions

| Set | Count | Min | 5th Pct | Median | 95th Pct | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Genuine (same person) | 3000 | -0.0101 | 0.4544 | 0.6670 | 0.8290 | 0.9527 |
| Impostor (different person) | 3000 | -0.2413 | -0.0620 | 0.0817 | 0.2333 | 0.4122 |

## Key Operating Points

| Operating Point | Threshold | FAR (%) | FRR (%) | False Accepts | False Rejects |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current (`FACE_MATCH_THRESHOLD`) | 0.35 | 0.13% | 1.83% | 4 / 3000 | 55 / 3000 |
| EER (`(FAR+FRR)/2` = 1.02%) | 0.29 | 0.97% | 1.07% | 29 / 3000 | 32 / 3000 |
| Lowest threshold with FAR <= 1.0% | 0.29 | 0.97% | 1.07% | 29 / 3000 | 32 / 3000 |
| Lowest threshold with FAR <= 0.1% | 0.36 | 0.10% | 2.00% | 3 / 3000 | 60 / 3000 |

## Threshold Sweep (Selected Points from 0.00 to 1.00)

| Threshold | FAR (%) | FRR (%) | False Accepts | False Rejects |
| ---: | ---: | ---: | ---: | ---: |
| 0.00 | 82.73% | 0.07% | 2482 | 2 |
| 0.05 | 64.47% | 0.17% | 1934 | 5 |
| 0.10 | 42.10% | 0.37% | 1263 | 11 |
| 0.15 | 23.80% | 0.57% | 714 | 17 |
| 0.20 | 10.13% | 0.80% | 304 | 24 |
| 0.25 | 3.40% | 0.90% | 102 | 27 |
| 0.29 | 0.97% | 1.07% | 29 | 32 |
| 0.30 | 0.73% | 1.13% | 22 | 34 |
| 0.35 | 0.13% | 1.83% | 4 | 55 |
| 0.36 | 0.10% | 2.00% | 3 | 60 |
| 0.40 | 0.03% | 2.90% | 1 | 87 |
| 0.45 | 0.00% | 4.80% | 0 | 144 |
| 0.50 | 0.00% | 8.03% | 0 | 241 |
| 0.55 | 0.00% | 15.67% | 0 | 470 |
| 0.60 | 0.00% | 26.73% | 0 | 802 |
| 0.65 | 0.00% | 44.13% | 0 | 1324 |
| 0.70 | 0.00% | 62.00% | 0 | 1860 |
| 0.75 | 0.00% | 79.30% | 0 | 2379 |
| 0.80 | 0.00% | 90.93% | 0 | 2728 |
| 0.85 | 0.00% | 97.27% | 0 | 2918 |
| 0.90 | 0.00% | 99.43% | 0 | 2983 |
| 0.95 | 0.00% | 99.93% | 0 | 2998 |
| 1.00 | 0.00% | 100.00% | 0 | 3000 |

## Score Distribution Plot

![LFW Face Threshold Scores](face_threshold_scores_sface.png)
