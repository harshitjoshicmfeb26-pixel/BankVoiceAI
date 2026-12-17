# Face Verification Threshold Evaluation Report

## Run & Dataset Summary

| Metric | Value |
| --- | --- |
| Model version | `Face_Recognition@89cf83c08cbc` (rev `89cf83c08cbcaa44dfa5c0787db2765a7c07afd8`) |
| LFW images folder | `C:\Users\HARSH\AI_Work\BankVoiceAI\data\lfw\lfw_home\lfw_funneled` |
| LFW pairs file | `C:\Users\HARSH\AI_Work\BankVoiceAI\data\lfw\lfw_home\pairs.txt` |
| Standard pairs in pairs.txt | 3000 same-person, 3000 different-person |
| Pair limit applied (`--limit`) | None (full dataset) |
| Genuine pairs evaluated / skipped (no face) | 3000 / 0 |
| Impostor pairs evaluated / skipped (no face) | 2997 / 3 |
| Total runtime | 8369.43s |

> **Measurement note:** With 2997 evaluated impostor pairs (standard LFW 10_folds has 3,000 different-person pairs), FAR below ~0.1% (~3 false accepts; resolution = 0.0334% per pair) cannot be measured reliably.

## Cosine Similarity Score Distributions

| Set | Count | Min | 5th Pct | Median | 95th Pct | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Genuine (same person) | 3000 | 0.0000 | 0.0591 | 0.3631 | 0.7177 | 0.9435 |
| Impostor (different person) | 2997 | 0.0000 | 0.0000 | 0.0091 | 0.1473 | 0.6229 |

## Key Operating Points

| Operating Point | Threshold | FAR (%) | FRR (%) | False Accepts | False Rejects |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current (`FACE_MATCH_THRESHOLD`) | 0.35 | 0.23% | 47.63% | 7 / 2997 | 1429 / 3000 |
| EER (`(FAR+FRR)/2` = 9.34%) | 0.11 | 8.71% | 9.97% | 261 / 2997 | 299 / 3000 |
| Lowest threshold with FAR <= 1.0% | 0.27 | 0.93% | 34.33% | 28 / 2997 | 1030 / 3000 |
| Lowest threshold with FAR <= 0.1% | 0.40 | 0.03% | 55.77% | 1 / 2997 | 1673 / 3000 |

## Threshold Sweep (Selected Points from 0.00 to 1.00)

| Threshold | FAR (%) | FRR (%) | False Accepts | False Rejects |
| ---: | ---: | ---: | ---: | ---: |
| 0.00 | 65.80% | 0.97% | 1972 | 29 |
| 0.05 | 23.49% | 4.53% | 704 | 136 |
| 0.10 | 10.38% | 8.97% | 311 | 269 |
| 0.11 | 8.71% | 9.97% | 261 | 299 |
| 0.15 | 4.90% | 15.27% | 147 | 458 |
| 0.20 | 2.40% | 23.03% | 72 | 691 |
| 0.25 | 1.10% | 31.47% | 33 | 944 |
| 0.27 | 0.93% | 34.33% | 28 | 1030 |
| 0.30 | 0.57% | 39.10% | 17 | 1173 |
| 0.35 | 0.23% | 47.63% | 7 | 1429 |
| 0.40 | 0.03% | 55.77% | 1 | 1673 |
| 0.45 | 0.03% | 64.10% | 1 | 1923 |
| 0.50 | 0.03% | 71.67% | 1 | 2150 |
| 0.55 | 0.03% | 79.20% | 1 | 2376 |
| 0.60 | 0.03% | 85.20% | 1 | 2556 |
| 0.65 | 0.00% | 90.33% | 0 | 2710 |
| 0.70 | 0.00% | 93.87% | 0 | 2816 |
| 0.75 | 0.00% | 96.50% | 0 | 2895 |
| 0.80 | 0.00% | 98.40% | 0 | 2952 |
| 0.85 | 0.00% | 99.40% | 0 | 2982 |
| 0.90 | 0.00% | 99.93% | 0 | 2998 |
| 0.95 | 0.00% | 100.00% | 0 | 3000 |
| 1.00 | 0.00% | 100.00% | 0 | 3000 |

## Score Distribution Plot

![LFW Face Threshold Scores](face_threshold_scores.png)
