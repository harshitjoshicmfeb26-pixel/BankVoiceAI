# Face Verification Model Comparison (Legacy vs. OpenCV YuNet + SFace)

Side-by-side evaluation on the full LFW `10_folds` standard benchmark (`pairs.txt`: 3,000 same-person + 3,000 different-person full-size RGB images in `lfw_funneled`).

## Side-by-Side Metrics

| Metric | Legacy (`FaceAnalysis`) | OpenCV (`SFaceAnalysis`) |
| --- | --- | --- |
| Model / Version | `Face_Recognition@89cf83c08cbc` (Wide ResNet-101-2 + YOLOv8s-face) | `SFace2021dec+YuNet2023mar@3d708243+3cc26e7f` (SFace + YuNet) |
| Embedding dimension | 512 | 128 |
| Genuine pairs evaluated / skipped | 3,000 / 0 | 3,000 / 0 |
| Impostor pairs evaluated / skipped | 2,997 / 3 | 3,000 / 0 |
| Genuine score (count / min / p5 / median / p95 / max) | 3,000 / 0.0000 / 0.0591 / 0.3631 / 0.7177 / 0.9435 | 3,000 / -0.0101 / 0.4544 / 0.6670 / 0.8290 / 0.9527 |
| Impostor score (count / min / p5 / median / p95 / max) | 2,997 / 0.0000 / 0.0000 / 0.0091 / 0.1473 / 0.6229 | 3,000 / -0.2413 / -0.0620 / 0.0817 / 0.2333 / 0.4122 |
| EER (Equal Error Rate) | 9.34% (FAR=8.71%, FRR=9.97%) | **1.02%** (FAR=0.97%, FRR=1.07%) |
| EER threshold | 0.11 | **0.29** |
| FAR / FRR at 0.35 | FAR=0.23% (7/2,997), FRR=47.63% (1,429/3,000) | FAR=0.13% (4/3,000), **FRR=1.83%** (55/3,000) |
| Lowest threshold with FAR <= 1% | 0.27 (FAR=0.93%, FRR=34.33%) | 0.29 (FAR=0.97%, **FRR=1.07%**) |
| Lowest threshold with FAR <= 0.1% | 0.40 (FAR=0.03%, FRR=55.77%) | **0.36** (FAR=0.10%, **FRR=2.00%**) |
| Embedding throughput (seconds / image) | ~1.1740s/img (`8,369.43s` for 7,129 new imgs, batched CPU) | **0.0161s/img** (`116.68s` for 7,129 new imgs, CPU) |

> **Measurement note:** With ~3,000 impostor pairs, FAR below ~0.1% (~3 false accepts) cannot be measured reliably; discrete step size is ~0.033% per false accept.

## Decision Rule Outcome

- **(a) Lower EER:** `1.02%` (SFace) < `9.34%` (Legacy) — **PASS** (9.2x error reduction).
- **(b) Lower FRR at lowest `FAR <= 0.1%` threshold:** `2.00%` at `t=0.36` (SFace) < `55.77%` at `t=0.40` (Legacy) — **PASS** (27.9x reduction in false rejections at tighter security).
- **Speed:** `0.0161s/img` (~73x faster than batched legacy on CPU, zero skipped faces).

**Decision:** Switch the application backend to `SFaceAnalysis` (`SFace2021dec+YuNet2023mar@3d708243+3cc26e7f`) with `DEFAULT_FACE_MATCH_THRESHOLD = 0.36`.

## Plots & Detailed Reports

- Legacy report: [face_threshold_report.md](face_threshold_report.md) ([score distribution](face_threshold_scores.png))
- SFace report: [face_threshold_report_sface.md](face_threshold_report_sface.md) ([score distribution](face_threshold_scores_sface.png))
