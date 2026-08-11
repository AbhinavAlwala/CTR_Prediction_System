# AdRank CTR Prediction - Benchmark Results

Generated: 2026-08-11 19:58 | Dataset: 1000 synthetic rows | CTR~15.6%

## Model Comparison

| Model | AUC | LogLoss | Gini | KS Stat | Precision | Recall | F1 | Train Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **LR** | 0.4645 | 0.4344 | -0.0710 | 0.0000 | 0.0606 | 0.0645 | 0.0625 | 2.0s |
| **LIGHTGBM** | 0.5009 | 0.4500 | 0.0017 | 0.0588 | 0.0000 | 0.0000 | 0.0000 | 0.24s |

> Models trained on synthetic dataset with 1 000-bucket feature hashing.
> Production results use 50M+ impressions with 1M-bucket hashing (see README).

## Metrics Explained

| Metric | What it Measures |
|--------|-----------------|
| **AUC** | Ranking quality (area under ROC curve) |
| **LogLoss** | Calibrated probability quality |
| **Gini** | 2xAUC - 1; normalized discrimination power |
| **KS Stat** | Max class separation (Kolmogorov-Smirnov) |
| **Precision** | Fraction of predicted clicks that were real |
| **Recall** | Fraction of real clicks correctly predicted |
| **F1** | Harmonic mean of Precision & Recall |

## Optimal Thresholds

### LR
- Optimal threshold (Youden-J): **inf**
- Precision @ threshold: 0.0000
- Recall @ threshold: 0.0000
- F1 @ threshold: 0.0000

### LIGHTGBM
- Optimal threshold (Youden-J): **0.1765**
- Precision @ threshold: 0.1667
- Recall @ threshold: 0.7097
- F1 @ threshold: 0.2699

