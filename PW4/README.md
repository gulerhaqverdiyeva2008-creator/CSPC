# PW4 - Supervised and Unsupervised Machine Learning

Reproduce: conda activate cspc && snakemake --cores 1

## Session A (Concrete, UCI 165)
- 1030 -> 1005 rows (25 dups removed, 0 NA). Linear R2: train 0.6099, test 0.5802.
- Poly deg 3 best (test R2 0.8813); deg 4 overfits (test R2 -4.2061).
- KNN (K=7): scaled acc 0.8358, F1 0.7660; K=9: acc 0.7960. DecisionTree (depth=5): acc 0.8458, F1 0.7891, root age <= 42.00.
- Top features: cement, age, superplastic.

## Session B (Wine)
- Raw PCA PC1: 99.81% (proline scale). Scaled PCA: 8 PCs for 90%, PC1+PC2 = 55.41%.
- K-Means (k=3, sizes 65/51/62): agreement scaled_all 0.9663, scaled_PC1_PC2 0.9663, raw 0.7022. Bonus KNN(5) acc: 0.9333.

## Snakemake B7
1. -n dry-run 2. rm -rf data results && --cores 1 rebuilds 3. re-run nothing to do 4. session_a rerun only.
- **A6 5-split & Bonus A:** KNN(7) accuracies across `random_state` 0..4 are `[0.801, 0.8507, 0.8209, 0.8358, 0.806]` (spread `0.0497`). Bonus A linear test R2: `log(age)` = `0.8037`, `log(age) + w/b` = `0.8064` (8 features vs polynomial deg 3 `0.8813` with 164 features; domain features capture most of the gain far more compactly).
