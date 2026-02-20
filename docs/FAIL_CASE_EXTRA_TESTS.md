# Extra tests on fail cases (spanorm master run)

---
## 1. Failure type (among failers)

- **Misclassified** (pred wrong side of 0.5): 18 / 19
- **Low confidence** (0.4 ≤ pred ≤ 0.6): 4 / 19
- **Both**: 3
- **Mean pred among failers**: 0.4595 (std 0.2382)
- **Mean pred among OK**: 0.4359

---
## 2. Subgraph agreement

Fraction of subgraphs per graph with prediction in the correct direction (pred > 0.5 for label 1, pred < 0.5 for label 0).

- **Failers**: mean frac_correct = 0.1668 (n=19)
- **OK**: mean frac_correct = 0.9672 (n=28)
- **Interpretation**: Lower frac_correct for failers → subgraphs disagree more; supports attention or learned aggregation.

---
## 3. Graph size (n_nodes, n_edges)

- **Failers**: mean n_nodes = 1900, mean n_edges = 8699
- **OK**: mean n_nodes = 2101, mean n_edges = 10556

→ No strong size difference between fail and OK.

---
## 4. Prediction distribution (failers)

| pred bin | count |
|----------|-------|
| [0.0, 0.2) | 4 |
| [0.2, 0.4) | 5 |
| [0.4, 0.6) | 4 |
| [0.6, 0.8) | 4 |
| [0.8, 1.0) | 2 |

- Failers in [0.4, 0.6] (uncertain): 4 / 19 → Many confidently wrong.

---
## 5. Other worthwhile tests (not run here)

- **Marker-level**: Graph-level mean expression per marker → Wilcoxon/t-test fail vs OK; top markers that differ could guide feature selection or QC.
- **Clinical**: Link graph_id → patient (CPID) → BEST_RESPONSE; check if failers are borderline (e.g. SD) or mislabeled.
- **Embeddings**: Extract GNN graph embeddings; plot fail vs OK in 2D; check if failers sit on class boundary or in OOD region.
- **Leave-one-FOV-out**: Retrain excluding one failing FOV; see if that FOV’s test AUROC improves (suggests outlier or label issue).
- **Aggregation readout**: Compare mean vs max vs median pred for failers; if max is correct but mean wrong → attention over subgraphs may help.