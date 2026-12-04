# Results

Source: final Group 3 notebook saved outputs and submitted prediction CSV.

| Metric | Value |
|---|---:|
| F1 | 0.3583 |
| Precision | 0.3121 |
| Recall | 0.4206 |
| ROC-AUC | 0.7895 |
| Average precision | 0.2952 |
| Brier | 0.0650 |
| Threshold | 0.175 |

The OOF probabilities were also used to learn weights and select the threshold; these are not independent test performance estimates.

The submitted test file contains 2,938 predictions: 309 positive and 2,629 negative. No individual IDs or ground truth are included. The presentation reports a different run/version (F1 0.3601 and 302 positive predictions); it should be labeled accordingly, rather than combined with these results.
