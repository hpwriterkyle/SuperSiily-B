# lovo_Spark_report

Synthetic twins are evaluation fixtures, not evidence of real-world SOTA accuracy.

| Mode | Model | F1 | ROC-AUC | FPR | Frame IoU | Beats random F1 |
|---|---|---:|---:|---:|---:|---|
| calibrated_5s | CANQwenModel | 0.9933 | 0.9989 | 0.0049 | 0.7834 | True |
| calibrated_5s | RandomBaseline | 0.3748 | 0.5107 | 0.4942 | 0.2373 | False |
| calibrated_5s | StatEntropyIDS | 0.8111 | 0.7836 | 0.0467 | 0.5954 | True |
| calibrated_5s | ResCNNBiLSTMIDS | 0.5153 | 0.9389 | 0.8161 | 0.4499 | True |
| calibrated_5s | PureCANTransformerIDS | 0.6677 | 0.9585 | 0.4319 | 0.8361 | True |

calibrated_5s random analytical references: `{"roc_auc": 0.5, "coinflip_f1": 0.754015215553677, "prevalence_matched_f1": 0.30257801899592945}`

| cold_start_0s | CANQwenModel | 0.7517 | 0.9081 | 0.0039 | 0.4376 | True |
| cold_start_0s | RandomBaseline | 0.3748 | 0.5107 | 0.4942 | 0.2373 | False |
| cold_start_0s | StatEntropyIDS | 0.5858 | 0.7043 | 0.0029 | 0.3016 | True |
| cold_start_0s | ResCNNBiLSTMIDS | 0.5186 | 0.9333 | 0.8054 | 0.4787 | True |
| cold_start_0s | PureCANTransformerIDS | 0.6636 | 0.9712 | 0.4241 | 0.7660 | True |

cold_start_0s random analytical references: `{"roc_auc": 0.5, "coinflip_f1": 0.754015215553677, "prevalence_matched_f1": 0.30257801899592945}`

