# lovo_Spark_report

Synthetic twins are evaluation fixtures, not evidence of real-world SOTA accuracy.

| Mode | Model | F1 | ROC-AUC | FPR | Frame IoU | Beats random F1 |
|---|---|---:|---:|---:|---:|---|
| calibrated_5s | CANQwenModel | 0.8235 | 0.9529 | 0.0000 | 0.7000 | True |
| calibrated_5s | RandomBaseline | 0.3361 | 0.5147 | 0.4949 | 0.0159 | False |
| calibrated_5s | StatEntropyIDS | 0.8636 | 0.9972 | 0.0000 | 0.5800 | True |
| calibrated_5s | ResCNNBiLSTMIDS | 0.4941 | 0.7952 | 0.1414 | 0.1600 | True |
| calibrated_5s | PureCANTransformerIDS | 0.8889 | 0.9667 | 0.0000 | 0.8000 | True |

calibrated_5s random analytical references: `{"roc_auc": 0.5, "coinflip_f1": 0.8032128514056226, "prevalence_matched_f1": 0.33557046979865773}`

| cold_start_0s | CANQwenModel | 0.7500 | 0.8982 | 0.0000 | 0.5800 | True |
| cold_start_0s | RandomBaseline | 0.3361 | 0.5147 | 0.4949 | 0.0159 | False |
| cold_start_0s | StatEntropyIDS | 0.0392 | 0.8253 | 0.0000 | 0.2000 | False |
| cold_start_0s | ResCNNBiLSTMIDS | 0.4941 | 0.7968 | 0.1414 | 0.1600 | True |
| cold_start_0s | PureCANTransformerIDS | 0.7500 | 0.9051 | 0.0000 | 0.6000 | True |

cold_start_0s random analytical references: `{"roc_auc": 0.5, "coinflip_f1": 0.8032128514056226, "prevalence_matched_f1": 0.33557046979865773}`

