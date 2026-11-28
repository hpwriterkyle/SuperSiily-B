# single_dataset_report

Synthetic twins are evaluation fixtures, not evidence of real-world SOTA accuracy.

| Mode | Model | F1 | ROC-AUC | FPR | Frame IoU | Beats random F1 |
|---|---|---:|---:|---:|---:|---|
| single | CANQwenModel | 0.8966 | 0.9570 | 0.0000 | 0.6250 | True |
| single | RandomBaseline | 0.4000 | 0.5410 | 0.5000 | 0.0056 | False |
| single | StatEntropyIDS | 0.8276 | 0.9727 | 0.0312 | 0.6875 | True |
| single | ResCNNBiLSTMIDS | 0.6829 | 0.8447 | 0.3438 | 0.1250 | True |
| single | PureCANTransformerIDS | 0.8966 | 0.9531 | 0.0000 | 0.8125 | True |

single random analytical references: `{"roc_auc": 0.5, "coinflip_f1": 0.8, "prevalence_matched_f1": 0.3333333333333333}`

