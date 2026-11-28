# single_dataset_report

Synthetic twins are evaluation fixtures, not evidence of real-world SOTA accuracy.

| Mode | Model | F1 | ROC-AUC | FPR | Frame IoU | Beats random F1 |
|---|---|---:|---:|---:|---:|---|
| single | CANQwenModel | 0.9863 | 1.0000 | 0.0000 | 0.9963 | True |
| single | RandomBaseline | 0.3830 | 0.4774 | 0.4958 | 0.2812 | False |
| single | StatEntropyIDS | 0.9770 | 0.9973 | 0.0000 | 0.5822 | True |
| single | ResCNNBiLSTMIDS | 0.9479 | 1.0000 | 0.0000 | 0.9979 | True |
| single | PureCANTransformerIDS | 0.9770 | 1.0000 | 0.0000 | 0.9961 | True |

single random analytical references: `{"roc_auc": 0.5, "coinflip_f1": 0.7803163444639718, "prevalence_matched_f1": 0.31988472622478387}`

