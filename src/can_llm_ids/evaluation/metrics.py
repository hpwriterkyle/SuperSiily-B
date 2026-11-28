"""Detection, localization and honest generated-explanation measurements."""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

from ..schema import AlertOutput


def compute_window_metrics(y_true, y_prob, threshold=0.5) -> dict:
    truth, scores = np.asarray(y_true, dtype=bool).ravel(), np.asarray(y_prob, dtype=float).ravel()
    if truth.shape != scores.shape or not len(truth) or not np.isfinite(scores).all():
        raise ValueError("provide equally sized nonempty labels and finite probabilities")
    pred = scores >= threshold
    tp, fp = int((truth & pred).sum()), int((~truth & pred).sum())
    tn, fn = int((~truth & ~pred).sum()), int((truth & ~pred).sum())
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    p = float(truth.mean())
    # The requested reference convention is retained verbatim for comparability.
    random_f1 = 2 * p / (p + .5)
    auc = float(roc_auc_score(truth, scores)) if 0 < p < 1 else None
    return dict(f1=f1, precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn),
        accuracy=(tp + tn) / len(truth), fpr=fp / max(1, fp + tn), tpr=tp / max(1, tp + fn),
        roc_auc=auc, pr_auc=float(average_precision_score(truth, scores)) if p else 0.,
        tp=tp, fp=fp, tn=tn, fn=fn, prevalence=p, random_coinflip_f1=random_f1,
        random_stratified_f1=p, f1_gain_over_random_coinflip=f1 - random_f1,
        auc_gain_over_random=auc - .5 if auc is not None else None)


def compute_frame_localization_metrics(true_frame_masks, pred_frame_scores_or_masks, valid_frame_masks, threshold=0.5):
    tp = fp = fn = 0
    ious = []
    if not (len(true_frame_masks) == len(pred_frame_scores_or_masks) == len(valid_frame_masks)):
        raise ValueError("frame batches must have equal lengths")
    for true, score, valid in zip(true_frame_masks, pred_frame_scores_or_masks, valid_frame_masks):
        true, score, valid = np.asarray(true, bool), np.asarray(score), np.asarray(valid, bool)
        if true.shape != score.shape or true.shape != valid.shape:
            raise ValueError("frame arrays must have matching shapes")
        true, pred = true & valid, (score >= threshold) & valid
        overlap = int((true & pred).sum())
        tp += overlap
        fp += int((~true & pred).sum())
        fn += int((true & ~pred).sum())
        if true.any():
            ious.append(overlap / int((true | pred).sum()))
    return dict(frame_f1=2 * tp / max(1, 2 * tp + fp + fn), frame_precision=tp / max(1, tp + fp),
                frame_recall=tp / max(1, tp + fn), frame_iou=float(np.mean(ious)) if ious else 0.)


def evaluate_explanation_consistency(window, calibrator, prediction):
    valid = bool(prediction.used_llm and not prediction.used_fallback)
    try:
        alert = AlertOutput.model_validate(prediction.alert.model_dump())
        schema = True
    except (ValueError, AttributeError):
        schema = False
        alert = prediction.alert
    indices = alert.anomalous_frame_indices
    bounds = all(0 <= i < len(window) for i in indices)
    ids = bounds and {int(x, 16) for x in alert.target_can_ids} == {int(window.arbitration_ids[i]) for i in indices}
    return dict(used_llm=bool(prediction.used_llm), json_valid=valid, schema_valid=valid and schema,
                index_in_bounds=valid and bounds, target_id_consistent=valid and ids,
                alert_label_matches_truth=valid and alert.alert == bool(window.is_attack.any()))


def select_threshold(y_true, y_prob, target_max_fpr=.005):
    """Sweep exact decision boundaries; never tune on test labels."""
    if not 0 <= target_max_fpr <= 1:
        raise ValueError("target_max_fpr must be in [0, 1]")
    scores = np.asarray(y_prob, float)
    truth = np.asarray(y_true, bool)
    if not scores.size or scores.shape != truth.shape or not np.isfinite(scores).all():
        raise ValueError("invalid threshold calibration arrays")
    order = np.argsort(-scores, kind="stable")
    sorted_scores, labels = scores[order], truth[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(scores) - 1]
    tp = np.r_[0, labels.cumsum()[ends]]
    fp = np.r_[0, (1 - labels).cumsum()[ends]]
    fn = labels.sum() - tp
    f1 = 2 * tp / np.maximum(1, 2 * tp + fp + fn)
    fpr = fp / max(1, (~truth).sum())
    tpr = tp / max(1, truth.sum())
    thresholds = np.r_[np.nextafter(scores.max(), np.inf), sorted_scores[ends]]
    preferred = np.flatnonzero((fpr <= target_max_fpr) & (f1 >= .8))
    pool = preferred if len(preferred) else np.arange(len(thresholds))
    index = max(pool, key=lambda i: (f1[i], tpr[i] - fpr[i], thresholds[i]))
    threshold = float(thresholds[index])
    return threshold, compute_window_metrics(truth, scores, threshold)
