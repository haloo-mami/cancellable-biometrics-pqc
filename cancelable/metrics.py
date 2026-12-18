import numpy as np


def pair_scores(z, identities):
    i, j = np.triu_indices(len(z), k=1)
    scores = (z @ z.T)[i, j].astype(np.float64)
    targets = (identities[i] == identities[j]).astype(np.int64)
    return scores, targets


def roc(scores, targets):
    scores, targets = np.asarray(scores), np.asarray(targets)
    positive, negative = targets.sum(), (1-targets).sum()
    if positive == 0 or negative == 0:
        raise ValueError("ROC needs genuine and impostor pairs.")
    order = np.argsort(-scores, kind="stable")
    ordered, labels = scores[order], targets[order]
    ends = np.r_[np.flatnonzero(np.diff(ordered)), len(ordered)-1]
    tp = np.cumsum(labels)[ends]
    fp = (ends+1)-tp
    thresholds = np.r_[np.nextafter(float(ordered[0]), np.inf), ordered[ends]]
    return thresholds, np.r_[0, fp/negative], np.r_[0, tp/positive]


def calibrate(scores, targets, target_far=None):
    thresholds, far, tar = roc(scores, targets)
    if target_far is None:
        index = int(np.argmin(np.abs(far - (1-tar))))
    else:
        if not 0 <= target_far <= 1:
            raise ValueError("target FAR must be between zero and one.")
        # Lowest threshold that still satisfies the empirical FAR constraint.
        valid = np.flatnonzero(far <= target_far)
        index = int(valid[-1])
    return float(thresholds[index])


def describe(scores, targets, threshold):
    scores, targets = np.asarray(scores), np.asarray(targets).astype(bool)
    predicted = scores >= threshold
    tp = int((predicted & targets).sum())
    fp = int((predicted & ~targets).sum())
    fn = int((~predicted & targets).sum())
    tn = int((~predicted & ~targets).sum())
    _, fpr, tpr = roc(scores, targets.astype(int))
    eer_index = int(np.argmin(np.abs(fpr-(1-tpr))))
    return {"eer": float((fpr[eer_index]+1-tpr[eer_index])/2),
            "roc_auc": float(np.trapezoid(tpr, fpr)), "threshold": float(threshold),
            "far": fp/(fp+tn), "frr": fn/(fn+tp), "tar": tp/(tp+fn),
            "f1": 2*tp/max(1, 2*tp+fp+fn), "genuine_pairs": tp+fn,
            "impostor_pairs": fp+tn, "far_resolution": 1/(fp+tn),
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}}


def entropy(z, bins=50, value_range=(-1, 1)):
    values = []
    for column in z.T:
        counts, _ = np.histogram(column, bins=bins, range=value_range)
        p = counts[counts > 0] / max(1, counts.sum())
        values.append(float(-(p*np.log2(p)).sum()))
    return float(np.mean(values))
