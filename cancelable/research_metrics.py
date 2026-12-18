"""Research estimators with explicit sampling units and attack-specific scope."""
import numpy as np

from .metrics import roc


def rate_interval(successes, trials):
    """Wilson 95% interval for a finite attack experiment, not a security bound."""
    if trials < 1 or not 0 <= successes <= trials:
        raise ValueError("Need a valid nonempty binomial experiment.")
    z = 1.959963984540054
    p = successes / trials
    denominator = 1 + z*z/trials
    center = (p + z*z/(2*trials)) / denominator
    radius = z*np.sqrt(p*(1-p)/trials + z*z/(4*trials*trials)) / denominator
    return [max(0.0, float(center-radius)), min(1.0, float(center+radius))]


def linkability(mated, nonmated, bins=32):
    """Discrete histogram estimate of Gomez-Barrero et al.'s D_sys, omega=1.

    Fixed [0,1] bins; no smoothing or fitting to the evaluation labels. This is
    specific to the supplied linkage function. Finite histograms have bias.
    """
    mated, nonmated = np.asarray(mated), np.asarray(nonmated)
    if (not len(mated) or not len(nonmated) or bins < 2
            or not np.isfinite(np.r_[mated, nonmated]).all()
            or np.min(np.r_[mated, nonmated]) < 0 or np.max(np.r_[mated, nonmated]) > 1):
        raise ValueError("Linkage scores must be nonempty and in [0,1].")
    pm, edges = np.histogram(mated, bins=bins, range=(0, 1))
    pn, _ = np.histogram(nonmated, bins=edges)
    pm, pn = pm / len(mated), pn / len(nonmated)
    local = np.divide(pm-pn, pm+pn, out=np.zeros_like(pm), where=pm+pn > 0).clip(0, 1)
    scores = np.r_[mated, nonmated]
    targets = np.r_[np.ones(len(mated)), np.zeros(len(nonmated))]
    _, far, tar = roc(scores, targets)
    index = int(np.argmin(np.abs(far-(1-tar))))
    auc = float(np.trapezoid(tar, far))
    return {"d_sys": float(pm @ local), "roc_auc": auc,
            "orientation_free_auc": max(auc, 1-auc),
            "eer": float((far[index]+1-tar[index])/2),
            "mated_comparisons": len(mated), "nonmated_comparisons": len(nonmated),
            "bins": bins, "omega": 1, "bin_edges": edges.tolist(),
            "local_linkability": local.tolist(), "mated_mass": pm.tolist(), "nonmated_mass": pn.tolist()}


def fit_linkage_attacker(features, targets, iterations=400):
    """Class-balanced logistic attacker, fitted exclusively on training fingers."""
    x, y = np.asarray(features, dtype=float), np.asarray(targets, dtype=float)
    if x.ndim != 2 or y.shape != (len(x),) or set(np.unique(y)) != {0, 1}:
        raise ValueError("Linkage training needs both classes and a feature matrix.")
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    design = np.column_stack(((x-mean)/scale, np.ones(len(x))))
    weights = np.zeros(design.shape[1])
    balance = np.where(y == 1, 0.5/(y == 1).sum(), 0.5/(y == 0).sum())
    for _ in range(iterations):
        prediction = 1/(1+np.exp(-(design @ weights).clip(-35, 35)))
        gradient = design.T @ ((prediction-y)*balance)
        gradient[:-1] += 0.01*weights[:-1]
        weights -= 0.1*gradient
    return {"mean": mean.tolist(), "scale": scale.tolist(), "weights": weights.tolist(),
            "iterations": iterations, "training_class_balance": "equal total class weight"}


def linkage_predictions(attacker, features):
    x = (np.asarray(features)-np.asarray(attacker["mean"])) / np.asarray(attacker["scale"])
    logits = np.column_stack((x, np.ones(len(x)))) @ np.asarray(attacker["weights"])
    return 1/(1+np.exp(-logits.clip(-35, 35)))


def _weighted_rates(scores, targets, weights, threshold):
    order = np.argsort(-scores, kind="stable")
    s, y, w = scores[order], targets[order], weights[order]
    ends = np.r_[np.flatnonzero(np.diff(s)), len(s)-1]
    positives, negatives = np.sum(w*y), np.sum(w*(1-y))
    if positives == 0 or negatives == 0:
        return None
    tar = np.r_[0, np.cumsum(w*y)[ends]/positives]
    far = np.r_[0, np.cumsum(w*(1-y))[ends]/negatives]
    index = int(np.argmin(np.abs(far-(1-tar))))
    predicted = scores >= threshold
    return {"eer": float((far[index]+1-tar[index])/2),
            "far": float(np.sum(weights*predicted*(1-targets))/negatives),
            "tar": float(np.sum(weights*predicted*targets)/positives)}


def paired_bootstrap(protected, original, targets, claims, probes, threshold, original_threshold,
                     repetitions=200, seed=42):
    """Identity-weighted, paired percentile bootstrap with fixed validation thresholds.

    Genuine comparisons receive one identity multiplicity; nonmated comparisons
    receive the product for their claim/probe identities. All key trials and
    impressions travel together. Intervals are conditional on model/selection.
    """
    if repetitions < 20:
        raise ValueError("Use at least 20 identity bootstrap repetitions.")
    protected, original = np.asarray(protected), np.asarray(original)
    targets, claims, probes = np.asarray(targets), np.asarray(claims), np.asarray(probes)
    subjects = np.unique(np.r_[claims, probes])
    if len(subjects) < 3:
        raise ValueError("Bootstrap requires at least three test fingers.")
    ci, pi = np.searchsorted(subjects, claims), np.searchsorted(subjects, probes)
    rng, samples = np.random.default_rng(seed), []
    for _ in range(repetitions):
        counts = rng.multinomial(len(subjects), np.full(len(subjects), 1/len(subjects)))
        weights = np.where(targets == 1, counts[ci], counts[ci]*counts[pi])
        p = _weighted_rates(protected, targets, weights, threshold)
        b = _weighted_rates(original, targets, weights, original_threshold)
        if p is not None and b is not None:
            samples.append([p["eer"], p["far"], p["tar"], p["eer"]-b["eer"], b["tar"]-p["tar"]])
    if len(samples) < repetitions*0.8:
        raise ValueError("Too few valid identity bootstrap samples.")
    intervals = np.quantile(samples, [0.025, 0.975], axis=0).T.tolist()
    return {"method": "paired identity-weighted percentile bootstrap; 95% intervals",
            "unit": "finger identity, shared across claim/probe roles and all impressions/key trials",
            "requested_repetitions": repetitions, "valid_repetitions": len(samples),
            "test_identities": len(subjects), "seed": seed,
            "intervals": dict(zip(("protected_eer", "protected_far", "protected_tar", "eer_increase", "tar_drop"), intervals)),
            "scope": "Conditional on this fitted model, validation-selected settings and fixed thresholds; not a population guarantee."}
