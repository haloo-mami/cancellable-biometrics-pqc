"""Create report figures from the checked, saved research evidence.

Run from any directory with the project's environment. This script does not
rerun experiments or change metrics. PNG files are rendered at 240 dpi and SVG
files retain vector geometry and editable text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
os.environ["MPLCONFIGDIR"] = str(ROOT / "reports" / ".render-work" / "matplotlib")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np


NAVY = "#17334d"
TEAL = "#168586"
ORANGE = "#c27a24"
INK = "#23384b"
MUTED = "#526678"
GRID = "#dfe6ec"
LIGHT = "#edf5f7"
PAPER = "#ffffff"
LABELS = {
    "FVC2004DB2A_embeddings": "FVC2004 DB2A",
    "FVC2004DB3A_EMBEDDING": "FVC2004 DB3A",
    "NIST_SD4_embeddings": "NIST SD4 subset",
}


def checked_evidence(manifest_path: Path, run_root: Path) -> list[dict]:
    """Use verified summary values and refuse changed underlying JSON files."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest["datasets"]
    for entry in entries:
        for name in ("performance.json", "unlinkability.json", "non-invertibility.json", "revocability.json"):
            path = run_root / entry["dataset"] / name
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != entry["inputs"][name]:
                raise ValueError(f"Saved evidence differs from the verification manifest: {path}")
        original = json.loads((run_root / entry["dataset"] / "performance.json").read_text(encoding="utf-8"))
        if original["protected"]["eer"] != entry["protected"]["eer"]:
            raise ValueError(f"Protected EER mismatch for {entry['dataset']}")
    return entries


def style_axes(ax):
    ax.set_facecolor(PAPER)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#adbbc7")
    ax.tick_params(colors=INK, labelsize=11)
    ax.set_axisbelow(True)


def save_figure(fig, output: Path, stem: str):
    for extension in ("png", "svg"):
        destination = output / f"{stem}.{extension}"
        fig.savefig(destination, dpi=240, facecolor=PAPER, bbox_inches="tight", pad_inches=0.14)
        print(destination.relative_to(ROOT) if destination.is_relative_to(ROOT) else destination)
    plt.close(fig)


def add_box(ax, x, y, w, h, title, subtitle="", color=LIGHT, edge=TEAL, fontsize=11):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                           linewidth=1.3, edgecolor=edge, facecolor=color)
    ax.add_patch(patch)
    ax.text(x+w/2, y+h*0.66 if subtitle else y+h/2, title, ha="center", va="center",
            fontsize=fontsize, color=INK, weight="bold", linespacing=1.3)
    if subtitle:
        ax.text(x+w/2, y+h*0.29, subtitle, ha="center", va="center", fontsize=fontsize-1,
                color=MUTED, linespacing=1.28)
    return patch


def arrow(ax, start, end, color=MUTED, connectionstyle="arc3,rad=0"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13,
                                linewidth=1.4, color=color, connectionstyle=connectionstyle,
                                shrinkA=4, shrinkB=4))


def pipeline(output):
    fig, ax = plt.subplots(figsize=(15, 9.0))
    fig.subplots_adjust(left=0.025, right=0.975, top=0.965, bottom=0.07)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    fig.suptitle("Fingerprint template protection: workflow and evidence", x=0.04, ha="left",
                 fontsize=19, color=NAVY, weight="bold")
    fig.text(0.04, 0.935, "Frozen embeddings are supplied; image capture and feature extraction are outside this project.",
             color=MUTED, fontsize=11)
    xs = [0.01, 0.26, 0.51, 0.76]
    w = 0.22
    for x, title, sub in zip(xs,
                            ["1  Validate inputs", "2  Split finger identities", "3  Fit on training data", "4  Select on validation"],
                            ["512 features; normalize\nLabels currently inferred",
                             "70 / 15 / 15 fingers\nTrain / validation / test",
                             "128-dimensional PCA\nOptional keyed diffusion",
                             "12 feature/sketch settings\nThreshold at target FAR"]):
        add_box(ax, x, 0.76, w, 0.15, title, sub)
    for i in range(3):
        arrow(ax, (xs[i]+w, 0.835), (xs[i+1], 0.835))
    ax.text(0.01, 0.705, "Enrollment and query processing", color=NAVY, fontsize=12, weight="bold")
    runtime = [
        (0.01, "5  Enrollment centroid", "3 distinct impressions\nUnit-normalized average"),
        (0.26, "6  Selected features", "Embedding, PCA, or diffusion\nSame transform for probes"),
        (0.51, "7  Keyed binary sketch", "Random hyperplanes\nSmall discrete blocks"),
        (0.76, "8  HMAC-SHA256 tags", "Independent local tag seed\nExternal-secret derivation"),
    ]
    for x, title, sub in runtime:
        add_box(ax, x, 0.49, w, 0.15, title, sub)
    for i in range(3):
        arrow(ax, (xs[i]+w, 0.565), (xs[i+1], 0.565))
    arrow(ax, (0.87, 0.76), (0.87, 0.675))
    ax.text(0.62, 0.69, "fixed policy", ha="center", color=MUTED, fontsize=10)
    arrow(ax, (0.87, 0.675), (0.37, 0.675))
    arrow(ax, (0.37, 0.675), (0.37, 0.64))
    add_box(ax, 0.01, 0.285, 0.22, 0.135, "9  Stored payload", "Tags + random context\nNo embedding or raw codes")
    add_box(ax, 0.26, 0.285, 0.34, 0.135, "10  Challenge-authenticated verification",
            "Single-use challenge; active version\nEqual-tag fraction compared with threshold")
    add_box(ax, 0.65, 0.285, 0.33, 0.135, "External secret remains protected",
            "Privacy also assumes KDF/PRF security\nNo tagger oracle or process compromise",
            color="#fff4e6", edge=ORANGE)
    arrow(ax, (0.87, 0.49), (0.87, 0.455))
    arrow(ax, (0.87, 0.455), (0.12, 0.455))
    arrow(ax, (0.12, 0.455), (0.12, 0.42))
    arrow(ax, (0.23, 0.352), (0.26, 0.352))
    arrow(ax, (0.815, 0.42), (0.87, 0.49), color=ORANGE)
    ax.text(0.01, 0.23, "Four separate evaluations", color=NAVY, fontsize=12, weight="bold")
    evaluation_titles = ["Non-invertibility", "Revocability", "Unlinkability", "Performance"]
    evaluation_subtitles = ["Withheld / full-secret\nattack endpoints",
                            "Renewal, stale versions\nand replay checks",
                            "Cross-application / renewal\nSelected attacker AUC",
                            "Paired EER / FAR / TAR\nIdentity-bootstrap intervals"]
    for x, title, sub in zip(xs, evaluation_titles, evaluation_subtitles):
        add_box(ax, x, 0.035, w, 0.14, title, sub, color="#f4f6f8", edge="#8fa1b1")
    arrow(ax, (0.43, 0.285), (0.43, 0.205))
    ax.plot([0.12, 0.87], [0.205, 0.205], color=MUTED, linewidth=1)
    for x in xs:
        arrow(ax, (x+w/2, 0.205), (x+w/2, 0.175))
    fig.text(0.04, 0.025, "Conditional template privacy; full-secret accepted-substitute resistance failed in the recorded experiments.",
             color=MUTED, fontsize=11)
    save_figure(fig, output, "pipeline")


def recognition(entries, output):
    labels = [LABELS[e["dataset"]] for e in entries]
    positions = np.arange(len(entries))
    original = np.array([e["original"]["eer"] for e in entries])*100
    protected = np.array([e["protected"]["eer"] for e in entries])*100
    delta = np.array([e["eer_change"] for e in entries])*100
    bounds = np.array([e["intervals"]["eer_increase"] for e in entries])*100
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2), gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.subplots_adjust(left=0.065, right=0.98, bottom=0.24, top=0.81, wspace=0.36)
    fig.suptitle("Recognition accuracy and uncertainty", x=0.045, ha="left", fontsize=19, color=NAVY, weight="bold")
    fig.text(0.045, 0.90, "Held-out finger identities; the baseline and protected system use the same enrollment/probe comparisons.",
             fontsize=11, color=MUTED)
    left, right = axes
    for ax in axes:
        style_axes(ax)
    a = left.bar(positions-0.19, original, 0.36, label="Original embedding", color=NAVY)
    b = left.bar(positions+0.19, protected, 0.36, label="Protected template", color=TEAL)
    for bars in (a, b):
        left.bar_label(bars, fmt="%.2f", padding=4, fontsize=11, color=INK)
    left.set_xticks(positions, labels)
    left.tick_params(axis="x", labelsize=10)
    left.set_ylabel("Equal-error rate (%)", fontsize=12, color=INK)
    left.set_ylim(0, 6.4)
    left.grid(axis="y", color=GRID)
    left.set_title("Observed EER — lower is better", loc="left", fontsize=12, pad=14, color=NAVY)
    left.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.03, -0.24), ncol=2, fontsize=10)
    right.axvline(0, color="#8798a6", linewidth=1.2, linestyle=":")
    right.axvline(1, color=ORANGE, linewidth=1.6, linestyle="--", label="+1 pp tolerance")
    right.errorbar(delta, positions, xerr=np.vstack((delta-bounds[:, 0], bounds[:, 1]-delta)),
                   fmt="o", color=TEAL, ecolor=TEAL, elinewidth=2.2, capsize=5, markersize=8)
    for i, (point, interval) in enumerate(zip(delta, bounds)):
        right.text(point, i-0.20, f"{point:+.2f}  [{interval[0]:+.2f}, {interval[1]:+.2f}]",
                   ha="center", va="center", color=INK, fontsize=10)
    right.set_yticks(positions, ["DB2A", "DB3A", "SD4"])
    right.invert_yaxis()
    right.set_ylim(2.55, -0.6)
    right.set_xlim(-3.6, 5.0)
    right.set_xlabel("Protected EER − original EER (percentage points)", fontsize=11, color=INK)
    right.set_title("Paired EER change with conditional 95% interval", loc="left", fontsize=12, pad=14, color=NAVY)
    right.grid(axis="x", color=GRID)
    right.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.02, -0.24), fontsize=10)
    fig.text(0.045, 0.06, "Intervals: 200 paired identity-bootstrap repetitions; fixed fitted models, selected settings, and validation thresholds.",
             fontsize=10.5, color=MUTED)
    fig.text(0.045, 0.025, "All three interval upper bounds exceed the +1 pp margin; population non-inferiority is not established. Identity labels remain unverified.",
             fontsize=10.5, color=MUTED)
    save_figure(fig, output, "recognition")


def linkage(entries, output):
    fig, ax = plt.subplots(figsize=(12, 5.5))
    fig.subplots_adjust(left=0.18, right=0.96, bottom=0.27, top=0.78)
    fig.suptitle("Template-only linkage: validation-selected attackers", x=0.045, ha="left", fontsize=18, color=NAVY, weight="bold")
    fig.text(0.045, 0.865, "Attack family and score orientation are fixed using validation identities before evaluation on test identities.",
             fontsize=11, color=MUTED)
    style_axes(ax)
    y = np.arange(len(entries))
    ax.axvline(0.5, color=ORANGE, linewidth=1.8, linestyle="--", label="Chance reference (AUC = 0.5)")
    for relation, offset, color, marker, label in [
        ("cross_application", -0.12, NAVY, "o", "Across applications"),
        ("cross_renewal", 0.12, TEAL, "s", "Across renewal versions"),
    ]:
        values = [e["linkage"][relation]["auc"] for e in entries]
        ax.scatter(values, y+offset, s=90, marker=marker, color=color, label=label, zorder=3)
        for value, ypos in zip(values, y+offset):
            ax.annotate(f"{value:.3f}", (value, ypos), xytext=(8, -1), textcoords="offset points",
                        ha="left", va="center", fontsize=11, color=color)
    ax.set_yticks(y, [LABELS[e["dataset"]] for e in entries])
    ax.set_ylim(2.5, -0.5)
    ax.set_xlim(0.4, 0.64)
    ax.set_xlabel("Test ROC AUC of the validation-selected linkage attacker", fontsize=12, color=INK)
    ax.grid(axis="x", color=GRID)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.17, -0.30), ncol=3, fontsize=10)
    fig.text(0.045, 0.06, "Each relationship: 45 mated and 630 nonmated test comparisons, from 15 test fingers over three randomized trials.",
             fontsize=10.5, color=MUTED)
    fig.text(0.045, 0.025, "Near-chance observations concern the tested attack family. No equivalence test or general empirical unlinkability proof is claimed.",
             fontsize=10.5, color=MUTED)
    save_figure(fig, output, "linkage")


def threat_outcomes(entries, output):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.975, bottom=0.26, top=0.76, wspace=0.16)
    fig.suptitle("Compromise experiments use different success endpoints", x=0.045, ha="left", fontsize=19, color=NAVY, weight="bold")
    fig.text(0.045, 0.89, "The withheld-secret test and full-secret attack answer separate questions; their success rates are not directly comparable.",
             fontsize=11, color=MUTED)
    datasets = np.arange(len(entries))
    fields = [("local_complete_decode_successes", "local_targets", TEAL,
               "External secret withheld", "Endpoint: complete sketch decoded using local seed"),
              ("full_secret_successes", "full_secret_targets", ORANGE,
               "All effective secrets exposed", "Endpoint: substitute embedding accepted by matcher")]
    for ax, (success_field, count_field, color, title, endpoint) in zip(axes, fields):
        style_axes(ax)
        counts = np.array([e[count_field] for e in entries])
        successes = np.array([e[success_field] for e in entries])
        rates = successes/counts*100
        ax.bar(datasets, rates, width=0.55, color=color, zorder=3)
        ax.scatter(datasets[rates == 0], np.zeros(np.sum(rates == 0)), s=70, color=color, zorder=5, clip_on=False)
        for x, total, passed, rate in zip(datasets, counts, successes, rates):
            ax.text(x, rate+4, f"{passed}/{total}", ha="center", color=INK, fontsize=13, weight="bold")
        ax.set_xticks(datasets, ["DB2A", "DB3A", "SD4"])
        ax.set_ylim(0, 117)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", color=GRID)
        ax.set_title(title, loc="left", fontsize=13, color=NAVY, pad=35)
        ax.text(0, 1.045, endpoint, transform=ax.transAxes, color=MUTED, fontsize=10.5, va="bottom")
    axes[0].set_ylabel("Success on the stated endpoint (%)", fontsize=12, color=INK)
    fig.text(0.045, 0.125, "Withheld secret: 0/15 complete decodes per dataset; individual recovered-block counts were not logged.",
             fontsize=11, color=MUTED)
    fig.text(0.045, 0.08, "Full secret: 15/15 accepted substitutes per dataset; three restarts × 150 updates per target (95% Wilson interval: 79.6–100%).",
             fontsize=11, color=MUTED)
    fig.text(0.045, 0.035, "Accepted substitutes do not demonstrate exact original embedding recovery or physical fingerprint reconstruction; image reconstruction was not tested.",
             fontsize=10.5, color=MUTED)
    save_figure(fig, output, "threat_outcomes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT/"paper"/"verification_manifest.json")
    parser.add_argument("--run-root", type=Path, default=ROOT/"runs-research-20261017")
    parser.add_argument("--output", type=Path, default=ROOT/"reports"/"figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.labelcolor": INK,
                         "text.color": INK, "svg.fonttype": "none", "figure.facecolor": PAPER,
                         "savefig.facecolor": PAPER, "axes.titleweight": "normal"})
    evidence = checked_evidence(args.manifest, args.run_root)
    pipeline(args.output)
    recognition(evidence, args.output)
    linkage(evidence, args.output)
    threat_outcomes(evidence, args.output)


if __name__ == "__main__":
    main()
