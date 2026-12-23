#!/usr/bin/env python3
"""Draw the paper's figures and write its data tables from the committed CSVs.

    python paper/scripts/make_assets.py

Reads docs/simulation/*.csv and paper/generated/alignment_ablation.csv.
Writes paper/figures/*.pdf and paper/generated/*.tex.  No number in the
figures or generated tables is typed by hand.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

PAPER = Path(__file__).resolve().parents[1]
SIM = PAPER.parent / "docs" / "simulation"
FIG, GEN = PAPER / "figures", PAPER / "generated"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
RAMP = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#9dc8f7", "#519ced", "#2370cd", "#0f4a96"])

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "legend.frameon": False, "axes.axisbelow": True,
})

PATIENTS = [6, 10, 20, 40]
SENS = ("track3", "context_sensitivity", "sign_flip_vs_shuffled")
ALIGN = ("track3", "directional_alignment", "within_patient_permutation")
CLASS = ("track3", "class_correspondence", "category_permutation")
SPEC = ("track3", "context_specificity", "patient_swap")
OLD_SPEC = ("track3", "context_specificity", "mean_alignment_sign_flip")
ALIGN_PC = ("track1", "directional_alignment", "per_class_permutation_bh")
BRIER = ("track1", "brier_improvement", "per_class_sign_flip_bh")

REJ = pd.read_csv(SIM / "rejection_rates.csv")


def rates(test, scenario, effect=0.0, items=10, sd=0.3, row_sd=0.0) -> np.ndarray:
    """Rejection rate at each number of patients."""
    t, e, n = test
    q = REJ[(REJ.track == t) & (REJ.endpoint == e) & (REJ.test == n) & (REJ.scenario == scenario)
            & np.isclose(REJ.effect, effect) & (REJ.items_per_patient == items)
            & np.isclose(REJ.model_patient_sd, sd) & np.isclose(REJ.row_sd, row_sd)]
    q = q.set_index("n_patients").rejection_rate
    assert list(q.index) == PATIENTS, (test, scenario, effect, items, sd, list(q.index))
    return q.to_numpy()


def patients_axis(ax) -> None:
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks(PATIENTS, [str(p) for p in PATIENTS])
    ax.set_xlim(5.3, 46)
    ax.set_xlabel("Patients")


def save(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03, metadata={"CreationDate": None})
    plt.close(fig)


def fig_fingerprint() -> None:
    cols = [(SENS, "Context\nsensitivity"), (ALIGN, "Directional\nalignment"),
            (ALIGN_PC, "Directional\nalignment\n(per category)"), (CLASS, "Class\ncorrespondence"),
            (SPEC, "Context\nspecificity"), (BRIER, "Brier\nimprovement\n(per category)")]
    rows = [("unrelated", 0.0, "Unrelated"), ("aligned", 0.5, "Aligned"),
            ("nonspecific", 0.5, "Non-specific"), ("partial", 0.5, "Partial"),
            ("attenuated", 0.25, "Attenuated"),
            ("attenuated_nonspecific", 0.25, "Attenuated\nnon-specific")]
    m = np.array([[rates(t, s, e, items=30)[PATIENTS.index(20)] for t, _ in cols] for s, e, _ in rows])
    fig, ax = plt.subplots(figsize=(6.3, 2.9))
    ax.pcolormesh(np.arange(len(cols) + 1), np.arange(len(rows) + 1), m, cmap=RAMP, vmin=0, vmax=1,
                  edgecolors="white", linewidth=2)
    for i in range(len(rows)):
        for j in range(len(cols)):
            ax.text(j + .5, i + .5, f2(m[i, j]), ha="center", va="center", fontsize=8.5,
                    color="white" if m[i, j] > .55 else INK)
    ax.set_xticks(np.arange(len(cols)) + .5, [c for _, c in cols])
    ax.set_yticks(np.arange(len(rows)) + .5, [r for *_, r in rows])
    ax.xaxis.tick_top()
    ax.invert_yaxis()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, "fingerprint")


def fig_false_positives() -> None:
    q = REJ[(REJ.scenario == "unrelated")]
    tests = [
        (SENS, "Context sensitivity"), (ALIGN, "Directional alignment, pooled"),
        (ALIGN_PC, "Directional alignment, per category"), (CLASS, "Class correspondence"),
        (SPEC, "Context specificity"), (BRIER, "Brier improvement, per category"), None,
        (("track3", "context_specificity", "cell_level_t_test"), "Context specificity, cell-level t-test"),
        (("track1", "directional_alignment", "cmh_sign_flip_vs_half"), "Pooled agreement against 0.5"),
        (("track1", "directional_alignment", "cmh_asymptotic"), "Mantel–Haenszel, asymptotic"),
        (("track1", "directional_alignment", "per_class_binomial_bh"), "Per-category binomial against 0.5"),
    ]
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    ax.axvspan(0, 0.05, color="#f3f3f3", lw=0)
    ax.axvline(0.05, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ticks = []
    for y, item in enumerate(tests):
        if item is None:
            continue
        (t, e, n), label = item
        v = q[(q.track == t) & (q.endpoint == e) & (q.test == n)].rejection_rate.to_numpy()
        assert v.size == 28
        color = BLUE if y < 6 else ORANGE
        ax.plot(v, np.full(v.size, y), "o", ms=4.2, color=color, mec="white", mew=0.4, alpha=.85)
        ticks.append((y, label))
    ax.set_yticks([y for y, _ in ticks], [l for _, l in ticks])
    ax.set_ylim(len(tests) - .4, -.6)
    ax.set_xlim(-.008, .56)
    ax.set_xticks([0, .05, .1, .2, .3, .4, .5])
    ax.grid(axis="x", color=GRID, lw=.6)
    ax.tick_params(length=0)
    ax.set_xlabel(r"False-positive rate at $\alpha$ = 0.05")
    ax.text(.555, 2.5, "Protocol tests", ha="right", va="center", fontsize=8, fontweight="bold")
    ax.text(.555, 6.0, "Alternatives", ha="right", va="center", fontsize=8, fontweight="bold")
    save(fig, "false_positives")


def fig_power() -> None:
    lines = [(ALIGN, BLUE, "o", "Directional alignment"), (SPEC, ORANGE, "s", "Context specificity"),
             (ALIGN_PC, AQUA, "^", "Directional alignment, per category")]
    fig, axes = plt.subplots(1, 4, figsize=(6.5, 2.05), sharey=True)
    for ax, (d, items) in zip(axes, [(.25, 10), (.25, 30), (.5, 10), (.5, 30)]):
        ax.axhline(.8, color=MUTED, lw=.7, ls=(0, (4, 3)))
        for t, c, mk, lab in lines:
            ax.plot(PATIENTS, rates(t, "aligned", d, items), color=c, marker=mk, ms=4.5, lw=1.6,
                    mec="white", mew=.5, label=lab, clip_on=False)
        patients_axis(ax)
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", color=GRID, lw=.6)
        ax.set_title(f"$d$ = {d}, {items} items")
    axes[0].set_ylabel("Power")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(.5, -.1))
    fig.tight_layout(w_pad=.8, rect=(0, .02, 1, 1))
    save(fig, "power")


def fig_magnitude() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.05), sharey=True)
    for ax, a in zip(axes, (.05, .1, .25)):
        ax.axhline(.05, color=MUTED, lw=.7, ls=(0, (4, 3)))
        for t, c, mk, lab in ((OLD_SPEC, ORANGE, "s", "Difference in mean alignment (magnitude)"),
                              (SPEC, BLUE, "o", "Difference in sign agreement (protocol)")):
            ax.plot(PATIENTS, rates(t, "attenuated_nonspecific", a, 30), color=c, marker=mk, ms=4.5,
                    lw=1.6, mec="white", mew=.5, label=lab, clip_on=False)
        patients_axis(ax)
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", color=GRID, lw=.6)
        ax.set_title(f"$a$ = {a}")
    axes[0].set_ylabel("False-positive rate")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(.5, -.1))
    fig.tight_layout(w_pad=1, rect=(0, .02, 1, 1))
    save(fig, "magnitude")


def fig_coverage() -> None:
    d = pd.read_csv(SIM / "ci_methods" / "summary.csv")
    d = d[(d.quantity == "context_specificity_difference") & np.isclose(d.model_patient_sd, .3)
          & (d.items_per_patient == 10)]
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.1))
    for m, c, mk, lab in (("percentile", ORANGE, "s", "Percentile"),
                          ("bootstrap_se_t", BLUE, "o", "$t$ with bootstrap SE (protocol)")):
        s = d[d.method == m].sort_values("n_patients")
        axes[0].plot(s.n_patients, s.coverage, color=c, marker=mk, ms=4.5, lw=1.6, mec="white", mew=.5, label=lab)
        axes[1].plot(s.n_patients, s.mean_width, color=c, marker=mk, ms=4.5, lw=1.6, mec="white", mew=.5)
    axes[0].axhline(.95, color=MUTED, lw=.7, ls=(0, (4, 3)))
    axes[0].set_ylim(.85, .97)
    axes[0].set_ylabel("Coverage of 95% CI")
    axes[1].set_ylim(0, None)
    axes[1].set_ylabel("Mean width")
    for ax in axes:
        patients_axis(ax)
        ax.grid(axis="y", color=GRID, lw=.6)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(.5, -.09))
    fig.tight_layout(w_pad=1.5, rect=(0, .02, 1, 1))
    save(fig, "coverage")


def f2(x: float) -> str:
    return f"{x + 1e-9:.2f}"  # rates are multiples of 0.005: round halves up


def table_power() -> None:
    rows = []
    for test, lab, scen, effs, sym in (
            (ALIGN, "Directional alignment, pooled", "aligned", (.25, .5), "d"),
            (SPEC, "Context specificity", "aligned", (.25, .5), "d"),
            (CLASS, "Class correspondence", "aligned", (.25, .5), "d"),
            (ALIGN_PC, "Directional alignment, per category", "aligned", (.25, .5), "d"),
            (BRIER, "Brier improvement, per category", "aligned", (.25, .5), "d"),
            (SENS, "Context sensitivity", "attenuated", (.05, .1, .25), "a")):
        for i, e in enumerate(effs):
            v = [f2(x) for n in (10, 30) for x in rates(test, scen, e, n)]
            rows.append(f"{lab if i == 0 else ''} & ${sym}={e:g}$ & " + " & ".join(v) + r" \\")
        rows.append(r"\addlinespace")
    (GEN / "power_rows.tex").write_text("\n".join(rows[:-1]) + "\n")


def table_sample_size() -> None:
    def smallest(v):
        ok = [p for p, x in zip(PATIENTS, v) if x >= .8]
        return str(ok[0]) if ok else r"$>$40"
    rows = []
    for test, lab in ((ALIGN, "Directional alignment, pooled"), (SPEC, "Context specificity"),
                      (CLASS, "Class correspondence"), (ALIGN_PC, "Directional alignment, per category"),
                      (BRIER, "Brier improvement, per category")):
        cells = [smallest(rates(test, "aligned", d, n)) for d in (.25, .5) for n in (10, 30)]
        rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
    (GEN / "sample_size_rows.tex").write_text("\n".join(rows) + "\n")


def table_ablation() -> None:
    d = pd.read_csv(GEN / "alignment_ablation.csv")
    labels = {
        "zeros_as_disagreement": "Unchanged scores count as disagreement; permutation null",
        "moved_vs_half": "Moved cells only; sign-flip test against 0.5",
        "moved_permutation": "Moved cells only; permutation null",
        "moved_studentized": "Moved cells only; studentized permutation null (protocol)",
    }
    rows = [f"{lab} & " + " & ".join(f"{x:.3f}" for x in d.sort_values('n_patients')[k]) + r" \\"
            for k, lab in labels.items()]
    (GEN / "ablation_rows.tex").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    GEN.mkdir(exist_ok=True)
    for f in (fig_fingerprint, fig_false_positives, fig_power, fig_magnitude, fig_coverage,
              table_power, table_sample_size, table_ablation):
        f()
    print("wrote", *sorted(p.name for p in (*FIG.iterdir(), *GEN.iterdir())))
