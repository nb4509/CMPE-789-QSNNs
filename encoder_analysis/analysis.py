"""Everything the notebook calls: training, testing, t-SNE, LDA, memory and energy,
and statistical comparison of the input encodings.

In a notebook:
    from analysis import *
    configs = make_configs()                  # 4 encodings x {float32, int4}
    train_all(configs)
    plot_history(configs)
    plot_tsne(configs)
    plot_lda(configs)
    results = cost_table(configs)
    memory, energy = savings_tables(results)  # memory and energy, with savings vs current
    compare_encodings(make_configs(trials=(0, 1, 2)))     # float32 vs int4 per encoding; needs 2+ trials
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score, silhouette_score

from snn import BASE_CONFIG, ENCODERS, get_loaders, load_history, load_model, record, run_name, train
from cost import energy_uj, memory_kb, precision, spike_storage_kb

ENCODINGS = list(ENCODERS)                       # current, rate, latency, delta
CLASS_COLORS = plt.cm.tab10.colors
PRECISION_COLORS = {"fp32": "#519ced", "int4": "#dc7b4e"}          # soft blue, soft orange
RAMPS = {"fp32": ["#84b9f3", "#519ced", "#2370cd", "#1757ac"],     # one shade per encoding
         "int4": ["#e8a182", "#dc7b4e", "#b74c0d", "#973700"]}
INK, INK_2, GRID = "#191919", "#666666", "#d0d0d0"      # GRID: visible but quiet


# ---------------------------------------------------------------------------
# Configs and training
# ---------------------------------------------------------------------------
def make_configs(base=BASE_CONFIG, encodings=ENCODINGS, precisions=(None, 4), trials=(0,)):
    """One config per encoding x precision x trial."""
    return [dict(base, encoding=e, num_bits=b, trial=t) for t in trials for b in precisions for e in encodings]


def train_all(configs):
    """Train every config (resuming any that were interrupted). Returns best accuracy per run."""
    rows = []
    for config in configs:
        history = train(config)
        rows.append({"run": run_name(config), "encoding": config["encoding"], "precision": precision(config),
                     "trial": config["trial"], "epochs": len(history),
                     "best_test_acc": history["test_acc"].max() if len(history) else None})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Spike recordings (cached, so each model is only run once per session)
# ---------------------------------------------------------------------------
_cache = {}


def get_record(config, split="test", n=2000):
    key = (run_name(config), split, n)
    if key not in _cache:
        net = load_model(config)
        if net is None:
            return None
        trainloader, testloader = get_loaders(config, max_train=n, max_test=n, shuffle=False)
        _cache[key] = record(net, trainloader if split == "train" else testloader)
    return _cache[key]


def grid(configs):
    """Configs placed in a grid: one row per precision, one column per encoding (first trial only)."""
    rows = list(dict.fromkeys(precision(c) for c in configs))
    cols = list(dict.fromkeys(c["encoding"] for c in configs))
    cells = {}
    for c in configs:
        cells.setdefault((precision(c), c["encoding"]), c)
    return rows, cols, cells


def label_grid(fig, axes, rows, cols, title):
    for j, name in enumerate(cols):
        axes[0, j].set_title(name.capitalize(), fontsize=12, fontweight="bold", pad=18)
    for i, name in enumerate(rows):
        axes[i, 0].set_ylabel("float32" if name == "fp32" else name, fontsize=12, fontweight="bold")
    handles, labels = next(((h, l) for h, l in (ax.get_legend_handles_labels() for ax in axes.flat) if h), ([], []))
    if handles:
        fig.legend(handles, labels, loc="center right", title="Class", markerscale=4)
    # fig.suptitle(title, fontsize=14, y=1.02)
    fig.tight_layout(rect=(0, 0, 0.94, 1))


def frame(ax, grid="y"):
    """Neat full border and a visible background grid (grid=None for no grid)."""
    ax.set_axisbelow(True)
    if grid:
        ax.grid(True, axis=grid, color=GRID, linewidth=0.8)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color("#7a7a7a")
        ax.spines[side].set_linewidth(0.8)


def save(fig, configs, name):
    """Saves every figure as a PDF (vector graphics, sharp in LaTeX)."""
    os.makedirs(configs[0]["results_dir"], exist_ok=True)
    name = os.path.splitext(name)[0] + ".png"
    fig.savefig(os.path.join(configs[0]["results_dir"], name), bbox_inches="tight")
    plt.show()


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
ENCODING_COLORS = {"current": "#257de0", "rate": "#f47230", "latency": "#00b894", "delta": "#f2a600"}


def plot_history(configs):
    """Test accuracy and training loss per epoch: one line per encoding, the mean over trials,
    with a shaded band of +/- 1 SD across trials. Rows: float32 (solid), int4 (dashed)."""
    from matplotlib.lines import Line2D

    groups = {}
    for config in configs:
        h = load_history(config)
        if h is not None:
            groups.setdefault((config["encoding"], precision(config)), []).append(h)
    precs = [p for p in ("fp32", "int4") if any(k[1] == p for k in groups)]
    encs = [e for e in ENCODINGS if any(k[0] == e for k in groups)]
    line_style = {"fp32": "-", "int4": "--"}

    fig, axes = plt.subplots(len(precs), 2, figsize=(8, 3.2 * len(precs)), squeeze=False,
                             sharex=True, sharey="col")
    for r, prec in enumerate(precs):
        for enc in encs:
            hists = groups.get((enc, prec))
            if not hists:
                continue
            stat = pd.concat(hists).groupby("epoch").agg(["mean", "std"])   # over the trials at each epoch
            color = ENCODING_COLORS.get(enc, "#666666")
            for ax, col in zip(axes[r], ["test_acc", "train_loss"]):
                m, sd = stat[(col, "mean")], stat[(col, "std")].fillna(0)
                ax.plot(stat.index, m, line_style[prec], color=color, linewidth=1.8, zorder=3)
                ax.fill_between(stat.index, m - sd, m + sd, color=color, alpha=0.15, linewidth=0, zorder=2)

        name = "float32" if prec == "fp32" else prec
        axes[r, 0].set_ylabel(f"accuracy (%)", fontsize=10, color=INK)
        axes[r, 1].set_ylabel("loss", fontsize=10, color=INK_2)

    axes[0, 0].set_title("Test accuracy", fontsize=12, color=INK)
    axes[0, 1].set_title("Training loss", fontsize=12, color=INK)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.minorticks_on()
        ax.grid(True, which="major", color="#cfcfcf", linewidth=0.8)
        ax.grid(True, which="minor", color="#e6e6e6", linewidth=0.5)
        ax.tick_params(which="major", direction="out", length=4, width=0.8, color="#7a7a7a",
                       labelsize=9, labelcolor=INK_2, labelbottom=True)
        ax.tick_params(which="minor", direction="out", length=2, width=0.6, color="#9a9a9a")
        for side in ("top", "right", "left", "bottom"):          # full box
            ax.spines[side].set_visible(True)
            ax.spines[side].set_color("#7a7a7a")
            ax.spines[side].set_linewidth(0.8)
    for ax in axes[-1]:
        ax.set_xlabel("Epoch", fontsize=10, color=INK_2)

    handles = [Line2D([], [], color=ENCODING_COLORS[e], linewidth=2.5, label=e.capitalize()) for e in encs]
    handles += [Line2D([], [], color=INK_2, linestyle=line_style[p], linewidth=1.8,
                       label="float32" if p == "fp32" else p) for p in precs]
    fig.legend(handles=handles, loc="upper right", ncol=(len(handles) + 1) // 2, frameon=False, fontsize=9,
               bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))                            # leave room for the legend at the top
    save(fig, configs, "training_curves.png")


def plot_tsne(configs, n=2000):
    """t-SNE of hidden-layer spike rates on the test set. Rows: precision; columns: encoding."""
    rows, cols, cells = grid(configs)
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(3 * len(cols), 3 * len(rows)), squeeze=False)
    for (r, c), config in cells.items():
        ax = axes[rows.index(r), cols.index(c)]
        ax.set_xticks([]); ax.set_yticks([])
        frame(ax, grid=None)
        rec = get_record(config, "test", n)
        if rec is None or rec["hidden_rate"].std() == 0:
            ax.text(0.5, 0.5, "not trained" if rec is None else "no hidden spikes",
                    ha="center", va="center", transform=ax.transAxes, color=INK_2)
            continue
        X, y = rec["hidden_rate"], rec["labels"]
        emb = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(X)
        for k in range(10):
            ax.scatter(emb[y == k, 0], emb[y == k, 1], s=3, color=CLASS_COLORS[k], label=str(k))
        ax.text(0.5, 1.02, f"silhouette {silhouette_score(X, y):.3f}", ha="center", fontsize=9,
                color=INK_2, transform=ax.transAxes)
    label_grid(fig, axes, rows, cols, "t-SNE of hidden-layer spike rates (test set)")
    save(fig, configs, "tsne.png")


def plot_lda(configs, n=5000):
    """LDA of output spike rates: fit on training images, LD1 histograms on test images."""
    rows, cols, cells = grid(configs)
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(4 * len(cols), 3.2 * len(rows)), squeeze=False)
    for (r, c), config in cells.items():
        ax = axes[rows.index(r), cols.index(c)]
        frame(ax, grid="both")
        tr, te = get_record(config, "train", n), get_record(config, "test", n)
        if tr is None:
            ax.text(0.5, 0.5, "not trained", ha="center", va="center", transform=ax.transAxes, color=INK_2)
            continue
        try:
            lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(tr["output_rate"], tr["labels"])
            auc = roc_auc_score(te["labels"], lda.predict_proba(te["output_rate"]), multi_class="ovr")
            ld1 = lda.transform(te["output_rate"])[:, 0]
            bins = np.linspace(ld1.min(), ld1.max(), 40)
            for k in range(10):
                ax.hist(ld1[te["labels"] == k], bins=bins, histtype="step", density=True,
                        color=CLASS_COLORS[k], label=str(k))
            ax.text(0.5, 1.02, f"AUC {auc:.3f}", ha="center", fontsize=9, color=INK_2, transform=ax.transAxes)
            ax.set_xlabel("LD1")
        except Exception as e:           # e.g. a silent output layer
            ax.text(0.5, 0.5, f"LDA failed:\n{e}", ha="center", va="center", fontsize=7, transform=ax.transAxes)
    label_grid(fig, axes, rows, cols, "LDA of output spike rates (fit on train, shown on test)")
    save(fig, configs, "lda.pdf")


# ---------------------------------------------------------------------------
# Memory and energy
# ---------------------------------------------------------------------------
def cost_table(configs, n=2000):
    """Accuracy, spike counts, memory and energy per run, plus a bar chart."""
    rows = []
    for config in configs:
        rec, h = get_record(config, "test", n), load_history(config)
        if rec is None or h is None:
            print(f"{run_name(config)}: not trained, skipping")
            continue
        input_spikes = float(rec["input_spikes"].mean())
        hidden_spikes = float(rec["hidden_rate"].sum(1).mean() * config["num_steps"])
        output_spikes = float(rec["output_rate"].sum(1).mean() * config["num_steps"])
        rows.append({"run": run_name(config), "encoding": config["encoding"], "precision": precision(config),
                     "trial": config["trial"], "best_test_acc": h["test_acc"].max(),
                     "input_spikes": input_spikes, "hidden_spikes": hidden_spikes, "output_spikes": output_spikes,
                     **memory_kb(config), **spike_storage_kb(config, input_spikes, hidden_spikes, output_spikes),
                     **energy_uj(config, input_spikes, hidden_spikes)})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df.attrs["results_dir"] = configs[0]["results_dir"]      # where savings_tables saves its figure
    df.to_csv(os.path.join(configs[0]["results_dir"], "cost.csv"), index=False)

    # chart: mean over trials, grouped by encoding, float32 vs int4
    encs = list(dict.fromkeys(df["encoding"]))
    precs = list(dict.fromkeys(df["precision"]))
    x, w = np.arange(len(encs)), 0.8 / len(precs)
    fig, axes = plt.subplots(1, 4, figsize=(21, 4))
    for ax, col, title, log, fmt in [(axes[0], "best_test_acc", "Best test accuracy (%)", False, "{:.2f}"),
                                     (axes[1], "memory_KB", "Memory: weights, membranes, buffers (KB)", False, "{:,.0f}"),
                                     (axes[2], "spike_storage_KB", "Spike storage per image, event-driven (KB)", False, "{:.2f}"),
                                     (axes[3], "energy_uJ", "Energy per image (µJ, log scale)", True, "{:.3g}")]:
        for i, p in enumerate(precs):
            vals = df[df["precision"] == p].groupby("encoding")[col].mean().reindex(encs).values
            bars = ax.bar(x + (i - (len(precs) - 1) / 2) * w, vals, w * 0.95, color=PRECISION_COLORS.get(p), label=p, zorder=2)
            ax.bar_label(bars, labels=[fmt.format(v) for v in vals], fontsize=8, padding=2,
                         rotation=90 if col == "best_test_acc" else 0)
        ax.set_yscale("log" if log else "linear")
        if col == "best_test_acc":
            ax.set_ylim(0, 115)                  # bars start at zero; the labels carry the differences
        ax.set_xticks(x); ax.set_xticklabels([e.capitalize() for e in encs])
        ax.set_title(title, fontsize=11)
        frame(ax)
    axes[3].legend(frameon=False)
    fig.tight_layout()
    save(fig, configs, "cost.png")
    return df


# ---------------------------------------------------------------------------
# Savings tables and plots: memory and energy
# ---------------------------------------------------------------------------
def _add_difference(df, col, baseline="current"):
    """Adds 'difference vs current (%)': positive = less than current encoding, negative = more."""
    base = df[df["encoding"] == baseline].set_index("precision")[col]
    df[f"difference vs {baseline} (%)"] = (100 * (1 - df[col] / df["precision"].map(base))).round(1)
    return df


def _style(ax, title, ylabel):
    ax.set_title(title, fontsize=11, color=INK)
    ax.set_ylabel(ylabel, fontsize=9, color=INK_2)
    ax.tick_params(direction="out", length=4, width=0.8, color="#7a7a7a", labelsize=9, labelcolor=INK_2)
    frame(ax)


def _bracket(ax, x1, x2, y, y_low, y_text, label, fontsize=None):
    """A bracket from bar x1 to bar x2: legs from y_low up to y, label at y_text."""
    ax.plot([x1, x1, x2, x2], [y_low, y, y, y_low], color=INK, linewidth=1, zorder=3)
    significant = label in ("*", "**", "***")
    size = fontsize or (12 if significant else 9)
    ax.text((x1 + x2) / 2, y_text, label, ha="center", va="bottom", color=INK, zorder=3,
            fontsize=size, fontweight="bold" if significant else "normal")


def savings_tables(results, baseline="current"):
    """Two clean tables from cost_table's output (averaged over trials) and one figure:
      1. memory and 2. energy: float32 vs int4 for each encoding, int4 saving on each bracket
      3. float32 and 4. int4: savings of each encoding against current encoding
    Returns (memory, energy) tables. They hold exactly the numbers drawn on the plot:
    the tables are rounded first and the plot is drawn from the rounded tables."""
    mean = results.groupby(["encoding", "precision"], sort=False).mean(numeric_only=True).reset_index()

    memory = mean[["encoding", "precision", "spike_storage_KB"]].rename(
        columns={"spike_storage_KB": "spike storage (KB)"}).round(2)
    _add_difference(memory, "spike storage (KB)", baseline)

    energy = mean[["encoding", "precision", "fc1_uJ", "fc2_uJ", "neuron_uJ", "energy_uJ"]].rename(
        columns={"fc1_uJ": "first layer (µJ)", "fc2_uJ": "second layer (µJ)",
                 "neuron_uJ": "neurons (µJ)", "energy_uJ": "total (µJ)"}).round(3)
    _add_difference(energy, "total (µJ)", baseline)

    encs = list(dict.fromkeys(mean["encoding"]))
    precs = [p for p in ["fp32", "int4"] if p in set(mean["precision"])]
    x, w = np.arange(len(encs)), 0.38
    fig, axes = plt.subplots(2, 2, figsize=(13, 7))

    # 1 and 2: float32 vs int4 for each encoding
    for ax, table, col, title, unit, log in [
            (axes[0, 0], memory, "spike storage (KB)", "Spike storage per image (event-driven)", "KB", False),
            (axes[0, 1], energy, "total (µJ)", "Energy per image", "µJ (log scale)", True)]:
        vals = {p: table[table.precision == p].set_index("encoding")[col].reindex(encs) for p in precs}
        for i, p in enumerate(precs):
            xs = x + (i - (len(precs) - 1) / 2) * w
            bars = ax.bar(xs, vals[p].values, w * 0.95, color=PRECISION_COLORS[p],
                          label="float32" if p == "fp32" else p, zorder=2)
            ax.bar_label(bars, labels=[(f"{v:.2f}" if not log else f"{v:.3f}") for v in vals[p].values],
                         fontsize=8, padding=2, color=INK)
        top_all = max(v.max() for v in vals.values())
        if log:
            ax.set_yscale("log")
            ax.set_ylim(top=top_all * 40)                 # room for brackets and legend
        else:
            ax.set_ylim(0, top_all * 1.7)
        if len(precs) == 2:
            per_trial = results.assign(**{"spike storage (KB)": results["spike_storage_KB"],
                                          "total (µJ)": results["energy_uJ"]})
            labels = precision_stars(per_trial, col)
            for k, e in enumerate(encs):
                pair = max(vals["fp32"][e], vals["int4"][e])
                if log:                                   # multiplicative spacing on a log axis
                    y = pair * 3.5
                    _bracket(ax, k - w / 2, k + w / 2, y, y / 1.5, y * 1.1, labels[e])
                else:                                     # spacing as a share of the axis height
                    y = pair + 0.19 * top_all
                    _bracket(ax, k - w / 2, k + w / 2, y, y - 0.04 * top_all, y + 0.01 * top_all, labels[e])
        ax.set_xticks(x); ax.set_xticklabels([e.capitalize() for e in encs])
        if log:                                          # one legend for the top row, on the energy panel
            ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
        _style(ax, title, unit)

    # 3 and 4: each encoding against current encoding, one panel per precision
    others = [e for e in encs if e != baseline]
    xo = np.arange(len(others))
    diff = f"difference vs {baseline} (%)"
    both = pd.concat([energy.loc[energy.encoding != baseline, diff], memory.loc[memory.encoding != baseline, diff]])
    lo, hi = min(0, both.min()), max(0, both.max())       # one y-range for both panels, so they line up
    for ax, p in zip(axes[1], precs):
        e_save = energy[energy.precision == p].set_index("encoding")[diff].reindex(others)
        s_save = memory[memory.precision == p].set_index("encoding")[diff].reindex(others)
        ramp = RAMPS[p]
        for i, (series, label, color) in enumerate([(e_save, "energy", ramp[2]), (s_save, "spike storage", ramp[0])]):
            bars = ax.bar(xo + (i - 0.5) * w, series.values, w * 0.95, color=color, label=label, zorder=2)
            ax.bar_label(bars, labels=[f"{v:+.1f}%" for v in series.values], fontsize=8, padding=2, color=INK)
        ax.axhline(0, color=INK_2, linewidth=1, zorder=1)
        ax.set_xticks(xo); ax.set_xticklabels([e.capitalize() for e in others])
        ax.set_ylim(lo - 0.15 * (hi - lo), hi + 0.15 * (hi - lo))
        ax.legend(frameon=False, fontsize=9, loc="lower right")
        _style(ax, f"Comparison to {baseline} encoding ({'float32' if p == 'fp32' else p})",
               "difference (in %)")

    fig.text(0.01, -0.01, "Welch t-test, float32 vs int4: * p<0.05, ** p<0.01, *** p<0.001, ns not significant.",
             fontsize=11, color=INK_2, va="top")
    fig.tight_layout()
    os.makedirs(results_dir_of(results), exist_ok=True)
    fig.savefig(os.path.join(results_dir_of(results), "savings.png"), bbox_inches="tight")
    plt.show()
    return memory, energy


def results_dir_of(results):
    return results.attrs.get("results_dir", BASE_CONFIG["results_dir"])


# ---------------------------------------------------------------------------
# Accuracy: float32 vs int4 within each encoding (Welch t-tests over trials)
# ---------------------------------------------------------------------------
def stars(p):
    if np.isnan(p):
        return None
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def holm(pvalues):
    """Holm-adjusted p-values: corrects for testing several pairs at once."""
    p = np.asarray(pvalues, dtype=float)
    adj = np.full_like(p, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    running = 0.0
    for rank, i in enumerate(ok[np.argsort(p[ok])]):
        running = max(running, min(1.0, (len(ok) - rank) * p[i]))
        adj[i] = running
    return adj


def precision_stars(df, col, value_col=None):
    """Welch t-test of float32 vs int4 for each encoding, from one row per trial;
    Holm-adjusted over the encodings. Returns {encoding: label}."""
    encs = list(dict.fromkeys(df["encoding"]))
    pvals, ns = [], []
    for e in encs:
        a = df[(df.encoding == e) & (df.precision == "fp32")][col].values
        b = df[(df.encoding == e) & (df.precision == "int4")][col].values
        ns.append(min(len(a), len(b)))
        if min(len(a), len(b)) < 2:
            pvals.append(np.nan)
        elif a.std() == 0 and b.std() == 0:        # no spread at all: a fixed difference
            pvals.append(0.0 if a.mean() != b.mean() else 1.0)
        else:
            pvals.append(stats.ttest_ind(a, b, equal_var=False).pvalue)
    return {e: (stars(q) if not np.isnan(q) else f"n={n}") for e, q, n in zip(encs, holm(pvals), ns)}


def compare_encodings(configs):
    """Best test accuracy per trial. For each encoding, a Welch t-test of float32 against int4,
    Holm-adjusted over the encodings. One plot: float32 and int4 bars side by side per encoding,
    a bracket with stars over each pair."""
    acc = pd.DataFrame([{"precision": precision(c), "encoding": c["encoding"], "trial": c["trial"],
                         "acc": load_history(c)["test_acc"].max()}
                        for c in configs if load_history(c) is not None])
    if acc.empty:
        print("No trained runs found.")
        return acc, acc

    encs = list(dict.fromkeys(acc["encoding"]))
    tests = []
    for e in encs:
        a = acc[(acc.encoding == e) & (acc.precision == "fp32")]["acc"].values
        b = acc[(acc.encoding == e) & (acc.precision == "int4")]["acc"].values
        pv = stats.ttest_ind(a, b, equal_var=False).pvalue if min(len(a), len(b)) >= 2 else np.nan
        tests.append({"encoding": e, "n_fp32": len(a), "n_int4": len(b),
                      "mean_fp32": a.mean() if len(a) else np.nan, "mean_int4": b.mean() if len(b) else np.nan,
                      "difference": (b.mean() - a.mean()) if len(a) and len(b) else np.nan, "p": pv})
    for r, q in zip(tests, holm([r["p"] for r in tests])):
        r["p_holm"] = q
        r["stars"] = stars(q) or "need 2+ trials"
    tests = pd.DataFrame(tests)

    x, w = np.arange(len(encs)), 0.38
    fig, ax = plt.subplots(figsize=(9, 5.4))
    FS = 12                                              # one font size for all text
    tops = {}
    for i, p in enumerate(["fp32", "int4"]):
        for k, e in enumerate(encs):
            vals = acc[(acc.encoding == e) & (acc.precision == p)]["acc"].values
            if len(vals) == 0:
                continue
            xs = k + (i - 0.5) * w
            mean, sd = vals.mean(), vals.std(ddof=1) if len(vals) > 1 else 0.0
            ax.bar(xs, mean, w * 0.95, color=PRECISION_COLORS[p], zorder=2,
                   label=("float32" if p == "fp32" else p) if k == 0 else None)
            ax.errorbar(xs, mean, yerr=sd, fmt="none", ecolor=INK, elinewidth=1, capsize=3, zorder=3)
            ax.scatter(np.full(len(vals), xs) + np.linspace(-0.06, 0.06, len(vals)), vals, s=12,
                       color="white", edgecolors=INK, linewidths=0.6, zorder=4)
            ax.text(xs, min(vals.min(), mean - sd) - 3, f"{mean:.2f}", ha="center", va="top",   # just under the top,
                    fontsize=FS, fontweight="bold", color="white", zorder=5)                    # below whiskers and dots
            tops[k] = max(tops.get(k, 0), vals.max(), mean + sd)

    for r in tests.itertuples():
        k = encs.index(r.encoding)
        if k in tops:
            label = stars(r.p_holm) if not np.isnan(r.p_holm) else f"n={min(r.n_fp32, r.n_int4)}"
            _bracket(ax, k - w / 2, k + w / 2, tops[k] + 3, tops[k] + 1.5, tops[k] + 3.4, label, fontsize=FS)
    ax.set_ylim(0, 115)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xticks(x); ax.set_xticklabels([e.capitalize() for e in encs])
    ax.legend(frameon=False, fontsize=FS, loc="lower right", bbox_to_anchor=(1, 1.02), ncol=2)
    ax.set_ylabel("Best test accuracy (%)", fontsize=FS, color=INK)
    ax.grid(axis="y", color=GRID, zorder=0)
    ax.tick_params(axis="both", direction="out", length=4, width=0.8, color="#7a7a7a",
                   labelsize=FS, labelcolor=INK)
    for side in ("top", "right", "left", "bottom"):      # neat full border
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color("#7a7a7a")
        ax.spines[side].set_linewidth(0.8)
    fig.text(0.01, -0.01, "Welch t-test, float32 vs int4: * p<0.05, ** p<0.01, *** p<0.001, ns not significant.",
             fontsize=FS, color=INK_2, va="top")
    fig.tight_layout()
    save(fig, configs, "accuracy_precision_comparison.png")
    return acc, tests