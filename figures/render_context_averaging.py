"""Plot the matched context-averaging transfer errors in the style of Figure 4b."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from pandas import DataFrame

import render_transfer as transfer
from paper_figure_style import configure_fonts, savefig


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "figures/fig_prompt_context_averaging.pdf"
PROMPT_COLORS = ("#35618D", "#3F7F64", "#AC7D00", "#8064A2", "#AE5358")
METHOD_LABELS = {"circular": "Circular regression", "pls": "Scalar PLS", "linear": "Scalar ridge"}
INK, MID, LIGHT = "#25231F", "#73706A", "#D8D3CA"
X_TICKS = (0, 50, 100, 150, 200)
METRICS = transfer.DEFAULT_DATA_DIR / "selected_transfer_summary.csv.gz"
SOURCE_METADATA = transfer.DEFAULT_DATA_DIR / "source_metadata.json"


def verify_layer_means(frame: DataFrame) -> None:
    keys = ["model_alias", "condition", "architecture", "train_family", "test_family"]
    metrics = pd.read_csv(METRICS)
    depths = json.loads(SOURCE_METADATA.read_text())["relative_layers"]
    if (
        len(metrics) != len(frame) * len(depths)
        or set(metrics["relative_layer"]) != set(depths)
        or metrics.duplicated([*keys, "relative_layer"]).any()
        or not np.isfinite(metrics["mean_abs_error"]).all()
    ):
        raise ValueError("The context-averaging metrics must give one finite MAE per cell and depth.")
    means = metrics.groupby(keys).agg(
        mean_over_layers_mae=("mean_abs_error", "mean"),
        layer_count=("relative_layer", "nunique"),
    )
    pd.testing.assert_frame_equal(
        means, frame.set_index(keys).sort_index(), check_exact=False, rtol=0, atol=1e-12,
    )


def draw_panel(ax: Axes, matrix: np.ndarray) -> None:
    for train, color in enumerate(PROMPT_COLORS):
        tests = [test for test in range(len(PROMPT_COLORS)) if test != train]
        test_colors = [to_rgba(PROMPT_COLORS[test], .66) for test in tests]
        for index, condition in enumerate(transfer.CONDITION_ORDER):
            errors = matrix[train, index::len(transfer.CONDITION_ORDER)]
            within = errors[train]
            individual = errors[tests]
            mean = individual.mean()
            hollow = condition == "context_centroid"
            y = train + (.21 if hollow else -.21)
            ax.plot([within, mean], [y, y], color=color, lw=.65, alpha=.62,
                    linestyle=(0, (2, 1.4)) if hollow else "solid", zorder=2)
            # Leave each error at its measured x position. The small vertical
            # offsets keep nearby points in the order of the test variants.
            ax.scatter(individual, y + np.linspace(-.12, .12, len(tests)), s=6,
                       facecolors="white" if hollow else test_colors,
                       edgecolors=test_colors if hollow else "none", linewidths=.55,
                       zorder=3, clip_on=False)
            for error, marker in ((mean, "o"), (within, "D")):
                ax.scatter(error, y, marker=marker, s=14,
                           facecolors="white" if hollow else color,
                           edgecolors=color if hollow else "white", linewidths=.65,
                           zorder=4, clip_on=False)

    ax.set(xlim=(X_TICKS[0], X_TICKS[-1]), xticks=X_TICKS,
           ylim=(len(PROMPT_COLORS) - .47, -.53), yticks=range(len(PROMPT_COLORS)))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=LIGHT, lw=.45)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.tick_params(axis="x", length=2, width=.5, pad=3, colors=MID)
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set(color=MID, linewidth=.45)


def build_figure(frame: DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(len(transfer.MODEL_ORDER), len(transfer.ARCH_ORDER),
                             sharex=True, figsize=(6.3, 8.15))
    fig.subplots_adjust(left=.127, right=.986, bottom=.058, top=.915,
                        wspace=.13, hspace=.28)
    for column, method in enumerate(transfer.ARCH_ORDER):
        axes[0, column].set_title(METHOD_LABELS[method], fontweight="bold", pad=10)
    labels = [transfer.FAMILY_LABELS[family] for family in transfer.FAMILY_ORDER]
    for row, model in enumerate(transfer.MODEL_ORDER):
        fig.text(.009, axes[row, 0].get_position().y1 + .006, transfer.MODEL_LABELS[model],
                 fontsize=9, fontweight="bold", va="bottom")
        for column, method in enumerate(transfer.ARCH_ORDER):
            ax = axes[row, column]
            matrix = transfer.build_split_matrix(frame, model_alias=model, architecture=method)
            draw_panel(ax, matrix)
            if column == 0:
                ax.set_yticks(range(len(labels)), labels=labels)
                for label, color in zip(ax.get_yticklabels(), PROMPT_COLORS, strict=True):
                    label.set_color(color)
            else:
                ax.tick_params(labelleft=False)
    fig.supxlabel("Held-out MAE", x=.556, y=.012, fontsize=9)

    marks = [Line2D([], [], marker=marker, markersize=size, color=MID, ls="none", label=label)
             for marker, size, label in (
                 ("D", 4, "Within variant"), ("o", 4, "Mean transfer"),
                 ("o", 2.4, "Individual transfer"),
             )]
    conditions = [Line2D([], [], marker="o", markersize=4, color=MID, ls="none",
                         markerfacecolor=fill, label=label)
                  for fill, label in ((MID, "One context"), ("white", "Context mean"))]
    options = dict(frameon=False, borderaxespad=0, handlelength=.8,
                   handletextpad=.45, columnspacing=1.25, fontsize=7.8)
    fig.legend(handles=marks, loc="upper left", bbox_to_anchor=(.009, .989), ncols=3, **options)
    fig.legend(handles=conditions, loc="upper right", bbox_to_anchor=(.989, .989), ncols=2, **options)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    frame = transfer.load_frame(data_dir=transfer.DEFAULT_DATA_DIR)
    verify_layer_means(frame)
    errors = frame["mean_over_layers_mae"].to_numpy()
    if not (np.isfinite(errors) & (errors >= X_TICKS[0]) & (errors <= X_TICKS[-1])).all():
        raise ValueError("The shared MAE scale must include every input value.")
    mpl.rcParams.update({"font.size": 8, "axes.titlesize": 9.5,
                         "xtick.labelsize": 7, "ytick.labelsize": 7.6,
                         "text.color": INK})
    fonts = configure_fonts()
    fig = build_figure(frame)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    savefig(fig, args.output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)

    inputs = [transfer.DEFAULT_CELLS_CSV, METRICS, SOURCE_METADATA,
              Path(transfer.__file__), Path(__file__),
              ROOT / "figures/paper_figure_style.py", ROOT / "figures/paper_figure_sizes.json"]
    provenance = {
        "command": "uv run --group figures python "
                   "figures/render_context_averaging.py",
        "input_sha256": {str(path.resolve().relative_to(ROOT)): transfer.sha256(path) for path in inputs},
        "output_sha256": {args.output.name: transfer.sha256(args.output)},
        "models": transfer.MODEL_ORDER,
        "methods": transfer.ARCH_ORDER,
        "prompt_variants": transfer.FAMILY_ORDER,
        "conditions": transfer.CONDITION_ORDER,
        "mae_cells": len(frame),
        "relative_layers_per_cell": 11,
        "shared_mae_axis": list(X_TICKS),
        "marks": {
            "diamonds": "MAE with the training variant as the test variant",
            "small_circles": "MAE for each of the four other test variants, colored by test variant",
            "large_circles": "unweighted mean of the four transfer MAEs",
            "filled": "one context per value",
            "open": "mean activation over contexts for each value",
        },
        "fonts": {style: {"file": Path(font["path"]).name, "sha256": font["sha256"]}
                  for style, font in fonts.items()},
    }
    args.output.with_suffix(".provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
