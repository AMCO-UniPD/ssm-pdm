"""Compact business metrics figure for use at paper publication size."""

from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from ceruleo.graphics.results import (
    plot_J_Cost,
    plot_unexpected_breaks,
    plot_unexploited_lifetime,
)


class FixedAgeReference(NamedTuple):
    ratio: float
    break_fraction: float
    unused_lifetime: float
    age: int


def _plot_cost_against_margin(axes, ratio, log_scale):
    """Use the same per-margin means and styles as the UB and UL panels."""
    ub_lines, ul_lines = (axis.get_legend_handles_labels()[0] for axis in axes[:2])
    for ub, ul in zip(ub_lines, ul_lines, strict=True):
        axes[2].plot(
            ub.get_xdata(),
            ub.get_ydata() + ratio * ul.get_ydata(),
            label=ub.get_label(),
            color=ub.get_color(),
            linestyle=ub.get_linestyle(),
        )
    if log_scale:
        axes[2].set_yscale("log")
    axes[2].set_xlabel("Maintenance window")
    axes[2].legend()


def _plot_fixed_age_reference(
    axes, reference, cost_axis, log_scale, cost_ratio, color, linestyle
):
    ub, ul = reference.break_fraction, reference.unused_lifetime
    style = dict(
        color=color, linestyle=linestyle, label=f"Fixed age: {reference.age:,}"
    )
    axes[0].axhline(ub, **style)
    axes[1].axhline(ul, **style)
    if log_scale and ul == 0:
        # A log axis would silently hide the zero-unused-life policy.
        axes[1].set_yscale("symlog", linthresh=1)
    if cost_axis == "ratio":
        ratios = np.array([1 / 120, 1 / 5])
        axes[2].plot(ratios, ub + ratios * ul, **style)
    else:
        cost = ub + cost_ratio * ul
        axes[2].axhline(cost, **style)
        if log_scale and cost == 0:
            axes[2].set_yscale("symlog", linthresh=1)


def plot_business_metrics_compact(
    exp_config,
    results_dict,
    plot_path,
    base_filename,
    figsize=None,
    font_size=8,
    legend_columns=None,
    fixed_age_references=(),
    cost_axis="ratio",
):
    """Draw UB, UL and J on one 1x3 figure, sharing a single model legend.

    Reuse the existing metric functions, including their curve styles, shading,
    window sampling and cost ratios. Dimensions are in inches; fonts are in pt.
    All three metrics are always drawn, irrespective of the legacy plot flags.
    Save vector PDF and a 300 dpi PNG preview and return the open figure.
    """
    if not results_dict:
        raise ValueError("At least one model is required to plot business metrics")
    if cost_axis not in ("ratio", "margin"):
        raise ValueError("Cost axis must be 'ratio' or 'margin'")
    if len(fixed_age_references) > 2:
        raise ValueError("At most two fixed-age references are supported")
    if cost_axis == "margin" and not fixed_age_references:
        raise ValueError(
            "J versus margin requires a primary ratio from a fixed-age run"
        )
    n_policies = len(results_dict) + len(fixed_age_references)
    if figsize is None:
        figsize = (7.2, 2.25 if n_policies > 5 else 2.0)
    if legend_columns is None:
        legend_columns = min(7, (n_policies + 1) // 2) if n_policies > 5 else n_policies
    if min(figsize) <= 0 or font_size <= 1 or legend_columns < 1:
        raise ValueError(
            "Figure dimensions, font size and legend columns must be positive"
        )

    style = {
        "font.size": font_size,
        "axes.titlesize": font_size,
        "axes.labelsize": font_size,
        "xtick.labelsize": font_size,
        "ytick.labelsize": font_size,
        "legend.fontsize": font_size,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 3, figsize=figsize, layout="constrained")
        axes[1].sharex(axes[0])
        common = dict(
            results_dict=results_dict,
            max_window=exp_config.max_windows,
            n=exp_config.n_maintenance_windows,
            add_shade=exp_config.add_shade,
        )
        plot_unexpected_breaks(ax=axes[0], **common)
        plot_unexploited_lifetime(ax=axes[1], log_scale=exp_config.log_scale, **common)
        cost_ratio = fixed_age_references[0].ratio if fixed_age_references else None
        if cost_axis == "ratio":
            plot_J_Cost(
                results=results_dict,
                window=exp_config.max_windows,
                step=exp_config.n_maintenance_windows,
                ax=axes[2],
                log_scale=exp_config.log_scale,
            )
        else:
            axes[2].sharex(axes[0])
            _plot_cost_against_margin(axes, cost_ratio, exp_config.log_scale)
        styles = (
            [("#173F73", "--"), ("#B74700", "-.")]
            if len(fixed_age_references) > 1
            else [("black", "--")]
        )
        for reference, (color, linestyle) in zip(fixed_age_references, styles):
            _plot_fixed_age_reference(
                axes,
                reference,
                cost_axis,
                exp_config.log_scale,
                cost_ratio,
                color,
                linestyle,
            )

        handles, labels = axes[0].get_legend_handles_labels()
        # Shorten display labels without changing model keys or style order.
        model_prefixes = {
            label.split("_quantile_")[0] for label in labels if "_quantile_" in label
        }
        quantiles_only = len(model_prefixes) == 1 and all(
            "_quantile_" in label for label in results_dict
        )

        def legend_label(label):
            if label in ("mean", "median"):
                return f"PvM {label}"
            if label.startswith("quantile_"):
                return rf"PvM $q_{{{label.removeprefix('quantile_')}}}$"
            if "_quantile_" in label:
                model, quantile = label.split("_quantile_", 1)
                prefix = "" if quantiles_only else f"{model} "
                return prefix + rf"$\tau={quantile}$"
            return label

        labels = [legend_label(label) for label in labels]
        fig.legend(
            handles,
            labels,
            loc="outside lower center",
            frameon=False,
            ncol=min(legend_columns, len(labels)),
            handlelength=2.5,
            columnspacing=1.1,
            handletextpad=0.4,
        )
        for i, (ax, title) in enumerate(
            zip(
                axes,
                (
                    "Unexpected breaks",
                    "Unexploited lifetime",
                    "Cost J",
                ),
            )
        ):
            ax.get_legend().remove()
            ax.set_title("")
            ax.set_title(f"({chr(97 + i)}) {title}", loc="left", pad=4)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(length=3, pad=2)
            ax.grid(axis="y", alpha=0.2, linewidth=0.5)
            ax.set_axisbelow(True)
            for line in ax.lines:
                line.set_linewidth(1.1)
                line.set_markersize(3)
            if i < 2 or cost_axis == "margin":
                ax.set_xlabel("Maintenance window")
                ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            if ax.get_yscale() == "linear":
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        axes[0].set_ylabel("Breakage risk")
        axes[1].set_ylabel("Unused lifetime")
        axes[2].set_ylabel(
            f"J (ratio {cost_ratio:.4g})"
            if cost_axis == "margin" and len(fixed_age_references) > 1
            else "J"
        )
        if cost_axis == "ratio":
            axes[2].set_xlabel(r"$c_{UL}/c_{UB}$")
            # Keep fewer labelled ratio ticks to fit a paper-width panel.
            axes[2].set_xticks(
                [1 / 120, 1 / 20, 1 / 10, 1 / 5],
                labels=["1:120", "1:20", "1:10", "1:5"],
            )

        destination = Path(plot_path)
        destination.mkdir(parents=True, exist_ok=True)
        for extension in ("pdf", "png"):
            output = (
                destination / f"{base_filename}_business_metrics_compact.{extension}"
            )
            fig.savefig(output, dpi=300)
            print(f"Plot saved at: {output}")
        return fig
