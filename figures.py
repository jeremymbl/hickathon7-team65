# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
#
# Copyright (C) 2026 Team 65, Hi!ckathon #7
# Licensed under the GNU Lesser General Public License v3.0 (see LICENSE and COPYING).
"""Paper figures: emotion per parliament and year, and feature importance of the model.

Usage: python figures.py --results results --out docs
"""

import argparse

import matplotlib.pyplot as plt
import pandas as pd

# fixed order and colours (colour-blind checked), with a marker as a second cue for print
PARLIAMENTS = {
    "us_congress": ("US Congress", "#2a78d6", "o"),
    "uk_commons": ("UK Commons", "#eb6834", "s"),
    "assemblee": ("Assemblée", "#1baf7a", "^"),
    "senat": ("Sénat", "#eda100", "D"),
}
# readable names for the features shown in the importance figure
FEATURE_NAMES = {
    "source": "parliament",
    "max_word_length": "longest word",
    "period_density": "full stops",
    "en_thanks_density": "thanks words",
    "log_n_characters": "length (characters)",
    "native_nonascii_character_fraction": "non-ASCII characters",
    "native_titlecase_word_fraction": "capitalised words",
    "en_pronoun_i_density": "pronoun I",
    "mean_word_length": "mean word length",
    "mean_words_per_sentence": "words per sentence",
}
TOP = 6


def spread(values, gap):
    """Move label heights apart so that two labels are never closer than gap."""
    order = sorted(values, key=values.get)
    placed = {}
    for key in order:
        y = values[key]
        if placed:
            y = max(y, max(placed.values()) + gap)
        placed[key] = y
    shift = (sum(values.values()) - sum(placed.values())) / len(placed)  # keep the group centred
    return {k: y + shift for k, y in placed.items()}


def plot_axis(ax, by_year, column, ylabel):
    """One line per parliament, labelled at its last year."""
    ends = {}
    for source, (name, color, marker) in PARLIAMENTS.items():
        d = by_year[by_year["source"] == source]
        ax.plot(d["year"], d[column], color=color, lw=1.5, marker=marker, ms=3, markevery=4, label=name)
        ends[source] = (d["year"].iloc[-1], d[column].iloc[-1])
    gap = 0.13 * (by_year[column].max() - by_year[column].min())
    heights = spread({s: y for s, (_, y) in ends.items()}, gap)
    for source, (x, _) in ends.items():
        ax.annotate(
            PARLIAMENTS[source][0], (x + 0.8, heights[source]), va="center", fontsize=6.5, color="#333333"
        )
    ax.set_ylabel(ylabel, fontsize=7.5)
    ax.tick_params(labelsize=6.5)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlim(1987, 2034)  # room on the right for the labels
    ax.set_xticks([1990, 2000, 2010, 2020])


def plot_parliaments(results, path):
    """Two panels: yearly mean arousal and valence per parliament."""
    by_year = pd.read_csv(f"{results}/emotion_by_parliament_year.csv")
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(3.4, 3.3), sharex=True)
    plot_axis(top, by_year, "A", "Mean predicted arousal")
    plot_axis(bottom, by_year, "V", "Mean predicted valence")
    top.legend(fontsize=6, frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1.5)
    bottom.set_xlabel("Year", fontsize=7.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(path, bbox_inches="tight")


def plot_importance(results, path):
    """Two panels: the most useful inputs of the arousal and valence models."""
    imp = pd.read_csv(f"{results}/feature_importance.csv")
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.6), sharex=True)
    for ax, (axis, title) in zip(axes, [("A", "Arousal model"), ("V", "Valence model")]):
        d = imp[imp["axis"] == axis].head(TOP).iloc[::-1]
        ax.barh([FEATURE_NAMES.get(f, f) for f in d["feature"]], d["importance"], color="#2a78d6", height=0.6)
        ax.set_title(title, fontsize=7)
        ax.tick_params(labelsize=6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.supxlabel("Drop in R$^2$ when the input is shuffled", fontsize=6.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(path, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", required=True, help="folder written by analysis.py")
    parser.add_argument("--out", required=True, help="folder for the figures")
    parser.add_argument("--ext", default="pdf", help="file format, pdf for the paper or png for the web page")
    args = parser.parse_args()

    plot_parliaments(args.results, f"{args.out}/fig_parliaments.{args.ext}")
    plot_importance(args.results, f"{args.out}/fig_importance.{args.ext}")
    print(f"figures saved to {args.out}")


if __name__ == "__main__":
    main()
