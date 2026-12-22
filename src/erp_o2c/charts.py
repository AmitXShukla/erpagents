"""Chart colours and a matplotlib style that match the book's website theme:
white pages with coral and deep plum accents."""

import matplotlib as mpl

PLUM = "#5b2a6e"
CORAL = "#e8604c"
SAGE = "#3f8f72"
GOLD = "#d39b1c"
SKY = "#4f86c6"
ROSE = "#f2a497"
GREY = "#8c8494"
PALETTE = [CORAL, PLUM, SAGE, GOLD, SKY, ROSE, GREY]


def use_book_style() -> None:
    """White background, light grid, the book's coral and plum colours."""
    mpl.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#ddd3e0",
        "axes.grid": True,
        "grid.color": "#f1ebf2",
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlecolor": PLUM,
        "axes.labelcolor": "#3b3042",
        "xtick.color": "#5e5466",
        "ytick.color": "#5e5466",
        "axes.prop_cycle": mpl.cycler(color=PALETTE),
        "legend.frameon": False,
        "font.size": 11,
    })


def money_axis(ax, axis="y") -> None:
    """Show an axis as dollars with thousands separators."""
    fmt = mpl.ticker.FuncFormatter(lambda v, _: f"${v:,.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)
