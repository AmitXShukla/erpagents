"""Chart colours and a matplotlib style that match the book's website theme:
white pages with indigo and amber accents."""

import matplotlib as mpl

INDIGO = "#34388f"
AMBER = "#e3a21a"
TEAL = "#2a8c8c"
BRICK = "#c2553d"
MOSS = "#5b8c51"
SKY = "#6f8fd6"
GREY = "#8a8ea3"
PALETTE = [INDIGO, AMBER, TEAL, BRICK, MOSS, SKY, GREY]


def use_book_style() -> None:
    """White background, light grid, the book's indigo and amber colours."""
    mpl.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#d6d9ea",
        "axes.grid": True,
        "grid.color": "#eef0f8",
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlecolor": INDIGO,
        "axes.labelcolor": "#2e3247",
        "xtick.color": "#555a70",
        "ytick.color": "#555a70",
        "axes.prop_cycle": mpl.cycler(color=PALETTE),
        "legend.frameon": False,
        "font.size": 11,
    })


def money_axis(ax, axis="y") -> None:
    """Show an axis as dollars with thousands separators."""
    fmt = mpl.ticker.FuncFormatter(lambda v, _: f"${v:,.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)
