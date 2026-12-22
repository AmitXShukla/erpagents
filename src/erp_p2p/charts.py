"""Chart colours and a matplotlib style that match the book's website theme."""

import matplotlib as mpl

NAVY = "#12355b"
BLUE = "#1f6fb2"
TEAL = "#1a9e8f"
SKY = "#8cc3ea"
AMBER = "#d99a1e"
RED = "#c8463d"
GREY = "#8a99a8"
PALETTE = [BLUE, TEAL, AMBER, NAVY, RED, SKY, GREY]


def use_book_style() -> None:
    """White background, light grid, the book's blue and teal colours."""
    mpl.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#c9d6e2",
        "axes.grid": True,
        "grid.color": "#e6eef5",
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlecolor": NAVY,
        "axes.labelcolor": "#33475b",
        "xtick.color": "#51606f",
        "ytick.color": "#51606f",
        "axes.prop_cycle": mpl.cycler(color=PALETTE),
        "legend.frameon": False,
        "font.size": 11,
    })


def money_axis(ax, axis="y") -> None:
    """Show an axis as dollars with thousands separators."""
    fmt = mpl.ticker.FuncFormatter(lambda v, _: f"${v:,.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)
