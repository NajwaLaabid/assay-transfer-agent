"""Shared figure styling — one palette, two render modes.

  slide : cream background, sans-serif, larger type   -> figures/
  paper : white background, serif (matches LaTeX body) -> figures/paper/

Every figure script imports this, then in main() loops over MODES, calling
apply(mode) and writing into outdir(mode). The two pipelines are thus visually
distinct and land in separate directories, so it is always obvious which asset is
for the deck and which is for the PDF.
"""
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent

BRAND = {"cream": "#F3EDE3", "navy": "#32386D", "violet": "#8242F6", "lavender": "#D0BDEE"}
ADD = {"teal": "#3FA796", "coral": "#E98E4D", "gold": "#E3B23C",
       "periwinkle": "#5C63B8", "mauvegrey": "#B9B3BF"}
P = {**BRAND, **ADD}
INK = BRAND["navy"]

MODES = ("slide", "paper")
MODE = None  # set by apply(); read by strip_titles()


def apply(mode):
    """Install rcParams for the given mode. Returns the background color."""
    global MODE
    MODE = mode
    base = {
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "figure.dpi": 150,
    }
    if mode == "paper":
        bg = "white"
        base.update({"font.family": "serif", "font.size": 11})
    else:
        bg = BRAND["cream"]
        base.update({"font.family": "sans-serif", "font.size": 13})
    base.update({"figure.facecolor": bg, "axes.facecolor": bg, "savefig.facecolor": bg})
    plt.rcParams.update(base)
    return bg


def outdir(mode):
    d = ROOT / "figures" if mode == "slide" else ROOT / "figures" / "paper"
    d.mkdir(parents=True, exist_ok=True)
    return d


def exts(mode):
    """Slides want PNG (+PDF); the paper wants vector PDF (+PNG preview)."""
    return ("png", "pdf")


def strip_titles(fig):
    """In paper mode, drop the in-figure suptitle and axes titles so the LaTeX
    \\caption carries the description (no-op for slides, where titles are wanted)."""
    if MODE != "paper":
        return
    st = getattr(fig, "_suptitle", None)
    if st is not None:
        st.set_visible(False)
    for ax in fig.axes:
        ax.set_title("")
