"""Render the validation and held-out comparison from the saved reports."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

folder = Path("reports")
cv = pd.read_csv(folder / "validation.csv")
test = pd.read_csv(folder / "overall.csv")
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
for ax, table, metric, title, names in [
    (axes[0], cv, "cv_mae", "Five-fold validation", ["ridge", "boosting", "forest", "median"]),
    (axes[1], test, "mae", "Held-out orders", ["ridge", "median"]),
]:
    for i, (key, label, color) in enumerate([
        ("without_prep", "Prep time unknown", "#16486a"),
        ("with_prep", "Prep time known", "#128273")
    ]):
        values = table[table.scenario == key].set_index("model").loc[names, metric]
        bars = ax.barh(np.arange(len(names)) + (i - .5) * .36, values,
                       height=.31, label=label, color=color)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    ax.set_yticks(range(len(names)), [name.title() for name in names])
    ax.invert_yaxis()
    ax.set_xlim(0, 21)
    ax.set_title(title, loc="left", weight="bold")
    ax.set_xlabel("Mean absolute error (minutes)")
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=.18)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center",
           ncol=2, frameon=False)
fig.savefig(folder / "comparison.png", dpi=145)
