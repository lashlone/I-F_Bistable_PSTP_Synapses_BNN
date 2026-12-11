import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path

RESULTS_DIR = Path("./results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

def save_data(data: dict, title: str, dir: Path = RESULTS_DIR) -> None:
    """Saves data in the results directory."""

    save_path = dir / f"{title}"
    np.savez(save_path, **data)


def save_figure(fig: plt.Figure, title: str, dir: Path = RESULTS_DIR, show: bool = True) -> None:
    """Saves a figure in the results directory."""

    save_path = dir / f"{title}.png"
    fig.savefig(save_path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    plt.close(fig)

