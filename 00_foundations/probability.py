"""Probability essentials — LLN and CLT intuition with quick demos.

Run:
    python 00_foundations/probability.py
"""
from __future__ import annotations
import numpy as np
# Make 'utils' importable when running this file directly
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.plotting import set_mpl_style, plt


def demo_law_of_large_numbers(n: int = 10000) -> None:
    set_mpl_style()
    rng = np.random.default_rng(0)
    samples = rng.uniform(0, 1, size=n)
    running_mean = np.cumsum(samples) / np.arange(1, n + 1)
    fig, ax = plt.subplots()
    ax.plot(running_mean, label='running mean')
    ax.axhline(0.5, color='r', linestyle='--', label='true mean 0.5')
    ax.legend(); ax.set_title('Law of Large Numbers')
    plt.show()


def demo_clt(trials: int = 10000, k: int = 12) -> None:
    # Sum of k uniform(0,1) approx Normal(k/2, k/12)
    set_mpl_style()
    rng = np.random.default_rng(1)
    sums = rng.uniform(size=(trials, k)).sum(axis=1)
    fig, ax = plt.subplots()
    ax.hist(sums, bins=40, density=True, alpha=0.75)
    ax.set_title(f'CLT demo: sum of {k} uniforms')
    plt.show()


if __name__ == "__main__":
    demo_law_of_large_numbers()
    demo_clt()
