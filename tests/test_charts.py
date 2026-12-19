import pandas as pd
import matplotlib.pyplot as plt

from charts import (
    chart_city_bar,
    chart_resolution_hist,
    chart_corr_heatmap,
)


def test_city_bar_chart():
    tickets = pd.read_csv("data/clean/tickets.csv")

    fig = chart_city_bar(tickets)

    try:
        ax = fig.axes[0]

        assert any(char.isdigit() for char in ax.get_title())
        assert ax.get_ylim()[0] == 0
        assert ax.get_legend() is None

    finally:
        plt.close(fig)


def test_resolution_histogram():
    tickets = pd.read_csv("data/clean/tickets.csv")

    fig = chart_resolution_hist(tickets)

    try:
        ax = fig.axes[0]

        assert any(char.isdigit() for char in ax.get_title())

        # Exclude empty histogram bins
        non_empty_bars = [
            patch for patch in ax.patches
            if patch.get_height() > 0
        ]

        assert len(non_empty_bars) > 5

    finally:
        plt.close(fig)


def test_correlation_heatmap():
    features = pd.read_csv("outputs/subscriber_features.csv")

    fig = chart_corr_heatmap(features)

    try:
        ax = fig.axes[0]

        assert any(char.isdigit() for char in ax.get_title())

        assert len(ax.images) == 1

    finally:
        plt.close(fig)