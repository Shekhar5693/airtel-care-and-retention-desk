import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


METRO_CITIES = [
    "Bengaluru",
    "Delhi",
    "Hyderabad",
    "Mumbai"
]


def chart_city_bar(tickets):
    """Bar chart of mean resolution hours by metro city."""

    closed = tickets.dropna(
        subset=["resolution_hours"]
    )

    city_means = (
        closed[closed["city"].isin(METRO_CITIES)]
        .groupby("city")["resolution_hours"]
        .mean()
        .reindex(METRO_CITIES)
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    city_means.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title("Mean Resolution Hours by City (95% context)")
    ax.set_xlabel("City")
    ax.set_ylabel("Mean Resolution Hours")
    ax.set_ylim(bottom=0)

    return fig


def chart_resolution_hist(tickets):
    """Histogram of ticket resolution hours."""

    values = tickets["resolution_hours"].dropna()

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(
        values,
        bins=30
    )

    ax.set_title("Distribution of Ticket Resolution Hours (30 Bins)")
    ax.set_xlabel("Resolution Hours")
    ax.set_ylabel("Number of Tickets")

    return fig


def chart_corr_heatmap(features):
    """Correlation heatmap of numeric subscriber features."""

    numeric = features.select_dtypes(
        include="number"
    )

    correlation = numeric.corr()

    fig, ax = plt.subplots(figsize=(12, 9))

    image = ax.imshow(
        correlation,
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    ax.set_xticks(range(len(correlation.columns)))
    ax.set_yticks(range(len(correlation.columns)))

    ax.set_xticklabels(
        correlation.columns,
        rotation=90
    )

    ax.set_yticklabels(correlation.columns)

    ax.set_title("Subscriber Feature Correlations (r = 1.0 on diagonal)")

    fig.colorbar(
        image,
        ax=ax,
        label="Correlation"
    )

    fig.tight_layout()

    return fig