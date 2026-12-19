from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parent
TICKETS_PATH = ROOT / "data" / "clean" / "tickets.csv"
OUTPUT_DIR = ROOT / "outputs"


def describe_resolution_hours(df):
    """Calculate descriptive statistics for closed tickets."""

    values = df["resolution_hours"].dropna()

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)

    descriptives = [
        ("n", len(values)),
        ("mean", values.mean()),
        ("median", values.median()),
        ("std_sample", values.std(ddof=1)),
        ("std_population", values.std(ddof=0)),
        ("skew", values.skew()),
        ("q1", q1),
        ("q3", q3),
    ]

    return pd.DataFrame(descriptives, columns=["metric", "value"])


def detect_outliers(df):
    """Count upper-tail outliers using IQR and population z-score rules."""

    values = df["resolution_hours"].dropna()

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1

    results = []

    for multiplier in [1.0, 1.5, 3.0]:
        upper_fence = q3 + multiplier * iqr
        count = (values > upper_fence).sum()

        results.append({
            "method": "IQR",
            "parameter": multiplier,
            "count": int(count),
        })

    population_std = values.std(ddof=0)
    z_scores = (values - values.mean()) / population_std

    z_count = (z_scores.abs() > 3).sum()

    results.append({
        "method": "z-score",
        "parameter": 3,
        "count": int(z_count),
    })

    return pd.DataFrame(
        results,
        columns=["method", "parameter", "count"]
    )

def sampling_analysis(df):
    """Compare simple random, stratified and convenience sampling."""

    population_mean = df["resolution_hours"].mean()

    population_city_share = df["city"].value_counts(normalize=True)

    # 1. Simple random sampling
    srs = df.sample(400, random_state=7)

    # 2. Stratified sampling by city
    stratified = (
        df.groupby("city", group_keys=False)
        .sample(frac=400 / len(df), random_state=7)
    )

    # 3. Convenience sampling
    convenience = (
        df.sort_values(["city", "ticket_id"])
        .head(400)
    )

    samples = {
        "srs": srs,
        "stratified": stratified,
        "convenience": convenience,
    }

    results = []

    for method, sample in samples.items():
        sample_city_share = sample["city"].value_counts(
            normalize=True
        )

        all_cities = population_city_share.index.union(
            sample_city_share.index
        )

        city_tvd = (
            population_city_share.reindex(all_cities, fill_value=0)
            - sample_city_share.reindex(all_cities, fill_value=0)
        ).abs().sum() / 2

        mean_error = abs(
            sample["resolution_hours"].mean() - population_mean
        )

        results.append({
            "method": method,
            "n": len(sample),
            "mean_error": mean_error,
            "city_tvd": city_tvd,
        })

    return pd.DataFrame(
        results,
        columns=["method", "n", "mean_error", "city_tvd"]
    )


def clt_analysis(df):
    """Simulate the sampling distribution of sample means."""

    values = df["resolution_hours"].to_numpy()

    rng = np.random.default_rng(42)

    sample_means = [
        rng.choice(values, size=50, replace=True).mean()
        for _ in range(500)
    ]

    population_std = values.std(ddof=0)

    theoretical_se = population_std / np.sqrt(50)
    empirical_sd = np.std(sample_means, ddof=1)

    results = {
        "empirical_sd_of_means": float(empirical_sd),
        "theoretical_se": float(theoretical_se),
        "ratio": float(empirical_sd / theoretical_se),
        "skew_of_means": float(pd.Series(sample_means).skew()),
        "skew_of_population": float(pd.Series(values).skew()),
    }

    return results

def hypothesis_tests(tickets, agents):
    """Run the five hypothesis tests required by Part C."""

    results = []

    # Use only closed tickets
    closed = tickets.dropna(subset=["resolution_hours"]).copy()

    closed["resolution_hours"] = pd.to_numeric(
        closed["resolution_hours"]
    )

    # T1: One-sample t-test
    # H0: Mean resolution time = 24 hours
    values = closed["resolution_hours"].to_numpy()

    n = len(values)
    mean = np.mean(values)
    std = np.std(values, ddof=1)

    t_stat = (mean - 24) / (std / np.sqrt(n))
    p_value = 2 * stats.t.sf(abs(t_stat), df=n - 1)

    results.append({
        "test_id": "T1",
        "description": "One-sample t-test: mean resolution time = 24 hours",
        "statistic": t_stat,
        "df": n - 1,
        "p_value": p_value,
        "decision": "reject" if p_value < 0.05 else "fail_to_reject"
    })

    # T2: Weekday vs weekend independent two-sample t-test
    # H0: Weekday and weekend mean resolution times are equal
    closed["created_at"] = pd.to_datetime(closed["created_at"])

    weekday = closed[
        closed["created_at"].dt.day_of_week < 5
    ]["resolution_hours"].to_numpy()

    weekend = closed[
        closed["created_at"].dt.day_of_week >= 5
    ]["resolution_hours"].to_numpy()

    n1, n2 = len(weekday), len(weekend)

    mean1, mean2 = np.mean(weekday), np.mean(weekend)
    var1 = np.var(weekday, ddof=1)
    var2 = np.var(weekend, ddof=1)

    t_stat = (mean1 - mean2) / np.sqrt(
        var1 / n1 + var2 / n2
    )

    df = n1 + n2 - 2
    p_value = 2 * stats.t.sf(abs(t_stat), df=df)

    results.append({
        "test_id": "T2",
        "description": "Two-sample t-test: weekday vs weekend",
        "statistic": t_stat,
        "df": df,
        "p_value": p_value,
        "decision": "reject" if p_value < 0.05 else "fail_to_reject"
    })

    # T3: Paired t-test for agent hours before and after
    # H0: Mean paired difference = 0
    agents = agents.dropna(
        subset=["hours_before", "hours_after"]
    ).copy()

    differences = (
        agents["hours_before"] - agents["hours_after"]
    ).to_numpy()

    n = len(differences)
    mean_diff = np.mean(differences)
    std_diff = np.std(differences, ddof=1)

    t_stat = mean_diff / (std_diff / np.sqrt(n))
    p_value = 2 * stats.t.sf(abs(t_stat), df=n - 1)

    results.append({
        "test_id": "T3",
        "description": "Paired t-test: agent hours before vs after",
        "statistic": t_stat,
        "df": n - 1,
        "p_value": p_value,
        "decision": "reject" if p_value < 0.05 else "fail_to_reject"
    })

    # T4 and T5: Four metro cities
    metro_cities = [
        "Bengaluru",
        "Delhi",
        "Hyderabad",
        "Mumbai"
    ]

    metro = closed[closed["city"].isin(metro_cities)].copy()

    # T4: One-way ANOVA
    # H0: All four city mean resolution times are equal
    city_groups = [
        metro.loc[
            metro["city"] == city,
            "resolution_hours"
        ].to_numpy()
        for city in metro_cities
    ]

    f_stat, p_value = stats.f_oneway(*city_groups)

    results.append({
        "test_id": "T4",
        "description": "One-way ANOVA: resolution time across four metro cities",
        "statistic": f_stat,
        "df": 3,
        "p_value": p_value,
        "decision": "reject" if p_value < 0.05 else "fail_to_reject"
    })

    # T5: Chi-square test of independence
    # H0: Channel mix is independent of city
    contingency = pd.crosstab(
        metro["city"],
        metro["channel"]
    )

    chi2_stat, p_value, df, expected = stats.chi2_contingency(
        contingency
    )

    results.append({
        "test_id": "T5",
        "description": "Chi-square test: independence of city and channel",
        "statistic": chi2_stat,
        "df": df,
        "p_value": p_value,
        "decision": "reject" if p_value < 0.05 else "fail_to_reject"
    })

    return pd.DataFrame(
        results,
        columns=[
            "test_id",
            "description",
            "statistic",
            "df",
            "p_value",
            "decision"
        ]
    )

def confidence_intervals(tickets):
    """Calculate 95% confidence intervals for metro-city means."""

    metro_cities = [
        "Bengaluru",
        "Delhi",
        "Hyderabad",
        "Mumbai"
    ]

    closed = tickets.dropna(subset=["resolution_hours"]).copy()

    results = []

    for city in metro_cities:
        values = closed.loc[
            closed["city"] == city,
            "resolution_hours"
        ].to_numpy()

        n = len(values)
        mean = np.mean(values)
        std = np.std(values, ddof=1)

        critical_value = stats.t.ppf(0.975, df=n - 1)
        margin_error = critical_value * std / np.sqrt(n)

        results.append({
            "city": city,
            "n": n,
            "mean": mean,
            "ci_low": mean - margin_error,
            "ci_high": mean + margin_error
        })

    return pd.DataFrame(
        results,
        columns=["city", "n", "mean", "ci_low", "ci_high"]
    )


def calculate_error_rates(tickets):
    """Simulate Type I error rates and statistical power."""

    values = tickets.dropna(
        subset=["resolution_hours"]
    )["resolution_hours"].to_numpy()

    population_mean = np.mean(values)

    scenarios = [
        (24, 40),
        (28, 40),
        (24, 160),
        (28, 160)
    ]

    results = []

    for true_mean, sample_size in scenarios:
        rng = np.random.default_rng(11)

        # Shift the population to the scenario's true mean
        shifted_values = values + (true_mean - population_mean)

        critical_value = stats.t.ppf(
            0.975,
            df=sample_size - 1
        )

        rejections = 0

        for _ in range(2000):
            sample = rng.choice(
                shifted_values,
                size=sample_size,
                replace=True
            )

            sample_mean = np.mean(sample)
            sample_std = np.std(sample, ddof=1)

            t_stat = (
                sample_mean - 24
            ) / (
                sample_std / np.sqrt(sample_size)
            )

            if abs(t_stat) > critical_value:
                rejections += 1

        results.append({
            "true_mean": true_mean,
            "sample_size": sample_size,
            "rejection_rate": rejections / 2000
        })

    return pd.DataFrame(
        results,
        columns=["true_mean", "sample_size", "rejection_rate"]
    )



def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    tickets = pd.read_csv(TICKETS_PATH)

    closed_tickets = tickets.dropna(
        subset=["resolution_hours"]
    ).copy()

    closed_tickets["resolution_hours"] = pd.to_numeric(
        closed_tickets["resolution_hours"]
    )

    # Task 1: Descriptive statistics and outliers
    descriptives = describe_resolution_hours(closed_tickets)
    outliers = detect_outliers(closed_tickets)

    descriptives.to_csv(
        OUTPUT_DIR / "descriptives.csv",
        index=False
    )

    outliers.to_csv(
        OUTPUT_DIR / "outliers.csv",
        index=False
    )

    # Task 2: Sampling analysis
    sampling = sampling_analysis(closed_tickets)

    sampling.to_csv(
        OUTPUT_DIR / "sampling.csv",
        index=False
    )

    # Task 2: Central Limit Theorem
    clt_results = clt_analysis(closed_tickets)

    with open(OUTPUT_DIR / "clt.json", "w") as file:
        json.dump(clt_results, file, indent=4)

    print("Descriptive statistics:")
    print(descriptives.to_string(index=False))

    print("\nOutlier counts:")
    print(outliers.to_string(index=False))

    print("\nSampling analysis:")
    print(sampling.to_string(index=False))

    print("\nCLT results:")
    print(json.dumps(clt_results, indent=4))

      # Task 3: Hypothesis testing
    agents = pd.read_csv(ROOT / "data" / "agents.csv")

    test_results = hypothesis_tests(tickets, agents)

    test_results.to_csv(
        OUTPUT_DIR / "hypothesis_tests.csv",
        index=False
    )

    print("\nHypothesis test results:")
    print(test_results.to_string(index=False))

      # Task 4: Confidence intervals
    ci_results = confidence_intervals(tickets)

    ci_results.to_csv(
        OUTPUT_DIR / "confidence_intervals.csv",
        index=False
    )

    print("\nConfidence intervals:")
    print(ci_results.to_string(index=False))

    # Task 4: Error rates and statistical power
    error_results = calculate_error_rates(tickets)

    error_results.to_csv(
        OUTPUT_DIR / "error_rates.csv",
        index=False
    )

    print("\nError rates and statistical power:")
    print(error_results.to_string(index=False))


if __name__ == "__main__":
    main()