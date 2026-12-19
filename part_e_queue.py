import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

URGENCY_ORDER = {
    "urgent": 0,
    "normal": 1,
    "low": 2,
}

RISK_ORDER = {
    "High": 0,
    "Medium": 1,
    "Low": 2,
}


def main():
    # Load input files.
    extractions = pd.read_csv(
        OUTPUT_DIR / "extraction_results.csv"
    )
    tickets = pd.read_csv(
        DATA_DIR / "clean" / "tickets.csv"
    )
    churn_scores = pd.read_csv(
        OUTPUT_DIR / "churn_scores.csv"
    )
    subscribers = pd.read_csv(
        DATA_DIR / "clean" / "subscribers.csv"
    )

    # Keep accepted extractions only.
    accepted = extractions[
        extractions["status"] == "accepted"
    ].copy()

    if len(accepted) != 293:
        raise ValueError(
            f"Expected 293 accepted extractions, got {len(accepted)}"
        )

    # Attach ticket creation date and subscriber ID.
    queue = accepted.merge(
        tickets[["ticket_id", "subscriber_id", "created_at"]],
        on="ticket_id",
        how="left",
        validate="one_to_one",
    )

    # Attach churn probability and risk band.
    queue = queue.merge(
        churn_scores[
            ["subscriber_id", "churn_probability", "risk_band"]
        ],
        on="subscriber_id",
        how="left",
        validate="many_to_one",
    )

    # Attach actual churn outcome for evaluation only.
    queue = queue.merge(
        subscribers[["subscriber_id", "churned"]],
        on="subscriber_id",
        how="left",
        validate="many_to_one",
    )

    if queue[
        ["subscriber_id", "created_at", "risk_band", "churned"]
    ].isna().any().any():
        raise ValueError("Missing values found after queue joins.")

    # Validate ordering categories.
    if not queue["urgency"].isin(URGENCY_ORDER).all():
        raise ValueError("Unexpected urgency value found.")

    if not queue["risk_band"].isin(RISK_ORDER).all():
        raise ValueError("Unexpected risk band found.")

    # Parse timestamps for chronological ordering.
    queue["created_at"] = pd.to_datetime(
        queue["created_at"],
        errors="raise",
    )

    queue["urgency_order"] = queue["urgency"].map(URGENCY_ORDER)
    queue["risk_order"] = queue["risk_band"].map(RISK_ORDER)

    # Queue 1: urgency first, then oldest ticket, then ticket ID.
    urgency_only = (
        queue.sort_values(
            ["urgency_order", "created_at", "ticket_id"],
            kind="stable",
        )
        .head(25)
        .copy()
    )

    # Queue 2: urgency first, then churn risk, then oldest ticket.
    risk_aware = (
        queue.sort_values(
            [
                "urgency_order",
                "risk_order",
                "created_at",
                "ticket_id",
            ],
            kind="stable",
        )
        .head(25)
        .copy()
    )

    # Calculate churn rate across distinct subscribers.
    base_churn_rate = subscribers["churned"].mean()

    urgency_distinct = urgency_only.drop_duplicates(
        subset="subscriber_id"
    )
    risk_distinct = risk_aware.drop_duplicates(
        subset="subscriber_id"
    )

    urgency_churn_rate = urgency_distinct["churned"].mean()
    risk_churn_rate = risk_distinct["churned"].mean()

    risk_lift = risk_churn_rate / base_churn_rate

    low_band_tickets = int(
        (urgency_only["risk_band"] == "Low").sum()
    )

    # Save the risk-aware queue.
    priority_queue = risk_aware[
        [
            "ticket_id",
            "subscriber_id",
            "urgency",
            "issue_type",
            "risk_band",
            "churn_probability",
        ]
    ].copy()

    priority_queue.to_csv(
        OUTPUT_DIR / "priority_queue.csv",
        index=False,
    )

    # Save queue evaluation metrics.
    evaluation = {
        "base_churn_rate": round(float(base_churn_rate), 4),
        "urgency_only_distinct_subscribers": int(
            urgency_distinct["subscriber_id"].nunique()
        ),
        "urgency_only_churn_rate": round(
            float(urgency_churn_rate), 4
        ),
        "risk_aware_distinct_subscribers": int(
            risk_distinct["subscriber_id"].nunique()
        ),
        "risk_aware_churn_rate": round(
            float(risk_churn_rate), 4
        ),
        "risk_aware_lift": round(float(risk_lift), 2),
        "urgency_only_low_band_tickets": low_band_tickets,
    }

    with open(
        OUTPUT_DIR / "queue_evaluation.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(evaluation, file, indent=4)

    print("Accepted extractions:", len(accepted))
    print("\nUrgency-only queue:")
    print(urgency_only.head(25)[
        ["ticket_id", "subscriber_id", "urgency", "risk_band"]
    ].to_string(index=False))

    print("\nRisk-aware queue:")
    print(priority_queue.to_string(index=False))

    print("\nQueue evaluation:")
    print(json.dumps(evaluation, indent=4))


if __name__ == "__main__":
    main()
