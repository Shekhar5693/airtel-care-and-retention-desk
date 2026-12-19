import re
import json
import random
import hashlib
import numpy as np
import pandas as pd
from pathlib import Path
from part_a_ingest import fetch_all
from mock_api import MockTicketAPI


RAW_FILE = Path("data/raw_subscribers.csv")
PLANS_FILE = Path("data/plans.csv")
OUTPUT_FILE = Path("outputs/audit_report.csv")

CHECK_ORDER = [
    "rows",
    "exact_duplicate_rows",
    "key_duplicate_rows_after_exact",
    "missing_tenure_months",
    "missing_monthly_charges_inr",
    "missing_support_calls_30d",
    "missing_plan_id",
    "contract_distinct_raw",
    "city_distinct_raw",
    "tenure_out_of_range",
    "monthly_charges_not_positive",
    "billing_total_mismatch",
    "unparseable_signup_date",
    "unknown_plan_id",
]

# Check for missing value place holder
def is_missing(value):
    return str(value).strip().lower() in {"", "na", "null", "none"}

def audit_subscribers():

    df = pd.read_csv(
        RAW_FILE,
        dtype=str,
        keep_default_na=False
    )

    plans = pd.read_csv(
        PLANS_FILE,
        dtype=str,
        keep_default_na=False
    )

    results = {}

    # Total rows
    results["rows"] = len(df)

    # Duplicate rows
    exact_duplicate_count = int(df.duplicated().sum())
    results["exact_duplicate_rows"] = exact_duplicate_count

    # Check for duplicate subscriber ids
    after_removing_exact_duplicate = df.drop_duplicates().copy()

    results["key_duplicate_rows_after_exact"] = int(
        after_removing_exact_duplicate.duplicated(subset=["subscriber_id"]).sum()
    )

    # Check missing values
    results["missing_tenure_months"] = int(
        df["tenure_months"].apply(is_missing).sum()
    )

    results["missing_monthly_charges_inr"] = int(
        df["monthly_charges_inr"].apply(is_missing).sum()
    )

    results["missing_support_calls_30d"] = int(
        df["support_calls_30d"].apply(is_missing).sum()
    )

    results["missing_plan_id"] = int(
        df["plan_id"].apply(is_missing).sum()
    )

    # Get distinct row values
    results["contract_distinct_raw"] = int(
        df["contract"].nunique(dropna=False)
    )

    results["city_distinct_raw"] = int(
        df["city"].nunique(dropna=False)
    )

    # Convert numeric fields
    tenure = pd.to_numeric(
        df["tenure_months"].where(
            ~df["tenure_months"].apply(is_missing)
        ),
        errors="coerce"
    )

    charges = pd.to_numeric(
        df["monthly_charges_inr"].where(
            ~df["monthly_charges_inr"].apply(is_missing)
        ),
        errors="coerce"
    )

    total_billed = pd.to_numeric(
        df["total_billed_inr"].where(
            ~df["total_billed_inr"].apply(is_missing)
        ),
        errors="coerce"
    )

    # wrong tenure
    results["tenure_out_of_range"] = int(
        ((tenure < 1) | (tenure > 72)).sum()
    )

    # Wrong monthly charge
    results["monthly_charges_not_positive"] = int(
            (charges <= 0).sum()
        )

    # Billing issue
    valid_billing_rows = (
        tenure.between(1, 72)
        & (charges > 0)
        & total_billed.notna()
    )

    expected_billing = tenure * charges

    billing_mismatch = (
        ~expected_billing[valid_billing_rows].eq(
            total_billed[valid_billing_rows]
        )
    )

    results["billing_total_mismatch"] = int(
        billing_mismatch.sum()
    )

    # Unparseable signup dates
    parsed_dates = pd.to_datetime(
        df["signup_date"],
        errors="coerce"
    )

    results["unparseable_signup_date"] = int(
        parsed_dates.isna().sum()
    )

    #Non-empty plan IDs absent from plans.csv
    valid_plan_ids = set(plans["plan_id"].str.strip())

    non_empty_plan_ids = df["plan_id"].apply(
        lambda value: not is_missing(value)
    )

    unknown_plan_ids = (
        non_empty_plan_ids
        & ~df["plan_id"].str.strip().isin(valid_plan_ids)
    )

    results["unknown_plan_id"] = int(
        unknown_plan_ids.sum()
    )

    # Preserve the exact order required.
    report = pd.DataFrame({
        "check": CHECK_ORDER,
        "value": [results[check] for check in CHECK_ORDER]
    })

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(OUTPUT_FILE, index=False)

    print(report.to_string(index=False))
    print(f"\nAudit report saved to: {OUTPUT_FILE}")

#-----------------------------------------------------------------------------------------------------------------------------------------------

# Clean subscribers
def clean_subscribers():
    raw_file = Path("data/raw_subscribers.csv")
    plans_file = Path("data/plans.csv")
    output_file = Path("data/clean/subscribers.csv")

    df = pd.read_csv(
        raw_file,
        dtype=str,
        keep_default_na=False
    ).copy()

    original_count = len(df)
    df["_source_order"] = range(len(df))

    #Remove white spaces and inner spaces
    for column in df.columns:
        if column != "_source_order":
            df[column] = (
                df[column].astype(str).str.strip().str.replace(r"\s", " ", regex=True)
            )

    # Convert missing values to NA
    missing_vals = {"", "NA", "null", "None"}

    for columns in df.columns:
        if columns != "cancellation_reason":
            df[column] = df[column].replace(list(missing_vals), pd.NA)

    # standardize data
    df["name"] = df["name"].str.title()

    df["phone"] = (
        df["phone"]
        .fillna("")
        .str.replace(r"\D", "", regex=True)
        .str[-10:]
    )

    df["contract"] = (
        df["contract"]
        .str.lower()
        .str.replace(" ", "-", regex=False)
        .replace({"mnth-to-month": "month-to-month"})
    )

    df["city"] = df["city"].str.title()

    # Remove duplicates
    before_exact = len(df)
    df = df.drop_duplicates(
        subset=[column for column in df.columns if column != "_source_order"]
    ).copy()
    exact_duplicates_dropped = before_exact - len(df)

    df["_last_updated_sort"] = pd.to_datetime(
        df["last_updated"],
        errors="coerce"
    )

    before_key_dedup = len(df)

    df = (
        df.sort_values(
            ["_last_updated_sort", "_source_order"],
            na_position="first"
        ).drop_duplicates(
            subset=["subscriber_id"],
            keep="last"
        ).copy()
    )

    stale_key_duplicates_dropped = before_key_dedup - len(df)

    # Clean the plan id column
    plans = pd.read_csv(
        plans_file,
        dtype=str,
        keep_default_na=False
    )

    valid_plan_ids = set(plans["plan_id"].str.strip())

    missing_plan = df["plan_id"].apply(is_missing)
    unknown_plan = (
        ~missing_plan
        & ~df["plan_id"].isin(valid_plan_ids)
    )

    rejected = []

    for _, row in df[missing_plan].iterrows():
        rejected.append({
            "entity": "subscriber",
            "record_id": row["subscriber_id"],
            "reason": "missing_plan_id"
        })

    for _, row in df[unknown_plan].iterrows():
        rejected.append({
            "entity": "subscriber",
            "record_id": row["subscriber_id"],
            "reason": "unknown_plan_id"
        })

    rejected_subscribers = len(rejected)

    df = df[~(missing_plan | unknown_plan)].copy()

    # Convert numbers
    numeric_columns = [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "total_billed_inr",
        "retention_offer_declined",
        "churned"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Invalid tenure and non-positive charges.
    invalid_tenure = (
        (df["tenure_months"] < 1)
        | (df["tenure_months"] > 72)
    )

    invalid_charges = df["monthly_charges_inr"] <= 0

    df.loc[invalid_tenure, "tenure_months"] = pd.NA
    df.loc[invalid_charges, "monthly_charges_inr"] = pd.NA

    # Missing value handeling
    imputed_columns = [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d"
    ]

    for column in imputed_columns:
        df[f"{column}_imputed"] = df[column].isna()

    tenure_median = df["tenure_months"].median()
    df["tenure_months"] = df["tenure_months"].fillna(
        tenure_median
    )

    # Median charge within each plan.
    plan_medians = df.groupby("plan_id")[
        "monthly_charges_inr"
    ].transform("median")

    df["monthly_charges_inr"] = (
        df["monthly_charges_inr"].fillna(plan_medians)
    )

    # Overall median for support calls.
    support_median = df["support_calls_30d"].median()
    df["support_calls_30d"] = (
        df["support_calls_30d"].fillna(support_median)
    )

    #sign up dates
    parsed_dates = pd.to_datetime(
        df["signup_date"],
        errors="coerce"
    )

    df["signup_date_invalid"] = parsed_dates.isna()

    df["signup_date"] = parsed_dates.dt.strftime(
        "%Y-%m-%d"
    ).fillna("")

    expected_billing = (
        df["tenure_months"] * df["monthly_charges_inr"]
    )

    # Cleanbilling issues
    df["billing_mismatch"] = (
        df["total_billed_inr"].notna()
        & df["total_billed_inr"].ne(expected_billing)
        & ~df["tenure_months_imputed"]
        & ~df["monthly_charges_inr_imputed"]
    )

    # final output.
    final_columns = [
        "subscriber_id",
        "name",
        "phone",
        "city",
        "plan_id",
        "contract",
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "signup_date",
        "cancellation_reason",
        "retention_offer_declined",
        "churned",
        "tenure_months_imputed",
        "monthly_charges_inr_imputed",
        "support_calls_30d_imputed",
        "billing_mismatch",
        "signup_date_invalid"
    ]

    df = df.sort_values("subscriber_id").copy()

    # These four columns must be integers, not floats.
    integer_columns = [
        "tenure_months",
        "support_calls_30d",
        "retention_offer_declined",
        "churned"
    ]

    for column in integer_columns:
        df[column] = df[column].astype(int)

    # Convert missing cancel reason to empty strings.
    df["cancellation_reason"] = (
        df["cancellation_reason"].fillna("")
    )

    clean_df = df[final_columns].reset_index(drop=True)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(output_file, index=False)

    stats = {
        "exact_duplicates_dropped": exact_duplicates_dropped,
        "stale_key_duplicates_dropped": stale_key_duplicates_dropped,
        "rejected_subscribers": rejected_subscribers,
        "imputed_tenure_months": int(
            clean_df["tenure_months_imputed"].sum()
        ),
        "imputed_monthly_charges_inr": int(
            clean_df["monthly_charges_inr_imputed"].sum()
        ),
        "imputed_support_calls_30d": int(
            clean_df["support_calls_30d_imputed"].sum()
        ),
        "billing_mismatch_flagged": int(
            clean_df["billing_mismatch"].sum()
        ),
        "signup_date_invalid_flagged": int(
            clean_df["signup_date_invalid"].sum()
        ),
        "subscribers_out": len(clean_df)
    }

    print("Original subscribers:", original_count)
    print("Clean subscribers:", len(clean_df))
    print("Cleaning statistics:", stats)

    return clean_df, rejected, stats

#-----------------------------------------------------------------------------------------------------------------------------------------------

def clean_other_files(clean_subscribers_df):
    clean_dir = Path("data/clean")
    clean_dir.mkdir(parents=True, exist_ok=True)

    # Valid subscribers ID in cleand data
    valid_subscriber_ids = set(
        clean_subscribers_df["subscriber_id"]
    )

    rejected = []

    # Fetch and clean ticket data

    api = MockTicketAPI()

    ticket_rows, ticket_stats = fetch_all(
        api,
        per_page=50,
        sleep=lambda seconds: None
    )

    tickets_df = pd.DataFrame(ticket_rows)

    # Columns in ticket_store.json

    ticket_columns = [
        "ticket_id",
        "subscriber_id",
        "created_at",
        "category",
        "channel",
        "priority",
        "city",
        "agent_id",
        "resolution_hours",
        "text"
    ]

    tickets_df = tickets_df[ticket_columns].copy()

    # search fro orphan tickets
    orphan_tickets = tickets_df[
        ~tickets_df["subscriber_id"].isin(valid_subscriber_ids)
    ]

    for _, row in orphan_tickets.iterrows():
        rejected.append({
            "entity": "ticket",
            "record_id": row["ticket_id"],
            "reason": "orphan_subscriber"
        })

    # Valid tickets
    tickets_df = tickets_df[tickets_df["subscriber_id"].isin(valid_subscriber_ids)].copy()

    # Parse ticket timestamp
    parsed_created_at = pd.to_datetime(
        tickets_df["created_at"], errors="coerce"
    )

    tickets_df["created_at"] = (
        parsed_created_at.dt.strftime("%Y-%m-%dT%H:%M:%S")
    ).fillna("")

    # Keep open-ticket resolution hours empty.
    tickets_df["resolution_hours"] = (
        tickets_df["resolution_hours"].astype("object").fillna("")
    )

    # Sort and save.
    tickets_df = tickets_df.sort_values(
        "ticket_id"
    ).reset_index(drop=True)

    tickets_df.to_csv(
        clean_dir / "tickets.csv",
        index=False
    )

    # Clean monthly usage

    usage_df = pd.read_csv(
        "data/monthly_usage.csv",
        dtype=str,
        keep_default_na=False
    )

    usage_df = usage_df.apply(
        lambda column: column.str.strip()
    )

    orphan_usage = usage_df[
        ~usage_df["subscriber_id"].isin(valid_subscriber_ids)
    ]

    for _, row in orphan_usage.iterrows():
        rejected.append({
            "entity": "monthly_usage",
            "record_id": (
                f"{row['subscriber_id']}|{row['month']}"
            ),
            "reason": "orphan_subscriber"
        })

    usage_df = usage_df[
        usage_df["subscriber_id"].isin(valid_subscriber_ids)
    ].copy()

    usage_df.to_csv(
        clean_dir / "monthly_usage.csv",
        index=False
    )

    stats = {
        "tickets_out": len(tickets_df),
        "usage_rows_out": len(usage_df),
        "rejected_tickets": len(orphan_tickets),
        "rejected_usage_rows": len(orphan_usage)
    }

    print("Other source cleaning completed.")
    print("Ticket ingestion stats:", ticket_stats)
    print("Cleaning statistics:", stats)

    return rejected, stats

#--------------------------------------------------------------------------------------------------------------------------
def run_cleaning_pipeline():

    # Clean subscribers
    clean_df, subscriber_rejected, subscriber_stats = (
        clean_subscribers()
    )

    # Clean tickets and monthly usage
    other_rejected, other_stats = clean_other_files(
        clean_df
    )

    # Combine rejected records
    all_rejected = subscriber_rejected + other_rejected

    rejected_df = pd.DataFrame(
        all_rejected,
        columns=["entity", "record_id", "reason"]
    )

    Path("outputs").mkdir(exist_ok=True)

    rejected_df.to_csv(
        "outputs/rejected_rows.csv",
        index=False
    )

    # Calculate SHA-256 hash of cleaned subscribers
    subscriber_file = Path("data/clean/subscribers.csv")

    sha256_hash = hashlib.sha256(
        subscriber_file.read_bytes()
    ).hexdigest()

    return subscriber_stats, other_stats, sha256_hash

#----------------------------------------------------------------------------------------------------------------------------------------

def run_imputation_experiment():

    # Read original subscriber data
    raw_df = pd.read_csv(
        "data/raw_subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    # Clean whitespace
    raw_df = raw_df.apply(
        lambda column: column.str.strip()
    )

    # Convert monthly charges to numeric
    raw_df["monthly_charges_inr"] = pd.to_numeric(
        raw_df["monthly_charges_inr"],
        errors="coerce"
    )

    # Keep rows with valid original monthly charges
    valid_raw = raw_df[
        raw_df["monthly_charges_inr"].notna()
        & (raw_df["monthly_charges_inr"] > 0)
    ].copy()

    # Remove duplicate subscriber IDs using the same
    # duplicate-handling rules as subscriber cleaning.
    valid_raw["_source_order"] = range(len(valid_raw))

    valid_raw = valid_raw.drop_duplicates(
        subset=[
            column for column in valid_raw.columns
            if column != "_source_order"
        ]
    ).copy()

    valid_raw["last_updated"] = pd.to_datetime(
        valid_raw["last_updated"],
        errors="coerce"
    )

    valid_raw = valid_raw.sort_values(
        ["last_updated", "_source_order"]
    )

    valid_raw = valid_raw.drop_duplicates(
        subset=["subscriber_id"],
        keep="last"
    )

    # Keep only subscribers present in the cleaned dataset
    clean_df = pd.read_csv(
        "data/clean/subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    valid_raw = valid_raw[
        valid_raw["subscriber_id"].isin(
            set(clean_df["subscriber_id"])
        )
    ].copy()

    # Sort by subscriber ID
    valid_raw = valid_raw.sort_values(
        "subscriber_id"
    ).reset_index(drop=True)

    # Actual monthly charges
    actual = valid_raw["monthly_charges_inr"].astype(float)

    # Corresponding plan IDs
    plans = valid_raw["plan_id"]

    # Randomly select 200 indices
    rng = random.Random(7)
    sampled_indices = rng.sample(
        range(len(valid_raw)),
        200
    )

    # Split into hidden and remaining records
    hidden_actual = actual.iloc[sampled_indices]
    remaining_actual = actual.drop(
        index=sampled_indices
    )

    remaining_plans = plans.drop(
        index=sampled_indices
    )

    hidden_plans = plans.iloc[sampled_indices]

    # Strategy 1: Global mean
    global_mean = remaining_actual.mean()

    global_mean_predictions = np.full(
        200,
        global_mean
    )

    # Strategy 2: Global median
    global_median = remaining_actual.median()

    global_median_predictions = np.full(
        200,
        global_median
    )

    # Strategy 3: Median within plan ID
    plan_medians = (
        pd.DataFrame({
            "plan_id": remaining_plans,
            "charges": remaining_actual
        })
        .groupby("plan_id")["charges"]
        .median()
    )

    plan_median_predictions = hidden_plans.map(
        plan_medians
    )

    # Calculate MAE
    results = [
        {
            "strategy": "global_mean",
            "mae_inr": np.mean(
                np.abs(
                    hidden_actual.to_numpy()
                    - global_mean_predictions
                )
            )
        },
        {
            "strategy": "global_median",
            "mae_inr": np.mean(
                np.abs(
                    hidden_actual.to_numpy()
                    - global_median_predictions
                )
            )
        },
        {
            "strategy": "plan_median",
            "mae_inr": np.mean(
                np.abs(
                    hidden_actual.to_numpy()
                    - plan_median_predictions.to_numpy()
                )
            )
        }
    ]

    # Save experiment results
    results_df = pd.DataFrame(results)

    Path("outputs").mkdir(exist_ok=True)

    results_df.to_csv(
        "outputs/imputation_experiment.csv",
        index=False
    )

    print("\n========== IMPUTATION EXPERIMENT ==========")
    print(results_df.to_string(index=False))

    return results_df

#-------------------------------------------------------------------------------------------------------------------------------------------------------------------

def verify_part_a():

    subscribers = pd.read_csv(
        "data/clean/subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    tickets = pd.read_csv(
        "data/clean/tickets.csv",
        dtype=str,
        keep_default_na=False
    )

    rejected = pd.read_csv(
        "outputs/rejected_rows.csv",
        dtype=str,
        keep_default_na=False
    )

    # Subscriber checks
    checks = {
        "subscriber_rows": len(subscribers) == 2388,
        "subscriber_columns": len(subscribers.columns) == 19,
        "unique_subscriber_ids": subscribers["subscriber_id"].is_unique,
        "unique_phone_numbers": subscribers["phone"].is_unique,
        "all_phones_10_digits": subscribers["phone"].str.fullmatch(r"\d{10}").all(),
        "churned_count": subscribers["churned"].astype(int).sum() == 331,
        "autopay_yes_count": (subscribers["autopay"] == "Yes").sum() == 1059,
        "distinct_cities": subscribers["city"].nunique() == 8,
        "empty_signup_dates": (subscribers["signup_date"] == "").sum() == 18,
        "empty_cancellation_reasons_allowed": True,
    }

    # Ticket checks
    checks["ticket_rows"] = len(tickets) == 3568
    checks["open_tickets"] = (
        (tickets["resolution_hours"] == "").sum() == 76
    )

    # Rejected record checks
    checks["rejected_total"] = len(rejected) == 98
    checks["rejected_subscribers"] = (
        (rejected["entity"] == "subscriber").sum() == 12
    )
    checks["rejected_tickets"] = (
        (rejected["entity"] == "ticket").sum() == 14
    )
    checks["rejected_usage"] = (
        (rejected["entity"] == "monthly_usage").sum() == 72
    )
    checks["missing_plan_rejections"] = (
        (rejected["reason"] == "missing_plan_id").sum() == 5
    )
    checks["unknown_plan_rejections"] = (
        (rejected["reason"] == "unknown_plan_id").sum() == 7
    )

    # Clean validation report
    validation = pd.read_csv(
        "outputs/validation_report.csv"
    )

    clean_validation = validation[
        validation["stage"] == "clean"
    ]

    checks["clean_validation_zero"] = (
        clean_validation[
            clean_validation["field"] == "ALL"
        ]["violations"].sum() == 0
    )

    # Print results
    print("\n========== FINAL PART A VERIFICATION ==========")

    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")

    print("\nOverall:", "PASS" if all(checks.values()) else "FAIL")

    return checks

#-------------------------------------------------------------------------------------------------------------------------------------------------------------------

if __name__ == "__main__":

    print("\n========== CLEANING RUN 1 ==========")

    stats_run1, other_run1, hash_run1 = (
        run_cleaning_pipeline()
    )

    print("\n========== CLEANING RUN 2 ==========")

    stats_run2, other_run2, hash_run2 = (
        run_cleaning_pipeline()
    )

    # Build final clean log
    clean_log = {
        "exact_duplicates_dropped":
            stats_run2["exact_duplicates_dropped"],

        "stale_key_duplicates_dropped":
            stats_run2["stale_key_duplicates_dropped"],

        "rejected_subscribers":
            stats_run2["rejected_subscribers"],

        "imputed_tenure_months":
            stats_run2["imputed_tenure_months"],

        "imputed_monthly_charges_inr":
            stats_run2["imputed_monthly_charges_inr"],

        "imputed_support_calls_30d":
            stats_run2["imputed_support_calls_30d"],

        "billing_mismatch_flagged":
            stats_run2["billing_mismatch_flagged"],

        "signup_date_invalid_flagged":
            stats_run2["signup_date_invalid_flagged"],

        "subscribers_out":
            stats_run2["subscribers_out"],

        "tickets_out":
            other_run2["tickets_out"],

        "usage_rows_out":
            other_run2["usage_rows_out"],

        "rejected_tickets":
            other_run2["rejected_tickets"],

        "rejected_usage_rows":
            other_run2["rejected_usage_rows"],

        "sha256_run1": hash_run1,
        "sha256_run2": hash_run2
    }

    run_imputation_experiment()

    # Save clean log
    with open(
        "outputs/clean_log.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(clean_log, file, indent=4)

    print("\n========== FINAL CLEAN LOG ==========")
    print(json.dumps(clean_log, indent=4))

    print("\n========== REPEATABILITY CHECK ==========")

    if hash_run1 == hash_run2:
        print("PASS: Both cleaning runs produced identical output.")
    else:
        print("FAIL: Cleaning outputs are different.")

    print("\nRejected rows saved.")

    verify_part_a()