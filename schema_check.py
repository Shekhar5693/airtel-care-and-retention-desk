from pathlib import Path
from collections import Counter

import pandas as pd


RAW_FILE = Path("data/raw_subscribers.csv")
CLEAN_FILE = Path("data/clean/subscribers.csv")
OUTPUT_FILE = Path("outputs/validation_report.csv")

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

# Check for missing values
def is_missing(value):
    return str(value).strip().lower() in {"", "na", "null", "none"}

# Cnvert to int
def safe_int(value):
    try:
        return int(value)
    except (ValueError, TypeError):
        return None

# Convert to float
def safe_float(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return None

def validate_record(record, schema):

    violations = []

    for field, rules in schema.items():
        value = record.get(field)

        # Required field check
        if rules.get("required") and is_missing(value):
            violations.append((field, "required"))
            continue

        # Check data type
        expected_type = rules["type"]

        if expected_type == "str":
            if not isinstance(value, str):
                violations.append((field, "type"))
                continue
            converted = value

        elif expected_type == "int":
            converted = safe_int(value)
            if converted is None:
                violations.append((field, "type"))
                continue

        elif expected_type == "float":
            converted = safe_float(value)
            if converted is None:
                violations.append((field, "type"))
                continue

        else:
            raise ValueError(f"Unsupported schema type: {expected_type}")

        # Check minnimum and maximum
        if "min" in rules and converted < rules["min"]:
            violations.append((field, "min"))
            continue

        if "max" in rules and converted > rules["max"]:
            violations.append((field, "max"))
            continue

        # Check for allowed valure
        if "allowed" in rules and converted not in rules["allowed"]:
            violations.append((field, "allowed"))
            continue

    return violations

# Validate the record
def validate_dataset(df, stage):
    violation_counts = Counter()
    violation_rows = 0

    for record in df.to_dict(orient="records"):
        record_violations = validate_record(record, SCHEMA)

        if record_violations:
            violation_rows += 1

        for field, rule in record_violations:
            violation_counts[(field, rule)] += 1

    report_rows = []

    for (field, rule), count in sorted(violation_counts.items()):
        report_rows.append({
            "stage": stage,
            "field": field,
            "rule": rule,
            "violations": count,
        })

    report_rows.append({
        "stage": stage,
        "field": "ALL",
        "rule": "rows_with_any_violation",
        "violations": violation_rows,
    })

    return report_rows

def main():
    raw_df = pd.read_csv(
        RAW_FILE,
        dtype=str,
        keep_default_na=False
    )

    report_rows = validate_dataset(raw_df, "raw")

    if CLEAN_FILE.exists():
        clead_df = pd.read_csv(
            CLEAN_FILE,
            dtype=str,
            keep_default_na=False
        )

        report_rows.extend(validate_dataset(clead_df, "clean"))

    else:
        print("Cleaned subscribers file not found. "
            "Only raw records will be validated for now.")

    report = pd.DataFrame(
        report_rows,
        columns=["stage", "field", "rule", "violations"],
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(OUTPUT_FILE, index=False)

    print(report.to_string(index=False))
    print(f"\nValidation report saved to: {OUTPUT_FILE}")

if __name__ =="__main__":
    main()