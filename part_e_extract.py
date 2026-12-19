import json
from pathlib import Path

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

INPUT_FILE = DATA_DIR / "clean" / "tickets.csv"
FIRST_N = 300


def extract(ticket_id, text, max_attempts):
    """Extract one ticket, retrying invalid responses up to max_attempts."""
    feedback = ""
    last_failure = ""

    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            result = parse(raw)
        except ValueError as exc:
            last_failure = f"parse: {exc}"
            feedback = (
                "Your previous response was invalid: "
                f"{last_failure}. Return only valid JSON."
            )
            continue

        problems = check(result)

        if not problems:
            return {
                "status": "accepted",
                "attempts": attempt,
                "failure_reason": "",
                "issue_type": result["issue_type"],
                "urgency": result["urgency"],
            }

        last_failure = "validation: " + "; ".join(problems)
        feedback = (
            "Your previous response was invalid: "
            f"{last_failure}. Correct the JSON and return only valid JSON."
        )

    return {
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_failure,
        "issue_type": "",
        "urgency": "",
    }


def expected_issue_type(category):
    """Map the source ticket category to the extraction issue type."""
    value = str(category).strip().lower()

    if value == "billing":
        return "billing"
    if value in {"router", "roaming", "sim", "technical"}:
        return "technical"
    if value == "cancellation":
        return "cancellation"
    return "other"


def run_experiment(tickets, max_attempts):
    """Run extraction for all selected tickets."""
    rows = []
    total_calls = 0
    total_prompt_chars = 0

    for _, ticket in tickets.iterrows():
        ticket_id = str(ticket["ticket_id"])
        message = clean_for_prompt(str(ticket["text"]))

        feedback = ""

        for attempt in range(1, max_attempts + 1):
            prompt = build_prompt(message, feedback)
            total_prompt_chars += len(prompt)
            total_calls += 1

            raw = mock_extract(prompt, ticket_id, attempt)

            try:
                result = parse(raw)
            except ValueError as exc:
                last_failure = f"parse: {exc}"
                feedback = (
                    "Your previous response was invalid: "
                    f"{last_failure}. Return only valid JSON."
                )
                continue

            problems = check(result)

            if not problems:
                rows.append({
                    "ticket_id": ticket_id,
                    "status": "accepted",
                    "attempts": attempt,
                    "failure_reason": "",
                    "issue_type": result["issue_type"],
                    "urgency": result["urgency"],
                })
                break

            last_failure = "validation: " + "; ".join(problems)
            feedback = (
                "Your previous response was invalid: "
                f"{last_failure}. Correct the JSON and return only valid JSON."
            )

        else:
            rows.append({
                "ticket_id": ticket_id,
                "status": "rejected",
                "attempts": max_attempts,
                "failure_reason": last_failure,
                "issue_type": "",
                "urgency": "",
            })

    results = pd.DataFrame(rows)

    accepted = int((results["status"] == "accepted").sum())
    rejected = int((results["status"] == "rejected").sum())

    summary = {
        "max_attempts": max_attempts,
        "accepted": accepted,
        "rejected": rejected,
        "mean_attempts": total_calls / len(tickets),
        "prompt_chars": total_prompt_chars,
    }

    return results, summary


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    tickets = pd.read_csv(INPUT_FILE)
    tickets = tickets.sort_values("ticket_id").head(FIRST_N).copy()

    # Prompt-cleaning measurements.
    original_messages = tickets["text"].astype(str)
    cleaned_messages = original_messages.map(clean_for_prompt)

    chars_before = int(original_messages.map(len).sum())
    chars_after = int(cleaned_messages.map(len).sum())
    reduction_pct = (
        (chars_before - chars_after) / chars_before * 100
        if chars_before else 0.0
    )

    cleaning_report = {
        "chars_before": chars_before,
        "chars_after": chars_after,
        "reduction_pct": round(reduction_pct, 2),
    }

    with open(OUTPUT_DIR / "prompt_cleaning.json", "w") as f:
        json.dump(cleaning_report, f, indent=2)

    # Retry experiments for 1, 2 and 3 attempts.
    tradeoff_rows = []
    results_for_two_attempts = None

    for max_attempts in (1, 2, 3):
        results, summary = run_experiment(tickets, max_attempts)
        tradeoff_rows.append(summary)

        if max_attempts == 2:
            results_for_two_attempts = results

    pd.DataFrame(tradeoff_rows).to_csv(
        OUTPUT_DIR / "extraction_tradeoff.csv",
        index=False,
    )

    results_for_two_attempts.to_csv(
        OUTPUT_DIR / "extraction_results.csv",
        index=False,
    )

    # Extraction quality against the source category.
    quality_data = results_for_two_attempts.merge(
        tickets[["ticket_id", "category"]],
        on="ticket_id",
        how="left",
    )

    accepted_data = quality_data[
        quality_data["status"] == "accepted"
    ].copy()

    accepted_count = len(accepted_data)

    if accepted_count:
        expected = accepted_data["category"].map(expected_issue_type)
        agreement = (
            accepted_data["issue_type"] == expected
        ).mean()
    else:
        agreement = 0.0

    quality_report = {
        "accepted": int(accepted_count),
        "issue_type_agreement": round(float(agreement), 4),
    }

    with open(OUTPUT_DIR / "extraction_quality.json", "w") as f:
        json.dump(quality_report, f, indent=2)

    print("Prompt cleaning:", cleaning_report)
    print("\nExtraction trade-off:")
    print(pd.DataFrame(tradeoff_rows).to_string(index=False))
    print("\nExtraction quality:", quality_report)
    print("\nResults saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
