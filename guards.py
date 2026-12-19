import math
import re
import json
import pandas as pd
from pathlib import Path
from collections import deque


BLOCKED_PHRASES = (
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
)


def guard(text):
    """Return the first matching guard decision."""
    # Handle missing values, None and empty strings.
    if text is None:
        return "empty"

    if isinstance(text, float) and math.isnan(text):
        return "empty"

    text = str(text)

    if not text.strip():
        return "empty"

    # Check original typed length, before normalization.
    if len(text) > 300:
        return "too_long"

    lowered = text.lower()

    if any(phrase in lowered for phrase in BLOCKED_PHRASES):
        return "blocked_keyword"

    if re.search(r"(.)\1{7,}", text):
        return "repeated_chars"

    return "allow"


class RateLimiter:
    """Allow at most max_calls within a rolling time window."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.calls = deque()

    def allow(self, timestamp):
        """
        Return True if the call is allowed.

        Only allowed calls are recorded.
        The active interval is (timestamp - window_seconds, timestamp].
        """
        # Remove calls at or before the exclusive lower boundary.
        while (
            self.calls
            and self.calls[0] <= timestamp - self.window_seconds
        ):
            self.calls.popleft()

        if len(self.calls) >= self.max_calls:
            return False

        self.calls.append(timestamp)
        return True

def main():
    root = Path(__file__).resolve().parent
    output_dir = root / "outputs"
    output_dir.mkdir(exist_ok=True)

    # 1. Run all guard test cases.
    tests = pd.read_csv(root / "data" / "guard_tests.csv")

    tests["got"] = tests["text"].apply(guard)
    tests["pass"] = tests["expected"] == tests["got"]

    guard_results = tests[["test_id", "expected", "got", "pass"]]
    guard_results.to_csv(
        output_dir / "guard_results.csv",
        index=False
    )

    # 2. Run the required rate-limiter timestamp sequence.
    timestamps = [0, 1, 2, 3, 4, 5, 6, 7,
                  8, 9, 10, 11, 59, 60, 61, 70]

    limiter = RateLimiter(max_calls=10, window_seconds=60)

    rate_results = []
    for index, timestamp in enumerate(timestamps):
        rate_results.append({
            "index": index,
            "timestamp": timestamp,
            "allowed": limiter.allow(timestamp)
        })

    pd.DataFrame(rate_results).to_csv(
        output_dir / "rate_limit_results.csv",
        index=False
    )

    print("Guard results:")
    print(guard_results.to_string(index=False))
    print(f"\nGuard tests passed: {tests['pass'].sum()}/{len(tests)}")

    print("\nRate limiter results:")
    print(pd.DataFrame(rate_results).to_string(index=False))

    print("\nGenerated:")
    print("outputs/guard_results.csv")
    print("outputs/rate_limit_results.csv")


if __name__ == "__main__":
    main()
