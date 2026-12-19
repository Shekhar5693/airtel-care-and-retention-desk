import csv
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data" / "care.db"
OUTPUT_DIR = BASE_DIR / "outputs"


def main():
    connection = sqlite3.connect(DB_PATH)
    connection.execute("PRAGMA foreign_keys = ON")

    results = []

    def run_test(test_name, sql, values):
        try:
            connection.execute("SAVEPOINT constraint_test")
            connection.execute(sql, values)
            connection.execute("ROLLBACK TO constraint_test")
            connection.execute("RELEASE constraint_test")

            results.append({
                "test": test_name,
                "raised": False,
                "message": "No error raised",
            })

        except sqlite3.IntegrityError as error:
            connection.execute("ROLLBACK TO constraint_test")
            connection.execute("RELEASE constraint_test")

            results.append({
                "test": test_name,
                "raised": True,
                "message": str(error),
            })

    try:
        # 1. Unknown plan ID
        run_test(
            "fk_unknown_plan",
            """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, support_calls_30d,
                autopay, retention_offer_declined, churned
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("S_TEST1", "Test User", "9999999991", "Delhi", "P99",
             "one-year", 12, 500, 0, 1, 0, 0),
        )

        # 2. Duplicate primary key
        run_test(
            "pk_duplicate",
            """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, support_calls_30d,
                autopay, retention_offer_declined, churned
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("S0001", "Duplicate User", "9999999992", "Delhi", "P01",
             "one-year", 12, 500, 0, 1, 0, 0),
        )

        # 3. Duplicate phone number
        existing_phone = connection.execute(
            "SELECT phone FROM subscribers LIMIT 1"
        ).fetchone()[0]

        run_test(
            "unique_phone",
            """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, support_calls_30d,
                autopay, retention_offer_declined, churned
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("S_TEST3", "Phone Test", existing_phone, "Delhi", "P01",
             "one-year", 12, 500, 0, 1, 0, 0),
        )

        # 4. NULL name
        run_test(
            "not_null_name",
            """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, support_calls_30d,
                autopay, retention_offer_declined, churned
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("S_TEST4", None, "9999999994", "Delhi", "P01",
             "one-year", 12, 500, 0, 1, 0, 0),
        )

        # 5. Ticket for unknown subscriber
        run_test(
            "fk_unknown_subscriber",
            """
            INSERT INTO tickets (
                ticket_id, subscriber_id, created_at, category,
                channel, priority, city, agent_id, resolution_hours, text
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("T_TEST5", "S9999", "2026-01-01", "Billing",
             "Phone", "Low", "Delhi", "A01", 2.0, "Test ticket"),
        )

        # 6. Check defaults
        connection.execute("SAVEPOINT constraint_test")

        connection.execute(
            """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, autopay,
                retention_offer_declined, churned
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("S_TEST6", "Defaults Test", "9999999996", "Delhi", "P01",
             "one-year", 12, 500, 1, 0, 0),
        )

        defaults = connection.execute(
            """
            SELECT country, support_calls_30d
            FROM subscribers
            WHERE subscriber_id = ?
            """,
            ("S_TEST6",),
        ).fetchone()

        connection.execute("ROLLBACK TO constraint_test")
        connection.execute("RELEASE constraint_test")

        results.append({
            "test": "defaults",
            "raised": False,
            "message": (
                f"country={defaults[0]};"
                f"support_calls_30d={defaults[1]}"
            ),
        })

        # Save results
        OUTPUT_DIR.mkdir(exist_ok=True)

        with open(
            OUTPUT_DIR / "constraint_tests.csv",
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["test", "raised", "message"],
            )
            writer.writeheader()
            writer.writerows(results)

        print("Constraint test results:")
        for result in results:
            print(result)

    finally:
        connection.rollback()
        connection.close()


if __name__ == "__main__":
    main()