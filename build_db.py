import csv
import sqlite3
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
DB_PATH = DATA_DIR / "care.db"
SCHEMA_PATH = BASE_DIR / "schema.sql"


def read_csv(file_path):
    with open(file_path, "r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def load_table(connection, table_name, columns, rows, transform=None):
    placeholders = ", ".join(["?"] * len(columns))
    column_names = ", ".join(columns)

    query = (
        f"INSERT INTO {table_name} ({column_names}) "
        f"VALUES ({placeholders})"
    )

    values = []

    for row in rows:
        record = [
            None if row[column] == "" else row[column]
            for column in columns
        ]

        if transform:
            record = transform(record)

        values.append(record)

    connection.executemany(query, values)


def main():
    DATA_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    connection = sqlite3.connect(DB_PATH)

    try:
        connection.execute("PRAGMA foreign_keys = ON")

        with open(SCHEMA_PATH, "r", encoding="utf-8") as file:
            connection.executescript(file.read())

        # Clear existing records so the script can be rerun.
        # Delete child tables before parent tables.
        for table in [
            "monthly_usage",
            "tickets",
            "subscribers",
            "agents",
            "plans",
        ]:
            connection.execute(f"DELETE FROM {table}")

        # 1. Load plans
        plans = read_csv(DATA_DIR / "plans.csv")
        load_table(
            connection,
            "plans",
            [
                "plan_id",
                "plan_name",
                "line",
                "monthly_price_inr",
                "data_cap_gb",
            ],
            plans,
        )

        # 2. Load agents
        agents = read_csv(DATA_DIR / "agents.csv")
        load_table(
            connection,
            "agents",
            [
                "agent_id",
                "agent_name",
                "city",
                "hours_before",
                "hours_after",
            ],
            agents,
        )

        # 3. Load subscribers
        subscribers = read_csv(DATA_DIR / "clean" / "subscribers.csv")

        subscriber_columns = [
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
        ]

        def convert_autopay(record):
            index = subscriber_columns.index("autopay")
            record[index] = 1 if record[index] == "Yes" else 0
            return record

        load_table(
            connection,
            "subscribers",
            subscriber_columns,
            subscribers,
            transform=convert_autopay,
        )

        # 4. Load tickets
        tickets = read_csv(DATA_DIR / "clean" / "tickets.csv")
        load_table(
            connection,
            "tickets",
            [
                "ticket_id",
                "subscriber_id",
                "created_at",
                "category",
                "channel",
                "priority",
                "city",
                "agent_id",
                "resolution_hours",
                "text",
            ],
            tickets,
        )

        # 5. Load monthly usage
        usage = read_csv(DATA_DIR / "clean" / "monthly_usage.csv")
        load_table(
            connection,
            "monthly_usage",
            ["subscriber_id", "month", "data_gb"],
            usage,
        )

        connection.commit()

        # Record database row counts
        table_names = [
            "plans",
            "subscribers",
            "agents",
            "tickets",
            "monthly_usage",
        ]

        with open(
            OUTPUT_DIR / "db_counts.csv",
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.writer(file)
            writer.writerow(["table", "rows"])

            for table in table_names:
                count = connection.execute(
                    f"SELECT COUNT(*) FROM {table}"
                ).fetchone()[0]

                writer.writerow([table, count])
                print(f"{table}: {count}")

        print("\nDatabase loaded successfully.")

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


if __name__ == "__main__":
    main()