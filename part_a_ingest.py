import os
import json
import time
import requests

from mock_api import MockTicketAPI

# Make an api request.
# Response containing 400 and 401 codes are needed to be ignored

def _request(api, page, per_page, headers):
    response = api.get(
        page=page,
        per_page=per_page,
        headers=headers
    )

    if response.status_code in (400,401):
        raise RuntimeError(
            f"API request failed with code {response.status_code}"
        )

    return response

# Fetch tickets using pagination
# Need to handle 429 response code, duplicates
def fetch_all(api, per_page=50, sleep=time.sleep):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")

    headers = {"Authorization": f"Bearer {token}"}

    fetched_rows = []
    page = 1

    stats = {
        "raw_rows": 0,
        "unique_tickets" : 0,
        "removed_duplicates": 0,
        "api_calls_made": 0,
        "page_number": 0,
        "rate_limit": 0,
        "timeout": 0,
        "waited_seconds": 0,
        "waits":[]
    }

    while True:

        failures = 0

        while True:
            stats["api_calls_made"] += 1

            try:

                response = _request(
                    api,
                    page,
                    per_page,
                    headers
                )

            except requests.exceptions.Timeout:
                stats["timeout"] += 1
                failures += 1

                if failures >= 5:
                    raise RuntimeError(
                        f"Max retries reached"
                    )

                wait_seconds = 2 ** (failures - 1)

                stats["waits"].append(wait_seconds)
                stats["waited_seconds"] += wait_seconds

                sleep(wait_seconds)

                continue

            except RuntimeError:
                raise

            if response.status_code == 429:

                stats["rate_limit"] += 1
                failures += 1

                if failures >= 5:
                    raise RuntimeError(
                        f"Max retries reached"
                    )

                retry_after = response.headers.get("Retry-After")

                if retry_after is not None:
                    wait_seconds = int(retry_after)
                else:
                    wait_seconds = 2 ** (failures-1)

                stats["waits"].append(wait_seconds)
                stats["waited_seconds"] += wait_seconds

                sleep(wait_seconds)

                continue

            if not response.ok:
                raise RuntimeError(
                    f"Un know API status: {response.status_code}"
                )

            # Success
            failures = 0

            fetched_data = response.json()

            if not fetched_data:
                break

            fetched_rows.extend(fetched_data)
            stats["page_number"] += 1

            break

        if not fetched_data:
            break

        page += 1

    stats["raw_rows"] = len(fetched_rows)

    # Remove duplicates

    rows = []
    known_ticket_ids = set()

    for ticket in fetched_rows:

        ticket_id = ticket["ticket_id"]

        if ticket_id not in known_ticket_ids:
            known_ticket_ids.add(ticket_id)
            rows.append(ticket)

    stats["unique_tickets"] = len(rows)

    stats["removed_duplicates"] = (
        stats["raw_rows"] - stats["unique_tickets"]
    )

    return rows, stats

# API operation with out auth in headers
def check_auth_failure():
    api = MockTicketAPI()

    try:
        _request(
            api,
            page=1,
            per_page=50,
            headers={}
        )
    except RuntimeError as error:
        status = int(str(error).split()[-1])

        return {
            "auth_fail" : status,
            "retried": False
        }

    raise RuntimeError(
        "Auth test suceeded. Should not have succeded!"
    )

def main():
    os.makedirs("outputs", exist_ok=True)

    api = MockTicketAPI()

    rows, stats = fetch_all(
        api,
        per_page=50,
        sleep=lambda seconds: None
    )

    auth_stat = check_auth_failure()

    report = {
        "raw_rows_fetched": stats["raw_rows"],
        "unique_tickets": stats["unique_tickets"],
        "duplicates_removed": stats["removed_duplicates"],
        "api_calls": stats["api_calls_made"],
        "pages_with_data": stats["page_number"],
        "rate_limited_429": stats["rate_limit"],
        "timeouts": stats["timeout"],
        "simulated_wait_seconds": stats["waited_seconds"],
        "auth_failure_status": auth_stat["auth_fail"],
        "auth_failure_retried": auth_stat["retried"]
    }

    with open(
        "outputs/ingest_report.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    print("Ticket ingestion completed.")
    print(json.dumps(report, indent=4))

if __name__ == "__main__":
    main()