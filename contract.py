import json


# Single source of truth for the extraction contract.
CONTRACT = {
    "reasoning": {
        "type": "string",
        "description": "One sentence explaining the classification."
    },
    "customer_name": {
        "type": ["string", "null"]
    },
    "product": {
        "type": ["string", "null"]
    },
    "issue_type": {
        "type": "string",
        "enum": ["billing", "technical", "cancellation", "other"]
    },
    "urgency": {
        "type": "string",
        "enum": ["urgent", "normal", "low"]
    },
    "refund_requested": {
        "type": "boolean"
    },
    "amount_inr": {
        "type": ["number", "null"]
    }
}


def clean_for_prompt(text):
    """Remove exclamation marks and normalize whitespace."""
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    """Build the extraction prompt using the shared contract."""
    contract_text = json.dumps(CONTRACT, indent=2)

    prompt = (
        "Extract the information from the customer message.\n"
        "Write only valid JSON following this contract:\n"
        f"{contract_text}\n"
    )

    if feedback:
        prompt += f"\n{feedback}\n"

    # Keep MESSAGE as the final line. The mock extractor uses this marker.
    prompt += f"\nMESSAGE: {text}"

    return prompt


def check(result):
    """Return a list of validation problems."""
    problems = []

    if not isinstance(result, dict):
        return ["Response must be a JSON object."]

    expected_keys = set(CONTRACT.keys())
    actual_keys = set(result.keys())

    missing_keys = expected_keys - actual_keys
    extra_keys = actual_keys - expected_keys

    if missing_keys:
        problems.append(f"Missing keys: {sorted(missing_keys)}")

    if extra_keys:
        problems.append(f"Unexpected keys: {sorted(extra_keys)}")

    for key, rules in CONTRACT.items():
        if key not in result:
            continue

        value = result[key]
        allowed_types = rules["type"]
        if isinstance(allowed_types, str):
            allowed_types = [allowed_types]

        valid_type = False

        for expected_type in allowed_types:
            if expected_type == "string" and isinstance(value, str):
                valid_type = True
            elif expected_type == "boolean" and isinstance(value, bool):
                valid_type = True
            elif expected_type == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
                valid_type = True
            elif expected_type == "null" and value is None:
                valid_type = True

        if not valid_type:
            problems.append(
                f"{key} has invalid type. Expected {allowed_types}."
            )
            continue

        if "enum" in rules and value not in rules["enum"]:
            problems.append(
                f"{key} has invalid value '{value}'. "
                f"Allowed values: {rules['enum']}."
            )

    return problems

def parse(raw):
    """Parse strict JSON and require a JSON object. Never repair malformed output."""
    try:
        result = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(f"Invalid JSON: {exc}") from exc

    if not isinstance(result, dict):
        raise ValueError("Response must be a JSON object.")

    return result