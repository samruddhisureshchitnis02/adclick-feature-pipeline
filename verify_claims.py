"""Check every number in README.md against the saved results.

1. The README must equal the template filled with values read from results/.
2. Outside placeholders, the prose may not contain numbers, apart from a short
   list of names and settings (such as "p95" or "RTX 3060").
3. Statements in words ("beats the baseline") are tested against the results.
4. Headline numbers must also appear in the run logs.
"""

from __future__ import annotations

import re
import sys

from adclick.claims import README, RESULTS, TEMPLATE, Claim, split_template
from adclick.io import read_json

# Names, not measurements. Anything else with a digit must be a placeholder.
ALLOWED = [
    r"p50|p95|p99",
    r"\b(5 minutes|1 hour|24 hours|24-hour|one-minute)\b",
    r"RTX 3060 6 GB|Windows 11|WSL2|16 GB|10 GB|4 CPU cores|Python 3\.11",
    r"^\d+\. |^### Step \d+|k8s",  # list numbers and the folder name
    r"\b0 to 1\b|\b0\.5\b|\b1\.0\b",
]


def check_numbers() -> tuple[int, list[str]]:
    """Walk through the README beside the template and compare each claim."""
    errors: list[str] = []
    text = README.read_text(encoding="utf-8")
    pos = count = 0
    parts = split_template(TEMPLATE.read_text(encoding="utf-8"))
    for i, part in enumerate(parts):
        if isinstance(part, str):
            if not text.startswith(part, pos):
                errors.append(f"README text differs from the template near: {text[pos : pos + 80]!r}")
                break
            pos += len(part)
            continue
        after = parts[i + 1]
        assert isinstance(after, str)
        end = text.index(after, pos) if after else len(text)
        shown, want = text[pos:end], part.render()
        count += 1
        if shown != want:
            errors.append(f"README says {shown!r}, {part.source}:{part.path} says {want!r}")
        pos = end
    return count, errors


def check_no_loose_numbers() -> list[str]:
    """Find digits typed by hand in the prose."""
    literal = "\n".join(" " if isinstance(p, Claim) else p for p in split_template(TEMPLATE.read_text(encoding="utf-8")))
    literal = re.sub(r"```.*?```|`[^`]*`|\]\([^)]*\)", " ", literal, flags=re.S)
    for pattern in ALLOWED:
        literal = re.sub(pattern, " ", literal, flags=re.M)
    return [f"number without a source: {line.strip()!r}" for line in literal.splitlines() if re.search(r"\d", line)]


def _parity_ok(parity: dict) -> bool:
    return parity["user_24h"]["exact_share"] > 0.95 and parity["ad_24h"]["total_abs_error_share"] < 0.01


def _gateway_helped(before: list[dict], after: list[dict]) -> bool:
    idle_before = any(x["clients"] > 1 and x["busiest_worker_share"] > 0.95 for x in before)
    even_after = all(x["busiest_worker_share"] < 0.6 for x in after)
    # 4 and 16 clients are where one scorer used to sit idle.
    faster = all(a["requests_per_s"] > 1.2 * b["requests_per_s"] for a, b in zip(after[1:3], before[1:3], strict=True))
    return idle_before and even_after and faster


def check_statements() -> list[tuple[str, bool]]:
    """Things the README says in words."""
    model = read_json(RESULTS / "model_metrics.json")
    impact = read_json(RESULTS / "feature_impact.json")["groups"]
    audit = read_json(RESULTS / "leakage_audit.json")
    mon = read_json(RESULTS / "monitoring.json")
    load = read_json(RESULTS / "load_test.json")
    summary = read_json(RESULTS / "data_summary.json")
    since, device = summary["by_time_since_click"], {d["name"]: d["ctr"] for d in summary["by_device"]}
    before = read_json(RESULTS / "load_test_before_gateway.json")
    failover = read_json(RESULTS / "failover.json")
    live = read_json(RESULTS / "live_evaluation.json")
    drift = read_json(RESULTS / "drift.json")
    deep, lr, oracle = model["deep"], model["logistic_regression"], model["oracle"]
    return [
        ("the PyTorch model beats logistic regression on AUC and log loss", deep["auc"] > lr["auc"] and deep["log_loss"] < lr["log_loss"]),
        ("the simulator's own probability is the upper limit", oracle["auc"] > deep["auc"]),
        ("user history is the largest single gain", max(impact, key=lambda g: g["auc_gain"])["features"] == "+ user history"),
        ("the leakage audit passed with no mismatches", audit["passed"] and audit["values_mismatched"] == 0),
        ("time of day adds little next to ad/campaign CTR", 0 < impact[3]["auc_gain"] < 0.2 * impact[2]["auc_gain"]),
        (
            "the load balancer shares requests evenly and is faster where one scorer sat idle",
            _gateway_helped(before["levels"], load["levels"]),
        ),
        ("a single client is slower", load["levels"][0]["requests_per_s"] < before["levels"][0]["requests_per_s"]),
        ("the highest load is unchanged", abs(load["levels"][3]["requests_per_s"] / before["levels"][3]["requests_per_s"] - 1) < 0.1),
        ("a click in the last minute means a far higher click rate", since[0]["ctr"] > 4 * since[-1]["ctr"]),
        (
            "phones have the highest click rate and TVs the lowest",
            device["mobile"] == max(device.values()) and device["ctv"] == min(device.values()),
        ),
        ("freshness never reached the alert limit", mon["alerts"]["freshness"] == 0),
        ("a killed scorer was replaced", failover["scorers_seen"] == 3 and failover["scorers_at_end"] == 2),
        ("live AUC is close to the test day", abs(live["accuracy"]["auc"] - deep["auc"]) < 0.02),
        ("user counts nearly always match, and ad count error is small", _parity_ok(live["parity"])),
        (
            "drift alerts are about how many ads people see",
            "user_imps_1h" in drift["drifted"] and all(d.startswith("user_") for d in drift["drifted"]),
        ),
        ("no load test errors", load["total_errors"] == 0),
        ("no generator delivery failures", mon["generator"]["delivery_failures"] == 0),
    ]


def check_logs() -> list[str]:
    """Headline numbers must be in the log of the stage that produced them."""
    model = read_json(RESULTS / "model_metrics.json")
    deep, lr = model["deep"]["auc"], model["logistic_regression"]["auc"]
    live = read_json(RESULTS / "live_evaluation.json")["accuracy"]
    level = read_json(RESULTS / "load_test.json")["levels"][-1]
    wanted = {
        "05_train.log": [
            f"deep model: AUC {deep:.4f}",
            f"logistic regression: AUC {lr:.4f}",
        ],
        "11_generate_live.log": [f"'events_sent': {read_json(RESULTS / 'generator.json')['events_sent']}"],
        "13_load_test.log": [f"{level['clients']} clients: {level['requests_per_s']:.0f} req/s"],
        "15_evaluate_live.log": [f"live accuracy: AUC {live['auc']:.4f}"],
    }
    return [
        f"{name} does not contain {s!r}"
        for name, strings in wanted.items()
        for s in strings
        if s not in (RESULTS / "logs" / name).read_text(encoding="utf-8")
    ]


def main() -> int:
    count, errors = check_numbers()
    errors += check_no_loose_numbers()
    statements = check_statements()
    errors += [f"statement is not true: {s}" for s, ok in statements if not ok]
    errors += check_logs()
    for e in errors:
        print("FAIL", e)
    if not errors:
        print(f"OK: {count} numbers and {len(statements)} statements in README.md match results/ and the logs")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
