from __future__ import annotations

from typing import Any


def metric_value(metric: dict[str, Any] | None) -> float | None:
    if not isinstance(metric, dict):
        return None
    value = metric.get("value")
    return float(value) if isinstance(value, (int, float)) else None


def summarize_improvements(
    before: dict[str, Any], after: dict[str, Any]
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    before_wada = metric_value(before.get("wada_snr_db"))
    after_wada = metric_value(after.get("wada_snr_db"))
    if before_wada is not None and after_wada is not None:
        result["wada_snr_delta_db"] = float(after_wada - before_wada)

    before_nisqa = before.get("nisqa", {}) if isinstance(before, dict) else {}
    after_nisqa = after.get("nisqa", {}) if isinstance(after, dict) else {}
    if before_nisqa.get("available") and after_nisqa.get("available"):
        b = before_nisqa.get("values", {}).get("mos")
        a = after_nisqa.get("values", {}).get("mos")
        if isinstance(b, (int, float)) and isinstance(a, (int, float)):
            result["nisqa_mos_delta"] = float(a - b)

    before_dns = before.get("dnsmos", {}) if isinstance(before, dict) else {}
    after_dns = after.get("dnsmos", {}) if isinstance(after, dict) else {}
    if before_dns.get("available") and after_dns.get("available"):
        b = before_dns.get("values", {}).get("mos_overall")
        a = after_dns.get("values", {}).get("mos_overall")
        if isinstance(b, (int, float)) and isinstance(a, (int, float)):
            result["dnsmos_overall_delta"] = float(a - b)
    return result


def summarize_reference_improvements(
    before: dict[str, Any], after: dict[str, Any]
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in ("pesq_wb", "stoi", "snr_db", "si_sdr_db"):
        b = metric_value(before.get(key))
        a = metric_value(after.get(key))
        if b is not None and a is not None:
            result[f"{key}_delta"] = float(a - b)
    return result


def _cli() -> int:
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(
        description="Compare two AeroCom metric JSON objects and print metric deltas."
    )
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument(
        "--reference",
        action="store_true",
        help="Use the controlled-reference metric key set.",
    )
    args = parser.parse_args()
    before = json.loads(args.before.read_text(encoding="utf-8"))
    after = json.loads(args.after.read_text(encoding="utf-8"))
    fn = summarize_reference_improvements if args.reference else summarize_improvements
    print(json.dumps(fn(before, after), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
