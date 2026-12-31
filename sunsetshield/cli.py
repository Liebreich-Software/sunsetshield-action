#!/usr/bin/env python3
"""SunsetShield zero-dependency CLI (`sunsetshield`)."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys

from . import __version__
from .registry import (
    DEFAULT_SNAPSHOT_PATH,
    RegistryIntegrityError,
    StaleRegistryError,
    build_live_snapshot,
    load_snapshot,
    save_snapshot,
)
from .scanner import (
    ParseError,
    check_model_params,
    estimate_sunset_cost,
    render_html_report,
    render_markdown_summary,
    render_sarif_report,
    scan_path,
)

SUBCOMMANDS = {"scan", "check-params", "estimate-cost", "sync"}


def _add_common_registry_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--registry", type=pathlib.Path, default=DEFAULT_SNAPSHOT_PATH)
    parser.add_argument("--max-age-days", type=int, default=14)
    parser.add_argument("--today", default=None, help="Override ISO date YYYY-MM-DD (deterministic tests)")


def _cmd_scan(args: argparse.Namespace) -> int:
    today = dt.date.fromisoformat(args.today) if args.today else dt.date.today()
    snapshot = load_snapshot(args.registry, max_age_days=args.max_age_days, today=today)
    if not args.target.exists():
        print(json.dumps({"error": f"Target path does not exist: {args.target}"}), file=sys.stderr)
        return 2
    result = scan_path(
        args.target,
        snapshot,
        today=today,
        include_docs=args.include_docs,
        strict=args.strict,
        aws_region=args.aws_region,
    )

    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (args.out_dir / "report.html").write_text(render_html_report(result), encoding="utf-8")
        (args.out_dir / "report.sarif").write_text(json.dumps(render_sarif_report(result), indent=2), encoding="utf-8")
        (args.out_dir / "migration.patch").write_text(result["patch"], encoding="utf-8")
        (args.out_dir / "litellm_shield.yaml").write_text(result["litellm_shield"], encoding="utf-8")
        (args.out_dir / "summary.md").write_text(render_markdown_summary(result), encoding="utf-8")

    if args.sarif:
        args.sarif.parent.mkdir(parents=True, exist_ok=True)
        args.sarif.write_text(json.dumps(render_sarif_report(result), indent=2), encoding="utf-8")

    if args.summary_md:
        args.summary_md.parent.mkdir(parents=True, exist_ok=True)
        args.summary_md.write_text(render_markdown_summary(result), encoding="utf-8")

    if args.format == "json":
        print(json.dumps(result["summary"], indent=2))
    elif args.format == "full-json":
        print(json.dumps(result, indent=2))
    elif args.format == "sarif":
        print(json.dumps(render_sarif_report(result), indent=2))
    elif args.format == "html":
        print(render_html_report(result))
    elif args.format == "patch":
        print(result["patch"], end="")
    elif args.format == "litellm":
        print(result["litellm_shield"], end="")
    elif args.format == "markdown":
        print(render_markdown_summary(result))
    else:
        print(json.dumps(result["summary"], indent=2))

    if args.no_fail:
        return 0
    return 1 if (result["summary"]["p0_critical_count"] > 0 or result["summary"].get("parse_error_count", 0) > 0) else 0


def _cmd_check_params(args: argparse.Namespace) -> int:
    today = dt.date.fromisoformat(args.today) if args.today else dt.date.today()
    snapshot = load_snapshot(args.registry, max_age_days=args.max_age_days, today=today)
    params = [p.strip() for p in args.params.split(",") if p.strip()] if args.params else None
    out = check_model_params(
        args.model_id,
        snapshot,
        replacement_id=args.replacement,
        params=params,
        today=today,
    )
    print(json.dumps(out, indent=2))
    return 1 if (out["has_http_400_trap"] or out["severity"] in {"EXPIRED_404", "P0_CRITICAL"}) else 0


def _cmd_estimate_cost(args: argparse.Namespace) -> int:
    today = dt.date.fromisoformat(args.today) if args.today else dt.date.today()
    snapshot = load_snapshot(args.registry, max_age_days=args.max_age_days, today=today)
    out = estimate_sunset_cost(
        snapshot,
        model_id=args.model,
        replacement_id=args.replacement,
        input_tokens_m=args.input_m,
        output_tokens_m=args.output_m,
        aws_service=args.aws_service,
        region=args.region,
        nodes_or_vcpus=args.count,
        multi_az=args.multi_az,
        today=today,
    )
    print(json.dumps(out, indent=2))
    return 0


def _cmd_sync(args: argparse.Namespace) -> int:
    snap = build_live_snapshot()
    save_snapshot(snap, args.out)
    print(
        json.dumps(
            {
                "status": "SYNC_OK",
                "output": str(args.out),
                "sha256": snap["sha256"][:16],
                "deprecations": len(snap["deprecations"]),
                "openrouter_models": len(snap["pricing_catalog"]),
                "sources": snap["sources"],
            },
            indent=2,
        )
    )
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sunsetshield",
        description="Zero-dependency AST-aware AI model sunset, HTTP-400 param-drift & AWS Cloud-Tax scanner.",
    )
    parser.add_argument("--version", action="version", version=f"sunsetshield {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="Scan a file or repository directory")
    p_scan.add_argument("target", type=pathlib.Path, help="File or directory to scan")
    p_scan.add_argument("--out-dir", type=pathlib.Path, default=None)
    p_scan.add_argument("--sarif", type=pathlib.Path, default=None)
    p_scan.add_argument("--summary-md", type=pathlib.Path, default=None)
    p_scan.add_argument(
        "--format",
        choices=("json", "full-json", "sarif", "html", "patch", "litellm", "markdown"),
        default="json",
    )
    p_scan.add_argument("--include-docs", action="store_true")
    p_scan.add_argument("--strict", action="store_true")
    p_scan.add_argument("--no-fail", action="store_true", help="Always exit 0 even when P0 hits are found")
    p_scan.add_argument("--aws-region", default="eu-central-1")
    _add_common_registry_args(p_scan)
    p_scan.set_defaults(func=_cmd_scan)

    p_chk = sub.add_parser("check-params", help="Check model deprecation & HTTP-400 parameter traps")
    p_chk.add_argument("model_id", help="Model ID (e.g. gpt-4o or claude-opus-4-5-20251101)")
    p_chk.add_argument("--replacement", default=None, help="Optional target replacement model ID")
    p_chk.add_argument("--params", default=None, help="Comma-separated kwargs to verify against target model")
    _add_common_registry_args(p_chk)
    p_chk.set_defaults(func=_cmd_check_params)

    p_cost = sub.add_parser("estimate-cost", help="Estimate LLM token cost delta and/or AWS Extended Support tax")
    p_cost.add_argument("--model", default=None)
    p_cost.add_argument("--replacement", default=None)
    p_cost.add_argument("--input-m", type=float, default=100.0)
    p_cost.add_argument("--output-m", type=float, default=25.0)
    p_cost.add_argument("--aws-service", default=None, help="aws_rds_pg14 or aws_elasticache_redis6")
    p_cost.add_argument("--region", default="eu-central-1")
    p_cost.add_argument("--count", type=int, default=None, help="vCPUs per DB node or ElastiCache node count")
    p_cost.add_argument("--multi-az", action="store_true")
    _add_common_registry_args(p_cost)
    p_cost.set_defaults(func=_cmd_estimate_cost)

    p_sync = sub.add_parser("sync", help="Refresh registry snapshot live from OpenAI, Anthropic & OpenRouter")
    p_sync.add_argument("--out", type=pathlib.Path, default=DEFAULT_SNAPSHOT_PATH)
    p_sync.set_defaults(func=_cmd_sync)

    return parser


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Ergonomic shorthand: `sunsetshield ./src` maps to `sunsetshield scan ./src`
    if raw_argv and raw_argv[0] not in SUBCOMMANDS and raw_argv[0] not in {"-h", "--help", "--version"}:
        raw_argv = ["scan", *raw_argv]
    parser = _build_parser()
    args = parser.parse_args(raw_argv)
    try:
        return int(args.func(args))
    except (RegistryIntegrityError, StaleRegistryError, ParseError, ValueError) as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
