#!/usr/bin/env python3
"""SunsetShield zero-dependency MCP stdio server (`sunsetshield-mcp`).

Implements Model Context Protocol JSON-RPC 2.0 over stdio (newline-delimited JSON)
using Python stdlib only. Zero stdout noise — diagnostics go strictly to stderr.

Exposed tools:
  - scan_deprecations: scan a local file or repo directory for retiring models,
    dead endpoints, fine-tunes, n8n workflows, HTTP-400 param traps & AWS Cloud-Tax.
  - check_model_params: verify deprecation date & HTTP-400 dropped parameters
    between a source model and its replacement (plus optional supplied kwargs).
  - estimate_sunset_cost: calculate LLM token migration bill delta and/or
    AWS Extended Support Cloud-Tax (RDS PG14 / ElastiCache Redis 6).
"""
from __future__ import annotations

import datetime as dt
import json
import pathlib
import sys
from typing import Any

from . import __version__
from .registry import DEFAULT_SNAPSHOT_PATH, RegistryIntegrityError, StaleRegistryError, load_snapshot
from .scanner import ParseError, check_model_params, estimate_sunset_cost, scan_path

SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")

TOOLS: list[dict[str, Any]] = [
    {
        "name": "scan_deprecations",
        "description": (
            "Scan a local file or repository directory for retiring AI model IDs (OpenAI, Anthropic, "
            "Google, OpenRouter), dead REST endpoints (/v1/audio/speech, /v1/audio/translations), "
            "un-swappable fine-tuned IDs, HTTP-400 parameter-drift traps, n8n JSON workflows, and "
            "AWS Extended Support Cloud-Tax (RDS PG14, ElastiCache Redis 6). Returns summary, findings, "
            "unified diff patch, and LiteLLM fallback router config."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_path": {"type": "string", "description": "Path to file or directory to scan."},
                "include_docs": {"type": "boolean", "default": False, "description": "Include .md/.rst/.txt files and comments."},
                "aws_region": {"type": "string", "default": "eu-central-1", "description": "AWS region for RDS PG14 surcharge math."},
                "strict": {"type": "boolean", "default": False, "description": "Fail hard on malformed Python/JSON syntax."},
                "today": {"type": "string", "description": "Optional ISO date override YYYY-MM-DD."},
                "max_age_days": {"type": "integer", "default": 14, "description": "Max permitted snapshot age in days."},
            },
            "required": ["target_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "check_model_params",
        "description": (
            "Check deprecation status, official replacement, and HTTP-400 parameter-drift traps "
            "(e.g. temperature, top_p, logprobs, top_k dropped in gpt-6-luna / claude-opus-5.6) using "
            "verified OpenRouter supported_parameters metadata."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "model_id": {"type": "string", "description": "Source model ID (e.g. gpt-4o or claude-opus-4-5-20251101)."},
                "replacement_id": {"type": "string", "description": "Optional target model ID override."},
                "params": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of request kwargs to validate for HTTP-400 errors.",
                },
                "today": {"type": "string", "description": "Optional ISO date override YYYY-MM-DD."},
                "max_age_days": {"type": "integer", "default": 14},
            },
            "required": ["model_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "estimate_sunset_cost",
        "description": (
            "Estimate monthly/annual LLM token bill delta for migrating a retiring model and/or "
            "avoidable AWS Extended Support surcharges (RDS PostgreSQL 14, ElastiCache Redis OSS 6)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "model_id": {"type": "string", "description": "Optional retiring LLM model ID."},
                "replacement_id": {"type": "string", "description": "Optional target replacement model ID."},
                "input_tokens_m_per_month": {"type": "number", "default": 100.0},
                "output_tokens_m_per_month": {"type": "number", "default": 25.0},
                "aws_service": {
                    "type": "string",
                    "enum": ["aws_rds_pg14", "aws_elasticache_redis6", "rds_pg14", "redis6"],
                    "description": "Optional AWS Extended Support service rule.",
                },
                "region": {"type": "string", "default": "eu-central-1"},
                "nodes_or_vcpus": {"type": "integer", "description": "vCPUs per RDS node or ElastiCache node count."},
                "multi_az": {"type": "boolean", "default": False},
                "today": {"type": "string", "description": "Optional ISO date override YYYY-MM-DD."},
                "max_age_days": {"type": "integer", "default": 14},
            },
            "additionalProperties": False,
        },
    },
]


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _tool_text(payload: dict[str, Any], *, is_error: bool = False) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
        "isError": is_error,
    }


def handle_tool_call(name: str, arguments: dict[str, Any], *, registry_path: pathlib.Path = DEFAULT_SNAPSHOT_PATH) -> dict[str, Any]:
    if not isinstance(arguments, dict):
        return _tool_text({"error": "InvalidParams", "message": "arguments must be an object"}, is_error=True)
    try:
        today = dt.date.fromisoformat(str(arguments["today"])) if arguments.get("today") else dt.date.today()
        max_age = int(arguments.get("max_age_days", 14))
        snapshot = load_snapshot(registry_path, max_age_days=max_age, today=today)

        if name == "scan_deprecations":
            raw_target = arguments.get("target_path")
            if not isinstance(raw_target, str) or not raw_target.strip():
                return _tool_text({"error": "InvalidParams", "message": "target_path is required"}, is_error=True)
            target = pathlib.Path(raw_target).expanduser()
            if not target.exists():
                return _tool_text({"error": "NotFound", "message": f"Path does not exist: {target}"}, is_error=True)
            result = scan_path(
                target,
                snapshot,
                today=today,
                include_docs=bool(arguments.get("include_docs", False)),
                strict=bool(arguments.get("strict", False)),
                aws_region=str(arguments.get("aws_region", "eu-central-1")),
            )
            return _tool_text(result)

        if name == "check_model_params":
            mid = arguments.get("model_id")
            if not isinstance(mid, str) or not mid.strip():
                return _tool_text({"error": "InvalidParams", "message": "model_id is required"}, is_error=True)
            params = arguments.get("params")
            if params is not None and (not isinstance(params, list) or not all(isinstance(x, str) for x in params)):
                return _tool_text({"error": "InvalidParams", "message": "params must be a list of strings"}, is_error=True)
            out = check_model_params(
                mid,
                snapshot,
                replacement_id=arguments.get("replacement_id"),
                params=params,
                today=today,
            )
            return _tool_text(out)

        if name == "estimate_sunset_cost":
            out = estimate_sunset_cost(
                snapshot,
                model_id=arguments.get("model_id"),
                replacement_id=arguments.get("replacement_id"),
                input_tokens_m=float(arguments.get("input_tokens_m_per_month", 100.0)),
                output_tokens_m=float(arguments.get("output_tokens_m_per_month", 25.0)),
                aws_service=arguments.get("aws_service"),
                region=str(arguments.get("region", "eu-central-1")),
                nodes_or_vcpus=arguments.get("nodes_or_vcpus"),
                multi_az=bool(arguments.get("multi_az", False)),
                today=today,
            )
            return _tool_text(out)

        return _tool_text({"error": "UnknownTool", "message": f"Unknown tool: {name}"}, is_error=True)
    except (RegistryIntegrityError, StaleRegistryError, ParseError, ValueError, TypeError) as exc:
        return _tool_text({"error": type(exc).__name__, "message": str(exc)}, is_error=True)


def handle_request(message: dict[str, Any], *, registry_path: pathlib.Path = DEFAULT_SNAPSHOT_PATH) -> dict[str, Any] | None:
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
        return _jsonrpc_error(message.get("id") if isinstance(message, dict) else None, -32600, "Invalid Request")

    method = message.get("method")
    req_id = message.get("id")
    is_notification = "id" not in message

    if method == "notifications/initialized" or method == "notifications/cancelled":
        return None

    if method == "initialize":
        params = message.get("params") or {}
        client_ver = params.get("protocolVersion")
        chosen = client_ver if client_ver in SUPPORTED_PROTOCOL_VERSIONS else SUPPORTED_PROTOCOL_VERSIONS[0]
        return _jsonrpc_result(
            req_id,
            {
                "protocolVersion": chosen,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "sunsetshield-mcp", "version": __version__},
            },
        )

    if method == "ping":
        return _jsonrpc_result(req_id, {})

    if method == "tools/list":
        return _jsonrpc_result(req_id, {"tools": TOOLS})

    if method == "tools/call":
        params = message.get("params")
        if not isinstance(params, dict) or not isinstance(params.get("name"), str):
            return _jsonrpc_error(req_id, -32602, "Invalid params: tools/call requires 'name'")
        result = handle_tool_call(params["name"], params.get("arguments") or {}, registry_path=registry_path)
        return None if is_notification else _jsonrpc_result(req_id, result)

    if is_notification:
        return None
    return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")


def serve_stdio(*, registry_path: pathlib.Path = DEFAULT_SNAPSHOT_PATH) -> int:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = _jsonrpc_error(None, -32700, f"Parse error: {exc}")
        else:
            resp = handle_request(msg, registry_path=registry_path)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, separators=(",", ":")) + "\n")
            sys.stdout.flush()
    return 0


def main() -> int:
    return serve_stdio()


if __name__ == "__main__":
    raise SystemExit(main())
