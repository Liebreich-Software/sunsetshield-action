#!/usr/bin/env python3
"""Real subprocess JSON-RPC 2.0 stdio verification + RED tests for sunsetshield-mcp."""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _run_mcp(messages: list[str]) -> tuple[list[dict], str, int]:
    payload = "\n".join(messages) + "\n"
    proc = subprocess.run(
        [sys.executable, "-m", "sunsetshield.mcp_server"],
        cwd=REPO_ROOT,
        input=payload,
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )
    responses = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    return responses, proc.stderr, proc.returncode


def test_mcp_stdio_end_to_end() -> None:
    demo_dir = str(REPO_ROOT / "fixtures/demo_p0_stack")
    clean_dir = str(REPO_ROOT / "fixtures/clean_app")
    reqs = [
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "pytest", "version": "1.0"}}}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
        json.dumps({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "scan_deprecations", "arguments": {"target_path": demo_dir, "today": "2026-12-31"}}}),
        json.dumps({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "scan_deprecations", "arguments": {"target_path": clean_dir, "today": "2026-12-31"}}}),
        json.dumps({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "check_model_params", "arguments": {"model_id": "gpt-4o", "params": ["temperature", "top_p", "logprobs", "tools"], "today": "2026-12-31"}}}),
        json.dumps({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "estimate_sunset_cost", "arguments": {"model_id": "gpt-4o", "input_tokens_m_per_month": 100, "output_tokens_m_per_month": 25, "aws_service": "aws_rds_pg14", "region": "eu-central-1", "nodes_or_vcpus": 8, "multi_az": True, "today": "2026-12-31"}}}),
        # RED tests: missing path, unknown tool, unknown method, malformed JSON
        json.dumps({"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "scan_deprecations", "arguments": {"target_path": "/nonexistent/sunsetshield/path", "today": "2026-12-31"}}}),
        json.dumps({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "does_not_exist", "arguments": {"today": "2026-12-31"}}}),
        json.dumps({"jsonrpc": "2.0", "id": 10, "method": "unknown/method"}),
        "{not valid json",
    ]
    resps, stderr, rc = _run_mcp(reqs)
    assert rc == 0, stderr
    assert stderr == "", f"Unexpected stderr noise: {stderr}"
    # 11 responses (notification emits zero response!)
    assert len(resps) == 11, f"Expected 11 responses, got {len(resps)}: {resps}"

    by_id = {r["id"]: r for r in resps if r.get("id") is not None}

    assert by_id[1]["result"]["protocolVersion"] == "2025-03-26"
    assert by_id[1]["result"]["serverInfo"]["name"] == "sunsetshield-mcp"
    assert by_id[2]["result"] == {}

    tool_names = {t["name"] for t in by_id[3]["result"]["tools"]}
    assert tool_names == {"scan_deprecations", "check_model_params", "estimate_sunset_cost"}

    demo_payload = json.loads(by_id[4]["result"]["content"][0]["text"])
    assert by_id[4]["result"]["isError"] is False
    assert demo_payload["summary"]["p0_critical_count"] == 5
    assert demo_payload["summary"]["param_drift_400_traps"] == 3

    clean_payload = json.loads(by_id[5]["result"]["content"][0]["text"])
    assert clean_payload["summary"]["total_findings"] == 0

    param_payload = json.loads(by_id[6]["result"]["content"][0]["text"])
    assert param_payload["has_http_400_trap"] is True
    assert param_payload["http_400_unsupported_params"] == ["logprobs", "temperature", "top_p"]
    assert param_payload["days_left"] == 14

    cost_payload = json.loads(by_id[7]["result"]["content"][0]["text"])
    assert cost_payload["llm_cost_estimate"]["pct_change"] == -95.5
    assert cost_payload["aws_cloud_tax"]["annual_tax_year1_2_usd"] == 17099.52

    # RED checks must return explicit errors
    assert by_id[8]["result"]["isError"] is True
    assert "NotFound" in by_id[8]["result"]["content"][0]["text"]
    assert by_id[9]["result"]["isError"] is True
    assert "UnknownTool" in by_id[9]["result"]["content"][0]["text"]
    assert by_id[10]["error"]["code"] == -32601

    parse_err = next(r for r in resps if r.get("id") is None)
    assert parse_err["error"]["code"] == -32700


if __name__ == "__main__":
    test_mcp_stdio_end_to_end()
    print("MCP_STDIO_PASS (11/11 checks incl. 4 RED tests)")
