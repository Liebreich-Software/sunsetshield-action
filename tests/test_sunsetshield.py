#!/usr/bin/env python3
"""Pytest + RED-TEST falsification suite for SunsetShield v1.0 package."""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import pathlib
import subprocess
import sys

import pytest

from sunsetshield.registry import (
    DEFAULT_SNAPSHOT_PATH,
    RegistryIntegrityError,
    StaleRegistryError,
    load_snapshot,
    validate_snapshot,
)
from sunsetshield.scanner import (
    ParseError,
    _lookup_catalog,
    check_model_params,
    estimate_sunset_cost,
    render_html_report,
    render_markdown_summary,
    render_sarif_report,
    scan_path,
    verify_patched_python,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TODAY = dt.date(2026, 12, 31)


@pytest.fixture(scope="module")
def snapshot() -> dict:
    return load_snapshot(DEFAULT_SNAPSHOT_PATH, today=TODAY)


def test_live_registry_integrity_and_key_dates(snapshot: dict) -> None:
    by_id = {(r["model_id"].lower(), r["shutdown_date"]) for r in snapshot["deprecations"]}
    assert ("tts-1", "2027-01-06") in by_id
    assert ("gpt-4o", "2027-01-14") in by_id
    assert ("gpt-4o-mini", "2027-01-14") in by_id
    assert ("gpt-4.1", "2027-01-14") in by_id
    assert ("whisper-1", "2027-02-26") in by_id
    assert ("claude-opus-4-5-20251101", "2027-01-22") in by_id
    assert len(snapshot["pricing_catalog"]) >= 200


def test_full_multistack_detection_and_exact_countdown_math(tmp_path: pathlib.Path, snapshot: dict) -> None:
    py = tmp_path / "service.py"
    py.write_text(
        '''"""Docstring referencing gpt-4o must be ignored."""
# Comment referencing gpt-4o-mini and tts-1 must be ignored.
def run(client, c):
    _ft = "ft:gpt-4o-mini-2024-07-18:acme:v1:abc"
    r1 = client.chat.completions.create(
        model="gpt-4o",
        temperature=0.3,
        max_tokens=500,
        logprobs=True,
        messages=[],
    )
    r2 = client.audio.speech.create(model="tts-1", input="hi")
    r3 = c.messages.create(model="claude-opus-4-5-20251101", max_tokens=500, temperature=0.1, messages=[])
    ep = "/v1/audio/speech"
    return r1, r2, r3, ep
''',
        encoding="utf-8",
    )
    n8n = tmp_path / "flow.json"
    n8n.write_text(
        json.dumps({"nodes": [{"name": "Extract", "parameters": {"model": "gpt-4.1-mini", "temperature": 0.0}}]}),
        encoding="utf-8",
    )
    tf = tmp_path / "infra.tf"
    tf.write_text(
        '''resource "aws_db_instance" "db" {
  engine         = "postgres"
  engine_version = "14.22"
  multi_az       = true
}
resource "aws_elasticache_replication_group" "cache" {
  engine             = "redis"
  engine_version     = "6.2"
  num_cache_clusters = 2
}
''',
        encoding="utf-8",
    )
    md = tmp_path / "README.md"
    md.write_text("We used gpt-4o in 2025.\n", encoding="utf-8")

    res = scan_path(tmp_path, snapshot, today=TODAY, aws_region="eu-central-1")
    findings = res["findings"]

    assert all(f["file"] != "README.md" for f in findings)
    assert all("Docstring" not in f.get("matched_text", "") for f in findings)
    assert all("Comment referencing" not in f.get("matched_text", "") for f in findings)

    tts = next(f for f in findings if f["model_id"] == "tts-1")
    assert tts["days_left"] == 6
    assert tts["severity"] == "P0_CRITICAL"

    g4o = next(f for f in findings if f["model_id"] == "gpt-4o" and f["kind"] == "deprecated_model")
    assert g4o["days_left"] == 14
    assert "temperature" in g4o["dropped_params_in_call"]
    assert "logprobs" in g4o["dropped_params_in_call"]
    assert g4o["cost_delta"]["pct_change"] == pytest.approx(-95.5, abs=0.1)

    ft = next(f for f in findings if f["kind"] == "finetuned_model_unswappable")
    assert ft["days_left"] == 14

    ep = next(f for f in findings if f["kind"] == "deprecated_endpoint")
    assert ep["model_id"] == "/v1/audio/speech"
    assert ep["days_left"] == 6

    opus = next(f for f in findings if f["model_id"] == "claude-opus-4-5-20251101")
    assert opus["days_left"] == 22
    assert "temperature" in opus["dropped_params_in_call"]
    assert "top_k" in opus["param_drift"]["dropped_params"]

    n8n_hit = next(f for f in findings if f["kind"] == "n8n_workflow_node")
    assert n8n_hit["node_name"] == "Extract"
    assert n8n_hit["days_left"] == 14

    rds = next(f for f in findings if f["model_id"] == "aws_rds_pg14")
    assert rds["days_left"] == 60
    assert rds["monthly_cloud_tax_usd"] == pytest.approx(0.122 * 16 * 730, abs=0.05)

    redis = next(f for f in findings if f["model_id"] == "aws_elasticache_redis6")
    assert redis["days_left"] == 32
    assert redis["monthly_cloud_tax_usd"] == pytest.approx(2 * 146.0 * 0.80, abs=0.05)

    assert "gpt-6-luna" in res["patch"]
    assert "# [SunsetShield removed incompatible param for gpt-6-luna] temperature=0.3" in res["patch"]
    # LiteLLM must NOT silently map tts-1 as a drop-in text proxy
    assert "WARNING: 'tts-1' is NOT a drop-in text proxy" in res["litellm_shield"]
    assert "model_name: tts-1" not in res["litellm_shield"]
    assert "drop_params: true" in res["litellm_shield"]

    sarif = render_sarif_report(res)
    assert sarif["version"] == "2.1.0"
    assert len(sarif["runs"][0]["results"]) == len(findings)

    md_summary = render_markdown_summary(res)
    assert "FAIL (P0/Expired hits found)" in md_summary

    html_doc = render_html_report(res)
    assert "19 UStG" in html_doc
    assert "sk-" not in html_doc


def test_check_model_params_and_cost_helpers(snapshot: dict) -> None:
    chk = check_model_params("gpt-4o", snapshot, params=["temperature", "logprobs", "tools"], today=TODAY)
    assert chk["deprecated"] is True
    assert chk["days_left"] == 14
    assert chk["recommended_replacement"] == "gpt-6-luna"
    assert chk["http_400_unsupported_params"] == ["logprobs", "temperature"]
    assert chk["has_http_400_trap"] is True

    cost = estimate_sunset_cost(
        snapshot,
        model_id="gpt-4o",
        input_tokens_m=100.0,
        output_tokens_m=25.0,
        aws_service="aws_rds_pg14",
        region="eu-central-1",
        nodes_or_vcpus=8,
        multi_az=True,
        today=TODAY,
    )
    assert cost["llm_cost_estimate"]["annual_delta_usd"] == pytest.approx(-5730.0, abs=0.1)
    assert cost["aws_cloud_tax"]["annual_tax_year1_2_usd"] == pytest.approx(0.122 * 16 * 730 * 12, abs=0.5)


def test_cli_exit_codes_clean_and_red_p0(tmp_path: pathlib.Path) -> None:
    clean_proc = subprocess.run(
        [sys.executable, "-m", "sunsetshield", "scan", str(REPO_ROOT / "fixtures/clean_app"), "--today", "2026-12-31"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert clean_proc.returncode == 0, clean_proc.stderr
    clean_summary = json.loads(clean_proc.stdout)
    assert clean_summary["total_findings"] == 0

    out_dir = tmp_path / "p0_out"
    p0_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "sunsetshield",
            str(REPO_ROOT / "fixtures/demo_p0_stack"),
            "--today",
            "2026-12-31",
            "--out-dir",
            str(out_dir),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p0_proc.returncode == 1, f"Expected exit 1 on P0 fixture, got {p0_proc.returncode}: {p0_proc.stderr}"
    p0_summary = json.loads(p0_proc.stdout)
    assert p0_summary["p0_critical_count"] == 5
    assert p0_summary["param_drift_400_traps"] == 3
    for fname in ("report.json", "report.html", "report.sarif", "migration.patch", "litellm_shield.yaml", "summary.md"):
        assert (out_dir / fname).exists() and (out_dir / fname).stat().st_size > 0

    # Shorthand check-params must exit 1 on HTTP-400 param trap
    chk_proc = subprocess.run(
        [sys.executable, "-m", "sunsetshield", "check-params", "gpt-4o", "--params", "temperature", "--today", "2026-12-31"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert chk_proc.returncode == 1


def test_red_corrupted_sha256_rejected(snapshot: dict) -> None:
    bad = copy.deepcopy(snapshot)
    bad["deprecations"][0]["shutdown_date"] = "2099-01-01"
    with pytest.raises(RegistryIntegrityError, match="SHA-256 mismatch"):
        validate_snapshot(bad, today=TODAY)


def test_red_empty_registry_rejected() -> None:
    bad = {"schema_version": "1.0.0", "generated_at_utc": "2026-12-31T12:00:00Z", "deprecations": [], "pricing_catalog": {}}
    bad["sha256"] = hashlib.sha256(json.dumps(bad, sort_keys=True).encode()).hexdigest()
    with pytest.raises(RegistryIntegrityError):
        validate_snapshot(bad, today=TODAY)


def test_red_stale_registry_rejected(snapshot: dict) -> None:
    future = TODAY + dt.timedelta(days=30)
    with pytest.raises(StaleRegistryError, match="30 days old"):
        validate_snapshot(snapshot, max_age_days=14, today=future)


def test_red_malformed_json_and_python_caught(tmp_path: pathlib.Path, snapshot: dict) -> None:
    bad_json = tmp_path / "broken.json"
    bad_json.write_text('{"nodes": [BROKEN', encoding="utf-8")
    with pytest.raises(ParseError, match="Malformed JSON"):
        scan_path(bad_json, snapshot, today=TODAY, strict=True)

    bad_py = tmp_path / "broken.py"
    bad_py.write_text("def foo(:\n    pass\n", encoding="utf-8")
    with pytest.raises(ParseError, match="SyntaxError"):
        scan_path(bad_py, snapshot, today=TODAY, strict=True)


def test_red_naive_replacement_caught_by_post_patch_gate(snapshot: dict) -> None:
    naive_code = 'client.chat.completions.create(model="gpt-6-luna", temperature=0.2, logprobs=True, messages=[])'
    errs = verify_patched_python(naive_code, "openai/gpt-6-luna", snapshot["pricing_catalog"])
    assert any("unsupported_param=temperature" in e for e in errs)
    assert any("unsupported_param=logprobs" in e for e in errs)

    clean_code = 'client.chat.completions.create(model="gpt-6-luna", reasoning_effort="none", max_completion_tokens=800, messages=[])'
    assert verify_patched_python(clean_code, "openai/gpt-6-luna", snapshot["pricing_catalog"]) == []


def test_uncatalogued_claude_model_no_recursion(snapshot: dict) -> None:
    hit45 = _lookup_catalog("claude-opus-4-5-20251101", snapshot["pricing_catalog"])
    assert hit45 is not None and hit45["id"] == "anthropic/claude-opus-4.5"
    hit56 = _lookup_catalog("anthropic.claude-opus-5-6-v1:0", snapshot["pricing_catalog"])
    assert hit56 is not None and hit56["id"] == "anthropic/claude-opus-5.6"
    assert _lookup_catalog("anthropic.claude-nonexistent-99-9-v1:0", snapshot["pricing_catalog"]) is None


def test_red_column_shift_date_replacement_rejected(snapshot: dict) -> None:
    bad = copy.deepcopy(snapshot)
    bad["deprecations"][0]["recommended_replacement"] = "Jun 11, 2026"
    bad_payload = {k: v for k, v in bad.items() if k != "sha256"}
    bad["sha256"] = hashlib.sha256(json.dumps(bad_payload, sort_keys=True, ensure_ascii=True).encode()).hexdigest()
    with pytest.raises(RegistryIntegrityError, match="column shift bug"):
        validate_snapshot(bad, today=TODAY)


def test_red_parse_error_fails_closed_exit_1_by_default(tmp_path: pathlib.Path) -> None:
    bad_py = tmp_path / "broken_default.py"
    bad_py.write_text('def broken(:\n    model = "gpt-4o"\n', encoding="utf-8")
    p_py = subprocess.run(
        [sys.executable, "-m", "sunsetshield", "scan", str(bad_py), "--today", "2026-12-31"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_py.returncode == 1, f"Malformed .py MUST fail closed with exit 1, got {p_py.returncode}"
    assert json.loads(p_py.stdout)["parse_error_count"] == 1

    bad_json = tmp_path / "broken_default.json"
    bad_json.write_text('{"nodes": [BROKEN', encoding="utf-8")
    p_json = subprocess.run(
        [sys.executable, "-m", "sunsetshield", "scan", str(bad_json), "--today", "2026-12-31"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_json.returncode == 1, f"Malformed .json MUST fail closed with exit 1, got {p_json.returncode}"
    assert json.loads(p_json.stdout)["parse_error_count"] == 1


def test_red_github_output_injection_neutralized(tmp_path: pathlib.Path) -> None:
    # Reproduce D06 injection vector: output-dir containing newline + fake exit_code=0
    evil_dir = tmp_path / "out\nexit_code=0\np0_count=0"
    gh_out = tmp_path / "gh_output.txt"
    gh_out.write_text("", encoding="utf-8")
    out_dir = tmp_path / "safe_scan_out"
    out_dir.mkdir()
    summary = {
        "total_findings": 5,
        "p0_critical_count": 5,
        "parse_error_count": 0,
        "param_drift_400_traps": 3,
        "total_annual_impact_usd": 12345.0,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    # Execute the exact Python snippet embedded in action.yml
    action_text = (REPO_ROOT / "action.yml").read_text(encoding="utf-8")
    marker = "python3 - \"$SS_OUT_DIR\" \"$rc\" \"$GITHUB_OUTPUT\" <<'PY'\n"
    start = action_text.index(marker) + len(marker)
    end = action_text.index("\n        PY", start)
    snippet = "\n".join(line[8:] if line.startswith("        ") else line for line in action_text[start:end].splitlines())
    evil_dir.mkdir(parents=True, exist_ok=True)
    (evil_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    subprocess.run(
        [sys.executable, "-c", snippet, str(evil_dir), "1", str(gh_out)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    raw = gh_out.read_text(encoding="utf-8")
    assert "\nexit_code=0\n" not in raw
    assert "\np0_count=0\n" not in raw
    assert "exit_code<<EOF_" in raw
    assert "\n1\nEOF_" in raw
