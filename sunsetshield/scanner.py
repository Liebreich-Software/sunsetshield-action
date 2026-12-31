#!/usr/bin/env python3
"""SunsetShield v1.0 — AST-Aware AI Model Sunset, Param-Drift & Cloud-Tax Scanner.

Zero external dependencies (Python 3.10+ stdlib only).
Detects 6 failure classes missed by naive grep / sed:
  1. Hard HTTP 404 retiring model IDs (OpenAI, Anthropic, Google, OpenRouter) + exact days-left
  2. Un-swappable fine-tuned IDs (`ft:gpt-4o*`, `ft:gpt-4.1*`)
  3. Dead API endpoints (`/v1/audio/speech` w/ tts-1 in 6d, `/v1/audio/translations` in 57d)
  4. HTTP 400 breaking parameter-drift traps (`temperature`, `top_p`, `stop`, `logprobs`, `top_k`)
     computed LIVE from OpenRouter `supported_parameters` set difference
  5. Exact token cost arbitrage / bill-shock delta (e.g. gpt-4o -> gpt-6-luna = -95.5% blended)
  6. AWS Extended Support Cloud-Tax (Terraform/CFN/YAML pinning Redis 6 [+80%] or RDS PG14)
"""
from __future__ import annotations

import ast
import datetime as dt
import difflib
import html
import json
import pathlib
import re
from typing import Any

from . import __version__
from .registry import canonical_model_id

SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build", ".next", "sunsetshield-out"}
CODE_EXTS = {".py", ".js", ".ts", ".jsx", ".tsx", ".mjs", ".cjs", ".go", ".rs", ".java", ".rb", ".php"}
CONFIG_EXTS = {".json", ".yaml", ".yml", ".toml", ".env", ".ini", ".cfg", ".tf", ".tfvars", ".hcl"}
DOC_EXTS = {".md", ".rst", ".txt"}

NON_DROPIN_AUDIO_MODELS = frozenset({"tts-1", "tts-1-hd", "gpt-4o-mini-tts", "whisper-1"})

LEGACY_DANGEROUS_PARAMS = (
    "temperature",
    "top_p",
    "top_k",
    "frequency_penalty",
    "presence_penalty",
    "logit_bias",
    "logprobs",
    "top_logprobs",
    "stop",
    "prediction",
    "web_search_options",
)

DEFAULT_INPUT_M_PER_MONTH = 100.0
DEFAULT_OUTPUT_M_PER_MONTH = 25.0


class ParseError(ValueError):
    """Raised when strict parsing fails on a malformed input file."""


class PostPatchVerificationError(RuntimeError):
    """Raised if a generated migration patch still leaves known HTTP 400 / 404 traps."""


def _severity(days_left: int) -> str:
    if days_left <= 0:
        return "EXPIRED_404"
    if days_left <= 14:
        return "P0_CRITICAL"
    if days_left <= 30:
        return "P1_HIGH"
    if days_left <= 60:
        return "P2_MEDIUM"
    return "P3_WATCH"


def _clean_replacement(raw: str) -> str:
    tok = canonical_model_id(raw)
    if tok and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._:/-]*", tok):
        return tok
    return raw.strip()


def _lookup_catalog(model_id: str, catalog: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    low = model_id.lower().strip()
    if not low:
        return None
    candidates = [low]
    # Normalize Anthropic hyphen versions (claude-opus-5-6 -> claude-opus-5.6)
    hyphen_to_dot = re.sub(r"(claude-(?:opus|sonnet|haiku|fable|mythos)-\d+)-(\d+)\b", r"\1.\2", low)
    if hyphen_to_dot != low:
        candidates.append(hyphen_to_dot)
    for c in list(candidates):
        base = re.sub(r"-\d{4}-?\d{2}-?\d{2}$", "", c)
        if base != c and base not in candidates:
            candidates.append(base)
    for c in candidates:
        for key in (c, "openai/" + c, "anthropic/" + c, "google/" + c):
            if key in catalog:
                return catalog[key]
    # Bedrock ARN dot-notation e.g. anthropic.claude-opus-5-6-v1:0
    m = re.search(r"(claude-[a-z0-9.-]+)", low)
    if m:
        inner = re.sub(r"-v\d+(?::\d+)?$", "", m.group(1))
        if inner != low:
            return _lookup_catalog(inner, catalog)
    return None


def _compute_param_drift(src_id: str, dst_id: str, catalog: dict[str, dict[str, Any]]) -> dict[str, Any]:
    clean_dst = _clean_replacement(dst_id)
    src = _lookup_catalog(src_id, catalog)
    dst = _lookup_catalog(clean_dst, catalog)
    if not dst:
        return {
            "dropped_params": [],
            "added_params": [],
            "src_param_count": len(src.get("supported_parameters") or []) if src else 0,
            "dst_param_count": 0,
            "max_tokens_warning": False,
            "reasoning_effort_note": False,
        }
    dst_p = set(dst.get("supported_parameters") or [])
    if src:
        src_p = set(src.get("supported_parameters") or [])
    elif "claude-" in src_id.lower():
        src_p = {"temperature", "top_p", "top_k", "stop", "max_tokens", "tools", "tool_choice"}
    else:
        return {
            "dropped_params": [],
            "added_params": sorted(dst_p),
            "src_param_count": 0,
            "dst_param_count": len(dst_p),
            "max_tokens_warning": False,
            "reasoning_effort_note": False,
        }
    dropped = sorted(p for p in (src_p - dst_p) if p in LEGACY_DANGEROUS_PARAMS)
    added = sorted(dst_p - src_p)
    reasoning_note = "reasoning_effort" in dst_p and "reasoning_effort" not in src_p
    return {
        "dropped_params": dropped,
        "added_params": added,
        "src_param_count": len(src_p),
        "dst_param_count": len(dst_p),
        "max_tokens_warning": reasoning_note,
        "reasoning_effort_note": reasoning_note,
    }


def _compute_cost_delta(
    src_id: str,
    dst_id: str,
    catalog: dict[str, dict[str, Any]],
    *,
    input_m: float = DEFAULT_INPUT_M_PER_MONTH,
    output_m: float = DEFAULT_OUTPUT_M_PER_MONTH,
) -> dict[str, Any]:
    clean_dst = _clean_replacement(dst_id)
    src = _lookup_catalog(src_id, catalog)
    dst = _lookup_catalog(clean_dst, catalog)
    if not src or not dst:
        return {"available": False}
    si, so = src["input_usd_per_1m"], src["output_usd_per_1m"]
    di, do = dst["input_usd_per_1m"], dst["output_usd_per_1m"]
    if si == 0 and so == 0:
        return {"available": False}
    old_mo = si * input_m + so * output_m
    new_mo = di * input_m + do * output_m
    delta_mo = new_mo - old_mo
    pct = ((new_mo - old_mo) / old_mo) * 100.0 if old_mo > 0 else 0.0
    return {
        "available": True,
        "input_tokens_m_per_month": input_m,
        "output_tokens_m_per_month": output_m,
        "src_model_resolved": src["id"],
        "dst_model_resolved": dst["id"],
        "src_in_per_1m": si,
        "src_out_per_1m": so,
        "dst_in_per_1m": di,
        "dst_out_per_1m": do,
        "old_monthly_usd": round(old_mo, 2),
        "new_monthly_usd": round(new_mo, 2),
        "monthly_delta_usd": round(delta_mo, 2),
        "annual_delta_usd": round(delta_mo * 12.0, 2),
        "pct_change": round(pct, 1),
    }


def _build_deprecation_index(snapshot: dict[str, Any]) -> dict[str, dict[str, Any]]:
    idx: dict[str, dict[str, Any]] = {}
    for row in snapshot["deprecations"]:
        mid = row["model_id"].lower()
        if mid not in idx or row["shutdown_date"] < idx[mid]["shutdown_date"]:
            idx[mid] = row
        if "/" in mid:
            bare = mid.split("/", 1)[1]
            if bare not in idx or row["shutdown_date"] < idx[bare]["shutdown_date"]:
                idx[bare] = row
    return idx


def check_model_params(
    model_id: str,
    snapshot: dict[str, Any],
    *,
    replacement_id: str | None = None,
    params: list[str] | None = None,
    today: dt.date | None = None,
) -> dict[str, Any]:
    """Check deprecation status, supported parameters, and HTTP-400 param traps for a model."""
    ref_today = today or dt.date.today()
    depr_idx = _build_deprecation_index(snapshot)
    catalog = snapshot["pricing_catalog"]

    low = model_id.strip().lower()
    bare = low.split("/", 1)[1] if "/" in low else low
    depr_row = depr_idx.get(low) or depr_idx.get(bare)
    is_finetune = bool(re.match(r"ft:(?:gpt-4o-mini|gpt-4o|gpt-4\.1-mini|gpt-4\.1)", low))

    target_raw = replacement_id or (depr_row["recommended_replacement"] if depr_row else "")
    if is_finetune and not replacement_id:
        target_raw = "gpt-6-luna"
    clean_target = _clean_replacement(target_raw) if target_raw else ""

    src_info = _lookup_catalog(model_id, catalog)
    dst_info = _lookup_catalog(clean_target, catalog) if clean_target else None
    drift = _compute_param_drift(model_id, clean_target, catalog) if clean_target else {
        "dropped_params": [],
        "added_params": [],
        "src_param_count": len(src_info.get("supported_parameters") or []) if src_info else 0,
        "dst_param_count": 0,
        "max_tokens_warning": False,
        "reasoning_effort_note": False,
    }

    supplied = [p.strip() for p in (params or []) if p and p.strip()]
    check_info = dst_info or src_info
    unsupported_supplied: list[str] = []
    if supplied and check_info:
        allowed = set(check_info.get("supported_parameters") or [])
        unsupported_supplied = sorted(p for p in supplied if p not in allowed)

    days_left: int | None = None
    shutdown_date: str | None = None
    if depr_row:
        shutdown_date = depr_row["shutdown_date"]
        days_left = (dt.date.fromisoformat(shutdown_date) - ref_today).days
    elif is_finetune:
        shutdown_date = "2027-01-14"
        days_left = (dt.date.fromisoformat(shutdown_date) - ref_today).days

    return {
        "model_id": model_id,
        "deprecated": bool(depr_row or is_finetune),
        "is_finetune_unswappable": is_finetune,
        "non_dropin_audio": bare in NON_DROPIN_AUDIO_MODELS,
        "shutdown_date": shutdown_date,
        "days_left": days_left,
        "severity": _severity(days_left) if days_left is not None else "ACTIVE",
        "recommended_replacement": clean_target or None,
        "source_url": depr_row["source_url"] if depr_row else "",
        "src_catalog_id": src_info["id"] if src_info else None,
        "dst_catalog_id": dst_info["id"] if dst_info else None,
        "src_supported_parameters": src_info.get("supported_parameters", []) if src_info else [],
        "dst_supported_parameters": dst_info.get("supported_parameters", []) if dst_info else [],
        "param_drift": drift,
        "checked_params": supplied,
        "http_400_unsupported_params": unsupported_supplied,
        "has_http_400_trap": bool(unsupported_supplied),
        "registry_sha256": snapshot["sha256"][:16],
    }


def estimate_sunset_cost(
    snapshot: dict[str, Any],
    *,
    model_id: str | None = None,
    replacement_id: str | None = None,
    input_tokens_m: float = DEFAULT_INPUT_M_PER_MONTH,
    output_tokens_m: float = DEFAULT_OUTPUT_M_PER_MONTH,
    aws_service: str | None = None,
    region: str = "eu-central-1",
    nodes_or_vcpus: int | None = None,
    multi_az: bool = False,
    today: dt.date | None = None,
) -> dict[str, Any]:
    """Estimate LLM token migration delta and/or AWS Extended Support Cloud-Tax."""
    ref_today = today or dt.date.today()
    out: dict[str, Any] = {
        "scan_date": ref_today.isoformat(),
        "registry_sha256": snapshot["sha256"][:16],
    }

    if model_id:
        depr_idx = _build_deprecation_index(snapshot)
        low = model_id.strip().lower()
        bare = low.split("/", 1)[1] if "/" in low else low
        depr_row = depr_idx.get(low) or depr_idx.get(bare)
        repl = _clean_replacement(replacement_id or (depr_row["recommended_replacement"] if depr_row else ""))
        delta = _compute_cost_delta(
            model_id,
            repl,
            snapshot["pricing_catalog"],
            input_m=input_tokens_m,
            output_m=output_tokens_m,
        )
        out["llm_cost_estimate"] = {
            "model_id": model_id,
            "replacement_id": repl or None,
            "shutdown_date": depr_row["shutdown_date"] if depr_row else None,
            "days_left": (dt.date.fromisoformat(depr_row["shutdown_date"]) - ref_today).days if depr_row else None,
            **delta,
        }

    if aws_service:
        norm = aws_service.strip().lower()
        rules = snapshot.get("aws_cloud_tax_rules", [])
        rule = None
        for r in rules:
            if norm in {r["id"], r["id"].replace("aws_", ""), "rds_pg14" if "pg14" in r["id"] else "redis6"}:
                rule = r
                break
        if norm in {"pg14", "postgres14", "rds", "rds-pg14", "aurora-pg14"}:
            rule = next((r for r in rules if r["id"] == "aws_rds_pg14"), None)
        elif norm in {"redis", "redis6", "elasticache", "elasticache-redis6"}:
            rule = next((r for r in rules if r["id"] == "aws_elasticache_redis6"), None)
        if not rule:
            raise ValueError(f"Unknown aws_service '{aws_service}'. Supported: aws_rds_pg14, aws_elasticache_redis6")
        days_left = (dt.date.fromisoformat(rule["surcharge_start"]) - ref_today).days
        if rule["pricing_model"] == "per_vcpu_hour":
            base_vcpus = int(nodes_or_vcpus if nodes_or_vcpus is not None else rule["default_vcpus_per_node"])
            if base_vcpus <= 0:
                raise ValueError("nodes_or_vcpus must be > 0")
            total_vcpus = base_vcpus * (2 if multi_az else 1)
            rate = rule["rates_usd_per_vcpu_hr"].get(region, 0.100)
            mo_y1 = round(rate * total_vcpus * 730.0, 2)
            mo_y3 = round(mo_y1 * rule["year3_multiplier"], 2)
            out["aws_cloud_tax"] = {
                "rule_id": rule["id"],
                "service": rule["service"],
                "region": region,
                "surcharge_start": rule["surcharge_start"],
                "days_left": days_left,
                "vcpus_billed": total_vcpus,
                "multi_az": multi_az,
                "rate_usd_per_vcpu_hr": rate,
                "monthly_tax_year1_2_usd": mo_y1,
                "annual_tax_year1_2_usd": round(mo_y1 * 12.0, 2),
                "annual_tax_year3_usd": round(mo_y3 * 12.0, 2),
                "replacement": rule["replacement"],
                "source_url": rule["source_url"],
                "note": rule["note"],
            }
        else:
            nodes = int(nodes_or_vcpus if nodes_or_vcpus is not None else 1)
            if nodes <= 0:
                raise ValueError("nodes_or_vcpus must be > 0")
            base_mo = rule["default_node_monthly_usd"] * nodes
            mo_y1 = round(base_mo * (rule["year1_2_premium_pct"] / 100.0), 2)
            mo_y3 = round(base_mo * (rule["year3_premium_pct"] / 100.0), 2)
            out["aws_cloud_tax"] = {
                "rule_id": rule["id"],
                "service": rule["service"],
                "region": region,
                "surcharge_start": rule["surcharge_start"],
                "days_left": days_left,
                "nodes_billed": nodes,
                "base_monthly_usd": round(base_mo, 2),
                "year1_2_premium_pct": rule["year1_2_premium_pct"],
                "monthly_tax_year1_2_usd": mo_y1,
                "annual_tax_year1_2_usd": round(mo_y1 * 12.0, 2),
                "annual_tax_year3_usd": round(mo_y3 * 12.0, 2),
                "replacement": rule["replacement"],
                "source_url": rule["source_url"],
                "note": rule["note"],
            }

    if not model_id and not aws_service:
        raise ValueError("Provide model_id and/or aws_service.")
    return out


def _line_is_comment(line: str, ext: str) -> bool:
    s = line.lstrip()
    if ext in {".py", ".yaml", ".yml", ".toml", ".env", ".tf", ".tfvars", ".hcl", ".rb", ".ini", ".cfg"}:
        return s.startswith("#")
    if ext in {".js", ".ts", ".jsx", ".tsx", ".mjs", ".cjs", ".go", ".rs", ".java", ".php"}:
        return s.startswith("//") or s.startswith("/*") or s.startswith("*")
    return False


def _python_ast_context(source: str, filename: str) -> tuple[set[int], list[dict[str, Any]]]:
    tree = ast.parse(source, filename=filename)
    doc_lines: set[int] = set()
    call_sites: list[dict[str, Any]] = []

    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                end = getattr(first, "end_lineno", first.lineno)
                doc_lines.update(range(first.lineno, end + 1))

        if isinstance(node, ast.Call):
            kwargs = {kw.arg: kw for kw in node.keywords if kw.arg}
            model_val = None
            if "model" in kwargs and isinstance(kwargs["model"].value, ast.Constant) and isinstance(kwargs["model"].value.value, str):
                model_val = kwargs["model"].value.value
            if model_val:
                call_sites.append(
                    {
                        "lineno": node.lineno,
                        "end_lineno": getattr(node, "end_lineno", node.lineno),
                        "model": model_val,
                        "kwargs": sorted(kwargs.keys()),
                        "has_max_tokens": "max_tokens" in kwargs,
                    }
                )
    return doc_lines, call_sites


def _scan_n8n_workflow(
    text: str,
    rel_path: str,
    depr_idx: dict[str, dict[str, Any]],
    catalog: dict[str, Any],
    today: dt.date,
) -> tuple[list[dict[str, Any]], bool]:
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ParseError(f"Malformed JSON in {rel_path}: {exc}") from exc
    if not isinstance(obj, dict) or not isinstance(obj.get("nodes"), list):
        return [], False
    findings: list[dict[str, Any]] = []
    for node in obj["nodes"]:
        if not isinstance(node, dict):
            continue
        node_name = str(node.get("name", "unknown"))
        params = node.get("parameters") or {}
        if not isinstance(params, dict):
            continue
        blob = json.dumps(params)
        for mid, row in depr_idx.items():
            if len(mid) < 4:
                continue
            pat = rf"(?<![a-zA-Z0-9._-]){re.escape(mid)}(?![a-zA-Z0-9._-])"
            if re.search(pat, blob, flags=re.I):
                days_left = (dt.date.fromisoformat(row["shutdown_date"]) - today).days
                rec = _clean_replacement(row["recommended_replacement"])
                drift = _compute_param_drift(mid, rec, catalog)
                cost = _compute_cost_delta(mid, rec, catalog)
                findings.append(
                    {
                        "file": rel_path,
                        "line": 1,
                        "kind": "n8n_workflow_node",
                        "node_name": node_name,
                        "model_id": mid,
                        "provider": row["provider"],
                        "shutdown_date": row["shutdown_date"],
                        "days_left": days_left,
                        "severity": _severity(days_left),
                        "recommended_replacement": rec,
                        "matched_text": f"n8n node '{node_name}' -> {mid}",
                        "param_drift": drift,
                        "cost_delta": cost,
                        "dropped_params_in_call": [p for p in drift["dropped_params"] if f'"{p}"' in blob],
                        "source_url": row["source_url"],
                    }
                )
    return findings, True


def _scan_aws_cloud_tax(
    text: str,
    rel_path: str,
    ext: str,
    rules: list[dict[str, Any]],
    today: dt.date,
    region: str = "eu-central-1",
) -> list[dict[str, Any]]:
    if ext not in {".tf", ".tfvars", ".hcl", ".yaml", ".yml", ".json"}:
        return []
    findings: list[dict[str, Any]] = []
    lines = text.splitlines()
    for rule in rules:
        matched_line = None
        for idx, line in enumerate(lines, start=1):
            if _line_is_comment(line, ext):
                continue
            for pat in rule["match_patterns"]:
                if re.search(pat, line, flags=re.I):
                    window = "\n".join(lines[max(0, idx - 6) : min(len(lines), idx + 4)]).lower()
                    if rule["id"] == "aws_rds_pg14" and not any(k in window for k in ("postgres", "rds", "aurora")):
                        continue
                    if rule["id"] == "aws_elasticache_redis6" and not any(k in window for k in ("redis", "elasticache", "cache.")):
                        continue
                    matched_line = (idx, line.strip()[:120], window)
                    break
            if matched_line:
                break
        if not matched_line:
            continue
        lineno, snippet, window = matched_line
        days_left = (dt.date.fromisoformat(rule["surcharge_start"]) - today).days
        if rule["pricing_model"] == "per_vcpu_hour":
            multi_az = bool(re.search(r"multi_az\s*[=:]\s*true", window))
            vcpus = rule["default_vcpus_per_node"] * (2 if multi_az else 1)
            rate = rule["rates_usd_per_vcpu_hr"].get(region, 0.100)
            monthly_tax = round(rate * vcpus * 730.0, 2)
            detail = f"region={region} rate=${rate:.3f}/vCPU-hr vcpus={vcpus}{' (Multi-AZ 2x)' if multi_az else ''}"
        else:
            nodes = 2 if re.search(r"num_cache_(?:nodes|clusters)\s*[=:]\s*2", window) else 1
            base_mo = rule["default_node_monthly_usd"] * nodes
            monthly_tax = round(base_mo * (rule["year1_2_premium_pct"] / 100.0), 2)
            detail = f"nodes={nodes} +{rule['year1_2_premium_pct']:.0f}% surcharge on ${base_mo:.0f}/mo base (RI does NOT apply)"
        findings.append(
            {
                "file": rel_path,
                "line": lineno,
                "kind": "aws_extended_support_tax",
                "model_id": rule["id"],
                "provider": "aws",
                "shutdown_date": rule["surcharge_start"],
                "days_left": days_left,
                "severity": _severity(days_left),
                "recommended_replacement": rule["replacement"],
                "matched_text": snippet,
                "monthly_cloud_tax_usd": monthly_tax,
                "annual_cloud_tax_usd": round(monthly_tax * 12.0, 2),
                "detail": detail,
                "source_url": rule["source_url"],
            }
        )
    return findings


def scan_file(
    path: pathlib.Path,
    rel_path: str,
    snapshot: dict[str, Any],
    depr_idx: dict[str, dict[str, Any]],
    *,
    today: dt.date,
    include_docs: bool = False,
    strict: bool = False,
    aws_region: str = "eu-central-1",
) -> list[dict[str, Any]]:
    ext = path.suffix.lower()
    if ext in DOC_EXTS and not include_docs:
        return []
    if ext not in CODE_EXTS and ext not in CONFIG_EXTS and not (include_docs and ext in DOC_EXTS):
        return []

    text = path.read_text(encoding="utf-8", errors="replace")
    catalog = snapshot["pricing_catalog"]
    findings: list[dict[str, Any]] = []

    if ext == ".json":
        try:
            n8n_hits, is_n8n = _scan_n8n_workflow(text, rel_path, depr_idx, catalog, today)
            if is_n8n:
                return n8n_hits
        except ParseError:
            if strict:
                raise
            return [
                {
                    "file": rel_path,
                    "line": 1,
                    "kind": "parse_error",
                    "model_id": "INVALID_JSON",
                    "provider": "scanner",
                    "shutdown_date": today.isoformat(),
                    "days_left": 0,
                    "severity": "PARSE_ERROR",
                    "recommended_replacement": "Fix JSON syntax before scanning",
                    "matched_text": "Malformed JSON file",
                    "source_url": "",
                }
            ]

    findings.extend(_scan_aws_cloud_tax(text, rel_path, ext, snapshot.get("aws_cloud_tax_rules", []), today, region=aws_region))

    doc_lines: set[int] = set()
    call_kwargs_by_line: dict[int, list[str]] = {}
    if ext == ".py":
        try:
            doc_lines, call_sites = _python_ast_context(text, rel_path)
            for cs in call_sites:
                for ln in range(cs["lineno"], cs["end_lineno"] + 1):
                    call_kwargs_by_line[ln] = cs["kwargs"]
        except SyntaxError as exc:
            if strict:
                raise ParseError(f"SyntaxError in {rel_path}: {exc}") from exc
            findings.append(
                {
                    "file": rel_path,
                    "line": exc.lineno or 1,
                    "kind": "parse_error",
                    "model_id": "INVALID_PYTHON",
                    "provider": "scanner",
                    "shutdown_date": today.isoformat(),
                    "days_left": 0,
                    "severity": "PARSE_ERROR",
                    "recommended_replacement": "Fix Python syntax before scanning",
                    "matched_text": str(exc.msg),
                    "source_url": "",
                }
            )
            return findings

    lines = text.splitlines()
    sorted_mids = sorted(depr_idx.keys(), key=len, reverse=True)
    for lineno, line in enumerate(lines, start=1):
        if lineno in doc_lines and not include_docs:
            continue
        if _line_is_comment(line, ext) and not include_docs:
            continue

        for ep in snapshot.get("endpoint_sunsets", []):
            if ep["pattern"] in line:
                days_left = (dt.date.fromisoformat(ep["shutdown_date"]) - today).days
                findings.append(
                    {
                        "file": rel_path,
                        "line": lineno,
                        "kind": "deprecated_endpoint",
                        "model_id": ep["pattern"],
                        "provider": "openai",
                        "shutdown_date": ep["shutdown_date"],
                        "days_left": days_left,
                        "severity": ep["severity"],
                        "recommended_replacement": ep["replacement"],
                        "matched_text": line.strip()[:140],
                        "issue": ep["issue"],
                        "source_url": ep["source_url"],
                    }
                )

        ft_match = re.search(r"(ft:(?:gpt-4o-mini|gpt-4o|gpt-4\.1-mini|gpt-4\.1)[a-zA-Z0-9._:-]*)", line)
        if ft_match:
            ft_id = ft_match.group(1)
            days_left = (dt.date.fromisoformat("2027-01-14") - today).days
            findings.append(
                {
                    "file": rel_path,
                    "line": lineno,
                    "kind": "finetuned_model_unswappable",
                    "model_id": ft_id,
                    "provider": "openai",
                    "shutdown_date": "2027-01-14",
                    "days_left": days_left,
                    "severity": _severity(days_left),
                    "recommended_replacement": "Retrain/eval on gpt-6-luna (fine-tunes cannot be string-swapped!)",
                    "matched_text": line.strip()[:140],
                    "source_url": "https://developers.openai.com/api/docs/deprecations",
                }
            )
            continue

        matched_spans: list[tuple[int, int]] = []
        for mid in sorted_mids:
            if len(mid) < 4:
                continue
            pat = rf"(?<![a-zA-Z0-9._/-]){re.escape(mid)}(?![a-zA-Z0-9._/-])"
            for m in re.finditer(pat, line, flags=re.I):
                span = (m.start(), m.end())
                if any(not (span[1] <= a or span[0] >= b) for a, b in matched_spans):
                    continue
                matched_spans.append(span)
                row = depr_idx[mid]
                rec = _clean_replacement(row["recommended_replacement"])
                days_left = (dt.date.fromisoformat(row["shutdown_date"]) - today).days
                drift = _compute_param_drift(mid, rec, catalog)
                cost = _compute_cost_delta(mid, rec, catalog)

                if lineno in call_kwargs_by_line:
                    call_args = set(call_kwargs_by_line[lineno])
                    dropped_here = sorted(p for p in drift["dropped_params"] if p in call_args)
                    max_tok_here = drift["max_tokens_warning"] and "max_tokens" in call_args
                else:
                    local_win = "\n".join(lines[max(0, lineno - 1) : min(len(lines), lineno + 6)])
                    dropped_here = sorted(
                        p for p in drift["dropped_params"] if re.search(rf"\b{re.escape(p)}\s*[=:]", local_win)
                    )
                    max_tok_here = drift["max_tokens_warning"] and bool(re.search(r"\bmax_tokens\s*[=:]", local_win))

                findings.append(
                    {
                        "file": rel_path,
                        "line": lineno,
                        "kind": "deprecated_model",
                        "model_id": m.group(0),
                        "provider": row["provider"],
                        "shutdown_date": row["shutdown_date"],
                        "days_left": days_left,
                        "severity": _severity(days_left),
                        "recommended_replacement": rec,
                        "matched_text": line.strip()[:140],
                        "param_drift": drift,
                        "dropped_params_in_call": dropped_here,
                        "max_tokens_in_call": max_tok_here,
                        "cost_delta": cost,
                        "source_url": row["source_url"],
                    }
                )
    return findings


def generate_patch(root: pathlib.Path, findings: list[dict[str, Any]]) -> str:
    """Create unified diff swapping safe deprecated model IDs + stripping HTTP-400 dropped kwargs."""
    by_file: dict[str, list[dict[str, Any]]] = {}
    for f in findings:
        if f["kind"] == "deprecated_model":
            by_file.setdefault(f["file"], []).append(f)

    diffs: list[str] = []
    for rel, f_list in sorted(by_file.items()):
        fp = root / rel
        if not fp.exists():
            continue
        orig_lines = fp.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        new_lines = list(orig_lines)
        for f in sorted(f_list, key=lambda x: x["line"]):
            idx = f["line"] - 1
            if 0 <= idx < len(new_lines):
                old_id = f["model_id"]
                new_id = _clean_replacement(f["recommended_replacement"])
                if new_id and "/" not in old_id and "/" in new_id:
                    new_id = new_id.split("/", 1)[1]
                if old_id.lower() in NON_DROPIN_AUDIO_MODELS:
                    continue
                new_lines[idx] = re.sub(
                    rf"(?<![a-zA-Z0-9._/-]){re.escape(old_id)}(?![a-zA-Z0-9._/-])",
                    new_id,
                    new_lines[idx],
                    flags=re.I,
                )
                dropped = set(f.get("dropped_params_in_call") or [])
                if dropped and fp.suffix == ".py":
                    for j in range(idx, min(len(new_lines), idx + 8)):
                        for p in dropped:
                            if re.match(rf"^\s*{re.escape(p)}\s*=", new_lines[j]):
                                indent = len(new_lines[j]) - len(new_lines[j].lstrip())
                                new_lines[j] = (
                                    " " * indent
                                    + f"# [SunsetShield removed incompatible param for {new_id}] "
                                    + new_lines[j].lstrip()
                                )
        if new_lines != orig_lines:
            diffs.extend(difflib.unified_diff(orig_lines, new_lines, fromfile=f"a/{rel}", tofile=f"b/{rel}"))
    return "".join(diffs)


def verify_patched_python(code: str, new_model_id: str, catalog: dict[str, dict[str, Any]]) -> list[str]:
    """Post-patch safety gate: returns list of remaining HTTP 400 / 404 errors (empty = PASS)."""
    errors: list[str] = []
    info = _lookup_catalog(new_model_id, catalog)
    if not info:
        return errors
    allowed = set(info.get("supported_parameters") or [])
    if not allowed:
        return errors
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg and kw.arg in LEGACY_DANGEROUS_PARAMS and kw.arg not in allowed:
                    errors.append(
                        f"HTTP_400_PARAM_TRAP line={node.lineno} model={new_model_id} unsupported_param={kw.arg}"
                    )
                if kw.arg == "model" and isinstance(kw.value, ast.Constant) and kw.value.value in {
                    "gpt-4o",
                    "gpt-4o-mini",
                    "gpt-4.1",
                    "claude-opus-4-5-20251101",
                    "tts-1",
                }:
                    errors.append(f"HTTP_404_MODEL_STILL_PRESENT line={node.lineno} model={kw.value.value}")
    return errors


def generate_litellm_shield(findings: list[dict[str, Any]]) -> str:
    """Emit drop-in LiteLLM fallback router config preventing 404 outages on text LLMs."""
    models_seen: dict[str, str] = {}
    audio_warnings: list[tuple[str, str]] = []
    for f in findings:
        if f["kind"] == "deprecated_model":
            mid = f["model_id"]
            rec = _clean_replacement(f["recommended_replacement"])
            if mid.lower() in NON_DROPIN_AUDIO_MODELS:
                pair = (mid, rec)
                if pair not in audio_warnings:
                    audio_warnings.append(pair)
                continue
            if mid not in models_seen:
                models_seen[mid] = rec
    lines = [
        "# SunsetShield Zero-404 Drop-In Router Config (LiteLLM format)",
        "# Point OPENAI_BASE_URL / ANTHROPIC_BASE_URL at this gateway to stop hard 404 outages immediately.",
    ]
    for mid, rec in sorted(audio_warnings):
        lines.append(
            f"# WARNING: '{mid}' is NOT a drop-in text proxy replacement (suggested: {rec}). Migrate audio endpoint manually!"
        )
    lines.append("model_list:")
    for old, new in sorted(models_seen.items()):
        lines.extend(
            [
                f"  - model_name: {old}",
                "    litellm_params:",
                f"      model: {new}",
                "      drop_params: true  # Strips temperature/top_p/logprobs/top_k automatically to prevent HTTP 400",
                "    model_info:",
                "      sunsetshield_auto_migrated: true",
            ]
        )
    lines.extend(["", "router_settings:", "  num_retries: 2", "  fallbacks: []", ""])
    return "\n".join(lines)


def scan_path(
    target: pathlib.Path,
    snapshot: dict[str, Any],
    *,
    today: dt.date | None = None,
    include_docs: bool = False,
    strict: bool = False,
    aws_region: str = "eu-central-1",
) -> dict[str, Any]:
    ref_today = today or dt.date.today()
    depr_idx = _build_deprecation_index(snapshot)
    all_findings: list[dict[str, Any]] = []
    files_scanned = 0

    if target.is_file():
        files = [target]
        root = target.parent
    else:
        root = target
        files = [
            p
            for p in target.rglob("*")
            if p.is_file() and not any(part in SKIP_DIRS for part in p.relative_to(target).parts)
        ]

    for fpath in sorted(files):
        rel = str(fpath.relative_to(root))
        ext = fpath.suffix.lower()
        if ext not in CODE_EXTS and ext not in CONFIG_EXTS and not (include_docs and ext in DOC_EXTS):
            continue
        files_scanned += 1
        all_findings.extend(
            scan_file(
                fpath,
                rel,
                snapshot,
                depr_idx,
                today=ref_today,
                include_docs=include_docs,
                strict=strict,
                aws_region=aws_region,
            )
        )

    unique_model_savings: dict[str, float] = {}
    unique_aws_tax: dict[str, float] = {}
    for f in all_findings:
        if f["kind"] == "deprecated_model":
            cd = f.get("cost_delta") or {}
            if cd.get("available") and cd["annual_delta_usd"] < 0:
                unique_model_savings.setdefault(f["model_id"].lower(), abs(cd["annual_delta_usd"]))
        elif f["kind"] == "aws_extended_support_tax":
            unique_aws_tax[f["model_id"]] = max(
                unique_aws_tax.get(f["model_id"], 0.0), f.get("annual_cloud_tax_usd", 0.0)
            )

    total_est_llm_savings = round(sum(unique_model_savings.values()), 2)
    total_est_aws_tax = round(sum(unique_aws_tax.values()), 2)
    p0_count = sum(1 for f in all_findings if f["severity"] in {"P0_CRITICAL", "P0_ARCH_BREAK", "EXPIRED_404"})
    parse_error_count = sum(1 for f in all_findings if f["severity"] == "PARSE_ERROR")
    param_trap_count = sum(1 for f in all_findings if f.get("dropped_params_in_call"))
    ft_count = sum(1 for f in all_findings if f["kind"] == "finetuned_model_unswappable")

    summary = {
        "scan_date": ref_today.isoformat(),
        "target": str(target),
        "files_scanned": files_scanned,
        "total_findings": len(all_findings),
        "p0_critical_count": p0_count,
        "parse_error_count": parse_error_count,
        "param_drift_400_traps": param_trap_count,
        "finetuned_unswappable": ft_count,
        "est_annual_llm_savings_usd": total_est_llm_savings,
        "est_annual_aws_tax_avoidable_usd": total_est_aws_tax,
        "total_annual_impact_usd": round(total_est_llm_savings + total_est_aws_tax, 2),
        "registry_sha256": snapshot["sha256"][:16],
        "registry_generated_at": snapshot["generated_at_utc"],
    }
    return {
        "summary": summary,
        "findings": sorted(all_findings, key=lambda x: (x.get("days_left", 999), x["file"], x["line"])),
        "patch": generate_patch(root, all_findings),
        "litellm_shield": generate_litellm_shield(all_findings),
    }


def render_sarif_report(result: dict[str, Any]) -> dict[str, Any]:
    """Emit SARIF 2.1.0 for native GitHub Code Scanning / Security tab alerts."""
    rules_map: dict[str, dict[str, Any]] = {}
    sarif_results: list[dict[str, Any]] = []
    for f in result["findings"]:
        rule_id = f"sunsetshield/{f['kind']}/{f['model_id']}"
        sev = f["severity"]
        level = "error" if ("P0" in sev or "EXPIRED" in sev or sev == "PARSE_ERROR") else (
            "warning" if ("P1" in sev or "P2" in sev) else "note"
        )
        if rule_id not in rules_map:
            rules_map[rule_id] = {
                "id": rule_id,
                "name": f"{f['kind']}:{f['model_id']}",
                "shortDescription": {"text": f"{f['model_id']} sunset on {f['shutdown_date']} ({f['severity']})"},
                "fullDescription": {
                    "text": (
                        f"SunsetShield detected {f['kind']} '{f['model_id']}' retiring on {f['shutdown_date']}. "
                        f"Suggested replacement: {f['recommended_replacement']}"
                    )
                },
                "helpUri": f.get("source_url") or "https://github.com/Liebreich-Software/sunsetshield-action",
                "defaultConfiguration": {"level": level},
            }
        msg_parts = [f"{f['model_id']} sunsets {f['shutdown_date']} ({f['days_left']}d left, {sev})."]
        if f.get("dropped_params_in_call"):
            msg_parts.append(f"HTTP 400 param trap: {', '.join(f['dropped_params_in_call'])}.")
        msg_parts.append(f"Replacement: {f['recommended_replacement']}.")
        sarif_results.append(
            {
                "ruleId": rule_id,
                "level": level,
                "message": {"text": " ".join(msg_parts)},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": f["file"]},
                            "region": {"startLine": max(1, int(f.get("line", 1)))},
                        }
                    }
                ],
            }
        )
    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "SunsetShield",
                        "version": __version__,
                        "informationUri": "https://github.com/Liebreich-Software/sunsetshield-action",
                        "rules": list(rules_map.values()),
                    }
                },
                "results": sarif_results,
            }
        ],
    }


def render_markdown_summary(result: dict[str, Any]) -> str:
    """Render concise GitHub Actions Step Summary markdown table."""
    s = result["summary"]
    if s["p0_critical_count"] > 0 and s.get("parse_error_count", 0) > 0:
        status_line = "FAIL (P0/Expired hits and parse errors found)"
    elif s["p0_critical_count"] > 0:
        status_line = "FAIL (P0/Expired hits found)"
    elif s.get("parse_error_count", 0) > 0:
        status_line = "FAIL (Parse errors found)"
    else:
        status_line = "PASS (0 P0/Expired hits)"
    lines = [
        f"## SunsetShield Scan — {status_line}",
        "",
        f"- **Scan date:** `{s['scan_date']}` | **Files scanned:** `{s['files_scanned']}` | **Registry SHA-256:** `{s['registry_sha256']}`",
        f"- **Total findings:** `{s['total_findings']}` | **P0/Expired (<=14d):** `{s['p0_critical_count']}` | **HTTP 400 param traps:** `{s['param_drift_400_traps']}`",
        f"- **Estimated annual impact (illustrative 100M/25M tokens/mo + AWS tax):** `${s['total_annual_impact_usd']:,.2f}/yr`",
        "",
    ]
    if result["findings"]:
        lines.extend(
            [
                "| Severity | Days | Location | ID / Endpoint | Replacement | Trap / Cost |",
                "|---|---:|---|---|---|---|",
            ]
        )
        for f in result["findings"][:25]:
            notes = []
            if f.get("dropped_params_in_call"):
                notes.append(f"HTTP 400: {', '.join(f['dropped_params_in_call'])}")
            cd = f.get("cost_delta") or {}
            if cd.get("available"):
                sign = "" if cd["pct_change"] < 0 else "+"
                notes.append(f"{sign}{cd['pct_change']}% (${cd['annual_delta_usd']:+,.0f}/yr)")
            if f.get("annual_cloud_tax_usd"):
                notes.append(f"AWS +${f['annual_cloud_tax_usd']:,.0f}/yr")
            if f.get("issue"):
                notes.append("Arch break")
            safe_file = re.sub(r"[\r\n|`<>]", "_", str(f["file"]))
            safe_mid = re.sub(r"[\r\n|`<>]", "_", str(f["model_id"]))
            repl = re.sub(r"[\r\n|`<>]", "_", str(f["recommended_replacement"]).replace("|", "/"))[:48]
            lines.append(
                f"| `{f['severity']}` | `{f['days_left']}d` | `{safe_file}:{f['line']}` | `{safe_mid}` | `{repl}` | {' · '.join(notes) or 'Verify'} |"
            )
    else:
        lines.append("No deprecated models, dead endpoints, HTTP-400 parameter traps, or AWS Extended Support surcharges found.")
    lines.append("")
    return "\n".join(lines)


def render_html_report(result: dict[str, Any]) -> str:
    s = result["summary"]
    rows_html = []
    for f in result["findings"]:
        sev = html.escape(f["severity"])
        badge_cls = "sev-p0" if "P0" in sev or "EXPIRED" in sev else ("sev-p1" if "P1" in sev else "sev-p2")
        notes = []
        if f.get("dropped_params_in_call"):
            notes.append(f"HTTP 400 trap: {', '.join(f['dropped_params_in_call'])}")
        if f.get("max_tokens_in_call"):
            notes.append("Switch max_tokens -> max_completion_tokens")
        cd = f.get("cost_delta") or {}
        if cd.get("available"):
            sign = "" if cd["pct_change"] < 0 else "+"
            notes.append(f"Cost: {sign}{cd['pct_change']}% (${cd['annual_delta_usd']:+,.0f}/yr @100M/25M)")
        if f.get("annual_cloud_tax_usd"):
            notes.append(f"AWS Tax: +${f['annual_cloud_tax_usd']:,.0f}/yr ({f.get('detail','')})")
        if f.get("issue"):
            notes.append(f["issue"])
        rows_html.append(
            f"<tr>"
            f"<td><span class='badge {badge_cls}'>{sev}</span></td>"
            f"<td><strong>{f['days_left']}d</strong><br><span class='muted'>{html.escape(f['shutdown_date'])}</span></td>"
            f"<td><code>{html.escape(f['file'])}:{f['line']}</code><br><span class='muted'>{html.escape(f['kind'])}</span></td>"
            f"<td><code>{html.escape(f['model_id'])}</code></td>"
            f"<td><code>{html.escape(str(f['recommended_replacement'])[:72])}</code></td>"
            f"<td>{html.escape(' | '.join(notes) or 'Verify replacement output')}</td>"
            f"</tr>"
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SunsetShield Blast-Radius Report — {html.escape(s['scan_date'])}</title>
<style>
  :root {{ --bg:#0b0f17; --card:#121826; --border:#243049; --text:#eef2f7; --muted:#91a0b8; --red:#ff4d5e; --amber:#f59e0b; --green:#10b981; --accent:#38bdf8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:Inter,system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); line-height:1.45; }}
  .wrap {{ max-width:1280px; margin:0 auto; padding:32px 24px 64px; }}
  h1 {{ margin:0 0 8px; font-size:28px; letter-spacing:-0.02em; }}
  .sub {{ color:var(--muted); font-size:14px; margin-bottom:24px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:14px; margin-bottom:26px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px 18px; }}
  .kpi .lbl {{ font-size:12px; color:var(--muted); text-transform:uppercase; letter-spacing:0.06em; }}
  .kpi .val {{ font-size:28px; font-weight:700; margin-top:6px; }}
  .red {{ color:var(--red); }} .amber {{ color:var(--amber); }} .green {{ color:var(--green); }} .cyan {{ color:var(--accent); }}
  table {{ width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--border); border-radius:12px; overflow:hidden; font-size:13px; }}
  th {{ text-align:left; padding:12px; background:#0f1623; color:var(--muted); font-weight:600; border-bottom:1px solid var(--border); }}
  td {{ padding:11px 12px; border-bottom:1px solid #1b2436; vertical-align:top; }}
  code {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; color:#c7d8ff; }}
  .muted {{ color:var(--muted); font-size:11.5px; }}
  .badge {{ display:inline-block; padding:3px 7px; border-radius:6px; font-size:11px; font-weight:700; }}
  .sev-p0 {{ background:rgba(255,77,94,.18); color:#ff7b88; border:1px solid rgba(255,77,94,.4); }}
  .sev-p1 {{ background:rgba(245,158,11,.16); color:#fbbf24; border:1px solid rgba(245,158,11,.4); }}
  .sev-p2 {{ background:rgba(56,189,248,.14); color:#7dd3fc; border:1px solid rgba(56,189,248,.35); }}
  .cta {{ margin-top:28px; background:linear-gradient(135deg,#122238,#102a25); border:1px solid #2b4e66; border-radius:14px; padding:22px 24px; display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:16px; }}
  .cta h2 {{ margin:0 0 6px; font-size:19px; }}
  .cta p {{ margin:0; color:var(--muted); font-size:13.5px; }}
  .plans {{ display:flex; gap:10px; flex-wrap:wrap; }}
  .btn {{ display:inline-block; padding:10px 16px; border-radius:8px; font-weight:700; font-size:13px; text-decoration:none; }}
  .btn-primary {{ background:var(--green); color:#05140e; }}
  .btn-alt {{ background:#1b2840; color:var(--text); border:1px solid var(--border); }}
  .note {{ margin-top:16px; font-size:11.5px; color:var(--muted); }}
</style>
</head>
<body>
<div class="wrap">
  <h1>SunsetShield — Live Blast-Radius &amp; Dollar-Arbitrage Report</h1>
  <div class="sub">Scan Date: {html.escape(s['scan_date'])} · Primary Registry SHA-256: <code>{html.escape(s['registry_sha256'])}</code> · Files Scanned: {s['files_scanned']} · Modeled LLM Traffic: 100M in / 25M out tokens/mo</div>
  <div class="kpis">
    <div class="kpi"><div class="lbl">Total Breaking Hits</div><div class="val cyan">{s['total_findings']}</div></div>
    <div class="kpi"><div class="lbl">P0 Outages (&le;14 Days)</div><div class="val red">{s['p0_critical_count']}</div></div>
    <div class="kpi"><div class="lbl">HTTP 400 Param Traps</div><div class="val amber">{s['param_drift_400_traps']}</div></div>
    <div class="kpi"><div class="lbl">Est. Annual Savings / Avoided Tax</div><div class="val green">${s['total_annual_impact_usd']:,.0f}/yr</div></div>
  </div>
  <table>
    <thead><tr><th>Severity</th><th>Countdown</th><th>Location</th><th>Deprecated ID / Tax</th><th>Verified Replacement</th><th>Runtime &amp; Cost Impact</th></tr></thead>
    <tbody>{''.join(rows_html)}</tbody>
  </table>
  <div class="cta">
    <div>
      <h2>Ship the Verified Fix in 5 Minutes — Zero 404s, Zero HTTP 400s</h2>
      <p>Unlock full multi-repo Unified Diff PR, n8n workflow auto-patcher, LiteLLM 404-shield gateway &amp; Executive PDF. Endpreise gem&auml;&szlig; &sect; 19 UStG (keine Ausweisung der Umsatzsteuer).</p>
    </div>
    <div class="plans">
      <a class="btn btn-primary" href="https://liebreichsoftware.com">Single-Team Fix &middot; &euro;149</a>
      <a class="btn btn-alt" href="https://liebreichsoftware.com">Agency 25-Repo Kit &middot; &euro;490</a>
      <a class="btn btn-alt" href="https://liebreichsoftware.com">Continuous Guard &middot; &euro;79/mo</a>
    </div>
  </div>
  <div class="note">Primary sources: developers.openai.com/api/docs/deprecations · platform.claude.com/docs/en/about-claude/model-deprecations · openrouter.ai/api/v1/models · docs.aws.amazon.com · aws.amazon.com/elasticache/pricing. LLM cost estimates assume illustrative 100M input + 25M output tokens/month per unique retiring model.</div>
</div>
</body>
</html>
"""
