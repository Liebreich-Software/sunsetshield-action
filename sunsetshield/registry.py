#!/usr/bin/env python3
"""Live primary-source deprecation & parameter-drift registry for SunsetShield.

Pulls directly from:
  1. https://developers.openai.com/api/docs/deprecations
  2. https://platform.claude.com/docs/en/about-claude/model-deprecations
  3. https://openrouter.ai/api/v1/models  (live pricing, expiration_date, supported_parameters)

Zero external dependencies (Python 3.10+ stdlib only).
Strict integrity checks reject stale, empty, or corrupted feeds.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import html
import json
import pathlib
import re
import urllib.request
from typing import Any

USER_AGENT = "SunsetShield/1.0 (+https://liebreichsoftware.com)"

OPENAI_DEPRECATIONS_URL = "https://developers.openai.com/api/docs/deprecations"
CLAUDE_DEPRECATIONS_URL = "https://platform.claude.com/docs/en/about-claude/model-deprecations"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"

DEFAULT_SNAPSHOT_PATH = pathlib.Path(__file__).resolve().parent / "registry_snapshot.json"

# Official verified AWS Extended Support rates (primary docs verified 2026-12-31)
AWS_CLOUD_TAX_RULES: list[dict[str, Any]] = [
    {
        "id": "aws_elasticache_redis6",
        "service": "Amazon ElastiCache for Redis OSS 6",
        "match_patterns": [
            r"redis6\.x",
            r"engine_version\s*[=:]\s*[\"']?6\.\d",
            r"\"EngineVersion\"\s*:\s*\"6\.\d",
        ],
        "surcharge_start": "2027-02-01",
        "pricing_model": "percent_on_demand_premium",
        "year1_2_premium_pct": 80.0,
        "year3_premium_pct": 160.0,
        "default_node_monthly_usd": 146.0,  # cache.r6g.large (~$0.20/hr * 730)
        "replacement": "Valkey 8.x (serverless or provisioned, ~20-33% cheaper than Redis OSS)",
        "source_url": "https://aws.amazon.com/elasticache/pricing/",
        "note": "Reserved Node discounts do NOT offset Extended Support charges; applies to primaries AND replicas.",
    },
    {
        "id": "aws_rds_pg14",
        "service": "Amazon RDS / Aurora PostgreSQL 14",
        "match_patterns": [
            r"engine_version\s*[=:]\s*[\"']?14(?:\.\d+)?[\"']?",
            r"postgres(?:ql)?[\s\"':=-]*14(?:\.\d+)?",
            r"aurora-postgresql.*14",
        ],
        "surcharge_start": "2027-03-01",
        "pricing_model": "per_vcpu_hour",
        "rates_usd_per_vcpu_hr": {
            "us-east-1": 0.100,
            "us-east-2": 0.100,
            "eu-central-1": 0.122,
            "eu-west-1": 0.116,
        },
        "year3_multiplier": 2.0,
        "default_vcpus_per_node": 8,  # db.r6g.2xlarge baseline example
        "replacement": "PostgreSQL 16/17 via RDS Blue/Green Deployment (validate extensions first)",
        "source_url": "https://docs.aws.amazon.com/AmazonRDS/latest/PostgreSQLReleaseNotes/postgresql-release-calendar.html",
        "note": "Multi-AZ bills BOTH primary and standby vCPUs. Read replicas billed separately. RIs do NOT discount Extended Support.",
    },
]

# Verified non-text endpoint replacements where model swap alone causes hard architectural crash
ENDPOINT_SUNSETS: list[dict[str, Any]] = [
    {
        "pattern": "/v1/audio/speech",
        "models_affected": ["tts-1", "tts-1-hd", "gpt-4o-mini-tts"],
        "shutdown_date": "2027-01-06",
        "severity": "P0_ARCH_BREAK",
        "issue": "OpenAI lists gpt-realtime-2.1-mini (Realtime WS API) instead of REST /v1/audio/speech drop-in.",
        "replacement": "Verify Realtime API migration OR swap REST TTS endpoint to ElevenLabs / Cartesia / Deepgram Aura.",
        "source_url": OPENAI_DEPRECATIONS_URL,
    },
    {
        "pattern": "/v1/audio/translations",
        "models_affected": ["whisper-1"],
        "shutdown_date": "2027-02-26",
        "severity": "P1_ARCH_BREAK",
        "issue": "REST /v1/audio/translations endpoint itself shuts down on 2027-02-26.",
        "replacement": "Migrate to /v1/realtime/translations or transcribe + translate pipeline.",
        "source_url": OPENAI_DEPRECATIONS_URL,
    },
]


class RegistryIntegrityError(ValueError):
    """Raised when fetched or loaded registry data fails schema or completeness checks."""


class StaleRegistryError(ValueError):
    """Raised when registry snapshot exceeds max permitted age."""


def canonical_model_id(raw: str) -> str:
    """Extract canonical model token from prose replacement cells.

    Example: 'gpt-6.2-sol ( reasoning.mode: pro ) in the Responses API' -> 'gpt-6.2-sol'
    """
    s = (raw or "").strip().strip("`\"'")
    if not s:
        return ""
    s = re.sub(r"\s*\(.*?\)", "", s).strip()
    m = re.match(r"([a-zA-Z0-9][a-zA-Z0-9._:/-]*)", s)
    return m.group(1) if m else s


def _fetch_text(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status != 200:
            raise RegistryIntegrityError(f"HTTP {resp.status} fetching {url}")
        return resp.read().decode("utf-8", "replace")


def _parse_date(raw: str) -> str | None:
    s = re.sub(r"\s+", " ", raw).strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return s
    for fmt in ("%b %d, %Y", "%B %d, %Y"):
        try:
            return dt.datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def _extract_table_rows(raw_html: str) -> list[list[str]]:
    no_js = re.sub(r"<script.*?</script>", " ", raw_html, flags=re.S | re.I)
    no_js = re.sub(r"<style.*?</style>", " ", no_js, flags=re.S | re.I)
    rows_out: list[list[str]] = []
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", no_js, flags=re.S | re.I):
        cells = [
            re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", c))).strip()
            for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, flags=re.S | re.I)
        ]
        if cells:
            rows_out.append(cells)
    return rows_out


def _extract_model_tokens(cell: str) -> list[str]:
    """Pull canonical model IDs / endpoint paths out of an OpenAI or Claude table cell."""
    tokens: list[str] = []
    for piece in re.split(r"[,;\n]|\bor\b", cell):
        cand = piece.strip().strip("`\"'")
        cand = re.sub(r"\s*\(.*?\)", "", cand).strip()
        if not cand or len(cand) > 80:
            continue
        if re.fullmatch(
            r"(?:gpt|tts|whisper|o\d|claude|gemini|text-embedding|dall-e|babbage|davinci|chatgpt)[a-zA-Z0-9._:/-]*",
            cand,
        ):
            tokens.append(cand)
        elif cand.startswith("/v1/"):
            tokens.append(cand.split()[0])
    return tokens


def parse_openai_deprecations(raw_html: str) -> list[dict[str, Any]]:
    rows = _extract_table_rows(raw_html)
    entries: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for cells in rows:
        if len(cells) < 4:
            continue
        shutdown = _parse_date(cells[0])
        if not shutdown or shutdown < "2026-12-01":
            continue
        model_ids = _extract_model_tokens(cells[1])
        # Handle BOTH 5-col ("Deprecated" table) and 4-col ("Past shutdowns" table)
        if len(cells) >= 5 and cells[2].strip().lower() in ("deprecated", "retired", "scheduled"):
            status = cells[2].strip().lower()
            repl_raw = cells[3]
            announced = _parse_date(cells[4])
        else:
            status = "retired"
            repl_raw = cells[2]
            announced = _parse_date(cells[3]) if len(cells) >= 4 else None
        repl_tokens = _extract_model_tokens(repl_raw)
        recommended = repl_tokens[0] if repl_tokens else repl_raw[:80]
        if _parse_date(recommended) is not None:
            raise RegistryIntegrityError(f"Column shift detected parsing OpenAI row: {cells!r}")
        for mid in model_ids:
            key = (mid, shutdown)
            if key in seen:
                continue
            seen.add(key)
            entries.append(
                {
                    "provider": "openai",
                    "model_id": mid,
                    "shutdown_date": shutdown,
                    "status": status,
                    "recommended_replacement": recommended,
                    "replacement_raw": repl_raw[:120],
                    "announced_date": announced,
                    "source_url": OPENAI_DEPRECATIONS_URL,
                }
            )
    return entries


def parse_claude_deprecations(raw_html: str) -> list[dict[str, Any]]:
    rows = _extract_table_rows(raw_html)
    entries: list[dict[str, Any]] = []
    replacements: dict[str, str] = {}
    for cells in rows:
        if len(cells) >= 3:
            maybe_date = _parse_date(cells[0])
            if maybe_date and cells[1].startswith("claude-"):
                repls = _extract_model_tokens(cells[2])
                replacements[cells[1].strip()] = repls[0] if repls else cells[2][:80]
    seen: set[tuple[str, str]] = set()
    for cells in rows:
        if len(cells) < 4:
            continue
        mid = cells[0].strip()
        status = cells[1].strip().lower()
        if not mid.startswith("claude-") or status not in ("deprecated", "retired"):
            continue
        shutdown = _parse_date(cells[3])
        if not shutdown or shutdown < "2026-11-01":
            continue
        announced = _parse_date(cells[2])
        rec = replacements.get(mid, "claude-opus-5-6" if "opus" in mid else "claude-sonnet-5-6")
        key = (mid, shutdown)
        if key in seen:
            continue
        seen.add(key)
        entries.append(
            {
                "provider": "anthropic",
                "model_id": mid,
                "shutdown_date": shutdown,
                "status": status,
                "recommended_replacement": rec,
                "replacement_raw": rec,
                "announced_date": announced,
                "source_url": CLAUDE_DEPRECATIONS_URL,
            }
        )
        m_alias = re.fullmatch(r"(claude-[a-z0-9-]+)-\d{8}", mid)
        if m_alias:
            alias = m_alias.group(1)
            if (alias, shutdown) not in seen:
                seen.add((alias, shutdown))
                entries.append(
                    {
                        "provider": "anthropic",
                        "model_id": alias,
                        "shutdown_date": shutdown,
                        "status": status,
                        "recommended_replacement": rec,
                        "replacement_raw": rec,
                        "announced_date": announced,
                        "source_url": CLAUDE_DEPRECATIONS_URL,
                    }
                )
    return entries


def parse_openrouter_catalog(payload: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    data = payload.get("data")
    if not isinstance(data, list) or len(data) < 50:
        raise RegistryIntegrityError(
            f"OpenRouter catalog malformed or too small: {type(data)} len={len(data) if isinstance(data, list) else -1}"
        )
    catalog: dict[str, dict[str, Any]] = {}
    expiring_entries: list[dict[str, Any]] = []
    for item in data:
        mid = item.get("id")
        if not isinstance(mid, str) or not mid:
            continue
        pricing = item.get("pricing") or {}
        try:
            in_per_1m = round(float(pricing.get("prompt", 0) or 0) * 1_000_000, 4)
            out_per_1m = round(float(pricing.get("completion", 0) or 0) * 1_000_000, 4)
        except (TypeError, ValueError):
            in_per_1m, out_per_1m = 0.0, 0.0
        exp = item.get("expiration_date")
        params = sorted(set(item.get("supported_parameters") or []))
        info = {
            "id": mid,
            "input_usd_per_1m": in_per_1m,
            "output_usd_per_1m": out_per_1m,
            "context_length": item.get("context_length"),
            "expiration_date": exp,
            "supported_parameters": params,
        }
        catalog[mid] = info
        if isinstance(exp, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", exp) and exp >= "2026-12-01":
            provider = mid.split("/", 1)[0] if "/" in mid else "openrouter"
            expiring_entries.append(
                {
                    "provider": provider,
                    "model_id": mid,
                    "shutdown_date": exp,
                    "status": "expiring_on_openrouter",
                    "recommended_replacement": "",
                    "replacement_raw": "",
                    "announced_date": None,
                    "source_url": OPENROUTER_MODELS_URL,
                }
            )
    for row in expiring_entries:
        repl = _suggest_openrouter_replacement(row["model_id"], row["provider"], catalog)
        row["recommended_replacement"] = repl
        row["replacement_raw"] = repl
    return catalog, expiring_entries


def _pick_latest_active(
    catalog: dict[str, dict[str, Any]],
    prefix: str,
    *,
    require_substr: str | None = None,
    exclude_substrs: tuple[str, ...] = ("batch", "image", "lite", "customtools"),
) -> str | None:
    """Dynamically pick the highest-version non-expiring model in a provider tier."""
    cands = [
        mid
        for mid, info in catalog.items()
        if mid.startswith(prefix)
        and not info.get("expiration_date")
        and ":" not in mid
        and (require_substr is None or require_substr in mid)
        and not any(ex in mid for ex in exclude_substrs)
    ]
    if not cands:
        return None

    def _ver_key(s: str) -> tuple[float, str]:
        nums = re.findall(r"\d+(?:\.\d+)?", s)
        return (max((float(x) for x in nums), default=0.0), s)

    return max(cands, key=_ver_key)


def _suggest_openrouter_replacement(mid: str, provider: str, catalog: dict[str, dict[str, Any]]) -> str:
    low = mid.lower()
    if "gemini-" in low and "flash" in low:
        return (
            _pick_latest_active(catalog, "google/gemini-", require_substr="-flash")
            or _pick_latest_active(catalog, "google/gemini-")
            or f"{provider}/latest-active"
        )
    if "claude-opus-" in low:
        return _pick_latest_active(catalog, "anthropic/claude-opus-") or f"{provider}/latest-active"
    if "claude-sonnet-" in low:
        return _pick_latest_active(catalog, "anthropic/claude-sonnet-") or f"{provider}/latest-active"
    if "gpt-4o-2024-05-13" in low or "gpt-4.1-mini" in low or "gpt-5-nano" in low:
        return (
            "openai/gpt-6-luna"
            if "openai/gpt-6-luna" in catalog
            else (_pick_latest_active(catalog, "openai/gpt-") or f"{provider}/latest-active")
        )
    if "gpt-5" in low:
        return (
            "openai/gpt-6.2-sol"
            if "openai/gpt-6.2-sol" in catalog
            else (_pick_latest_active(catalog, "openai/gpt-") or f"{provider}/latest-active")
        )
    return _pick_latest_active(catalog, f"{provider}/", exclude_substrs=("batch",)) or f"{provider}/latest-active"


def validate_snapshot(
    snapshot: dict[str, Any],
    *,
    max_age_days: int = 14,
    today: dt.date | None = None,
) -> None:
    if not isinstance(snapshot, dict):
        raise RegistryIntegrityError("Snapshot must be a JSON object")
    for key in ("generated_at_utc", "schema_version", "deprecations", "pricing_catalog", "sha256"):
        if key not in snapshot:
            raise RegistryIntegrityError(f"Missing required snapshot key: {key}")
    deprs = snapshot["deprecations"]
    if not isinstance(deprs, list) or len(deprs) < 10:
        raise RegistryIntegrityError(
            f"Deprecation list suspiciously small: {len(deprs) if isinstance(deprs, list) else -1}"
        )
    catalog = snapshot["pricing_catalog"]
    if not isinstance(catalog, dict) or len(catalog) < 50:
        raise RegistryIntegrityError("Pricing catalog suspiciously small")

    payload_copy = {k: v for k, v in snapshot.items() if k != "sha256"}
    computed = hashlib.sha256(
        json.dumps(payload_copy, sort_keys=True, ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    if computed != snapshot["sha256"]:
        raise RegistryIntegrityError(
            f"Snapshot SHA-256 mismatch: expected {snapshot['sha256'][:12]} got {computed[:12]}"
        )

    for row in deprs:
        if not row.get("model_id") or not _parse_date(str(row.get("shutdown_date", ""))):
            raise RegistryIntegrityError(f"Malformed deprecation row: {row!r}")
        if _parse_date(str(row.get("recommended_replacement", ""))) is not None:
            raise RegistryIntegrityError(f"Replacement parsed as date (column shift bug): {row!r}")

    try:
        gen_date = dt.datetime.fromisoformat(snapshot["generated_at_utc"].replace("Z", "+00:00")).date()
    except ValueError as exc:
        raise RegistryIntegrityError(f"Invalid generated_at_utc: {snapshot['generated_at_utc']}") from exc
    ref = today or dt.date.today()
    age = (ref - gen_date).days
    if age > max_age_days:
        raise StaleRegistryError(
            f"Registry snapshot is {age} days old (max {max_age_days}). Run 'sunsetshield sync' to refresh."
        )


def build_live_snapshot() -> dict[str, Any]:
    openai_html = _fetch_text(OPENAI_DEPRECATIONS_URL)
    claude_html = _fetch_text(CLAUDE_DEPRECATIONS_URL)
    openrouter_raw = json.loads(_fetch_text(OPENROUTER_MODELS_URL))

    openai_rows = parse_openai_deprecations(openai_html)
    claude_rows = parse_claude_deprecations(claude_html)
    catalog, or_expiring = parse_openrouter_catalog(openrouter_raw)

    merged: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    for row in openai_rows + claude_rows + or_expiring:
        norm_id = row["model_id"].lower()
        key = (norm_id, row["shutdown_date"])
        if key in seen_keys:
            continue
        seen_keys.add(key)
        merged.append(row)

    merged.sort(key=lambda r: (r["shutdown_date"], r["provider"], r["model_id"]))
    now_iso = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    snapshot: dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_at_utc": now_iso,
        "sources": {
            "openai_deprecations": {"url": OPENAI_DEPRECATIONS_URL, "count": len(openai_rows)},
            "claude_deprecations": {"url": CLAUDE_DEPRECATIONS_URL, "count": len(claude_rows)},
            "openrouter_catalog": {
                "url": OPENROUTER_MODELS_URL,
                "total_models": len(catalog),
                "expiring_count": len(or_expiring),
            },
        },
        "deprecations": merged,
        "endpoint_sunsets": ENDPOINT_SUNSETS,
        "aws_cloud_tax_rules": AWS_CLOUD_TAX_RULES,
        "pricing_catalog": catalog,
    }
    snapshot["sha256"] = hashlib.sha256(
        json.dumps(snapshot, sort_keys=True, ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    validate_snapshot(snapshot)
    return snapshot


def save_snapshot(snapshot: dict[str, Any], path: pathlib.Path) -> None:
    validate_snapshot(snapshot)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot, indent=2, sort_keys=True), encoding="utf-8")


def load_snapshot(
    path: pathlib.Path | None = None,
    *,
    max_age_days: int = 14,
    today: dt.date | None = None,
) -> dict[str, Any]:
    target = path or DEFAULT_SNAPSHOT_PATH
    if not target.exists():
        raise RegistryIntegrityError(f"Snapshot missing: {target}")
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RegistryIntegrityError(f"Snapshot corrupted JSON: {exc}") from exc
    validate_snapshot(data, max_age_days=max_age_days, today=today)
    return data
