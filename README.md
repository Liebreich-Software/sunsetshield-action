# SunsetShield

[![GitHub Marketplace](https://img.shields.io/badge/GitHub%20Marketplace-Install%20Action-238636.svg)](https://github.com/marketplace/actions/sunsetshield-ai-sunset-http-400-param-drift-aws-tax-gate)

**Zero-dependency CI gate, CLI, npm runner & MCP server for AI model sunsets, HTTP-400 parameter-drift traps, `n8n` workflows & AWS Extended Support Cloud-Tax.**

No `pip install` needed in GitHub Actions. Pure Python 3.10+ standard library. Verified live against primary provider deprecation pages and OpenRouter's live model catalog (`registry_snapshot.json`, SHA-256 `3eb142fe993fac2e`, captured `2026-12-31T16:20:28Z`: **82** deprecations across OpenAI, Anthropic & OpenRouter + **489** active models with live pricing and `supported_parameters`).

---

## Why `grep` + `sed` Breaks Production with HTTP 400 (Primary-Source Proof)

Measured directly against `developers.openai.com/api/docs/deprecations`, `platform.claude.com/docs/en/about-claude/model-deprecations`, and `openrouter.ai/api/v1/models` on **`2026-12-31`**:

1. **`tts-1`, `tts-1-hd`, `gpt-4o-mini-tts` shut down `2027-01-06` (`6` days left!)**
   - OpenAI's listed replacement (`gpt-realtime-2.1-mini`) is a **Realtime WebSocket API**, NOT a drop-in REST `/v1/audio/speech` replacement.
2. **`gpt-4o`, `gpt-4o-mini`, `gpt-4.1`, `gpt-4.1-mini` (+ all `ft:*` fine-tunes) shut down `2027-01-14` (`14` days left!)**
   - Naive string replacement `gpt-4o` -> `gpt-6-luna` **crashes with HTTP 400**!
   - Live OpenRouter `supported_parameters` diff:
     - `openai/gpt-4o`: **18** parameters (`temperature`, `top_p`, `logprobs`, `top_logprobs`, `frequency_penalty`, `presence_penalty`, `logit_bias`, `stop`, `prediction`, `web_search_options`, `parallel_tool_calls`, ...)
     - `openai/gpt-6-luna`: **11** parameters — **all 11 of the above are DROPPED** (`include_reasoning`, `reasoning`, `reasoning_effort`, `verbosity` added).
   - Blended cost shift (`100M in / 25M out` tokens/mo): `$2.50/$10.00` -> `$0.10/$0.50` per 1M = **`-95.5%`** (`-$477.50/mo`, **`-$5,730.00/yr`** per model!).
3. **`claude-opus-4-5-20251101` shuts down `2027-01-22` (`22` days left!)**
   - `anthropic/claude-opus-4.5` (**13** params) -> `anthropic/claude-opus-5.6` (**12** params) **drops `temperature` and `top_k`** (`$5/$25` -> `$4/$20`, **`-20.0%`**).
4. **Silent price hikes & endpoint deaths:**
   - `gpt-5` (`2026-12-11`, expired) -> `gpt-6.2-sol`: **`+20.0%`** (`$1.25/$10` -> `$2/$10`).
   - `gpt-5-nano` (`2026-12-11`, expired) -> `gpt-6-luna`: **`+50.0%`** (`$0.05/$0.40` -> `$0.10/$0.50`).
   - `gemini-3.7-flash` (`2027-01-28`, `28d`) -> `gemini-3.8-flash`: **`+10.0%`** (`$0.75/$3.75` -> `$0.825/$4.125`).
   - `/v1/audio/translations` shuts down `2027-02-26` (`57d`).
5. **AWS Extended Support Cloud-Tax (same scan!):**
   - `2027-02-01` (`32d`): **ElastiCache Redis OSS 6** -> **`+80%` surcharge** (RIs do NOT apply; primaries + replicas billed).
   - `2027-03-01` (`60d`): **RDS / Aurora PostgreSQL 14** -> **`$0.122/vCPU-hr`** in `eu-central-1` (`$0.100/vCPU-hr` `us-east-1/2`); Multi-AZ bills **2x** (primary + standby).

---

## Quickstart — All 4 Channels

### 1. GitHub Action (Zero Setup)

```yaml
name: AI Sunset & HTTP-400 Gate
on: [push, pull_request]

jobs:
  sunsetshield:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: Liebreich-Software/sunsetshield-action@v1
        with:
          path: .
          aws-region: eu-central-1
          fail-on-p0: "true"
```

Outputs: `total-findings`, `p0-count`, `param-traps`, `annual-impact-usd`, `exit-code`, `report-json`, `report-html`, `sarif-file`, `patch-file`, `litellm-file`. Also writes a Markdown blast-radius table to `$GITHUB_STEP_SUMMARY`.

### 2. Python CLI (`sunsetshield` — PyPI / Wheel)

```bash
# Scan a directory (exit 1 on P0 / <=14d or expired hits, 0 when clean)
sunsetshield ./src --out-dir sunsetshield-out

# Check HTTP-400 parameter traps before deploying a model swap
sunsetshield check-params gpt-4o --params temperature,top_p,logprobs

# Estimate LLM token delta & AWS Extended Support tax
sunsetshield estimate-cost --model gpt-4o --input-m 100 --output-m 25
sunsetshield estimate-cost --aws-service aws_rds_pg14 --region eu-central-1 --count 8 --multi-az

# Refresh registry snapshot live from OpenAI, Anthropic & OpenRouter
sunsetshield sync
```

### 3. npm CLI (`npx sunsetshield` — Zero npm Dependencies)

Bundles the pure-stdlib Python engine — requires only Node.js + `python3` (no `pip install`).

```bash
npx sunsetshield scan ./src --out-dir sunsetshield-out
npx sunsetshield check-params gpt-4o --params temperature,logprobs
```

### 4. MCP Server (`sunsetshield-mcp` — Claude Code / Cursor / Codex)

Zero-dependency JSON-RPC 2.0 stdio server exposing:
- `scan_deprecations` — repo/file scan with findings, patch, LiteLLM config & ROI
- `check_model_params` — live `supported_parameters` diff & HTTP-400 kwarg check
- `estimate_sunset_cost` — LLM token migration delta + AWS Cloud-Tax math

```json
{
  "mcpServers": {
    "sunsetshield": {
      "command": "sunsetshield-mcp"
    }
  }
}
```

---

## What SunsetShield Generates

- `report.json` — full structured telemetry & findings
- `report.sarif` — SARIF 2.1.0 alerts for GitHub Code Scanning / Security tab
- `report.html` — executive blast-radius & ROI report
- `migration.patch` — unified diff swapping text LLMs **and commenting out incompatible HTTP-400 kwargs** (audio/fine-tunes are never blindly string-swapped)
- `litellm_shield.yaml` — drop-in fallback router with `drop_params: true` (explicit warning comments emitted for non-drop-in audio models like `tts-1`)
- `summary.md` — concise PR / Step Summary table

---

## Commercial Plans (Optional)

The CLI, GitHub Action, SARIF output, and MCP server are **MIT licensed and free**.

Need turnkey multi-repo PR remediation, `n8n`/Make batch patching, white-label agency reports, or continuous monitoring?
- **Pro (1 Repo · 1 Year · Offline Ed25519 JWT):** `€49` one-time (`§ 19 UStG`, no VAT charged, no auto-renewal) — [Buy Pro](https://liebreichsoftware.com/pricing/?plan=sunsetshield-pro-49#instant-checkout) · [Quote PDF](https://liebreichsoftware.com/api/v1/checkout/quote-pdf?product_id=sunsetshield-pro-49&lang=en)
- **Team Multi-Repo (Unlimited Repos · 1 Year · Offline Ed25519 JWT):** `€199` one-time (`§ 19 UStG`, no auto-renewal) — [Buy Team](https://liebreichsoftware.com/pricing/?plan=sunsetshield-team-199#instant-checkout) · [Quote PDF](https://liebreichsoftware.com/api/v1/checkout/quote-pdf?product_id=sunsetshield-team-199&lang=en)

Overview & live demos: [liebreichsoftware.com/sunsetshield/](https://liebreichsoftware.com/sunsetshield/)

---

## License

MIT — © Liebreich Software.
