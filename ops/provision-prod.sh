#!/usr/bin/env bash
set -euo pipefail

on_err() {
  local exit_code=$?
  local line_no=${1:-unknown}
  echo "[provision-prod] ERROR: command failed at line ${line_no} (exit ${exit_code})" >&2
  exit "$exit_code"
}
trap 'on_err $LINENO' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKER_DIR="$REPO_ROOT/worker"
WRANGLER_CONFIG="$WORKER_DIR/wrangler.jsonc"

MODE="dry-run"
SKIP_MIGRATIONS="false"

usage() {
  cat <<'EOF'
Usage: ops/provision-prod.sh [--dry-run | --apply] [--skip-migrations]

Provisions Cloudflare Production resources for edge-llm-gateway:
  1. D1 database (`gw-prod-db`) + remote migrations (`0001`..`0006`)
  2. Vectorize index (`gw-semantic-cache`, 1024 dims, cosine) + 5 metadata indexes
  3. Production `wrangler secret put` checklist

Defaults to --dry-run. Pass --apply to execute resource creation commands.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      MODE="dry-run"
      shift
      ;;
    --apply)
      MODE="apply"
      shift
      ;;
    --skip-migrations)
      SKIP_MIGRATIONS="true"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

VECTORIZE_METADATA_FIELDS=(
  "tenant_id"
  "model_group"
  "prompt_ref"
  "schema_hash"
  "experiment_variant"
)

REQUIRED_SECRETS=(
  "ADMIN_TOKEN"
  "KEY_PEPPER"
)

PROVIDER_SECRETS=(
  "GROQ_API_KEY"
  "GEMINI_API_KEY"
  "MISTRAL_API_KEY"
  "SAMBANOVA_API_KEY"
  "OPENROUTER_API_KEY"
  "NVIDIA_NIM_API_KEY"
)

OPTIONAL_SECRETS=(
  "INTERNAL_TOKEN"
  "CEREBRAS_API_KEY"
  "CUSTOM_OPENAI_API_KEY"
  "PROXYLLM_API_KEY"
  "PAID_OVERFLOW_API_KEY"
  "UPSTASH_REDIS_REST_URL"
  "UPSTASH_REDIS_REST_TOKEN"
  "LANGFUSE_PUBLIC_KEY"
  "LANGFUSE_SECRET_KEY"
  "GRAFANA_OTLP_ENDPOINT"
  "GRAFANA_INSTANCE_ID"
  "GRAFANA_API_TOKEN"
  "MODAL_VLLM_AUTH_TOKEN"
)

print_secret_checklist() {
  echo ""
  echo "=== Production Secrets Checklist (run interactively from worker/) ==="
  echo "# Required core security secrets:"
  for name in "${REQUIRED_SECRETS[@]}"; do
    echo "npx --no-install wrangler secret put ${name} --env production"
  done
  echo ""
  echo "# Standing \$0/mo free-tier provider keys:"
  for name in "${PROVIDER_SECRETS[@]}"; do
    echo "npx --no-install wrangler secret put ${name} --env production"
  done
  echo ""
  echo "# Optional LLMOps, cache accelerator & student serving secrets:"
  for name in "${OPTIONAL_SECRETS[@]}"; do
    echo "npx --no-install wrangler secret put ${name} --env production"
  done
  echo "# Note: paired non-secret vars live in worker/wrangler.jsonc [env.production.vars]:"
  echo "#   CUSTOM_OPENAI_BASE_URL, CUSTOM_OPENAI_MODEL, PROXYLLM_BASE_URL, PROXYLLM_MODEL,"
  echo "#   PAID_OVERFLOW_BASE_URL, PAID_OVERFLOW_MODEL, PAID_OVERFLOW_DAILY_CAP,"
  echo "#   GEMINI_SMART_MODEL, GEMINI_DECISION_MODEL, DECISION_TIMEOUT_MS, DECISION_GUARDRAIL_MODE,"
  echo "#   DECISION_INJECTION_THRESHOLD, DECISION_FRESH_THRESHOLD, GEMINI_DECISION_COMMERCIAL_SAFE,"
  echo "#   GEMINI_LIVE_MODEL, GEMINI_LIVE_THINKING_MODEL, GEMINI_LIVE_TRANSLATE_MODEL, GEMINI_LIVE_TRANSCRIBE_MODEL,"
  echo "#   MODAL_VLLM_BASE_URL, MODAL_VLLM_LORA_NAME, CF_BYO_LORA_ID, MODAL_HEALTH_PREWARM, PROMOTION_MAX_P95_TTFT_MS"
}

if [[ "$MODE" == "dry-run" ]]; then
  echo "[DRY-RUN] Mode enabled (pass --apply to execute Cloudflare provisioning)."
  echo "[DRY-RUN] Working directory: $WORKER_DIR"
  echo ""
  echo "# 0. Install Worker dependencies and verify Cloudflare auth:"
  echo "(cd \"$WORKER_DIR\" && npm ci && npx --no-install wrangler whoami)"
  echo ""
  echo "# 1. Create production D1 database and update env.production.d1_databases[0].database_id in worker/wrangler.jsonc with your newly created database UUID:"
  echo "npx --no-install wrangler d1 create gw-prod-db --location=apac --update-config=false"
  if [[ "$SKIP_MIGRATIONS" == "false" ]]; then
    echo "npx --no-install wrangler d1 migrations apply DB --remote --env production --force"
  else
    echo "# Skipping D1 migrations (--skip-migrations)"
  fi
  echo ""
  echo "# 2. Create production Vectorize index (1024 dims, cosine) + 5 string metadata indexes:"
  echo "npx --no-install wrangler vectorize create gw-semantic-cache --dimensions=1024 --metric=cosine --update-config=false"
  for field in "${VECTORIZE_METADATA_FIELDS[@]}"; do
    echo "npx --no-install wrangler vectorize create-metadata-index gw-semantic-cache --propertyName=${field} --type=string"
  done
  print_secret_checklist
  echo ""
  echo "# 3. Build UI assets and deploy production Worker:"
  echo "(cd \"$REPO_ROOT/ui\" && npm ci && npm run build)"
  echo "(cd \"$WORKER_DIR\" && npm ci && npx --no-install wrangler deploy --env production)"
  exit 0
fi

if [[ ! -d "$WORKER_DIR/node_modules" ]]; then
  echo "ERROR: $WORKER_DIR/node_modules does not exist. Run 'cd worker && npm ci' first." >&2
  exit 1
fi

cd "$WORKER_DIR"

echo "=== 0. Verifying Wrangler Authentication ==="
npx --no-install wrangler whoami < /dev/null

echo ""
echo "=== 1. Provisioning Production D1 Database: gw-prod-db ==="
D1_LIST_JSON="$(npx --no-install wrangler d1 list --json < /dev/null)"
EXTRACTED_DB_ID="$(python3 - "$D1_LIST_JSON" <<'PY'
import json, sys
data = json.loads(sys.argv[1])
items = data.get("result", data) if isinstance(data, dict) else data
if isinstance(items, list):
    for item in items:
        if isinstance(item, dict) and item.get("name") == "gw-prod-db":
            print(item.get("uuid") or item.get("database_id") or "")
            sys.exit(0)
print("")
PY
)"

if [[ -n "$EXTRACTED_DB_ID" ]]; then
  echo "Reusing existing D1 database 'gw-prod-db': $EXTRACTED_DB_ID"
else
  D1_OUTPUT="$(npx --no-install wrangler d1 create gw-prod-db --location=apac --update-config=false < /dev/null 2>&1)" || {
    echo "$D1_OUTPUT" >&2
    exit 1
  }
  echo "$D1_OUTPUT"
  EXTRACTED_DB_ID="$(printf '%s\n' "$D1_OUTPUT" | grep -Eo '[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}' | head -n 1 || true)"
  if [[ -z "$EXTRACTED_DB_ID" ]]; then
    echo "ERROR: Failed to extract UUID for newly created gw-prod-db." >&2
    exit 1
  fi
fi

echo ""
echo ">>> Ensure env.production.d1_databases[0].database_id in worker/wrangler.jsonc is set to:"
echo "    \"database_id\": \"$EXTRACTED_DB_ID\""

echo ""
echo "=== 2. Provisioning Production Vectorize Index: gw-semantic-cache ==="
if VEC_GET_JSON="$(npx --no-install wrangler vectorize get gw-semantic-cache --json < /dev/null 2>/dev/null)"; then
  python3 - "$VEC_GET_JSON" <<'PY'
import json, sys
data = json.loads(sys.argv[1])
obj = data.get("result", data) if isinstance(data, dict) else {}
cfg = obj.get("config", obj) if isinstance(obj, dict) else {}
dims = cfg.get("dimensions")
metric = cfg.get("metric")
if dims != 1024 or metric != "cosine":
    print(
        f"ERROR: Existing Vectorize index 'gw-semantic-cache' has incompatible config: "
        f"dimensions={dims!r}, metric={metric!r} (expected 1024, 'cosine').",
        file=sys.stderr,
    )
    sys.exit(1)
print(f"Reusing existing Vectorize index 'gw-semantic-cache' (dimensions={dims}, metric={metric}).")
PY
else
  npx --no-install wrangler vectorize create gw-semantic-cache --dimensions=1024 --metric=cosine --update-config=false < /dev/null
fi

EXISTING_META_FIELDS=""
META_LIST_SUPPORTED="false"
if META_LIST_JSON="$(npx --no-install wrangler vectorize list-metadata-index gw-semantic-cache --json < /dev/null 2>/dev/null)"; then
  if EXISTING_META_FIELDS="$(python3 - "$META_LIST_JSON" <<'PY'
import json, sys
data = json.loads(sys.argv[1])
if isinstance(data, dict):
    items = data.get("metadataIndexes") or data.get("result") or []
elif isinstance(data, list):
    items = data
else:
    raise ValueError("unexpected JSON shape")
names = []
for item in items:
    if isinstance(item, dict):
        name = item.get("propertyName") or item.get("property_name") or item.get("name") or ""
        if name:
            names.append(name)
print("\n".join(names))
PY
  )"; then
    META_LIST_SUPPORTED="true"
  fi
fi

for field in "${VECTORIZE_METADATA_FIELDS[@]}"; do
  if [[ "$META_LIST_SUPPORTED" == "true" ]] && printf '%s\n' "$EXISTING_META_FIELDS" | grep -Fxq "$field"; then
    echo "Vectorize metadata index already exists: ${field}"
    continue
  fi
  echo "Creating Vectorize metadata index: ${field} (string)"
  if [[ "$META_LIST_SUPPORTED" == "true" ]]; then
    npx --no-install wrangler vectorize create-metadata-index gw-semantic-cache --propertyName="$field" --type=string < /dev/null
  else
    if ! META_ERR="$(npx --no-install wrangler vectorize create-metadata-index gw-semantic-cache --propertyName="$field" --type=string < /dev/null 2>&1)"; then
      if grep -qiE "already exists|duplicate" <<< "$META_ERR"; then
        echo "Vectorize metadata index already exists: ${field}"
      else
        echo "$META_ERR" >&2
        exit 1
      fi
    else
      echo "$META_ERR"
    fi
  fi
done

if [[ "$SKIP_MIGRATIONS" == "false" ]]; then
  echo ""
  echo "=== 3. Applying Production D1 Migrations ==="
  BINDING_CHECK_MSG=""
  if BINDING_CHECK_MSG="$(python3 - "$WRANGLER_CONFIG" <<'PY'
import json, re, sys
from pathlib import Path

raw = Path(sys.argv[1]).read_text(encoding="utf-8")

def strip_jsonc_comments(text: str) -> str:
    out = []
    in_string = False
    escaped = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            i += 2
            while i < n and text[i] not in ("\r", "\n"):
                i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)

cfg = json.loads(strip_jsonc_comments(raw))
envs = cfg.get("env", {})
prod = envs.get("production", {})
staging = envs.get("staging", {})

prod_d1 = (prod.get("d1_databases") or [{}])[0].get("database_id", "")
staging_d1 = (staging.get("d1_databases") or [{}])[0].get("database_id", "")
uuid_re = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE)

if not uuid_re.match(prod_d1) or prod_d1 == "local-dev-database-id" or prod_d1 == staging_d1:
    print(f"invalid production database_id ({prod_d1!r})")
    sys.exit(1)

prod_vec = (prod.get("vectorize") or [{}])[0].get("index_name", "")
staging_vec = (staging.get("vectorize") or [{}])[0].get("index_name", "")
if not prod_vec or prod_vec == staging_vec:
    print(f"invalid production vectorize index_name ({prod_vec!r})")
    sys.exit(1)
PY
  )"; then
    npx --no-install wrangler d1 migrations apply DB --remote --env production --force < /dev/null
  else
    echo "WARNING: Skipping migrations because worker/wrangler.jsonc production bindings are not ready (${BINDING_CHECK_MSG})."
    echo "Update env.production.d1_databases[0].database_id with '$EXTRACTED_DB_ID' and then run:"
    echo "  cd \"$WORKER_DIR\" && npx --no-install wrangler d1 migrations apply DB --remote --env production --force"
  fi
fi

print_secret_checklist
echo ""
echo "=== Next: Build UI & Deploy Production ==="
echo "cd \"$REPO_ROOT/ui\" && npm ci && npm run build && cd \"$WORKER_DIR\" && npm ci && npx --no-install wrangler deploy --env production"
