#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

DEFAULT_STAGING_URL="https://edge-llm-gateway-staging.khackho01125.workers.dev"
DEFAULT_LOCAL_URL="http://127.0.0.1:8787"

TARGET="staging"
GATEWAY_URL_ARG=""
ADMIN_TOKEN_ARG=""
DRY_RUN="false"
SKIP_CLEANUP="false"
CLEANUP_D1="false"
OUT_FILE=""

CREATED_KEY_IDS=()
REVOKED_KEY_IDS=()
EXP_ID=""
V1_PROMPT_ID=""
V2_PROMPT_ID=""
TMP_DIR=""
GW_CLI_CMD=()

OVERALL_PASSED="true"
RB01_JSON='{"status":"pending"}'
RB03_JSON='{"status":"pending"}'
RB04_JSON='{"status":"pending"}'
RB05_JSON='{"status":"pending"}'

log() {
  printf '[runbook-drills] %s\n' "$*" >&2
}

usage() {
  cat <<'EOF'
Usage: ops/runbook-drills.sh [OPTIONS]

Automates repeatable Runbook drills (RB-01, RB-03, RB-04, RB-05) against staging or local gateway.
Never prints API keys or admin tokens. Emits machine-readable JSON summary to stdout (and --out).

Options:
  --target staging|local     Target environment (default: staging; local targets wrangler dev on 127.0.0.1:8787 since gw-local omits /admin/experiments)
  --url <URL>                Override gateway base URL
  --admin-token <TOKEN>      Admin bearer token (fallback: GATEWAY_ADMIN_TOKEN / ADMIN_TOKEN)
  --dry-run                  Print planned drill steps and emit dry-run JSON without network calls
  --skip-cleanup [bool]      Skip API cleanup in EXIT trap (default: false)
  --cleanup-d1 [bool]        Also purge m4-drill-* rows from local SQLite / staging D1 on exit (default: false)
  --out <FILE>               Write JSON summary to <FILE> as well as stdout
  -h, --help                 Show this help message
EOF
}

parse_bool_arg() {
  local val="$1"
  case "${val,,}" in
    true|1|yes) echo "true" ;;
    false|0|no) echo "false" ;;
    *)
      log "Invalid boolean value: $val"
      exit 2
      ;;
  esac
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target)
      [[ $# -ge 2 ]] || { log "--target requires a value"; exit 2; }
      TARGET="$2"
      shift 2
      ;;
    --url)
      [[ $# -ge 2 ]] || { log "--url requires a value"; exit 2; }
      GATEWAY_URL_ARG="$2"
      shift 2
      ;;
    --admin-token)
      [[ $# -ge 2 ]] || { log "--admin-token requires a value"; exit 2; }
      ADMIN_TOKEN_ARG="$2"
      shift 2
      ;;
    --dry-run)
      if [[ $# -ge 2 && ( "${2,,}" == "true" || "${2,,}" == "false" ) ]]; then
        DRY_RUN="$(parse_bool_arg "$2")"
        shift 2
      else
        DRY_RUN="true"
        shift
      fi
      ;;
    --skip-cleanup)
      if [[ $# -ge 2 && ( "${2,,}" == "true" || "${2,,}" == "false" ) ]]; then
        SKIP_CLEANUP="$(parse_bool_arg "$2")"
        shift 2
      else
        SKIP_CLEANUP="true"
        shift
      fi
      ;;
    --cleanup-d1)
      if [[ $# -ge 2 && ( "${2,,}" == "true" || "${2,,}" == "false" ) ]]; then
        CLEANUP_D1="$(parse_bool_arg "$2")"
        shift 2
      else
        CLEANUP_D1="true"
        shift
      fi
      ;;
    --out)
      [[ $# -ge 2 ]] || { log "--out requires a file path"; exit 2; }
      OUT_FILE="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      log "Unknown argument: $1"
      usage >&2
      exit 2
      ;;
  esac
done

case "$TARGET" in
  staging)
    GATEWAY_URL="${GATEWAY_URL_ARG:-${GATEWAY_URL:-$DEFAULT_STAGING_URL}}"
    ;;
  local)
    GATEWAY_URL="${GATEWAY_URL_ARG:-${GATEWAY_URL:-$DEFAULT_LOCAL_URL}}"
    ;;
  *)
    log "Invalid --target '$TARGET' (expected staging or local)"
    exit 2
    ;;
esac
GATEWAY_URL="${GATEWAY_URL%/}"

ADMIN_TOKEN="${ADMIN_TOKEN_ARG:-${GATEWAY_ADMIN_TOKEN:-${ADMIN_TOKEN:-}}}"

resolve_gw_cli() {
  if [[ -n "${GW_CLI_BIN:-}" ]]; then
    GW_CLI_CMD=("$GW_CLI_BIN")
    return
  fi
  if command -v gw-cli >/dev/null 2>&1; then
    GW_CLI_CMD=("gw-cli")
    return
  fi
  if [[ -x "$REPO_ROOT/target/release/gw-cli" ]]; then
    GW_CLI_CMD=("$REPO_ROOT/target/release/gw-cli")
    return
  fi
  if [[ -x "$REPO_ROOT/target/debug/gw-cli" ]]; then
    GW_CLI_CMD=("$REPO_ROOT/target/debug/gw-cli")
    return
  fi
  GW_CLI_CMD=("cargo" "run" "--quiet" "--manifest-path" "$REPO_ROOT/Cargo.toml" "-p" "gw-cli" "--")
}

is_key_revoked() {
  local target_id="$1"
  local kid
  for kid in "${REVOKED_KEY_IDS[@]:-}"; do
    if [[ "$kid" == "$target_id" ]]; then
      return 0
    fi
  done
  return 1
}

curl_admin() {
  local method="$1"
  local path="$2"
  local body="${3:-}"
  local resp_file="$4"
  local url="${GATEWAY_URL}${path}"

  if [[ -n "$body" ]]; then
    curl -sS -o "$resp_file" -w '%{http_code}' \
      -X "$method" \
      -H "Content-Type: application/json" \
      -K <(printf 'header = "Authorization: Bearer %s"\n' "$ADMIN_TOKEN") \
      --data "$body" \
      "$url"
  else
    curl -sS -o "$resp_file" -w '%{http_code}' \
      -X "$method" \
      -K <(printf 'header = "Authorization: Bearer %s"\n' "$ADMIN_TOKEN") \
      "$url"
  fi
}

cleanup() {
  local exit_code=$?
  set +e

  if [[ "$DRY_RUN" == "false" && "$SKIP_CLEANUP" == "false" && -n "$ADMIN_TOKEN" ]]; then
    local kid
    for kid in "${CREATED_KEY_IDS[@]:-}"; do
      if [[ -n "$kid" ]] && ! is_key_revoked "$kid"; then
        local del_tmp="${TMP_DIR:-/tmp}/cleanup_key_${kid}.json"
        curl_admin "DELETE" "/admin/keys/${kid}" "" "$del_tmp" >/dev/null 2>&1 || true
      fi
    done

    if [[ -n "$EXP_ID" ]]; then
      local exp_tmp="${TMP_DIR:-/tmp}/cleanup_exp.json"
      curl_admin "PATCH" "/admin/experiments/${EXP_ID}" '{"status":"rolled_back","traffic_pct":0}' "$exp_tmp" >/dev/null 2>&1 || true
    fi

    for pid in "$V1_PROMPT_ID" "$V2_PROMPT_ID"; do
      if [[ -n "$pid" ]]; then
        local prm_tmp="${TMP_DIR:-/tmp}/cleanup_prompt_${pid}.json"
        curl_admin "PATCH" "/admin/prompts/${pid}" '{"is_active":false}' "$prm_tmp" >/dev/null 2>&1 || true
      fi
    done

    if [[ "$CLEANUP_D1" == "true" ]]; then
      if [[ "$TARGET" == "local" && -n "${LOCAL_SQLITE_PATH:-}" && -f "${LOCAL_SQLITE_PATH}" ]]; then
        python3 - "$LOCAL_SQLITE_PATH" <<'PY' >/dev/null 2>&1 || true
import sqlite3, sys
conn = sqlite3.connect(sys.argv[1])
with conn:
    conn.execute("DELETE FROM experiments WHERE name LIKE 'm4-drill-%'")
    conn.execute("DELETE FROM prompts WHERE slug = 'm4-drill-prompt'")
    conn.execute("DELETE FROM api_keys WHERE name LIKE 'm4-drill-%'")
conn.close()
PY
      elif [[ "$TARGET" == "staging" && -d "$REPO_ROOT/worker" ]]; then
        (
          cd "$REPO_ROOT/worker" && npx --no-install wrangler d1 execute gw-staging-db --remote --env staging --yes \
            --command "DELETE FROM experiments WHERE name LIKE 'm4-drill-%'; DELETE FROM prompts WHERE slug = 'm4-drill-prompt'; DELETE FROM api_keys WHERE name LIKE 'm4-drill-%';" < /dev/null
        ) >/dev/null 2>&1 || true
      fi
    fi
  fi

  if [[ -n "$TMP_DIR" && -d "$TMP_DIR" ]]; then
    rm -rf "$TMP_DIR"
  fi
  return "$exit_code"
}
trap cleanup EXIT

emit_summary() {
  local summary_json
  summary_json="$(python3 - "$TARGET" "$GATEWAY_URL" "$DRY_RUN" "$SKIP_CLEANUP" "$OVERALL_PASSED" \
    "$RB01_JSON" "$RB03_JSON" "$RB04_JSON" "$RB05_JSON" <<'PY'
import json
import sys
from urllib.parse import urlsplit, urlunsplit

target, raw_url, dry_run, skip_cleanup, overall_passed, rb01, rb03, rb04, rb05 = sys.argv[1:10]
parts = urlsplit(raw_url)
netloc = parts.hostname or ""
if parts.port:
    netloc = f"{netloc}:{parts.port}"
safe_url = urlunsplit((parts.scheme, netloc, parts.path, "", ""))

payload = {
    "target": target,
    "gateway_url": safe_url,
    "dry_run": dry_run == "true",
    "skip_cleanup": skip_cleanup == "true",
    "overall_passed": overall_passed == "true",
    "drills": {
        "rb01_burst": json.loads(rb01),
        "rb03_cache_purge": json.loads(rb03),
        "rb04_rollback": json.loads(rb04),
        "rb05_key_revocation": json.loads(rb05),
    },
}
print(json.dumps(payload, indent=2))
PY
)"
  printf '%s\n' "$summary_json"
  if [[ -n "$OUT_FILE" ]]; then
    mkdir -p "$(dirname "$OUT_FILE")"
    printf '%s\n' "$summary_json" > "$OUT_FILE"
  fi
}

if [[ "$DRY_RUN" == "true" ]]; then
  log "[DRY-RUN] target=$TARGET url=$GATEWAY_URL skip_cleanup=$SKIP_CLEANUP"
  log "[DRY-RUN] RB-01: gw-cli key create --name m4-drill-rb01 --rpm 10 && gw-cli burst-test --count 25 --expect-allowed 10 --path /v1/models --method GET && GET /admin/overview"
  log "[DRY-RUN] RB-03: gw-cli cache purge --vectorize (assert HTTP 200)"
  log "[DRY-RUN] RB-04: push m4-drill-prompt v1 & v2 -> create prompt_ab experiment m4-drill-ab -> time gw-cli experiment rollback + gw-cli prompt rollback m4-drill-prompt --to v1 (<30s, v1 active / v2 inactive)"
  log "[DRY-RUN] RB-05: DELETE /admin/keys/\$KEY_ID -> assert GET /v1/models returns HTTP 401"
  RB01_JSON='{"status":"dry_run","ok":10,"rate_limited_429":15,"other_errors":0,"overview_http":200}'
  RB03_JSON='{"status":"dry_run","http_status":200}'
  RB04_JSON='{"status":"dry_run","elapsed_ms":0,"within_30s":true,"v1_active":true,"v2_active":false}'
  RB05_JSON='{"status":"dry_run","delete_http":200,"models_after_revoke_http":401}'
  emit_summary
  exit 0
fi

if [[ -z "$ADMIN_TOKEN" ]]; then
  log "ERROR: Missing admin token. Pass --admin-token <TOKEN> or set GATEWAY_ADMIN_TOKEN."
  exit 2
fi

resolve_gw_cli
TMP_DIR="$(mktemp -d)"

# ------------------------------------------------------------------------------
# RB-01: 429 Burst Storm (rpm=10, burst 25 -> exact ok=10, 429=15) + /admin/overview
# ------------------------------------------------------------------------------
log "Running RB-01 (429 Burst Storm)..."
KEY_CREATE_JSON="$TMP_DIR/key_create.json"
GATEWAY_URL="$GATEWAY_URL" GATEWAY_ADMIN_TOKEN="$ADMIN_TOKEN" \
  "${GW_CLI_CMD[@]}" key create \
    --name "m4-drill-rb01-$(date +%s)" \
    --rpm 10 \
    --rpd 100 \
    --tpm 40000 > "$KEY_CREATE_JSON"

DRILL_KEY_ID="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["id"])' "$KEY_CREATE_JSON")"
DRILL_RAW_KEY="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["raw_key"])' "$KEY_CREATE_JSON")"
rm -f "$KEY_CREATE_JSON"
CREATED_KEY_IDS+=("$DRILL_KEY_ID")

BURST_OK="0"
BURST_429="0"
BURST_ERR="0"
BURST_OUT="$TMP_DIR/burst.txt"
GATEWAY_URL="$GATEWAY_URL" GATEWAY_API_KEY="$DRILL_RAW_KEY" \
  "${GW_CLI_CMD[@]}" burst-test \
    --count 25 \
    --expect-allowed 10 \
    --path /v1/models \
    --method GET > "$BURST_OUT" 2>/dev/null || true

read -r BURST_OK BURST_429 BURST_ERR < <(python3 - "$BURST_OUT" <<'PY'
import re, sys
text = open(sys.argv[1], encoding="utf-8").read()
m_ok = re.search(r'\bok=(\d+)\b', text)
m_429 = re.search(r'rate_limited\(429\)=(\d+)', text)
m_err = re.search(r'\bother_errors=(\d+)\b', text)
if not (m_ok and m_429 and m_err):
    print("0 0 1")
else:
    print(m_ok.group(1), m_429.group(1), m_err.group(1))
PY
)

OVERVIEW_BODY="$TMP_DIR/overview.json"
OVERVIEW_HTTP="$(curl_admin "GET" "/admin/overview" "" "$OVERVIEW_BODY")"
OVERVIEW_PROVIDERS_OK="$(python3 - "$OVERVIEW_BODY" <<'PY'
import json, sys
try:
    data = json.load(open(sys.argv[1], encoding="utf-8"))
    print("true" if isinstance(data.get("providers"), list) else "false")
except Exception:
    print("false")
PY
)"

if [[ "$BURST_OK" == "10" && "$BURST_429" == "15" && "$BURST_ERR" == "0" && "$OVERVIEW_HTTP" == "200" && "$OVERVIEW_PROVIDERS_OK" == "true" ]]; then
  RB01_JSON="$(printf '{"status":"pass","ok":%s,"rate_limited_429":%s,"other_errors":%s,"overview_http":%s}' "$BURST_OK" "$BURST_429" "$BURST_ERR" "$OVERVIEW_HTTP")"
else
  OVERALL_PASSED="false"
  RB01_JSON="$(printf '{"status":"fail","ok":%s,"rate_limited_429":%s,"other_errors":%s,"overview_http":%s}' "$BURST_OK" "$BURST_429" "$BURST_ERR" "$OVERVIEW_HTTP")"
fi

# ------------------------------------------------------------------------------
# RB-03: Cache Purge (gw-cli cache purge --vectorize -> HTTP 200)
# ------------------------------------------------------------------------------
log "Running RB-03 (Cache Purge)..."
PURGE_OUT="$TMP_DIR/cache_purge.json"
if GATEWAY_URL="$GATEWAY_URL" GATEWAY_ADMIN_TOKEN="$ADMIN_TOKEN" \
  "${GW_CLI_CMD[@]}" cache purge --vectorize > "$PURGE_OUT"; then
  RB03_JSON='{"status":"pass","http_status":200}'
else
  OVERALL_PASSED="false"
  RB03_JSON='{"status":"fail","http_status":0}'
fi

# ------------------------------------------------------------------------------
# RB-04: Prompt & Experiment Rollback (< 30s, v1 active / v2 inactive)
# ------------------------------------------------------------------------------
log "Running RB-04 (Prompt & Experiment Rollback < 30s)..."
PROMPT_V1_FILE="$TMP_DIR/m4_drill_v1.json"
PROMPT_V2_FILE="$TMP_DIR/m4_drill_v2.json"
cat > "$PROMPT_V1_FILE" <<'EOF'
{
  "system_template": "M4 drill prompt v1 baseline.",
  "default_route": "auto:fastest",
  "version": 1
}
EOF
cat > "$PROMPT_V2_FILE" <<'EOF'
{
  "system_template": "M4 drill prompt v2 canary.",
  "default_route": "auto:fastest",
  "version": 2
}
EOF

PROMPT_LIST_JSON="$TMP_DIR/prompt_list_init.json"
GATEWAY_URL="$GATEWAY_URL" GATEWAY_ADMIN_TOKEN="$ADMIN_TOKEN" \
  "${GW_CLI_CMD[@]}" prompt list --slug m4-drill-prompt --include-inactive > "$PROMPT_LIST_JSON"

read -r V1_PROMPT_ID V2_PROMPT_ID < <(python3 - "$PROMPT_LIST_JSON" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
v1 = ""
v2 = ""
for item in data.get("prompts", []):
    if item.get("version") == 1:
        v1 = item.get("id", "")
    elif item.get("version") == 2:
        v2 = item.get("id", "")
print(f"{v1} {v2}")
PY
)

if [[ -z "$V1_PROMPT_ID" ]]; then
  V1_PUSH_JSON="$TMP_DIR/v1_push.json"
  GATEWAY_URL="$GATEWAY_URL" GATEWAY_ADMIN_TOKEN="$ADMIN_TOKEN" \
    "${GW_CLI_CMD[@]}" prompt push --slug m4-drill-prompt --file "$PROMPT_V1_FILE" --version 1 > "$V1_PUSH_JSON"
  V1_PROMPT_ID="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["id"])' "$V1_PUSH_JSON")"
else
  curl_admin "PATCH" "/admin/prompts/${V1_PROMPT_ID}" '{"is_active":true}' "$TMP_DIR/v1_act.json" >/dev/null
fi

if [[ -z "$V2_PROMPT_ID" ]]; then
  V2_PUSH_JSON="$TMP_DIR/v2_push.json"
  GATEWAY_URL="$GATEWAY_URL" GATEWAY_ADMIN_TOKEN="$ADMIN_TOKEN" \
    "${GW_CLI_CMD[@]}" prompt push --slug m4-drill-prompt --file "$PROMPT_V2_FILE" --version 2 > "$V2_PUSH_JSON"
  V2_PROMPT_ID="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["id"])' "$V2_PUSH_JSON")"
else
  curl_admin "PATCH" "/admin/prompts/${V2_PROMPT_ID}" '{"is_active":true}' "$TMP_DIR/v2_act.json" >/dev/null
fi

EXP_CREATE_BODY='{"name":"m4-drill-ab","kind":"prompt_ab","control_ref":"m4-drill-prompt@v1","treatment_ref":"m4-drill-prompt@v2","traffic_pct":50,"status":"active"}'
EXP_CREATE_RESP="$TMP_DIR/exp_create.json"
EXP_CREATE_HTTP="$(curl_admin "POST" "/admin/experiments" "$EXP_CREATE_BODY" "$EXP_CREATE_RESP")"
if [[ "$EXP_CREATE_HTTP" != "201" && "$EXP_CREATE_HTTP" != "200" ]]; then
  log "Failed to create m4-drill-ab experiment: HTTP $EXP_CREATE_HTTP"
  OVERALL_PASSED="false"
  RB04_JSON='{"status":"fail","elapsed_ms":0,"within_30s":false,"v1_active":false,"v2_active":false}'
else
  EXP_ID="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["id"])' "$EXP_CREATE_RESP")"

  START_MS="$(python3 -c 'import time; print(int(time.time() * 1000))')"

  RB04_STEP_OK="true"
  if "${GW_CLI_CMD[@]}" experiment rollback --help >/dev/null 2>&1; then
    GATEWAY_URL="$GATEWAY_URL" GATEWAY_ADMIN_TOKEN="$ADMIN_TOKEN" \
      "${GW_CLI_CMD[@]}" experiment rollback "$EXP_ID" >/dev/null 2>&1 || RB04_STEP_OK="false"
  else
    EXP_RB_HTTP="$(curl_admin "PATCH" "/admin/experiments/${EXP_ID}" '{"status":"rolled_back","traffic_pct":0}' "$TMP_DIR/exp_rb.json")"
    [[ "$EXP_RB_HTTP" == "200" ]] || RB04_STEP_OK="false"
  fi

  if "${GW_CLI_CMD[@]}" prompt rollback --help >/dev/null 2>&1; then
    GATEWAY_URL="$GATEWAY_URL" GATEWAY_ADMIN_TOKEN="$ADMIN_TOKEN" \
      "${GW_CLI_CMD[@]}" prompt rollback m4-drill-prompt --to v1 >/dev/null 2>&1 || RB04_STEP_OK="false"
  else
    V2_DEACT_HTTP="$(curl_admin "PATCH" "/admin/prompts/${V2_PROMPT_ID}" '{"is_active":false}' "$TMP_DIR/v2_deact.json")"
    V1_REACT_HTTP="$(curl_admin "PATCH" "/admin/prompts/${V1_PROMPT_ID}" '{"is_active":true}' "$TMP_DIR/v1_react.json")"
    [[ "$V2_DEACT_HTTP" == "200" && "$V1_REACT_HTTP" == "200" ]] || RB04_STEP_OK="false"
  fi

  END_MS="$(python3 -c 'import time; print(int(time.time() * 1000))')"
  ELAPSED_MS=$((END_MS - START_MS))

  PROMPT_VERIFY_JSON="$TMP_DIR/prompt_verify.json"
  V1_ACTIVE="false"
  V2_ACTIVE="true"
  if GATEWAY_URL="$GATEWAY_URL" GATEWAY_ADMIN_TOKEN="$ADMIN_TOKEN" \
    "${GW_CLI_CMD[@]}" prompt list --slug m4-drill-prompt --include-inactive > "$PROMPT_VERIFY_JSON" 2>/dev/null; then
    read -r V1_ACTIVE V2_ACTIVE < <(python3 - "$PROMPT_VERIFY_JSON" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
v1 = False
v2 = True
for item in data.get("prompts", []):
    if item.get("version") == 1:
        v1 = bool(item.get("is_active") is True or item.get("is_active") == 1)
    elif item.get("version") == 2:
        v2 = bool(item.get("is_active") is True or item.get("is_active") == 1)
print(f"{str(v1).lower()} {str(v2).lower()}")
PY
)
  else
    RB04_STEP_OK="false"
  fi

  WITHIN_30S="false"
  if [[ "$RB04_STEP_OK" == "true" && "$ELAPSED_MS" -lt 30000 ]]; then
    WITHIN_30S="true"
  fi

  if [[ "$RB04_STEP_OK" == "true" && "$WITHIN_30S" == "true" && "$V1_ACTIVE" == "true" && "$V2_ACTIVE" == "false" ]]; then
    RB04_JSON="$(printf '{"status":"pass","elapsed_ms":%s,"within_30s":true,"v1_active":true,"v2_active":false}' "$ELAPSED_MS")"
  else
    OVERALL_PASSED="false"
    RB04_JSON="$(printf '{"status":"fail","elapsed_ms":%s,"within_30s":%s,"v1_active":%s,"v2_active":%s}' "$ELAPSED_MS" "$WITHIN_30S" "$V1_ACTIVE" "$V2_ACTIVE")"
  fi
fi

# ------------------------------------------------------------------------------
# RB-05: Key Revocation (DELETE /admin/keys/:id -> GET /v1/models returns 401)
# ------------------------------------------------------------------------------
log "Running RB-05 (Key Revocation)..."
REVOKE_BODY="$TMP_DIR/revoke.json"
REVOKE_HTTP="$(curl_admin "DELETE" "/admin/keys/${DRILL_KEY_ID}" "" "$REVOKE_BODY")"
if [[ "$REVOKE_HTTP" == "200" ]]; then
  REVOKED_KEY_IDS+=("$DRILL_KEY_ID")
fi

MODELS_AFTER_BODY="$TMP_DIR/models_after_revoke.json"
MODELS_AFTER_HTTP="$(curl -sS -o "$MODELS_AFTER_BODY" -w '%{http_code}' \
  -K <(printf 'header = "Authorization: Bearer %s"\n' "$DRILL_RAW_KEY") \
  "${GATEWAY_URL}/v1/models")"

unset DRILL_RAW_KEY

if [[ "$REVOKE_HTTP" == "200" && "$MODELS_AFTER_HTTP" == "401" ]]; then
  RB05_JSON="$(printf '{"status":"pass","delete_http":%s,"models_after_revoke_http":%s}' "$REVOKE_HTTP" "$MODELS_AFTER_HTTP")"
else
  OVERALL_PASSED="false"
  RB05_JSON="$(printf '{"status":"fail","delete_http":%s,"models_after_revoke_http":%s}' "$REVOKE_HTTP" "$MODELS_AFTER_HTTP")"
fi

emit_summary
if [[ "$OVERALL_PASSED" != "true" ]]; then
  exit 1
fi
