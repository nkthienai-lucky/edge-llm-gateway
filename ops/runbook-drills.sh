#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

DEFAULT_STAGING_URL="https://edge-llm-gateway-staging.khackho01125.workers.dev"
DEFAULT_LOCAL_URL="http://127.0.0.1:8787"

TARGET="staging"
GATEWAY_URL_ARG=""
GATEWAY_URL_EXPLICIT="false"
ALLOW_CUSTOM_URL="false"
STAGING_HOST_VALIDATED="false"
ADMIN_TOKEN_ARG=""
DRY_RUN="false"
SKIP_CLEANUP="false"
CLEANUP_D1="false"
OUT_FILE=""

ARGS_VALIDATED="false"
SUMMARY_EMITTED="false"

CREATED_KEY_IDS=()
REVOKED_KEY_IDS=()
EXP_ID=""
V1_PROMPT_ID=""
V2_PROMPT_ID=""
TMP_DIR=""
GW_CLI_CMD=()
GW_CLI_HAS_KEY_REVOKE="false"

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
  --allow-custom-url [bool]  Allow custom non-staging host for --target staging (still blocks production hosts; default: false)
  --admin-token <TOKEN>      Admin bearer token (fallback: GATEWAY_ADMIN_TOKEN / ADMIN_TOKEN)
  --dry-run [bool]           Print planned drill steps and emit dry-run JSON without network calls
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

is_bool_token() {
  [[ "${1,,}" =~ ^(true|false|1|0|yes|no)$ ]]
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
      GATEWAY_URL_EXPLICIT="true"
      shift 2
      ;;
    --allow-custom-url)
      if [[ $# -ge 2 ]] && is_bool_token "$2"; then
        ALLOW_CUSTOM_URL="$(parse_bool_arg "$2")"
        shift 2
      else
        ALLOW_CUSTOM_URL="true"
        shift
      fi
      ;;
    --admin-token)
      [[ $# -ge 2 ]] || { log "--admin-token requires a value"; exit 2; }
      ADMIN_TOKEN_ARG="$2"
      shift 2
      ;;
    --dry-run)
      if [[ $# -ge 2 ]] && is_bool_token "$2"; then
        DRY_RUN="$(parse_bool_arg "$2")"
        shift 2
      else
        DRY_RUN="true"
        shift
      fi
      ;;
    --skip-cleanup)
      if [[ $# -ge 2 ]] && is_bool_token "$2"; then
        SKIP_CLEANUP="$(parse_bool_arg "$2")"
        shift 2
      else
        SKIP_CLEANUP="true"
        shift
      fi
      ;;
    --cleanup-d1)
      if [[ $# -ge 2 ]] && is_bool_token "$2"; then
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

is_loopback_url() {
  python3 - "$1" <<'PY'
import sys
from urllib.parse import urlsplit
parts = urlsplit(sys.argv[1])
host = (parts.hostname or "").lower()
if parts.scheme not in ("http", "https") or host not in ("127.0.0.1", "localhost", "::1"):
    sys.exit(1)
PY
}

validate_staging_url() {
  python3 - "$1" "$ALLOW_CUSTOM_URL" <<'PY'
import sys
from urllib.parse import urlsplit

raw_url, allow_custom = sys.argv[1], sys.argv[2] == "true"
parts = urlsplit(raw_url)
host = (parts.hostname or "").lower()
if parts.scheme not in ("http", "https") or not host:
    print(f"Invalid staging URL: {raw_url}", file=sys.stderr)
    sys.exit(2)

if host.startswith("edge-llm-gateway.") and "-staging" not in host:
    print(f"Refusing production gateway host for --target staging: {host}", file=sys.stderr)
    sys.exit(2)

if not allow_custom and host != "edge-llm-gateway-staging.khackho01125.workers.dev" and "staging" not in host:
    print(
        f"Refusing non-staging host '{host}' without --allow-custom-url true",
        file=sys.stderr,
    )
    sys.exit(2)
PY
}

case "$TARGET" in
  staging)
    GATEWAY_URL="${GATEWAY_URL_ARG:-${GATEWAY_URL:-$DEFAULT_STAGING_URL}}"
    validate_staging_url "$GATEWAY_URL" || exit 2
    STAGING_HOST_VALIDATED="true"
    ;;
  local)
    if [[ "$GATEWAY_URL_EXPLICIT" == "true" ]]; then
      GATEWAY_URL="$GATEWAY_URL_ARG"
    elif [[ -n "${GATEWAY_URL:-}" ]]; then
      if ! is_loopback_url "$GATEWAY_URL"; then
        log "Ignoring non-loopback GATEWAY_URL env for --target local; using $DEFAULT_LOCAL_URL"
        GATEWAY_URL="$DEFAULT_LOCAL_URL"
      fi
    else
      GATEWAY_URL="$DEFAULT_LOCAL_URL"
    fi
    if ! is_loopback_url "$GATEWAY_URL"; then
      log "Refusing non-loopback URL '$GATEWAY_URL' for --target local (expected 127.0.0.1, localhost, or ::1)"
      exit 2
    fi
    ;;
  *)
    log "Invalid --target '$TARGET' (expected staging or local)"
    exit 2
    ;;
esac
GATEWAY_URL="${GATEWAY_URL%/}"

ADMIN_TOKEN="${ADMIN_TOKEN_ARG:-${GATEWAY_ADMIN_TOKEN:-${ADMIN_TOKEN:-}}}"
if [[ "$DRY_RUN" == "false" ]]; then
  if [[ -z "$ADMIN_TOKEN" ]]; then
    log "ERROR: Missing admin token. Pass --admin-token <TOKEN> or set GATEWAY_ADMIN_TOKEN."
    exit 2
  fi
  if [[ "$ADMIN_TOKEN" == *$'\n'* || "$ADMIN_TOKEN" == *$'\r'* ]]; then
    log "ERROR: Admin token contains illegal CR/LF characters."
    exit 2
  fi
fi

ARGS_VALIDATED="true"

build_json() {
  python3 - "$@" <<'PY'
import json
import sys

out = {}
for item in sys.argv[1:]:
    key, spec = item.split("=", 1)
    kind, raw = spec.split(":", 1)
    if kind == "str":
        out[key] = raw
    elif kind == "int":
        try:
            out[key] = int(raw or 0)
        except ValueError:
            out[key] = 0
    elif kind == "bool":
        out[key] = raw.lower() == "true"
    else:
        raise ValueError(f"Unknown field type: {kind}")
print(json.dumps(out, separators=(",", ":")))
PY
}

escape_curl_header_value() {
  local val="$1"
  val="${val//\\/\\\\}"
  val="${val//\"/\\\"}"
  printf '%s' "$val"
}

resolve_gw_cli() {
  if [[ -n "${GW_CLI_BIN:-}" ]]; then
    GW_CLI_CMD=("$GW_CLI_BIN")
  elif [[ -x "$REPO_ROOT/target/release/gw-cli" ]]; then
    GW_CLI_CMD=("$REPO_ROOT/target/release/gw-cli")
  elif [[ -x "$REPO_ROOT/target/debug/gw-cli" ]]; then
    GW_CLI_CMD=("$REPO_ROOT/target/debug/gw-cli")
  elif command -v gw-cli >/dev/null 2>&1; then
    GW_CLI_CMD=("gw-cli")
  else
    GW_CLI_CMD=("cargo" "run" "--quiet" "--manifest-path" "$REPO_ROOT/Cargo.toml" "-p" "gw-cli" "--")
  fi

  if "${GW_CLI_CMD[@]}" key revoke --help >/dev/null 2>&1; then
    GW_CLI_HAS_KEY_REVOKE="true"
  else
    GW_CLI_HAS_KEY_REVOKE="false"
  fi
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

curl_bearer_request() {
  local method="$1"
  local path="$2"
  local body="${3:-}"
  local resp_file="$4"
  local token="$5"
  local url="${GATEWAY_URL}${path}"

  if [[ "$token" == *$'\n'* || "$token" == *$'\r'* ]]; then
    printf '000\n'
    return 0
  fi

  local cfg_file
  cfg_file="$(mktemp "${TMP_DIR:-/tmp}/curl_cfg.XXXXXX")"
  local escaped_token
  escaped_token="$(escape_curl_header_value "$token")"
  printf 'header = "Authorization: Bearer %s"\n' "$escaped_token" > "$cfg_file"

  local code=""
  if [[ -n "$body" ]]; then
    code="$(curl -sS -o "$resp_file" -w '%{http_code}' \
      -X "$method" \
      -H "Content-Type: application/json" \
      -K "$cfg_file" \
      --data "$body" \
      "$url" 2>/dev/null)" || code="${code:-000}"
  else
    code="$(curl -sS -o "$resp_file" -w '%{http_code}' \
      -X "$method" \
      -K "$cfg_file" \
      "$url" 2>/dev/null)" || code="${code:-000}"
  fi
  rm -f "$cfg_file"
  code="$(printf '%s' "$code" | tr -cd '0-9' | head -c 3)"
  printf '%s\n' "${code:-000}"
}

curl_admin() {
  curl_bearer_request "$1" "$2" "${3:-}" "$4" "$ADMIN_TOKEN"
}

emit_summary() {
  local summary_json
  summary_json="$(python3 - "$TARGET" "$GATEWAY_URL" "$DRY_RUN" "$SKIP_CLEANUP" "$OVERALL_PASSED" \
    "$RB01_JSON" "$RB03_JSON" "$RB04_JSON" "$RB05_JSON" <<'PY'
import json
import sys
from urllib.parse import urlsplit, urlunsplit

target, raw_url, dry_run, skip_cleanup, overall_passed, rb01, rb03, rb04, rb05 = sys.argv[1:10]
parts = urlsplit(raw_url)
host = parts.hostname or ""
if ":" in host and not host.startswith("["):
    netloc = f"[{host}]"
else:
    netloc = host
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
  SUMMARY_EMITTED="true"
  printf '%s\n' "$summary_json"
  if [[ -n "$OUT_FILE" ]]; then
    mkdir -p "$(dirname "$OUT_FILE")"
    printf '%s\n' "$summary_json" > "$OUT_FILE"
  fi
}

cleanup() {
  local exit_code=$?
  set +e

  if [[ "$ARGS_VALIDATED" == "true" && "$SUMMARY_EMITTED" == "false" ]]; then
    if [[ "$exit_code" -ne 0 ]]; then
      OVERALL_PASSED="false"
      [[ "$RB01_JSON" == '{"status":"pending"}' ]] && RB01_JSON='{"status":"fail","reason":"aborted"}'
      [[ "$RB03_JSON" == '{"status":"pending"}' ]] && RB03_JSON='{"status":"fail","reason":"aborted"}'
      [[ "$RB04_JSON" == '{"status":"pending"}' ]] && RB04_JSON='{"status":"fail","reason":"aborted"}'
      [[ "$RB05_JSON" == '{"status":"pending"}' ]] && RB05_JSON='{"status":"fail","reason":"aborted"}'
    fi
    emit_summary || true
  fi

  if [[ "$DRY_RUN" == "false" && "$SKIP_CLEANUP" == "false" && -n "$ADMIN_TOKEN" ]]; then
    local kid
    for kid in "${CREATED_KEY_IDS[@]:-}"; do
      if [[ -n "$kid" ]] && ! is_key_revoked "$kid"; then
        if [[ "$GW_CLI_HAS_KEY_REVOKE" == "true" ]]; then
          GATEWAY_URL="$GATEWAY_URL" GATEWAY_ADMIN_TOKEN="$ADMIN_TOKEN" \
            "${GW_CLI_CMD[@]}" key revoke "$kid" >/dev/null 2>&1 || true
        else
          local del_tmp="${TMP_DIR:-/tmp}/cleanup_key_${kid}.json"
          curl_admin "DELETE" "/admin/keys/${kid}" "" "$del_tmp" >/dev/null 2>&1 || true
        fi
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
      local d1_sql="DELETE FROM experiments WHERE name LIKE 'm4-drill-%'; DELETE FROM prompts WHERE slug = 'm4-drill-prompt'; DELETE FROM api_keys WHERE name LIKE 'm4-drill-%';"
      if [[ "$TARGET" == "local" ]]; then
        if [[ -n "${LOCAL_SQLITE_PATH:-}" && -f "${LOCAL_SQLITE_PATH}" ]]; then
          if ! python3 - "$LOCAL_SQLITE_PATH" <<'PY' >/dev/null 2>&1
import sqlite3, sys
conn = sqlite3.connect(sys.argv[1])
with conn:
    conn.execute("DELETE FROM experiments WHERE name LIKE 'm4-drill-%'")
    conn.execute("DELETE FROM prompts WHERE slug = 'm4-drill-prompt'")
    conn.execute("DELETE FROM api_keys WHERE name LIKE 'm4-drill-%'")
conn.close()
PY
          then
            log "WARNING: Local SQLite cleanup failed for $LOCAL_SQLITE_PATH"
          fi
        fi
        if [[ -d "$REPO_ROOT/worker/node_modules" ]]; then
          if ! (cd "$REPO_ROOT/worker" && npx --no-install wrangler d1 execute gw-local-db --local --yes --command "$d1_sql" < /dev/null) >/dev/null 2>&1; then
            log "WARNING: Local wrangler D1 cleanup failed for gw-local-db"
          fi
        fi
      elif [[ "$TARGET" == "staging" && "$STAGING_HOST_VALIDATED" == "true" && -d "$REPO_ROOT/worker/node_modules" ]]; then
        if ! (cd "$REPO_ROOT/worker" && npx --no-install wrangler d1 execute gw-staging-db --remote --env staging --yes --command "$d1_sql" < /dev/null) >/dev/null 2>&1; then
          log "WARNING: Remote staging D1 cleanup failed for gw-staging-db"
        fi
      fi
    fi
  fi

  if [[ -n "$TMP_DIR" && -d "$TMP_DIR" ]]; then
    rm -rf "$TMP_DIR"
  fi
  return "$exit_code"
}
trap cleanup EXIT

if [[ "$DRY_RUN" == "true" ]]; then
  log "[DRY-RUN] target=$TARGET url=$GATEWAY_URL skip_cleanup=$SKIP_CLEANUP"
  log "[DRY-RUN] RB-01: gw-cli key create --name m4-drill-rb01 --rpm 10 && gw-cli burst-test --count 25 --expect-allowed 10 --path /v1/models --method GET && GET /admin/overview"
  log "[DRY-RUN] RB-03: gw-cli cache purge --vectorize (assert HTTP 200)"
  log "[DRY-RUN] RB-04: push m4-drill-prompt v1 & v2 -> create prompt_ab experiment m4-drill-ab -> time gw-cli experiment rollback + gw-cli prompt rollback m4-drill-prompt --to v1 (<30s, v1 active / v2 inactive)"
  log "[DRY-RUN] RB-05: gw-cli key revoke / DELETE /admin/keys/\$KEY_ID -> assert GET /v1/models returns HTTP 401"
  RB01_JSON='{"status":"dry_run","ok":10,"rate_limited_429":15,"other_errors":0,"overview_http":200}'
  RB03_JSON='{"status":"dry_run","http_status":200}'
  RB04_JSON='{"status":"dry_run","elapsed_ms":0,"within_30s":true,"exp_rolled_back":true,"v1_active":true,"v2_active":false}'
  RB05_JSON='{"status":"dry_run","delete_http":200,"models_after_revoke_http":401}'
  emit_summary
  exit 0
fi

resolve_gw_cli
TMP_DIR="$(mktemp -d)"

# ------------------------------------------------------------------------------
# RB-01: 429 Burst Storm (rpm=10, burst 25 -> exact ok=10, 429=15) + /admin/overview
# ------------------------------------------------------------------------------
log "Running RB-01 (429 Burst Storm)..."
KEY_CREATE_JSON="$TMP_DIR/key_create.json"
DRILL_KEY_ID=""
DRILL_RAW_KEY=""
if GATEWAY_URL="$GATEWAY_URL" GATEWAY_ADMIN_TOKEN="$ADMIN_TOKEN" \
  "${GW_CLI_CMD[@]}" key create \
    --name "m4-drill-rb01-$(date +%s)" \
    --rpm 10 \
    --rpd 100 \
    --tpm 40000 > "$KEY_CREATE_JSON" 2>/dev/null; then
  read -r DRILL_KEY_ID DRILL_RAW_KEY < <(python3 - "$KEY_CREATE_JSON" <<'PY' || echo "NONE NONE"
import json, sys
try:
    data = json.load(open(sys.argv[1], encoding="utf-8"))
    kid = data.get("id") or "NONE"
    raw = data.get("raw_key") or "NONE"
    print(f"{kid} {raw}")
except Exception:
    print("NONE NONE")
PY
)
  [[ "$DRILL_KEY_ID" == "NONE" ]] && DRILL_KEY_ID=""
  [[ "$DRILL_RAW_KEY" == "NONE" ]] && DRILL_RAW_KEY=""
fi
rm -f "$KEY_CREATE_JSON"

BURST_OK="0"
BURST_429="0"
BURST_ERR="0"
OVERVIEW_HTTP="000"
OVERVIEW_PROVIDERS_OK="false"

if [[ -z "$DRILL_KEY_ID" || -z "$DRILL_RAW_KEY" ]]; then
  log "RB-01 key create failed"
  OVERALL_PASSED="false"
  RB01_JSON="$(build_json status=str:fail ok=int:0 rate_limited_429=int:0 other_errors=int:1 overview_http=int:0 reason=str:key_create_failed)"
else
  CREATED_KEY_IDS+=("$DRILL_KEY_ID")
  BURST_OUT="$TMP_DIR/burst.txt"
  GATEWAY_URL="$GATEWAY_URL" GATEWAY_API_KEY="$DRILL_RAW_KEY" \
    "${GW_CLI_CMD[@]}" burst-test \
      --count 25 \
      --expect-allowed 10 \
      --path /v1/models \
      --method GET > "$BURST_OUT" 2>/dev/null || true

  read -r BURST_OK BURST_429 BURST_ERR < <(python3 - "$BURST_OUT" <<'PY' || echo "0 0 1"
import re, sys
try:
    text = open(sys.argv[1], encoding="utf-8").read()
    m_ok = re.search(r'\bok=(\d+)\b', text)
    m_429 = re.search(r'rate_limited\(429\)=(\d+)', text)
    m_err = re.search(r'\bother_errors=(\d+)\b', text)
    if not (m_ok and m_429 and m_err):
        print("0 0 1")
    else:
        print(m_ok.group(1), m_429.group(1), m_err.group(1))
except Exception:
    print("0 0 1")
PY
)

  OVERVIEW_BODY="$TMP_DIR/overview.json"
  OVERVIEW_HTTP="$(curl_admin "GET" "/admin/overview" "" "$OVERVIEW_BODY")"
  OVERVIEW_PROVIDERS_OK="$(python3 - "$OVERVIEW_BODY" <<'PY' || echo "false"
import json, sys
try:
    data = json.load(open(sys.argv[1], encoding="utf-8"))
    print("true" if isinstance(data.get("providers"), list) else "false")
except Exception:
    print("false")
PY
)"

  if [[ "$BURST_OK" == "10" && "$BURST_429" == "15" && "$BURST_ERR" == "0" && "$OVERVIEW_HTTP" == "200" && "$OVERVIEW_PROVIDERS_OK" == "true" ]]; then
    RB01_JSON="$(build_json status=str:pass ok=int:"$BURST_OK" rate_limited_429=int:"$BURST_429" other_errors=int:"$BURST_ERR" overview_http=int:"$OVERVIEW_HTTP")"
  else
    OVERALL_PASSED="false"
    RB01_JSON="$(build_json status=str:fail ok=int:"$BURST_OK" rate_limited_429=int:"$BURST_429" other_errors=int:"$BURST_ERR" overview_http=int:"$OVERVIEW_HTTP")"
  fi
fi

# ------------------------------------------------------------------------------
# RB-03: Cache Purge (gw-cli cache purge --vectorize -> HTTP 200)
# ------------------------------------------------------------------------------
log "Running RB-03 (Cache Purge)..."
PURGE_OUT="$TMP_DIR/cache_purge.json"
if GATEWAY_URL="$GATEWAY_URL" GATEWAY_ADMIN_TOKEN="$ADMIN_TOKEN" \
  "${GW_CLI_CMD[@]}" cache purge --vectorize > "$PURGE_OUT" 2>/dev/null; then
  RB03_JSON="$(build_json status=str:pass http_status=int:200)"
else
  OVERALL_PASSED="false"
  RB03_JSON="$(build_json status=str:fail http_status=int:0)"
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

RB04_SETUP_OK="true"
PROMPT_LIST_JSON="$TMP_DIR/prompt_list_init.json"
if ! GATEWAY_URL="$GATEWAY_URL" GATEWAY_ADMIN_TOKEN="$ADMIN_TOKEN" \
  "${GW_CLI_CMD[@]}" prompt list --slug m4-drill-prompt --include-inactive > "$PROMPT_LIST_JSON" 2>/dev/null; then
  log "RB-04 prompt list failed"
  RB04_SETUP_OK="false"
else
  read -r V1_PROMPT_ID V2_PROMPT_ID < <(python3 - "$PROMPT_LIST_JSON" <<'PY' || echo "NONE NONE"
import json, sys
try:
    data = json.load(open(sys.argv[1], encoding="utf-8"))
    v1 = ""
    v2 = ""
    for item in data.get("prompts", []):
        if item.get("version") == 1:
            v1 = item.get("id", "")
        elif item.get("version") == 2:
            v2 = item.get("id", "")
    print(f"{v1 or 'NONE'} {v2 or 'NONE'}")
except Exception:
    print("NONE NONE")
PY
)
  [[ "$V1_PROMPT_ID" == "NONE" ]] && V1_PROMPT_ID=""
  [[ "$V2_PROMPT_ID" == "NONE" ]] && V2_PROMPT_ID=""
fi

if [[ "$RB04_SETUP_OK" == "true" ]]; then
  if [[ -z "$V1_PROMPT_ID" ]]; then
    V1_PUSH_JSON="$TMP_DIR/v1_push.json"
    if GATEWAY_URL="$GATEWAY_URL" GATEWAY_ADMIN_TOKEN="$ADMIN_TOKEN" \
      "${GW_CLI_CMD[@]}" prompt push --slug m4-drill-prompt --file "$PROMPT_V1_FILE" --version 1 > "$V1_PUSH_JSON" 2>/dev/null; then
      V1_PROMPT_ID="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("id",""))' "$V1_PUSH_JSON" 2>/dev/null || echo "")"
    fi
    [[ -n "$V1_PROMPT_ID" ]] || RB04_SETUP_OK="false"
  else
    V1_ACT_HTTP="$(curl_admin "PATCH" "/admin/prompts/${V1_PROMPT_ID}" '{"is_active":true}' "$TMP_DIR/v1_act.json")"
    [[ "$V1_ACT_HTTP" == "200" ]] || RB04_SETUP_OK="false"
  fi
fi

if [[ "$RB04_SETUP_OK" == "true" ]]; then
  if [[ -z "$V2_PROMPT_ID" ]]; then
    V2_PUSH_JSON="$TMP_DIR/v2_push.json"
    if GATEWAY_URL="$GATEWAY_URL" GATEWAY_ADMIN_TOKEN="$ADMIN_TOKEN" \
      "${GW_CLI_CMD[@]}" prompt push --slug m4-drill-prompt --file "$PROMPT_V2_FILE" --version 2 > "$V2_PUSH_JSON" 2>/dev/null; then
      V2_PROMPT_ID="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("id",""))' "$V2_PUSH_JSON" 2>/dev/null || echo "")"
    fi
    [[ -n "$V2_PROMPT_ID" ]] || RB04_SETUP_OK="false"
  else
    V2_ACT_HTTP="$(curl_admin "PATCH" "/admin/prompts/${V2_PROMPT_ID}" '{"is_active":true}' "$TMP_DIR/v2_act.json")"
    [[ "$V2_ACT_HTTP" == "200" ]] || RB04_SETUP_OK="false"
  fi
fi

if [[ "$RB04_SETUP_OK" != "true" ]]; then
  OVERALL_PASSED="false"
  RB04_JSON="$(build_json status=str:fail elapsed_ms=int:0 within_30s=bool:false exp_rolled_back=bool:false v1_active=bool:false v2_active=bool:false reason=str:prompt_setup_failed)"
else
  EXP_CREATE_BODY='{"name":"m4-drill-ab","kind":"prompt_ab","control_ref":"m4-drill-prompt@v1","treatment_ref":"m4-drill-prompt@v2","traffic_pct":50,"status":"active"}'
  EXP_CREATE_RESP="$TMP_DIR/exp_create.json"
  EXP_CREATE_HTTP="$(curl_admin "POST" "/admin/experiments" "$EXP_CREATE_BODY" "$EXP_CREATE_RESP")"
  if [[ "$EXP_CREATE_HTTP" == "201" || "$EXP_CREATE_HTTP" == "200" ]]; then
    EXP_ID="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("id",""))' "$EXP_CREATE_RESP" 2>/dev/null || echo "")"
  fi

  if [[ -z "$EXP_ID" ]]; then
    log "Failed to create m4-drill-ab experiment: HTTP $EXP_CREATE_HTTP"
    OVERALL_PASSED="false"
    RB04_JSON="$(build_json status=str:fail elapsed_ms=int:0 within_30s=bool:false exp_rolled_back=bool:false v1_active=bool:false v2_active=bool:false reason=str:experiment_create_failed)"
  else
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
      V1_REACT_HTTP="$(curl_admin "PATCH" "/admin/prompts/${V1_PROMPT_ID}" '{"is_active":true}' "$TMP_DIR/v1_react.json")"
      V2_DEACT_HTTP="$(curl_admin "PATCH" "/admin/prompts/${V2_PROMPT_ID}" '{"is_active":false}' "$TMP_DIR/v2_deact.json")"
      [[ "$V1_REACT_HTTP" == "200" && "$V2_DEACT_HTTP" == "200" ]] || RB04_STEP_OK="false"
    fi

    END_MS="$(python3 -c 'import time; print(int(time.time() * 1000))')"
    ELAPSED_MS=$((END_MS - START_MS))

    EXP_VERIFY_JSON="$TMP_DIR/exp_verify.json"
    EXP_VERIFY_HTTP="$(curl_admin "GET" "/admin/experiments" "" "$EXP_VERIFY_JSON")"
    EXP_ROLLED_BACK="false"
    if [[ "$EXP_VERIFY_HTTP" == "200" ]]; then
      EXP_ROLLED_BACK="$(python3 - "$EXP_VERIFY_JSON" "$EXP_ID" <<'PY' || echo "false"
import json, sys
try:
    data = json.load(open(sys.argv[1], encoding="utf-8"))
    exp_id = sys.argv[2]
    items = data.get("experiments", data) if isinstance(data, dict) else data
    if isinstance(items, list):
        for item in items:
            if isinstance(item, dict) and item.get("id") == exp_id:
                ok = item.get("status") == "rolled_back" and int(item.get("traffic_pct", -1)) == 0
                print("true" if ok else "false")
                sys.exit(0)
    print("false")
except Exception:
    print("false")
PY
)"
    else
      RB04_STEP_OK="false"
    fi

    PROMPT_VERIFY_JSON="$TMP_DIR/prompt_verify.json"
    V1_ACTIVE="false"
    V2_ACTIVE="true"
    if GATEWAY_URL="$GATEWAY_URL" GATEWAY_ADMIN_TOKEN="$ADMIN_TOKEN" \
      "${GW_CLI_CMD[@]}" prompt list --slug m4-drill-prompt --include-inactive > "$PROMPT_VERIFY_JSON" 2>/dev/null; then
      read -r V1_ACTIVE V2_ACTIVE < <(python3 - "$PROMPT_VERIFY_JSON" <<'PY' || echo "false true"
import json, sys
try:
    data = json.load(open(sys.argv[1], encoding="utf-8"))
    v1 = False
    v2 = True
    for item in data.get("prompts", []):
        if item.get("version") == 1:
            v1 = bool(item.get("is_active") is True or item.get("is_active") == 1)
        elif item.get("version") == 2:
            v2 = bool(item.get("is_active") is True or item.get("is_active") == 1)
    print(f"{str(v1).lower()} {str(v2).lower()}")
except Exception:
    print("false true")
PY
)
    else
      RB04_STEP_OK="false"
    fi

    WITHIN_30S="false"
    if [[ "$RB04_STEP_OK" == "true" && "$ELAPSED_MS" -lt 30000 ]]; then
      WITHIN_30S="true"
    fi

    if [[ "$RB04_STEP_OK" == "true" && "$WITHIN_30S" == "true" && "$EXP_ROLLED_BACK" == "true" && "$V1_ACTIVE" == "true" && "$V2_ACTIVE" == "false" ]]; then
      RB04_JSON="$(build_json status=str:pass elapsed_ms=int:"$ELAPSED_MS" within_30s=bool:true exp_rolled_back=bool:true v1_active=bool:true v2_active=bool:false)"
    else
      OVERALL_PASSED="false"
      RB04_JSON="$(build_json status=str:fail elapsed_ms=int:"$ELAPSED_MS" within_30s=bool:"$WITHIN_30S" exp_rolled_back=bool:"$EXP_ROLLED_BACK" v1_active=bool:"$V1_ACTIVE" v2_active=bool:"$V2_ACTIVE")"
    fi
  fi
fi

# ------------------------------------------------------------------------------
# RB-05: Key Revocation (gw-cli key revoke / DELETE /admin/keys/:id -> GET /v1/models returns 401)
# ------------------------------------------------------------------------------
log "Running RB-05 (Key Revocation)..."
if [[ -z "$DRILL_KEY_ID" || -z "$DRILL_RAW_KEY" ]]; then
  OVERALL_PASSED="false"
  RB05_JSON="$(build_json status=str:fail delete_http=int:0 models_after_revoke_http=int:0 reason=str:no_drill_key)"
else
  REVOKE_BODY="$TMP_DIR/revoke.json"
  REVOKE_HTTP="000"
  if [[ "$GW_CLI_HAS_KEY_REVOKE" == "true" ]]; then
    if GATEWAY_URL="$GATEWAY_URL" GATEWAY_ADMIN_TOKEN="$ADMIN_TOKEN" \
      "${GW_CLI_CMD[@]}" key revoke "$DRILL_KEY_ID" > "$REVOKE_BODY" 2>/dev/null; then
      REVOKE_HTTP="200"
      REVOKED_KEY_IDS+=("$DRILL_KEY_ID")
    else
      REVOKE_HTTP="000"
    fi
  else
    REVOKE_HTTP="$(curl_admin "DELETE" "/admin/keys/${DRILL_KEY_ID}" "" "$REVOKE_BODY")"
    if [[ "$REVOKE_HTTP" == "200" ]]; then
      REVOKED_KEY_IDS+=("$DRILL_KEY_ID")
    fi
  fi

  MODELS_AFTER_BODY="$TMP_DIR/models_after_revoke.json"
  MODELS_AFTER_HTTP="$(curl_bearer_request "GET" "/v1/models" "" "$MODELS_AFTER_BODY" "$DRILL_RAW_KEY")"
  unset DRILL_RAW_KEY

  if [[ "$REVOKE_HTTP" == "200" && "$MODELS_AFTER_HTTP" == "401" ]]; then
    RB05_JSON="$(build_json status=str:pass delete_http=int:"$REVOKE_HTTP" models_after_revoke_http=int:"$MODELS_AFTER_HTTP")"
  else
    OVERALL_PASSED="false"
    RB05_JSON="$(build_json status=str:fail delete_http=int:"$REVOKE_HTTP" models_after_revoke_http=int:"$MODELS_AFTER_HTTP")"
  fi
fi

emit_summary
if [[ "$OVERALL_PASSED" != "true" ]]; then
  exit 1
fi
