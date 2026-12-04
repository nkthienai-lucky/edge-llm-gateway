#!/usr/bin/env bash
set -euo pipefail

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
  1. D1 database (`gw-prod-db`) + remote migrations (`0001`..`0005`)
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
  "UPSTASH_REDIS_REST_URL"
  "UPSTASH_REDIS_REST_TOKEN"
  "LANGFUSE_PUBLIC_KEY"
  "LANGFUSE_SECRET_KEY"
  "GRAFANA_OTLP_ENDPOINT"
  "GRAFANA_INSTANCE_ID"
  "GRAFANA_API_TOKEN"
  "CF_BYO_LORA_ID"
  "MODAL_VLLM_BASE_URL"
  "MODAL_VLLM_AUTH_TOKEN"
)

print_secret_checklist() {
  echo ""
  echo "=== Production Secrets Checklist (run interactively from worker/) ==="
  echo "# Required core security secrets:"
  for name in "${REQUIRED_SECRETS[@]}"; do
    echo "npx wrangler secret put ${name} --env production"
  done
  echo ""
  echo "# Standing \$0/mo free-tier provider keys:"
  for name in "${PROVIDER_SECRETS[@]}"; do
    echo "npx wrangler secret put ${name} --env production"
  done
  echo ""
  echo "# Optional LLMOps, cache accelerator & student serving secrets:"
  for name in "${OPTIONAL_SECRETS[@]}"; do
    echo "npx wrangler secret put ${name} --env production"
  done
}

if [[ "$MODE" == "dry-run" ]]; then
  echo "[DRY-RUN] Mode enabled (pass --apply to execute Cloudflare provisioning)."
  echo "[DRY-RUN] Working directory: $WORKER_DIR"
  echo ""
  echo "# 1. Create production D1 database and substitute database_id for 'production-placeholder-database-id' in worker/wrangler.jsonc:"
  echo "npx wrangler d1 create gw-prod-db"
  echo "npx wrangler d1 migrations apply DB --remote --env production"
  echo ""
  echo "# 2. Create production Vectorize index (1024 dims, cosine) + 5 string metadata indexes:"
  echo "npx wrangler vectorize create gw-semantic-cache --dimensions=1024 --metric=cosine"
  for field in "${VECTORIZE_METADATA_FIELDS[@]}"; do
    echo "npx wrangler vectorize create-metadata-index gw-semantic-cache --propertyName=${field} --type=string"
  done
  print_secret_checklist
  echo ""
  echo "# 3. Build UI assets and deploy production Worker:"
  echo "(cd \"$REPO_ROOT/ui\" && npm run build)"
  echo "(cd \"$WORKER_DIR\" && npx wrangler deploy --env production)"
  exit 0
fi

cd "$WORKER_DIR"

echo "=== 1. Creating Production D1 Database: gw-prod-db ==="
D1_OUTPUT="$(npx wrangler d1 create gw-prod-db --update-config=false < /dev/null 2>&1)" || {
  echo "$D1_OUTPUT" >&2
  exit 1
}
echo "$D1_OUTPUT"

EXTRACTED_DB_ID="$(printf '%s\n' "$D1_OUTPUT" | grep -Eo '[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}' | head -n 1 || true)"
if [[ -n "$EXTRACTED_DB_ID" ]]; then
  echo ""
  echo ">>> Substitute this database_id for 'production-placeholder-database-id' in worker/wrangler.jsonc:"
  echo "    \"database_id\": \"$EXTRACTED_DB_ID\""
fi

echo ""
echo "=== 2. Creating Production Vectorize Index: gw-semantic-cache ==="
npx wrangler vectorize create gw-semantic-cache --dimensions=1024 --metric=cosine < /dev/null

for field in "${VECTORIZE_METADATA_FIELDS[@]}"; do
  echo "Creating Vectorize metadata index: ${field} (string)"
  npx wrangler vectorize create-metadata-index gw-semantic-cache --propertyName="$field" --type=string
done

if [[ "$SKIP_MIGRATIONS" == "false" ]]; then
  echo ""
  echo "=== 3. Applying Production D1 Migrations ==="
  if grep -q "production-placeholder-database-id" "$WRANGLER_CONFIG"; then
    echo "WARNING: worker/wrangler.jsonc still contains 'production-placeholder-database-id'."
    echo "Update env.production.d1_databases[0].database_id with '$EXTRACTED_DB_ID' and then run:"
    echo "  cd \"$WORKER_DIR\" && npx wrangler d1 migrations apply DB --remote --env production"
  else
    npx wrangler d1 migrations apply DB --remote --env production
  fi
fi

print_secret_checklist
echo ""
echo "=== Next: Build UI & Deploy Production ==="
echo "cd \"$REPO_ROOT/ui\" && npm run build && cd \"$WORKER_DIR\" && npx wrangler deploy --env production"
