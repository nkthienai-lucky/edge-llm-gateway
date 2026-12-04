# Frozen Bilingual Evaluation Suite (`eval/`)

Immutable bilingual (Vietnamese + English) evaluation corpus for structured JSON extraction, OpenAI-compatible function tool calling, and abstention enforcement across Teacher and Student models.

## Files

- `dev.jsonl` — **64 rows** for development evaluation, prompt iteration, and baseline calibration:
  - 34 `json_extract` (17 Vietnamese with full diacritics, 17 English)
  - 20 `tool_call` (10 Vietnamese, 10 English)
  - 10 `should_abstain: true` (6 `json_extract`, 4 `tool_call`; 5 Vietnamese, 5 English)
- `held_out.jsonl` — **44 rows** strictly frozen for final Promotion Gate evaluation (`candidate` → `canary` → `active`):
  - 24 `json_extract` (12 Vietnamese with full diacritics, 12 English)
  - 12 `tool_call` (6 Vietnamese, 6 English)
  - 8 `should_abstain: true` (5 `json_extract`, 3 `tool_call`; 4 Vietnamese, 4 English)
- `baseline.json` — Teacher pool reference metrics (`schema_pass_rate: 0.96`, `teacher_field_f1: 0.90`, `abstention_accuracy: 0.95`, `p95_ttft_ms: 1200`).
- `SHA256SUMS` — Cryptographic checksums locking `dev.jsonl` and `held_out.jsonl`.

## Record Schema (`docs/06` §1)

Every JSONL line follows:

```json
{
  "id": "...",
  "task_type": "json_extract|tool_call",
  "messages": [...],
  "json_schema": {...} | null,
  "tools": [...] | null,
  "expected_json": {...} | null,
  "expected_tool_call": {"name": "...", "arguments": {...}} | null,
  "should_abstain": false
}
```

## Integrity & Anti-Contamination Policy

1. Verify frozen checksums before any evaluation or release promotion:
   ```bash
   cd eval && sha256sum -c SHA256SUMS
   ```
2. `dev.jsonl` and `held_out.jsonl` have **zero overlap** in normalized user messages and IDs.
3. Never train SFT/DPO adapters on `held_out.jsonl` or near-duplicate prompts.

## Running Evaluation & Promotion Gate

```bash
# Evaluate against dev or held-out split
gw-cli eval \
  --dataset eval/held_out.jsonl \
  --route auto:quota \
  --baseline eval/baseline.json \
  --out-metrics /tmp/eval_metrics.json

# Promote a registered student model using baseline teacher_field_f1
gw-cli model promote \
  --id mv_qwen35_4b_v1 \
  --target canary \
  --baseline eval/baseline.json
```
