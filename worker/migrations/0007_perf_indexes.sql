-- Performance indexes identified in Cycle-5 deep D1 audit to eliminate
-- full-table scans on tenant/global cache purges, feedback lookup,
-- flywheel retention/auto-judge, and active experiments loading.

CREATE INDEX IF NOT EXISTS idx_exact_cache_tenant_key
  ON exact_cache(tenant_id, cache_key, vector_id);

CREATE INDEX IF NOT EXISTS idx_flywheel_request_id
  ON flywheel_samples(request_id, created_at DESC, id ASC);

CREATE INDEX IF NOT EXISTS idx_flywheel_split_created
  ON flywheel_samples(split, created_at, id, schema_valid, judge_score);

CREATE INDEX IF NOT EXISTS idx_flywheel_unscored_created
  ON flywheel_samples(created_at DESC, id ASC, task_type)
  WHERE judge_score IS NULL;

CREATE INDEX IF NOT EXISTS idx_experiments_status_created
  ON experiments(status, created_at, id);
