-- 0005_m3_flywheel_registry.sql
ALTER TABLE model_versions ADD COLUMN abstention_accuracy REAL NOT NULL DEFAULT 0.0;
ALTER TABLE model_versions ADD COLUMN teacher_field_f1 REAL;
