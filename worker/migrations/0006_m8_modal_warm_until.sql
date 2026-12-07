-- 0006_m8_modal_warm_until.sql
ALTER TABLE provider_health ADD COLUMN warm_until INTEGER NOT NULL DEFAULT 0;
