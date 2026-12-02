-- 0003_drift_reports_unique.sql
-- Adds the natural-key uniqueness that makes drift-report writes idempotent upserts
-- (non-negotiable rule 5). One drift report per calendar day: re-running the monitor
-- for a date must overwrite that day's row, never append a duplicate.
--
-- drift_reports was empty before this migration, so no de-duplication is needed first.

ALTER TABLE drift_reports
    ADD CONSTRAINT drift_reports_report_date_key UNIQUE (report_date);
