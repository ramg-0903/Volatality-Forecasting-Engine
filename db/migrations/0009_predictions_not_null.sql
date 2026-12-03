-- 0009_predictions_not_null.sql
-- Let the database itself refuse a malformed prediction row.
--
-- 1. predictions.source loses its DEFAULT 'live' (from 0004). With a default, any INSERT
--    that forgot the column produced a "live" row that never passed the live checks
--    (out of sample, outcome unknown). Every writer must now say which source it is.
-- 2. predicted_vol and resolves_on become NOT NULL, and a forecast must be positive: a
--    prediction without a value or a maturity date cannot be scored. The Python write
--    path already enforces both; this makes them hold for any writer.

ALTER TABLE predictions ALTER COLUMN source DROP DEFAULT;

ALTER TABLE predictions ALTER COLUMN predicted_vol SET NOT NULL;
ALTER TABLE predictions
    ADD CONSTRAINT predictions_predicted_vol_positive CHECK (predicted_vol > 0);
ALTER TABLE predictions ALTER COLUMN resolves_on SET NOT NULL;
