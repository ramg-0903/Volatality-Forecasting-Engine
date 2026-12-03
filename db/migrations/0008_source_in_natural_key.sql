-- 0008_source_in_natural_key.sql
-- Make `source` part of the predictions natural key, replacing the immutability trigger.
--
-- 0005 made predictions.source immutable with a trigger, so a write could never relabel
-- a live forecast as backfill or the reverse. But one (ticker, date, model) can
-- legitimately have BOTH: a live forecast made on the day, and -- once its label has
-- matured -- a backfill demo row for the same date. With source outside the key those
-- two collided, and the trigger aborted the whole backfill batch.
--
-- With source IN the key the two rows simply coexist, and an upsert can never change
-- source (it is never in the SET list), so the trigger has nothing left to guard.

DROP TRIGGER predictions_source_immutable ON predictions;
DROP FUNCTION predictions_source_immutable();

ALTER TABLE predictions DROP CONSTRAINT predictions_natural_key;
ALTER TABLE predictions
    ADD CONSTRAINT predictions_natural_key
        UNIQUE (ticker, as_of_date, model_name, model_version, source);
