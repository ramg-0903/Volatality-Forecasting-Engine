-- 0005_source_separation.sql
-- Keep backfilled (in-sample) and live results apart, and make the label permanent
-- (independent monitoring review, finding H2).
--
-- 1. performance_metrics gains `source` and it joins the primary key: the rolling error
--    series is computed separately for live and backfill predictions, so an in-sample
--    backfill number can never be pooled into, or read as, live accuracy. The table is
--    a derived cache that `make performance` recomputes in full from
--    prediction_outcomes, so its old pooled rows are dropped rather than guessed at;
--    the next run rebuilds them, now split by source.
--
-- 2. predictions.source becomes immutable. A trigger rejects any UPDATE that changes it,
--    so neither the daily flow nor the backfill (nor a hand-written query) can relabel a
--    backfilled row as live or the reverse. The upsert still sets
--    `source = EXCLUDED.source`, so a conflicting write fails loudly here instead of
--    being silently ignored. (RAISE builds its message by concatenation rather than
--    format placeholders: the migration runner passes this file through the driver's
--    parameter formatting, so this file must contain no percent sign at all.)

DELETE FROM performance_metrics;

ALTER TABLE performance_metrics
    ADD COLUMN source text NOT NULL
        CONSTRAINT performance_metrics_source_check CHECK (source IN ('live', 'backfill'));

ALTER TABLE performance_metrics DROP CONSTRAINT performance_metrics_pkey;
ALTER TABLE performance_metrics
    ADD PRIMARY KEY (metric_date, model_name, model_version, source);

CREATE FUNCTION predictions_source_immutable() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.source IS DISTINCT FROM OLD.source THEN
        RAISE EXCEPTION USING
            ERRCODE = 'check_violation',
            MESSAGE = 'predictions.source is immutable: prediction '
                      || OLD.prediction_id || ' is ' || OLD.source
                      || ', refusing to relabel it ' || NEW.source;
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER predictions_source_immutable
    BEFORE UPDATE OF source ON predictions
    FOR EACH ROW EXECUTE FUNCTION predictions_source_immutable();
