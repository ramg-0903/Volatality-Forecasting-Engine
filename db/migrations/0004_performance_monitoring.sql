-- 0004_performance_monitoring.sql
-- Delayed-label performance monitoring (build-plan section 10.3 / Day 23).
--
-- 1. predictions.source marks where a forecast came from. 'live' rows are written by
--    the daily flow on the day they are made; 'backfill' rows are generated after the
--    fact for past dates (to demonstrate the resolve loop on frozen data). Backfilled
--    dates overlap the model's training window, so their errors are NOT a measure of
--    live accuracy -- the column keeps the two from ever being confused. Existing rows
--    were all written by the daily flow, so they default to 'live'.
--
-- 2. performance_metrics holds the rolling error series computed from resolved
--    outcomes only. One row per (metric_date, model); re-running overwrites the row
--    (idempotent upsert on the natural key, non-negotiable rule 5).

ALTER TABLE predictions
    ADD COLUMN source text NOT NULL DEFAULT 'live'
        CONSTRAINT predictions_source_check CHECK (source IN ('live', 'backfill'));

CREATE TABLE performance_metrics (
    metric_date    date    NOT NULL,   -- last prediction date (as_of_date) in the window
    model_name     text    NOT NULL,
    model_version  text    NOT NULL,
    window_days    int     NOT NULL,   -- prediction dates in the window (trading days)
    window_start   date    NOT NULL,   -- first prediction date in the window
    n_outcomes     int     NOT NULL,   -- resolved predictions pooled across the universe
    mae            numeric,            -- annualized vol level error
    rmse           numeric,
    qlike          numeric,            -- variance loss; 0 is perfect
    mz_slope       numeric,            -- Mincer-Zarnowitz slope; ~1 when calibrated
    mz_r2          numeric,
    computed_at    timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (metric_date, model_name, model_version)
);
