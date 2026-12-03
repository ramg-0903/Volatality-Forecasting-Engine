-- 0010_alerts.sql
-- Alert records (build-plan sections 9.4 and 10.4): a threshold breach becomes a visible,
-- timestamped, queryable row.
--
-- One row per (alert_date, signal, subject): re-evaluating a date updates its rows
-- instead of appending duplicates (rule 5). alert_date is the as-of date evaluated (the
-- run date for a flow failure). subject names what the alert is about: a model version,
-- a data-quality check, or a flow.

CREATE TABLE alerts (
    id          bigserial   PRIMARY KEY,
    alert_date  date        NOT NULL,
    signal      text        NOT NULL
        CONSTRAINT alerts_signal_check CHECK (signal IN (
            'drift', 'drift_blind', 'performance', 'calibration',
            'data_quality', 'flow_failure')),
    subject     text        NOT NULL,
    severity    text        NOT NULL
        CONSTRAINT alerts_severity_check CHECK (severity IN ('warning', 'alert')),
    observed    double precision,   -- the value that breached (NULL when not numeric)
    threshold   double precision,   -- the threshold it breached
    message     text        NOT NULL,
    details     jsonb,
    created_at  timestamptz NOT NULL DEFAULT now(),
    updated_at  timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT alerts_natural_key UNIQUE (alert_date, signal, subject)
);

CREATE INDEX alerts_date_idx ON alerts (alert_date DESC);
