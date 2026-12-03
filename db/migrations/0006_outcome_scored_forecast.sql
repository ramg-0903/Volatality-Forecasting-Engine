-- 0006_outcome_scored_forecast.sql
-- Record the forecast each outcome scored (independent monitoring review, finding M2).
--
-- An outcome is a function of two inputs: the prediction's predicted_vol and the realized
-- label features.target_fwd_rv_21. Either can change after scoring -- a re-run of the
-- daily flow overwrites predicted_vol for the same model version, and a feature rebuild
-- after a provider price correction changes the label. The resolver used to score each
-- prediction only once, so such a change left a stale outcome (and stale rolling
-- metrics) forever.
--
-- Storing the scored forecast next to the scored truth (realized_vol, already here) makes
-- each outcome row self-describing ("this forecast was compared with this truth") and
-- lets the resolver detect, by comparing both against their current sources, exactly
-- which outcomes are out of date and re-score only those.

-- Existing outcomes are backfilled from the current forecast. One whose stored error no
-- longer matches that forecast was scored against an older one and is already stale: it
-- is removed so the next resolver run scores it afresh (derived data, rebuilt exactly).
DELETE FROM prediction_outcomes o
USING predictions p
WHERE p.prediction_id = o.prediction_id
  AND abs(o.abs_error - abs(o.realized_vol - p.predicted_vol)) > 1e-12;

ALTER TABLE prediction_outcomes ADD COLUMN predicted_vol numeric;

UPDATE prediction_outcomes o
SET predicted_vol = p.predicted_vol
FROM predictions p
WHERE p.prediction_id = o.prediction_id;

ALTER TABLE prediction_outcomes ALTER COLUMN predicted_vol SET NOT NULL;
