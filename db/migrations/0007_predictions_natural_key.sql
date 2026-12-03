-- 0007_predictions_natural_key.sql
-- Include model_name in the predictions natural key (independent monitoring review, low).
--
-- A forecast is identified by WHICH model made it: (ticker, as_of_date, model_name,
-- model_version). The old key omitted model_name, so two registered models that both
-- reach "version 1" -- e.g. a test model and the production one, or a future second
-- model family -- would overwrite each other's rows through the upsert. Existing rows are
-- unique under the narrower key, so they are unique under this wider one too.

ALTER TABLE predictions DROP CONSTRAINT predictions_ticker_as_of_date_model_version_key;

ALTER TABLE predictions
    ADD CONSTRAINT predictions_natural_key
        UNIQUE (ticker, as_of_date, model_name, model_version);
