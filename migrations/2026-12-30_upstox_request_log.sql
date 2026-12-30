-- Shared Upstox request budget (also created automatically on first use)
CREATE TABLE IF NOT EXISTS upstox_request_log (ts timestamptz NOT NULL, tag text NOT NULL);
CREATE INDEX IF NOT EXISTS upstox_request_log_ts ON upstox_request_log (ts);
CREATE TABLE IF NOT EXISTS upstox_budget_state (
    id              integer PRIMARY KEY,
    cooldown_until  timestamptz NOT NULL,
    cooldown_s      double precision NOT NULL,
    last_429        timestamptz NOT NULL,
    n429            integer NOT NULL
);
