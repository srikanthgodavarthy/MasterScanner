-- Stock Scalp paper trades (timestamps are naive IST)
CREATE TABLE IF NOT EXISTS stock_scalp_plans (
    plan_id         text PRIMARY KEY,          -- symbol|direction|window|expiry
    symbol          text NOT NULL,
    underlying_key  text NOT NULL,
    option_key      text NOT NULL,
    direction       text NOT NULL,             -- CE | PE
    expiry          text NOT NULL,
    strike          numeric NOT NULL,
    signal_at       timestamp NOT NULL,
    seen_at         timestamp NOT NULL,
    time_stop       timestamp NOT NULL,
    lot_size        integer NOT NULL,
    lots            integer NOT NULL,
    qty             integer NOT NULL,
    entry_premium   numeric NOT NULL,
    stop_premium    numeric NOT NULL,
    t1_premium      numeric NOT NULL,
    t2_premium      numeric,
    risk_amount     numeric NOT NULL,          -- planned loss at the stop, incl. costs
    delta           numeric,
    gamma           numeric,
    iv              numeric,
    underlying      jsonb NOT NULL,            -- entry / stop / T1 / T2 / ATR / VWAP / FVG
    meta            jsonb NOT NULL,            -- votes, R:R, filters, data quality
    status          text NOT NULL DEFAULT 'OPEN',
    t1_hit_at       timestamp,
    last_premium    numeric,
    last_quote_at   timestamp,
    closed_at       timestamp,
    closed_reason   text,
    exit_premium    numeric,
    gross_pnl       numeric,
    net_pnl         numeric
);
CREATE INDEX IF NOT EXISTS stock_scalp_plans_status ON stock_scalp_plans (status, seen_at DESC);
CREATE UNIQUE INDEX IF NOT EXISTS stock_scalp_one_open_per_symbol
    ON stock_scalp_plans (symbol) WHERE status = 'OPEN';
