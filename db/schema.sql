-- V4 initial schema: BTC-first, append-safe, UTC timestamps.
-- Apply in Supabase SQL Editor. Do not store credentials in this file.

create table if not exists public.market_candles (
  symbol text not null,
  timeframe text not null,
  open_time timestamptz not null,
  close_time timestamptz not null,
  open double precision not null check (open > 0),
  high double precision not null check (high > 0),
  low double precision not null check (low > 0),
  close double precision not null check (close > 0),
  volume double precision not null check (volume >= 0),
  source text not null,
  ingested_at timestamptz not null default now(),
  primary key (symbol, timeframe, open_time),
  check (high >= low),
  check (high >= greatest(open, close)),
  check (low <= least(open, close)),
  check (close_time > open_time)
);

create index if not exists market_candles_symbol_tf_time_idx
  on public.market_candles (symbol, timeframe, open_time desc);

create table if not exists public.data_quality_events (
  id bigint generated always as identity primary key,
  checked_at timestamptz not null default now(),
  source text not null,
  symbol text not null,
  timeframe text not null,
  status text not null check (status in ('ok', 'warning', 'error')),
  details jsonb not null default '{}'::jsonb
);

create table if not exists public.analysis_runs (
  id bigint generated always as identity primary key,
  created_at timestamptz not null default now(),
  symbol text not null,
  engine text not null check (engine in ('investment_cycle', 'trading')),
  timeframe_context jsonb not null default '{}'::jsonb,
  data_status text not null,
  code_version text,
  result jsonb not null
);

create table if not exists public.signals (
  id bigint generated always as identity primary key,
  created_at timestamptz not null default now(),
  symbol text not null,
  engine text not null check (engine in ('investment_cycle', 'trading')),
  action text not null check (action in ('buy', 'sell', 'wait')),
  entry_low double precision,
  entry_high double precision,
  invalidation_price double precision,
  targets jsonb not null default '[]'::jsonb,
  confidence_label text not null,
  rationale jsonb not null default '{}'::jsonb,
  analysis_run_id bigint references public.analysis_runs(id)
);

create table if not exists public.signal_outcomes (
  id bigint generated always as identity primary key,
  signal_id bigint not null references public.signals(id),
  evaluated_at timestamptz not null default now(),
  horizon text not null,
  outcome jsonb not null,
  unique (signal_id, horizon)
);

-- These tables are accessed only by the server-side worker/dashboard.
-- Keep RLS enabled and do not expose service credentials in browser code.
alter table public.market_candles enable row level security;
alter table public.data_quality_events enable row level security;
alter table public.analysis_runs enable row level security;
alter table public.signals enable row level security;
alter table public.signal_outcomes enable row level security;
