create extension if not exists pg_cron;

create table role_details (
  id bigint generated always as identity primary key,
  role_id text not null,
  title text not null,
  body text not null
);
create index role_details_role_id_idx on role_details (role_id);

create table stories (
  id text primary key,
  title text not null,
  body text not null,
  tags text[] not null default '{}'
);

create table profile_facts (
  id text primary key,
  topic text not null,
  tags text[] not null default '{}',
  body text not null,
  shareable boolean not null default false
);

create table boundaries (
  topic text primary key,
  keywords text[] not null default '{}',
  redirect text not null
);

create table visitors (
  session_id text primary key,
  name text,
  company text,
  hiring_role text,
  contact text,
  summary text,
  booking_offered boolean not null default false,
  notified_contact boolean not null default false,
  notified_booking boolean not null default false,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table rate_limits (
  ip_hash text not null,
  window_start timestamptz not null,
  count integer not null default 0,
  primary key (ip_hash, window_start)
);

create table usage (
  day date primary key,
  tokens bigint not null default 0
);

-- RLS on with no policies: only the service key (which bypasses RLS) can access.
alter table role_details enable row level security;
alter table stories enable row level security;
alter table profile_facts enable row level security;
alter table boundaries enable row level security;
alter table visitors enable row level security;
alter table rate_limits enable row level security;
alter table usage enable row level security;

create function incr_rate(p_ip_hash text, p_window_start timestamptz)
returns integer
language sql
as $$
  insert into rate_limits (ip_hash, window_start, count)
  values (p_ip_hash, p_window_start, 1)
  on conflict (ip_hash, window_start)
  do update set count = rate_limits.count + 1
  returning count;
$$;

create function add_tokens(p_day date, p_n bigint)
returns void
language sql
as $$
  insert into usage (day, tokens) values (p_day, p_n)
  on conflict (day) do update set tokens = usage.tokens + p_n;
$$;

-- Case-insensitive tag overlap, ranked by overlap count.
create function find_stories(p_topics text[], p_limit int default 3)
returns setof stories
language sql
stable
as $$
  select s.*
  from stories s
  cross join lateral (
    select count(*) as overlap
    from unnest(s.tags) t
    where lower(t) = any (select lower(x) from unnest(p_topics) x)
  ) o
  where o.overlap > 0
  order by o.overlap desc, s.id
  limit p_limit;
$$;

revoke execute on function incr_rate(text, timestamptz) from public, anon, authenticated;
revoke execute on function add_tokens(date, bigint) from public, anon, authenticated;
revoke execute on function find_stories(text[], int) from public, anon, authenticated;

select cron.schedule('purge-old-visitors', '0 3 * * *',
  $$delete from visitors where updated_at < now() - interval '12 months'$$);
select cron.schedule('purge-old-rate-limits', '15 3 * * *',
  $$delete from rate_limits where window_start < now() - interval '1 day'$$);
