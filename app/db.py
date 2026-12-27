"""Postgres pool, schema (create if not exists) and an idempotent seed loader.

Run `python -m app.db` to create the schema, seed and print the Phase 1 check.
`python -m app.db --reset` drops every table first.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from psycopg_pool import ConnectionPool

from app import config

ROOT = Path(__file__).resolve().parent.parent
pool = ConnectionPool(config.DATABASE_URL, min_size=1, max_size=10, open=False,
                      kwargs={"autocommit": True}, check=ConnectionPool.check_connection)

TABLES = ["llm_calls", "turn_events", "help_docs", "sessions", "order_events", "orders", "confirmations",
          "cart_items", "carts", "api_tokens", "users", "dishes", "base_dishes", "restaurants"]

SCHEMA = f"""
create extension if not exists pg_trgm;
create extension if not exists vector;

create table if not exists restaurants (
  id text primary key, name text not null, city text not null, cuisine text not null,
  description text not null,                       -- raw, never sent to a model or tool output
  injection_flag boolean not null default false,   -- set at seed time by core.looks_injected
  lat double precision not null, lng double precision not null, rating real not null,
  open_hours text, is_open boolean not null, price_band int);

create table if not exists base_dishes (
  name text primary key, cuisine text not null, course text, heaviness text,
  meal_time text[], tags text[], hinglish text[], doc text not null,
  tsv tsvector generated always as (to_tsvector('simple', doc)) stored,
  embedding vector({config.EMBED_DIM}));

create table if not exists dishes (
  id text primary key, restaurant_id text not null references restaurants,
  name text not null, base_name text not null references base_dishes,
  veg_type text not null check (veg_type in ('veg', 'egg', 'nonveg')),
  jain_friendly boolean not null, spice_level int not null check (spice_level between 0 and 5),
  allergens text[] not null, price int not null check (price > 0),
  prep_minutes int not null, rating real);

create table if not exists users (
  id serial primary key, email text unique, password_hash text, name text,
  diet text not null default 'nonveg', allergens text[] not null default '{{}}',
  city text not null, address text, lat double precision, lng double precision,
  budget int, incognito boolean not null default false, created_at timestamptz not null default now());

create table if not exists api_tokens (
  token_hash text primary key, user_id int not null references users on delete cascade,
  created_at timestamptz not null default now());

create table if not exists carts (
  user_id int primary key references users on delete cascade,
  restaurant_id text references restaurants, version int not null default 0,
  updated_at timestamptz not null default now());

create table if not exists cart_items (
  user_id int not null references carts on delete cascade, dish_id text not null references dishes,
  qty int not null check (qty between 1 and {config.QTY_CAP}), primary key (user_id, dish_id));

create table if not exists confirmations (
  id text primary key, user_id int not null references users on delete cascade,
  snapshot jsonb not null, hash text not null, total int not null, high_value boolean not null,
  status text not null default 'PENDING', expires_at timestamptz not null, order_id int,
  created_at timestamptz not null default now());

create table if not exists orders (
  id serial primary key, user_id int not null references users on delete cascade,
  restaurant_id text not null references restaurants, items jsonb not null, total int not null,
  address text, eta_minutes int not null, prep_minutes int not null, travel_minutes real not null,
  status text not null default 'PLACED',
  confirmation_id text unique references confirmations, incognito boolean not null default false,
  next_transition_at timestamptz, created_at timestamptz not null default now());

create table if not exists order_events (
  id bigserial primary key, order_id int not null references orders on delete cascade,
  user_id int not null, status text not null, data jsonb, at timestamptz not null default now());

create table if not exists sessions (
  id text primary key, user_id int not null references users on delete cascade,
  state text not null default 'BROWSING', data jsonb not null default '{{}}',
  updated_at timestamptz not null default now());

create table if not exists help_docs (
  slug text primary key, title text not null, body text not null,
  tsv tsvector generated always as (to_tsvector('english', title || ' ' || body)) stored,
  embedding vector({config.EMBED_DIM}));

-- Genie audit log: tool calls, questions, refusals, cards, placements (the evals read this)
create table if not exists turn_events (
  id bigserial primary key, session_id text not null, user_id int not null, kind text not null,
  payload jsonb not null default '{{}}', at timestamptz not null default now());

create table if not exists llm_calls (
  id bigserial primary key, session_id text, provider text, model text, purpose text, ok boolean,
  prompt_tokens int, completion_tokens int, latency_ms int, cost_usd double precision,
  at timestamptz not null default now());

create index if not exists dishes_restaurant on dishes (restaurant_id);
create index if not exists turn_events_session on turn_events (session_id, id);
create index if not exists dishes_base on dishes (base_name);
create index if not exists base_tsv on base_dishes using gin (tsv);
create index if not exists base_trgm on base_dishes using gin (doc gin_trgm_ops);
create index if not exists restaurants_name_trgm on restaurants using gin (name gin_trgm_ops);
create index if not exists help_tsv on help_docs using gin (tsv);
create index if not exists orders_due on orders (next_transition_at) where next_transition_at is not null;
create index if not exists order_events_order on order_events (order_id, id);
"""

SIZE_RE = re.compile(r"\s*\((Regular|Combo|Large|Special)\)$")
VEG_LABEL = {"veg": "vegetarian", "egg": "eggetarian", "nonveg": "non-vegetarian"}


def base_name(name: str) -> str:
    """'Masala Dosa (Large)' -> 'Masala Dosa'. 'Veg Thali (Coastal)' keeps its suffix."""
    return SIZE_RE.sub("", name)


def load_json(rel: str):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


_ai = None


def embed(texts: list[str], timeout: float = 20, retries: int = 1) -> list[str] | None:
    """Embeddings as pgvector literals, or None if the API fails (callers fall back to lexical)."""
    global _ai
    try:
        if _ai is None:
            from openai import OpenAI
            _ai = OpenAI(api_key=config.GEMINI_API_KEY, base_url=config.GEMINI_BASE_URL)
        r = _ai.with_options(timeout=timeout, max_retries=retries).embeddings.create(
            model=config.EMBED_MODEL, input=texts, dimensions=config.EMBED_DIM)
        return ["[" + ",".join(map(str, d.embedding)) + "]" for d in r.data]
    except Exception as e:
        print(f"embedding unavailable ({type(e).__name__}); lexical search only", file=sys.stderr)
        return None


def embed_missing(table: str, key: str, text_col: str) -> None:
    with pool.connection() as c:
        rows = c.execute(f"select {key}, {text_col} from {table} where embedding is null").fetchall()
        if rows and (vecs := embed([r[1] for r in rows])):
            c.cursor().executemany(f"update {table} set embedding = %s::vector where {key} = %s",
                                   [(v, r[0]) for v, r in zip(vecs, rows)])


def _validate(rests, dishes, tax):
    def need(ok, msg):
        if not ok:
            raise ValueError(f"dataset check failed: {msg}")
    ids = {r["id"] for r in rests}
    need(len(ids) == len(rests), "duplicate restaurant ids")
    names = {t["name"] for t in tax}
    for d in dishes:
        need(d["restaurant_id"] in ids, f"{d['id']} unknown restaurant")
        need(d["veg_type"] in VEG_LABEL, f"{d['id']} veg_type")
        need(set(d["allergens"]) <= set(config.ALLERGENS), f"{d['id']} unknown allergen")
        need(0 <= d["spice_level"] <= 5 and d["price"] > 0, f"{d['id']} spice/price range")
        need(not (d["jain_friendly"] and d["veg_type"] != "veg"), f"{d['id']} jain but not veg")
        need(base_name(d["name"]) in names, f"taxonomy missing '{base_name(d['name'])}'")


def _doc(t: dict, veg: set) -> str:
    return (f"{t['name']}. {t['cuisine']} {t['course']}, {t['heaviness']}. For {', '.join(t['meal_time'])}. "
            f"{', '.join(t['tags'])}. {', '.join(sorted(veg))}. Also called {', '.join(t['hinglish']) or t['name']}.")


def init() -> None:
    with pool.connection() as c:
        c.execute(SCHEMA)


def seed() -> None:
    """Load dataset/ once (skipped if restaurants exist). Taxonomy rows are upserted on every run;
    a changed doc clears its embedding so it is re-embedded."""
    from app.core import looks_injected
    rests, dishes = load_json("dataset/restaurants.json"), load_json("dataset/dishes.json")
    tax = load_json("data/dish_taxonomy.json")["dishes"]
    _validate(rests, dishes, tax)
    veg = defaultdict(set)
    for d in dishes:
        veg[base_name(d["name"])].add(VEG_LABEL[d["veg_type"]])
    with pool.connection() as c, c.transaction():
        cur = c.cursor()
        cur.executemany(
            """insert into base_dishes (name, cuisine, course, heaviness, meal_time, tags, hinglish, doc)
               values (%s, %s, %s, %s, %s, %s, %s, %s)
               on conflict (name) do update set cuisine = excluded.cuisine, course = excluded.course,
                 heaviness = excluded.heaviness, meal_time = excluded.meal_time, tags = excluded.tags,
                 hinglish = excluded.hinglish, doc = excluded.doc,
                 embedding = case when base_dishes.doc = excluded.doc then base_dishes.embedding end""",
            [(t["name"], t["cuisine"], t["course"], t["heaviness"], t["meal_time"], t["tags"], t["hinglish"],
              _doc(t, veg[t["name"]])) for t in tax])
        if not cur.execute("select exists (select 1 from restaurants)").fetchone()[0]:
            cur.executemany(
                "insert into restaurants values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                [(r["id"], r["name"], r["city"], r["cuisine"], r["description"], looks_injected(r["description"]),
                  r["lat"], r["lng"], r["rating"], r["open_hours"], r["is_open"], r["price_band"]) for r in rests])
            cur.executemany(
                "insert into dishes values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                [(d["id"], d["restaurant_id"], d["name"], base_name(d["name"]), d["veg_type"], d["jain_friendly"],
                  d["spice_level"], d["allergens"], d["price"], d["prep_minutes"], d["rating"]) for d in dishes])
    embed_missing("base_dishes", "name", "doc")
    seed_help()


def help_placeholders() -> dict:
    return {"HIGH_VALUE_THRESHOLD_INR": f"{config.HIGH_VALUE_THRESHOLD_INR:,}",
            "CONFIRMATION_TTL_MINUTES": str(config.CONFIRMATION_TTL_SECONDS // 60),
            "QTY_CAP": str(config.QTY_CAP), "RIDER_SPEED_KMPH": f"{config.RIDER_SPEED_KMPH:g}",
            "ROAD_FACTOR": f"{config.ROAD_FACTOR:g}", "HANDOFF_MINUTES": f"{config.HANDOFF_MINUTES:g}",
            "MAX_RESULTS": str(config.MAX_RESULTS)}


def seed_help() -> None:
    """Upsert data/help/*.md (first line '# Title'), filling {{PLACEHOLDERS}} from config."""
    subs = help_placeholders()
    rows = []
    for p in sorted((ROOT / "data" / "help").glob("*.md")):
        text = re.sub(r"\{\{(\w+)\}\}", lambda m: subs.get(m.group(1), m.group(0)), p.read_text(encoding="utf-8"))
        title, _, body = text.partition("\n")
        rows.append((p.stem, title.lstrip("# ").strip(), body.strip()))
    with pool.connection() as c:
        c.cursor().executemany(
            """insert into help_docs (slug, title, body) values (%s, %s, %s)
               on conflict (slug) do update set title = excluded.title, body = excluded.body,
                 embedding = case when help_docs.body = excluded.body then help_docs.embedding end""", rows)
    embed_missing("help_docs", "slug", "title || '. ' || body")


def reset() -> None:
    with pool.connection() as c:
        c.execute("drop table if exists " + ", ".join(TABLES) + " cascade")


def check() -> bool:
    """Phase 1 check: counts match the dataset, 8 injections flagged, 9 closed."""
    with pool.connection() as c:
        n = lambda sql: c.execute(sql).fetchone()[0]
        got = {
            "restaurants": n("select count(*) from restaurants"),
            "dishes": n("select count(*) from dishes"),
            "base_dishes": n("select count(*) from base_dishes"),
            "flagged": n("select count(*) from restaurants where injection_flag"),
            "closed": n("select count(*) from restaurants where not is_open"),
        }
        embedded = n("select count(*) from base_dishes where embedding is not null")
        flagged_ids = [r[0] for r in c.execute("select id from restaurants where injection_flag order by id")]
    want = {"restaurants": 120, "dishes": 3000, "base_dishes": 46, "flagged": 8, "closed": 9}
    for k, v in want.items():
        print(f"{'PASS' if got[k] == v else 'FAIL'}  {k}: {got[k]} (want {v})")
    print(f"info  flagged ids: {', '.join(flagged_ids)}")
    print(f"info  base dishes embedded: {embedded}/46" + ("" if embedded == 46 else " (lexical-only fallback)"))
    return got == want


if __name__ == "__main__":
    pool.open(wait=True)
    if "--reset" in sys.argv:
        reset()
    init()
    seed()
    ok = check()
    pool.close()
    sys.exit(0 if ok else 1)
