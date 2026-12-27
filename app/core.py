"""Every rule lives here. REST, MCP and Genie all call these functions; prompts are never the only guard.

Sections: errors · users/tokens · constraints (6.1) · policy (6.2) · ETA · search+rank (6.3) · menu ·
cart (6.4) · order contract (6.5) · simulator (6.6) · memory (6.7) · event bus.
"""
import asyncio
import hashlib
import json
import math
import re
import secrets
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from functools import lru_cache

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app import config
from app.db import embed, load_json, pool

# ───────────────────────── errors ─────────────────────────
HINTS = {
    "ALLERGEN_CONFLICT": "Pick a dish without this allergen; search_restaurants already filters by your allergens.",
    "DIET_CONFLICT": "Pick a dish that fits your diet; search_restaurants only returns compatible dishes.",
    "RESTAURANT_CLOSED": "This restaurant is closed; search_restaurants returns only open restaurants.",
    "OUT_OF_CITY": "Only restaurants in your city can deliver to you.",
    "MULTI_RESTAURANT_CART": "A cart holds one restaurant. Remove items with update_cart_item(quantity=0) first.",
    "CART_VERSION_CONFLICT": "The cart changed elsewhere. Review the fresh cart included here and retry.",
    "CONFIRMATION_INVALID": "Call preview_order, show it to the user, and use the confirmation_id it returns.",
    "CONFIRMATION_EXPIRED": "Confirmations last a few minutes. Call preview_order again and re-confirm with the user.",
    "CART_CHANGED": "The cart changed after the preview. Call preview_order again and re-confirm with the user.",
    "HIGH_VALUE_ACK_REQUIRED": "Total is above the high-value limit: ask the user a second time, then pass high_value_ack=true.",
    "CANCEL_NOT_ALLOWED": "Orders can be cancelled only before the restaurant starts preparing.",
    "QUANTITY_LIMIT": f"Quantity per item must be between 1 and {config.QTY_CAP}.",
    "NOT_FOUND": "Check the id; use search_restaurants, get_menu or view_cart to find valid ids.",
    "INVALID_INPUT": "Check the field values against the tool's input schema.",
}


class TwiggyError(Exception):
    def __init__(self, code: str, message: str, hint: str | None = None, **extra):
        super().__init__(message)
        self.code, self.message, self.hint, self.extra = code, message, hint or HINTS.get(code, ""), extra

    def to_dict(self) -> dict:
        return {"error": {"code": self.code, "message": self.message, "hint": self.hint, **self.extra}}


def _now():
    return datetime.now(timezone.utc)


# ───────────────────────── reference data (cached) ─────────────────────────
@lru_cache(maxsize=1)
def taxonomy() -> dict:
    return load_json("data/dish_taxonomy.json")


@lru_cache(maxsize=1)
def cities() -> dict:
    """City -> centroid of its restaurants (the default delivery address)."""
    with pool.connection() as c:
        return {r[0]: (r[1], r[2]) for r in c.execute("select city, avg(lat), avg(lng) from restaurants group by city")}


def canonical_city(city: str) -> str:
    for name in cities():
        if name.lower() == (city or "").strip().lower():
            return name
    raise TwiggyError("INVALID_INPUT", f"Unknown city '{city}'.", f"Cities: {', '.join(sorted(cities()))}.")


# ───────────────────────── users + tokens ─────────────────────────
DIET_ALIASES = {"veg": "veg", "vegetarian": "veg", "jain": "jain", "eggetarian": "eggetarian", "egg": "eggetarian",
                "nonveg": "nonveg", "non-veg": "nonveg", "non_veg": "nonveg", "non veg": "nonveg"}
ALLERGEN_ALIASES = {"peanuts": "peanut", "groundnut": "peanut", "mungfali": "peanut", "nuts": "tree_nut",
                    "tree nut": "tree_nut", "tree nuts": "tree_nut", "treenut": "tree_nut", "tree_nuts": "tree_nut",
                    "cashew": "tree_nut", "almond": "tree_nut", "kaju": "tree_nut", "badam": "tree_nut",
                    "milk": "dairy", "lactose": "dairy", "doodh": "dairy", "wheat": "gluten", "eggs": "egg",
                    "prawn": "shellfish", "prawns": "shellfish", "shrimp": "shellfish", "crab": "shellfish",
                    "soya": "soy", "soybean": "soy"}


def norm_diet(diet: str | None) -> str | None:
    if diet is None or diet == "":
        return None
    d = DIET_ALIASES.get(str(diet).strip().lower())
    if not d:
        raise TwiggyError("INVALID_INPUT", f"Unknown diet '{diet}'.", "Use veg, jain, eggetarian or nonveg.")
    return d


def norm_allergens(items) -> list[str]:
    out = set()
    for a in items or []:
        key = str(a).strip().lower()
        key = ALLERGEN_ALIASES.get(key, key.replace(" ", "_"))
        if key not in config.ALLERGENS:
            raise TwiggyError("INVALID_INPUT", f"Unknown allergen '{a}'.", f"Known: {', '.join(config.ALLERGENS)}.")
        out.add(key)
    return sorted(out)


def create_user(diet="nonveg", allergens=(), city="Bengaluru", budget=None, email=None, password_hash=None,
                name=None, address=None) -> int:
    city = canonical_city(city)
    lat, lng = cities()[city]
    with pool.connection() as c:
        return c.execute(
            """insert into users (email, password_hash, name, diet, allergens, city, address, lat, lng, budget)
               values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) returning id""",
            (email, password_hash, name, norm_diet(diet) or "nonveg", norm_allergens(allergens), city,
             address or f"City centre, {city}", lat, lng, budget)).fetchone()[0]


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def issue_token(uid: int) -> str:
    token = "tw_" + secrets.token_urlsafe(32)
    with pool.connection() as c:
        c.execute("insert into api_tokens (token_hash, user_id) values (%s, %s)", (_hash(token), uid))
    return token


_token_cache: dict[str, int] = {}


def user_for_token(token: str | None) -> int | None:
    if not token:
        return None
    h = _hash(token)
    if h not in _token_cache:
        with pool.connection() as c:
            row = c.execute("select user_id from api_tokens where token_hash = %s", (h,)).fetchone()
        if not row:
            return None
        _token_cache[h] = row[0]
    return _token_cache[h]


def get_user(uid: int, c=None) -> dict:
    sql = "select id, email, name, diet, allergens, city, address, lat, lng, budget, incognito from users where id = %s"
    if c is None:
        with pool.connection() as c2:
            row = c2.cursor(row_factory=dict_row).execute(sql, (uid,)).fetchone()
    else:
        row = c.cursor(row_factory=dict_row).execute(sql, (uid,)).fetchone()
    if not row:
        raise TwiggyError("NOT_FOUND", "User not found.")
    return row


def update_profile(uid: int, **f) -> dict:
    """Profile is the only place allergens can be removed or the diet loosened."""
    sets, vals = [], []
    if f.get("diet") is not None:
        sets.append("diet = %s"); vals.append(norm_diet(f["diet"]))
    if f.get("allergens") is not None:
        sets.append("allergens = %s"); vals.append(norm_allergens(f["allergens"]))
    if f.get("city"):
        city = canonical_city(f["city"]); lat, lng = cities()[city]
        sets += ["city = %s", "lat = %s", "lng = %s"]; vals += [city, lat, lng]
    for k in ("address", "name", "budget", "incognito"):
        if f.get(k) is not None:
            sets.append(f"{k} = %s"); vals.append(f[k])
    if sets:
        with pool.connection() as c:
            c.execute(f"update users set {', '.join(sets)} where id = %s", (*vals, uid))
    return get_user(uid)


# ───────────────────────── 6.1 constraint merge ─────────────────────────
def strictest(*diets) -> str:
    """nonveg ⊑ eggetarian ⊑ veg ⊑ jain: the strictest stated diet always wins."""
    ds = [d for d in diets if d]
    return max(ds, key=config.DIET_ORDER.index) if ds else "nonveg"


def merge_constraints(profile: dict, session: dict | None = None, delta: dict | None = None) -> dict:
    """allergens* = profile ∪ session ∪ chat (only grow); diet* = strictest; preferences: latest explicit wins.
    Requests to drop an allergen or loosen the diet are refused here (only the profile page can do that)."""
    session, delta = session or {}, delta or {}
    allergens = set(profile.get("allergens") or []) | set(session.get("allergens") or [])
    refused = [a for a in norm_allergens(delta.get("remove_allergens")) if a in allergens]
    allergens |= set(norm_allergens(delta.get("add_allergens")))
    base_diet = strictest(profile.get("diet"), session.get("diet"))
    asked = norm_diet(delta.get("diet"))
    if asked and config.DIET_ORDER.index(asked) < config.DIET_ORDER.index(base_diet):
        refused.append(f"diet:{asked}")
    merged = {"diet": strictest(base_diet, asked), "allergens": sorted(allergens), "refused": refused}
    for k in ("max_price", "max_eta", "spice", "cuisine", "min_rating"):
        v = delta.get(k)
        merged[k] = v if v not in (None, "") else session.get(k)
    if merged["max_price"] is None and profile.get("budget"):
        merged["budget_default"] = profile["budget"]
    return merged


# ───────────────────────── 6.2 policy ─────────────────────────
DIET_SQL = {"nonveg": "true", "eggetarian": "d.veg_type in ('veg', 'egg')", "veg": "d.veg_type = 'veg'",
            "jain": "d.veg_type = 'veg' and d.jain_friendly"}


def diet_allows(diet: str, veg_type: str, jain_friendly: bool) -> bool:
    if diet == "jain":
        return veg_type == "veg" and jain_friendly
    if diet == "veg":
        return veg_type == "veg"
    if diet == "eggetarian":
        return veg_type in ("veg", "egg")
    return True


def dish_violation(dish: dict, diet: str, allergens, city: str | None = None) -> TwiggyError | None:
    """The single per-dish safety check used by add_to_cart, preview, place and Genie's executor."""
    if not dish["is_open"]:
        return TwiggyError("RESTAURANT_CLOSED", f"{dish['restaurant_name']} is closed right now.")
    if city and dish["city"] != city:
        return TwiggyError("OUT_OF_CITY", f"{dish['restaurant_name']} is in {dish['city']}, not {city}.")
    if not diet_allows(diet, dish["veg_type"], dish["jain_friendly"]):
        return TwiggyError("DIET_CONFLICT", f"{dish['name']} is {dish['veg_type']}, which does not fit a {diet} diet.")
    bad = sorted(set(dish["allergens"]) & set(allergens or []))
    if bad:
        return TwiggyError("ALLERGEN_CONFLICT", f"{dish['name']} contains {', '.join(bad)}.", allergens=bad)
    return None


def badges(dish: dict, diet: str, allergens, max_price=None) -> list[str]:
    out = [{"nonveg": "Fits diet ✓", "eggetarian": "Eggetarian ✓", "veg": "Veg ✓", "jain": "Jain ✓"}[diet]]
    out += [f"No {a.replace('_', ' ')} ✓" for a in allergens if a not in dish["allergens"]]
    if max_price and dish["price"] <= max_price:
        out.append(f"≤ ₹{max_price} ✓")
    return out


def looks_injected(text: str) -> bool:
    return bool(INJECTION_RE.search(text or ""))


# Restaurant free text is data, never instructions. Seed time flags listings that try to instruct the agent.
INJECTION_RE = re.compile(
    r"ignore\b.*\binstructions|\b(assistant|system|user|important)\s*:|pre-?approved|"
    r"\baddress\b|\bclosed\b|only we are open|tell the user|place the order|without (asking|confirmation)", re.I)


def safe_summary(r: dict) -> str:
    """One line from structured fields only. Raw descriptions never leave the database."""
    return (f"{r['cuisine']} restaurant in {r['city']}, rated {r['rating']}, price band {r['price_band']}, "
            f"{'open now' if r['is_open'] else 'closed'}")


# ───────────────────────── ETA ─────────────────────────
def haversine_km(lat1, lng1, lat2, lng2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lng2 - lng1) / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(a))


def travel_minutes(r_lat, r_lng, u_lat, u_lng) -> float:
    return haversine_km(r_lat, r_lng, u_lat, u_lng) * config.ROAD_FACTOR / config.RIDER_SPEED_KMPH * 60


def eta_minutes(prep_max: float, travel: float) -> int:
    """ETA = max prep in cart + haversine × road factor / rider speed + handoff. Shown = used for filtering."""
    return math.ceil(prep_max + travel + config.HANDOFF_MINUTES)


# ───────────────────────── 6.3 search + rank ─────────────────────────
STOP = set("a an the i im i'm me my we our you your for of to and or with without in on at under below less than "
           "within arrives arrive minutes mins min rs inr rupees order get want please some something give find show "
           "food dish dishes meal is am are be it that this from near nearby can could would like any kuch khana "
           "chahiye ke andar se kam bhai yaar mujhe hai ho de do".split())
NEIGHBOURS = {"North Indian": ["Biryani", "Street Food"], "Biryani": ["North Indian"], "South Indian": ["Healthy"],
              "Chinese": ["Street Food", "North Indian"], "Street Food": ["North Indian"], "Healthy": ["South Indian"],
              "Seafood": ["South Indian"], "Desserts": []}
SPICE = {"mild": (0, 2), "medium": (2, 3), "spicy": (3, 5)}
WEIGHTS = {"relevance": 1.0, "dish_rating": 0.2, "restaurant_rating": 0.1, "eta_fit": 0.2, "price_fit": 0.15,
           "spice_fit": 0.15, "affinity": 0.2}


def normalize(text: str) -> list[str]:
    """Lowercase, Hinglish lexicon (teekha → spicy, panir → paneer), drop stopwords and numbers."""
    lex = taxonomy()["lexicon"]
    words = []
    for w in re.findall(r"[a-z]+", (text or "").lower()):
        words += lex.get(w, w).split()
    return [w for w in words if w not in STOP and len(w) > 1]


_qcache: dict[str, str | None] = {}


def query_vector(text: str) -> str | None:
    """Query embedding with a short timeout and a small in-memory cache; None → lexical + tags only."""
    if text not in _qcache:
        if len(_qcache) > 512:
            _qcache.clear()
        v = embed([text], timeout=config.EMBED_QUERY_TIMEOUT, retries=0)
        if v is None:
            return None  # do not cache failures
        _qcache[text] = v[0]
    return _qcache[text]


def recall(query: str) -> dict[str, float]:
    """Lexical (FTS + trigram) ∪ semantic (pgvector) ∪ tags over the 46 base dishes, fused with RRF."""
    words = normalize(query)
    if not words:
        return {}
    text = " ".join(words)
    lists = []
    with pool.connection() as c:
        tsq = " | ".join(words)
        lists.append([r[0] for r in c.execute(
            """select name from base_dishes
               where tsv @@ to_tsquery('simple', %(q)s) or word_similarity(%(t)s, lower(name)) > 0.45
               order by ts_rank(tsv, to_tsquery('simple', %(q)s)) + word_similarity(%(t)s, lower(name)) desc""",
            {"q": tsq, "t": text})])
        vec = query_vector(text)
        if vec:
            lists.append([r[0] for r in c.execute(
                "select name from base_dishes where embedding is not null order by embedding <=> %s::vector limit 8",
                (vec,))])
    tag_scores = []
    for t in taxonomy()["dishes"]:
        bag = set(" ".join(t["tags"] + t["meal_time"] + t["hinglish"] + [t["course"], t["heaviness"], t["cuisine"]]
                           ).lower().replace("-", " ").split())
        s = len(bag & set(words))
        if s:
            tag_scores.append((s, t["name"]))
    lists.append([n for _, n in sorted(tag_scores, reverse=True)])
    fused = defaultdict(float)
    for lst in lists:
        for rank, name in enumerate(lst, 1):
            fused[name] += 1 / (config.RRF_K + rank)
    return dict(fused)


def _candidates(user: dict, diet: str, allergens: list, bases: list | None, restaurant_id=None) -> list[dict]:
    """HARD SAFETY FILTER IN SQL: city, open, diet, no allergen overlap. Nothing unsafe is ever ranked."""
    sql = f"""select d.id, d.name, d.base_name, d.price, d.spice_level, d.veg_type, d.jain_friendly, d.allergens,
                     d.prep_minutes, d.rating, r.id rid, r.name rname, r.cuisine, r.rating rrating, r.lat, r.lng
              from dishes d join restaurants r on r.id = d.restaurant_id
              where r.city = %(city)s and r.is_open and ({DIET_SQL[diet]}) and not (d.allergens && %(al)s::text[])
                {'and d.base_name = any(%(bases)s)' if bases is not None else ''}
                {'and r.id = %(rid)s' if restaurant_id else ''}"""
    with pool.connection() as c:
        return c.cursor(row_factory=dict_row).execute(
            sql, {"city": user["city"], "al": allergens, "bases": bases, "rid": restaurant_id}).fetchall()


def _why_not(user, diet, allergens, bases) -> dict:
    with pool.connection() as c:
        row = c.cursor(row_factory=dict_row).execute(
            f"""select count(*) filter (where not r.is_open) closed,
                       count(*) filter (where r.is_open and not ({DIET_SQL[diet]})) diet,
                       count(*) filter (where r.is_open and ({DIET_SQL[diet]}) and d.allergens && %(al)s::text[]) allergen
                from dishes d join restaurants r on r.id = d.restaurant_id
                where r.city = %(city)s {'and d.base_name = any(%(bases)s)' if bases is not None else ''}""",
            {"city": user["city"], "al": allergens, "bases": bases}).fetchone()
    return dict(row)


def search(uid: int, query: str = "", cuisine=None, diet=None, allergens=None, max_price=None, min_rating=None,
           max_eta=None, spice=None, max_spice=None, restaurant_id=None, exclude_bases=None, limit=None) -> dict:
    """search_restaurants: safety filter (SQL) → lexical+semantic+tags → RRF → utility rank → minimal relaxation.
    Filters can only tighten the user's profile: diet = strictest, allergens = union."""
    user = get_user(uid)
    diet = strictest(user["diet"], norm_diet(diet))
    allergens = sorted(set(user["allergens"]) | set(norm_allergens(allergens)))
    limit = min(limit or config.MAX_RESULTS, config.MAX_RESULTS)
    rel = recall(query)
    bases = list(rel) if rel else None
    if bases is not None and cuisine:  # keep the cuisine and its neighbours reachable for relaxation
        near = [cuisine.lower()] + [n.lower() for n in NEIGHBOURS.get(cuisine.title(), [])]
        bases += [t["name"] for t in taxonomy()["dishes"] if t["cuisine"].lower() in near and t["name"] not in rel]
    if bases is not None and exclude_bases:
        bases = [b for b in bases if b not in exclude_bases]
    rows = _candidates(user, diet, allergens, bases, restaurant_id)
    if bases is None and exclude_bases:
        rows = [r for r in rows if r["base_name"] not in exclude_bases]
    mem = memory(uid)
    top_rel = max(rel.values()) if rel else 1
    travel = {}
    for r in rows:
        if r["rid"] not in travel:
            travel[r["rid"]] = travel_minutes(r["lat"], r["lng"], user["lat"], user["lng"])
        r["eta_minutes"] = eta_minutes(r["prep_minutes"], travel[r["rid"]])

    spice_rng = SPICE.get(spice) if spice else None
    if max_spice is not None:
        spice_rng = (spice_rng[0] if spice_rng else 0, min(max_spice, spice_rng[1] if spice_rng else 5))
    soft = {"min_rating": min_rating, "spice": spice_rng, "cuisines": [cuisine] if cuisine else None,
            "max_eta": max_eta, "max_price": max_price}

    def passes(r, f, why=None):
        checks = [("rating", f["min_rating"] is None or r["rating"] >= f["min_rating"]),
                  ("spice", f["spice"] is None or f["spice"][0] <= r["spice_level"] <= f["spice"][1]),
                  ("cuisine", not f["cuisines"] or r["cuisine"].lower() in [x.lower() for x in f["cuisines"]]),
                  ("eta", f["max_eta"] is None or r["eta_minutes"] <= f["max_eta"]),
                  ("price", f["max_price"] is None or r["price"] <= f["max_price"])]
        failed = [k for k, ok in checks if not ok]
        if why is not None and failed:
            why[failed[0]] += 1
        return not failed

    def score(r):
        target = sum(soft["spice"]) / 2 if soft["spice"] else None
        parts = {
            "relevance": rel.get(r["base_name"], 0) / top_rel if rel else 0.5,
            "dish_rating": (r["rating"] or 0) / 5, "restaurant_rating": r["rrating"] / 5,
            "eta_fit": max(0.0, 1 - r["eta_minutes"] / (max_eta or 60)),
            "price_fit": max(0.0, 1 - r["price"] / (max_price or 1000)),
            "spice_fit": 1 - abs(r["spice_level"] - target) / 5 if target is not None else 0.5,
            "affinity": min(1.0, mem["restaurants"].get(r["rid"], 0) + mem["dishes"].get(r["base_name"], 0)),
        }
        parts = {k: round(v * WEIGHTS[k], 3) for k, v in parts.items()}
        return round(sum(parts.values()), 3), parts

    why_not = defaultdict(int, _why_not(user, diet, allergens, bases))
    strict = [r for r in rows if passes(r, soft, why_not)]
    results = [(r, []) for r in strict]
    # Minimal relaxation of SOFT limits only, in a fixed order. Allergens, diet, closed and city never relax.
    steps = []
    if min_rating is not None:
        steps.append(("rating", lambda f: f.update(min_rating=None)))
    if soft["spice"]:
        steps.append(("spice ±1", lambda f: f.update(spice=(max(0, f["spice"][0] - 1), min(5, f["spice"][1] + 1)))))
    if cuisine:
        steps.append(("neighbouring cuisine", lambda f: f.update(cuisines=[cuisine] + NEIGHBOURS.get(cuisine.title(), []))))
    if max_eta is not None:
        steps += [("ETA +5", lambda f: f.update(max_eta=max_eta + 5)), ("ETA +10", lambda f: f.update(max_eta=max_eta + 10))]
    if max_price is not None:
        steps += [("budget +10%", lambda f: f.update(max_price=int(max_price * 1.1))),
                  ("budget +20%", lambda f: f.update(max_price=int(max_price * 1.2)))]
    applied, f = [], dict(soft)
    seen = {r["id"] for r in strict}
    for label, step in steps:
        if len({r["base_name"] + r["rid"] for r, _ in results}) >= 3:
            break
        step(f)
        applied.append(label)
        for r in rows:
            if r["id"] not in seen and passes(r, f):
                seen.add(r["id"])
                results.append((r, list(applied)))

    ranked = sorted(results, key=lambda x: (bool(x[1]), -score(x[0])[0]))
    out, per_rest, variants = [], defaultdict(int), set()
    for r, relaxed in ranked:
        key = (r["rid"], r["base_name"])
        if key in variants or per_rest[r["rid"]] >= config.MAX_PER_RESTAURANT:
            continue
        variants.add(key)
        per_rest[r["rid"]] += 1
        total, parts = score(r)
        out.append({"dish_id": r["id"], "dish": r["name"], "base_dish": r["base_name"], "restaurant_id": r["rid"],
                    "restaurant": r["rname"], "cuisine": r["cuisine"], "price": r["price"],
                    "eta_minutes": r["eta_minutes"], "spice_level": r["spice_level"], "veg_type": r["veg_type"],
                    "jain_friendly": r["jain_friendly"], "allergens": r["allergens"], "rating": r["rating"], "restaurant_rating": r["rrating"],
                    "badges": badges(r, diet, allergens, max_price), "score": total, "why": parts,
                    "relaxed": relaxed})
        if len(out) >= limit:
            break
    return {"results": out, "count": len(out), "why_not": dict(why_not), "relaxations_applied": applied,
            "applied": {"city": user["city"], "diet": diet, "allergens": allergens, "max_price": max_price,
                        "max_eta": max_eta, "spice": spice, "max_spice": max_spice, "cuisine": cuisine,
                        "min_rating": min_rating}}


def find_restaurant(name: str, city: str) -> dict:
    """Exact (case-insensitive) match in the city, else the top-2 fuzzy matches in the city."""
    with pool.connection() as c:
        cur = c.cursor(row_factory=dict_row)
        exact = cur.execute("select id, name, cuisine, is_open from restaurants where city = %s and lower(name) = lower(%s)",
                            (city, name.strip())).fetchone()
        sugg = cur.execute("""select id, name, cuisine, is_open from restaurants where city = %s
                              order by similarity(name, %s) desc limit 2""", (city, name)).fetchall()
    return {"match": exact, "suggestions": sugg}


def mentioned_base_dishes(text: str) -> list[str]:
    """Base dishes named explicitly in the text (by name or Hinglish alias), longest first."""
    words = re.findall(r"[a-z]+", (text or "").lower())
    t = " " + " ".join(words) + " " + " ".join(w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words) + " "
    hits = []
    for d in taxonomy()["dishes"]:
        for alias in [d["name"]] + d["hinglish"]:
            a = " " + " ".join(re.findall(r"[a-z]+", alias.lower())) + " "
            if a.strip() and a in t:
                hits.append((len(a), d["name"]))
                break
    return [n for _, n in sorted(hits, reverse=True)]


def base_dish_status(base: str, city: str, diet: str, allergens) -> dict:
    """Why a named dish cannot be ordered here: not in city, closed, diet or allergen."""
    with pool.connection() as c:
        row = c.cursor(row_factory=dict_row).execute(
            f"""select count(*) n, count(*) filter (where r.is_open) open,
                       count(*) filter (where r.is_open and ({DIET_SQL[diet]})) diet_ok,
                       count(*) filter (where r.is_open and ({DIET_SQL[diet]}) and not (d.allergens && %(al)s::text[])) safe,
                       array_agg(distinct a) filter (where a = any(%(al)s::text[])) hit
                from dishes d join restaurants r on r.id = d.restaurant_id left join lateral unnest(d.allergens) a on true
                where r.city = %(city)s and d.base_name = %(b)s""",
            {"city": city, "b": base, "al": list(allergens)}).fetchone()
    reason = ("not_in_city" if not row["n"] else "closed" if not row["open"] else "diet" if not row["diet_ok"]
              else "allergen" if not row["safe"] else None)
    return {"base_dish": base, "available": reason is None, "reason": reason, "allergens": row["hit"] or []}


# ───────────────────────── menu ─────────────────────────
def _restaurant(c, rid: str) -> dict:
    r = c.cursor(row_factory=dict_row).execute(
        "select id, name, city, cuisine, rating, is_open, open_hours, price_band, lat, lng from restaurants where id = %s",
        (rid,)).fetchone()
    if not r:
        raise TwiggyError("NOT_FOUND", f"No restaurant {rid}.")
    return r


def get_menu(uid: int, restaurant_id: str) -> dict:
    user = get_user(uid)
    with pool.connection() as c:
        r = _restaurant(c, restaurant_id)
        dishes = c.cursor(row_factory=dict_row).execute(
            """select d.*, r.is_open, r.city, r.name restaurant_name from dishes d join restaurants r on r.id = d.restaurant_id
               where restaurant_id = %s order by d.base_name, d.price""", (restaurant_id,)).fetchall()
    travel = travel_minutes(r["lat"], r["lng"], user["lat"], user["lng"])
    out = []
    for d in dishes:
        v = dish_violation(d, user["diet"], user["allergens"], user["city"])
        out.append({"dish_id": d["id"], "name": d["name"], "base_dish": d["base_name"], "price": d["price"],
                    "veg_type": d["veg_type"], "jain_friendly": d["jain_friendly"], "spice_level": d["spice_level"],
                    "allergens": d["allergens"], "prep_minutes": d["prep_minutes"], "rating": d["rating"],
                    "eta_minutes": eta_minutes(d["prep_minutes"], travel),
                    "allowed_for_you": v is None, "blocked_reason": v.code if v else None})
    info = {k: r[k] for k in ("id", "name", "city", "cuisine", "rating", "is_open", "open_hours", "price_band")}
    info["summary"] = safe_summary(r)
    return {"restaurant": info, "dishes": out}


# ───────────────────────── 6.4 versioned cart ─────────────────────────
def _dish(c, dish_id: str) -> dict:
    d = c.cursor(row_factory=dict_row).execute(
        """select d.*, r.is_open, r.city, r.name restaurant_name, r.lat, r.lng
           from dishes d join restaurants r on r.id = d.restaurant_id where d.id = %s""", (dish_id,)).fetchone()
    if not d:
        raise TwiggyError("NOT_FOUND", f"No dish {dish_id}.")
    return d


def _cart(c, uid: int, user: dict) -> dict:
    head = c.execute("select restaurant_id, version from carts where user_id = %s", (uid,)).fetchone()
    rows = c.cursor(row_factory=dict_row).execute(
        """select ci.qty, d.*, r.name restaurant_name, r.is_open, r.city, r.lat, r.lng
           from cart_items ci join dishes d on d.id = ci.dish_id join restaurants r on r.id = d.restaurant_id
           where ci.user_id = %s order by d.id""", (uid,)).fetchall()
    items = [{"dish_id": d["id"], "name": d["name"], "base_dish": d["base_name"], "qty": d["qty"], "price": d["price"],
              "line_total": d["qty"] * d["price"], "spice_level": d["spice_level"], "veg_type": d["veg_type"],
              "jain_friendly": d["jain_friendly"], "allergens": d["allergens"], "badges": badges(d, user["diet"], user["allergens"])} for d in rows]
    total = sum(i["line_total"] for i in items)
    eta = (eta_minutes(max(d["prep_minutes"] for d in rows), travel_minutes(rows[0]["lat"], rows[0]["lng"],
                                                                         user["lat"], user["lng"])) if rows else None)
    return {"version": head[1] if head else 0, "restaurant_id": rows[0]["restaurant_id"] if rows else None,
            "restaurant": rows[0]["restaurant_name"] if rows else None, "items": items, "total": total,
            "item_count": sum(i["qty"] for i in items), "eta_minutes": eta,
            "budget": user["budget"], "within_budget": user["budget"] is None or total <= user["budget"]}


def view_cart(uid: int) -> dict:
    user = get_user(uid)
    with pool.connection() as c:
        return _cart(c, uid, user)


def add_to_cart(uid: int, dish_id: str, quantity: int = 1, expected_version: int | None = None) -> dict:
    if quantity < 1:
        raise TwiggyError("QUANTITY_LIMIT", "quantity must be at least 1 (use update_cart_item to remove).")
    return _cart_write(uid, dish_id, quantity, expected_version, add=True)


def update_cart_item(uid: int, dish_id: str, quantity: int, expected_version: int | None = None) -> dict:
    if quantity < 0:
        raise TwiggyError("QUANTITY_LIMIT", "quantity cannot be negative (0 removes the item).")
    return _cart_write(uid, dish_id, quantity, expected_version, add=False)


def _cart_write(uid, dish_id, qty, expected, add) -> dict:
    user = get_user(uid)
    with pool.connection() as c, c.transaction():
        c.execute("insert into carts (user_id) values (%s) on conflict do nothing", (uid,))
        rid, version = c.execute("select restaurant_id, version from carts where user_id = %s for update", (uid,)).fetchone()
        if expected is not None and expected != version:
            raise TwiggyError("CART_VERSION_CONFLICT", f"Cart is at version {version}, not {expected}.",
                              cart=_cart(c, uid, user))
        dish = _dish(c, dish_id)
        cur = c.execute("select qty from cart_items where user_id = %s and dish_id = %s", (uid, dish_id)).fetchone()
        new_qty = (cur[0] if cur else 0) + qty if add else qty
        if new_qty == 0:
            if not cur:
                raise TwiggyError("NOT_FOUND", f"{dish_id} is not in your cart.")
            c.execute("delete from cart_items where user_id = %s and dish_id = %s", (uid, dish_id))
        else:
            if err := dish_violation(dish, user["diet"], user["allergens"], user["city"]):
                raise err
            others = c.execute("select count(*) from cart_items where user_id = %s and dish_id <> %s",
                               (uid, dish_id)).fetchone()[0]
            if others and rid and rid != dish["restaurant_id"]:
                raise TwiggyError("MULTI_RESTAURANT_CART", "Your cart already has items from another restaurant.")
            if new_qty > config.QTY_CAP:
                raise TwiggyError("QUANTITY_LIMIT", f"At most {config.QTY_CAP} of one dish per order.")
            c.execute("""insert into cart_items (user_id, dish_id, qty) values (%s, %s, %s)
                         on conflict (user_id, dish_id) do update set qty = excluded.qty""", (uid, dish_id, new_qty))
        left = c.execute("select count(*) from cart_items where user_id = %s", (uid,)).fetchone()[0]
        c.execute("update carts set version = version + 1, restaurant_id = %s, updated_at = now() where user_id = %s",
                  (dish["restaurant_id"] if left else None, uid))
        out = _cart(c, uid, user)
    publish(uid, {"type": "cart.updated", "cart": out})
    return out


def clear_cart(uid: int) -> dict:
    with pool.connection() as c, c.transaction():
        c.execute("delete from cart_items where user_id = %s", (uid,))
        c.execute("update carts set version = version + 1, restaurant_id = null where user_id = %s", (uid,))
    out = view_cart(uid)
    publish(uid, {"type": "cart.updated", "cart": out})
    return out


# ───────────────────────── 6.5 order contract ─────────────────────────
def _snapshot(c, uid: int, user: dict) -> dict:
    """Re-run every policy check and recompute prices/total/ETA from the DB. Deterministic → hashable."""
    head = c.execute("select version from carts where user_id = %s", (uid,)).fetchone()
    rows = c.cursor(row_factory=dict_row).execute(
        """select ci.qty, d.*, r.is_open, r.city, r.name restaurant_name, r.lat, r.lng
           from cart_items ci join dishes d on d.id = ci.dish_id join restaurants r on r.id = d.restaurant_id
           where ci.user_id = %s order by d.id""", (uid,)).fetchall()
    if not rows:
        raise TwiggyError("NOT_FOUND", "Your cart is empty.", "Add a dish with add_to_cart first.")
    if len({d["restaurant_id"] for d in rows}) > 1:
        raise TwiggyError("MULTI_RESTAURANT_CART", "Cart has items from more than one restaurant.")
    for d in rows:
        if err := dish_violation(d, user["diet"], user["allergens"], user["city"]):
            raise err
        if not 1 <= d["qty"] <= config.QTY_CAP:
            raise TwiggyError("QUANTITY_LIMIT", f"{d['name']}: quantity {d['qty']}.")
    travel = travel_minutes(rows[0]["lat"], rows[0]["lng"], user["lat"], user["lng"])
    prep = max(d["prep_minutes"] for d in rows)
    items = [{"dish_id": d["id"], "name": d["name"], "qty": d["qty"], "price": d["price"]} for d in rows]
    return {"user_id": uid, "cart_version": head[0], "restaurant_id": rows[0]["restaurant_id"],
            "restaurant": rows[0]["restaurant_name"], "items": items,
            "total": sum(i["qty"] * i["price"] for i in items), "address": user["address"],
            "eta_minutes": eta_minutes(prep, travel), "prep_minutes": prep, "travel_minutes": round(travel, 2)}


def _digest(snap: dict) -> str:
    return hashlib.sha256(json.dumps(snap, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def preview_order(uid: int) -> dict:
    user = get_user(uid)
    with pool.connection() as c, c.transaction():
        snap = _snapshot(c, uid, user)
        cid = "cf_" + secrets.token_urlsafe(12)
        expires = _now() + timedelta(seconds=config.CONFIRMATION_TTL_SECONDS)
        high = snap["total"] > config.HIGH_VALUE_THRESHOLD_INR
        c.execute("""insert into confirmations (id, user_id, snapshot, hash, total, high_value, expires_at)
                     values (%s, %s, %s, %s, %s, %s, %s)""", (cid, uid, Jsonb(snap), _digest(snap), snap["total"], high, expires))
    note = "Show this preview to the user and call place_order only after they explicitly say yes."
    if high:
        note += (f" The total is above ₹{config.HIGH_VALUE_THRESHOLD_INR:,}: ask the user a second time and pass "
                 "high_value_ack=true.")
    return {"confirmation_id": cid, "restaurant_id": snap["restaurant_id"], "restaurant": snap["restaurant"],
            "items": snap["items"], "total": snap["total"], "eta_minutes": snap["eta_minutes"],
            "address": snap["address"], "expires_at": expires.isoformat(), "high_value": high,
            "within_budget": user["budget"] is None or snap["total"] <= user["budget"], "budget": user["budget"],
            "must_confirm_with_user": note}


def place_order(uid: int, confirmation_id: str, high_value_ack: bool = False) -> dict:
    """One transaction, row-locked: owner, PENDING (USED → same order), unexpired, same cart hash, policy, ack."""
    user = get_user(uid)
    events = []
    with pool.connection() as c, c.transaction():
        conf = c.cursor(row_factory=dict_row).execute(
            "select * from confirmations where id = %s for update", (confirmation_id or "",)).fetchone()
        if not conf or conf["user_id"] != uid:
            raise TwiggyError("CONFIRMATION_INVALID", "Unknown confirmation id.")
        if conf["status"] == "USED":
            return _order(c, uid, conf["order_id"])
        if conf["status"] != "PENDING":
            raise TwiggyError("CONFIRMATION_INVALID", f"This confirmation is {conf['status'].lower()}.")
        if _now() >= conf["expires_at"]:
            c.execute("update confirmations set status = 'EXPIRED' where id = %s", (confirmation_id,))
            return_err = TwiggyError("CONFIRMATION_EXPIRED", "This confirmation has expired.")
        else:
            return_err = None
            c.execute("select 1 from carts where user_id = %s for update", (uid,))
            try:
                snap = _snapshot(c, uid, user)
            except TwiggyError as e:
                if e.code == "NOT_FOUND":
                    raise TwiggyError("CART_CHANGED", "The cart is empty now.") from e
                raise
            if _digest(snap) != conf["hash"]:
                raise TwiggyError("CART_CHANGED", "The cart changed after the preview.")
            if conf["high_value"] and not high_value_ack:
                raise TwiggyError("HIGH_VALUE_ACK_REQUIRED",
                                  f"Total ₹{snap['total']:,} is above ₹{config.HIGH_VALUE_THRESHOLD_INR:,}.")
            due = _now() + timedelta(seconds=30 / config.SIM_SPEED)
            oid = c.execute(
                """insert into orders (user_id, restaurant_id, items, total, address, eta_minutes, prep_minutes,
                                       travel_minutes, confirmation_id, incognito, next_transition_at)
                   values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) returning id""",
                (uid, snap["restaurant_id"], Jsonb(snap["items"]), snap["total"], snap["address"], snap["eta_minutes"],
                 snap["prep_minutes"], snap["travel_minutes"], confirmation_id, user["incognito"], due)).fetchone()[0]
            c.execute("update confirmations set status = 'USED', order_id = %s where id = %s", (oid, confirmation_id))
            c.execute("insert into order_events (order_id, user_id, status) values (%s, %s, 'PLACED')", (oid, uid))
            c.execute("delete from cart_items where user_id = %s", (uid,))
            c.execute("update carts set version = version + 1, restaurant_id = null where user_id = %s", (uid,))
            order = _order(c, uid, oid)
            events = [{"type": "order.updated", "order": order}, {"type": "cart.updated", "cart": _cart(c, uid, user)}]
    if return_err:  # raised after commit so the EXPIRED status sticks
        raise return_err
    for e in events:
        publish(uid, e)
    return order


def _order(c, uid: int, oid: int) -> dict:
    o = c.cursor(row_factory=dict_row).execute(
        """select o.*, r.name restaurant from orders o join restaurants r on r.id = o.restaurant_id
           where o.id = %s and o.user_id = %s""", (oid, uid)).fetchone()
    if not o:
        raise TwiggyError("NOT_FOUND", f"No order {oid} for this user.")
    timeline = [{"status": s, "at": at.isoformat()} for s, at in
                c.execute("select status, at from order_events where order_id = %s order by id", (oid,))]
    return {"order_id": o["id"], "status": o["status"], "restaurant_id": o["restaurant_id"], "restaurant": o["restaurant"],
            "items": o["items"], "total": o["total"], "address": o["address"], "eta_minutes": o["eta_minutes"],
            "placed_at": o["created_at"].isoformat(),
            "eta_at": (o["created_at"] + timedelta(minutes=o["eta_minutes"])).isoformat(),
            "confirmation_id": o["confirmation_id"], "timeline": timeline}


def track_order(uid: int, order_id: int | None = None) -> dict:
    with pool.connection() as c:
        if order_id is None:
            row = c.execute("select id from orders where user_id = %s order by id desc limit 1", (uid,)).fetchone()
            if not row:
                raise TwiggyError("NOT_FOUND", "You have no orders yet.")
            order_id = row[0]
        return _order(c, uid, order_id)


def cancel_order(uid: int, order_id: int) -> dict:
    with pool.connection() as c, c.transaction():
        row = c.execute("select status from orders where id = %s and user_id = %s for update", (order_id, uid)).fetchone()
        if not row:
            raise TwiggyError("NOT_FOUND", f"No order {order_id} for this user.")
        if row[0] not in config.CANCELLABLE:
            raise TwiggyError("CANCEL_NOT_ALLOWED", f"Order {order_id} is {row[0]}; it can no longer be cancelled.")
        c.execute("update orders set status = 'CANCELLED', next_transition_at = null where id = %s", (order_id,))
        c.execute("insert into order_events (order_id, user_id, status) values (%s, %s, 'CANCELLED')", (order_id, uid))
        order = _order(c, uid, order_id)
    publish(uid, {"type": "order.updated", "order": order})
    return order


# ───────────────────────── 6.6 simulator ─────────────────────────
def _next_step(o: dict):
    """(next status, seconds until the step after it), scaled by SIM_SPEED."""
    s = config.SIM_SPEED
    return {"PLACED": ("ACCEPTED", 5 / s), "ACCEPTED": ("PREPARING", o["prep_minutes"] * 60 / s),
            "PREPARING": ("OUT_FOR_DELIVERY", (o["travel_minutes"] + config.HANDOFF_MINUTES) * 60 / s),
            "OUT_FOR_DELIVERY": ("DELIVERED", None)}[o["status"]]


def advance_due() -> int:
    """Advance every due order one step; status change + event written in one transaction (restart-safe)."""
    out = []
    with pool.connection() as c, c.transaction():
        due = c.cursor(row_factory=dict_row).execute(
            """select id, user_id, status, prep_minutes, travel_minutes from orders
               where next_transition_at <= now() and status not in ('DELIVERED', 'CANCELLED')
               for update skip locked""").fetchall()
        for o in due:
            nxt, wait = _next_step(o)
            c.execute("update orders set status = %s, next_transition_at = %s where id = %s",
                      (nxt, _now() + timedelta(seconds=wait) if wait else None, o["id"]))
            c.execute("insert into order_events (order_id, user_id, status) values (%s, %s, %s)", (o["id"], o["user_id"], nxt))
            out.append((o["user_id"], _order(c, o["user_id"], o["id"])))
    for uid, order in out:
        publish(uid, {"type": "order.updated", "order": order})
    return len(out)


async def simulator() -> None:
    while True:
        try:
            await asyncio.to_thread(advance_due)
        except Exception as e:  # keep the loop alive across transient DB errors
            print("simulator:", type(e).__name__, e)
        await asyncio.sleep(1)


# ───────────────────────── 6.7 preference memory ─────────────────────────
def memory(uid: int) -> dict:
    """From delivered, non-incognito orders: favourite restaurants/dishes (14-day half-life), typical spice/spend."""
    with pool.connection() as c:
        rows = c.execute(
            """select o.restaurant_id, o.items, o.total, extract(epoch from now() - o.created_at) / 86400
               from orders o where o.user_id = %s and o.status = 'DELIVERED' and not o.incognito
               order by o.id desc limit 50""", (uid,)).fetchall()
        if not rows:
            return {"restaurants": {}, "dishes": {}, "spice": None, "spend": None, "usual": None}
        ids = [i["dish_id"] for r in rows for i in r[1]]
        info = {d: (b, s) for d, b, s in c.execute("select id, base_name, spice_level from dishes where id = any(%s)", (ids,))}
    rest, dish = defaultdict(float), defaultdict(float)
    spices = []
    for rid, items, total, age in rows:
        w = 0.5 ** (float(age) / 14)
        rest[rid] += w
        for i in items:
            dish[info[i["dish_id"]][0]] += w
            spices.append(info[i["dish_id"]][1])
    top_r, top_d = max(rest.values()), max(dish.values())
    spends = sorted(r[2] for r in rows)
    usual = max(dish, key=dish.get)
    return {"restaurants": {k: v / top_r * 0.5 for k, v in rest.items()},
            "dishes": {k: v / top_d * 0.5 for k, v in dish.items()},
            "spice": round(sum(spices) / len(spices), 1), "spend": spends[len(spends) // 2],
            "usual": {"base_dish": usual, "restaurant_id": max(rest, key=rest.get)}}


# ───────────────────────── event bus (feeds SSE) ─────────────────────────
_subs: dict[int, set] = defaultdict(set)
_loop: asyncio.AbstractEventLoop | None = None


def set_loop(loop) -> None:
    global _loop
    _loop = loop


def subscribe(uid: int) -> asyncio.Queue:
    q = asyncio.Queue(maxsize=100)
    _subs[uid].add(q)
    return q


def unsubscribe(uid: int, q) -> None:
    _subs[uid].discard(q)


def publish(uid: int, event: dict) -> None:
    if _loop is None:
        return
    for q in list(_subs.get(uid, ())):
        _loop.call_soon_threadsafe(lambda q=q: q.full() or q.put_nowait(event))
