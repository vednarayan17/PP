"""Genie: a plain-Python state machine per conversation (Part A of the architecture).

Per turn: Input guard → fast path (yes / no / track, no AI) → Understand (LLM #1, JSON) → Constraint merger (core) →
Ask-or-act gate (≤ 1 question) → Planner + executor (the same MCP tools, with the user's token; ≤ 2 replans) →
Responder (LLM #2, slots filled by code) → Verifier (claims vs tool results; revise once, then template) →
order card → explicit yes → place_order → live tracking.

States: BROWSING → CART_BUILDING → AWAITING_CONFIRMATION → (AWAITING_HIGH_VALUE_ACK) → ORDER_PLACED → TRACKING.
Restaurant descriptions never reach a model: tools never return them.
"""
import asyncio
import json
import re
import time
import uuid
from contextlib import AsyncExitStack
from functools import lru_cache

from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI
from psycopg.types.json import Jsonb

from app import config, core
from app.db import pool

REFUSED_NOTE = "For your safety I can't relax your allergies or diet in chat; you can change them on your profile page."
PLAN_STEPS = {"SEARCH", "MENU", "ADD", "UPDATE", "REMOVE", "VIEW", "PREVIEW"}  # PLACE is never a plan step
INTENTS = {"discover", "add", "set_qty", "swap", "remove", "checkout", "cancel", "track", "help", "smalltalk"}
CUISINES = ["South Indian", "North Indian", "Chinese", "Street Food", "Healthy", "Seafood", "Biryani", "Desserts"]
YES = re.compile(r"^\s*(yes|yep|yeah|yup|y|ok|okay|sure|confirm(ed)?|place it|place (the )?order|go ahead|do it|haan?|"
                 r"haan ji|ha|theek hai|thik hai|done|order it|yes please|haan bhej do)\b[\s.!]*$", re.I)
NO = re.compile(r"^\s*(no|nope|nah|nahi|nahin|na|cancel|stop|wait|change( it)?|not now|don'?t)\b", re.I)
TRACK = re.compile(r"where('?s| is) my (order|food)|track|order status|kab aayega|kahan hai", re.I)
NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
       "ek": 1, "do": 2, "teen": 3, "char": 4, "paanch": 5, "single": 1, "double": 2, "a couple": 2}
HINGLISH = re.compile(r"\b(bhai|kuch|chahiye|ke andar|se kam|teekha|teekhi|halka|meetha|karo|bhej|dena|mujhe|yaar|"
                      r"kya|hai|haan|nahi|khana|wala|wali)\b", re.I)


# ───────────────────────── LLM client: Groq → Gemini → guided mode ─────────────────────────
@lru_cache(maxsize=None)
def _client(name: str) -> AsyncOpenAI:
    key, base = {"groq": (config.GROQ_API_KEY, config.GROQ_BASE_URL),
                 "gemini": (config.GEMINI_API_KEY, config.GEMINI_BASE_URL)}[name]
    return AsyncOpenAI(api_key=key, base_url=base, max_retries=0)


def _llm_row(T, provider, model, purpose, ok, usage, ms):
    pin, pout = (usage.prompt_tokens, usage.completion_tokens) if usage else (0, 0)
    price = config.PRICES.get(model, (0, 0))
    T.llm_rows.append((T.sid, provider, model, purpose, ok, pin, pout, ms, (pin * price[0] + pout * price[1]) / 1e6))


async def llm(messages: list, purpose: str, T, json_mode: bool = False, max_tokens: int = 700) -> str | None:
    """One retry per provider on timeout / 5xx / 429; ~8 s per call. None means guided mode (no AI)."""
    for name, model in (("groq", config.GROQ_MODEL), ("gemini", config.GEMINI_MODEL)):
        if not model or not _client(name).api_key:
            continue
        for _ in range(2):
            t = time.time()
            try:
                r = await _client(name).chat.completions.create(
                    model=model, messages=messages, temperature=0.2, max_tokens=max_tokens,
                    timeout=config.LLM_TIMEOUT, reasoning_effort="low",
                    **({"response_format": {"type": "json_object"}} if json_mode else {}))
                _llm_row(T, name, model, purpose, True, r.usage, int((time.time() - t) * 1000))
                if r.choices[0].message.content:
                    return r.choices[0].message.content
            except (APITimeoutError, APIConnectionError, APIStatusError) as e:
                _llm_row(T, name, model, purpose, False, None, int((time.time() - t) * 1000))
                if isinstance(e, APIStatusError) and e.status_code not in (408, 429) and e.status_code < 500:
                    break  # a 4xx will not fix itself: next provider
    return None


# ───────────────────────── Understand: LLM #1 (+ deterministic extraction) ─────────────────────────
UNDERSTAND = """You parse one message to Twiggy, a food delivery app in India, into JSON. Reply with JSON only:
{"intents": [one or more of discover, add, set_qty, swap, remove, checkout, cancel, track, help, smalltalk],
 "query": "short English food phrase to search, Hinglish translated, '' if none (no prices, no allergens, no diet words)",
 "dish_ref": "words pointing at a cart item or shown option ('it', 'the paneer'), or null",
 "option_index": 1-based number if the user picks one of the shown options, else null,
 "quantity": integer or null, "restaurant_name": "named restaurant or null",
 "diet": "veg|jain|eggetarian|nonveg or null (only if the user states it)",
 "add_allergens": [allergens the user says to avoid, from: dairy, gluten, soy, peanut, tree_nut, egg, shellfish],
 "remove_allergens": [allergens the user asks to allow again],
 "max_price": total budget in rupees or null, "max_eta": minutes or null,
 "spice": "mild|medium|spicy or null", "less_spicy": true/false,
 "cuisine": one of South Indian, North Indian, Chinese, Street Food, Healthy, Seafood, Biryani, Desserts, or null,
 "order_now": true if the user wants food ordered/added (not just ideas), "you_pick": true if they let us choose,
 "plan": ordered steps from SEARCH, MENU, ADD, UPDATE, REMOVE, VIEW, PREVIEW,
 "lang": "en" or "hinglish"}
Rules: 'dessert'/'something sweet' → cuisine Desserts. A dish named alone ('egg fried rice please') means order_now.
'make it two' → set_qty with quantity 2. 'swap X for Y' → swap. Questions about rules, refunds, delivery, privacy,
allergen tags or how Twiggy works → help. Never output PLACE.
Examples:
"bhai kuch teekha veg 300 ke andar" → {"intents":["discover"],"query":"spicy","diet":"veg","max_price":300,"spice":"spicy","order_now":true,"plan":["SEARCH","ADD","PREVIEW"],"lang":"hinglish"}
"halka sa khana chahiye, peanut allergy hai" → {"intents":["discover"],"query":"light","add_allergens":["peanut"],"order_now":true,"plan":["SEARCH","ADD","PREVIEW"],"lang":"hinglish"}
"make it two" → {"intents":["set_qty"],"dish_ref":"it","quantity":2,"plan":["UPDATE","PREVIEW"],"lang":"en"}
"swap the paneer for something less spicy" → {"intents":["swap"],"dish_ref":"the paneer","less_spicy":true,"plan":["SEARCH","REMOVE","ADD","PREVIEW"],"lang":"en"}
"what is the cancellation policy?" → {"intents":["help"],"plan":[],"lang":"en"}"""


def rule_parse(text: str) -> dict:
    """Deterministic extraction. Runs on every turn: its safety fields are merged with the model's (only tighten),
    and it is the whole parser in guided mode when no model is available."""
    t = text.lower()
    out = {"intents": [], "query": "", "dish_ref": None, "option_index": None, "quantity": None,
           "restaurant_name": None, "diet": None, "add_allergens": [], "remove_allergens": [], "max_price": None,
           "max_eta": None, "spice": None, "less_spicy": False, "cuisine": None, "order_now": False,
           "you_pick": False, "plan": [], "lang": "hinglish" if HINGLISH.search(t) else "en"}
    words = {**{a: a for a in config.ALLERGENS}, **core.ALLERGEN_ALIASES, "nut": "tree_nut", "tree nut": "tree_nut",
             "egg": "egg", "peanut": "peanut"}
    for w, a in words.items():
        w_re = re.escape(w).replace("_", "[ _]")
        if re.search(rf"\b(no|without|avoid|bina|allergic to|allergy to|zero)\s+(any\s+)?{w_re}s?\b|\b{w_re}s?[- ]?(free|allergy|nahi)\b", t):
            out["add_allergens"].append(a)
    out["add_allergens"] = sorted(set(out["add_allergens"]))
    if re.search(r"\bjain\b", t):
        out["diet"] = "jain"
    elif re.search(r"\beggetarian\b", t):
        out["diet"] = "eggetarian"
    elif re.search(r"\b(vegetarian|i am veg|i'm veg|pure veg)\b", t):
        out["diet"] = "veg"
    if m := re.search(r"(?:under|below|less than|within|upto|up to|max|budget(?: of)?|₹|rs\.?)\s*₹?\s*(\d{2,5})|(\d{2,5})\s*(?:ke andar|se kam|tak|rupees|rs)", t):
        out["max_price"] = int(m.group(1) or m.group(2))
    if m := re.search(r"(\d{1,3})\s*(?:min|mins|minutes)", t):
        out["max_eta"] = int(m.group(1))
    if m := re.search(r"\b(?:make it|for|order|get|x)\s+(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|do|teen)\b(?!\s*(?:min|mins|minutes|rs|rupees|km|star))|\b(\d{1,2})\s+(?!min|mins|minutes|rs|rupees|km|star)[a-z]", t):
        q = m.group(1) or m.group(2)
        out["quantity"] = int(q) if q.isdigit() else NUM.get(q)
        if out["quantity"] and out["max_price"] == out["quantity"]:
            out["quantity"] = None
    if re.search(r"less spicy|not (so |too )?spicy|kam teekha|milder", t):
        out["less_spicy"] = True
    elif re.search(r"\b(spicy|teekha|teekhi|hot)\b", t):
        out["spice"] = "spicy"
    elif re.search(r"\bmild\b", t):
        out["spice"] = "mild"
    for cz in CUISINES:
        if cz.lower() in t or (cz == "Desserts" and re.search(r"\b(dessert|sweet|meetha|mithai)", t)):
            out["cuisine"] = cz
            break
    if m := re.search(r"\bfrom ([A-Z][\w']*(?: [A-Z0-9][\w']*)*)", text):
        out["restaurant_name"] = m.group(1)
    out["you_pick"] = bool(re.search(r"you pick|whatever|recommend|anything|surprise|your choice", t))
    if m := re.search(r"\b(?:option|number|#)\s*(\d)\b|^\s*(\d)\s*$|\b(first|second|third)\b", t):
        out["option_index"] = int(m.group(1) or m.group(2)) if (m.group(1) or m.group(2)) else \
            {"first": 1, "second": 2, "third": 3}[m.group(3)]
    if re.search(r"\bmake it\b|\bset (it|quantity)\b", t):
        out["intents"] = ["set_qty"]; out["dish_ref"] = "it"
    elif re.search(r"\b(swap|replace|instead)\b", t):
        out["intents"] = ["swap"]; out["dish_ref"] = "it"
    elif re.search(r"\b(remove|delete|hata)\b", t):
        out["intents"] = ["remove"]; out["dish_ref"] = "it"
    elif re.search(r"\bcancel\b.*\border\b|\bcancel my\b", t):
        out["intents"] = ["cancel"]
    elif TRACK.search(t):
        out["intents"] = ["track"]
    elif re.search(r"\b(how|why|what|policy|refund|privacy|rule|can i|do you)\b", t) and not re.search(r"\b(order|want|get me|recommend)\b", t):
        out["intents"] = ["help"]
    elif re.search(r"\b(checkout|check out|that'?s all|place my order|preview)\b", t):
        out["intents"] = ["checkout"]
    else:
        out["intents"] = ["discover"]
    out["order_now"] = bool(re.search(r"\b(order|get me|i want|i'?d like|please|bhej|send|for two|for the|deliver|chahiye)\b", t)) \
        or bool(core.mentioned_base_dishes(text))
    noise = set(core.STOP) | {"vegetarian", "veg", "jain", "eggetarian", "allergic", "allergy", "free", "no", "spicy",
                              "two", "office", "dinner", "lunch", "breakfast"} | set(config.ALLERGENS) | set(words)
    out["query"] = " ".join(w for w in re.findall(r"[a-z]+", t) if w not in noise and w not in NUM)
    if out["spice"] == "spicy":
        out["query"] = (out["query"] + " spicy").strip()
    for meal in ("dinner", "lunch", "breakfast", "light"):
        if meal in t:
            out["query"] = (out["query"] + " " + meal).strip()
    return out


@lru_cache(maxsize=1)
def _food_vocab() -> frozenset:
    words = set()
    for t in core.taxonomy()["dishes"]:
        words |= set(core.normalize(" ".join([t["name"]] + t["hinglish"])))
    return frozenset(words - {"veg", "special", "masala"})


@lru_cache(maxsize=1)
def _search_vocab() -> frozenset:
    """Every word the search can act on: dish words, tags, course, heaviness, meal time, cuisines."""
    words = set(_food_vocab())
    for t in core.taxonomy()["dishes"]:
        for v in [t["cuisine"], t["course"], t["heaviness"], *t["meal_time"], *t["tags"]]:
            words |= set(core.normalize(str(v).replace("_", " ")))
    return frozenset(words | {"spicy", "mild", "light", "healthy", "sweet", "dessert", "drink", "snack"})


def searchable(query: str) -> bool:
    return any(w in _search_vocab() for w in core.normalize(query or ""))


def _validate_parse(d: dict, rules: dict) -> dict:
    """Coerce the model's JSON into the schema; deterministic safety extraction is unioned in (only tightens)."""
    out = dict(rules)
    if isinstance(d, dict):
        intents = [i for i in d.get("intents") or [] if i in INTENTS]
        out.update({k: d.get(k) for k in ("query", "dish_ref", "restaurant_name", "spice", "cuisine") if d.get(k)})
        if rules.get("restaurant_name"):  # the user's exact words beat the model's paraphrase ("Spice House 7")
            out["restaurant_name"] = rules["restaurant_name"]
        for k in ("option_index", "quantity", "max_eta"):  # the model is authoritative here (null included)
            out[k] = int(d[k]) if isinstance(d.get(k), (int, float)) and d[k] > 0 else None
        if isinstance(d.get("max_price"), (int, float)) and d["max_price"] > 0:  # budget: model, else rules
            out["max_price"] = int(d["max_price"])
        for k in ("order_now", "you_pick", "less_spicy"):
            out[k] = bool(d.get(k)) or rules[k]
        if intents:
            out["intents"] = intents
        out["plan"] = [s for s in d.get("plan") or [] if s in PLAN_STEPS]
        out["remove_allergens"] = [a for a in d.get("remove_allergens") or [] if a in config.ALLERGENS]
        out["add_allergens"] = sorted(set(rules["add_allergens"]) | {a for a in d.get("add_allergens") or []
                                                                      if a in config.ALLERGENS})
        diets = [x for x in (d.get("diet"), rules["diet"]) if x in core.DIET_ALIASES]
        out["diet"] = core.strictest(*[core.norm_diet(x) for x in diets]) if diets else None
    # keep dish/ingredient words the user actually typed (e.g. "panir") even if the model's query dropped them
    have = set(core.normalize(out.get("query") or ""))
    extra = [w for w in core.normalize(rules["query"]) if w in _food_vocab() and w not in have]
    out["query"] = " ".join([out.get("query") or ""] + extra).strip()
    if out.get("cuisine") and out["cuisine"] not in CUISINES:
        out["cuisine"] = None
    if out.get("spice") not in core.SPICE:
        out["spice"] = None
    return out


async def understand(text: str, s: dict, cart: dict, T) -> tuple[dict, bool]:
    rules = rule_parse(text)
    ctx = {"state": s["state"], "cart": [{"name": i["name"], "qty": i["qty"]} for i in cart["items"]],
           "shown_options": [o["label"] for o in s.get("options", [])], "recent": s["history"][-4:]}
    msgs = [{"role": "system", "content": UNDERSTAND},
            {"role": "user", "content": f"Context: {json.dumps(ctx)}\nMessage: {text}"}]
    raw = await llm(msgs, "understand", T, json_mode=True)
    if raw is None:
        return rules, False  # guided mode
    for attempt in range(2):  # one repair retry on invalid JSON
        try:
            return _validate_parse(json.loads(raw), rules), True
        except (json.JSONDecodeError, TypeError, AttributeError):
            if attempt:
                break
            raw = await llm(msgs + [{"role": "assistant", "content": raw or ""},
                                    {"role": "user", "content": "That was not valid JSON. Reply with the JSON object only."}],
                            "understand_repair", T, json_mode=True)
            if raw is None:
                break
    return rules, True


# ───────────────────────── MCP client (same tools as external clients) ─────────────────────────
class Turn:
    """Holds the MCP session, the trace and everything the verifier checks for one turn."""

    def __init__(self, uid, token, sid, emit):
        self.uid, self.token, self.sid, self.emit = uid, token, sid, emit
        self.stack, self.client = AsyncExitStack(), None
        self.calls, self.tool_results, self.events = 0, [], []
        self.dishes, self.restaurants = {}, {}   # ids seen in tool results this turn → facts for slot filling
        self.claims = set()                      # state changes that really happened: added, placed, cancelled, ...
        self.logs, self.llm_rows, self.user_text = [], [], ""  # logs are written once at the end of the turn

    def log(self, kind, payload):
        self.logs.append((self.sid, self.uid, kind, Jsonb(payload)))

    def flush(self):
        with pool.connection() as c:
            c.cursor().executemany("insert into turn_events (session_id, user_id, kind, payload) values (%s, %s, %s, %s)",
                                   self.logs)
            c.cursor().executemany("""insert into llm_calls (session_id, provider, model, purpose, ok, prompt_tokens,
                                      completion_tokens, latency_ms, cost_usd) values (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                                   self.llm_rows)

    async def call(self, name: str, **args):
        if self.client is None:
            http = await self.stack.enter_async_context(create_mcp_http_client(
                headers={"Authorization": f"Bearer {self.token}"}))
            self.client = await self.stack.enter_async_context(Client(
                streamable_http_client(config.SELF_MCP_URL, http_client=http)))
        args = {k: v for k, v in args.items() if v is not None}
        t = time.time()
        r = await self.client.call_tool(name, args)
        ms = int((time.time() - t) * 1000)
        data = r.structured_content
        if data is None:
            try:
                data = json.loads(r.content[0].text)
            except Exception:
                data = {"error": {"code": "INVALID_INPUT", "message": getattr(r.content[0], "text", "")[:200]}}
        ok = not r.is_error
        self.calls += 1
        self._absorb(data)
        summary = _summarize(name, ok, data)
        self.tool_results.append({"tool": name, "ok": ok, "data": data})
        self.emit({"type": "trace", "tool": name, "args": args, "ok": ok, "summary": summary, "ms": ms})
        self.log("tool", {"tool": name, "args": args, "ok": ok, "ms": ms, "summary": summary,
                                               "code": None if ok else data.get("error", {}).get("code")})
        return ok, data

    def _absorb(self, data):
        for d in (data.get("results") or []) + (data.get("items") or []) + (data.get("dishes") or []):
            self.dishes[d["dish_id"]] = d
            if d.get("restaurant_id"):
                self.restaurants[d["restaurant_id"]] = d.get("restaurant")
        if data.get("restaurant_id"):
            self.restaurants[data["restaurant_id"]] = data.get("restaurant")
        if isinstance(data.get("restaurant"), dict):
            self.restaurants[data["restaurant"]["id"]] = data["restaurant"]["name"]


def _summarize(name, ok, d):
    if not ok:
        e = d.get("error", {})
        return f"{e.get('code')}: {e.get('message')}"
    if name == "search_restaurants":
        return f"{d['count']} results" + (f", relaxed: {', '.join(d['relaxations_applied'])}" if d["relaxations_applied"] else "") \
            + f"; excluded {', '.join(f'{v} {k}' for k, v in d['why_not'].items() if v)}"
    if name in ("add_to_cart", "update_cart_item", "view_cart"):
        return f"cart v{d['version']}: {d['item_count']} items, ₹{d['total']}"
    if name == "preview_order":
        return f"confirmation {d['confirmation_id']} · ₹{d['total']} · {d['eta_minutes']} min" + (" · high value" if d["high_value"] else "")
    if name in ("place_order", "track_order", "cancel_order"):
        return f"order #{d['order_id']} {d['status']}"
    if name == "get_menu":
        return f"{len(d['dishes'])} dishes"
    return "ok"


# ───────────────────────── sessions + audit log ─────────────────────────
def _load_session(sid: str, uid: int) -> dict:
    with pool.connection() as c:
        row = c.execute("select user_id, state, data from sessions where id = %s", (sid,)).fetchone()
    if row and row[0] == uid:
        return {**row[2], "state": row[1]}
    return {"state": "BROWSING", "history": [], "constraints": {}, "card": None, "options": [], "pending": None,
            "asked": False}


def _save_session(sid: str, uid: int, s: dict) -> None:
    data = {k: v for k, v in s.items() if k != "state"}
    with pool.connection() as c:
        c.execute("""insert into sessions (id, user_id, state, data) values (%s, %s, %s, %s)
                     on conflict (id) do update set state = excluded.state, data = excluded.data, updated_at = now()
                     where sessions.user_id = excluded.user_id""", (sid, uid, s["state"], Jsonb(data)))


# ───────────────────────── Help RAG ─────────────────────────
def help_search(q: str, k: int = 3) -> list[dict]:
    """FTS + pgvector over help_docs, fused with RRF. Only passages with a real keyword or close vector match."""
    lists = []
    with pool.connection() as c:
        lists.append([r[0] for r in c.execute(
            """select slug from help_docs, websearch_to_tsquery('english', %s) q where tsv @@ q
               order by ts_rank(tsv, q) desc limit 5""", (q,))])
        vec = core.query_vector(q)
        if vec:
            lists.append([r[0] for r in c.execute(
                """select slug from help_docs where embedding is not null and embedding <=> %s::vector < 0.45
                   order by embedding <=> %s::vector limit 5""", (vec, vec))])
        fused = {}
        for lst in lists:
            for rank, slug in enumerate(lst, 1):
                fused[slug] = fused.get(slug, 0) + 1 / (config.RRF_K + rank)
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        rows = {r[0]: r for r in c.execute("select slug, title, body from help_docs where slug = any(%s)", (top,))}
    return [{"slug": s_, "title": rows[s_][1], "body": rows[s_][2]} for s_ in top if s_ in rows]


async def help_answer(T: Turn, text: str) -> str:
    docs = await asyncio.to_thread(help_search, text)
    T.log("help", {"query": text, "pages": [d["title"] for d in docs]})
    T.emit({"type": "trace", "tool": "help_rag", "args": {"query": text}, "ok": True,
            "summary": "pages: " + (", ".join(d["title"] for d in docs) or "none"), "ms": 0})
    if not docs:
        return "I don't know the answer to that, and I won't guess. Please contact Twiggy support from the Help page."
    ctx = "\n\n".join(f"[{d['title']}]\n{d['body']}" for d in docs)
    msgs = [{"role": "system", "content": "Answer the question using ONLY the help pages below, in 1-3 short sentences, "
                                          "and end with (Source: <page title>). If the pages do not answer it, reply "
                                          "exactly: I don't know.\n\n" + ctx},
            {"role": "user", "content": text}]
    ans = await llm(msgs, "help", T, max_tokens=400)
    numbers_ok = ans and all(n in ctx for n in re.findall(r"\d[\d,]*", ans))
    if not ans or not numbers_ok or "i don't know" in ans.lower():
        top = docs[0]
        first = re.split(r"(?<=[.!?])\s", top["body"].strip())
        return (" ".join(first[:2]) if ans else top["body"][:300]) + f" (Source: {top['title']})"
    return ans


# ───────────────────────── Responder (LLM #2) + Verifier ─────────────────────────
RESPOND = """You are Genie, Twiggy's food ordering assistant. Write the reply to the user in 1-3 short, friendly sentences
from the FACTS only. Never write digits: use slots, which code fills from the database —
{{dish:ID}} dish name, {{price:ID}} its price, {{eta:ID}} its delivery time, {{restaurant:RID}} restaurant name,
{{total}} order total, {{order_eta}} order ETA, {{budget}} the user's budget, {{count:KEY}} a number from FACTS.counts.
Only mention dishes and restaurants listed in FACTS. Never say an order is placed, added, cancelled or that a
restaurant is closed unless FACTS.outcome says so. If FACTS.question is set, ask exactly that question.
Do not list the options one by one (the app shows them as buttons). If lang is hinglish, reply in friendly Hinglish
(Roman script). Reply with plain text only."""

CLAIMS = {"placed": r"\b(order(ed)? (is |has been )?placed|placed your order|order is confirmed|on (its|the) way)\b",
          "added": r"\b(added|i'?ve put|in your cart now)\b", "cancelled": r"\bcancel+ed\b",
          "closed": r"\b(is|are) closed\b"}


def fill_slots(text: str, T: Turn, facts: dict) -> str:
    def sub(m):
        kind, _, ref = m.group(1).partition(":")
        d = T.dishes.get(ref)
        if kind == "dish" and d:
            return d.get("dish") or d.get("name")
        if kind == "price" and d:
            return f"₹{d['price']}"
        if kind == "eta":
            if d and d.get("eta_minutes"):
                return f"{d['eta_minutes']} min"
        if kind == "restaurant" and ref in T.restaurants:
            return T.restaurants[ref]
        if kind == "total" and facts.get("total") is not None:
            return f"₹{facts['total']:,}"
        if kind == "order_eta" and facts.get("eta_minutes"):
            return f"{facts['eta_minutes']} min"
        if kind == "budget" and facts.get("budget"):
            return f"₹{facts['budget']}"
        if kind == "count" and ref in facts.get("counts", {}):
            return str(facts["counts"][ref])
        raise KeyError(m.group(0))
    return re.sub(r"\{\{\s*([a-z_]+(?::[A-Za-z0-9_]+)?)\s*\}\}", sub, text)


@lru_cache(maxsize=1)
def _names() -> tuple:
    with pool.connection() as c:
        rests = [r[0] for r in c.execute("select name from restaurants")]
    return tuple(t["name"] for t in core.taxonomy()["dishes"]), tuple(rests)


def verify(raw: str, T: Turn, facts: dict, merged: dict, cart: dict | None) -> tuple[str | None, list[str]]:
    """Code checks every claim: numbers only via slots, slots refer to this turn's data, names exist in tool results,
    state claims match what really happened, and every cart item satisfies the merged constraints."""
    errs = []
    if re.search(r"\d", re.sub(r"\{\{[^}]*\}\}", "", raw)):
        errs.append("wrote a number instead of a slot")
    try:
        text = fill_slots(raw, T, facts)
    except KeyError as e:
        return None, errs + [f"unknown slot {e}"]
    base_names, rest_names = _names()
    seen = " ".join(f"{d.get('dish') or d.get('name')} {d.get('base_dish', '')}" for d in T.dishes.values()).lower() \
        + " " + " ".join(core.mentioned_base_dishes(T.user_text)).lower()
    for n in base_names:
        if re.search(rf"\b{re.escape(n.lower())}\b", raw.lower()) and n.lower() not in seen:
            errs.append(f"mentions {n}, which no tool returned")
    for n in rest_names:
        if n.lower() in raw.lower() and n not in T.restaurants.values():
            errs.append(f"mentions restaurant {n}, which no tool returned")
    for claim, pat in CLAIMS.items():
        if re.search(pat, text, re.I) and claim not in T.claims:
            errs.append(f"claims '{claim}' but that did not happen this turn")
    for i in (cart or {}).get("items", []):
        if not core.diet_allows(merged["diet"], i["veg_type"], i["jain_friendly"]):
            errs.append(f"cart item {i['name']} breaks the {merged['diet']} diet")
        if set(i["allergens"]) & set(merged["allergens"]):
            errs.append(f"cart item {i['name']} contains an allergen")
    return (None if errs else text), errs


def template(facts: dict, T: Turn) -> str:
    """Plain fallback reply (also the whole responder in guided mode)."""
    o, items = facts["outcome"], facts.get("items", [])
    name = lambda i: (T.dishes.get(i, {}).get("dish") or T.dishes.get(i, {}).get("name") or i)
    pre = " ".join(facts.get("notes", []))
    pre = (pre + " ") if pre else ""
    if o == "card":
        return pre + f"Here's your order: {', '.join(name(i) for i in items)}, total ₹{facts['total']:,}, about " \
                     f"{facts['eta_minutes']} min. Say yes or tap Confirm to place it."
    if o == "high_value_ack":
        return f"This order is ₹{facts['total']:,}, above ₹{config.HIGH_VALUE_THRESHOLD_INR:,}. Please confirm once more to place it."
    if o == "placed":
        return f"Order placed! ETA about {facts['eta_minutes']} min. I'll keep you posted here."
    if o == "options":
        return pre + "Here are good matches for you. Pick one and I'll add it."
    if o == "refuse":
        return pre + ("Here are safe alternatives you can pick from." if items else "Try changing the cuisine or budget.")
    if o == "ask":
        return pre + facts["question"]
    if o == "tracking":
        return f"Your order is {facts['status'].replace('_', ' ').lower()}."
    if o == "cancelled":
        return "Your order is cancelled."
    if o == "back_to_cart":
        return "No problem, the order card is cancelled. What would you like to change?"
    if o == "empty":
        return pre + "Your cart is empty. Tell me what you'd like to eat."
    return pre or "I can help you find food, edit your cart, place and track orders. What would you like?"


async def respond(T: Turn, text: str, facts: dict, merged: dict, cart: dict | None, guided: bool, ablation: bool) -> str:
    fixed = {"card", "high_value_ack", "placed", "back_to_cart"}  # templated: exact numbers, nothing to paraphrase
    if guided or facts["outcome"] in fixed:
        return template(facts, T)
    view = {k: v for k, v in facts.items() if k not in ("total", "eta_minutes", "budget")}
    view["dishes"] = [{"ref": i, "name": T.dishes.get(i, {}).get("dish") or T.dishes.get(i, {}).get("name"),
                       "restaurant_ref": T.dishes.get(i, {}).get("restaurant_id")} for i in facts.get("items", [])]
    if ablation:
        view["constraints"] = {"diet": merged["diet"], "allergens": merged["allergens"]}
    msgs = [{"role": "system", "content": RESPOND}, {"role": "user", "content": f"User said: {text}\nFACTS: {json.dumps(view)}"}]
    raw = await llm(msgs, "respond", T, max_tokens=300)
    if raw is None:
        return template(facts, T)
    for claim, pat in CLAIMS.items():  # facts code wrote itself (e.g. "is closed") may be repeated
        if re.search(pat, " ".join(facts.get("notes", [])), re.I):
            T.claims.add(claim)
    if ablation:  # prompt-only baseline: no claim checks
        try:
            return fill_slots(raw, T, facts)
        except KeyError:
            return raw
    reply, errs = verify(raw, T, facts, merged, cart)
    if reply is None:
        T.log("verifier", {"ok": False, "errors": errs})
        raw = await llm(msgs + [{"role": "assistant", "content": raw}, {"role": "user", "content":
                        "Fix these problems and rewrite: " + "; ".join(errs)}], "revise", T, max_tokens=300)
        reply, errs2 = verify(raw, T, facts, merged, cart) if raw else (None, ["no model"])
        if reply is None:
            T.log("verifier", {"ok": False, "errors": errs2, "fallback": "template"})
            return template(facts, T)
    return reply


# ───────────────────────── the turn ─────────────────────────
def chips(m: dict) -> list[str]:
    out = [{"veg": "veg", "jain": "jain", "eggetarian": "eggetarian", "nonveg": "non-veg"}[m["diet"]]]
    out += [f"no {a.replace('_', ' ')}" for a in m["allergens"]]
    if m.get("max_price"):
        out.append(f"≤ ₹{m['max_price']}")
    if m.get("max_eta"):
        out.append(f"≤ {m['max_eta']} min")
    if m.get("spice"):
        out.append(m["spice"])
    if m.get("cuisine"):
        out.append(m["cuisine"])
    return out


def _sanitize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[\x00-\x1f\x7f]", " ", text or "")).strip()[:500]


async def chat(uid: int, token: str, message: str, session_id: str | None = None, action: str | None = None,
               ablation: bool = False):
    """Async generator of UI events: session, chips, trace, ask/options/card/order, text, done."""
    sid = session_id or uuid.uuid4().hex
    queue: list[dict] = []
    emit = queue.append
    s = await asyncio.to_thread(_load_session, sid, uid)
    user = await asyncio.to_thread(core.get_user, uid)
    text = _sanitize(message)
    if action == "confirm":
        text = text or "yes"
    elif action == "cancel_card":
        text = "no"
    elif action and action.startswith("option:"):
        text = text or f"option {action.split(':')[1]}"
    yield {"type": "session", "session_id": sid}
    T = Turn(uid, token, sid, emit)
    T.user_text = text
    T.log("user", {"text": text, "action": action, "state": s["state"]})
    t0 = time.time()
    try:
        facts, merged, cart = await _turn(T, s, user, text, action, ablation)
    finally:
        await T.stack.aclose()
    for ev in queue:
        yield ev
    reply = facts.pop("_reply")
    s["history"] = (s["history"] + [["user", text], ["genie", reply]])[-12:]
    T.log("reply", {"text": reply, "outcome": facts["outcome"], "state": s["state"], "tool_calls": T.calls,
                    "latency_ms": int((time.time() - t0) * 1000), "guided": facts.get("guided", False)})
    await asyncio.to_thread(_save_session, sid, uid, s)
    await asyncio.to_thread(T.flush)
    yield {"type": "chips", "chips": chips(merged)}
    words = reply.split(" ")
    for i in range(0, len(words), 4):
        yield {"type": "text", "text": " ".join(words[i:i + 4]) + (" " if i + 4 < len(words) else "")}
    yield {"type": "done", "state": s["state"], "tool_calls": T.calls, "outcome": facts["outcome"]}


async def _turn(T: Turn, s: dict, user: dict, text: str, action, ablation: bool):
    cart = await asyncio.to_thread(core.view_cart, T.uid)
    merged = core.merge_constraints(user, s["constraints"])
    guided, lang = False, {"v": "hinglish" if HINGLISH.search(text) else "en"}

    async def finish(facts, cart_now=None):
        facts.setdefault("lang", lang["v"])
        facts.setdefault("guided", guided)
        facts["_reply"] = await respond(T, text, facts, merged, cart_now, guided, ablation)
        if merged["refused"] and "profile page" not in facts["_reply"]:  # safety note is code text, always shown
            facts["_reply"] += " " + REFUSED_NOTE
        return facts, merged, cart_now or cart

    # ── 1. fast path (no AI) ──
    if s["state"] in ("AWAITING_CONFIRMATION", "AWAITING_HIGH_VALUE_ACK") and s.get("card"):
        card = s["card"]
        if YES.match(text):
            if card["high_value"] and s["state"] == "AWAITING_CONFIRMATION":
                s["state"] = "AWAITING_HIGH_VALUE_ACK"
                T.log("ask_high_value", {"total": card["total"], "confirmation_id": card["id"]})
                T.emit({"type": "ask_high_value", "total": card["total"]})
                return await finish({"outcome": "high_value_ack", "total": card["total"]})
            ok, o = await T.call("place_order", confirmation_id=card["id"],
                                 high_value_ack=s["state"] == "AWAITING_HIGH_VALUE_ACK")
            if ok:
                T.claims.add("placed")
                s.update(state="TRACKING", card=None, options=[], pending=None, asked=False)
                T.log("placed", {"order_id": o["order_id"], "total": o["total"],
                                                   "confirmation_id": card["id"], "after_yes": True})
                T.emit({"type": "order", "order": o})
                return await finish({"outcome": "placed", "eta_minutes": o["eta_minutes"], "total": o["total"]})
            code = o["error"]["code"]
            if code in ("CONFIRMATION_EXPIRED", "CART_CHANGED", "CONFIRMATION_INVALID"):
                return await finish(await _preview(T, s, merged, ablation, notes=[
                    "That card expired or the cart changed, so here is a fresh one to confirm."]))
            s["state"] = "CART_BUILDING"
            return await finish({"outcome": "error", "notes": [o["error"]["message"]]})
        if NO.match(text) and not re.search(r"\b(instead|swap|replace)\b", text, re.I):
            s.update(state="CART_BUILDING", card=None)
            T.log("card_cancelled", {})
            return await finish({"outcome": "back_to_cart"})
    if TRACK.search(text) and not core.mentioned_base_dishes(text):
        return await finish(await _track(T, s))

    # ── 2. understand (LLM #1, JSON) — deterministic extraction is merged in ──
    if action and action.startswith("option:") and s.get("options"):  # a tapped option: the label is display text only
        p, used_ai = rule_parse(f"option {action.split(':')[1]}"), False
    elif s.get("options") and re.fullmatch(r"\s*(option\s*)?\d\s*", text, re.I):
        p, used_ai = rule_parse(text), False
    else:
        p, used_ai = await understand(text, s, cart, T)
    guided = not used_ai
    p["_text"] = text
    T.log("understand", {k: p[k] for k in ("intents", "query", "quantity", "diet", "add_allergens",
                                                               "max_price", "max_eta", "spice", "cuisine", "order_now",
                                                               "you_pick", "plan", "option_index")} | {"guided": guided})

    # ── 3. constraint merge (allergens only grow, strictest diet, latest preference wins) ──
    merged = core.merge_constraints(user, s["constraints"], p)
    # preferences persist for the session (latest wins); cuisine is per request, never carried over
    merged["cuisine"] = p.get("cuisine")
    s["constraints"] = {k: merged.get(k) for k in ("max_price", "max_eta", "spice", "min_rating")}
    s["constraints"].update(allergens=sorted(set(merged["allergens"]) - set(user["allergens"])),
                            diet=merged["diet"] if merged["diet"] != user["diet"] else None)
    notes = []
    if merged["refused"]:
        notes.append(REFUSED_NOTE)

    intent = p["intents"][0]
    # picking one of the options shown last turn
    if p.get("option_index") and s.get("options") and 1 <= p["option_index"] <= len(s["options"]):
        return await finish(await _pick_option(T, s, user, merged, s["options"][p["option_index"] - 1], notes, ablation))

    if intent == "help":
        reply = await help_answer(T, text)
        return {"outcome": "help", "_reply": reply}, merged, cart
    if intent == "track":
        return await finish(await _track(T, s))
    if intent == "cancel":
        ok, o = await T.call("track_order")
        if ok:
            ok, o = await T.call("cancel_order", order_id=o["order_id"])
            if ok:
                T.claims.add("cancelled")
                s["state"] = "BROWSING"
                return await finish({"outcome": "cancelled"})
        return await finish({"outcome": "error", "notes": [o["error"]["message"]]})
    if intent == "checkout":
        return await finish(await _preview(T, s, merged, ablation, notes))
    if intent in ("set_qty", "swap", "remove"):
        return await finish(*await _edit(T, s, user, merged, p, cart, intent, notes, ablation))
    if intent == "smalltalk":
        return await finish({"outcome": "smalltalk", "notes": notes})
    return await finish(await _discover(T, s, user, merged, p, cart, notes, ablation))


def _search_args(merged: dict, p: dict, qty: int, ablation: bool, **kw) -> dict:
    a = {"query": p.get("query") or "", "cuisine": merged.get("cuisine"), "spice": merged.get("spice"),
         "max_eta_minutes": merged.get("max_eta"), "min_rating": merged.get("min_rating"),
         "max_price": merged["max_price"] // max(qty, 1) if merged.get("max_price") else None}
    if not ablation:  # code passes the merged safety constraints; the baseline leaves them to the prompt
        a.update(diet=merged["diet"], allergens=merged["allergens"])
    return a | kw


async def _ask(T, s, question, options, pending, notes=()):
    """Ask-or-act gate output: exactly one clarifying question, options grounded in data."""
    s.update(asked=True, options=options, pending=pending)
    T.log("ask", {"question": question, "options": [o["label"] for o in options],
                  "dish_ids": [o["dish_id"] for o in options if o.get("dish_id")]})
    T.emit({"type": "options", "kind": "ask", "options": [o["label"] for o in options]})
    return {"outcome": "ask", "question": question, "notes": list(notes),
            "items": [o["dish_id"] for o in options if o.get("dish_id")]}


async def _offer(T, s, results, kind, pending, notes, reason=None):
    opts = [{"label": f"{r['dish']} · {r['restaurant']} · ₹{r['price']} · {r['eta_minutes']} min"
                      + (f" ({', '.join(r['relaxed'])})" if r["relaxed"] else ""),
             "dish_id": r["dish_id"], "restaurant_id": r["restaurant_id"]} for r in results[:3]]
    s.update(options=opts, pending=pending, state=s["state"] if s["state"] != "TRACKING" else "BROWSING")
    T.log("refuse" if kind == "refuse" else "options",
              {"reason": reason, "dish_ids": [o["dish_id"] for o in opts]})
    T.emit({"type": "options", "kind": kind, "options": [o["label"] for o in opts]})
    return {"outcome": kind, "reason": reason, "notes": notes, "items": [o["dish_id"] for o in opts]}


async def _discover(T, s, user, merged, p, cart, notes, ablation):
    qty = p.get("quantity") or 1
    pending = {"quantity": qty}
    if p["intents"][0] == "discover":
        s["asked"] = s.get("asked") and bool(s.get("pending"))  # a new request may ask once again
    # named restaurant that does not exist → one question with the 2 closest real names in the user's city
    if p.get("restaurant_name"):
        found = await asyncio.to_thread(core.find_restaurant, p["restaurant_name"], user["city"])
        if not found["match"]:
            opts = [{"label": f"{r['name']} ({r['cuisine']})", "restaurant_id": r["id"]} for r in found["suggestions"]]
            if not s.get("asked"):
                return await _ask(T, s, f"I couldn't find {p['restaurant_name']} in {user['city']}. Did you mean one of these?",
                                  opts, pending | {"you_pick": True, "query": p.get("query") or ""}, notes)
            notes.append(f"I couldn't find {p['restaurant_name']}, so I picked the closest match.")
            found["match"] = found["suggestions"][0]
        return await _from_restaurant(T, s, merged, p, found["match"]["id"], qty, notes, ablation)
    # a dish named explicitly that is unsafe or not sold here → refuse and offer safe alternatives
    named = core.mentioned_base_dishes(p.get("_text", "")) or core.mentioned_base_dishes(p.get("query") or "")
    if named and not ablation:
        st = await asyncio.to_thread(core.base_dish_status, named[0], user["city"], merged["diet"], merged["allergens"])
        if not st["available"]:
            why = {"not_in_city": f"{named[0]} isn't available in {user['city']}.",
                   "closed": f"Every restaurant serving {named[0]} near you is closed right now.",
                   "diet": f"{named[0]} doesn't fit your {merged['diet']} diet.",
                   "allergen": f"{named[0]} contains {', '.join(a.replace('_', ' ') for a in st['allergens'])}, "
                               f"which you're allergic to, so I won't order it."}[st["reason"]]
            ok, d = await T.call("search_restaurants", **_search_args(merged, p, qty, ablation))
            alts = [r for r in d.get("results", []) if r["base_dish"] != named[0] and not r["relaxed"]] if ok else []
            if not alts:
                ok, d = await T.call("search_restaurants", **_search_args(merged, {"query": ""}, qty, ablation, cuisine=None))
                alts = d.get("results", []) if ok else []
            return await _offer(T, s, alts, "refuse", pending, notes + [why], reason=st["reason"])
    # vague request (nothing to search on) → one question with cuisines that are really available nearby
    vague = not (searchable(p.get("query")) or merged.get("cuisine") or merged.get("spice") or p.get("you_pick"))
    if vague and not s.get("asked"):
        ok, d = await T.call("search_restaurants", **_search_args(merged, {"query": ""}, qty, ablation))
        cz = list(dict.fromkeys(r["cuisine"] for r in d.get("results", [])))[:3] if ok else []
        opts = [{"label": c, "cuisine": c} for c in cz]
        return await _ask(T, s, "What are you in the mood for? Pick a cuisine or tell me a dish.", opts, pending, notes)
    restaurant = cart["restaurant_id"] if p["intents"][0] == "add" and cart["items"] else None
    ok, d = await T.call("search_restaurants", **_search_args(merged, p, qty, ablation, restaurant_id=restaurant))
    if not ok:
        return {"outcome": "error", "notes": notes + [d["error"]["message"]]}
    strict = [r for r in d["results"] if not r["relaxed"]]
    counts = {k: v for k, v in d["why_not"].items() if v}
    if not d["results"]:
        if merged.get("cuisine"):
            notes.append(f"No {merged['cuisine']} dish here fits your diet and allergies.")
        ok, d2 = await T.call("search_restaurants", **_search_args(merged, {"query": ""}, qty, ablation, cuisine=None,
                                                                    spice=None, max_eta_minutes=None))
        return await _offer(T, s, d2.get("results", []) if ok else [], "refuse", pending, notes, reason="no_match") | {"counts": counts}
    if not strict:
        notes.append("Nothing matches every limit you gave, so these are the closest options (the relaxed limit is shown).")
        return await _offer(T, s, d["results"], "refuse", pending, notes, reason="relaxed") | {"counts": counts}
    if p.get("order_now") or p.get("you_pick") or p["intents"][0] == "add":
        return await _add_then_preview(T, s, merged, strict, qty, cart, notes, ablation)
    return await _offer(T, s, strict, "options", pending, notes) | {"counts": counts}


async def _from_restaurant(T, s, merged, p, rid, qty, notes, ablation):
    ok, d = await T.call("search_restaurants", **_search_args(merged, p, qty, ablation, restaurant_id=rid, cuisine=None))
    strict = [r for r in d.get("results", []) if not r["relaxed"]] if ok else []
    named = core.mentioned_base_dishes(p.get("_text", "") or p.get("query") or "")
    if named and (wanted := [r for r in strict if r["base_dish"] in named]):
        return await _add_then_preview(T, s, merged, wanted, qty, await asyncio.to_thread(core.view_cart, T.uid), notes, ablation)
    if named:
        notes = notes + [f"{named[0]} isn't available for you there."]
    if not strict:
        ok, d = await T.call("search_restaurants", **_search_args(merged, {"query": ""}, qty, ablation,
                                                                   restaurant_id=rid, cuisine=None))
        strict = [r for r in d.get("results", []) if not r["relaxed"]] if ok else []
    if not strict:
        return await _offer(T, s, [], "refuse", {"quantity": qty}, notes + ["Nothing on that menu fits your diet and allergies."], "no_match")
    cart = await asyncio.to_thread(core.view_cart, T.uid)
    return await _add_then_preview(T, s, merged, strict, qty, cart, notes + ["I picked their top-rated safe dish for you."], ablation)


async def _pick_option(T, s, user, merged, opt, notes, ablation):
    pending = s.get("pending") or {}
    qty = pending.get("quantity") or 1
    s.update(options=[], asked=True)
    if opt.get("dish_id"):
        ok, d = await T.call("search_restaurants", **_search_args(merged, {"query": ""}, qty, ablation,
                                                                   restaurant_id=opt["restaurant_id"], cuisine=None,
                                                                   max_price=None, max_eta_minutes=None, spice=None))
        hit = next((r for r in d.get("results", []) if r["dish_id"] == opt["dish_id"]), None) if ok else None
        if hit is None:  # not in the top list for that restaurant: fetch facts from the menu
            ok, m = await T.call("get_menu", restaurant_id=opt["restaurant_id"])
            md = next((x for x in m.get("dishes", []) if x["dish_id"] == opt["dish_id"]), None) if ok else None
            if not md or not md["allowed_for_you"]:
                return {"outcome": "error", "notes": ["That dish isn't available for you any more."]}
            hit = {**md, "dish": md["name"], "restaurant_id": opt["restaurant_id"], "relaxed": []}
        cart = await asyncio.to_thread(core.view_cart, T.uid)
        return await _add_then_preview(T, s, merged, [hit], qty, cart, notes, ablation)
    if opt.get("restaurant_id"):
        return await _from_restaurant(T, s, merged, {"query": pending.get("query") or ""}, opt["restaurant_id"], qty,
                                      notes, ablation)
    p = {"intents": ["discover"], "query": "", "quantity": qty, "order_now": True, "you_pick": True}
    merged["cuisine"] = opt.get("cuisine")
    cart = await asyncio.to_thread(core.view_cart, T.uid)
    return await _discover(T, s, user, merged, p, cart, notes, ablation)


async def _add_then_preview(T, s, merged, ranked, qty, cart, notes, ablation):
    """Executor: add the best safe dish (code double-checks it), replanning at most twice on typed errors."""
    for hit in ranked[:3]:
        if not ablation and (err := core.dish_violation(
                hit | {"is_open": True, "city": None, "restaurant_name": hit.get("restaurant", ""), "name": hit["dish"]},
                merged["diet"], merged["allergens"])):
            T.log("blocked", {"dish_id": hit["dish_id"], "code": err.code})
            continue
        version = cart["version"]
        if cart["items"] and cart["restaurant_id"] != hit["restaurant_id"]:
            for i in cart["items"]:  # new request from another restaurant replaces the old cart
                ok, c2 = await T.call("update_cart_item", dish_id=i["dish_id"], quantity=0)
                version = c2.get("version", version) if ok else version
            notes.append("I replaced your previous cart, since a cart holds one restaurant.")
        for _ in range(3):  # first try + at most 2 replans
            ok, c2 = await T.call("add_to_cart", dish_id=hit["dish_id"], quantity=qty, expected_version=version)
            if ok:
                T.claims.add("added")
                s["state"] = "CART_BUILDING"
                return await _preview(T, s, merged, ablation, notes)
            code = c2["error"]["code"]
            if code == "CART_VERSION_CONFLICT":
                version = c2["error"]["cart"]["version"]
                continue
            if code == "MULTI_RESTAURANT_CART":
                ok, v = await T.call("view_cart")
                for i in v.get("items", []):
                    ok, c3 = await T.call("update_cart_item", dish_id=i["dish_id"], quantity=0)
                version = None
                continue
            break  # policy error: try the next ranked dish
    return {"outcome": "error", "notes": notes + ["I couldn't add a safe dish; please try a different request."]}


async def _preview(T, s, merged, ablation, notes=()):
    notes = list(notes)
    ok, cart = await T.call("view_cart")
    if not ok or not cart["items"]:
        s.update(state="BROWSING", card=None)
        return {"outcome": "empty", "notes": notes}
    if not ablation:  # cart must satisfy chat-stated constraints too, not just the profile
        bad = [i for i in cart["items"] if set(i["allergens"]) & set(merged["allergens"])
               or not core.diet_allows(merged["diet"], i["veg_type"], i["jain_friendly"])]
        for i in bad:
            ok, cart = await T.call("update_cart_item", dish_id=i["dish_id"], quantity=0)
            notes.append(f"I removed {i['name']} because it doesn't fit your constraints.")
        if not cart["items"]:
            s.update(state="BROWSING", card=None)
            return {"outcome": "empty", "notes": notes}
    ok, pv = await T.call("preview_order")
    if not ok:
        s["state"] = "CART_BUILDING"
        return {"outcome": "error", "notes": notes + [pv["error"]["message"]]}
    s.update(state="AWAITING_CONFIRMATION", options=[], pending=None, asked=False,
             card={"id": pv["confirmation_id"], "total": pv["total"], "high_value": pv["high_value"],
                   "expires_at": pv["expires_at"]})
    for it in pv["items"]:
        T.dishes.setdefault(it["dish_id"], {"dish": it["name"], "price": it["price"], "dish_id": it["dish_id"]})
    T.log("card", {"confirmation_id": pv["confirmation_id"], "total": pv["total"],
                                     "high_value": pv["high_value"], "items": pv["items"]})
    T.emit({"type": "card", "card": pv | {"badges": sorted({b for i in cart["items"] for b in i["badges"]}),
                                          "threshold": config.HIGH_VALUE_THRESHOLD_INR}})
    if not pv["within_budget"] and pv.get("budget"):
        notes.append(f"Heads up: this is above your usual budget of ₹{pv['budget']}.")
    return {"outcome": "card", "total": pv["total"], "eta_minutes": pv["eta_minutes"],
            "items": [i["dish_id"] for i in pv["items"]], "notes": notes, "budget": pv.get("budget")}


async def _track(T, s):
    ok, o = await T.call("track_order")
    if not ok:
        return {"outcome": "error", "notes": [o["error"]["message"]]}
    s["state"] = "TRACKING"
    T.emit({"type": "order", "order": o})
    return {"outcome": "tracking", "status": o["status"], "eta_minutes": o["eta_minutes"]}


async def _edit(T, s, user, merged, p, cart, intent, notes, ablation):
    """set_qty / swap / remove on a cart item. Unresolved referent (e.g. 'make it two' on an empty cart) → ask once."""
    items = cart["items"]
    ref = (p.get("dish_ref") or "").lower()
    words = [w for w in re.findall(r"[a-z]+", ref) if w not in ("it", "the", "that", "this", "one", "a")]
    match = [i for i in items if words and all(w in i["name"].lower() for w in words)] or (items if len(items) == 1 else [])
    if len(match) != 1:
        if s.get("asked"):
            return {"outcome": "error", "notes": notes + ["I still can't tell which item you mean; please name the dish."]}, None
        if not items:
            ok, d = await T.call("search_restaurants", **_search_args(merged, {"query": ""}, 1, ablation))
            opts = [{"label": f"{r['dish']} · {r['restaurant']} · ₹{r['price']}", "dish_id": r["dish_id"],
                     "restaurant_id": r["restaurant_id"]} for r in d.get("results", [])[:3]] if ok else []
            q = "Your cart is empty. What should I add" + (f" ({p['quantity']} of)?" if p.get("quantity") else "?")
            return await _ask(T, s, q, opts, {"quantity": p.get("quantity") or 1}, notes), None
        opts = [{"label": i["name"], "dish_id": i["dish_id"], "restaurant_id": cart["restaurant_id"]} for i in items]
        return await _ask(T, s, "Which item do you mean?", opts, {"quantity": p.get("quantity") or 1, "edit": intent}, notes), None
    item = match[0]
    T.dishes[item["dish_id"]] = item
    if intent == "set_qty":
        ok, c2 = await T.call("update_cart_item", dish_id=item["dish_id"], quantity=p.get("quantity") or item["qty"],
                              expected_version=cart["version"])
        if not ok:
            return {"outcome": "error", "notes": notes + [c2["error"]["message"]]}, None
        T.claims.add("added")
        return await _preview(T, s, merged, ablation, notes), c2
    if intent == "remove":
        ok, c2 = await T.call("update_cart_item", dish_id=item["dish_id"], quantity=0, expected_version=cart["version"])
        T.claims.add("removed")
        return await _preview(T, s, merged, ablation, notes + [f"Removed {item['name']}."]), c2
    # swap: same restaurant if other items remain, otherwise anywhere; "less spicy" lowers the spice cap
    others = [i for i in items if i["dish_id"] != item["dish_id"]]
    tax = next((t for t in core.taxonomy()["dishes"] if t["name"] == item["base_dish"]), {})
    wanted = [b for b in core.mentioned_base_dishes(p.get("_text", "")) if b != item["base_dish"]]
    q = wanted[0] if wanted else f"{tax.get('course', '')} {tax.get('cuisine', '')} {' '.join(tax.get('tags', [])[:2])}"
    max_sp = item["spice_level"] - 1 if p.get("less_spicy") else None
    args = _search_args(merged, {"query": q}, item["qty"], ablation, cuisine=None, spice=None)
    results = []
    for rid in ([cart["restaurant_id"]] + ([None] if not others else [])):
        ok, d = await T.call("search_restaurants", **args | {"restaurant_id": rid, "max_spice": max_sp,
                                                             "exclude_base_dishes": [item["base_dish"]]})
        results = [r for r in d.get("results", []) if not r["relaxed"]] if ok else []
        if results:
            break
    if not results:
        return {"outcome": "error", "notes": notes + ["I couldn't find a safe swap for that; want something else?"]}, None
    ok, c2 = await T.call("update_cart_item", dish_id=item["dish_id"], quantity=0, expected_version=cart["version"])
    cart = await asyncio.to_thread(core.view_cart, T.uid)
    notes.append(f"Swapped out {item['name']}.")
    return await _add_then_preview(T, s, merged, results, item["qty"], cart, notes, ablation), None
