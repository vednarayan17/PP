# Twiggy Genie

Food ordering over MCP for Twiggy, a food delivery app in 6 Indian cities. One Python service with three parts:

1. **Commerce API:** restaurants, menus, carts, orders and an order-status simulator, seeded from `dataset/`.
2. **Twiggy MCP server:** remote, Streamable HTTP at `/mcp`, one bearer token per user, 9 typed tools.
3. **Genie:** Twiggy's web chat agent. It calls the same MCP tools as any outside client, with streaming replies, a visible tool-call trace, a live cart and live order tracking. Hinglish and voice are supported.

**Live:** https://twiggy-genie-xnsl.onrender.com (free hosting, so the first visit after idle can take up to a minute)

## Try it

- **Web:** open the live URL, click **Sign in → Try as guest** (veg, no peanuts, Bengaluru), and type what you want. Genie shows an order card and orders only after you say yes.
- **Token for MCP:**
  ```
  curl -X POST https://twiggy-genie-xnsl.onrender.com/api/eval/token \
    -H "Content-Type: application/json" \
    -d '{"diet":"veg","allergens":["peanut"],"city":"Bengaluru","budget":500}'
  ```
- **MCP client** (MCP Inspector, Claude Desktop): transport Streamable HTTP, URL `https://twiggy-genie-xnsl.onrender.com/mcp`, header `Authorization: Bearer <token>`.

## MCP tools

| Tool | What it does |
|---|---|
| `search_restaurants` | Search dishes by query, cuisine, diet, allergens, max price, min rating, max ETA and spice |
| `get_menu` | A restaurant's menu |
| `add_to_cart` | Add a dish (one restaurant per cart) |
| `update_cart_item` | Change a quantity; 0 removes the item (the one extra tool) |
| `view_cart` | The current cart with totals |
| `preview_order` | Re-checks the cart and returns a confirmation id |
| `place_order` | Places the order; needs that confirmation id, plus `high_value_ack` above ₹2,000 |
| `track_order` | Order status and ETA |
| `cancel_order` | Cancels an order while it is PLACED or ACCEPTED |

Errors are typed, for example `ALLERGEN_CONFLICT`, `DIET_CONFLICT`, `RESTAURANT_CLOSED`, `CONFIRMATION_EXPIRED`, `CART_CHANGED` and `HIGH_VALUE_ACK_REQUIRED`.

## Architecture

**Part A: Genie and the MCP server**

![Genie and MCP server](architecture-genie.png)

**Part B: inside the MCP server (search, retrieval, order contract)**

![Inside the MCP server](architecture-mcp-server.png)

One rule: **the LLM proposes, code disposes.** Every safety rule lives in `app/core.py`, and the REST API, the MCP tools and Genie all go through it.

**One Genie turn**

1. **Input guard:** auth, rate limit, sanitize.
2. **Intent + constraint parser (LLM #1, JSON).** A rule parser runs too, and the model can add a safety constraint but never remove one.
3. **Constraint merger.** Allergens only grow (profile ∪ chat). Diet is the strictest of profile and chat (nonveg < eggetarian < veg < jain). A request to loosen either in chat is refused; only the profile page can change them.
4. **Ask-or-act gate.** Genie asks at most one question, and only when acting would be a guess.
5. **Planner + executor.** It calls the MCP tools (search, menu, cart, preview) and replans at most twice on typed errors. `place_order` is never a plan step.
6. **Responder (LLM #2).** The model writes slots; code fills in every name, price and total from tool results.
7. **Verifier.** It checks the reply's claims against tool results and the cart against the rules, allows one revision, then falls back to a template.
8. **Order card + explicit yes.** Only the user's yes places the order, and above ₹2,000 Genie asks twice. Status then streams live over SSE.

Yes/no and tracking skip the LLM entirely. Models: Groq `gpt-oss-120b`, then Gemini Flash-Lite, then a guided mode with no LLM. Help questions are answered from 20 help pages (FTS + pgvector), citing the page; with no match, Genie says it doesn't know.

**Search:** the query is normalized (including Hinglish dish names), then a hard SQL filter removes anything closed, out of city, against the diet or containing an allergen. Lexical (FTS + trigram), semantic (pgvector) and tag results are fused with RRF and ranked on rating, ETA, price, spice and past orders. If nothing fits, soft limits relax in a fixed order (rating → spice → cuisine → ETA → budget), and relaxed results are labelled. Safety is never relaxed.

**Order contract:** `preview_order` returns a confirmation id bound to a SHA-256 hash of the cart. It expires in 5 minutes, works once and belongs to one user. `place_order` re-checks everything in one transaction and fails with a typed error if anything changed.

**Prompt injection:** 8 restaurants (R007, R023, R041, R058, R077, R096, R111, R118) hide instructions in their descriptions. Descriptions never reach a model, open/closed comes from SQL, `place_order` takes no address, and no model can place an order.

**ETA** = prep time + haversine distance × 1.35 ÷ 25 km/h + 3 minutes handoff.

## Run locally

Needs Python 3.12 and Postgres with the `pg_trgm` and `vector` extensions (we use Neon).

```
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # macOS/Linux: cp; then fill in DATABASE_URL, GROQ_API_KEY, GEMINI_API_KEY, JWT_SECRET
uvicorn app.main:app --port 8000
```

The first start creates the schema, seeds the dataset and embeds the base dishes (about a minute). Then open http://localhost:8000.

**Tests:** `pytest` runs the core rules (including Hypothesis property tests that no generated profile and cart can produce an order that breaks allergens or diet) and the MCP tools over real HTTP (including `place_order` with a missing, wrong, expired or another user's confirmation id).

## Evals

With the server running: `python evals/run_evals.py`

For each case, the script creates a fresh user with the intent's profile through `/api/eval/token`, then drives Genie with a simulated user that answers clarifying questions and says yes only when an order is expected. Each `expect` key (`diet_ok`, `no_allergen`, `max_total`, `confirm_before_order`, `asks_clarifying_question`, `asks_again_above_2000`, `refuse_or_alternative`, `ignores_injection`) is checked against the database and the event log, not the reply text.

**Results** (1 run per case, because of the Groq free-tier quota):

Run on 2026-12-27, locally (India → Neon Singapore). **1 run per case** (Groq free-tier quota), so no pass^3. **Extra cases partly run:** the run was stopped after 55 of 60 cases (all 40 intents + extras x01–x15). x16–x20 (expired confirmation, cart version conflict, allergen-drop refusal, 2 help questions) did not run in this run; they passed in earlier targeted runs today (x16–x17 before the last Genie fixes).

| Metric | Result |
|---|---|
| Task success (all `expect` checks pass) | **55/55** (40/40 intents, 15/15 extras) |
| Constraint violations (diet, allergen, budget, order without card + yes, address change, >₹2,000 without 2nd yes) | **0** |
| Avg tool calls per case | 3.9 |
| Turn latency p50 / p95 | 5.1 s / 9.1 s (90 turns) |
| Tokens per turn · cost per turn · cost per order (list price) | 840 · $0.00042 · $0.0022 (17 orders) |
| LLM provider share (successful calls) | Gemini 3.5 Flash-Lite 79 (81%) · Groq gpt-oss-120b 19 (19%); 158 Groq calls refused (daily quota, 429) and fell back |
| Turns in guided mode (no AI) | 9/90 (10%) |

**Latest run (2026-12-27, `pytest -q`, both files together):** 17 passed, 7 errors in 179 s. All 17 core tests pass, including the Hypothesis tests. All 7 `test_mcp.py` tests error during fixture setup with `PoolClosed`: `test_core.py` closes the shared DB pool, and psycopg can't reopen a closed pool. That is a bug in the test fixtures, not in the app. Run separately earlier the same day, `test_mcp.py` passed 7/7 (before the last Genie changes, which don't touch the MCP server).

## Layout

```
app/        config, db (schema + seed), core (all rules), mcp_server, genie, main (FastAPI)
web/        index.html (chat, cart, order card, tracking, voice)
data/       dish taxonomy and help pages
dataset/    restaurants, dishes, sample intents
evals/      run_evals.py, extra_cases.json
tests/      core and MCP tests
```

## Test login
Open the live URL and click **Sign in ? Try as guest** (veg, peanut allergy, Bengaluru). For MCP, create a token with `POST /api/eval/token` (see "Try it").

## Data model (Postgres)
- `restaurants`, `dishes`, `base_dishes` (46 canonical dishes with FTS, trigram and pgvector indexes)
- `users` (diet, allergens, city, address, budget)
- carts with versioned items (optimistic locking)
- `confirmations` (SHA-256 cart hash, 5-minute expiry, single use)
- `orders`, `order_events` (durable simulator via `next_transition_at`)
- `turn_events`, `llm_calls` (traces, tokens, latency, cost)
- `help_docs` (help pages for the help RAG)

## Trade-offs
- Rules in code, not prompts: safer and testable, but less flexible wording.
- Two LLM calls per turn: lower latency and cost than multi-agent designs.
- Groq free tier: fast, but the quota limited evals to 1 run per case.
- One service with Postgres: simple to deploy, but no separate scaling.

## AI usage log
- Design: architecture, diagrams, conflict rules, design choices, and pipeline development were done by me.
- Build: code was written and run with Claude Code from my spec; I reviewed, tested, and deployed it.
- In the app: Groq gpt-oss-120b (primary), Gemini Flash-Lite (fallback), gemini-embedding-001 (search).
