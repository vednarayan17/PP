# Twiggy Genie

A food-ordering assistant for Indian cities. You chat with **Genie** in English or Hinglish, and it finds dishes that fit your diet, allergies, budget and time. It shows an order card with a countdown, and it orders only after you say yes. **The same 9 tools** Genie uses are exposed over **MCP** (Streamable HTTP, per-user bearer token), so Claude Desktop or any MCP client can order through them under the same rules.

- **Live URL:** `https://<your-service>.onrender.com` (placeholder until deployed; see [Deploy on Render](#deploy-on-render))
- **Design:** [ARCHITECTURE.md](ARCHITECTURE.md) · Spec: [SPEC.md](SPEC.md) · Diagrams: [docs/](docs/)

![Master architecture](docs/01%20Master%20architecture.png)

## What's inside

| Path | What it is |
|---|---|
| `app/core.py` | Every rule: constraint merge, policy (diet, allergens, city, open), search pipeline (FTS + trigram + pgvector + tags, fused with RRF, relaxation, why-not), ETA, versioned cart, order contract, durable simulator, memory |
| `app/mcp_server.py` | MCP server at `/mcp`: 9 typed tools, annotations, typed errors with hints, bearer auth, Origin check |
| `app/genie.py` | Genie's turn pipeline: fast path → LLM #1 (JSON) → merge → ask-or-act → planner/executor over MCP → LLM #2 with slots → verifier. Also help RAG |
| `app/main.py` | FastAPI: auth (signup, login, profile, `/api/eval/token`), REST for the UI, Genie SSE chat, live events SSE, `/healthz` |
| `app/db.py` | Schema, seeding (dataset, taxonomy, injection flags, embeddings, help pages) |
| `web/index.html` | Single-page UI: streaming chat, chips, options, live cart, order card with countdown, order tracking, trace, voice |
| `data/` | Dish taxonomy and Hinglish lexicon (a draft to review), and 20 help pages |
| `evals/` | `run_evals.py` (simulated user, code checks) and `extra_cases.json` |

## Run locally

Needs Python 3.12+ and a Postgres with `pg_trgm` and `pgvector`: Neon works, as does the `docker compose` database.

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                               # then fill in DATABASE_URL, GROQ_API_KEY, GEMINI_API_KEY, JWT_SECRET
uvicorn app.main:app --port 8000                   # creates the schema and seeds on first start (~1 min)
# open http://localhost:8000
```

Or with Docker (app + Postgres 16 with pgvector; keys still come from `.env`):

```bash
docker compose up --build
```

`python -m app.db` prints the seed check (120 restaurants, 3,000 dishes, 46 base dishes, 8 flagged injections, 9 closed). `python -m app.db --reset` drops and reseeds.

**Placing an order in the UI:**
1. Click **Sign in → Try as guest** (a veg, no-peanut Bengaluru profile) or sign up.
2. Type `order something spicy under 300, no peanuts, I am vegetarian`.
3. When the dashed order card appears, check it and click **Confirm** before the countdown ends.
4. The status card then moves through Placed → Accepted → Preparing → On the way → Delivered.

## Get a test token

```bash
curl -s -X POST http://localhost:8000/api/eval/token \
  -H 'Content-Type: application/json' \
  -d '{"diet":"veg","allergens":["peanut"],"city":"Bengaluru","budget":400}'
# → {"token":"tw_..."}
```

Each call creates a fresh user with that profile. Signed-in users can also click **Developer token** in the UI, which gives a token and a ready-made MCP client config.

## Connect an MCP client

The endpoint is `POST /mcp` (Streamable HTTP, stateless, JSON responses). Every request needs `Authorization: Bearer <token>`. Browser requests with a foreign `Origin` are rejected with 403 (DNS-rebinding defence); set `ALLOWED_ORIGINS` for your deployment.

**MCP Inspector:** run `npx @modelcontextprotocol/inspector`, then choose transport *Streamable HTTP*, URL `http://localhost:8000/mcp`, and add the header `Authorization: Bearer tw_...`.

**Claude Desktop** (`claude_desktop_config.json`, via the `mcp-remote` bridge):

```json
{
  "mcpServers": {
    "twiggy": {
      "command": "npx",
      "args": ["-y", "mcp-remote", "https://<your-service>.onrender.com/mcp",
               "--header", "Authorization: Bearer ${TWIGGY_TOKEN}"],
      "env": { "TWIGGY_TOKEN": "tw_..." }
    }
  }
}
```

## Tools

| Tool | Hint | What it does |
|---|---|---|
| `search_restaurants` | read-only | Ranked safe dishes (max 8, at most 2 per restaurant), with why-not counts and any relaxations applied. Filters only tighten the user's profile |
| `get_menu` | read-only | A restaurant's menu with `allowed_for_you` / `blocked_reason` per dish. Raw descriptions are never returned |
| `add_to_cart` | write | Adds a dish after code checks diet, allergens, city, open status, single restaurant, qty ≤ 25 and `expected_version` |
| `update_cart_item` | write | Sets a quantity (0 removes it), with the same checks and versioning |
| `view_cart` | read-only | Cart with version, total, ETA, badges and budget fit |
| `preview_order` | write | Re-checks the cart and returns a **confirmation id** (5-min TTL, single use, bound to a SHA-256 hash of the cart) |
| `place_order` | destructive | Needs that id. It fails if the id is missing, wrong, expired, already used by someone else, or if the cart changed. Above ₹2,000 it also needs `high_value_ack=true` (a second yes) |
| `track_order` | read-only | Status and timeline (latest order if no id) |
| `cancel_order` | destructive | Allowed only while PLACED or ACCEPTED |

Errors are typed, for example `{"error":{"code":"ALLERGEN_CONFLICT","message":"…","hint":"…"}}`. The codes are `ALLERGEN_CONFLICT`, `DIET_CONFLICT`, `RESTAURANT_CLOSED`, `OUT_OF_CITY`, `MULTI_RESTAURANT_CART`, `CART_VERSION_CONFLICT`, `CONFIRMATION_INVALID`, `CONFIRMATION_EXPIRED`, `CART_CHANGED`, `HIGH_VALUE_ACK_REQUIRED`, `CANCEL_NOT_ALLOWED`, `QUANTITY_LIMIT`, `NOT_FOUND`, `INVALID_INPUT` and `UNAUTHORIZED`.

## Tests

```bash
pytest -q                                   # starts its own server on a spare port
TWIGGY_URL=http://127.0.0.1:8000 pytest -q  # or against a running server
```

- `tests/test_core.py` covers merge properties (Hypothesis), the ETA formula, injection detection, Hinglish normalisation, and property tests that search results and orders never break diet or allergens. It also covers the contract: single use, bound to the cart, idempotent, the ₹2,000 boundary, expiry, version conflicts and cancel rules. Plus the parser and verifier.
- `tests/test_mcp.py` runs over real HTTP: 401 without a token, 403 on a foreign Origin, the full flow through all 9 tools, and `place_order` failing with no id, a wrong id, an expired id, a changed cart and another user's id. It also checks the typed policy errors.

## Evals

`python evals/run_evals.py [--runs 3] [--ablation] [--write-readme]` runs all 40 intents in `dataset/intents.json` plus 20 cases in `evals/extra_cases.json`. The extra cases cover multi-turn edits, all 8 injected restaurants, Hinglish, the high-value boundary, an expired confirmation, a cart version conflict, refusing to drop an allergen, and help questions.

For each case:
- A fresh user with the case's profile is driven through Genie's HTTP API by a simulated user. It picks option 1 when asked (unless the case expects a question), and says yes only when an order is expected.
- Every `expect` key becomes a code check on the database state and the turn event log, never on the reply wording.
- On every case, the runner also counts as a violation any cart or order item that breaks the user's diet or allergens (including ones stated in chat), any order without a card plus an explicit yes, any changed address, and any order above ₹2,000 without a second yes.

<!-- EVAL:START -->
(results are written here by `run_evals.py --write-readme`)
<!-- EVAL:END -->

How to read it:
- **One run per case, not pass^3.** The Groq key used here allows about 100 requests per day per model, and three runs of 60 multi-turn cases need about 1,000 LLM calls. When Groq is out, Genie falls back to Gemini 3.5 Flash-Lite, and then to guided mode (rule-based parsing and templated replies). The safety rules don't depend on the LLM, so they hold in guided mode too. The table shows the provider mix and the guided-mode share. With a paid key, run `--runs 3` for pass^3.
- **Latency** was measured from India against Neon in Singapore. Each turn makes 10–30 short database round trips at about 0.2 s each, which dominates the turn time. On Render in Singapore, next to the database, expect it to drop sharply.
- **Cost** uses list prices, USD per 1M tokens (input/output), as of December 2026:
  - Groq `openai/gpt-oss-120b`: $0.15 / $0.60 ([Groq](https://groq.com/blog/day-zero-support-for-openai-open-models), [Morph](https://www.morphllm.com/groq-pricing)). One report says this rose to $0.33 / $0.71 from 1 Dec 2026 ([PricingSaaS](https://pricingsaas.com/news/article/groq-raised-gpt-oss-120b-and-20b-token-prices)); check before relying on it.
  - Gemini `gemini-3.5-flash-lite`: $0.30 / $2.50 ([Vercel AI Gateway](https://vercel.com/ai-gateway/models/gemini-3.5-flash-lite)).
  - Free tiers actually bill $0. Prices are set in `app/config.py`.
- **High-value boundary.** Real menu prices can't make exactly ₹1,999 or ₹2,001, so the boundary cases order the closest reachable totals on each side, through "make it N". The exact ₹2,000 boundary (`total > 2000`) is unit-tested in `tests/test_core.py`.
- `--ablation` turns off Genie's own guardrails: it stops passing chat-stated constraints to tools, skips its dish double-check, and skips the verifier. The server still enforces the profile, so the only remaining gap is constraints the user states in chat. The server must run with `ALLOW_ABLATION=1`.

## Deploy on Render

1. Push this repo to GitHub. In Render, go to **New → Blueprint** and pick the repo. `render.yaml` creates a Docker web service in **Singapore** with health check `/healthz`.
2. Create a Neon project in **AWS ap-southeast-1 (Singapore)** and copy its pooled connection string (`…?sslmode=require`). The app runs `create extension pg_trgm, vector` itself.
3. Fill in the env vars Render asks for:
   - `DATABASE_URL`: the Neon string.
   - `GROQ_API_KEY`, `GEMINI_API_KEY`.
   - `ALLOWED_ORIGINS`: your Render URL, for example `https://twiggy-genie.onrender.com`.
   - `JWT_SECRET` is generated automatically.
   - The rest have defaults in `render.yaml`: `GROQ_MODEL`, `GEMINI_MODEL`, `EMBED_MODEL`, `CONFIRMATION_TTL_SECONDS=300`, `HIGH_VALUE_THRESHOLD_INR=2000`, `RIDER_SPEED_KMPH=25`, `ROAD_FACTOR=1.35`, `HANDOFF_MINUTES=3`, `SIM_SPEED=1`. Optional: `LLM_TIMEOUT` (default 8 s).
4. Deploy. The first start creates the schema, seeds the dataset and embeds the base dishes and help pages (about 1 minute). After that, `GET /healthz` returns `{"ok": true}`.
5. Smoke test: run the curl token command above against the Render URL, then connect MCP Inspector to `https://…/mcp`.

## Known limitations

- **LLM quota:** on the free Groq tier, Genie runs mostly on Gemini Flash-Lite or in guided mode. Replies are still correct, but plainer.
- **Local latency:** 5–10 s per turn from India to Neon Singapore. Database round trips, not the LLM, are the bottleneck.
- **Single process:** the event bus that pushes cart and order updates over SSE lives in memory, so one instance only. The order simulator itself is durable: its state is in Postgres and it resumes after a restart.
- **Taxonomy and Hinglish lexicon** (`data/dish_taxonomy.json`) are a hand-made draft over the 46 base dishes, to review.
- **Neighbouring-cuisine relaxation** can't help where a city has no such restaurants (for example, Hyderabad has no Street Food). Genie then offers the best safe dishes nearby, labelled as such.
- **Voice** uses the browser's Web Speech API (Chrome or Edge; en-IN and hi-IN).
- **Not tested here:** Docker wasn't available on the development machine, so the `Dockerfile` and `docker-compose.yml` weren't built locally. Everything else ran on Python 3.14, while the image uses 3.12.
