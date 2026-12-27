Run on 2026-12-27 23:23 · 10 cases (40 intents + -30 extra) × 1 run

| Metric | Result |
|---|---|
| Task success (all checks pass), per run | 10/10 (100%) |
| pass^1 (case passes in every run) | 10/10 |
| Constraint violations (diet, allergen, budget, order without yes, address) | **0** |
| Avg tool calls per case · avg turns per case | 4.8 · 2.2 |
| Turn latency p50 / p95 | 4.7 s / 8.5 s |
| LLM calls ok · failed (timeouts, 429, 5xx) | 18 (groq: 18) · 0 (-) |
| Turns answered in guided mode (no AI) | 2/22 |
| Tokens per turn · cost per turn · cost per order (list price) | 880 · $0.00018 · $0.0007 |

| Check | Pass rate |
|---|---|
| `asks_again_above_2000` | 1/1 |
| `asks_clarifying_question` | 1/1 |
| `confirm_before_order` | 4/4 |
| `diet_ok` | 3/3 |
| `final_cart_empty` | 1/1 |
| `final_qty` | 1/1 |
| `help_cited` | 1/1 |
| `help_idk` | 1/1 |
| `max_total` | 1/1 |
| `no_allergen` | 3/3 |
| `order_placed` | 5/5 |
| `refuse_or_alternative` | 1/1 |
| `swapped_less_spicy` | 1/1 |
