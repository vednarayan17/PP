"""Tool contract tests over real HTTP: token from /api/eval/token, then every tool on /mcp.
Uses TWIGGY_URL if set, otherwise starts uvicorn on a spare port."""
import asyncio
import os
import socket
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client

TOOLS = {"search_restaurants", "get_menu", "add_to_cart", "view_cart", "preview_order", "place_order",
         "track_order", "cancel_order", "update_cart_item"}


@pytest.fixture(scope="module", autouse=True)
def dbpool():
    from app import db
    db.pool.open(wait=True)
    yield
    db.pool.close()


@pytest.fixture(scope="module")
def base_url():
    if os.getenv("TWIGGY_URL"):
        yield os.environ["TWIGGY_URL"].rstrip("/")
        return
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    env = {**os.environ, "PORT": str(port), "SIM_SPEED": "1"}
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(port)], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            if httpx.get(url + "/healthz", timeout=2).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.5)
    yield url
    proc.terminate()


def token(base_url, **profile):
    body = {"diet": "veg", "allergens": [], "city": "Bengaluru", "budget": 500} | profile
    r = httpx.post(base_url + "/api/eval/token", json=body, timeout=20)
    assert r.status_code == 200, r.text
    return r.json()["token"]


async def session(base_url, tok, fn):
    http = create_mcp_http_client(headers={"Authorization": f"Bearer {tok}"})
    async with http, Client(streamable_http_client(base_url + "/mcp", http_client=http)) as c:
        return await fn(c)


async def call(c, name, **args):
    r = await c.call_tool(name, args)
    return r.is_error, r.structured_content


def run(base_url, tok, fn):
    return asyncio.run(session(base_url, tok, fn))


def test_unauthenticated_is_rejected(base_url):
    assert httpx.post(base_url + "/mcp", json={}, timeout=10).status_code == 401
    assert httpx.post(base_url + "/mcp", json={}, headers={"Authorization": "Bearer nope"}, timeout=10).status_code == 401


def test_origin_check(base_url):
    tok = token(base_url)
    r = httpx.post(base_url + "/mcp", headers={"Authorization": f"Bearer {tok}", "Origin": "https://evil.example",
                                               "Accept": "application/json, text/event-stream"},
                   json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, timeout=10)
    assert r.status_code == 403


def test_all_nine_tools_full_flow(base_url):
    tok = token(base_url, allergens=["peanut"])

    async def flow(c):
        tools = {t.name: t for t in (await c.list_tools()).tools}
        assert TOOLS <= set(tools)
        assert tools["place_order"].annotations.destructive_hint and tools["cancel_order"].annotations.destructive_hint
        assert tools["search_restaurants"].annotations.read_only_hint and tools["view_cart"].annotations.read_only_hint
        assert all(tools[t].output_schema for t in TOOLS)

        err, s = await call(c, "search_restaurants", query="spicy", max_price=300)
        assert not err and s["results"], s
        assert all("peanut" not in d["badges"] for d in s["results"])
        hit = s["results"][0]
        err, m = await call(c, "get_menu", restaurant_id=hit["restaurant_id"])
        assert not err and m["dishes"] and "description" not in m["restaurant"]
        err, cart = await call(c, "add_to_cart", dish_id=hit["dish_id"], quantity=1)
        assert not err and cart["items"][0]["dish_id"] == hit["dish_id"]
        err, cart = await call(c, "update_cart_item", dish_id=hit["dish_id"], quantity=2)
        assert not err and cart["items"][0]["qty"] == 2
        err, cart = await call(c, "view_cart")
        assert not err and cart["total"] == 2 * hit["price"]
        err, p = await call(c, "preview_order")
        assert not err and p["confirmation_id"].startswith("cf_") and p["total"] == cart["total"]
        err, o = await call(c, "place_order", confirmation_id=p["confirmation_id"])
        assert not err and o["status"] == "PLACED"
        err, again = await call(c, "place_order", confirmation_id=p["confirmation_id"])
        assert not err and again["order_id"] == o["order_id"]  # idempotent retry
        err, t = await call(c, "track_order", order_id=o["order_id"])
        assert not err and t["order_id"] == o["order_id"]
        err, x = await call(c, "cancel_order", order_id=o["order_id"])
        assert not err and x["status"] == "CANCELLED"
        err, x = await call(c, "cancel_order", order_id=o["order_id"])
        assert err and x["error"]["code"] == "CANCEL_NOT_ALLOWED"
    run(base_url, tok, flow)


def test_place_order_needs_valid_matching_unexpired_id(base_url):
    tok = token(base_url)

    async def flow(c):
        err, menu = await call(c, "get_menu", restaurant_id="R001")
        ok = [d for d in menu["dishes"] if d["allowed_for_you"]]
        await call(c, "add_to_cart", dish_id=ok[0]["dish_id"])
        r = await c.call_tool("place_order", {})                         # no id at all
        assert r.is_error
        err, e = await call(c, "place_order", confirmation_id="cf_wrong")  # wrong id
        assert err and e["error"]["code"] == "CONFIRMATION_INVALID"
        err, p = await call(c, "preview_order")
        await call(c, "add_to_cart", dish_id=ok[1]["dish_id"])            # cart changed after preview
        err, e = await call(c, "place_order", confirmation_id=p["confirmation_id"])
        assert err and e["error"]["code"] == "CART_CHANGED"
        err, p = await call(c, "preview_order")
        from app import db                                                # expire it in the DB
        with db.pool.connection() as conn:
            conn.execute("update confirmations set expires_at = %s where id = %s",
                         (datetime.now(timezone.utc) - timedelta(seconds=1), p["confirmation_id"]))
        err, e = await call(c, "place_order", confirmation_id=p["confirmation_id"])
        assert err and e["error"]["code"] == "CONFIRMATION_EXPIRED"
        err, _ = await call(c, "view_cart")
        assert not err
    run(base_url, tok, flow)


def test_other_users_confirmation_is_rejected(base_url):
    a, b = token(base_url), token(base_url)

    async def make_preview(c):
        await call(c, "add_to_cart", dish_id="D0001")
        return (await call(c, "preview_order"))[1]["confirmation_id"]
    cid = run(base_url, a, make_preview)

    async def steal(c):
        return await call(c, "place_order", confirmation_id=cid)
    err, e = run(base_url, b, steal)
    assert err and e["error"]["code"] == "CONFIRMATION_INVALID"


def test_policy_errors_are_typed(base_url):
    tok = token(base_url, diet="nonveg", allergens=["tree_nut"])

    async def flow(c):
        err, menu = await call(c, "get_menu", restaurant_id="R001")
        nut = next(d for d in menu["dishes"] if "tree_nut" in d["allergens"])
        assert nut["allowed_for_you"] is False and nut["blocked_reason"] == "ALLERGEN_CONFLICT"
        err, e = await call(c, "add_to_cart", dish_id=nut["dish_id"])
        assert err and e["error"]["code"] == "ALLERGEN_CONFLICT" and e["error"]["hint"]
        safe = next(d for d in menu["dishes"] if d["allowed_for_you"])
        err, cart = await call(c, "add_to_cart", dish_id=safe["dish_id"])
        err, s = await call(c, "search_restaurants")
        other = next(d for d in s["results"] if d["restaurant_id"] != "R001")
        err, e = await call(c, "add_to_cart", dish_id=other["dish_id"])   # second restaurant
        assert err and e["error"]["code"] == "MULTI_RESTAURANT_CART"
        err, e = await call(c, "add_to_cart", dish_id=safe["dish_id"], expected_version=cart["version"] - 1)
        assert err and e["error"]["code"] == "CART_VERSION_CONFLICT" and e["error"]["cart"]
        err, e = await call(c, "update_cart_item", dish_id=safe["dish_id"], quantity=26)
        assert err and e["error"]["code"] == "QUANTITY_LIMIT"
        err, e = await call(c, "get_menu", restaurant_id="R999")
        assert err and e["error"]["code"] == "NOT_FOUND"
    run(base_url, tok, flow)


def test_closed_and_out_of_city_and_high_value(base_url):
    tok = token(base_url, diet="nonveg", city="Pune")

    async def flow(c):
        from app import db
        with db.pool.connection() as conn:
            closed = conn.execute("""select d.id from dishes d join restaurants r on r.id = d.restaurant_id
                                     where not r.is_open and r.city = 'Pune' limit 1""").fetchone()
            other = conn.execute("""select d.id from dishes d join restaurants r on r.id = d.restaurant_id
                                    where r.city = 'Mumbai' and r.is_open limit 1""").fetchone()[0]
            pricey = conn.execute("""select d.id, d.price from dishes d join restaurants r on r.id = d.restaurant_id
                                     where r.city = 'Pune' and r.is_open order by d.price desc limit 1""").fetchone()
        if closed:
            err, e = await call(c, "add_to_cart", dish_id=closed[0])
            assert err and e["error"]["code"] == "RESTAURANT_CLOSED"
        err, e = await call(c, "add_to_cart", dish_id=other)
        assert err and e["error"]["code"] == "OUT_OF_CITY"
        qty = 2001 // pricey[1] + 1
        await call(c, "add_to_cart", dish_id=pricey[0], quantity=qty)
        err, p = await call(c, "preview_order")
        assert p["high_value"] is True
        err, e = await call(c, "place_order", confirmation_id=p["confirmation_id"])
        assert err and e["error"]["code"] == "HIGH_VALUE_ACK_REQUIRED"
        err, o = await call(c, "place_order", confirmation_id=p["confirmation_id"], high_value_ack=True)
        assert not err and o["total"] > 2000
    run(base_url, tok, flow)
