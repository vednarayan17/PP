"""FastAPI service: auth, eval token, REST, SSE, Genie chat, /mcp, the web page and /healthz."""
import asyncio
import json
import secrets
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app import config, core, db, genie
from app.mcp_server import bearer_guard, mcp

ROOT = Path(__file__).resolve().parent.parent
JWT_SECRET = config.JWT_SECRET or secrets.token_hex(32)  # random per process if unset (sessions reset on restart)
ph = PasswordHasher()


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.pool.open(wait=True)
    await run_in_threadpool(db.init)
    await run_in_threadpool(db.seed)  # idempotent: loads dataset/ only when tables are empty
    core.set_loop(asyncio.get_running_loop())
    sim = asyncio.create_task(core.simulator())
    async with mcp.session_manager.run():
        yield
    sim.cancel()
    db.pool.close()


app = FastAPI(title="Twiggy", lifespan=lifespan)


@app.exception_handler(core.TwiggyError)
async def twiggy_error(_, e: core.TwiggyError):
    status = {"NOT_FOUND": 404, "UNAUTHORIZED": 401, "CART_VERSION_CONFLICT": 409, "CART_CHANGED": 409}.get(e.code, 400)
    return JSONResponse(e.to_dict(), status_code=status)


# ───────── auth ─────────
def _session_token(uid: int) -> str:
    return jwt.encode({"sub": str(uid), "exp": int(time.time()) + 7 * 86400}, JWT_SECRET, algorithm="HS256")


def current_user(authorization: str = Header(""), token: str | None = None) -> int:
    """Web sessions (JWT) and MCP/eval bearer tokens are both accepted. `?token=` is for EventSource."""
    raw = authorization[7:].strip() if authorization.lower().startswith("bearer ") else token
    if raw:
        try:
            return int(jwt.decode(raw, JWT_SECRET, algorithms=["HS256"])["sub"])
        except jwt.PyJWTError:
            if (uid := core.user_for_token(raw)) is not None:
                return uid
    raise HTTPException(401, "Sign in, or pass a bearer token.")


class Profile(BaseModel):
    diet: str = "nonveg"
    allergens: list[str] = []
    city: str = "Bengaluru"
    budget: int | None = Field(None, ge=0)


class Signup(Profile):
    email: str
    password: str = Field(min_length=6)
    name: str | None = None
    address: str | None = None


class Login(BaseModel):
    email: str
    password: str


class ProfileUpdate(BaseModel):
    diet: str | None = None
    allergens: list[str] | None = None
    city: str | None = None
    address: str | None = None
    name: str | None = None
    budget: int | None = Field(None, ge=0)
    incognito: bool | None = None


@app.post("/api/eval/token")
def eval_token(p: Profile):
    """Fresh user with this profile; the token works as the MCP bearer token."""
    uid = core.create_user(p.diet, p.allergens, p.city, p.budget)
    return {"token": core.issue_token(uid)}


@app.post("/api/signup")
def signup(s: Signup):
    with db.pool.connection() as c:
        if c.execute("select 1 from users where lower(email) = lower(%s)", (s.email,)).fetchone():
            raise HTTPException(409, "Email already registered.")
    uid = core.create_user(s.diet, s.allergens, s.city, s.budget, s.email.lower(), ph.hash(s.password), s.name, s.address)
    return {"session": _session_token(uid), "profile": core.get_user(uid)}


@app.post("/api/login")
def login(l: Login):
    with db.pool.connection() as c:
        row = c.execute("select id, password_hash from users where lower(email) = lower(%s)", (l.email,)).fetchone()
    try:
        if not row or not row[1]:
            raise VerifyMismatchError()
        ph.verify(row[1], l.password)
    except VerifyMismatchError:
        raise HTTPException(401, "Wrong email or password.")
    return {"session": _session_token(row[0]), "profile": core.get_user(row[0])}


@app.get("/api/profile")
def profile(uid: int = Depends(current_user)):
    return core.get_user(uid) | {"memory": core.memory(uid)}


@app.put("/api/profile")
def update_profile(p: ProfileUpdate, uid: int = Depends(current_user)):
    return core.update_profile(uid, **p.model_dump())


@app.post("/api/token")
def developer_token(request: Request, uid: int = Depends(current_user)):
    return {"token": core.issue_token(uid), "mcp_url": str(request.base_url).rstrip("/") + "/mcp"}


# ───────── commerce REST (same core functions as MCP) ─────────
class CartWrite(BaseModel):
    dish_id: str
    quantity: int = 1
    expected_version: int | None = None


class Place(BaseModel):
    confirmation_id: str
    high_value_ack: bool = False


@app.get("/api/search")
def rest_search(query: str = "", cuisine: str | None = None, diet: str | None = None, max_price: int | None = None,
                min_rating: float | None = None, max_eta: int | None = None, spice: str | None = None,
                uid: int = Depends(current_user)):
    return core.search(uid, query, cuisine, diet, None, max_price, min_rating, max_eta, spice)


@app.get("/api/restaurants/{rid}/menu")
def rest_menu(rid: str, uid: int = Depends(current_user)):
    return core.get_menu(uid, rid)


@app.get("/api/cart")
def rest_cart(uid: int = Depends(current_user)):
    return core.view_cart(uid)


@app.post("/api/cart/items")
def rest_add(w: CartWrite, uid: int = Depends(current_user)):
    return core.add_to_cart(uid, w.dish_id, w.quantity, w.expected_version)


@app.patch("/api/cart/items")
def rest_update(w: CartWrite, uid: int = Depends(current_user)):
    return core.update_cart_item(uid, w.dish_id, w.quantity, w.expected_version)


@app.post("/api/orders/preview")
def rest_preview(uid: int = Depends(current_user)):
    return core.preview_order(uid)


@app.post("/api/orders")
def rest_place(p: Place, uid: int = Depends(current_user)):
    return core.place_order(uid, p.confirmation_id, p.high_value_ack)


@app.get("/api/orders/latest")
def rest_latest(uid: int = Depends(current_user)):
    return core.track_order(uid)


@app.get("/api/orders/{oid}")
def rest_track(oid: int, uid: int = Depends(current_user)):
    return core.track_order(uid, oid)


@app.post("/api/orders/{oid}/cancel")
def rest_cancel(oid: int, uid: int = Depends(current_user)):
    return core.cancel_order(uid, oid)


# ───────── Genie + live events ─────────
class Chat(BaseModel):
    message: str = Field("", max_length=1000)
    session_id: str | None = None
    action: str | None = None          # "confirm" | "cancel_card" | "option:<n>"
    ablation: bool = False             # eval only, honoured when ALLOW_ABLATION=1


_rate: dict[int, deque] = defaultdict(deque)
_genie_tokens: dict[int, str] = {}


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, default=str)}\n\n"


@app.post("/api/genie/chat")
async def genie_chat(body: Chat, request: Request, uid: int = Depends(current_user)):
    hits = _rate[uid]
    now = time.time()
    while hits and now - hits[0] > 60:
        hits.popleft()
    if len(hits) >= 30:
        raise HTTPException(429, "Too many messages; wait a moment.")
    hits.append(now)
    # Genie calls /mcp with a bearer token of this same user (web sessions get one minted once per process).
    raw = request.headers.get("authorization", "")[7:].strip() or None
    if raw and core.user_for_token(raw) == uid:
        token = raw
    else:
        token = _genie_tokens.get(uid) or _genie_tokens.setdefault(uid, await run_in_threadpool(core.issue_token, uid))

    async def stream():
        async for ev in genie.chat(uid, token, body.message, body.session_id, body.action,
                                   ablation=body.ablation and config.ALLOW_ABLATION):
            yield _sse(ev)
    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.get("/api/events")
async def events(request: Request, uid: int = Depends(current_user)):
    """Live cart + order updates for this user. Sends a fresh snapshot on (re)connect, so nothing is missed."""
    q = core.subscribe(uid)

    async def stream():
        try:
            yield _sse({"type": "cart.updated", "cart": await run_in_threadpool(core.view_cart, uid)})
            try:
                yield _sse({"type": "order.updated", "order": await run_in_threadpool(core.track_order, uid)})
            except core.TwiggyError:
                pass
            while not await request.is_disconnected():
                try:
                    yield _sse(await asyncio.wait_for(q.get(), 15))
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
        finally:
            core.unsubscribe(uid, q)
    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.get("/healthz")
def healthz():
    with db.pool.connection() as c:
        c.execute("select 1")
    return {"ok": True}


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/bg.png")
def background():
    return FileResponse(ROOT / "docs" / "ui-reference.png", headers={"Cache-Control": "max-age=86400"})


app.mount("/", bearer_guard)  # /mcp (Streamable HTTP); mounted last so the routes above win
