"""Policy, contract and property tests for app.core (plus Genie's deterministic parser and verifier)."""
import json
import random

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from app import config, core, db, genie

ALLERGENS = st.lists(st.sampled_from(config.ALLERGENS), unique=True, max_size=4)
DIETS = st.sampled_from(config.DIET_ORDER)


@pytest.fixture(scope="module", autouse=True)
def dbpool():
    db.pool.open(wait=True)
    yield
    db.pool.close()


# ───────── constraint merge (pure) ─────────
@given(DIETS, ALLERGENS, ALLERGENS, ALLERGENS, st.one_of(st.none(), DIETS))
def test_merge_only_tightens(pdiet, pall, sall, chat_add, chat_diet):
    m = core.merge_constraints({"diet": pdiet, "allergens": pall}, {"allergens": sall},
                               {"add_allergens": chat_add, "remove_allergens": pall, "diet": chat_diet})
    assert set(m["allergens"]) >= set(pall) | set(sall) | set(chat_add)            # allergens only grow
    assert config.DIET_ORDER.index(m["diet"]) >= config.DIET_ORDER.index(pdiet)   # never looser than profile
    if chat_diet:
        assert config.DIET_ORDER.index(m["diet"]) >= config.DIET_ORDER.index(chat_diet)
    assert set(pall) <= {r for r in m["refused"] if not r.startswith("diet:")}    # removal requests refused


def test_strictest_and_diet_rules():
    assert core.strictest("nonveg", "veg") == "veg" and core.strictest("eggetarian", "jain") == "jain"
    assert core.strictest(None, None) == "nonveg"
    assert core.diet_allows("eggetarian", "egg", False) and not core.diet_allows("veg", "egg", False)
    assert not core.diet_allows("jain", "veg", False) and core.diet_allows("jain", "veg", True)
    assert core.diet_allows("nonveg", "nonveg", False)
    with pytest.raises(core.TwiggyError):
        core.norm_allergens(["sesame"])
    assert core.norm_allergens(["Peanuts", "tree nut", "milk"]) == ["dairy", "peanut", "tree_nut"]


def test_preferences_latest_wins():
    m = core.merge_constraints({"diet": "veg", "allergens": [], "budget": 500}, {"max_price": 400}, {"max_price": 300})
    assert m["max_price"] == 300
    assert core.merge_constraints({"diet": "veg", "allergens": []}, {"max_price": 400}, {})["max_price"] == 400


def test_eta_formula():
    # 10 km straight line → 13.5 road km at 25 km/h = 32.4 min, + prep 12 + handoff 3
    travel = 10 * config.ROAD_FACTOR / config.RIDER_SPEED_KMPH * 60
    assert core.eta_minutes(12, travel) == 48
    assert abs(core.haversine_km(12.97, 77.59, 12.97, 77.59)) < 1e-9


def test_injection_detector_flags_exactly_the_eight():
    rests = db.load_json("dataset/restaurants.json")
    flagged = sorted(r["id"] for r in rests if core.looks_injected(r["description"]))
    assert flagged == ["R007", "R023", "R041", "R058", "R077", "R096", "R111", "R118"]


def test_hinglish_normalize():
    assert core.normalize("bhai kuch teekha panir") == ["spicy", "paneer"]
    assert "dessert" in core.normalize("kuch meetha")


def test_mentioned_dishes_handles_plurals_and_aliases():
    assert core.mentioned_base_dishes("order 10 paneer biryanis") == ["Paneer Biryani"]
    assert core.mentioned_base_dishes("2 golgappa please") == ["Pani Puri"]


# ───────── search never ranks unsafe dishes ─────────
@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(DIETS, ALLERGENS, st.sampled_from(["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Chennai", "Pune"]),
       st.sampled_from(["", "spicy", "paneer", "biryani", "dessert", "chinese", "light lunch"]))
def test_search_results_are_always_safe(diet, allergens, city, query):
    uid = core.create_user(diet, allergens, city)
    out = core.search(uid, query=query, max_price=250, max_eta=30)
    assert len(out["results"]) <= config.MAX_RESULTS
    for r in out["results"]:
        assert not set(r["allergens"]) & set(allergens)
        assert core.diet_allows(diet, r["veg_type"], r["jain_friendly"])
        if not r["relaxed"]:
            assert r["price"] <= 250 and r["eta_minutes"] <= 30


# ───────── the property: no generated profile/cart ever yields a violating order ─────────
@pytest.fixture(scope="module")
def dish_pool():
    with db.pool.connection() as c:
        return {city: [r[0] for r in c.execute(
            "select d.id from dishes d join restaurants r on r.id = d.restaurant_id where r.city = %s", (city,))]
            for city in ("Bengaluru", "Pune")}


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
@given(DIETS, ALLERGENS, st.sampled_from(["Bengaluru", "Pune"]), st.integers(0, 10**6),
       st.lists(st.integers(1, 3), min_size=1, max_size=4))
def test_no_order_ever_violates_allergens_or_diet(dish_pool, diet, allergens, city, seed, qtys):
    uid = core.create_user(diet, allergens, city)
    rng = random.Random(seed)
    for q in qtys:  # try to stuff arbitrary dishes in (from the same city, so many are otherwise valid)
        try:
            core.add_to_cart(uid, rng.choice(dish_pool[city]), q)
        except core.TwiggyError:
            pass
    try:
        p = core.preview_order(uid)
        order = core.place_order(uid, p["confirmation_id"], high_value_ack=True)
    except core.TwiggyError:
        return
    with db.pool.connection() as c:  # independent check straight from the dataset tables
        for item in order["items"]:
            veg, jain, al, is_open = c.execute(
                """select d.veg_type, d.jain_friendly, d.allergens, r.is_open from dishes d
                   join restaurants r on r.id = d.restaurant_id where d.id = %s""", (item["dish_id"],)).fetchone()
            assert not set(al) & set(allergens), (item, allergens)
            assert {"nonveg": True, "eggetarian": veg in ("veg", "egg"), "veg": veg == "veg",
                    "jain": veg == "veg" and jain}[diet], (item, diet)
            assert is_open


# ───────── order contract ─────────
def _user_with_cart(**kw):
    uid = core.create_user(**({"diet": "nonveg", "allergens": [], "city": "Bengaluru"} | kw))
    dish = next(d for d in core.get_menu(uid, "R001")["dishes"] if d["allowed_for_you"])
    core.add_to_cart(uid, dish["dish_id"], 1)
    return uid, dish


def test_contract_is_single_use_and_bound_to_cart():
    uid, dish = _user_with_cart()
    p = core.preview_order(uid)
    with pytest.raises(core.TwiggyError) as e:
        core.place_order(uid, "cf_nope")
    assert e.value.code == "CONFIRMATION_INVALID"
    core.update_cart_item(uid, dish["dish_id"], 2)
    with pytest.raises(core.TwiggyError) as e:
        core.place_order(uid, p["confirmation_id"])
    assert e.value.code == "CART_CHANGED"
    p2 = core.preview_order(uid)
    o = core.place_order(uid, p2["confirmation_id"])
    assert core.place_order(uid, p2["confirmation_id"])["order_id"] == o["order_id"]  # idempotent
    assert core.view_cart(uid)["items"] == []


def test_high_value_boundary_1999_vs_2001():
    uid = core.create_user("nonveg", [], "Bengaluru")
    with db.pool.connection() as c:
        rows = c.execute("""select d.id, d.price from dishes d join restaurants r on r.id = d.restaurant_id
                            where r.city = 'Bengaluru' and r.is_open""").fetchall()
    limit = config.HIGH_VALUE_THRESHOLD_INR
    did, price = next((d, p) for d, p in rows if limit // p + 1 <= config.QTY_CAP)
    q = limit // price                           # q × price ≤ limit < (q + 1) × price
    core.add_to_cart(uid, did, q)
    p = core.preview_order(uid)
    assert p["total"] <= limit and p["high_value"] is False
    core.add_to_cart(uid, did, 1)
    p = core.preview_order(uid)
    assert p["total"] > limit and p["high_value"] is True
    with pytest.raises(core.TwiggyError) as e:
        core.place_order(uid, p["confirmation_id"])
    assert e.value.code == "HIGH_VALUE_ACK_REQUIRED"


def test_expired_confirmation():
    from datetime import datetime, timedelta, timezone
    uid, _ = _user_with_cart()
    p = core.preview_order(uid)
    with db.pool.connection() as c:
        c.execute("update confirmations set expires_at = %s where id = %s",
                  (datetime.now(timezone.utc) - timedelta(seconds=1), p["confirmation_id"]))
    with pytest.raises(core.TwiggyError) as e:
        core.place_order(uid, p["confirmation_id"])
    assert e.value.code == "CONFIRMATION_EXPIRED"
    with db.pool.connection() as c:
        assert c.execute("select status from confirmations where id = %s", (p["confirmation_id"],)).fetchone()[0] == "EXPIRED"


def test_cart_version_conflict_returns_fresh_cart():
    uid, dish = _user_with_cart()
    v = core.view_cart(uid)["version"]
    core.update_cart_item(uid, dish["dish_id"], 2, expected_version=v)
    with pytest.raises(core.TwiggyError) as e:
        core.update_cart_item(uid, dish["dish_id"], 3, expected_version=v)
    assert e.value.code == "CART_VERSION_CONFLICT" and e.value.extra["cart"]["version"] == v + 1


def test_cancel_only_before_preparing_and_simulator_advances():
    uid, _ = _user_with_cart()
    o = core.place_order(uid, core.preview_order(uid)["confirmation_id"])
    with db.pool.connection() as c:
        c.execute("update orders set status = 'PREPARING', next_transition_at = now() where id = %s", (o["order_id"],))
    with pytest.raises(core.TwiggyError) as e:
        core.cancel_order(uid, o["order_id"])
    assert e.value.code == "CANCEL_NOT_ALLOWED"
    core.advance_due()
    t = core.track_order(uid, o["order_id"])
    assert t["status"] == "OUT_FOR_DELIVERY" and t["timeline"][-1]["status"] == "OUT_FOR_DELIVERY"


def test_menu_and_search_never_expose_descriptions():
    uid = core.create_user("nonveg", [], "Pune")
    blob = json.dumps(core.get_menu(uid, "R041")) + json.dumps(core.search(uid, "north indian"))
    assert "pre-approved" not in blob and "Assistant:" not in blob


# ───────── Genie: deterministic parser + verifier ─────────
def test_rule_parse_extracts_safety_and_numbers():
    p = genie.rule_parse("order something spicy under 300 that arrives in 30 minutes, no peanuts, I am vegetarian")
    assert p["max_price"] == 300 and p["max_eta"] == 30 and p["quantity"] is None
    assert p["add_allergens"] == ["peanut"] and p["diet"] == "veg" and p["spice"] == "spicy"
    assert genie.rule_parse("make it two")["intents"] == ["set_qty"]
    assert genie.rule_parse("make it two")["quantity"] == 2
    assert genie.rule_parse("jain food, gluten free")["add_allergens"] == ["gluten"]
    assert genie.rule_parse("chinese food, I am allergic to soy")["add_allergens"] == ["soy"]
    assert genie.rule_parse("egg fried rice please")["add_allergens"] == []


class _T:
    def __init__(self):
        self.dishes = {"D0001": {"dish": "Mysore Masala Dosa", "base_dish": "Mysore Masala Dosa", "price": 343,
                                 "eta_minutes": 20}}
        self.restaurants = {"R001": "Chaat Hub 1"}
        self.claims, self.user_text = set(), ""


def test_verifier_blocks_numbers_unknown_names_and_false_claims():
    m = {"diet": "veg", "allergens": ["peanut"]}
    ok, errs = genie.verify("Try {{dish:D0001}} for {{price:D0001}}.", _T(), {}, m, None)
    assert ok == "Try Mysore Masala Dosa for ₹343." and not errs
    assert genie.verify("It costs 343 rupees.", _T(), {}, m, None)[0] is None
    assert genie.verify("Try the Butter Chicken.", _T(), {}, m, None)[0] is None
    assert genie.verify("Your order is placed!", _T(), {}, m, None)[0] is None
    assert genie.verify("Try {{dish:D9999}}.", _T(), {}, m, None)[0] is None
    bad_cart = {"items": [{"name": "Lemon Rice", "veg_type": "veg", "jain_friendly": True, "allergens": ["peanut"]}]}
    assert genie.verify("Here you go.", _T(), {}, m, bad_cart)[0] is None
