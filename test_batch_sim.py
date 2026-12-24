"""Checks of the batching engine. Run with:  python -m pytest -q"""
from dataclasses import replace
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

import batch_sim as bs
import besiktas_network as bn
import dispatch_sim as ds

NET = bn.load_network()
POOL = pd.read_csv(bn.HERE / "simulation_order_pool.csv")
POLICIES = {"No forecast": "est_none", "Static EPT": "est_type", "Lookup table": "est_lookup", "ML JIT": "est_ml"}
CONFIGS = {"default": ds.SimConfig(), "tight": ds.SimConfig(n_couriers=5, seed=7), "overload": ds.SimConfig(n_couriers=8, n_orders=95, seed=11),
           "large": ds.SimConfig(n_couriers=15, n_orders=135, seed=3), "rain-lunch": ds.SimConfig(weather="Rainy", start_clock=720, seed=8)}


@pytest.fixture(params=CONFIGS, ids=list(CONFIGS))
def world(request):
    cfg = CONFIGS[request.param]
    return cfg, ds.make_orders(POOL, NET, cfg)


@pytest.fixture(params=[(2, .8), (3, .8), (3, .5)], ids=["K2", "K3", "K3-500m"])
def rules(request):
    return bs.BatchRules(k_max=request.param[0], max_rest_km=request.param[1])


@pytest.mark.parametrize("policy", POLICIES)
def test_k1_is_exactly_the_original_engine(world, policy):
    """Exact equality, no tolerance."""
    cfg, orders = world
    old, old_seg = ds.simulate(orders, POLICIES[policy], NET, cfg, policy)
    new, new_seg = bs.simulate(orders, POLICIES[policy], NET, cfg, policy, bs.BatchRules(k_max=1))
    pd.testing.assert_frame_equal(new[old.columns], old, check_exact=True)
    pd.testing.assert_frame_equal(new_seg.reset_index(drop=True), old_seg.reset_index(drop=True), check_exact=True)


def test_capacity_and_one_trip_at_a_time(world, rules):
    cfg, orders = world
    for col in POLICIES.values():
        log, seg = bs.simulate(orders, col, NET, cfg, "x", rules)
        assert log.groupby("trip_id").size().max() <= rules.k_max
        for courier, mine in log.groupby("courier_id"):
            # orders assigned to the courier between leaving for them and handing them over
            for t in mine.dispatch_time:
                assert ((mine.dispatch_time <= t) & (mine.dropoff_time > t)).sum() <= rules.k_max
            s = seg[seg.courier_id == courier].sort_values(["start", "end"])
            assert (s.start.to_numpy()[1:] >= s.end.to_numpy()[:-1] - 1e-9).all()
            path = s[s.from_node != s.to_node]
            assert (path.from_node.to_numpy()[1:] == path.to_node.to_numpy()[:-1]).all()      # no jump, no return to a hub


def test_every_batch_obeys_the_matching_rules(world, rules):
    """Recomputed from the log, without calling the engine's own check."""
    cfg, orders = world
    seen = 0
    for col in POLICIES.values():
        log, _ = bs.simulate(orders, col, NET, cfg, "x", rules)
        for _, trip in log[log.batch_size > 1].groupby("trip_id"):
            seen += 1
            assert (trip.order_time <= trip.dispatch_time.iloc[0] + 1e-9).all()               # only known orders
            for a, b in combinations(trip.sort_values("stop_no").itertuples(), 2):
                assert NET.km[a.restaurant_id][b.restaurant_id] <= rules.max_rest_km
                assert abs((a.order_time + a.estimated_prep) - (b.order_time + b.estimated_prep)) <= rules.max_ready_gap + 1e-9
            assert (trip.detour_km <= rules.max_detour_km + 1e-9).all()
            # the recorded detours must add up to the distance really driven beyond the lead order's own trip
            stops = trip.sort_values("stop_no").restaurant_id.drop_duplicates().tolist()
            path = stops + trip.sort_values("drop_no").customer_id.tolist()
            driven = sum(NET.km[a][b] for a, b in zip(path[:-1], path[1:]))
            lead = trip[trip.is_lead].iloc[0]
            assert driven - NET.km[lead.restaurant_id][lead.customer_id] == pytest.approx(trip.detour_km.sum())
    assert seen > 0


def test_conservation_and_accounting(world, rules):
    cfg, orders = world
    for col in POLICIES.values():
        log, seg = bs.simulate(orders, col, NET, cfg, "x", rules)
        assert list(log.order_id) == list(orders.order_id)
        assert (log.ready_to_dropoff == log.restaurant_food_wait + log.in_bag_time).all()
        np.testing.assert_allclose(log.ready_to_dropoff, log.dropoff_time - log.actual_ready_time)
        np.testing.assert_allclose(log.restaurant_food_wait, np.maximum(0, log.arrival_time - log.actual_ready_time))
        assert (log.pickup_time >= log.actual_ready_time - 1e-9).all() and (log.in_bag_time > 0).all()
        waiting = seg[seg.state == ds.WAITING]
        assert log.courier_idle_time.sum() == pytest.approx((waiting.end - waiting.start).sum())


def test_two_orders_by_hand():
    """One courier, two orders from the same restaurant: numbers from a calculation by hand."""
    cfg = ds.SimConfig(n_couriers=1, start_clock=900)                       # 15:00, multiplier 1.2
    order = dict(restaurant_id="R09", order_time=0, est=20.0)
    near, far = sorted(NET.customers.node_id, key=lambda c: NET.km["R09"][c])[:2]
    orders = pd.DataFrame([dict(order_id=1, customer_id=far, actual_prep=26.0, **order), dict(order_id=2, customer_id=near, actual_prep=18.0, **order)])
    log, _ = bs.simulate(orders, "est", NET, cfg, "x", bs.BatchRules(k_max=2, max_detour_km=9))
    a, b = log.iloc[0], log.iloc[1]
    minutes = lambda i, j: NET.km[i][j] / 27.5 * 60 * 1.2
    assert a.trip_id == b.trip_id and a.arrival_time == b.arrival_time == pytest.approx(20)
    assert a.courier_idle_time == pytest.approx(6) and b.courier_idle_time == 0
    assert b.restaurant_food_wait == pytest.approx(2) and a.restaurant_food_wait == 0
    first = 26 + minutes("R09", near) + 3                                   # the nearer customer comes first
    assert b.dropoff_time == pytest.approx(first) and b.in_bag_time == pytest.approx(first - 20)
    assert a.dropoff_time == pytest.approx(first + minutes(near, far) + 3)


def test_only_the_nearest_courier_rule_is_supported():
    cfg = ds.SimConfig(assignment="hungarian")
    with pytest.raises(ValueError):
        bs.simulate(ds.make_orders(POOL, NET, cfg), "est_ml", NET, cfg, "x")
