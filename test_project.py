"""Checks of the simulation rules. Run with:  python -m pytest -q"""
import json
from dataclasses import replace

import joblib
import numpy as np
import pandas as pd
import pytest

import besiktas_network as bn
import dispatch_sim as ds

NET = bn.load_network()
POOL = pd.read_csv(bn.HERE / "simulation_order_pool.csv")
POLICIES = {"Static EPT": "est_type", "ML JIT": "est_ml"}
CONFIGS = [ds.SimConfig(), ds.SimConfig(n_couriers=4, n_orders=70, seed=7), ds.SimConfig(weather="Rainy", start_clock=720, seed=8),
           ds.SimConfig(assignment="hungarian", n_couriers=5, seed=9)]


@pytest.fixture(params=CONFIGS, ids=["default", "overload", "rain-lunch", "hungarian"])
def world(request):
    cfg = request.param
    orders = ds.make_orders(POOL, NET, cfg)
    return cfg, orders, *ds.compare(orders, POLICIES, NET, cfg)


def test_every_node_is_inside_besiktas():
    bn.assert_inside(NET.nodes, NET.polygon)
    assert NET.nodes.kind.value_counts().to_dict() == {"customer": 40, "restaurant": 15, "hub": 5}


def test_every_order_is_delivered_once_and_scenarios_share_the_stream(world):
    cfg, orders, _, runs, _ = world
    a, b = (log for log, _ in runs.values())
    assert list(a.order_id) == list(b.order_id) == list(orders.order_id)
    shared = ["restaurant_id", "customer_id", "order_time", "actual_prep"]
    pd.testing.assert_frame_equal(a[shared], b[shared])


def test_timing_equations(world):
    cfg, _, _, runs, _ = world
    for log, _ in runs.values():
        leg = log.arrival_time - log.dispatch_time
        ready = log.order_time + log.actual_prep
        assert (log.dispatch_time >= log.order_time).all()
        assert (log.dispatch_time >= log.order_time + log.estimated_prep - leg - 1e-9).all()
        np.testing.assert_allclose(log.pickup_time, np.maximum(ready, log.arrival_time))
        np.testing.assert_allclose(log.courier_idle_time, np.maximum(0, ready - log.arrival_time))
        np.testing.assert_allclose(log.food_wait_time, np.maximum(0, log.arrival_time - ready))
        ride = [ds.travel_min(NET, r, c, p, cfg) for r, c, p in zip(log.restaurant_id, log.customer_id, log.pickup_time)]
        np.testing.assert_allclose(log.dropoff_time, log.pickup_time + ride + cfg.handover)


def test_a_courier_never_does_two_things_at_once_or_teleports(world):
    cfg, _, _, runs, _ = world
    hubs = NET.hubs.node_id.tolist()
    for _, seg in runs.values():
        for courier, s in seg.groupby("courier_id"):
            s = s.sort_values("start")
            assert (s.start.to_numpy()[1:] >= s.end.to_numpy()[:-1] - 1e-9).all()
            path = s[s.from_node != s.to_node]
            assert path.from_node.iloc[0] == hubs[(int(courier[1:]) - 1) % len(hubs)]
            assert (path.from_node.to_numpy()[1:] == path.to_node.to_numpy()[:-1]).all()


def test_perfect_forecast_means_no_courier_waiting():
    orders = ds.make_orders(POOL, NET, ds.SimConfig())
    log, _ = ds.simulate(orders, "est_perfect", NET, ds.SimConfig(), "x")
    assert log.courier_idle_time.max() < 1e-9


def test_hand_calculated_order():
    """One order, one courier: check the numbers against a calculation by hand."""
    cfg = ds.SimConfig(n_couriers=1, start_clock=900)                       # 15:00, multiplier 1.2
    order = pd.DataFrame([dict(order_id=1, restaurant_id="R09", customer_id="C14", order_time=0, actual_prep=30.0, est=20.0)])
    log, _ = ds.simulate(order, "est", NET, cfg, "x")
    leg = NET.km["H01"]["R09"] / 27.5 * 60 * 1.2
    ride = NET.km["R09"]["C14"] / 27.5 * 60 * 1.2
    got = log.iloc[0]
    assert got.dispatch_time == pytest.approx(20 - leg) and got.arrival_time == pytest.approx(20)
    assert got.courier_idle_time == pytest.approx(10) and got.food_wait_time == 0
    assert got.total_delivery_time == pytest.approx(30 + ride + 3)


def test_snapshots_cover_every_minute_with_one_state(world):
    cfg, _, _, runs, horizon = world
    for name, (_, seg) in runs.items():
        snap = ds.snapshots(seg, NET, cfg, horizon, name)
        assert len(snap) == cfg.n_couriers * (int(horizon) + 1)
        assert not snap.duplicated(["minute", "courier_id"]).any() and set(snap.state) <= set(ds.STATES)
        assert snap[["lat", "lon"]].notna().all().all()
        waiting = seg[seg.state == ds.WAITING]
        assert abs((snap.state == ds.WAITING).sum() - (waiting.end - waiting.start).sum()) <= len(waiting) + 1


def test_exported_logs_match_the_engine():
    cfg = ds.SimConfig()
    table, runs, _ = ds.compare(ds.make_orders(POOL, NET, cfg), POLICIES, NET, cfg)
    saved = pd.read_csv(bn.HERE / "sim_orders.csv")
    for name, (log, _) in runs.items():
        np.testing.assert_allclose(saved[saved.scenario == name].dropoff_time, log.dropoff_time, atol=2e-3)


def test_model_uses_no_leakage_or_money_columns():
    meta = json.loads((bn.HERE / "model_metadata.json").read_text(encoding="utf-8"))
    used = set(meta["numeric_cols"] + meta["categorical_cols"])
    pipe = joblib.load(bn.HERE / "best_prep_time_model.joblib")
    assert used == {"items_count", "restaurant_type", "restaurant_primary_category"} == set(pipe.feature_names_in_)


def test_traffic_windows():
    assert [ds.traffic_multiplier(h * 60 + m) for h, m in [(12, 0), (14, 0), (17, 29), (17, 30), (20, 30), (23, 0), (5, 59), (6, 0)]] == \
        [1.6, 1.2, 1.2, 1.6, 1.2, 1.0, 1.0, 1.2]
