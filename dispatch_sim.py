"""Multi-courier dispatch simulation for Besiktas.

Two policies are compared on exactly the same orders. They differ in one number only:
the preparation time the dispatcher believes in (`estimated_prep`).

All times are minutes after the start of the shift.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from besiktas_network import Network

IDLE, TO_REST, WAITING, DELIVERING = "IDLE", "EN_ROUTE_TO_RESTAURANT", "WAITING_AT_RESTAURANT", "DELIVERING"
STATES = [IDLE, TO_REST, WAITING, DELIVERING]
STATE_COLORS = {IDLE: "#9E9E9E", TO_REST: "#1E88E5", WAITING: "#E53935", DELIVERING: "#43A047"}
TARGET = "restaurant_preparation_time_minutes"
WEATHER_MULT = {"Clear": 1.0, "Rainy": 1.2}


@dataclass(frozen=True)
class SimConfig:
    n_couriers: int = 8
    n_orders: int = 45
    order_window: int = 150        # orders arrive during the first 150 minutes
    start_clock: int = 18 * 60     # 18:00, evening peak
    weather: str = "Clear"
    speed_kmh: float = 27.5        # middle of the 25-30 km/h range for motorcycle couriers
    handover: float = 3.0          # minutes at the customer's door
    radius_km: float = 4.0         # a restaurant only serves customers within this road distance
    sla: float = 40.0              # on-time threshold for total delivery time
    assignment: str = "greedy"     # "greedy" (nearest courier) or "hungarian" (joint matching)
    seed: int = 42


def traffic_multiplier(clock_min: float) -> float:
    """1.6 in the lunch and evening peaks, 1.0 at night, 1.2 otherwise."""
    m = clock_min % 1440
    if 720 <= m < 840 or 1050 <= m < 1230:
        return 1.6
    return 1.0 if (m >= 1380 or m < 360) else 1.2


def clock(minute: float, cfg: SimConfig) -> str:
    m = int(cfg.start_clock + minute) % 1440
    return f"{m // 60:02d}:{m % 60:02d}"


def travel_min(net: Network, a: str, b: str, minute: float, cfg: SimConfig) -> float:
    """Driving time without the handover."""
    return (net.km[a][b] / cfg.speed_kmh * 60
            * traffic_multiplier(cfg.start_clock + minute) * WEATHER_MULT[cfg.weather])


# --------------------------------------------------------------------------- orders
def make_orders(pool: pd.DataFrame, net: Network, cfg: SimConfig) -> pd.DataFrame:
    """Draw one evening of orders from the unseen test split and place them in Besiktas.

    `pool` keeps the kitchen profile, the true preparation time and the estimate columns (`est_*`).
    """
    rng = np.random.default_rng(cfg.seed)
    profiles = net.restaurants.set_index(["restaurant_type", "restaurant_primary_category"]).node_id
    key = pd.MultiIndex.from_frame(pool[["restaurant_type", "restaurant_primary_category"]])
    usable = pool[key.isin(profiles.index)]
    rows = usable.iloc[rng.choice(len(usable), cfg.n_orders, replace=False)].reset_index(drop=True)
    times = np.sort(rng.integers(0, cfg.order_window, cfg.n_orders))
    customers = net.customers.node_id.to_numpy()
    rest_ids, cust_ids = [], []
    for r_type, cat in zip(rows.restaurant_type, rows.restaurant_primary_category):
        rest = profiles[(r_type, cat)]
        near = [c for c in customers if net.km[rest][c] <= cfg.radius_km]
        rest_ids.append(rest)
        cust_ids.append(near[rng.integers(len(near))])
    orders = pd.DataFrame({
        "order_id": np.arange(1, cfg.n_orders + 1), "source_order_id": rows.order_id,
        "restaurant_id": rest_ids, "customer_id": cust_ids, "order_time": times,
        "restaurant_type": rows.restaurant_type, "items_count": rows.items_count,
        "actual_prep": rows[TARGET].astype(float)})
    for col in [c for c in rows if c.startswith("est_")]:
        orders[col] = rows[col].astype(float)
    return orders


# --------------------------------------------------------------------------- engine
def simulate(orders: pd.DataFrame, estimate: str, net: Network, cfg: SimConfig, scenario: str,
             offset: float = 0.0):
    """Run one policy. Returns (order log, courier segments).

    Every minute:
      1. couriers whose drop-off is finished become IDLE at the customer's address;
      2. open orders are checked first-come first-served. The nearest IDLE courier is the tentative
         choice, and dispatch_time = order_time + estimated_prep - travel_to_restaurant;
      3. if that moment falls in this minute (or has passed) the courier leaves, otherwise the order
         is held and the courier stays free for a more urgent order;
      4. if nobody is IDLE the order waits in the queue.
    """
    hubs = net.hubs.node_id.tolist()
    place = {f"K{i + 1:02d}": hubs[i % len(hubs)] for i in range(cfg.n_couriers)}
    free_at = {k: 0.0 for k in place}
    todo = [dict(order_id=o.order_id, restaurant_id=o.restaurant_id, customer_id=o.customer_id,
                 order_time=float(o.order_time), actual_prep=o.actual_prep,
                 estimated_prep=max(0.0, getattr(o, estimate) + offset)) for o in orders.itertuples()]
    log, segments = [], []
    t = 0
    while todo:
        idle = [k for k in place if free_at[k] <= t]
        open_orders = [o for o in todo if o["order_time"] <= t]
        for order, courier in _choose(open_orders, idle, place, net, cfg, t):
            leg = travel_min(net, place[courier], order["restaurant_id"], t, cfg)
            ready = order["order_time"] + order["actual_prep"]
            planned = order["order_time"] + order["estimated_prep"] - leg
            dispatch = max(float(t), planned)
            arrival = dispatch + leg
            pickup = max(ready, arrival)
            ride = travel_min(net, order["restaurant_id"], order["customer_id"], pickup, cfg)
            dropoff = pickup + ride + cfg.handover
            log.append({**order, "scenario": scenario, "courier_id": courier,
                        "actual_ready_time": ready, "dispatch_time": dispatch, "arrival_time": arrival,
                        "pickup_time": pickup, "dropoff_time": dropoff,
                        "courier_idle_time": max(0.0, ready - arrival),
                        "food_wait_time": max(0.0, arrival - ready),
                        "total_delivery_time": dropoff - order["order_time"]})
            oid, r, c = order["order_id"], order["restaurant_id"], order["customer_id"]
            segments += [(scenario, courier, TO_REST, dispatch, arrival, oid, place[courier], r, arrival),
                         (scenario, courier, WAITING, arrival, pickup, oid, r, r, pickup),
                         (scenario, courier, DELIVERING, pickup, dropoff, oid, r, c, pickup + ride)]
            place[courier], free_at[courier] = c, dropoff
            todo.remove(order)
        t += 1
    seg = pd.DataFrame(segments, columns=["scenario", "courier_id", "state", "start", "end", "order_id",
                                          "from_node", "to_node", "move_end"])
    return pd.DataFrame(log).sort_values("order_id", ignore_index=True), seg[seg.end > seg.start]


def _choose(open_orders, idle, place, net, cfg, t):
    """Return the (order, courier) pairs that must leave during minute t."""
    def leg(order, courier):
        return travel_min(net, place[courier], order["restaurant_id"], t, cfg)

    def due(order, minutes):
        return order["order_time"] + order["estimated_prep"] - minutes < t + 1

    idle, pairs = list(idle), []
    if cfg.assignment == "greedy":
        for order in open_orders:
            if not idle:
                break
            best = min(idle, key=lambda k: leg(order, k))
            if due(order, leg(order, best)):
                pairs.append((order, best))
                idle.remove(best)
    else:   # match all due orders with couriers jointly (Hungarian method, minimum total travel)
        if idle:
            ready = [o for o in open_orders if due(o, min(leg(o, k) for k in idle))][:len(idle)]
            if ready:
                cost = np.array([[leg(o, k) for k in idle] for o in ready])
                pairs = [(ready[i], idle[j]) for i, j in zip(*linear_sum_assignment(cost))]
    return pairs


# --------------------------------------------------------------------------- KPIs
def kpis(log: pd.DataFrame, seg: pd.DataFrame, cfg: SimConfig, horizon: float) -> dict:
    """Mandatory KPIs. `horizon` is the common shift length used for both policies."""
    dur = (seg.end - seg.start).groupby(seg.state).sum()
    active = dur.get(TO_REST, 0.0) + dur.get(DELIVERING, 0.0)
    waiting = dur.get(WAITING, 0.0)
    return {
        "Courier idle time (min/order)": log.courier_idle_time.mean(),
        "Food wait time (min/order)": log.food_wait_time.mean(),
        "Total delivery time (min)": log.total_delivery_time.mean(),
        "On-time rate (%)": 100 * (log.total_delivery_time <= cfg.sla).mean(),
        "Fleet utilization (%)": 100 * active / (cfg.n_couriers * horizon),
        "Waiting share of busy time (%)": 100 * waiting / (active + waiting),
    }


def compare(orders, policies: dict, net, cfg):
    """Run several policies on one order stream. `policies` maps scenario name -> estimate column."""
    runs = {name: simulate(orders, col, net, cfg, name) for name, col in policies.items()}
    horizon = float(np.ceil(max(log.dropoff_time.max() for log, _ in runs.values())))
    table = pd.DataFrame({name: kpis(log, seg, cfg, horizon) for name, (log, seg) in runs.items()})
    return table, runs, horizon


# --------------------------------------------------------------------------- logs for the app
def _position(path, share):
    """Point at `share` (0-1) of the length of a [lon, lat] polyline."""
    xy = np.asarray(path, float)
    step = np.hypot(np.diff(xy[:, 0]) * 0.755, np.diff(xy[:, 1]))   # 0.755 = cos(41 degrees)
    along = np.concatenate([[0], np.cumsum(step)])
    d = share * along[-1]
    return np.interp(d, along, xy[:, 1]), np.interp(d, along, xy[:, 0])


def snapshots(seg: pd.DataFrame, net: Network, cfg: SimConfig, horizon: float, scenario: str) -> pd.DataFrame:
    """Minute-by-minute position and state of every courier."""
    pos = net.nodes.set_index("node_id")[["lat", "lon"]].to_dict("index")
    hubs = net.hubs.node_id.tolist()
    rows = []
    for i in range(cfg.n_couriers):
        courier, here, k = f"K{i + 1:02d}", hubs[i % len(hubs)], 0
        mine = list(seg[seg.courier_id == courier].sort_values("start").itertuples())
        for t in range(int(horizon) + 1):
            while k < len(mine) and mine[k].end <= t:
                here, k = mine[k].to_node, k + 1
            if k < len(mine) and mine[k].start <= t:
                s = mine[k]
                target = pos[s.to_node]
                if s.from_node == s.to_node or t >= s.move_end:
                    lat, lon = target["lat"], target["lon"]
                else:
                    a, b = pos[s.from_node], target
                    path = net.routes.get(f"{s.from_node}->{s.to_node}", {}).get(
                        "path_lonlat", [[a["lon"], a["lat"]], [b["lon"], b["lat"]]])
                    lat, lon = _position(path, (t - s.start) / (s.move_end - s.start))
                rows.append((t, scenario, courier, lat, lon, s.state, s.order_id, target["lat"], target["lon"],
                             f"{s.from_node}->{s.to_node}"))
            else:
                rows.append((t, scenario, courier, pos[here]["lat"], pos[here]["lon"], IDLE, None, None, None, None))
    snap = pd.DataFrame(rows, columns=["minute", "scenario", "courier_id", "lat", "lon", "state", "order_id",
                                       "target_lat", "target_lon", "leg"])
    snap["order_id"] = snap.order_id.astype("Int64")
    snap[["lat", "lon"]] = snap[["lat", "lon"]].astype(float).round(6)
    return snap


def events(log: pd.DataFrame, cfg: SimConfig, scenario: str) -> pd.DataFrame:
    """Readable event feed."""
    rows = []
    for o in log.itertuples():
        def add(minute, kind, text):
            rows.append((int(minute), minute, scenario, kind, f"{clock(minute, cfg)} — {text}"))
        add(o.order_time, "ORDER_PLACED", f"Order #{o.order_id} placed at {o.restaurant_id} (estimated prep {o.estimated_prep:.0f} min)")
        add(o.dispatch_time, "DISPATCHED", f"Courier {o.courier_id} dispatched to {o.restaurant_id} for #{o.order_id} ({o.arrival_time - o.dispatch_time:.0f} min away)")
        if o.courier_idle_time > 0:
            add(o.arrival_time, "COURIER_WAITING", f"Courier {o.courier_id} waits at {o.restaurant_id}, food #{o.order_id} not ready")
        late = f", food waited {o.food_wait_time:.0f} min" if o.food_wait_time >= 1 else ""
        add(o.pickup_time, "PICKED_UP", f"Courier {o.courier_id} picked up #{o.order_id}{late}")
        add(o.dropoff_time, "DELIVERED", f"Order #{o.order_id} delivered in {o.total_delivery_time:.0f} min")
    ev = pd.DataFrame(rows, columns=["minute", "exact", "scenario", "event_type", "message"])
    return ev.sort_values("exact", kind="stable").drop(columns="exact").reset_index(drop=True)
