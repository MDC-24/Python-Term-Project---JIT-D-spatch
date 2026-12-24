"""Dispatch simulation in which a courier may carry up to K orders per trip (K = 1, 2, 3).

This is an extension of `dispatch_sim.py`, which stays unchanged. With K = 1 both engines give exactly
the same result (see `test_batch_sim.py`). As before, a courier stays at the last customer's address
and does not return to a hub.

All times are minutes after the start of the shift.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import dispatch_sim as ds
from besiktas_network import Network


@dataclass(frozen=True)
class BatchRules:
    k_max: int = 2                 # most orders in one trip
    max_rest_km: float = 0.8       # road distance between two restaurants of one trip (0 for the same one)
    max_ready_gap: float = 5.0     # minutes between the PREDICTED ready times of any two orders of a trip
    max_detour_km: float = 2.0     # extra road distance of the trip for each added order


def expected_ready(order) -> float:
    return order["order_time"] + order["estimated_prep"]


def nearest_first(start: str, nodes: list, net: Network) -> list:
    """Visit `nodes` from `start`, always going to the nearest one next. Ties keep the given order."""
    left, here, path = list(nodes), start, []
    while left:
        here = min(left, key=lambda n: net.km[here][n])
        left.remove(here)
        path.append(here)
    return path


def plan_trip(batch: list, net: Network) -> tuple[list, list]:
    """Restaurant stops and customer stops of a trip. The first order of `batch` is the lead order.

    The trip starts at the lead restaurant, so batching never changes when the courier leaves.
    Customers get one stop per order, also when two orders go to the same address.
    """
    first = batch[0]["restaurant_id"]
    others = list(dict.fromkeys(o["restaurant_id"] for o in batch if o["restaurant_id"] != first))
    stops = [first] + nearest_first(first, others, net)
    left, here, drops = list(batch), stops[-1], []
    while left:
        nxt = min(left, key=lambda o: net.km[here][o["customer_id"]])
        left.remove(nxt)
        drops.append(nxt)
        here = nxt["customer_id"]
    return stops, drops


def trip_km(batch: list, net: Network) -> float:
    """Road distance from the lead restaurant to the last customer."""
    stops, drops = plan_trip(batch, net)
    path = stops + [o["customer_id"] for o in drops]
    return sum(net.km[a][b] for a, b in zip(path[:-1], path[1:]))


def fits(batch: list, new: dict, net: Network, rules: BatchRules) -> float | None:
    """Extra km if `new` may join `batch`, otherwise None. Every pair of the trip must obey the rules."""
    if any(abs(expected_ready(o) - expected_ready(new)) > rules.max_ready_gap for o in batch):
        return None
    stops, _ = plan_trip(batch + [new], net)
    # one-way streets: the distance is measured in the direction the courier drives
    if any(net.km[a][b] > rules.max_rest_km for i, a in enumerate(stops) for b in stops[i + 1:]):
        return None
    extra = trip_km(batch + [new], net) - trip_km(batch, net)
    return extra if extra <= rules.max_detour_km else None


def build_batch(lead: dict, waiting: list, net: Network, rules: BatchRules) -> list:
    """Add the order with the smallest detour until the trip is full or nothing fits."""
    batch, extras = [lead], [0.0]
    while len(batch) < rules.k_max:
        options = [(fits(batch, o, net, rules), i) for i, o in enumerate(waiting) if o not in batch]
        options = [x for x in options if x[0] is not None]
        if not options:
            break
        extra, i = min(options)
        batch.append(waiting[i])
        extras.append(extra)
    return list(zip(batch, extras))


def simulate(orders: pd.DataFrame, estimate: str, net: Network, cfg: ds.SimConfig, scenario: str,
             rules: BatchRules = BatchRules()):
    """Run one policy. Returns (order log, courier segments) in the format of `dispatch_sim.simulate`.

    The timing rule is unchanged: the nearest idle courier leaves so that the LEAD order is ready on arrival.
    At that moment every other order that is known, not yet dispatched and allowed by `rules` can join.
    At each restaurant the courier packs every order as soon as it is ready and leaves with all of them.
    """
    if cfg.assignment != "greedy":
        raise ValueError("Batching is implemented for the nearest-courier rule only.")
    hubs = net.hubs.node_id.tolist()
    place = {f"K{i + 1:02d}": hubs[i % len(hubs)] for i in range(cfg.n_couriers)}
    free_at = {k: 0.0 for k in place}
    todo = [dict(order_id=o.order_id, restaurant_id=o.restaurant_id, customer_id=o.customer_id,
                 order_time=float(o.order_time), actual_prep=o.actual_prep,
                 estimated_prep=max(0.0, getattr(o, estimate))) for o in orders.itertuples()]
    log, segments, trip = [], [], 0
    t = 0
    while todo:
        idle = [k for k in place if free_at[k] <= t]
        waiting = [o for o in todo if o["order_time"] <= t]
        for lead in list(waiting):
            if not idle:
                break
            if lead not in waiting:            # joined an earlier trip in this minute
                continue
            legs = {k: ds.travel_min(net, place[k], lead["restaurant_id"], t, cfg) for k in idle}
            courier = min(idle, key=legs.get)
            leg = legs[courier]
            if not lead["order_time"] + lead["estimated_prep"] - leg < t + 1:
                continue                       # hold the order, the courier stays free
            batch = build_batch(lead, waiting, net, rules)
            trip += 1
            rows, segs, end = _drive(batch, courier, place[courier], leg, float(t), trip, scenario, net, cfg)
            log += rows
            segments += segs
            place[courier], free_at[courier] = segs[-1][7], end
            idle.remove(courier)
            for o, _ in batch:
                waiting.remove(o)
                todo.remove(o)
        t += 1
    seg = pd.DataFrame(segments, columns=["scenario", "courier_id", "state", "start", "end", "order_id",
                                          "from_node", "to_node", "move_end"])
    return pd.DataFrame(log).sort_values("order_id", ignore_index=True), seg[seg.end > seg.start]


def _drive(batch, courier, start, leg, t, trip, scenario, net, cfg):
    """Carry out one trip and record it."""
    extra = {o["order_id"]: km for o, km in batch}
    batch = [o for o, _ in batch]
    lead = batch[0]
    stops, drops = plan_trip(batch, net)
    dispatch = max(t, lead["order_time"] + lead["estimated_prep"] - leg)
    clock, here, segs, info = dispatch, start, [], {}
    for n, rest in enumerate(stops):
        if n:
            leg = ds.travel_min(net, here, rest, clock, cfg)
        mine = [o for o in batch if o["restaurant_id"] == rest]
        arrival = clock + leg
        segs.append((scenario, courier, ds.TO_REST, clock, arrival, mine[0]["order_id"], here, rest, arrival))
        clock = arrival
        for o in sorted(mine, key=lambda o: o["order_time"] + o["actual_prep"]):
            ready = o["order_time"] + o["actual_prep"]
            pickup = max(ready, arrival)
            # only the ADDITIONAL waiting for this order, so the sum over orders is the real waiting time
            info[o["order_id"]] = dict(actual_ready_time=ready, arrival_time=arrival, pickup_time=pickup,
                                       courier_idle_time=max(0.0, ready - clock),
                                       food_wait_time=max(0.0, arrival - ready))
            segs.append((scenario, courier, ds.WAITING, clock, max(clock, ready), o["order_id"], rest, rest, max(clock, ready)))
            clock = max(clock, ready)
        here = rest
    rows = []
    for n, o in enumerate(drops):
        ride = ds.travel_min(net, here, o["customer_id"], clock, cfg)
        dropoff = clock + ride + cfg.handover
        segs.append((scenario, courier, ds.DELIVERING, clock, dropoff, o["order_id"], here, o["customer_id"], clock + ride))
        i = info[o["order_id"]]
        in_bag = dropoff - i["pickup_time"]
        rows.append({**o, "scenario": scenario, "courier_id": courier, "dispatch_time": dispatch, **i,
                     "dropoff_time": dropoff, "total_delivery_time": dropoff - o["order_time"],
                     "restaurant_food_wait": i["food_wait_time"], "in_bag_time": in_bag,
                     "ready_to_dropoff": i["food_wait_time"] + in_bag, "trip_id": trip, "batch_size": len(batch),
                     "is_lead": o is lead, "stop_no": stops.index(o["restaurant_id"]), "drop_no": n,
                     "detour_km": extra[o["order_id"]]})
        clock, here = dropoff, o["customer_id"]
    return rows, segs, clock


def kpis(log: pd.DataFrame, seg: pd.DataFrame, cfg: ds.SimConfig, horizon: float) -> dict:
    """The six existing KPIs plus food freshness and batching.

    `horizon` is the shift length that all policies of one evening share. "Orders per courier-hour" uses
    the time until the policy's own last delivery instead, because with a shared shift it would be equal
    for all policies by construction.
    """
    trips = log.trip_id.nunique()
    end = log.dropoff_time.max()
    ready = log[log.batch_size > 1].groupby("trip_id").actual_ready_time
    gap = ready.max() - ready.min()        # how far apart the food of one trip really was
    return {**ds.kpis(log, seg, cfg, horizon),
            "restaurant_food_wait": log.restaurant_food_wait.mean(), "in_bag_time": log.in_bag_time.mean(),
            "ready_to_dropoff": log.ready_to_dropoff.mean(),
            "batch_rate": 100 * (log.batch_size >= 2).mean(), "avg_batch_size": len(log) / trips,
            "orders_per_courier_hour": len(log) / (cfg.n_couriers * end / 60),
            "actual_ready_gap": gap.mean() if len(gap) else np.nan, "evening_end": end}
