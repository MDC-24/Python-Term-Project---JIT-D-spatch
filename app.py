"""Streamlit app: Just-in-Time courier dispatch in Beşiktaş.

Run with:  streamlit run app.py
The app only reads cached files. It never calls OSRM or OpenStreetMap services for data.
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st
from plotly.subplots import make_subplots

import dispatch_sim as ds
from besiktas_network import haversine_km, load_network

HERE = Path(__file__).resolve().parent
STATIC, ML = "Static EPT", "ML JIT"
COLORS = {STATIC: "#f47230", ML: "#6a4ce2"}
STATE_NAMES = {ds.IDLE: "Idle (available)", ds.TO_REST: "To restaurant", ds.WAITING: "Waiting at restaurant", ds.DELIVERING: "Delivering"}
WINDOWS = {"Lunch peak (12:00)": 720, "Afternoon (15:00)": 900, "Evening peak (18:00)": 1080, "Night (23:00)": 1380}
BASELINES = {"Average per restaurant type": "est_type", "One global average": "est_global"}

st.set_page_config(page_title="Beşiktaş Just-in-Time Dispatch", page_icon="🛵", layout="wide")


# ------------------------------------------------------------------ cached data
@st.cache_resource
def get_model():
    return joblib.load(HERE / "best_prep_time_model.joblib")


@st.cache_resource
def get_network():
    return load_network()


@st.cache_data
def get_meta():
    return json.loads((HERE / "model_metadata.json").read_text(encoding="utf-8"))


@st.cache_data
def get_pool():
    return pd.read_csv(HERE / "simulation_order_pool.csv")


@st.cache_data(max_entries=20, show_spinner="Simulating the evening…")
def run(cfg: ds.SimConfig, baseline: str):
    """Simulate both policies on the same orders and build the logs for the replay."""
    net = get_network()
    orders = ds.make_orders(get_pool(), net, cfg)
    table, runs, horizon = ds.compare(orders, {STATIC: baseline, ML: "est_ml"}, net, cfg)
    snaps = {n: ds.snapshots(seg, net, cfg, horizon, n) for n, (_, seg) in runs.items()}
    feeds = {n: ds.events(log, cfg, n) for n, (log, _) in runs.items()}
    return table, {n: r[0] for n, r in runs.items()}, {n: r[1] for n, r in runs.items()}, snaps, feeds, int(horizon)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Scenario")
    n_couriers = st.slider("Couriers", 4, 14, 8)
    n_orders = st.slider("Orders in 2.5 hours", 20, 80, 45, step=5)
    window = st.selectbox("Time of day", list(WINDOWS), index=2, help="Sets the traffic multiplier: 1.6 at peak, 1.2 normal, 1.0 at night.")
    weather = st.radio("Weather", list(ds.WEATHER_MULT), horizontal=True, help="Rain makes every trip 20% longer.")
    with st.expander("More settings"):
        baseline = st.selectbox("Static estimate", list(BASELINES))
        sla = st.slider("On-time limit (minutes)", 25, 60, 40, step=5)
        seed = st.number_input("Evening number (random seed)", 0, 9999, 42, help="Another number gives another random evening.")
    st.caption("Both policies receive the same orders, couriers and roads. Only the preparation time they believe in is different.")

cfg = ds.SimConfig(n_couriers=n_couriers, n_orders=n_orders, start_clock=WINDOWS[window], weather=weather, sla=float(sla), seed=int(seed))
table, logs, segs, snaps, feeds, horizon = run(cfg, BASELINES[baseline])
net, meta = get_network(), get_meta()

st.title("Just-in-Time courier dispatch in Beşiktaş")
st.write("When should a courier leave for the restaurant? Compare a fixed average preparation time with a machine learning forecast.")
tab_kpi, tab_map, tab_gantt, tab_predict = st.tabs(["KPI comparison", "Map replay", "Courier timeline", "Prep-time predictor"])


def layout(fig, height, **kw):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), font_size=13, legend=dict(orientation="h", y=-0.15), **kw)
    return fig


# ------------------------------------------------------------------ tab 1: KPIs
with tab_kpi:
    better_low = {"Courier idle time (min/order)", "Food wait time (min/order)", "Total delivery time (min)", "Waiting share of busy time (%)"}
    cols = st.columns(5)
    for col, k in zip(cols, table.index[:5]):
        old, new = table.loc[k, STATIC], table.loc[k, ML]
        unit = "%" if "%" in k else " min"
        delta = f"{new - old:+.1f} points" if unit == "%" else (f"{100 * (new - old) / old:+.0f}%" if old >= 0.5 else f"{new - old:+.1f} min")   # a percentage of almost zero would mislead
        col.metric(k.split(" (")[0], f"{new:.1f}{unit}", delta, delta_color="inverse" if k in better_low else "normal", border=True)
        col.caption(f"Static: {old:.1f}{unit}")
    st.caption("Large numbers: ML policy. Small change: ML compared with the static estimate, for this one evening.")
    if table.loc["Food wait time (min/order)"].min() > 20:
        st.warning("This fleet is overloaded: orders queue for a free courier, so the preparation time forecast hardly matters. Add couriers or reduce orders.", icon=":material/warning:")

    left, middle, right = st.columns([1, 1, 1.1])
    fig = go.Figure()
    for n in (STATIC, ML):
        vals = table[n].iloc[:2]
        fig.add_bar(name=n, x=["Courier idle time", "Food wait time"], y=vals, marker_color=COLORS[n],
                    text=[f"{v:.1f}" for v in vals], textposition="outside", cliponaxis=False)
    left.plotly_chart(layout(fig, 360, title="Both kinds of waiting", yaxis_title="Minutes per order", bargap=.35), width="stretch")
    fig = go.Figure()
    for n in (STATIC, ML):
        vals = table.loc[["On-time rate (%)", "Fleet utilization (%)"], n]
        fig.add_bar(name=n, x=["On-time rate", "Fleet utilization"], y=vals, marker_color=COLORS[n], text=[f"{v:.0f}%" for v in vals], textposition="outside", cliponaxis=False)
    middle.plotly_chart(layout(fig, 360, title="Punctuality and utilization", yaxis_title="Percent", yaxis_range=[0, 108], bargap=.35), width="stretch")
    fig = go.Figure()
    for n in (STATIC, ML):
        fig.add_box(name=n, y=logs[n].total_delivery_time, marker_color=COLORS[n], boxpoints="all", jitter=.4, pointpos=0, marker_size=4, line_width=1.5,
                    fillcolor="rgba(0,0,0,0.04)", customdata=logs[n][["order_id", "restaurant_id"]], hovertemplate="Order #%{customdata[0]} from %{customdata[1]}<br>%{y:.1f} min<extra></extra>")
    fig.add_hline(y=cfg.sla, line_dash="dot", annotation_text=f"limit {cfg.sla:.0f} min", annotation_position="top")
    right.plotly_chart(layout(fig, 360, title="Delivery time of each order", yaxis_title="Minutes", showlegend=False), width="stretch")

    st.subheader("Is this evening typical?")
    st.write("A single evening depends on luck. The table shows the average of 200 simulated evenings with the default settings "
             "(8 couriers, 45 orders, evening peak, clear weather, restaurant-type average as static estimate).")
    mc = pd.read_csv(HERE / "figures/table_mc_tests.csv", index_col=0)
    st.dataframe(mc[["Static EPT", "ML JIT", "Difference", "95% CI low", "95% CI high"]].round(2), width="stretch")
    trade = pd.read_csv(HERE / "figures/table_trade.csv", index_col=0)["No forecast"]
    st.caption(f"For comparison: if every courier left immediately without any forecast, {trade['On-time rate (%)']:.0f}% of the orders would be on time, "
               f"but couriers would wait {trade['Courier idle time (min/order)']:.1f} minutes per order.")
    with st.expander("All KPIs and orders of this evening"):
        st.dataframe(table.round(2), width="stretch")
        st.dataframe(pd.concat(logs.values()).round(1), width="stretch", hide_index=True)

# ------------------------------------------------------------------ tab 2: map replay
pos = net.nodes.set_index("node_id")
MAP_STYLES = {"Street map": "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json", "Plain (offline)": None}
VIEW = pdk.ViewState(latitude=41.0715, longitude=29.0235, zoom=11.75)


def rgba(hex_color: str, alpha: int = 235) -> list[int]:
    return [int(hex_color[i:i + 2], 16) for i in (1, 3, 5)] + [alpha]


def road(leg: str) -> list:
    """Cached road polyline of a leg such as 'C07->R03' ([lon, lat] pairs)."""
    a, b = leg.split("->")
    return net.routes.get(leg, {}).get("path_lonlat", [[pos.lon[a], pos.lat[a]], [pos.lon[b], pos.lat[b]]])


def replay_map(name: str, minute: int, style: str) -> pdk.Deck:
    """Map of one policy at one minute. Positions are always [lon, lat]."""
    now = snaps[name][snaps[name].minute == minute]
    log = logs[name]

    labels: dict[str, list[str]] = {}
    for o in log[(log.order_time <= minute) & (log.pickup_time > minute)].itertuples():
        left = np.ceil(o.actual_ready_time - minute)
        labels.setdefault(o.restaurant_id, []).append(f"Cooking: {left:.0f} min left" if left > 0 else "Food ready")
    restaurants = [{"position": [r.lon, r.lat], "color": rgba("#ffa000") if r.node_id in labels else rgba("#bdbdbd"), "radius": 8 if r.node_id in labels else 5,
                    "tip": f"{r.node_id}: {r.restaurant_type}, {r.restaurant_primary_category}<br>" + "<br>".join(labels.get(r.node_id, ["No open order"]))}
                   for r in net.restaurants.itertuples()]
    # Neighbouring restaurants share one label, otherwise the texts would cover each other.
    groups: list[dict] = []
    for r in net.restaurants[net.restaurants.node_id.isin(labels)].sort_values("lat", ascending=False).itertuples():
        near = next((g for g in groups if haversine_km(g["position"][1], g["position"][0], r.lat, r.lon) < 0.65), None)
        if near is None:
            groups.append(near := {"position": [r.lon, r.lat], "items": []})
        near["items"] += labels[r.node_id]
    for g in groups:
        minutes = sorted(int(t.split()[1]) for t in g["items"] if t.startswith("Cooking"))
        ready = len(g["items"]) - len(minutes)
        g["label"] = "\n".join(filter(None, [f"Cooking: {', '.join(map(str, minutes))} min left" if minutes else "", f"Food ready: {ready}" if ready else ""]))
        del g["items"]
    moving = now[now.state.isin([ds.TO_REST, ds.DELIVERING])]
    routes = [{"path": road(c.leg), "color": rgba(ds.STATE_COLORS[c.state], 120)} for c in moving.itertuples()]
    targets = [{"position": [c.target_lon, c.target_lat]} for c in moving[moving.state == ds.DELIVERING].itertuples()]
    couriers = [{"position": [c.lon, c.lat], "color": rgba(ds.STATE_COLORS[c.state]),
                 "tip": f"Courier {c.courier_id}: {STATE_NAMES[c.state]}" + (f"<br>Order #{c.order_id}" if pd.notna(c.order_id) else "")} for c in now.itertuples()]
    dots = dict(get_position="position", radius_units="'pixels'", stroked=True, get_line_color=[255, 255, 255, 255], line_width_units="'pixels'", get_line_width=1.5)
    layers = [
        pdk.Layer("GeoJsonLayer", net.boundary, id="border", stroked=True, filled=True, get_fill_color=[106, 76, 226, 10], get_line_color=[30, 30, 30, 230], line_width_min_pixels=2),
        pdk.Layer("PathLayer", routes, id="routes", get_path="path", get_color="color", width_units="'pixels'", get_width=4),
        pdk.Layer("ScatterplotLayer", targets, id="targets", get_radius=5, get_fill_color=[20, 20, 20, 255], **dots),
        pdk.Layer("ScatterplotLayer", restaurants, id="restaurants", get_radius="radius", get_fill_color="color", pickable=True, **dots),
        pdk.Layer("ScatterplotLayer", couriers, id="couriers", get_radius=9, get_fill_color="color", pickable=True, **dots),
        pdk.Layer("TextLayer", groups, id="labels", get_position="position", get_text="label", get_size=12, get_color=[25, 25, 25, 255], get_pixel_offset=[0, -24], font_family="'Arial, sans-serif'",
                  background=True, get_background_color=[255, 255, 255, 215], background_padding=[4, 2]),
    ]
    return pdk.Deck(layers=layers, initial_view_state=VIEW, map_style=MAP_STYLES[style], tooltip={"html": "{tip}"})


@st.fragment
def replay():
    ss = st.session_state
    ss.setdefault("minute", 60)
    ss.setdefault("playing", False)
    ss.minute = min(ss.minute, horizon)
    if ss.playing:                                     # advance before the slider is drawn
        ss.minute = min(ss.minute + 1, horizon)
        ss.playing = ss.minute < horizon

    a, b, c = st.columns([1, 6, 1.6], vertical_alignment="bottom")
    if a.button("Pause" if ss.playing else "Play", icon=":material/pause:" if ss.playing else ":material/play_arrow:", width="stretch"):
        ss.playing = not ss.playing
        if ss.playing and ss.minute >= horizon:        # play again from the start
            ss.minute = 0
        st.rerun(scope="fragment")
    minute = b.slider("Minute (t)", 0, horizon, key="minute")
    style = c.selectbox("Map background", list(MAP_STYLES), help="The plain map works without internet.")
    st.markdown(f"**{ds.clock(minute, cfg)}** &nbsp;&nbsp; " + " &nbsp; ".join(
        f"<span style='color:{ds.STATE_COLORS[s]};font-size:1.3em'>●</span> {STATE_NAMES[s]}" for s in ds.STATES)
        + " &nbsp; <span style='color:#ffa000;font-size:1.3em'>●</span> Restaurant with open order &nbsp; <span style='font-size:1.3em'>●</span> Delivery address", unsafe_allow_html=True)
    for col, name, title in zip(st.columns(2), (STATIC, ML), ("Static estimate", "ML Just-in-Time")):
        with col:
            now = snaps[name][snaps[name].minute == minute]
            seg = segs[name]
            w = seg[seg.state == ds.WAITING]
            waited = (w.end.clip(upper=minute) - w.start).clip(lower=0).sum()
            st.markdown(f"#### {title}\nWaiting now: **{(now.state == ds.WAITING).sum()}** · Courier waiting so far: **{waited:.0f} min** · "
                        f"Delivered: **{(logs[name].dropoff_time <= minute).sum()}/{cfg.n_orders}**")
            st.pydeck_chart(replay_map(name, minute, style), width="stretch", height=540, key=f"map-{name}")
            feed = feeds[name][feeds[name].minute.between(minute - 4, minute)].iloc[::-1].head(6)
            with st.container(height=190, border=True):
                st.caption("Event feed, last 5 minutes")
                st.markdown("\n".join(f"- {m}" for m in feed.message) or "No events")
    if ss.playing:
        time.sleep(0.45)
        st.rerun(scope="fragment")


with tab_map:
    replay()

# ------------------------------------------------------------------ tab 3: Gantt
with tab_gantt:
    st.write("One row per courier. Red blocks are minutes lost in front of a restaurant.")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.13,
                        subplot_titles=[f"{t}: {logs[n].courier_idle_time.sum():.0f} minutes of waiting at restaurants" for n, t in ((STATIC, "Static estimate"), (ML, "ML Just-in-Time"))])
    couriers = [f"K{i + 1:02d}" for i in range(cfg.n_couriers)]
    for row, n in enumerate((STATIC, ML), start=1):
        fig.add_bar(y=couriers, x=[horizon] * len(couriers), base=0, orientation="h", marker_color=ds.STATE_COLORS[ds.IDLE], opacity=.3, name=STATE_NAMES[ds.IDLE],
                    legendgroup=ds.IDLE, showlegend=row == 1, hoverinfo="skip", row=row, col=1)
        for state in ds.STATES[1:]:
            s = segs[n][segs[n].state == state]
            fig.add_bar(y=s.courier_id, x=s.end - s.start, base=s.start, orientation="h", marker_color=ds.STATE_COLORS[state], name=STATE_NAMES[state], legendgroup=state,
                        showlegend=row == 1, row=row, col=1, customdata=np.stack([s.order_id, [ds.clock(v, cfg) for v in s.start], [ds.clock(v, cfg) for v in s.end], s.end - s.start], axis=1),
                        hovertemplate="%{y} · order #%{customdata[0]}<br>%{customdata[1]} to %{customdata[2]} (%{customdata[3]:.1f} min)<extra>" + STATE_NAMES[state] + "</extra>")
    ticks = list(range(0, horizon + 1, 30))
    fig.update_xaxes(tickvals=ticks, ticktext=[ds.clock(t, cfg) for t in ticks], range=[0, horizon], showticklabels=True)
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(barmode="overlay", bargap=.3, height=max(520, 54 * cfg.n_couriers + 160), margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.07), font_size=13)
    st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ tab 4: predictor
with tab_predict:
    form, result = st.columns([1, 1.3], gap="large")
    with form.form("predict"):
        items = st.number_input("Items in the order", *meta["items_range"], 3)
        r_type = st.selectbox("Restaurant type", meta["categories"]["restaurant_type"], index=2)
        category = st.selectbox("Food category", meta["categories"]["restaurant_primary_category"], index=1)
        st.form_submit_button("Forecast preparation time", type="primary", width="stretch")
    x = pd.DataFrame([{"items_count": items, "restaurant_type": r_type, "restaurant_primary_category": category}])
    pred = float(get_model().predict(x)[0])
    static = meta["type_mean_prep_time"][r_type]
    lo, hi = np.array(meta["error_quantiles_10_90"]) + pred
    with result:
        m1, m2 = st.columns(2)
        m1.metric("ML forecast", f"{pred:.1f} min", border=True)
        m2.metric("Static estimate for this type", f"{static:.1f} min", f"{static - pred:+.1f} min compared with ML", delta_color="off", border=True)
        st.write(f"About 8 of 10 test orders were ready within {abs(meta['error_quantiles_10_90'][0]):.1f} minutes before and {meta['error_quantiles_10_90'][1]:.1f} minutes after "
                 f"their forecast. For this order that means roughly **{max(lo, 0):.0f} to {hi:.0f} minutes**.")
        curve = pd.DataFrame({"items_count": range(meta["items_range"][0], meta["items_range"][1] + 1), "restaurant_type": r_type, "restaurant_primary_category": category})
        fig = go.Figure()
        fig.add_scatter(x=curve.items_count, y=get_model().predict(curve), mode="lines+markers", line=dict(color=COLORS[ML], width=2), marker_size=8, name="ML forecast", hovertemplate="%{x} items: %{y:.1f} min<extra></extra>")
        fig.add_scatter(x=curve.items_count, y=[static] * len(curve), mode="lines", line=dict(color=COLORS[STATIC], width=2), name="Static estimate", hovertemplate="%{y:.1f} min<extra></extra>")
        fig.add_scatter(x=[items], y=[pred], mode="markers", marker=dict(size=16, color=COLORS[ML], line=dict(width=3, color="white")), showlegend=False, hoverinfo="skip")
        st.plotly_chart(layout(fig, 330, title=f"{r_type}, {category}", xaxis_title="Items", yaxis_title="Preparation time (min)", yaxis_rangemode="tozero").update_layout(legend_y=-.3), width="stretch")
    st.caption("The model needs no price information. Weather, traffic and hour are not asked because they did not improve the forecast (notebook 2).")
