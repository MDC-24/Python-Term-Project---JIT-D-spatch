"""Geographic layer of the project: Besiktas boundary, nodes, road distances and road polylines.

Everything is downloaded once and cached on disk. The simulation notebook and the
Streamlit app only read the cached files, so they work offline.

Coordinate order reminder
    shapely / OSRM / GeoJSON : (lon, lat)
    our DataFrames           : explicit columns named `lat` and `lon`
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from shapely.geometry import LineString, Point, shape
from shapely.ops import unary_union
from shapely.prepared import prep

HERE = Path(__file__).resolve().parent
BOUNDARY_FILE = HERE / "besiktas_boundary.geojson"
NODES_FILE = HERE / "besiktas_nodes.csv"
MATRIX_FILE = HERE / "osrm_distance_matrix.csv"
ROUTES_FILE = HERE / "osrm_routes_cache.json"

OSRM_BASE = "https://router.project-osrm.org"
HEADERS = {"User-Agent": "academic-routing-script/1.0"}  # generic on purpose: no personal data
CIRCUITY = 1.30          # straight-line to road factor, used only when OSRM has no answer
EARTH_RADIUS_KM = 6371.0
SEED = 42
N_CUSTOMERS = 40

# Neighbourhood centres: lat, lon, share of customer demand (assumption: denser areas order more)
NEIGHBOURHOODS = {
    "Çarşı": (41.0425, 29.0065, 0.18),
    "Akaretler": (41.0415, 29.0010, 0.08),
    "Yıldız": (41.0500, 29.0130, 0.10),
    "Ortaköy": (41.0475, 29.0265, 0.12),
    "Kuruçeşme": (41.0590, 29.0350, 0.05),
    "Arnavutköy": (41.0675, 29.0430, 0.06),
    "Bebek": (41.0770, 29.0430, 0.09),
    "Ulus": (41.0620, 29.0250, 0.08),
    "Etiler": (41.0800, 29.0330, 0.10),
    "Akatlar": (41.0830, 29.0240, 0.06),
    "Levent": (41.0795, 29.0140, 0.08),
}

# 15 restaurant profiles. Each is a (type, category) pair that exists in the dataset, placed in a
# neighbourhood. Together they cover about 94% of all orders in the dataset.
RESTAURANT_PLAN = [
    ("Çarşı", "Fast Food", "Burger"), ("Çarşı", "Fast Food", "Local"), ("Çarşı", "Cafe", "Dessert"),
    ("Akaretler", "Cafe", "Burger"), ("Akaretler", "Fine Dining", "Asian"),
    ("Yıldız", "Fast Food", "Asian"),
    ("Ortaköy", "Fast Food", "Dessert"), ("Ortaköy", "Casual Dining", "Burger"),
    ("Arnavutköy", "Casual Dining", "Local"),
    ("Bebek", "Casual Dining", "Healthy"), ("Bebek", "Cafe", "Asian"),
    ("Etiler", "Casual Dining", "Dessert"), ("Etiler", "Casual Dining", "Asian"),
    ("Levent", "Fast Food", "Pizza"), ("Levent", "Casual Dining", "Pizza"),
]
AMENITY = {"Fast Food": "fast_food", "Cafe": "cafe", "Casual Dining": "restaurant", "Fine Dining": "restaurant"}
COURIER_HUBS = ["Çarşı", "Levent", "Ortaköy", "Etiler", "Bebek"]


# --------------------------------------------------------------------------- distances
def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km (vectorised)."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def haversine_matrix_km(lats, lons):
    lats, lons = np.asarray(lats, float), np.asarray(lons, float)
    return haversine_km(lats[:, None], lons[:, None], lats[None, :], lons[None, :])


# --------------------------------------------------------------------------- boundary
def load_boundary():
    """Return (geojson dict, shapely polygon) of the official Besiktas district border."""
    if not BOUNDARY_FILE.exists():
        import osmnx as ox
        gdf = ox.geocode_to_gdf("Beşiktaş, Istanbul, Turkey").to_crs("EPSG:4326")
        gdf[["geometry", "display_name", "osm_id"]].to_file(BOUNDARY_FILE, driver="GeoJSON")
    geojson = json.loads(BOUNDARY_FILE.read_text(encoding="utf-8"))
    return geojson, unary_union([shape(f["geometry"]) for f in geojson["features"]])


def assert_inside(nodes: pd.DataFrame, polygon) -> None:
    """Strict border rule: every node must lie inside the district polygon."""
    outside = [n for n, la, lo in zip(nodes.node_id, nodes.lat, nodes.lon)
               if not polygon.contains(Point(lo, la))]
    assert not outside, f"Nodes outside Beşiktaş: {outside}"


# --------------------------------------------------------------------------- nodes
def build_nodes(polygon) -> pd.DataFrame:
    """Create (or load) 15 restaurants, 40 customers and 5 courier hubs, all inside the border."""
    if NODES_FILE.exists():
        nodes = pd.read_csv(NODES_FILE)
        assert_inside(nodes, polygon)
        return nodes

    import osmnx as ox
    graph = ox.graph_from_polygon(polygon, network_type="drive")
    pois = ox.features_from_polygon(polygon, tags={"amenity": ["restaurant", "fast_food", "cafe"]})
    pts = pois.geometry.representative_point()
    pois = pd.DataFrame({"amenity": pois["amenity"].values, "lat": pts.y.values, "lon": pts.x.values})
    pois = pois[[polygon.contains(Point(lo, la)) for la, lo in zip(pois.lat, pois.lon)]]

    rows = []
    # Restaurants: nearest unused OSM venue of the right kind to each neighbourhood centre.
    # Real locations, neutral labels: the kitchen profiles come from the dataset, not from the venue.
    for i, (hood, r_type, category) in enumerate(RESTAURANT_PLAN, start=1):
        lat0, lon0, _ = NEIGHBOURHOODS[hood]
        cand = pois[pois.amenity == AMENITY[r_type]]
        pick = haversine_km(lat0, lon0, cand.lat, cand.lon).idxmin()
        rows.append((f"R{i:02d}", "restaurant", cand.lat[pick], cand.lon[pick], hood, r_type, category))
        pois = pois.drop(index=pick)

    # Customers: hotspot-weighted rejection sampling, then snapped to a drivable street node.
    rng = np.random.default_rng(SEED)
    inside = prep(polygon)
    hoods = list(NEIGHBOURHOODS)
    weights = np.array([NEIGHBOURHOODS[h][2] for h in hoods])
    used: set[int] = set()
    while len(used) < N_CUSTOMERS:
        hood = hoods[rng.choice(len(hoods), p=weights / weights.sum())]
        lat0, lon0, _ = NEIGHBOURHOODS[hood]
        lat, lon = rng.normal(lat0, 0.0045), rng.normal(lon0, 0.0060)     # about 500 m
        if not inside.contains(Point(lon, lat)):
            continue
        node = ox.distance.nearest_nodes(graph, X=lon, Y=lat)
        x, y = graph.nodes[node]["x"], graph.nodes[node]["y"]
        if node in used or not inside.contains(Point(x, y)):
            continue
        used.add(node)
        rows.append((f"C{len(used):02d}", "customer", y, x, hood, None, None))

    for i, hood in enumerate(COURIER_HUBS, start=1):
        lat0, lon0, _ = NEIGHBOURHOODS[hood]
        node = ox.distance.nearest_nodes(graph, X=lon0, Y=lat0)
        rows.append((f"H{i:02d}", "hub", graph.nodes[node]["y"], graph.nodes[node]["x"], hood, None, None))

    nodes = pd.DataFrame(rows, columns=["node_id", "kind", "lat", "lon", "neighbourhood",
                                        "restaurant_type", "restaurant_primary_category"])
    nodes[["lat", "lon"]] = nodes[["lat", "lon"]].round(6)
    assert_inside(nodes, polygon)
    nodes.to_csv(NODES_FILE, index=False)
    return nodes


# --------------------------------------------------------------------------- OSRM
def distance_matrix(nodes: pd.DataFrame) -> pd.DataFrame:
    """Road distances in km between all nodes: one OSRM /table call, cached.

    Distances are directed (one-way streets), so the matrix is not symmetric.
    Missing cells or a failed request fall back to haversine x 1.30.
    """
    if MATRIX_FILE.exists():
        mat = pd.read_csv(MATRIX_FILE, index_col=0)
        assert list(mat.index) == list(nodes.node_id), "Cached matrix does not match the node list."
        return mat
    assert len(nodes) <= 100, "OSRM demo server accepts about 100 coordinates per table request."
    fallback = haversine_matrix_km(nodes.lat, nodes.lon) * CIRCUITY
    coords = ";".join(f"{lo:.6f},{la:.6f}" for la, lo in zip(nodes.lat, nodes.lon))
    try:
        resp = requests.get(f"{OSRM_BASE}/table/v1/driving/{coords}",
                            params={"annotations": "distance"}, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        if data.get("code") != "Ok" or "distances" not in data:
            raise ValueError(f"OSRM answered {data.get('code')}")
        km = np.array([[np.nan if v is None else v for v in row] for row in data["distances"]], float) / 1000
        print(f"[OSRM] {km.size} pairs, {int(np.isnan(km).sum())} filled with the fallback")
        km = np.where(np.isnan(km), fallback, km)
        # OSRM snaps points to the nearest road, which can shorten very short trips by some metres.
        # A road can never be shorter than the straight line.
        km = np.maximum(km, fallback / CIRCUITY)
    except (requests.RequestException, ValueError, KeyError) as exc:
        print(f"[OSRM warning] using haversine x {CIRCUITY}: {exc}")
        km = fallback
    np.fill_diagonal(km, 0.0)
    mat = pd.DataFrame(km.round(4), index=nodes.node_id.values, columns=nodes.node_id.values)
    mat.to_csv(MATRIX_FILE)
    return mat


def load_routes() -> dict:
    return json.loads(ROUTES_FILE.read_text()) if ROUTES_FILE.exists() else {}


def add_graph_routes(nodes: pd.DataFrame, polygon) -> dict:
    """Road-shaped polylines for every possible courier leg, from the OSM street graph.

    They are only used to draw movement on the map. Travel times always use the OSRM distances.
    """
    import networkx as nx
    import osmnx as ox
    routes = load_routes()
    graph = ox.graph_from_polygon(polygon, network_type="drive")
    graph = ox.truncate.largest_component(graph, strongly=True)
    simple = ox.convert.to_digraph(graph, weight="length")
    near = dict(zip(nodes.node_id, ox.distance.nearest_nodes(graph, X=nodes.lon, Y=nodes.lat)))
    pos = nodes.set_index("node_id")
    rest = nodes.loc[nodes.kind == "restaurant", "node_id"]
    other = nodes.loc[nodes.kind != "restaurant", "node_id"]
    cust = nodes.loc[nodes.kind == "customer", "node_id"]
    pairs = [(a, b) for a in other for b in rest] + [(a, b) for a in rest for b in cust]
    paths = {a: nx.single_source_dijkstra_path(simple, near[a], weight="length") for a in {p[0] for p in pairs}}
    for a, b in pairs:
        key = f"{a}->{b}"
        if key in routes:
            continue
        nodes_on_path = paths[a][near[b]]
        line = [(pos.lon[a], pos.lat[a])]
        for u, v in zip(nodes_on_path[:-1], nodes_on_path[1:]):
            geom = simple[u][v].get("geometry")
            line += list(geom.coords) if geom is not None else [
                (simple.nodes[u]["x"], simple.nodes[u]["y"]), (simple.nodes[v]["x"], simple.nodes[v]["y"])]
        line.append((pos.lon[b], pos.lat[b]))
        routes[key] = {"source": "osm_graph", "path_lonlat": _simplify(line)}
    ROUTES_FILE.write_text(json.dumps(routes, separators=(",", ":")))
    return routes


def add_osrm_routes(pairs, nodes: pd.DataFrame, max_calls: int = 200) -> dict:
    """Fetch OSRM polylines for the legs driven in the default demo (one polite call per second)."""
    routes = load_routes()
    pos = nodes.set_index("node_id")
    todo = [p for p in dict.fromkeys(pairs) if routes.get(f"{p[0]}->{p[1]}", {}).get("source") != "osrm"]
    for a, b in todo[:max_calls]:
        url = (f"{OSRM_BASE}/route/v1/driving/{pos.lon[a]:.6f},{pos.lat[a]:.6f};"
               f"{pos.lon[b]:.6f},{pos.lat[b]:.6f}")
        try:
            time.sleep(1.0)
            resp = requests.get(url, params={"overview": "full", "geometries": "geojson"},
                                headers=HEADERS, timeout=10)
            resp.raise_for_status()
            route = resp.json()["routes"][0]
            routes[f"{a}->{b}"] = {"source": "osrm", "distance_km": round(route["distance"] / 1000, 4),
                                   "path_lonlat": _simplify(route["geometry"]["coordinates"])}
        except (requests.RequestException, ValueError, KeyError, IndexError) as exc:
            print(f"[OSRM route warning] {a}->{b} keeps its cached path: {exc}")
    ROUTES_FILE.write_text(json.dumps(routes, separators=(",", ":")))
    return routes


def _simplify(coords) -> list:
    """Drop points that change the drawn line by less than about 5 m."""
    if len(coords) < 2 or len(set(map(tuple, coords))) < 2:
        return [list(coords[0]), list(coords[-1])]
    line = LineString(coords).simplify(0.00005)
    return [[round(x, 5), round(y, 5)] for x, y in line.coords]


# --------------------------------------------------------------------------- bundle
@dataclass
class Network:
    """Everything the simulator needs to know about the map."""
    boundary: dict
    polygon: object
    nodes: pd.DataFrame
    km: dict      # km[from][to]
    routes: dict

    @property
    def restaurants(self):
        return self.nodes[self.nodes.kind == "restaurant"]

    @property
    def customers(self):
        return self.nodes[self.nodes.kind == "customer"]

    @property
    def hubs(self):
        return self.nodes[self.nodes.kind == "hub"]


def load_network() -> Network:
    geojson, polygon = load_boundary()
    nodes = build_nodes(polygon)
    return Network(geojson, polygon, nodes, distance_matrix(nodes).to_dict(orient="index"), load_routes())
