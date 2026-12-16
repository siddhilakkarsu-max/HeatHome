# HeatHome core functions.
# These functions turn map data and aerial images into simple heat-readiness
# measurements for each mobile home. The notebook calls them step by step.

import math
import numpy as np
from shapely.geometry import Polygon, mapping
from shapely.ops import transform as shapely_transform
from pyproj import Transformer


def overpass_query(south, west, north, east):
    # Builds the OpenStreetMap search. It asks for mobile home parks
    # (tagged residential=trailer_park) and individual mobile home
    # footprints (tagged building=static_caravan) inside a box.
    box = f"{south},{west},{north},{east}"
    return f"""
[out:json][timeout:300];
(
  way["residential"="trailer_park"]({box});
  way["landuse"="residential"]["residential"="trailer_park"]({box});
  way["building"="static_caravan"]({box});
);
out geom;
"""


def parse_overpass(data):
    # Turns the OpenStreetMap answer into two lists of shapes:
    # parks (the whole park outline) and units (one shape per home).
    # Each shape is in longitude and latitude.
    parks, units = [], []
    for el in data.get("elements", []):
        if el.get("type") != "way" or "geometry" not in el:
            continue
        coords = [(p["lon"], p["lat"]) for p in el["geometry"]]
        if len(coords) < 4 or coords[0] != coords[-1]:
            continue
        poly = Polygon(coords)
        if not poly.is_valid or poly.area == 0:
            poly = poly.buffer(0)
            if poly.is_empty:
                continue
        tags = el.get("tags", {})
        record = {"osm_id": el["id"], "geometry": poly, "name": tags.get("name", "")}
        if tags.get("building") == "static_caravan":
            units.append(record)
        elif tags.get("residential") == "trailer_park":
            parks.append(record)
    return parks, units


def assign_units_to_parks(parks, units):
    # Gives each home the id of the park it sits in, using the home's center.
    for u in units:
        u["park_id"] = None
        c = u["geometry"].centroid
        for p in parks:
            if p["geometry"].contains(c):
                u["park_id"] = p["osm_id"]
                break
    return units


def to_crs(geom, crs):
    # Moves a longitude/latitude shape into the map projection of an image,
    # so the shape lines up with the image pixels.
    t = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform
    return shapely_transform(t, geom)


def luminance(rgb):
    # Brightness of each pixel from 0 (black) to 1 (white), using the
    # standard weights for how bright red, green and blue look to people.
    r, g, b = [rgb[i].astype("float32") / 255.0 for i in range(3)]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def ndvi(red, nir):
    # NDVI measures green plants. Near 1 means healthy trees or grass,
    # near 0 or below means roofs, pavement or bare dirt.
    red = red.astype("float32")
    nir = nir.astype("float32")
    return (nir - red) / np.maximum(nir + red, 1e-6)


def unit_features(roof_pixels_rgbn, ring_pixels_rgbn):
    # Measures one home.
    # roof_pixels_rgbn: array of shape (4, N) with the pixels on the roof.
    # ring_pixels_rgbn: array of shape (4, M) with pixels in a ring around it.
    # Returns roof brightness, how much of the roof looks dark, and how much
    # green plant cover surrounds the home.
    if roof_pixels_rgbn.shape[1] == 0:
        return None
    lum = luminance(roof_pixels_rgbn[:3])
    roof_ndvi = ndvi(roof_pixels_rgbn[0], roof_pixels_rgbn[3])
    feats = {
        "roof_brightness": float(np.median(lum)),
        "roof_dark_share": float(np.mean(lum < 0.35)),
        # A tree hanging over the roof shows up as green pixels on the roof.
        "roof_tree_cover": float(np.mean(roof_ndvi > 0.3)),
        "roof_pixels": int(roof_pixels_rgbn.shape[1]),
    }
    if ring_pixels_rgbn.shape[1] > 0:
        ring_ndvi = ndvi(ring_pixels_rgbn[0], ring_pixels_rgbn[3])
        feats["ring_green_share"] = float(np.mean(ring_ndvi > 0.3))
    else:
        feats["ring_green_share"] = 0.0
    return feats


def nearest_neighbor_m(geoms_m):
    # Distance in meters from each home to the closest other home.
    # Homes packed closely together trap more heat.
    centers = np.array([[g.centroid.x, g.centroid.y] for g in geoms_m])
    out = np.full(len(centers), np.nan)
    if len(centers) < 2:
        return out
    for i in range(len(centers)):
        d = np.hypot(*(centers - centers[i]).T)
        d[i] = np.inf
        out[i] = d.min()
    return out


def landsat_st_kelvin(dn):
    # Converts Landsat Collection 2 surface temperature numbers to Kelvin,
    # using the scale and offset published by the USGS.
    return dn.astype("float32") * 0.00341802 + 149.0


def kelvin_to_f(k):
    return (k - 273.15) * 9.0 / 5.0 + 32.0


def zscore(values):
    v = np.asarray(values, dtype="float64")
    sd = np.nanstd(v)
    if not sd or math.isnan(sd):
        return np.zeros_like(v)
    return (v - np.nanmean(v)) / sd


def heat_risk_score(df):
    # Combines the measurements into one score per home. Higher means more
    # exposed to heat. Each part is turned into a z-score so they are on the
    # same scale, then averaged. The parts are:
    #   darker roof (absorbs more sun), less green around and over the home
    #   (less shade), closer neighbors (more trapped heat), and a hotter
    #   surface temperature in that spot.
    parts = [
        -zscore(df["roof_brightness"]),
        -zscore(df["ring_green_share"] + df["roof_tree_cover"]),
        -zscore(df["nearest_neighbor_m"].fillna(df["nearest_neighbor_m"].median())),
    ]
    if "surface_temp_f" in df and df["surface_temp_f"].notna().any():
        parts.append(zscore(df["surface_temp_f"].fillna(df["surface_temp_f"].median())))
    raw = np.mean(parts, axis=0)
    # Turn into a 0 to 100 percentile so it is easy to explain.
    ranks = raw.argsort().argsort()
    return 100.0 * ranks / max(len(raw) - 1, 1)


def shape_features(geom_m):
    # Describes a home's footprint from its outline, in meters.
    # east_west_share: 1 when the long side runs east to west, 0 when it runs
    # north to south. The direction a home faces changes how much afternoon
    # sun hits its long walls.
    # elongation: how many times longer the home is than it is wide.
    rect = geom_m.minimum_rotated_rectangle
    xs, ys = rect.exterior.coords.xy
    sides = []
    for i in range(4):
        dx, dy = xs[i + 1] - xs[i], ys[i + 1] - ys[i]
        sides.append((math.hypot(dx, dy), dx, dy))
    long_side = max(sides)
    short_len = min(s[0] for s in sides)
    length, dx, dy = long_side
    east_west_share = abs(dx) / length if length else 0.0
    elongation = length / short_len if short_len else 1.0
    return {"east_west_share": float(east_west_share), "elongation": float(elongation)}
