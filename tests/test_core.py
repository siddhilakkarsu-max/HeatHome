# Tests for the HeatHome core functions, using small made-up examples.
# Run with: python -m pytest tests
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from heathome_core import (parse_overpass, assign_units_to_parks, to_crs,
                           nearest_neighbor_m, unit_features, heat_risk_score,
                           landsat_st_kelvin, kelvin_to_f)


def square(lon, lat, size):
    pts = [(lon, lat), (lon + size, lat), (lon + size, lat + size), (lon, lat + size), (lon, lat)]
    return [{"lon": x, "lat": y} for x, y in pts]


def sample_osm():
    return {"elements": [
        {"type": "way", "id": 1, "tags": {"residential": "trailer_park", "name": "Test Park"},
         "geometry": square(-112.0, 33.4, 0.01)},
        {"type": "way", "id": 2, "tags": {"building": "static_caravan"},
         "geometry": square(-111.996, 33.405, 0.0002)},
        {"type": "way", "id": 3, "tags": {"building": "static_caravan"},
         "geometry": square(-111.9955, 33.405, 0.0002)},
        {"type": "way", "id": 4, "tags": {"building": "static_caravan"},
         "geometry": square(-111.5, 33.9, 0.0002)},
    ]}


def test_parse_and_assign():
    parks, units = parse_overpass(sample_osm())
    assert len(parks) == 1 and len(units) == 3
    units = assign_units_to_parks(parks, units)
    assert [u["park_id"] for u in units] == [1, 1, None]


def test_nearest_neighbor_is_meters():
    _, units = parse_overpass(sample_osm())
    geoms = [to_crs(u["geometry"], "EPSG:26912") for u in units[:2]]
    d = nearest_neighbor_m(geoms)
    assert 40 < d[0] < 55


def test_dark_roof_scores_higher_risk():
    rng = np.random.default_rng(0)
    dark = rng.integers(40, 70, (4, 50))
    white = rng.integers(200, 240, (4, 50))
    ring = np.vstack([rng.integers(30, 60, (1, 80)), rng.integers(60, 90, (2, 80)),
                      rng.integers(150, 200, (1, 80))])
    f_dark = unit_features(dark, ring[:, :0])
    f_white = unit_features(white, ring)
    assert f_dark["roof_brightness"] < f_white["roof_brightness"]
    assert f_white["ring_green_share"] > 0.9
    df = pd.DataFrame([f_dark, f_white])
    df["nearest_neighbor_m"] = [5.0, 12.0]
    df["surface_temp_f"] = [140.0, 125.0]
    score = heat_risk_score(df)
    assert score[0] > score[1]


def test_landsat_conversion():
    # A digital number of 45000 is about 85 degrees F with the USGS scale.
    assert abs(kelvin_to_f(landsat_st_kelvin(np.array([45000])))[0] - 85.4) < 0.5


def test_shape_features_orientation():
    from shapely.geometry import box
    from heathome_core import shape_features
    ew = shape_features(box(0, 0, 20, 4))   # long side runs east to west
    ns = shape_features(box(0, 0, 4, 20))   # long side runs north to south
    assert ew["east_west_share"] > 0.99 and ns["east_west_share"] < 0.01
    assert abs(ew["elongation"] - 5.0) < 1e-6
