"""Generate an offline dashboard from the checked-in aggregate V1 metrics.

Only explicitly allowlisted county/model fields leave the source JSON.
No park names, case studies, home IDs, coordinates or private data are included.
Usage: python dashboard/build.py
"""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]


def public_data(source):
    county_keys = ("county","parks","homes","naip_date","median_surface_temp_f",
                   "rho_brightness_temp","rho_green_temp","within_park_spread_p10_p90",
                   "predicted_dark_share")
    model_keys = ("accuracy","macro_f1","dark_recall","dark_precision","n")
    models = ("Brightness rule","Color (RGB)","Color + near-infrared",
              "Fusion: RGB + NIR + home layout")
    return {
        "counties": [{k:c[k] for k in county_keys} for c in source["counties"]],
        "models": [{"name":name,**{k:source["cv"][name][k] for k in model_keys}} for name in models],
        "validation": {k:source["cv_n"][k] for k in ("homes","parks","dark","seeds")},
        "conformal": {k:source["conformal"][k] for k in ("coverage","answered_share","accuracy_when_answered","dark_in_set_recall")},
        "review_share": source["maricopa_v3"]["review_share"],
        "unavailable": source["counties_not_run"],
    }


def build():
    data = public_data(json.loads((ROOT/"results/results_v3.json").read_text()))
    safe_json = json.dumps(data, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    template = (ROOT/"dashboard/template.html").read_text()
    target = ROOT/"dashboard/index.html"
    target.write_text(template.replace("__HEATHOME_DATA__",safe_json))
    return target


if __name__ == "__main__":
    print(build())
