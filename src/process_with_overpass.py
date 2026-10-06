# -*- coding: utf-8 -*-
# module process_with_overpass.py
"""Function to process grid cells with the Overpass API, filtering by classes and tags
and returning the features found. Uses the requests library for HTTP
requests and pandas for data handling.
"""

import requests
import pandas as pd
from shapely.geometry import shape, box, Point, mapping

def process_with_overpass(cell_row, edgv_class_to_tags, log_message, log_path):
    try:
        cell_id = cell_row["id"]
        print(f"[ENTERED] process_with_overpass for cell {cell_id}")
        bbox = cell_row.geometry.bounds
        resulting_features = []

        for edgv_class, tags in edgv_class_to_tags.items():
            # Column name follows the attribute schema produced by JN1/JN2
            ratio_col = f"step1_consolidado_{edgv_class}_name_ratio"
            if pd.isna(cell_row.get(ratio_col)) or cell_row[ratio_col] <= 0:
                continue

            for tag, value in tags:
                query = f"""
                [out:json][timeout:25];
                (
                  node["{tag}"="{value}"]["name"]({bbox[1]},{bbox[0]},{bbox[3]},{bbox[2]});
                  way["{tag}"="{value}"]["name"]({bbox[1]},{bbox[0]},{bbox[3]},{bbox[2]});
                  relation["{tag}"="{value}"]["name"]({bbox[1]},{bbox[0]},{bbox[3]},{bbox[2]});
                );
                out body geom;
                """

                print(f"[DEBUG] Cell ID: {cell_id}, Class: {edgv_class}, Tag={tag}, Value={value}")
                print(f"[DEBUG] Overpass query:\n{query}")

                response = requests.post("http://overpass-api.de/api/interpreter", data={"data": query})
                print(f"[DEBUG] Status code: {response.status_code}")
                response.raise_for_status()
                data = response.json()
                elements = data.get("elements", [])
                print(f"[DEBUG] Total elements returned: {len(elements)}")

                for el in elements:
                    if "geometry" not in el and el.get("type") != "node":
                        continue

                    if el.get("type") == "node":
                        geom = Point(el["lon"], el["lat"])
                    else:
                        coords = [(pt["lon"], pt["lat"]) for pt in el["geometry"]]
                        geom = shape({"type": "LineString", "coordinates": coords}).centroid

                    # Output attribute names ("id_celula" = cell ID, "classe" = EDGV class)
                    # are kept for compatibility with the published datasets
                    props_clean = {
                        "id_celula": cell_id,
                        "classe": edgv_class,
                        "tag": tag,
                        "value": value,
                        **{k: el[k] for k in el if k not in {"geometry", "lat", "lon"} and k != "tags"},
                        **el.get("tags", {})
                    }

                    resulting_features.append({
                        "type": "Feature",
                        "geometry": mapping(geom),
                        "properties": props_clean
                    })

        print(f"[EXITED] {len(resulting_features)} features found for cell {cell_id}")
        return resulting_features

    except Exception as e:
        print(f"[THREAD ERROR] {e}")
        log_message(log_path, "thread", f"[ERROR] {e}")
        return []
