# src/process_with_ohsome.py
"""Function to process grid cells with the ohsome API, filtering by classes and tags
and returning point features with the latest contribution carrying name=* within a time window
defined by the inflection date and a fixed end date (2025-04-06T13:00Z) for each class/tag.
"""


# -*- coding: utf-8 -*-
import requests
import pandas as pd
from shapely.geometry import shape, mapping
import json

def process_with_ohsome(cell_row, edgv_class_to_tags, log_message, log_path):
    cell_id = cell_row["id"]
    bbox = cell_row.geometry.bounds  # (minx, miny, maxx, maxy)
    resulting_features = []
    url_ohsome_latest = "https://api.ohsome.org/v1/contributions/latest/geometry"

    for edgv_class, tags in edgv_class_to_tags.items():
        # Column names follow the attribute schema produced by JN1/JN2
        ratio_col = f"step1_consolidado_{edgv_class}_name_ratio"
        inflection_col = f"step6_consolidado_{edgv_class}_inflexao_data"

        if pd.isna(cell_row.get(ratio_col)) or cell_row[ratio_col] <= 0:
            continue

        start_date_str = cell_row.get(inflection_col)
        if not isinstance(start_date_str, str) or start_date_str.strip() == "" or start_date_str.lower() == "none":
            continue

        try:
            start_date = pd.to_datetime(start_date_str, errors="coerce")
            if pd.isna(start_date):
                continue
        except Exception as e:
            log_message(log_path, cell_id, f"[ERROR] Invalid inflection date conversion: {start_date_str} - {e}")
            continue

        start_date_str = start_date.strftime("%Y-%m-%d")

        start_date_ohsome = pd.Timestamp("2007-10-08T00:00:00Z").strftime("%Y-%m-%d")
        end_date = pd.Timestamp("2025-04-06T13:00Z").strftime("%Y-%m-%d")


        for tag, value in tags:
            payload = {
                "bboxes": f"{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}",
                "time": f"{start_date_ohsome},{end_date}",
                "filter": f"{tag}={value} and name=*",
                "properties": "metadata,tags",
                "clipGeometry": "false"
            }

            try:
                #print(f"[DEBUG] Cell: {cell_id}, Class: {edgv_class}, Tag={tag}, Value={value}")
                #print(f"[DEBUG] Payload: {json.dumps(payload)}")
                response = requests.post(url_ohsome_latest, data=payload)
                #print(f"[DEBUG] Status Code: {response.status_code}")
                response.raise_for_status()

                data = response.json()

                for feat in data.get("features", []):
                    geom_data = feat.get("geometry")
                    props = feat.get("properties", {})

                    if geom_data is None:
                        continue

                    geom = shape(geom_data)
                    if geom.geom_type in ["Polygon", "MultiPolygon"]:
                        geom = geom.centroid

                    # Output attribute names ("id_celula" = cell ID, "classe" = EDGV class)
                    # are kept for compatibility with the published datasets
                    props_clean = {
                        "id_celula": cell_id,
                        "classe": edgv_class,
                        "tag": tag,
                        "value": value,
                        **props
                    }

                    resulting_features.append({
                        "type": "Feature",
                        "geometry": mapping(geom),
                        "properties": props_clean
                    })

            except Exception as e:
                log_message(log_path, cell_id, f"[OHSOME ERROR {edgv_class}] {tag}={value}: {str(e)}")

    return resulting_features
# End of module process_with_ohsome.py
