# Mapillary Metadata Enricher
# src/mapillary_metadata_enricher.py
# -*- coding: utf-8 -*-

import requests
import pandas as pd
import geopandas as gpd
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import logging
from pathlib import Path
from tqdm import tqdm

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def read_mapillary_token(path="configs/mapillary_token.txt"):
    """Reads the Mapillary access token"""
    try:
        with open(path, 'r') as f:
            token = f.read().strip()
        if not token:
            raise ValueError("Empty token")
        return token
    except Exception as e:
        logger.error(f"Error reading token: {e}")
        raise

def get_image_metadata(image_id, token):
    """Retrieves the full metadata for a given image"""
    url = f"https://graph.mapillary.com/{image_id}"
    # fields requested as described in https://www.mapillary.com/developer/api-documentation#image
    fields = [
        "altitude", "atomic_scale", "camera_parameters", "camera_type", "captured_at",
        "compass_angle", "computed_altitude", "computed_compass_angle", "computed_geometry",
        "computed_rotation", "creator", "exif_orientation", "geometry", "height", "is_pano",
        "make", "model", "thumb_256_url", "thumb_1024_url", "thumb_2048_url",
        "thumb_original_url", "merge_cc", "mesh", "sequence", "sfm_cluster", "width",
        "detections"
    ]
    params = {
        "access_token": token,
        "fields": ",".join(fields)
    }

    try:
        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.HTTPError as e:
        logger.warning(f"HTTP error for image {image_id}: {e.response.status_code}")
        return None
    except Exception as e:
        logger.warning(f"General error for image {image_id}: {e}")
        return None

def process_special_fields(metadata):
    """Processes nested and special fields, with corrected datetime handling"""
    processed = {}

    # Nested fields
    nested_fields = {
        'creator': ['id', 'username'],
        'mesh': ['id', 'url'],
        'sfm_cluster': ['id', 'url'],
        'computed_geometry': ['type', 'coordinates']
    }

    for field, subfields in nested_fields.items():
        if field in metadata:
            for subfield in subfields:
                if subfield in metadata[field]:
                    key = f"{field}_{subfield}"
                    processed[key] = metadata[field][subfield]

    # Date/time field (UTC timezone)
    if 'captured_at' in metadata:
        try:
            timestamp = int(metadata['captured_at'])
            dt = datetime.fromtimestamp(timestamp/1000, tz=timezone.utc)
            processed['captured_date'] = dt.isoformat()
        except Exception as e:
            logger.error(f"Error converting captured_at: {e}")
            processed['captured_date'] = None

    return processed

def enrich_geodataframe(gdf, token, max_workers=10, batch_size=100):
    """Enriches a GeoDataFrame with the full metadata of the Mapillary image entity"""
    if gdf.empty:
        logger.warning("Empty GeoDataFrame - nothing to enrich")
        return gdf

    image_ids = gdf['image_id'].unique().tolist()
    logger.info(f"Starting enrichment for {len(image_ids)} unique images")

    all_metadata = {}
    pbar = tqdm(total=len(image_ids), desc="Retrieving metadata")

    for i in range(0, len(image_ids), batch_size):
        batch_ids = image_ids[i:i+batch_size]
        batch_metadata = {}

        sleep_time = max(0.5, batch_size / 100)
        time.sleep(sleep_time)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(get_image_metadata, img_id, token): img_id
                for img_id in batch_ids
            }

            for future in as_completed(futures):
                img_id = futures[future]
                try:
                    metadata = future.result()
                    if metadata:
                        processed = process_special_fields(metadata)
                        # Join the original dictionary fields with the processed ones
                        batch_metadata[img_id] = {**metadata, **processed}
                    else:
                        logger.warning(f"Empty metadata for {img_id}")
                except Exception as e:
                    logger.error(f"Error processing image {img_id}: {e}")
                finally:
                    pbar.update(1)

        all_metadata.update(batch_metadata)
        del batch_metadata

    pbar.close()

    if not all_metadata:
        logger.warning("No metadata retrieved. Returning the original GeoDataFrame.")
        return gdf

    logger.info(f"Metadata retrieved for {len(all_metadata)} images")
    logger.info("Building metadata DataFrame...")
    metadata_df = pd.DataFrame.from_dict(all_metadata, orient='index')
    metadata_df.index.name = 'image_id'
    metadata_df.reset_index(inplace=True)

    logger.info(f"Metadata fields retrieved ({len(metadata_df.columns)}): {list(metadata_df.columns)}")
    logger.info("Merging with the original data...")

    # Merge keeping the original geometry
    gdf_enriched = gdf.merge(
        metadata_df,
        how='left',
        on='image_id',
        suffixes=('_original', '_meta')
    )

    # Force the correct (original) geometry column
    if 'geometry_original' in gdf_enriched.columns:
        gdf_enriched['geometry'] = gdf_enriched['geometry_original']
        gdf_enriched.drop(columns=['geometry_original'], inplace=True)
    elif 'geometry' not in gdf_enriched.columns:
        # If lost for any reason, restore it from the original gdf
        gdf_enriched['geometry'] = gdf['geometry']

    # Create a new GeoDataFrame and set the CRS
    gdf_enriched = gpd.GeoDataFrame(gdf_enriched, geometry='geometry', crs=gdf.crs)
    logger.info(f"Enrichment completed! Total columns: {len(gdf_enriched.columns)}")
    return gdf_enriched

def save_enriched_geodataframe(gdf, output_path):
    """Saves the enriched GeoDataFrame in GPKG format"""
    if gdf.empty:
        logger.warning("Nothing to save - empty GeoDataFrame")
        return False

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        # Convert complex fields to string
        for col in gdf.columns:
            if pd.api.types.is_object_dtype(gdf[col]) and col != 'geometry':
                gdf[col] = gdf[col].astype(str)

        # Save as GPKG
        gdf.to_file(output_path, driver='GPKG', layer='mapillary_points_enriched')
        logger.info(f"Enriched data saved to {output_path}")
        return True
    except Exception as e:
        logger.error(f"Error saving GPKG: {e}")
        return False
