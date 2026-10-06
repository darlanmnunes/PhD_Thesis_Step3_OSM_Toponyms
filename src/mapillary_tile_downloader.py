# Mapillary Tile Downloader
# src/mapillary_tile_downloader.py
# -*- coding: utf-8 -*-
import requests
import mercantile
import mapbox_vector_tile
import geopandas as gpd
import pandas as pd
import numpy as np
from shapely.geometry import Point, shape
from shapely.validation import make_valid
from pathlib import Path
import time
import json
import os

def read_mapillary_token(path="configs/mapillary_token.txt"):
    with open(path, 'r') as f:
        return f.read().strip()

def get_tiles_for_bbox(bbox, zoom=14):
    """Computes the tiles needed to cover a bbox, with validation"""
    # If it is a list of points, convert it to a simple bbox
    if isinstance(bbox[0], (list, tuple)):
        all_lons = [coord[0] for coord in bbox]
        all_lats = [coord[1] for coord in bbox]
        bbox = [min(all_lons), min(all_lats), max(all_lons), max(all_lats)]

    try:
        west, south, east, north = bbox
        return list(mercantile.tiles(west, south, east, north, zoom))
    except Exception as e:
        print(f"Error processing bbox {bbox}: {e}")
        raise ValueError("Invalid bbox format. Expected: [west, south, east, north]")


def download_tile(z, x, y, token):
    url = f"https://tiles.mapillary.com/maps/vtp/mly1_public/2/{z}/{x}/{y}?access_token={token}"
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return response.content

def convert_tile_coordinates(x, y, z, coord, extent=4096):
    """Accurate conversion of vector tile coordinates to EPSG:4326"""
    # Normalise coordinates
    u, v = coord
    u_norm = u / extent
    v_norm = v / extent

    # Get the tile bounds
    bounds = mercantile.bounds(mercantile.Tile(x, y, z))

    # Compute longitude/latitude
    lon = bounds.west + u_norm * (bounds.east - bounds.west)
    lat = bounds.south + v_norm * (bounds.north - bounds.south)

    return lon, lat

def convert_captured_at(value):
    """Safe conversion that avoids overflow and negative values"""
    try:
        str_val = str(value).strip()
        if str_val.replace('-', '').isdigit():
            num = int(str_val)
            return num if num > 0 else None
        return None
    except:
        return None

def process_point_feature(feature, x, y, z):
    """Processes only point features from the 'image' layer"""
    if feature['geometry']['type'] != 'Point':
        return None

    props = feature['properties']

    # Check that it is an image point (not a sequence)
    if 'id' not in props:
        return None

    # Convert coordinates
    coords = feature['geometry']['coordinates']
    lon, lat = convert_tile_coordinates(x, y, z, coords)

    # Create a point with all its properties
    #point = Point(lon, lat)
    #feature_data = {
    #    'geometry': point,
    #    'properties': props
    #}

    return {
        'geometry': Point(lon, lat),
        'properties': {
            'image_id': props.get('id'),
            'captured_at': convert_captured_at(props.get('captured_at')),
            'compass_angle': props.get('compass_angle'),
            'creator_id': props.get('creator_id'),
            'sequence_id': props.get('sequence_id'),
            'is_pano': props.get('is_pano'),
            'organization_id': props.get('organization_id'),
            'tile_z': z,
            'tile_x': x,
            'tile_y': y
        }
    }

def extract_points_from_tile(tile_data, x, y, z):
    features = []
    try:
        decoded = mapbox_vector_tile.decode(tile_data)

        # Process only the 'image' layer (points)
        layer_data = decoded.get('image', None)
        if not layer_data:
            return features

        for feature in layer_data['features']:
            feature_data = process_point_feature(feature, x, y, z)
            if feature_data:
                features.append(feature_data)

    except Exception as e:
        print(f"Error decoding tile: {e}")
    return features

def fix_geometries(gdf):
    """Fixes invalid geometries and removes empty ones"""
    if gdf.empty:
        return gdf

    # Remove empty geometries
    gdf = gdf[~gdf.geometry.is_empty]

    # Fix invalid geometries
    invalid_mask = ~gdf.geometry.is_valid
    if invalid_mask.any():
        print(f"  → Fixing {invalid_mask.sum()} invalid geometries")
        gdf.loc[invalid_mask, 'geometry'] = gdf[invalid_mask].geometry.apply(make_valid)

    return gdf

def standardise_schema(gdf):
    """Ensures consistent columns across all batches"""
    #expected_columns = [
    #    'image_id', 'captured_at', 'creator_id', 'sequence_id',
    #    'is_pano', 'compass_angle', 'organization_id', 'tile_layer'
    #]
    # Check whether the GeoDataFrame already has the expected columns
    #for col in expected_columns:
    #    if col not in gdf.columns:
    #        gdf[col] = None
    #return gdf[['geometry'] + expected_columns]

    priority_columns = [
        'image_id', 'captured_at', 'compass_angle', 'creator_id',
        'sequence_id', 'is_pano', 'organization_id', 'geometry'
    ]

    # Add missing columns
    for col in priority_columns:
        if col not in gdf.columns:
            gdf[col] = None

    # Reorder columns
    other_columns = [c for c in gdf.columns if c not in priority_columns]
    return gdf[priority_columns + other_columns]

def process_full_area(bbox, token, zoom=14):
    """Processes every tile of a complete area"""
    tiles = get_tiles_for_bbox(bbox, zoom)
    all_features = []

    print(f"Processing {len(tiles)} tiles for the area...")

    for i, tile in enumerate(tiles):
        try:
            tile_data = download_tile(tile.z, tile.x, tile.y, token)
            features = extract_points_from_tile(tile_data, tile.x, tile.y, tile.z)
            all_features.extend(features)

            if (i + 1) % 10 == 0:
                print(f"  → Processed {i+1}/{len(tiles)} tiles")

        except Exception as e:
            print(f"Error in tile {tile.z}/{tile.x}/{tile.y}: {e}")

    if not all_features:
        return gpd.GeoDataFrame()

    # Create GeoDataFrame
    rows = []
    for feat in all_features:
        row = feat['properties'].copy()
        row['geometry'] = feat['geometry']
        rows.append(row)

    gdf = gpd.GeoDataFrame(rows, geometry='geometry', crs="EPSG:4326")
    return gdf

def save_results(gdf, output_path):
    """Saves all points to a single GPKG file"""
    if gdf.empty:
        print("No points to save")
        return False

    # Critical processing steps
    gdf = standardise_schema(gdf)
    gdf = fix_geometries(gdf)

    # Ensure consistent data types
    for col in gdf.columns:
        if gdf[col].dtype == object:
            gdf[col] = gdf[col].astype(str)

    # Save as GPKG
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        gdf.to_file(output_path, driver='GPKG', layer='mapillary_points')
        print(f"Points saved to {output_path}")
        return True
    except Exception as e:
        print(f"Error saving GPKG: {e}")
        # GeoJSON backup
        backup_path = output_path.with_suffix('.geojson')
        gdf.to_file(backup_path, driver='GeoJSON')
        print(f"  → Backup saved to {backup_path}")
        return False
