# -*- coding: utf-8 -*-
import os
import json
import pandas as pd
import geopandas as gpd

def merge_geojson2gpkg(file_paths, output_path):

    """
    Merges several GeoJSON files, keeping unique attributes per step (prefixed) and removing duplicated columns.
    Only the first occurrence of attributes with identical names across steps is kept.

    Args:
        file_paths (list): List of paths to the input GeoJSON files.
        output_path (str): Path to the output GeoPackage file.

    Workflow:

        1-Reads each GeoJSON file sequentially
        2-Renames the attributes to avoid name collisions
        3-Merges the attributes into a single GeoDataFrame
        4-Ensures the CRS is stored in the final file (default EPSG:4674, if missing)
        5-Saves as GeoPackage
    """

    base_gdf = None
    seen_attributes = set()
    id_column = 'id'
    fixed_columns = ['id', 'POP10']
    geometry_column = 'geometry'
    steps_added = []

    for i, file_path in enumerate(file_paths):
        gdf = gpd.read_file(file_path)

        # CRS of the first file
        if base_gdf is None:
            base_gdf = gdf[[id_column, geometry_column]].copy()
            if 'POP10' in gdf.columns:
                base_gdf['POP10'] = gdf['POP10']
            crs_ref = gdf.crs

        # Step name taken from the file name
        step_name = os.path.splitext(os.path.basename(file_path))[0]

        # Select variable attributes
        variable_cols = [col for col in gdf.columns if col not in fixed_columns + [geometry_column]]

        step_df = pd.DataFrame()
        step_df[id_column] = gdf[id_column]

        for col in variable_cols:
            attr_name = col.lower().strip()
            if attr_name not in seen_attributes:
                step_df[f"{step_name}_{col}"] = gdf[col]
                seen_attributes.add(attr_name)

        # Merge with base_gdf
        base_gdf = base_gdf.merge(step_df, on=id_column, how='left')
        steps_added.append(step_name)

    # Ensure the CRS
    base_gdf.set_crs(crs_ref, inplace=True)

    # Save as GeoPackage
    if not output_path.endswith('.gpkg'):
        output_path += '.gpkg'

    base_gdf.to_file(output_path, driver='GPKG', layer='merged_grid')

    print("Merge completed!")
    print(f"File saved as GeoPackage to: {output_path}")
    print(f"Steps processed: {steps_added}")
    print(f"CRS kept: {crs_ref}")
    print(f"Total unique cells: {len(base_gdf)}")

    return base_gdf

def merge_geojson2geojson(file_paths, output_path):
    """
    Merges several GeoJSON files, keeping unique attributes per step (prefixed) and removing duplicated columns.
    Only the first occurrence of attributes with identical names across steps is kept.
    Saves the result as GeoJSON.
    """
    base_gdf = None
    seen_attributes = set()
    id_column = 'id'
    fixed_columns = ['id', 'POP10']
    geometry_column = 'geometry'
    steps_added = []

    for i, file_path in enumerate(file_paths):
        gdf = gpd.read_file(file_path)

        # CRS of the first file
        if base_gdf is None:
            base_gdf = gdf[[id_column, geometry_column]].copy()
            if 'POP10' in gdf.columns:
                base_gdf['POP10'] = gdf['POP10']
            crs_ref = gdf.crs

        # Step name taken from the file name
        step_name = os.path.splitext(os.path.basename(file_path))[0]

        # Select variable attributes
        variable_cols = [col for col in gdf.columns if col not in fixed_columns + [geometry_column]]

        step_df = pd.DataFrame()
        step_df[id_column] = gdf[id_column]

        for col in variable_cols:
            attr_name = col.lower().strip()
            if attr_name not in seen_attributes:
                step_df[f"{step_name}_{col}"] = gdf[col]
                seen_attributes.add(attr_name)

        # Merge with base_gdf
        base_gdf = base_gdf.merge(step_df, on=id_column, how='left')
        steps_added.append(step_name)

    # Ensure the CRS
    base_gdf.set_crs(crs_ref, inplace=True)

    # Save as GeoJSON
    if not output_path.endswith('.geojson'):
        output_path += '.geojson'

    base_gdf.to_file(output_path, driver='GeoJSON')

    print("Merge completed!")
    print(f"File saved as GeoJSON to: {output_path}")
    print(f"Steps processed: {steps_added}")
    print(f"CRS kept: {crs_ref}")
    print(f"Total unique cells: {len(base_gdf)}")

    return base_gdf