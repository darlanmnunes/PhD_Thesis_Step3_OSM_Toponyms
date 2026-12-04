# Integrating Toponymic Databases: A Hybrid Approach for Enriching Official Data with Collaborative OpenStreetMap Toponyms and Street-Level Imagery

This repository contains the code, input data and main results supporting the paper ***"Integrating Toponymic Databases: A Hybrid Approach for Enriching Official Data with Collaborative OpenStreetMap Toponyms and Street-Level Imagery"*** (under review).

The work proposes an automated, open-source and hybrid workflow that combines **intrinsic indicators derived from the OpenStreetMap (OSM) edit history** with **evidence extracted from street-level imagery (SLI)** to prioritise, validate and integrate collaborative toponyms into an official geospatial database. The final product is an **Enriched Geospatial Database of Toponyms (EGDT)**.

**Interactive EGDT map:** [English](https://darlanmnunes.github.io/PhD_Thesis_Step3_OSM_Toponyms/pois_enriched_map.html) · [Português](https://darlanmnunes.github.io/PhD_Thesis_Step3_OSM_Toponyms/pois_enriched_map_pt.html)

## Aims

- Quantify, on a homogeneous statistical grid, how completely OSM features of interest are named and how they were edited over time (intrinsic quality indicators).
- Retrieve the most recent named OSM points of interest (POIs) for classes of the Brazilian topographic mapping specification (ET-EDGV) and match them with the official municipal database.
- Validate the OSM toponyms with text read from Mapillary street-level images, combining CLIP image selection, YOLOv12 text detection and Keras-OCR recognition.
- Integrate the validated toponyms into the EGDT and estimate the coverage gain over the official database.

## Workflow

![Open-source framework applying the hybrid methodology for the validation of OSM toponyms using SLI](utils/Fig1_Flowchart.png)

*Flowchart of the proposed framework.*

## Study area and data

- **Study area:** Belo Horizonte (Minas Gerais, Brazil), municipal boundary in `data/BHgeo/limite_bh.geojson`.
- **Analysis units:** IBGE statistical grid with 200 m × 200 m cells (8,652 cells, EPSG:4674), in `data/input_code1/grade_id36_bh.geojson`.
- **Collaborative data:** OSM full history accessed through the [ohsome API](https://docs.ohsome.org/ohsome-api/v1/) (period 2007-10-08 to 2025-04-06) and the [Overpass API](https://wiki.openstreetmap.org/wiki/Overpass_API).
- **Official data:** ET-EDGV layers of the municipal spatial data infrastructure (IDE-BHGeo), loaded into a local PostGIS database.
- **Street-level imagery:** Mapillary coverage tiles and image metadata ([Mapillary API](https://www.mapillary.com/developer/api-documentation)).

ET-EDGV classes analysed: `edif_ensino` (education), `edif_saude` (health), `edif_comerc_serv` (commerce and services), `edif_desenv_social` (social development), `edif_constr_lazer` (leisure buildings), `edif_pub_civil` (civil public buildings), `edif_turistica` (tourist sites), `edif_metro_ferroviaria` (metro and railway stations), `cbge_praca` (squares), `cbge_area_verde` (green areas) and `laz_campo_quadra` (sports pitches and courts).

## Pipeline

| Notebook | Stage | Main outputs |
| --- | --- | --- |
| `JN1_OsmEditHistory_GridCells_v2_paralelProcessing_local` | Intrinsic indicators per grid cell and class with the ohsome API: name ratio (step 1), contributions (step 2), name tag changes (step 4), contributors (step 5) and a four-parameter logistic fit of the feature growth curve, with its inflection point (step 6) | GeoJSON per step |
| `JN1-1_class_readjustment` | Reassigns OSM tags to the revised ET-EDGV classes (squares, green areas, pitches and courts, commerce and services) | `steps_merged_1to6_reclass` |
| `JN2_MergeGeoJSONgrids_timeMetrics_local` | Merges the step outputs into one grid and summarises the processing times | `steps_merged_1to6.gpkg` |
| `JN3_Toponyms_Retrival_APIs_Ohsome_Overpass_local` | Retrieves the latest named OSM POIs (step 7) and removes duplicates | `step7_consolidado_ohsome_filtrado.gpkg` |
| `JN4_MapillaryAPI_requests`, `JN4-1_MapillaryAPI_requests_image_metadata` | Downloads Mapillary coverage points, selects candidate images near each POI (BallTree, haversine) and refreshes their metadata | Candidate image points |
| `JN5_Mapillary_downloader_CLIP` | Ranks candidate images with CLIP (ViT-L/14) and class-specific text prompts, then downloads the matched images | CLIP matches |
| `JN6_train_Yv12_on_svt-dataset-local` | Trains and evaluates YOLOv12 for text detection (Mapillary and Street View Text datasets) | Trained weights |
| `JN7_txt_detect_Yv12-keras_ocr_local` | Detects text regions with YOLOv12 and reads them with Keras-OCR | OCR results per image |
| `JN8_sli_toponyms_correspondence_analysis` | Matches OSM and official names, computes Levenshtein similarity and the ICTVAE index, combines SLI evidence with intrinsic indicators and builds the EGDT, its summaries and the interactive map | `results/10_enriched_toponymic_database/` |
| `JN9_intrisic_toponyms_analysis` | Exploratory and spatial analysis of the intrinsic indicators (histograms, OLS, choropleth maps, Moran's I, Getis-Ord Gi*, GWR) | Figures and maps |

Reusable functions are in `src/`:

| Module | Purpose |
| --- | --- |
| `utils.py` | Logging, keep-alive thread and GeoJSON consolidation |
| `process_with_ohsome.py`, `process_with_overpass.py` | Retrieval of the latest named POIs per grid cell |
| `merge_geojsonGrids.py` | Merge of the step outputs into a single grid |
| `mapillary_api.py`, `mapillary_tile_downloader.py`, `mapillary_metadata_enricher.py` | Mapillary coverage tiles, image metadata and downloads |
| `convert_SvtDataset.py`, `train_yolov12.py` | Street View Text conversion to YOLO format and YOLOv12 training, prediction and evaluation |
| `txt_detect_Yv12_keras_ocr.py` | YOLOv12 text detection followed by Keras-OCR recognition |
| `toponyms_analysis.py` | Text normalisation, Levenshtein metrics, weighted similarity and ICTVAE |
| `check_pytorch_cuda_support.py` | Quick check of the PyTorch/CUDA set-up |
| `basemaps.py` | OpenFreeMap vector basemaps (Positron and Liberty) for the Folium maps |

## Validation criteria

- **ICTVAE** (Index of Collaborative Toponyms Validation by Accumulated Evidence) combines, for each OSM name, the best Levenshtein similarity of each word against the text read in the SLI, weighted by word length and multiplied by the share of words detected. A POI is considered validated when ICTVAE ≥ 0.30.
- **OSM and official names** are considered convergent when their normalised Levenshtein similarity is ≥ 0.70.
- **Logistic zones** (`I_onset`, `II_growth`, `III_saturation`, `Undefined`) are terciles, per class, of ζ = (days since inflection / 30) / |d|, where d is the scale parameter of the logistic fit.

## Main results

Results produced by `JN8` and stored in `results/10_enriched_toponymic_database/`:

| Indicator | Value |
| --- | --- |
| Named OSM POIs analysed | 1,627 (11 ET-EDGV classes) |
| POIs with SLI evidence | 1,174 |
| Validated by SLI (ICTVAE ≥ 0.30) | 937 |
| Below the threshold | 237 |
| Without SLI coverage | 453 |
| POIs matched to a named official record | 1,374 |
| Validated POIs that add to or correct the official database | 767 of 937 (81.9%) |
| Potential coverage gain over the official database | 1,249 POIs (+90.9%) |

![Toponym coverage in the official database and potential gain per class](results/10_enriched_toponymic_database/fig_cobertura_oficial_vs_ganho__valid__abs.png)

### Result files

| File | Content |
| --- | --- |
| `bdget.gpkg` (layer `bdget_pois`) | EGDT: one point per OSM POI with official match, SLI evidence, intrinsic indicators, scenario and recommended action |
| `gdf_base.gpkg` (layer `bdget`), `gdf_base.csv`, `gdf_base.qml` | Base table of the EGDT before the intrinsic indicators, and a QGIS style |
| `osm_pois_bhgeo.gpkg` | OSM POIs with all OSM tags and the nearest official name |
| `bdget_resumos.csv` | Summary per class (validated POIs, candidates for inclusion, names to reconcile, etc.) |
| `fig_cobertura_oficial_vs_ganho__valid__abs.png` | Official coverage versus potential gain per class |

> *BDGET* is the Portuguese acronym of the EGDT (*Base de Dados Geoespacial Enriquecida de Topônimos*). File names and attribute names were kept in their original form so that the published datasets remain consistent with the code.

### Data dictionary of the EGDT (`bdget.gpkg`)

| Attribute | Description |
| --- | --- |
| `id_celula` | Statistical grid cell ID |
| `classe` | ET-EDGV class |
| `tag`, `value` | OSM key and value used to retrieve the POI |
| `osmid`, `version`, `poi_date` | OSM ID, version and date of the latest edit |
| `poi_osm_name`, `poi_al_name` | OSM `name` and `alt_name` |
| `nome_bhgeo`, `distMin_osm_bhgeo`, `src_bhgeo_table` | Nearest official name (IDE-BHGeo), its distance in metres and source table |
| `imgID`, `captured_date_img`, `dist_m_clip`, `score_clip` | Best Mapillary image, capture date, distance to the POI and CLIP score |
| `text_sli`, `ictvae_idx`, `validated` | Text read in the SLI, ICTVAE value and validation flag (ICTVAE ≥ 0.30) |
| `sigmoid_a` to `sigmoid_d`, `sigmoid_rmse`, `sigmoid_pct_erro`, `sigmoid_fit_overflow` | Parameters, error and fit status of the logistic curve of the cell and class |
| `inflexao_data`, `dias_desde_inflexao` | Inflection date and days since inflection |
| `zeta`, `zona_log`, `burst_flag` | ζ of the cell, logistic zone and edit burst flag |
| `name_ratio`, `name_contribs`, `name_tagchange`, `name_users` | Intrinsic indicators of the cell and class |
| `val_cat` | SLI validation category: `Validated (≥30%)`, `Below threshold`, `No SLI` |
| `poi_phase`, `poi_after_inflexion`, `zeta_poi` | Position of the POI edit relative to the inflection point |
| `osm_has_name`, `sli_ok`, `sli_not_sem` | Presence flags for the OSM name, SLI validation and any SLI evidence |
| `oficial_reg`, `oficial_nome`, `sim_osm_oficial`, `nome_convergente` | Official record, official name, OSM and official similarity, convergent name (≥ 0.70) |
| `scenario_basic` | Scenario coded as OSM, SLI, official (e.g. `YES,YES,YES (divergent)`) |
| `bdget_action` | Recommended action for the EGDT |
| `precisa_enriquecimento`, `cand_inclusao_oficial`, `cand_preencher_nome_ofc`, `reconciliar_nome`, `manter_validado`, `priorizar_revisao` | Flags: needs enrichment, candidate for inclusion, candidate to fill the official name, name reconciliation, keep validated, prioritise review |

## Reproducing the analysis

1. Create a Python environment and install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

   The notebooks were run with Python 3.12 (geospatial stages) and Python 3.9 with CUDA 12.1 (YOLOv12 and Keras-OCR on an NVIDIA RTX 4090).

2. Provide the credentials, which are not versioned:
   - `configs/mapillary_token.txt`: Mapillary access token;
   - `configs/db_credentials.txt`: PostGIS connection (`DB_NAME`, `DB_USER`, `DB_PASSWORD`, `DB_HOST`, `DB_PORT`).

3. Run the notebooks in numerical order. Each notebook sets the repository root as the working directory. Intermediate results are written to `results/` and most of them are not versioned because of their size.

## Interactive map

The map is published with GitHub Pages from the `docs/` folder, in English (`pois_enriched_map.html`, the version used in the paper) and Portuguese (`pois_enriched_map_pt.html`). Each page has a button to switch language, and `docs/index.html` links to both.

Basemaps come from [OpenFreeMap](https://openfreemap.org/) (OpenStreetMap data, no API key), rendered with MapLibre GL; the *Positron* (light) and *Liberty* (OpenStreetMap style) styles can be switched in the layer control.

To regenerate the English map, run the Folium cell (v3) at the end of `JN8`; the Portuguese page is a translated copy of it (labels and categorical values only).

GitHub Pages is configured in **Settings → Pages → Build and deployment → Source: Deploy from a branch**, branch `main`, folder `/docs`.

## Licence

Code released under the [MIT Licence](LICENSE). OSM data © OpenStreetMap contributors, available under the ODbL. Mapillary images are subject to the Mapillary terms of use (CC BY-SA).

## Citation

Authors (2025). *Integrating Toponymic Databases: A Hybrid Approach for Enriching Official Data with Collaborative OpenStreetMap Toponyms and Street-Level Imagery*. Under review.
