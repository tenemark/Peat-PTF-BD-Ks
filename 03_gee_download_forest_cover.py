# -*- coding: utf-8 -*-
"""
Created on Fri Aug 14 08:49:50 2026

@author: B471282
"""

# 0. IMPORTS & CONFIGURATION
import ee
import pandas as pd
import numpy as np

# Configuration
CSV_PATH = './output/peat_hydraulic_database.csv'
ID_COL   = 'Site'
YEAR = 2020
OUTPUT_CSV = './output/peat_hydraulic_database_gee.csv'


# 1. INITIALIZE EARTH ENGINE
ee.Authenticate()
ee.Initialize()

# 2. LOAD POINTS
# Only Sample name + geometry are sent to Earth Engine.
df = pd.read_csv(CSV_PATH,)


# Make coordinates numeric
df['Lon'] = pd.to_numeric(df['Lon'], errors='coerce')
df['Lat'] = pd.to_numeric(df['Lat'], errors='coerce')

# Remove rows without coordinates or sample name
df = df.dropna(subset=[ID_COL, 'Lon', 'Lat']).copy()
df['_point_id'] = np.arange(len(df), dtype=int)  # Unique internal point ID

# 3. CREATE EARTH ENGINE POINTS
features = []

for _, row in df.iterrows():
    feature = ee.Feature(
        ee.Geometry.Point([float(row['Lon']), float(row['Lat'])]),
        {'point_id': int(row['_point_id']),
         'Sample_name': str(row[ID_COL])})
    features.append(feature)

points = ee.FeatureCollection(features)
print('Number of points:', points.size().getInfo())

# 4. JRC GLOBAL FOREST COVER 2020
# Dataset: JRC/GFC2020/V3
# Native resolution: 10 m
#
# Map:
#   1 = Forest
#
# We create:
#   jrc_forest
#       1 = Forest
#       0 = not forest / masked
#
#   jrc_valid
#       1 = original JRC pixel has data
#       0 = original JRC pixel was masked
# IMPORTANT:
# jrc_forest = 0 AND jrc_valid = 1 means a valid non-forest pixel.
# jrc_forest = 0 AND jrc_valid = 0 means NO DATA.
print('Preparing JRC...')
jrc_raw = (ee.Image('JRC/GFC2020/V3').select('Map').rename('jrc_forest'))

# Original mask
jrc_valid = (jrc_raw.mask().rename('jrc_valid').unmask(0))

# Replace masked forest value with 0,
# but retain the original validity as a separate band.
jrc_image = ee.Image.cat([jrc_raw.unmask(0), jrc_valid])

# 5. JAXA ALOS PALSAR FNF4
# Dataset: JAXA/ALOS/PALSAR/YEARLY/FNF4
# Native resolution: 25 m
#
# fnf:
#   1 = Dense Forest
#   2 = Non-dense Forest
#   3 = Non-Forest
#   4 = Water
#
# We ALSO retain:
#
#   palsar_valid
#
# so that no-data is not confused with Non-Forest.

print('Preparing PALSAR...')

palsar_raw = (
    ee.ImageCollection('JAXA/ALOS/PALSAR/YEARLY/FNF4')
    .filterDate( f'{YEAR}-01-01', f'{YEAR + 1}-01-01')
    .select('fnf').first().rename('palsar_fnf'))

palsar_valid = (palsar_raw.mask().rename('palsar_valid').unmask(0))
palsar_image = ee.Image.cat([palsar_raw.unmask(0), palsar_valid])

# 6. NASA / ORNL GLOBAL FOREST CLASSIFICATION 2020
# Dataset: NASA/ORNL/global_forest_classification_2020/V1
#
# Native resolution: 30 m
#
# classification:
#
#   1 = Primary Forest
#   2 = Young Secondary Forest
#   3 = Old Secondary Forest
#
# This product only contains forest classes.
#
# Therefore:
#
#   classification = 1/2/3
#       = classified forest
#
#   classification = 0 + forestclass_valid = 0
#       = no-data / outside the classified forest layer
#
# We DO NOT call the latter "non-forest", because this product is
# specifically a forest classification rather than a binary
# forest/non-forest map.

print('Preparing Global Forest Classification...')

forestclass_raw = (
    ee.ImageCollection(
        'NASA/ORNL/global_forest_classification_2020/V1')
    .first().select('classification').rename('forestclass'))

forestclass_valid = (forestclass_raw.mask().rename('forestclass_valid').unmask(0)
)
forestclass_image = ee.Image.cat([forestclass_raw.unmask(0), forestclass_valid])

# 7. HANSEN GLOBAL FOREST CHANGE
# Current catalog version: UMD/hansen/global_forest_change_2025_v1_13
# Native resolution: ~30.92 m
#
# Download:
#   treecover2000
#   lossyear
#   datamask
# datamask:
#
#   0 = No data
#   1 = Mapped land surface
#   2 = Permanent water

print('Preparing Hansen...')
hansen = (ee.Image('UMD/hansen/global_forest_change_2025_v1_13')
    .select(['treecover2000', 'lossyear', 'datamask'])
    .rename(['hansen_treecover2000','hansen_lossyear', 'hansen_datamask']))

# 8. DYNAMIC WORLD 2020
# Dataset: GOOGLE/DYNAMICWORLD/V1
# Native resolution: 10 m
# Dynamic World provides:
#   water
#   trees
#   grass
#   flooded_vegetation
#   crops
#   shrub_and_scrub
#   built
#   bare
#   snow_and_ice
#   label
#
# Because Dynamic World contains multiple images per year, we create a
# 2020 annual median of the probability bands.
#
# We retain ALL probabilities rather than thresholding anything.
#
# We also calculate:
#
#   dw_valid
#
# = number of valid Dynamic World observations contributing to the
# annual median at the point.
#
# Therefore:
#
#   dw_valid > 0 = data available
#   dw_valid = 0  = no Dynamic World observation
#
# ─────────────────────────────────────────────────────────────────────────────

print('Preparing Dynamic World...')


dw_collection = (
    ee.ImageCollection(
        'GOOGLE/DYNAMICWORLD/V1'
    )
    .filterDate(
        f'{YEAR}-01-01',
        f'{YEAR + 1}-01-01'
    )
)


dw_probability_bands = [
    'water',
    'trees',
    'grass',
    'flooded_vegetation',
    'crops',
    'shrub_and_scrub',
    'built',
    'bare',
    'snow_and_ice'
]


# Annual median probabilities
dw_probability = (
    dw_collection
    .select(dw_probability_bands)
    .median()
    .rename([
        'dw_water',
        'dw_trees',
        'dw_grass',
        'dw_flooded_vegetation',
        'dw_crops',
        'dw_shrub_and_scrub',
        'dw_built',
        'dw_bare',
        'dw_snow_ice'
    ])
)


# Number of observations contributing to the annual product
dw_valid = (dw_collection .select('trees').count().rename('dw_valid'))

# Create annual label from the maximum annual-median probability.
#
# This is NOT a threshold.
#
# 0 = water
# 1 = trees
# 2 = grass
# 3 = flooded vegetation
# 4 = crops
# 5 = shrub/scrub
# 6 = built
# 7 = bare
# 8 = snow/ice
#
dw_label = (dw_probability.toArray().arrayArgmax().arrayGet([0]).rename('dw_label'))
dw_image = ee.Image.cat([dw_probability, dw_label, dw_valid])

# 9. ESA CCI ABOVE-GROUND BIOMASS 2020
# Dataset:
# ESA/CCI/Above_Ground_Biomass/V6_0/2020
# Native resolution: 100 m
# agb:
#   Mg/ha
# agb_sd:
#   standard deviation / uncertainty

print('Preparing ESA AGB...')
agb = (
    ee.Image(f'ESA/CCI/Above_Ground_Biomass/V6_0/{YEAR}')
    .select(['agb', 'agb_sd'])
    .rename(['agb_mg_ha', 'agb_sd_mg_ha']))

agb_valid = (agb.select('agb_mg_ha').mask().rename('agb_valid').unmask(0))

agb_image = ee.Image.cat([agb.unmask(0), agb_valid])

# 10. SAMPLE EACH DATASET
# We use reduceRegions separately because the datasets have different
# native spatial resolutions.
print('Sampling JRC...')
jrc_samples = jrc_image.reduceRegions(collection=points, reducer=ee.Reducer.first(), scale=10)

print('Sampling PALSAR...')
palsar_samples = palsar_image.reduceRegions(collection=points, reducer=ee.Reducer.first(), scale=25)

print('Sampling Global Forest Classification...')
forestclass_samples = forestclass_image.reduceRegions(collection=points, reducer=ee.Reducer.first(), scale=30)

print('Sampling Hansen...')
hansen_samples = hansen.reduceRegions(collection=points, reducer=ee.Reducer.first(), scale=30)

print('Sampling Dynamic World...')
dw_samples = dw_image.reduceRegions(collection=points, reducer=ee.Reducer.first(), scale=10)

print('Sampling ESA AGB...')
agb_samples = agb_image.reduceRegions(collection=points, reducer=ee.Reducer.first(), scale=100)

# 11. DOWNLOAD RESULTS
print('Downloading JRC...')
jrc_info = jrc_samples.getInfo()

print('Downloading PALSAR...')
palsar_info = palsar_samples.getInfo()

print('Downloading Global Forest Classification...')
forestclass_info = forestclass_samples.getInfo()

print('Downloading Hansen...')
hansen_info = hansen_samples.getInfo()

print('Downloading Dynamic World...')
dw_info = dw_samples.getInfo()

print('Downloading ESA AGB...')
agb_info = agb_samples.getInfo()

# 12. CONVERT EE RESULTS TO DATAFRAMES

def ee_features_to_df(info):
    records = [feature['properties'] for feature in info['features']]
    return pd.DataFrame(records)


jrc_df = ee_features_to_df(jrc_info)
palsar_df = ee_features_to_df(palsar_info)
forestclass_df = ee_features_to_df(forestclass_info)
hansen_df = ee_features_to_df(hansen_info)
dw_df = ee_features_to_df(dw_info)
agb_df = ee_features_to_df(agb_info)

# 13. PRINT COLUMNS FOR DEBUGGING
print()
print('JRC:')
print(jrc_df.columns.tolist())

print()
print('PALSAR:')
print(palsar_df.columns.tolist())

print()
print('Global Forest Classification:')
print(forestclass_df.columns.tolist())

print()
print('Hansen:')
print(hansen_df.columns.tolist())

print()
print('Dynamic World:')
print(dw_df.columns.tolist())

print()
print('ESA AGB:')
print(agb_df.columns.tolist())


# ─────────────────────────────────────────────────────────────────────────────
# 14. MERGE EVERYTHING BACK TO ORIGINAL DATAFRAME
output_df = df.copy()

# JRC
if not jrc_df.empty:

    output_df = output_df.merge(
        jrc_df[['point_id',
                'jrc_forest',
                'jrc_valid']],
        left_on='_point_id', right_on='point_id', how='left')
    output_df = output_df.drop(columns=['point_id'] )

# PALSAR
if not palsar_df.empty:

    output_df = output_df.merge(
        palsar_df[['point_id',
                   'palsar_fnf',
                   'palsar_valid']],
        left_on='_point_id', right_on='point_id' ,how='left')
    output_df = output_df.drop(columns=['point_id'])

# GLOBAL FOREST CLASSIFICATION
if not forestclass_df.empty:
    output_df = output_df.merge(
        forestclass_df[['point_id',
                        'forestclass',
                        'forestclass_valid']],
        left_on='_point_id', right_on='point_id', how='left')
    output_df = output_df.drop(columns=['point_id'])

# HANSEN
if not hansen_df.empty:
    output_df = output_df.merge(
        hansen_df[['point_id',
                   'hansen_treecover2000',
                   'hansen_lossyear',
                   'hansen_datamask']],
        left_on='_point_id', right_on='point_id',how='left')
    output_df = output_df.drop(columns=['point_id'])

# DYNAMIC WORLD
if not dw_df.empty:
    dw_columns = [
        'point_id',
        'dw_water',
        'dw_trees',
        'dw_grass',
        'dw_flooded_vegetation',
        'dw_crops',
        'dw_shrub_and_scrub',
        'dw_built',
        'dw_bare',
        'dw_snow_ice',
        'dw_label',
        'dw_valid']

    output_df = output_df.merge(dw_df[dw_columns], left_on='_point_id', right_on='point_id', how='left')
    output_df = output_df.drop(columns=['point_id'])

# ESA AGB
if not agb_df.empty:

    output_df = output_df.merge(
        agb_df[['point_id', 'agb_mg_ha', 'agb_sd_mg_ha','agb_valid']],
        left_on='_point_id', right_on='point_id', how='left')
    output_df = output_df.drop(columns=['point_id'])

# 15. REMOVE INTERNAL ID
output_df = output_df.drop(columns=['_point_id'])

# 16. SAVE
output_df.to_csv(  OUTPUT_CSV, index=False)

print()
print('==============================================')
print('Finished')
print('==============================================')
print(f'Year: {YEAR}')
print(f'Input points: {len(df)}')
print(f'Output points: {len(output_df)}')
print(f'Output file: {OUTPUT_CSV}')