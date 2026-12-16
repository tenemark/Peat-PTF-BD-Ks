"""
Step 1: harmonise Morris et al. 2022, Qi et al. 2025, Liu & Lennartz 2019 and the
directly digitised data into ONE stacked table. 

Output: output/stacked_records.csv  (one row per source record, tagged with 'dataset'
and 'record_id' = row number in the original file)
"""
import re
from pathlib import Path
import numpy as np
import pandas as pd

INPUT_DIR = Path('input/raw_dir')
OUT_FILE = Path('output/stacked_records.csv')

MORRIS_S1 = INPUT_DIR / 'Morris et al. 2022/Morris et al. 2022 S1.csv'
MORRIS_S2 = INPUT_DIR / 'Morris et al. 2022/Morris et al. 2022 S2.csv'
QI_FILES = [INPUT_DIR / 'Qi et al. 2025/Dataset for Hydro-physical and Carbon Properties o/Bulk density-Ks.xlsx',
            INPUT_DIR / 'Qi et al. 2025/Dataset for Hydro-physical and Carbon Properties o/Bulk density-Porosity.xlsx']
QI_SHEETS = ['northern fen', 'northern bog', 'tropical', 'permafrost']
TEICKNER_DIR = INPUT_DIR / 'Teickner_files_v1.1.0'
EXTRA_FILE = 'C:/Users/B471282/OneDrive - GEUS/peat bd-kd ptf/input/digitized.xlsx '

# ----------------------------------------------------------------- helpers
def clean_reference(ref):
    """'Aba et al., 2016' -> 'Aba et al. 2016'; removes initials/punctuation."""
    if pd.isna(ref):
        return ref
    ref = str(ref).strip().replace('_&_', ' & ')
    ref = re.sub(r'_+', ' ', ref)
    ref = re.sub(r'\band\b', '&', ref, flags=re.IGNORECASE)
    ref = re.sub(r'\bet\.?\s*al\.?', 'ETALTOKEN', ref, flags=re.IGNORECASE)
    m = re.search(r'(19|20)\d{2}', ref)
    year = m.group(0) if m else None
    ref = re.sub(r'[()\.,]', '', ref).replace('ETALTOKEN', 'et al.')
    ref = re.sub(r'\s+', ' ', ref).strip()
    authors = ref.split(year)[0].strip(',; ') if year else ref
    authors = re.sub(r"\b[A-Z](?:\s*[A-Z])?\b(?!['’])", '', authors)   # initials
    authors = re.sub(r'\s{2,}', ' ', authors).strip()
    authors = re.sub(r"\b((van|der|de|den|von|da|di|le|la))\s+([A-Z])",
                     lambda m: m.group(1).lower() + ' ' + m.group(3), authors, flags=re.IGNORECASE)
    authors = re.sub(r',\s*(?=[A-Z])', ' & ', authors)
    authors = re.sub(r'\s*&\s*&\s*', ' & ', authors).strip(' ,&')
    return f'{authors} {year}'.strip() if year else authors


def parse_depth(v):
    """Number -> float; '0-0.2' -> midpoint; anything else -> NaN."""
    if isinstance(v, (int, float, np.number)):
        return float(v)
    if isinstance(v, str):
        s = v.strip().replace('–', '-')
        try:
            if '-' in s[1:]:
                a, b = map(float, s.split('-'))
                return (a + b) / 2
            return float(s)
        except ValueError:
            return np.nan
    return np.nan


def code_label(x):
    """'4_marginal_drainage' -> 'marginal drainage'"""
    return ' '.join(x.split('_')[1:]) if isinstance(x, str) else np.nan


def tag(df, dataset, metastudy=None):
    df = df.copy()
    df['dataset'] = dataset
    if metastudy is not None:
        df['metastudy'] = metastudy
    print(f'{dataset:28s} {len(df):6d} records')
    return df

# ----------------------------------------------------------------- Morris 2022
def load_morris():
    df = pd.read_csv(MORRIS_S2, encoding='latin1')
    df = df.rename(columns={'site': 'Site', 'depth_midpoint_m': 'Depth (m)',
                            'geomean_k_directionless_m_s': 'Ks (m/s)',
                            'dry_bulk_density_g_cm3': 'Bulk density (g/cm3)',
                            'disturbance': 'Disturbance', 'trophic_type': 'Wetland type',
                            'measurement_method': 'Ks method', 'von_post': 'von Post',
                            'microform': 'Microform'})
    df['Disturbance'] = df['Disturbance'].map(code_label)
    df['Peatland type'] = df['Wetland type'].map(code_label)
    df['Climate zone'] = 'northern'
    df['Tree cover'] = df['treed'].map({'2_yes': 'forest', '1_no': 'open'})
    df['von Post'] = pd.to_numeric(df['von Post'].astype('string').str.extract(r'(\d+)')[0])

    # site names must agree with S1
    df['Site'] = df['Site'].replace({
        'Rygmossen': 'Ryggmossen', 'Saint-Charles-de-Bellechasse_bog': 'Saint-Charles-de-Bellechasse',
        'Saint-Charles-de-Bellechasse_fen': 'Saint-Charles-de-Bellechasse', 'Victor': 'Victor_Mine',
        'Puutiosuo': 'Puutiosuo_1', 'Sainte-Seraphine': 'Sainte_Seraphine',
        'Glencar_blanket_bog': 'Glencar_Blanket_Bog', 'Saulteaux_River_Fen': 'Salteaux_River_Fen',
        'Pauciflora': 'Pauciflora_Fen', 'Renard': 'Renard_Mine', 'APEX': 'Bonanza_Creek_(APEX)',
        'Royvansuo': 'Röyvänsuo'})

    s1 = pd.read_csv(MORRIS_S1, encoding='latin1').rename(columns={'Site_name': 'Site', 'Sources': 'Source'})
    s1 = s1[['Site', 'Lat', 'Lon', 'Source']]
    s1['Source'] = s1['Source'].map(clean_reference)
    # sites that share coordinates but appear under several names
    extra = {'URSA': ['URSA_(Burnt_Crow)', 'URSA_(REC)', 'URSA_(Scorcho)', 'URSA_(Prince)'],
             'Abitibi': ['Abitibi_(Saínt-Mathieu-Berry)', 'Abitibi_(La_Coupe)', 'Abitibi_(Sources_Nord)'],
             'Becancour_Region': ['Becancour_Region_(Lac_Rose_1)', 'Becancour_Region_(Lac_Rose_2)',
                                  'Becancour_Region_(Villeroy_2)', 'Becancour_Region_(Mer_Bleue)',
                                  'Becancour_Region_(Villeroy_1)']}
    for base, names in extra.items():
        row = s1[s1['Site'] == base]
        if len(row):
            s1 = pd.concat([s1, pd.DataFrame({'Site': names, 'Lat': row['Lat'].iloc[0],
                                              'Lon': row['Lon'].iloc[0], 'Source': row['Source'].iloc[0]})],
                           ignore_index=True)
    df = df.merge(s1.drop_duplicates('Site'), on='Site', how='left')

    cf = df['Site'] == 'Cors_Fochno'
    df.loc[cf & (df['Source'] == 'Baird et al. 2004'), 'Source'] = 'Baird et al. 2008'
    df.loc[cf & (df['Ks method'] == '3_mod_cube'), 'Source'] = 'Morris et al. 2019'
    if 'record_id' not in df:
        df['record_id'] = df.index + 2
    keep = ['Site', 'Lat', 'Lon', 'Depth (m)', 'Ks (m/s)', 'Bulk density (g/cm3)', 'Disturbance',
            'Peatland type', 'Source', 'Ks method', 'von Post', 'Microform', 'Tree cover',
            'Climate zone', 'record_id']
    return tag(df[keep], 'morris_2022', 'Morris et al. 2022')


# ----------------------------------------------------------------- Qi 2025
def merge_qi_files(df):
    """Samples that occur in more than one Qi file (same source, depth and bulk density)
    are put on ONE row: gaps (Ks, macroporosity, porosity, ...) are filled from the other file.
    Rows of the same file are never merged. Needs a '_file' column (0 = first file)."""
    tol_depth, tol_bd = 0.01, 0.005
    t = df[['Source', 'Depth (m)', 'Bulk density (g/cm3)', '_file']].reset_index()
    p = t.merge(t, on='Source', suffixes=('_a', '_b'))
    p = p[p['_file_a'] < p['_file_b']]
    p = p[((p['Depth (m)_a'] - p['Depth (m)_b']).abs() <= tol_depth) &
          ((p['Bulk density (g/cm3)_a'] - p['Bulk density (g/cm3)_b']).abs() <= tol_bd)]
    p = p.assign(dist=(p['Depth (m)_a'] - p['Depth (m)_b']).abs() / tol_depth +
                 (p['Bulk density (g/cm3)_a'] - p['Bulk density (g/cm3)_b']).abs() / tol_bd)
    p = p.sort_values('dist', kind='mergesort')

    n_cand = pd.concat([p['index_a'], p['index_b']]).value_counts()
    used, drop = set(), []
    fill_cols = [c for c in df.columns if c not in ('record_id', '_file')]
    for a, b in zip(p['index_a'], p['index_b']):       # best matches first, one-to-one
        if a in used or b in used:
            continue
        used |= {a, b}
        df.loc[a, fill_cols] = df.loc[a, fill_cols].combine_first(df.loc[b, fill_cols])
        df.loc[a, 'record_id'] += '+' + df.loc[b, 'record_id']
        drop.append(b)
    ambiguous = int((n_cand > 1).sum())
    print(f'  Qi: {len(drop)} samples found in more than one file and put on one row'
          + (f' ({ambiguous} rows had several candidates - check replicates)' if ambiguous else ''))
    return df.drop(index=drop)


def load_qi():
    frames = []
    for k, qi_file in enumerate(QI_FILES):
        xl = pd.ExcelFile(qi_file)
        n_before = len(frames)
        for sheet in xl.sheet_names:
            if sheet.lower() in QI_SHEETS:
                d = pd.read_excel(xl, sheet_name=sheet)
                d['source_sheet'] = sheet
                d['_file'] = k
                # file name in the id: sheet names repeat across the Qi files
                d['record_id'] = [f'{Path(qi_file).stem}:{sheet}:{i + 2}' for i in d.index]   # Excel row
                frames.append(d)
        if len(frames) == n_before:
            print(f'  WARNING: no matching sheet in {qi_file}; sheets are {xl.sheet_names}')
    df = pd.concat(frames, ignore_index=True)

    # sheets use different headers for the same thing
    for main, other in [('Lat', 'Lat.'), ('Lon', 'Lon.'),
                        ('Ks(m/s)', 'Saturated hydraulic conductivity (m/s)'),
                        ('Lits', 'Literature'), ('Bulk density (g/cm3)', 'Bulk density (g/cm³)'),
                        ('Method', ' Ks Methods'), ('log10ks', 'logks')]:
        if other in df:
            df[main] = df[main].combine_first(df[other]) if main in df else df[other]
            df = df.drop(columns=other)

    d = df['Direction'].astype('string').str.strip().str.upper().fillna('')
    df['Ks h (m/s)'] = np.where(d == 'H', df['Ks(m/s)'], np.nan)
    df['Ks v (m/s)'] = np.where(d == 'V', df['Ks(m/s)'], np.nan)

    df['Depth (m)'] = df['Depth (m)'].map(parse_depth)
    in_cm = df['Lits'].isin(['Magnusson, 1994', 'Hamamoto et al., 2016'])   # entered in cm
    df.loc[in_cm, 'Depth (m)'] /= 100
    df['Climate zone'] = df['source_sheet'].str.lower().map(
        {'tropical': 'tropical', 'northern fen': 'northern', 'northern bog': 'northern',
         'permafrost': 'permafrost'})
    df['Lits'] = df['Lits'].map(clean_reference)
    df['Ks method'] = df['Method'].map({
        'Field; Piezometer method': '2_piezo', 'Lab;  Permeameter': '5_permeameter',
        'Lab; Multi-step_outflow': '4_multi-step_outflow', 'Lab; modified cube method': '3_mod_cube',
        'Model fit': '7_model_fit', 'Field; Auger holes': '2_piezo', 'Lab; Modified cube': '3_mod_cube',
        'Field; Permeameter': '5_permeameter', 'Field;  Permeameter': '5_permeameter'})
    df = df.rename(columns={'Sites': 'Site', 'Peat type': 'Peatland type', 'Lits': 'Source',
                            'Ks(m/s)': 'Ks (m/s)', 'Drainage': 'Disturbance', 'microform': 'Microform'})
    keep = ['Site', 'Lat', 'Lon', 'Depth (m)', 'Ks (m/s)', 'Ks h (m/s)', 'Ks v (m/s)',
            'Bulk density (g/cm3)', 'Disturbance', 'Wetland type', 'Source', 'Ks method',
            'Microform', 'Climate zone', 'Porosity (%)', 'Macroporosity (%)', 'record_id', '_file']
    df = df.reindex(columns=keep).reset_index(drop=True)
    df['Site'] = df['Site'].map(lambda x: x.strip() if isinstance(x, str) else x)

    # Qi stores horizontal and vertical Ks in separate rows: combine a unique H/V pair
    is_h = df['Ks h (m/s)'].notna() & df['Ks v (m/s)'].isna()
    is_v = df['Ks v (m/s)'].notna() & df['Ks h (m/s)'].isna()
    key = ['Source', 'Site', 'Lat', 'Lon', 'Depth (m)', 'Bulk density (g/cm3)', 'Disturbance',
           'Wetland type', 'Ks method', 'Microform', 'Climate zone']
    drop = []
    for _, g in df[is_h | is_v].groupby(key, dropna=False):
        h, v = g.index[is_h[g.index]], g.index[is_v[g.index]]
        if len(h) == 1 and len(v) == 1:
            df.loc[h[0], 'Ks v (m/s)'] = df.loc[v[0], 'Ks v (m/s)']
            df.loc[h[0], 'record_id'] += '+' + df.loc[v[0], 'record_id']
            drop.append(v[0])
    print(f'  Qi: combined {len(drop)} horizontal/vertical pairs')
    df = df.drop(index=drop)

    # geometric mean of Kh and Kv, as in Morris (for two values this is sqrt(Kh * Kv))
    both = df['Ks h (m/s)'].notna() & df['Ks v (m/s)'].notna()
    df.loc[both, 'Ks (m/s)'] = np.sqrt(df.loc[both, 'Ks h (m/s)'] * df.loc[both, 'Ks v (m/s)'])
    df = df.drop(columns=['Ks h (m/s)', 'Ks v (m/s)'])

    # samples repeated in the two Qi files -> one row with Ks AND macroporosity
    df = merge_qi_files(df).drop(columns='_file')
    df.dropna(subset=['Ks (m/s)'], inplace=True)
    
    # remove Kechavazi and Gnatowski
    df = df.loc[~df['Source'].isin(['Gnatowski et al. 2010', 'Kechavarzi et al. 2010'])]
    print(f'  Qi: {len(df)} samples after Gnatowski and Kechavarzi dropped')
    return tag(df, 'qi_2025', 'Qi et al. 2025')


def load_teickner():
    # Load tables
    samples = pd.read_csv(TEICKNER_DIR  / "pmird_as_csv/samples.csv")
    data = pd.read_csv(TEICKNER_DIR / "pmird_as_csv/data.csv")
    data_to_samples = pd.read_csv(TEICKNER_DIR  / "pmird_as_csv/data_to_samples.csv")
    datasets = pd.read_csv(TEICKNER_DIR / "pmird_as_csv/datasets.csv")
    datasets["bibkey"] = (datasets["reference_publication"].str.extract(r"@\w+\{([^,]+)", expand=False))

    columns = ['id_measurement', 'comments_measurements',
               "bulk_density", 'hydraulic_conductivity',
               'porosity', 'macroporosity']
    ks = data[columns].dropna(subset=['id_measurement','hydraulic_conductivity'])

    # link mneasurements to samples
    ks = ks.merge(data_to_samples,
        on="id_measurement", how="left")
    ks = ks.merge(samples,
        on="id_sample", how="left")
    ks = ks.merge(datasets,
        on="id_dataset", how="left")

    # Standardize
    ks['Ks (m/s)'] = ks['hydraulic_conductivity'] / 100 / 3600
    ks['Depth (m)'] = (ks['sample_depth_lower'] + ks['sample_depth_lower'])/2/100
    ks.rename({'sampling_latitude': 'Lat', 'sampling_longitude': 'Lon',
                "bulk_density": 'Bulk density (g/cm3)',
                'macroporosity': 'Macroporosity (%)',  'porosity': 'Porosity (%)',
                'core_label': 'Sample name', 'bibkey': 'Source'}, inplace=True, axis=1)
    ks['Macroporosity (%)'] = ks['Macroporosity (%)']*100
    ks[['Wetland type', 'Peat substrate', 'Disturbance']] = (ks['sample_type2'].str.split('_', expand=True))
    mask = ks['Peat substrate'].isin(['Sedge', 'Sphagnum', 'Wood'])
    ks.loc[~mask, 'Peat substrate'] = None
    mask = ks['Wetland type'].isin(['N', np.nan, 'NA'])
    ks.loc[mask, 'Wetland type'] = None
    ks['Peatland type'] = ks['Wetland type'].str.lower()
    ks['Disturbance'] = ks['Disturbance'].replace({'undrained': 'natural', 'cultivated': 'drained', 'NA': None})
    ks['metastudy'] = 'Liu & Lennartz 2019'
    ks['Source'] = None
    if 'record_id' not in ks:
        ks['record_id'] = ks['id_measurement'].copy()
    keep = ['Depth (m)', 'Ks (m/s)', 'Bulk density (g/cm3)', 'Disturbance', 'Peat substrate',
            'Peatland type', 'Source', 'Macroporosity (%)', 'Lat', 'Lon', 'record_id',]
    return tag(ks.reindex(columns=keep), 'liu_lennartz_2019', 'Liu and Lennartz 2019')


def load_extra_data():
    df = pd.read_excel(EXTRA_FILE, sheet_name='Sheet1')
    keep = ['Source', 'Lat', 'Lon', 'Site', 'Depth (m)', 'Ks (m/s)',
           'Bulk density (g/cm3)', 'Porosity (%)', 'Macroporosity (%)', 'von Post',
           'Ks method', 'Peatland type', 'Disturbance', 'Peat substrate']
    
    return tag(df[keep], 'new_2026', 'This study')
# ----------------------------------------------------------------- stack + clean
def main():
    df = pd.concat([load_morris(), load_qi(), load_teickner(), load_extra_data()], # 
                   ignore_index=True)

    # strip whitespace in text columns ('natural ' etc.)
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].map(lambda x: x.strip() if isinstance(x, str) else x)
    for c in ['Lat', 'Lon', 'Depth (m)', 'Ks (m/s)',
              'Bulk density (g/cm3)', 'Porosity (%)', 'Macroporosity', 'von Post']:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors='coerce')

    # common vocabulary
    df['Disturbance'] = df['Disturbance'].str.lower().replace({
        'unknown': 'unspecified', 'unkown': 'unspecified', 'dried': 'drained',
        'drained restored': 'rewetted', 'wetted': 'rewetted', 'pristine': 'natural'})
    df['Peatland type'] = df['Peatland type'].str.lower().replace({'bog': 'raised bog'})

    df['Site'] = df['Site'].replace({
        'Strumpshaw  Fen': 'Strumpshaw_Fen', 'Zarnekow': 'Zarnekow (ZA)',
        'Spreewald': 'Spreewald (SW)',
        'the Saint-Charles-deBellechasse peatland': 'Saint-Charles-de-Bellechasse',
        'Saint-Charles-deBellechasse': 'Saint-Charles-de-Bellechasse',
        'Saint-Charles-de-Bellechasse peatland': 'Saint-Charles-de-Bellechasse'})

    # manual corrections from the original script: (conditions, new values)
    # the explanation for these assumptions are found in ./input/extra_information_documentation.txt
    rules = [
        ({'Source': 'Bourgault et al. 2018'}, {'Peat substrate': 'Sphagnum', 'Disturbance': 'natural'}),
        ({'Source': 'Morris et al. 2019'}, {'Peat substrate': 'Sphagnum'}),
        ({'Source': 'Branham & Strack 2014'}, {'Peat substrate': 'Sphagnum'}),   
        ({'Source': 'Surridge et al. 2005'}, {'Peat substrate': 'Woody'}),
        ({'Source': 'Lewis et al. 2012'}, {'Peat substrate': 'Sphagnum'}),
        ({'Site': 'Poplar_Fen'}, {'Peat substrate': 'Woody'}),  # Goetz and Price    
        ({'Source': 'Berglund & Berglund 2011'}, {'Peat substrate': 'Sedge', 'Tree cover': 'open'}),
        ({'Source': 'Liu et al. 2016'}, {'Peat substrate': 'Sedge', 'Tree cover': 'open'}),
        ({'Source': 'Wang et al. 2024'}, {'Peat substrate': 'Sedge', 'Tree cover': 'open'}),
        ({'Site': 'Zarnekow (ZA)'}, {'Peat substrate': 'Sedge', 'Tree cover': 'open'}),  # Dettman et al. 2014, Table 1
        ({'Site': 'Spreewald (SW)'}, {'Peat substrate': None, 'Tree cover': 'forest'}),  # Dettman et al. 2014, Table 1
        ({'Site': 'Schechenfilz'}, {'Peat substrate': 'Sphagnum', 'Tree cover': 'open'}),  # Dettman et al. 2014, Table 1
        ({'Site': 'Anklam'}, {'Peat substrate': 'Sedge', 'Tree cover': 'open'}),  # Dettman et al. 2014, Table 1
        ({'Source': 'Sherwood et al. 2013'}, {'Ks method': '3_mod_cube',}),        
        ({'Source': 'Chason & Siegel 1986'}, {'Ks method': '2_piezo'}),
    ]
    for cond, new in rules:
        m = pd.Series(True, index=df.index)
        for col, val in cond.items():
            m &= df[col] == val
        for col, val in new.items():
            if col not in df:
                df[col] = np.nan
            df.loc[m, col] = val

    # Sherwood et al. 2013: von Post = median from their Fig. 1
    tables = {'drained': {0.05: 5, 0.15: 7, 0.25: 8, 0.35: 8},
              'natural': {0.05: 1, 0.15: 4, 0.25: 7, 0.35: 8}}
    for dist, tab in tables.items():
        m = (df['Source'] == 'Sherwood et al. 2013') & (df['Disturbance'] == dist)
        df.loc[m, 'von Post'] = df.loc[m, 'Depth (m)'].round(3).map(tab)

    # Berglund & Berglund 2012 von Post scores as lower value listed in their Table 2
    tables = {'Majnegården': {0.05: 7, 0.15: 7, 0.25: 3, 0.35: 1, 0.45: 1},
              'Örke': {0.05: 9, 0.15: 9, 0.25: 9, 0.35: 8, 0.45: 8}}
    for site, tab in tables.items():
        m = (df['Source'] == 'Berglund & Berglund 2011') & (df['Site'] == site)
        df.loc[m, 'von Post'] = df.loc[m, 'Depth (m)'].map(tab)
        
    # Final clean up
    df['record_uid'] = df['dataset'] + ':' + df['record_id'].astype(str)
    OUT_FILE.parent.mkdir(exist_ok=True)
    col_order = ['Site', 'Lat', 'Lon', 'Source', 
                 'Depth (m)', 'Ks (m/s)', 'Bulk density (g/cm3)', 'Porosity (%)',
                 'Macroporosity (%)', 'von Post', 'Ks method', 
                 'Peatland type','Disturbance', 'Peat substrate',
                 'Tree cover', 'Climate zone', 'Microform',
                 'metastudy', 'record_id', 'dataset','record_uid']
    df = df[col_order].copy()    
    df.to_csv(OUT_FILE, index=False, encoding='utf-8-sig')
    print(f'\nWrote {len(df)} records to {OUT_FILE}')


if __name__ == '__main__':
    main()