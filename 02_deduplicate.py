"""
Step 2: find duplicates in output/stacked_records.csv and merge them.

Two records from DIFFERENT datasets are duplicates if
  1. every Ks value and the depth that both report agree (Ks +-5 %, depth +-2 cm), and
  2. at least one measurement agrees: Ks, or bulk density at the same depth when
     neither record has Ks, and
  3. they come from the same place: same first author (+-1 year), same site name,
     or coordinates within 10 km.
Each duplicate group keeps ONE row: values come from the highest-priority dataset,
and any gap is filled from the other datasets. Disagreements are logged.
Records inside one dataset are never merged (genuine replicates).

Outputs (in output/):
  peat_hydraulic_database.csv   final database
  duplicate_groups.csv          the records that were merged, with group id
  merge_conflicts.csv           values that differed between merged records
"""
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

IN_FILE = Path('output/stacked_records.csv')
OUT_DIR = Path('output')

# which dataset wins when two disagree (first = highest). Unlisted datasets rank last.
PRIORITY = ['branham_strack_2014', 'berglund_and_berglund_2010', 'boelter_1965', 'dettman_et_al_2014',
            'gnatowski', 'kechavarzi_et_al_2010', 'liu_et_al_2016', 'lewis_et_al_2012',
            'morris_et_al_2019', 'morris_2022', 'liu_lennartz_2019', 'qi_2025']

KS_COLS = ['Ks (m/s)']
KS_REL_TOL = 0.05        # relative tolerance for Ks
DEPTH_TOL = 0.02         # m
BD_TOL = 0.005           # g/cm3
MAX_KM = 10              # coordinates closer than this = same place
MAX_YEAR_DIFF = 1        # 'Berglund 2010' ~ 'Berglund 2011'
PLACEHOLDERS = {'', 'na', 'nan', 'none', 'unknown', 'unspecified', '0_unspecified'}

COLUMNS = ['Site', 'Kat']
SITE_INFO_COLS = ['Wetland type', 'Disturbance', 'Peat type', 'Tree cover', 'Climate zone']

def key(text):
    """lower-case, accent-free, alphanumeric key ('Schechenfilz (SF)' -> 'schechenfilz')"""
    if pd.isna(text):
        return ''
    s = unicodedata.normalize('NFKD', str(text).replace('ø', 'o'))
    s = ''.join(c for c in s if not unicodedata.combining(c)).lower()
    return re.sub(r'[^a-z0-9]+', ' ', re.sub(r'\([^)]*\)', ' ', s)).strip()


def author_year(ref):
    """'Price & McCarter 2008' -> ('price', 2008)"""
    if pd.isna(ref):
        return '', np.nan
    s = str(ref)
    m = re.search(r'(?<!\d)(19|20)\d{2}(?!\d)', s)
    first = re.split(r'\s*(?:&|;|,|\bet al\b)', s[:m.start()] if m else s)[0]
    return key(first), float(m.group(0)) if m else np.nan


def num(df, col):
    return pd.to_numeric(df[col], errors='coerce').to_numpy(float) if col in df else np.full(len(df), np.nan)


def find_pairs(df):
    """Return candidate duplicate pairs (i, j) with a similarity score."""
    n = len(df)
    ks = {c: num(df, c) for c in KS_COLS}
    depth, bd = num(df, 'Depth (m)'), num(df, 'Bulk density (g/cm3)')
    lat, lon = np.radians(num(df, 'Lat')), np.radians(num(df, 'Lon'))
    ds = pd.factorize(df['dataset'])[0]
    au, yr = zip(*df['Source'].map(author_year))
    au, yr = np.array(au), np.array(yr)
    site = np.array([key(s) for s in df['Site']])

    def close_ks(a, b):                       # (both present, within tolerance)
        both = ~(np.isnan(a) | np.isnan(b))
        return both, both & (np.abs(a - b) <= KS_REL_TOL * np.maximum(np.abs(a), np.abs(b)))

    out = []
    for s in range(0, n, 500):                # compare in chunks to limit memory
        e = min(s + 500, n)
        r = slice(s, e)
        ok = (np.arange(s, n)[None, :] > np.arange(s, e)[:, None]) & (ds[r, None] != ds[None, s:])

        agree, conflict = np.zeros_like(ok), np.zeros_like(ok)
        for c1 in KS_COLS:
            for c2 in KS_COLS:
                both, cl = close_ks(ks[c1][r, None], ks[c2][None, s:])
                agree |= cl
                if c1 == c2 and c1 != 'Ks (m/s)':        # h vs h and v vs v must agree
                    conflict |= both & ~cl
        both, cl = close_ks(ks['Ks (m/s)'][r, None], ks['Ks (m/s)'][None, s:])
        conflict |= both & ~cl & ~agree                  # generic Ks may match another direction

        d_both = ~(np.isnan(depth[r, None]) | np.isnan(depth[None, s:]))
        d_ok = d_both & (np.abs(depth[r, None] - depth[None, s:]) <= DEPTH_TOL)
        bd_ok = (np.abs(bd[r, None] - bd[None, s:]) <= BD_TOL) & d_ok
        anchor = agree | bd_ok
        cand = ok & ~conflict & ~(d_both & ~d_ok) & anchor
        for a, b in zip(*np.nonzero(cand)):
            i, j = s + a, s + b
            same_ref = au[i] != '' and au[i] == au[j] and (
                np.isnan(yr[i]) or np.isnan(yr[j]) or abs(yr[i] - yr[j]) <= MAX_YEAR_DIFF)
            same_site = site[i] != '' and (site[i] == site[j] or
                                           (min(len(site[i]), len(site[j])) >= 5 and
                                            (f' {site[i]} ' in f' {site[j]} ' or f' {site[j]} ' in f' {site[i]} ')))
            h = (np.sin((lat[j] - lat[i]) / 2) ** 2 +
                 np.cos(lat[i]) * np.cos(lat[j]) * np.sin((lon[j] - lon[i]) / 2) ** 2)
            near = 2 * 6371 * np.arcsin(np.sqrt(h)) <= MAX_KM if not np.isnan(h) else False
            if not (same_ref or same_site or near):
                # a record with NO site, source or coordinates cannot contradict anything:
                # accept it if Ks AND depth agree (and bulk density, when both have it)
                bare = any(au[k] == '' and site[k] == '' and np.isnan(lat[k]) for k in (i, j))
                bd_fits = np.isnan(bd[i]) or np.isnan(bd[j]) or abs(bd[i] - bd[j]) <= BD_TOL
                if not (bare and agree[a, b] and d_ok[a, b] and bd_fits):
                    continue
            # lower score = better; depth known on both sides and Ks agreeing = stronger
            score = -(2 * agree[a, b] + d_ok[a, b] + same_ref + same_site + near)
            out.append((i, j, score))
    return pd.DataFrame(out, columns=['i', 'j', 'score'])


def make_groups(pairs, df):
    """Greedy, best pairs first; a group never holds two records of the same dataset."""
    parent = list(range(len(df)))
    members = {k: {df['dataset'].iloc[k]} for k in range(len(df))}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, _ in pairs.sort_values('score', kind='mergesort').itertuples(index=False):
        a, b = find(i), find(j)
        if a != b and not members[a] & members[b]:
            parent[b] = a
            members[a] |= members[b]
    return np.array([find(k) for k in range(len(df))])


def merge(df, labels):
    rank = {d: k for k, d in enumerate(PRIORITY)}
    w = df.copy()
    w['_g'], w['_pos'] = labels, np.arange(len(w))
    w['_rank'] = w['dataset'].map(rank).fillna(len(rank))
    w = w.sort_values(['_g', '_rank', '_pos'], kind='mergesort')

    cols = [c for c in df.columns if c not in ('dataset', 'record_id', 'record_uid', 'metastudy')]
    for c in cols:                              # placeholders must not block real values
        if not pd.api.types.is_numeric_dtype(w[c]):
            w[c] = w[c].where(~w[c].astype('string').str.strip().str.lower().isin(PLACEHOLDERS), np.nan)

    g = w.groupby('_g', sort=False)
    out = g[cols].first()                       # first NON-null value in priority order
    out['datasets'] = g['dataset'].agg('; '.join)
    out['record_ids'] = g['record_uid'].agg('; '.join)
    out['n_records_merged'] = g.size()
    out['metastudy'] = g['metastudy'].agg(lambda x: '; '.join(dict.fromkeys(x.dropna())) or 'none')
    out['_pos'] = g['_pos'].first()

    # group ids, member list and conflict log for merged groups
    multi = out.index[out['n_records_merged'] > 1]
    gid = {g_: f'G{k + 1:05d}' for k, g_ in enumerate(out.loc[multi].sort_values('_pos').index)}
    out['group_id'] = out.index.map(gid)
    conflicts, rows = [], []
    for g_, sub in w[w['_g'].isin(multi)].groupby('_g', sort=False):
        rows.append(sub[['dataset', 'record_uid', 'Site', 'Source', 'Depth (m)', 'Ks (m/s)']]
                    .assign(group_id=gid[g_], is_primary=[True] + [False] * (len(sub) - 1)))
        for c in cols:
            vals = [(d, v) for d, v in zip(sub['dataset'], sub[c]) if pd.notna(v)]
            if len(vals) < 2:
                continue
            first = vals[0][1]
            diff = [(d, v) for d, v in vals[1:] if
                    (abs(v - first) > 1e-6 * max(abs(v), abs(first)) if isinstance(v, (int, float, np.number))
                     and isinstance(first, (int, float, np.number)) else key(v) != key(first))]
            if diff:
                conflicts.append({'group_id': gid[g_], 'column': c, 'chosen': f'{vals[0][0]}={first}',
                                  'others': ' | '.join(f'{d}={v}' for d, v in diff)})
    out = out.sort_values('_pos').drop(columns='_pos').reset_index(drop=True)
    return out, pd.concat(rows) if rows else pd.DataFrame(), pd.DataFrame(conflicts)


def expand_site_info(df, cols=SITE_INFO_COLS, by='Site'):
    """Give every row of a site the site-level information that only some rows have.

    A missing value (NaN or a placeholder such as 'unspecified') is filled only if all
    other rows of that site agree on ONE value. If a site has several different values
    (e.g. drained and natural parts) nothing is filled and the site is reported.
    """
    df = df.copy()
    for col in cols:
        if col not in df:
            continue
        txt = df[col].astype('string').str.strip().str.lower()
        s = df[col].where(~txt.isin(PLACEHOLDERS) & df[col].notna(), np.nan)   # placeholders -> NaN
        g = s.groupby(df[by])
        n_values, value = g.transform('nunique'), g.transform('first')
        fill = s.isna() & (n_values == 1)
        df.loc[fill, col] = value[fill]
        mixed = df.loc[s.isna() & (n_values > 1), by].nunique()
        print(f'  {col:14s} filled {int(fill.sum()):5d} rows'
              + (f' | {mixed} sites have conflicting values, left empty' if mixed else ''))
    return df


def main():
    df = pd.read_csv(IN_FILE, low_memory=False)
    
    print(f'Loaded {len(df)} records from {df["dataset"].nunique()} datasets')
    pairs = find_pairs(df)
    labels = make_groups(pairs, df)
    final, groups, conflicts = merge(df, labels)
    
    # expand the information for the same Site to all Site rows
    print('Expand site information')
    final = expand_site_info(final)
    
    # defaults, derived columns (done after merging so placeholders never hide real values)
    ks = pd.to_numeric(final['Ks (m/s)'], errors='coerce')
    final['log10 Ks (m/s)'] = np.log10(ks.where(ks > 0))
    d = pd.to_numeric(final['Depth (m)'], errors='coerce')
    final['profile id'] = ((d.diff() <= 0) | (final['Site'] != final['Site'].shift(1))).cumsum()
    
    # filters to ensure only samples with Ks mesurements and methods
    print(f'samples before KS filters: {len(final)}')
    ks_methods = ['2_piezo', '3_mod_cube','4_multi-step_outflow', '5_permeameter', '6_Ksat_instrument']
    final = final.dropna(subset=['Ks (m/s)', 'Ks method'])
    final = final.loc[df['Ks method'].isin(ks_methods)]
    print(f'samples after KS filters: {len(final)}')    
    
    # saving
    final.to_csv(OUT_DIR / 'peat_hydraulic_database.csv', index=False, encoding='utf-8-sig')
    groups.to_csv(OUT_DIR / 'duplicate_groups.csv', index=False, encoding='utf-8-sig')
    conflicts.to_csv(OUT_DIR / 'merge_conflicts.csv', index=False, encoding='utf-8-sig')
    print(f'Duplicate groups: {final["group_id"].notna().sum()} | records in: {len(df)} | '
          f'duplicates removed: {len(df) - len(final)} | records out: {len(final)}')


if __name__ == '__main__':
    main()
