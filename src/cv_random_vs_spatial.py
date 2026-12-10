"""Does random cross-validation fool us? Random vs spatial vs time-based evaluation of the fire-risk model.

Same table as train_risk_v2.py (5 km cells x month, June-November, with weather, vegetation, terrain).
The same Random Forest is scored three ways:
  1. Random 5-fold: rows shuffled, so a cell's other months and years sit in the training set (optimistic).
  2. Spatial 5-fold: one block per MERRA-2 weather cell, whole blocks held out (unseen places).
  3. Time split: train up to 2021, test 2022-2025 (unseen years).
The gap between (1) and (2)/(3) is how much a random split flatters the model.
Run from the project root:  python src/cv_random_vs_spatial.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.path import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold

from fetch_mcd64a1 import pixel_to_latlon

GEOJSON = "data/tunisia_governorates.geojson"
VIIRS = "data/fires_tunisia_viirs_clean.csv"
MERRA = "data/merra2_tunisia_monthly.csv"
VEG_DIR = "data/vegetation"
OUT_CSV, OUT_PNG = "outputs/cv_random_vs_spatial.csv", "outputs/cv_random_vs_spatial.png"

REGION = ["Bizerte", "Béja", "Jendouba", "El Kef", "Siliana", "Kasserine",
          "Nabeul", "Zaghouan", "Manouba", "Ariana", "Ben Arous", "Tunis"]
CELL = 0.05
FIRST_YEAR, LAST_YEAR, TRAIN_END = 2012, 2025, 2021
MONTHS = [6, 7, 8, 9, 10, 11]
PRE_COMPOSITE = {6: 129, 7: 161, 8: 193, 9: 225, 10: 257, 11: 289}     # composite finished before the month starts
BLOCK_DEG = 0.5                                                          # spatial blocks of about 55 km
SEEDS = [0, 1, 2]

BASE = ["month_sin", "month_cos", "lat", "lon", "hist_years_cell", "hist_same_month", "hist_neighbours"]
WEATHER = ["temp_c", "humidity", "wind", "rain_mm_day", "rain_prev3m", "soil_root", "soil_top", "lai", "temp_anom", "soil_anom"]
VEG = ["ndvi_pre", "ndvi_anom", "mir_pre", "nbr_pre"]
TERRAIN = ["elev", "relief", "slope", "southness"]      # used when data/terrain_1km.npz exists (src/fetch_terrain.py)
TERRAIN_FILE = "data/terrain_1km.npz"
os.makedirs("outputs", exist_ok=True)

# ---- 1. Region, grid, fire table (same as train_weather.py) --------------------------------
with open(GEOJSON, encoding="utf-8") as f:
    gj = json.load(f)
polys = []
for ft in gj["features"]:
    if ft["properties"].get("shapeName") in REGION:
        g = ft["geometry"]
        parts = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        polys += [np.asarray(p[0])[:, :2] for p in parts]
if not polys:
    raise SystemExit("Region names not found in the boundaries file.")
allpts = np.vstack(polys)
lon0, lon1, lat0, lat1 = allpts[:, 0].min(), allpts[:, 0].max(), allpts[:, 1].min(), allpts[:, 1].max()
nx, ny = int(np.ceil((lon1 - lon0) / CELL)), int(np.ceil((lat1 - lat0) / CELL))
cx, cy = lon0 + (np.arange(nx) + 0.5) * CELL, lat0 + (np.arange(ny) + 0.5) * CELL
gx, gy = np.meshgrid(cx, cy)
centres = np.column_stack([gx.ravel(), gy.ravel()])
mask = np.zeros(len(centres), dtype=bool)
for p in polys:
    mask |= Path(p).contains_points(centres)
iy_sel, ix_sel = np.nonzero(mask.reshape(ny, nx))
n_cells = len(iy_sel)

NY = LAST_YEAR - FIRST_YEAR + 1
v = pd.read_csv(VIIRS, parse_dates=["acq_date"])
v = v[(v["acq_date"].dt.year >= FIRST_YEAR) & (v["acq_date"].dt.year <= LAST_YEAR)]
ix = np.floor((v["longitude"].to_numpy() - lon0) / CELL).astype(int)
iy = np.floor((v["latitude"].to_numpy() - lat0) / CELL).astype(int)
ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
fire = np.zeros((ny, nx, NY, 12), dtype=np.uint8)
fire[iy[ok], ix[ok], (v["acq_date"].dt.year.to_numpy() - FIRST_YEAR)[ok], (v["acq_date"].dt.month.to_numpy() - 1)[ok]] = 1
any_year = fire.max(axis=3).astype(int)
cum_before = np.cumsum(any_year, axis=2) - any_year
cum_month_before = np.cumsum(fire.astype(int), axis=2) - fire


def neighbour_sum(a):
    p = np.pad(a, [(1, 1), (1, 1)] + [(0, 0)] * (a.ndim - 2))
    out = np.zeros(a.shape, dtype=float)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                out += p[1 + dy:1 + dy + a.shape[0], 1 + dx:1 + dx + a.shape[1]]
    return out


nb_before = neighbour_sum(cum_before)
shape = (n_cells, NY, 12)
years = np.arange(FIRST_YEAR, LAST_YEAR + 1)
table = pd.DataFrame({
    "year": np.broadcast_to(years[None, :, None], shape).ravel(),
    "month": np.broadcast_to(np.arange(1, 13)[None, None, :], shape).ravel(),
    "lat": np.broadcast_to(cy[iy_sel][:, None, None], shape).ravel(),
    "lon": np.broadcast_to(cx[ix_sel][:, None, None], shape).ravel(),
    "hist_years_cell": np.broadcast_to(cum_before[iy_sel, ix_sel][:, :, None], shape).ravel(),
    "hist_same_month": cum_month_before[iy_sel, ix_sel].ravel(),
    "hist_neighbours": np.broadcast_to(nb_before[iy_sel, ix_sel][:, :, None], shape).ravel(),
    "fire": fire[iy_sel, ix_sel].ravel(),
})
table["month_sin"] = np.sin(2 * np.pi * table["month"] / 12)
table["month_cos"] = np.cos(2 * np.pi * table["month"] / 12)

# ---- 2. MERRA-2 weather (same as train_weather.py) -----------------------------------------
w = pd.read_csv(MERRA).sort_values(["lat", "lon", "year", "month"]).reset_index(drop=True)
w["temp_c"] = w["T2M"] - 273.15
w["humidity"] = w["QV2M"] * 1000
w["wind"] = np.hypot(w["U10M"], w["V10M"])
w["rain_mm_day"] = w["PRECTOTCORR"] * 86400
w["rain_prev3m"] = w.groupby(["lat", "lon"])["rain_mm_day"].transform(lambda s: s.shift(1).rolling(3).sum())
w["soil_root"], w["soil_top"], w["lai"] = w["GWETROOT"], w["GWETTOP"], w["LAI"]
clim = w[w["year"].between(FIRST_YEAR, TRAIN_END)].groupby(["lat", "lon", "month"])[["temp_c", "soil_root"]].mean()
clim.columns = ["temp_clim", "soil_clim"]
w = w.join(clim, on=["lat", "lon", "month"])
w["temp_anom"], w["soil_anom"] = w["temp_c"] - w["temp_clim"], w["soil_root"] - w["soil_clim"]
pts = w[["lat", "lon"]].drop_duplicates().reset_index(drop=True)
d = (cy[iy_sel][:, None] - pts["lat"].to_numpy()[None, :]) ** 2 + \
    ((cx[ix_sel][:, None] - pts["lon"].to_numpy()[None, :]) * np.cos(np.radians(36))) ** 2
nearest = d.argmin(axis=1)
cell_key = pd.DataFrame({"lat": cy[iy_sel], "lon": cx[ix_sel],
                         "m_lat": pts["lat"].to_numpy()[nearest], "m_lon": pts["lon"].to_numpy()[nearest]})
table = table.merge(cell_key, on=["lat", "lon"], how="left")
table = table.merge(w[["lat", "lon", "year", "month"] + WEATHER].rename(columns={"lat": "m_lat", "lon": "m_lon"}),
                    on=["m_lat", "m_lon", "year", "month"], how="left")
table[WEATHER] = table[WEATHER].fillna(table[WEATHER].median())

# ---- 3. Vegetation features: average the 500 m pixels inside every 5 km cell ---------------
first = np.load(os.path.join(VEG_DIR, sorted(f for f in os.listdir(VEG_DIR) if f.startswith("veg_"))[0]))
r0, r1, c0, c1 = [int(a) for a in first["window"]]
plat, plon = pixel_to_latlon(*np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij"))
pix_ix = np.floor((plon - lon0) / CELL).astype(int)
pix_iy = np.floor((plat - lat0) / CELL).astype(int)
inside = (pix_ix >= 0) & (pix_ix < nx) & (pix_iy >= 0) & (pix_iy < ny)
flat = np.where(inside, pix_iy * nx + pix_ix, 0)
sel_flat = iy_sel * nx + ix_sel


def cell_mean(values, valid):
    m = valid & inside
    num = np.bincount(flat[m], weights=values[m], minlength=nx * ny)
    cnt = np.bincount(flat[m], minlength=nx * ny)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(cnt >= 5, num / cnt, np.nan)
    return out[sel_flat]


ndvi_a = np.full(shape, np.nan, np.float32)
mir_a = np.full(shape, np.nan, np.float32)
nbr_a = np.full(shape, np.nan, np.float32)
n_found = 0
for yi, y in enumerate(years):
    for m, doy in PRE_COMPOSITE.items():
        p = os.path.join(VEG_DIR, f"veg_{y}{doy:03d}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        good = (z["ndvi"] > -3000) & (z["red"] > -1000) & (z["nir"] > -1000) & (z["mir"] > -1000)
        nir, mir = z["nir"] * 1e-4, z["mir"] * 1e-4
        ndvi_a[:, yi, m - 1] = cell_mean(z["ndvi"] * 1e-4, good)
        mir_a[:, yi, m - 1] = cell_mean(mir, good)
        nbr_a[:, yi, m - 1] = cell_mean((nir - mir) / np.maximum(nir + mir, 1e-6), good)
        n_found += 1
print(f"Region: {n_cells:,} cells | vegetation composites used: {n_found} of {len(years) * len(MONTHS)}")
tr_idx = (years <= TRAIN_END)
ndvi_clim = np.nanmean(ndvi_a[:, tr_idx, :], axis=1, keepdims=True)           # training years only
table["ndvi_pre"] = ndvi_a.ravel()
table["ndvi_anom"] = (ndvi_a - ndvi_clim).ravel()
table["mir_pre"] = mir_a.ravel()
table["nbr_pre"] = nbr_a.ravel()

# ---- 3b. Terrain features (optional): average the 1 km blocks inside every 5 km cell --------
use_terrain = os.path.exists(TERRAIN_FILE)
if use_terrain:
    t = np.load(TERRAIN_FILE)
    step = float(t["step"])
    nr, nc = t["elev"].shape
    tlon, tlat = np.meshgrid(float(t["lon_left"]) + (np.arange(nc) + 0.5) * step,
                             float(t["lat_top"]) - (np.arange(nr) + 0.5) * step)
    tix, tiy = np.floor((tlon - lon0) / CELL).astype(int), np.floor((tlat - lat0) / CELL).astype(int)
    tin = (tix >= 0) & (tix < nx) & (tiy >= 0) & (tiy < ny)
    tflat = np.where(tin, tiy * nx + tix, 0)

    def tcell(a):
        m = tin & np.isfinite(a)
        num = np.bincount(tflat[m], weights=a[m], minlength=nx * ny)
        cnt = np.bincount(tflat[m], minlength=nx * ny)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(cnt >= 3, num / cnt, np.nan)[sel_flat]

    elev = tcell(t["elev"])
    terrain = {"elev": elev,
               "relief": np.sqrt(np.maximum(tcell(t["elev_sq"]) - elev ** 2, 0)),   # spread of elevation inside the cell
               "slope": tcell(t["slope"]),
               "southness": tcell(t["dz_north"]) / np.maximum(tcell(t["grad"]), 1e-6)}  # +1 = faces south (hotter, drier)
    for k, arr in terrain.items():
        table[k] = np.broadcast_to(np.nan_to_num(arr, nan=float(np.nanmedian(arr)))[:, None, None], shape).ravel()
    print(f"Terrain added: elevation {np.nanmin(elev):.0f} to {np.nanmax(elev):.0f} m")
else:
    print("No terrain file found, skipping terrain features (run src/fetch_terrain.py)")

table = table[table["month"].isin(MONTHS)].dropna(subset=VEG).reset_index(drop=True)
train, test = table[table["year"] <= TRAIN_END], table[table["year"] > TRAIN_END]
print(f"Rows (June-November, with vegetation data): {len(table):,} | train {len(train):,} ({train['fire'].mean():.1%} fire) "
      f"| test {len(test):,} ({test['fire'].mean():.1%} fire)\n")


def rf(seed, n=200):
    return RandomForestClassifier(n_estimators=n, min_samples_leaf=5, class_weight="balanced_subsample",
                                  n_jobs=-1, random_state=seed)




# ---- 4. Three ways to score the same model ----------------------------------------------------
table["block"] = pd.factorize(table["m_lat"].astype(str) + "_" + table["m_lon"].astype(str))[0]
ENV = ["month_sin", "month_cos"] + WEATHER + VEG + (TERRAIN if use_terrain else [])
sets = {"Environment only": ENV,
        "Environment + coordinates": ENV + ["lat", "lon"],
        "Environment + coordinates + fire history": ENV + BASE[2:]}
N_EST = 150


def score(y, p):
    return roc_auc_score(y, p), average_precision_score(y, p)


def top10(y, p):
    """Flag the 10% highest-scored cell-months: share of real fires caught, and how much better than guessing."""
    k = max(1, int(round(0.10 * len(p))))
    hit = y.to_numpy()[np.argsort(-p)[:k]].sum()
    return hit / y.sum(), (hit / k) / y.mean()


def cv(feats, splits):
    roc, pr, rec, lift = [], [], [], []
    for tr_i, te_i in splits:
        a, b = table.iloc[tr_i], table.iloc[te_i]
        if b["fire"].sum() == 0:
            continue
        p = rf(0, N_EST).fit(a[feats], a["fire"]).predict_proba(b[feats])[:, 1]
        r, q = score(b["fire"], p)
        roc.append(r); pr.append(q)
        rc, lf = top10(b["fire"], p)
        rec.append(rc); lift.append(lf)
    return np.mean(roc), np.mean(pr), np.std(pr), np.mean(rec), np.mean(lift)


random_splits = list(KFold(5, shuffle=True, random_state=0).split(table))
spatial_splits = list(GroupKFold(5).split(table, table["fire"], table["block"]))
is_train = (table["year"] <= TRAIN_END).to_numpy()
time_splits = [(np.nonzero(is_train)[0], np.nonzero(~is_train)[0])]
schemes = {"Random 5-fold": random_splits, "Spatial 5-fold (unseen places)": spatial_splits, "Time split (unseen years)": time_splits}

rows = []
for fname, feats in sets.items():
    for sname, splits in schemes.items():
        roc, pr, sd, rec, lift = cv(feats, splits)
        rows.append({"features": fname, "scheme": sname, "ROC_AUC": roc, "PR_AUC": pr, "PR_AUC_std_over_folds": sd,
                     "top10pct_recall": rec, "top10pct_lift": lift})
        print(f"{fname:42s} | {sname:30s} | ROC {roc:.3f}  PR {pr:.3f} (+/- {sd:.3f}) | top 10% catches {rec:.0%} of fires ({lift:.1f}x guessing)")
res = pd.DataFrame(rows).round(3)
res.to_csv(OUT_CSV, index=False)
base = table["fire"].mean()
print(f"\nRandom guessing: PR_AUC {base:.3f}")
for fname in sets:
    r = res[res["features"] == fname].set_index("scheme")["PR_AUC"]
    print(f"{fname}: random minus spatial = {r['Random 5-fold'] - r['Spatial 5-fold (unseen places)']:+.3f} PR-AUC, "
          f"random minus time = {r['Random 5-fold'] - r['Time split (unseen years)']:+.3f}")

fig, ax = plt.subplots(figsize=(9, 4.8))
wd = 0.26
for i, sname in enumerate(schemes):
    d_ = res[res["scheme"] == sname]
    ax.bar(np.arange(len(sets)) + (i - 1) * wd, d_["PR_AUC"], wd, yerr=d_["PR_AUC_std_over_folds"], capsize=3, label=sname)
ax.axhline(base, color="k", ls="--", lw=1, label=f"random guessing ({base:.3f})")
ax.set_xticks(np.arange(len(sets))); ax.set_xticklabels([k.replace(" + ", "\n+ ") for k in sets], fontsize=8)
ax.set_ylabel("PR-AUC"); ax.set_title("Same model, three ways of scoring it"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT_PNG, dpi=150)
print(f"Saved {OUT_CSV} and {OUT_PNG}")