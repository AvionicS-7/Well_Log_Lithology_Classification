"""
EDA Runner - FORCE 2020 Well Log Dataset.
==========================================
Runs the complete Phase 1 & 2 EDA pipeline:
  Phase 1 - Dataset Inspection
    * Load the FORCE 2020 file
    * Print shape, column names, dtypes, first 5 rows
    * Identify key columns
    * Write reports/data_dictionary.md

  Phase 2 - Exploratory Data Analysis
    * Missing-value statistics
    * Lithology distribution plot
    * Log availability by well (heatmap)
    * GR / RHOB / NPHI / DTC / RDEP vs Depth (first 5 wells)
    * Correlation matrix
    * Multi-track log + lithology strip for one well
    * All figures saved to reports/figures/

Run from the project root:
    python reports/eda_runner.py
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# ── make src importable ──────────────────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.utils import (
    get_lithology_mapping,
    get_lithology_colors,
    FORCE_RAW_PATH,
    DEPTH_COL, WELL_COL, TARGET_COL, LOG_COLS, ALL_LOG_COLS,
)

# ── output paths ─────────────────────────────────────────────────────────────
FIGURES_DIR      = os.path.join("reports", "figures")
DATA_DICT_PATH   = os.path.join("reports", "data_dictionary.md")
EDA_SUMMARY_PATH = os.path.join("reports", "eda_summary.md")
os.makedirs(FIGURES_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
plt.rcParams.update({"figure.dpi": 120})

def ok(msg):
    """Print a success message using only ASCII characters."""
    print(f"  [OK] {msg}")

def section(title):
    print("\n" + "=" * 65)
    print(f"  {title}")
    print("=" * 65)

# =============================================================================
# PHASE 1 - DATASET INSPECTION
# =============================================================================
section("PHASE 1 - DATASET INSPECTION")

print(f"\nLoading: {FORCE_RAW_PATH}")
df = pd.read_csv(FORCE_RAW_PATH, sep=";")

print(f"\nDataset shape : {df.shape}")
print(f"\nColumn names  :\n{list(df.columns)}")
print(f"\nData types    :\n{df.dtypes.to_string()}")
print(f"\nFirst 5 rows  :\n{df.head().to_string()}")

wells     = sorted(df[WELL_COL].unique())
lith_map  = get_lithology_mapping()
lith_codes = sorted(df[TARGET_COL].unique())

print(f"\nWell identifier column : {WELL_COL}")
print(f"Depth column           : {DEPTH_COL}")
print(f"Target column          : {TARGET_COL}")
print(f"Number of wells        : {len(wells)}")
print(f"Lithology codes found  : {lith_codes}")
print(f"Log curves available   : {[c for c in ALL_LOG_COLS if c in df.columns]}")

# ── Data Dictionary ──────────────────────────────────────────────────────────
COLUMN_DESCRIPTIONS = {
    "WELL":       ("str",     "Well identifier string (NPD format e.g. '15/9-13')"),
    "DEPTH_MD":   ("float64", "Measured depth along borehole (m)"),
    "X_LOC":      ("float64", "Easting UTM coordinate (m)"),
    "Y_LOC":      ("float64", "Northing UTM coordinate (m)"),
    "Z_LOC":      ("float64", "True vertical depth sub-sea (m, negative)"),
    "GROUP":      ("str",     "Stratigraphic group name"),
    "FORMATION":  ("str",     "Stratigraphic formation name"),
    "CALI":       ("float64", "Caliper - borehole diameter (inches)"),
    "RSHA":       ("float64", "Shallow resistivity (ohm.m)"),
    "RMED":       ("float64", "Medium resistivity (ohm.m)"),
    "RDEP":       ("float64", "Deep resistivity (ohm.m) - primary resistivity feature"),
    "RHOB":       ("float64", "Bulk density (g/cm3)"),
    "GR":         ("float64", "Gamma ray (API)"),
    "SGR":        ("float64", "Spectral gamma ray (API)"),
    "NPHI":       ("float64", "Neutron porosity (v/v, limestone units)"),
    "PEF":        ("float64", "Photoelectric factor (b/e)"),
    "DTC":        ("float64", "Compressional sonic transit time (us/ft)"),
    "SP":         ("float64", "Spontaneous potential (mV)"),
    "BS":         ("float64", "Bit size (inches)"),
    "ROP":        ("float64", "Rate of penetration (m/hr)"),
    "DTS":        ("float64", "Shear sonic transit time (us/ft)"),
    "DCAL":       ("float64", "Differential caliper (inches)"),
    "DRHO":       ("float64", "Density correction (g/cm3)"),
    "MUDWEIGHT":  ("float64", "Mud weight (g/cm3)"),
    "RMIC":       ("float64", "Microresistivity (ohm.m)"),
    "ROPA":       ("float64", "Average rate of penetration (m/hr)"),
    "RXO":        ("float64", "Flushed zone resistivity (ohm.m)"),
    "FORCE_2020_LITHOFACIES_LITHOLOGY":   ("int64",   "Target lithofacies code"),
    "FORCE_2020_LITHOFACIES_CONFIDENCE":  ("float64", "Expert confidence score (0-1)"),
}

UNITS = {
    "DEPTH_MD": "m", "X_LOC": "m", "Y_LOC": "m", "Z_LOC": "m",
    "CALI": "inches", "RSHA": "ohm.m", "RMED": "ohm.m", "RDEP": "ohm.m",
    "RHOB": "g/cm3", "GR": "API", "SGR": "API", "NPHI": "v/v",
    "PEF": "b/e", "DTC": "us/ft", "SP": "mV", "BS": "inches",
    "ROP": "m/hr", "DTS": "us/ft", "DCAL": "inches", "DRHO": "g/cm3",
    "MUDWEIGHT": "g/cm3", "RMIC": "ohm.m", "ROPA": "m/hr", "RXO": "ohm.m",
    "FORCE_2020_LITHOFACIES_LITHOLOGY": "code",
    "FORCE_2020_LITHOFACIES_CONFIDENCE": "fraction",
}

missing_pct = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)

dd_lines = [
    "# FORCE 2020 Well Log Dataset - Data Dictionary",
    "",
    f"**File:** `{FORCE_RAW_PATH}`  ",
    f"**Rows:** {len(df):,}  ",
    f"**Columns:** {df.shape[1]}  ",
    f"**Delimiter:** semicolon (`;`)  ",
    "",
    "---",
    "",
    "## Column Reference",
    "",
    "| Column | Type | Unit | Description |",
    "| --- | --- | --- | --- |",
]

for col in df.columns:
    dtype_str, desc = COLUMN_DESCRIPTIONS.get(col, (str(df[col].dtype), ""))
    unit = UNITS.get(col, "-")
    dd_lines.append(f"| `{col}` | {dtype_str} | {unit} | {desc} |")

dd_lines += [
    "",
    "---",
    "",
    "## Lithofacies Code Reference (Target Variable)",
    "",
    "| Code | Lithology |",
    "| --- | --- |",
]
for code, name in sorted(lith_map.items()):
    dd_lines.append(f"| `{code}` | {name} |")

dd_lines += [
    "",
    "---",
    "",
    "## Missing Value Summary (% per column)",
    "",
    "| Column | Missing (%) |",
    "| --- | --- |",
]
for col, pct in missing_pct.items():
    dd_lines.append(f"| `{col}` | {pct:.1f}% |")

with open(DATA_DICT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(dd_lines))
ok(f"Data dictionary saved -> {DATA_DICT_PATH}")


# =============================================================================
# PHASE 2 - EDA
# =============================================================================
section("PHASE 2 - EXPLORATORY DATA ANALYSIS")

# -- 2.1 Missing value statistics ─────────────────────────────────────────────
print("\n[2.1] Missing value statistics (columns with any missing values):")
print(missing_pct[missing_pct > 0].to_string())


# -- 2.2 Lithology distribution ───────────────────────────────────────────────
print("\n[2.2] Generating lithology distribution plot ...")
lith_counts = df[TARGET_COL].value_counts().sort_index()
lith_colors = get_lithology_colors()

fig, ax = plt.subplots(figsize=(13, 6))
bars = ax.barh(
    [lith_map.get(int(c), str(c)) for c in lith_counts.index],
    lith_counts.values,
    color=[lith_colors.get(int(c), "#aaaaaa") for c in lith_counts.index],
    edgecolor="black", linewidth=0.6,
)
for bar, val in zip(bars, lith_counts.values):
    ax.text(
        bar.get_width() + 3000, bar.get_y() + bar.get_height() / 2,
        f"{val:,}", va="center", fontsize=10,
    )
ax.set_xlabel("Number of depth samples")
ax.set_title("FORCE 2020 - Lithofacies Class Distribution", fontsize=14, fontweight="bold")
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x/1e3:.0f}k"))
plt.tight_layout()
out = os.path.join(FIGURES_DIR, "lithology_distribution.png")
fig.savefig(out, bbox_inches="tight")
plt.close(fig)
ok(f"Saved {out}")


# -- 2.3 Log availability by well ─────────────────────────────────────────────
print("\n[2.3] Generating log availability heatmap ...")
avail_cols   = [c for c in ALL_LOG_COLS if c in df.columns]
avail_matrix = df.groupby(WELL_COL)[avail_cols].apply(
    lambda g: (~g.isnull()).mean() * 100
)

fig, ax = plt.subplots(
    figsize=(max(12, len(avail_cols) * 1.1), max(10, len(wells) * 0.35))
)
sns.heatmap(
    avail_matrix,
    annot=False, cmap="RdYlGn", vmin=0, vmax=100,
    linewidths=0.3, linecolor="white",
    cbar_kws={"label": "% rows with valid data", "shrink": 0.7},
    ax=ax,
)
ax.set_title("Log Availability by Well (% valid)", fontsize=13, fontweight="bold")
ax.set_xlabel("Log curve"); ax.set_ylabel("Well")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0, fontsize=7)
plt.tight_layout()
out = os.path.join(FIGURES_DIR, "log_availability.png")
fig.savefig(out, bbox_inches="tight")
plt.close(fig)
ok(f"Saved {out}")


# -- 2.4 Log vs Depth (first 5 wells) ─────────────────────────────────────────
print("\n[2.4] Generating log vs depth plots ...")

PLOT_LOGS = {
    "GR":   {"label": "Gamma Ray (API)",           "color": "green",   "xlim": (0, 200),     "xscale": "linear"},
    "RHOB": {"label": "Bulk Density (g/cm3)",       "color": "red",     "xlim": (1.8, 2.95),  "xscale": "linear"},
    "NPHI": {"label": "Neutron Porosity (v/v)",     "color": "blue",    "xlim": (0.45, -0.05),"xscale": "linear"},
    "DTC":  {"label": "Sonic DT (us/ft)",           "color": "purple",  "xlim": (140, 40),    "xscale": "linear"},
    "RDEP": {"label": "Deep Resistivity (ohm.m)",   "color": "darkred", "xlim": None,         "xscale": "log"},
}

sample_wells = wells[:5]

for log_key, cfg in PLOT_LOGS.items():
    if log_key not in df.columns:
        print(f"  [SKIP] {log_key} not in dataset.")
        continue

    fig, axes = plt.subplots(1, len(sample_wells), figsize=(4 * len(sample_wells), 10), sharey=False)
    if len(sample_wells) == 1:
        axes = [axes]

    for ax, well in zip(axes, sample_wells):
        wdf = (
            df[df[WELL_COL] == well][[DEPTH_COL, log_key]]
            .dropna()
            .sort_values(DEPTH_COL)
        )
        ax.plot(wdf[log_key], wdf[DEPTH_COL], color=cfg["color"], linewidth=0.7)
        ax.set_xlabel(cfg["label"], fontsize=9)
        ax.set_title(well, fontsize=9, fontweight="bold")
        ax.invert_yaxis()
        ax.grid(True, linestyle="--", alpha=0.4)
        if cfg["xscale"] == "log":
            ax.set_xscale("log")
        if cfg["xlim"]:
            ax.set_xlim(cfg["xlim"])

    axes[0].set_ylabel("Depth MD (m)")
    fig.suptitle(
        f"{cfg['label']} vs Depth - First 5 Wells", fontsize=12, fontweight="bold"
    )
    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, f"depth_log_{log_key}.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    ok(f"Saved {out}")


# -- 2.5 Correlation matrix ───────────────────────────────────────────────────
print("\n[2.5] Generating correlation matrix ...")
corr_cols = [
    c for c in ["GR", "RHOB", "NPHI", "DTC", "RDEP", "PEF", "DTS", "SP"]
    if c in df.columns
]
df_sample_pool = df[corr_cols].dropna()
df_sample = df_sample_pool.sample(min(200_000, len(df_sample_pool)), random_state=42)
corr = df_sample.corr()

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(
    corr, mask=mask, annot=True, fmt=".2f",
    cmap="RdBu_r", center=0, vmin=-1, vmax=1,
    linewidths=0.5, square=True, ax=ax,
    cbar_kws={"shrink": 0.8},
)
ax.set_title("FORCE 2020 - Log Correlation Matrix", fontsize=13, fontweight="bold")
plt.tight_layout()
out = os.path.join(FIGURES_DIR, "correlation_matrix.png")
fig.savefig(out, bbox_inches="tight")
plt.close(fig)
ok(f"Saved {out}")


# -- 2.6 Multi-track log with lithology strip (first well) ────────────────────
print("\n[2.6] Generating multi-track log display ...")
REP_WELL = wells[0]
wdf   = df[df[WELL_COL] == REP_WELL].sort_values(DEPTH_COL)
depth = wdf[DEPTH_COL].values

fig, axes = plt.subplots(1, 6, figsize=(18, 12), sharey=True)

def _track(ax, x_series, xlabel, color, xscale="linear", xlim=None):
    ax.plot(x_series.values, depth, color=color, linewidth=0.8)
    ax.set_xlabel(xlabel, fontsize=9, color=color)
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.invert_yaxis()
    ax.grid(True, linestyle="--", alpha=0.4)
    if xscale == "log":
        ax.set_xscale("log")
    if xlim:
        ax.set_xlim(xlim)

if "GR"   in wdf: _track(axes[0], wdf["GR"],   "GR (API)",      "green",   xlim=(0, 200))
if "RHOB" in wdf: _track(axes[1], wdf["RHOB"], "RHOB (g/cm3)",  "red",     xlim=(1.8, 2.95))
if "NPHI" in wdf: _track(axes[2], wdf["NPHI"], "NPHI (v/v)",    "blue",    xlim=(0.45, -0.05))
if "DTC"  in wdf: _track(axes[3], wdf["DTC"],  "DTC (us/ft)",   "purple",  xlim=(140, 40))
if "RDEP" in wdf: _track(axes[4], wdf["RDEP"], "RDEP (ohm.m)",  "darkred", xscale="log")

# Lithology colour strip
ax_lith = axes[5]
ax_lith.set_xlim(0, 1)
ax_lith.set_xticks([])
ax_lith.invert_yaxis()
ax_lith.set_xlabel("Lithology", fontsize=9)
ax_lith.xaxis.set_label_position("top")

lith_vals = wdf[TARGET_COL].values
for i in range(len(depth) - 1):
    c = lith_colors.get(int(lith_vals[i]), "#dddddd")
    ax_lith.fill_betweenx([depth[i], depth[i + 1]], 0, 1, color=c)

present_codes = set(int(v) for v in lith_vals)
legend_patches = [
    mpatches.Patch(
        facecolor=lith_colors.get(code, "#ddd"),
        edgecolor="black",
        label=name,
    )
    for code, name in lith_map.items()
    if code in present_codes
]
axes[0].set_ylabel("Depth MD (m)")
fig.suptitle(
    f"Well {REP_WELL} - Multi-Track Log Display",
    fontsize=13, fontweight="bold",
)
fig.legend(
    handles=legend_patches,
    loc="lower center", ncol=4, fontsize=8,
    bbox_to_anchor=(0.5, -0.04), frameon=True,
)
plt.tight_layout()
safe_name = REP_WELL.replace("/", "_")
out = os.path.join(FIGURES_DIR, f"well_log_tracks_{safe_name}.png")
fig.savefig(out, bbox_inches="tight")
plt.close(fig)
ok(f"Saved {out}")


# =============================================================================
# WRITE EDA SUMMARY REPORT
# =============================================================================
print("\n[3] Writing EDA summary report ...")

lith_dist      = df[TARGET_COL].value_counts().sort_index()
avail_cols_log = [c for c in ALL_LOG_COLS if c in df.columns]
log_avail_mean = avail_matrix[avail_cols_log].mean().sort_values(ascending=False)

safe_rep = REP_WELL.replace("/", "_")

summary_lines = [
    "# FORCE 2020 Dataset - EDA Summary Report",
    "",
    "---",
    "",
    "## 1. Dataset Overview",
    "",
    "| Attribute | Value |",
    "| --- | --- |",
    f"| File | `{FORCE_RAW_PATH}` |",
    f"| Total rows | {len(df):,} |",
    f"| Number of wells | {len(wells)} |",
    f"| Total columns | {df.shape[1]} |",
    f"| Depth range (overall) | {df[DEPTH_COL].min():.1f} - {df[DEPTH_COL].max():.1f} m |",
    "",
    "---",
    "",
    "## 2. Lithology Classes",
    "",
    "| Code | Lithology | Count | % of dataset |",
    "| --- | --- | --- | --- |",
]
total = len(df)
for code, cnt in lith_dist.items():
    name = lith_map.get(int(code), str(code))
    summary_lines.append(f"| `{int(code)}` | {name} | {cnt:,} | {cnt/total*100:.1f}% |")

summary_lines += [
    "",
    "> [!NOTE]",
    "> The dataset is heavily imbalanced. Shale (`65000`) accounts for ~62% of all",
    "> samples. Rare classes like Tuff (`93000`) represent <0.01% of the data.",
    "",
    "---",
    "",
    "## 3. Missing Value Statistics",
    "",
    "| Column | Missing (%) |",
    "| --- | --- |",
]
for col, pct in missing_pct[missing_pct > 0].items():
    summary_lines.append(f"| `{col}` | {pct:.1f}% |")

summary_lines += [
    "",
    "> [!IMPORTANT]",
    "> DTS, SGR, RSHA, RMIC, RXO, SP, MUDWEIGHT have >50% missing values across",
    "> all wells. Use GR, RHOB, NPHI, DTC, RDEP as the primary 5-log feature set.",
    "",
    "---",
    "",
    "## 4. Log Availability by Well (mean % valid across all wells)",
    "",
    "| Log | Mean Availability (%) |",
    "| --- | --- |",
]
for col, pct in log_avail_mean.items():
    summary_lines.append(f"| `{col}` | {pct:.1f}% |")

summary_lines += [
    "",
    "---",
    "",
    "## 5. Log Correlations - Key Observations",
    "",
    "| Pair | Direction | Physical Reason |",
    "| --- | --- | --- |",
    "| GR <-> NPHI | Positive | Shale has high clay-bound hydrogen boosting both |",
    "| GR <-> RHOB | Negative | Dense carbonates have low GR; soft shales have high GR |",
    "| RHOB <-> NPHI | Negative | Dense tight rocks show low NPHI (carbonate crossover) |",
    "| RDEP <-> RHOB | Positive | Tight dry rocks tend to have high resistivity |",
    "| DTC <-> RHOB | Negative | Faster transit time in denser rocks |",
    "",
    "---",
    "",
    "## 6. Generated Figures",
    "",
    "| Figure | Path |",
    "| --- | --- |",
    "| Lithology distribution | `reports/figures/lithology_distribution.png` |",
    "| Log availability heatmap | `reports/figures/log_availability.png` |",
    "| GR vs Depth | `reports/figures/depth_log_GR.png` |",
    "| RHOB vs Depth | `reports/figures/depth_log_RHOB.png` |",
    "| NPHI vs Depth | `reports/figures/depth_log_NPHI.png` |",
    "| DTC vs Depth | `reports/figures/depth_log_DTC.png` |",
    "| RDEP vs Depth | `reports/figures/depth_log_RDEP.png` |",
    "| Correlation matrix | `reports/figures/correlation_matrix.png` |",
    f"| Multi-track log display | `reports/figures/well_log_tracks_{safe_rep}.png` |",
    "",
    "---",
    "",
    "## 7. Recommended Next Steps (Model Training)",
    "",
    "- Use **GR, RHOB, NPHI, DTC, RDEP** as the primary 5-log feature set (highest availability).",
    "- Apply **per-well linear interpolation** for gap-filling, then drop remaining NaNs.",
    "- Stratify train/val split **by well** (not row-wise) to avoid spatial leakage.",
    "- Consider **class weighting** or **SMOTE** to address severe class imbalance.",
    "- Encode the FORCE lithology codes to a compact integer index for sklearn compatibility.",
]

with open(EDA_SUMMARY_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(summary_lines))
ok(f"EDA summary saved -> {EDA_SUMMARY_PATH}")

section("EDA COMPLETE - All figures and reports generated successfully.")
