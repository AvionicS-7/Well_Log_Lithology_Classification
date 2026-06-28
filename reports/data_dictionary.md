# FORCE 2020 Well Log Dataset - Data Dictionary

**File:** `data\raw\force_2020_train.csv.csv`  
**Rows:** 1,170,511  
**Columns:** 29  
**Delimiter:** semicolon (`;`)  

---

## Column Reference

| Column | Type | Unit | Description |
| --- | --- | --- | --- |
| `WELL` | str | - | Well identifier string (NPD format e.g. '15/9-13') |
| `DEPTH_MD` | float64 | m | Measured depth along borehole (m) |
| `X_LOC` | float64 | m | Easting UTM coordinate (m) |
| `Y_LOC` | float64 | m | Northing UTM coordinate (m) |
| `Z_LOC` | float64 | m | True vertical depth sub-sea (m, negative) |
| `GROUP` | str | - | Stratigraphic group name |
| `FORMATION` | str | - | Stratigraphic formation name |
| `CALI` | float64 | inches | Caliper - borehole diameter (inches) |
| `RSHA` | float64 | ohm.m | Shallow resistivity (ohm.m) |
| `RMED` | float64 | ohm.m | Medium resistivity (ohm.m) |
| `RDEP` | float64 | ohm.m | Deep resistivity (ohm.m) - primary resistivity feature |
| `RHOB` | float64 | g/cm3 | Bulk density (g/cm3) |
| `GR` | float64 | API | Gamma ray (API) |
| `SGR` | float64 | API | Spectral gamma ray (API) |
| `NPHI` | float64 | v/v | Neutron porosity (v/v, limestone units) |
| `PEF` | float64 | b/e | Photoelectric factor (b/e) |
| `DTC` | float64 | us/ft | Compressional sonic transit time (us/ft) |
| `SP` | float64 | mV | Spontaneous potential (mV) |
| `BS` | float64 | inches | Bit size (inches) |
| `ROP` | float64 | m/hr | Rate of penetration (m/hr) |
| `DTS` | float64 | us/ft | Shear sonic transit time (us/ft) |
| `DCAL` | float64 | inches | Differential caliper (inches) |
| `DRHO` | float64 | g/cm3 | Density correction (g/cm3) |
| `MUDWEIGHT` | float64 | g/cm3 | Mud weight (g/cm3) |
| `RMIC` | float64 | ohm.m | Microresistivity (ohm.m) |
| `ROPA` | float64 | m/hr | Average rate of penetration (m/hr) |
| `RXO` | float64 | ohm.m | Flushed zone resistivity (ohm.m) |
| `FORCE_2020_LITHOFACIES_LITHOLOGY` | int64 | code | Target lithofacies code |
| `FORCE_2020_LITHOFACIES_CONFIDENCE` | float64 | fraction | Expert confidence score (0-1) |

---

## Lithofacies Code Reference (Target Variable)

| Code | Lithology |
| --- | --- |
| `30000` | Sandstone |
| `65000` | Shale |
| `65030` | Sandstone/Shale |
| `70000` | Limestone |
| `70032` | Chalk |
| `74000` | Dolomite |
| `80000` | Marl |
| `86000` | Anhydrite |
| `88000` | Halite |
| `90000` | Coal |
| `93000` | Tuff |
| `99000` | Basement |

---

## Missing Value Summary (% per column)

| Column | Missing (%) |
| --- | --- |
| `SGR` | 94.1% |
| `DTS` | 85.1% |
| `RMIC` | 85.0% |
| `ROPA` | 83.6% |
| `DCAL` | 74.5% |
| `MUDWEIGHT` | 73.0% |
| `RXO` | 72.0% |
| `ROP` | 54.3% |
| `RSHA` | 46.1% |
| `PEF` | 42.6% |
| `BS` | 41.7% |
| `NPHI` | 34.6% |
| `SP` | 26.2% |
| `DRHO` | 15.6% |
| `RHOB` | 13.8% |
| `FORMATION` | 11.7% |
| `CALI` | 7.5% |
| `DTC` | 6.9% |
| `RMED` | 3.3% |
| `RDEP` | 0.9% |
| `X_LOC` | 0.9% |
| `Z_LOC` | 0.9% |
| `Y_LOC` | 0.9% |
| `GROUP` | 0.1% |
| `FORCE_2020_LITHOFACIES_CONFIDENCE` | 0.0% |
| `GR` | 0.0% |
| `DEPTH_MD` | 0.0% |
| `WELL` | 0.0% |
| `FORCE_2020_LITHOFACIES_LITHOLOGY` | 0.0% |