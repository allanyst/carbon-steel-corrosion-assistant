# Harmonised first-year corrosion database for carbon steel with ERA5 covariates

Dataset accompanying: T.-T. Nguyen, "Temperature effect on first-year atmospheric corrosion of carbon steel in hot climates: identifiability from harmonised field exposure data" (manuscript submitted to Corrosion Science, 2026).

Author: Tien-Thuy Nguyen, BRIDGE Research Group, University of Transport Ho Chi Minh City (ORCID 0000-0002-2132-9599).

Licence: CC BY 4.0. The exposure values are taken from the published sources cited in each file; please cite those sources together with this dataset.

## Files

| File | Content |
|---|---|
| `programme_records_617.csv` | 617 first-year records at 170 sites from ICP/UNECE, ISOCORRAG, MICAT, Viet Nam, Colombia and Hainan, with the reported values and all ERA5 covariates |
| `vietnam_campaigns_without_SO2_3.csv` | Three Vietnamese campaigns without a sulphur-dioxide measurement (used only in a sensitivity analysis; SO2 left empty) |
| `independent_records_106.csv` | 106 independent first-year records from 16 studies (2008-2025), with tier, rate source, DOI, notes and all ERA5 covariates |
| `screening_log_rejected.csv` | 100 sources examined and not used, with the reason |
| `pooled_database_internal.csv` | The pooled analysis file (617 + 83 tier A/B records) as read by the scripts (internal column names; programme and study labels harmonised with the other files) |
| `scripts.zip` | Python scripts that download ERA5 through the Open-Meteo archive, compute the covariates, fit the models and make the figures |

## Columns

Identification: `source` / `study`, `programme`, `exposure_period` (campaign years where known: Viet Nam, Colombia, Hainan), `site_id`, `country`, `site`, `lat`, `lon` (decimal degrees), `era5_cell` (nearest 0.25° grid point), `exposure_years` (independent records; calendar years overlapping the exposure).

Corrosion and deposition: `r_um_per_yr` (first-year thickness loss, µm/yr; g/m² converted with 7.86 g/cm³), `Cl_dep_mg_m2_d` (chloride deposition, mg/m²/d), `SO2_dep_mg_m2_d` (sulphur-dioxide deposition, mg/m²/d), `Cl_assumed_zero` (1 if chloride was set to zero, ICP/UNECE), `tier` (A, B, C; see the Supplementary material), `rate_source` (table or figure), `doi`, `note`.

Reported climate (programme records only): `T_reported_C`, `RH_reported_pct`, `TOW_reported_h`.

ERA5 covariates (hourly ERA5 at the cell, means over the exposure years):

| Column | Definition |
|---|---|
| `T_era5_cell_C` | annual mean 2 m air temperature at the grid point |
| `z_era5_cell_m`, `z_site_m` | elevation of the grid point (Open-Meteo) and of the site (Mapzen DEM) |
| `lapse_correction_K` | −0.0065 × (z_site − z_cell) |
| `T_era5_corrected_C` | `T_era5_cell_C` + `lapse_correction_K` |
| `RH_era5_pct` | annual mean relative humidity (not corrected) |
| `tw70_h` ... `tw90_h` | hours per year with RH ≥ 70 ... 90 % and T > 0 °C |
| `Tw70_C` ... `Tw90_C` | mean air temperature during those hours, before elevation correction (add `lapse_correction_K`) |
| `SW_mean_Wm2` | mean surface downward shortwave irradiance |
| `TOA_mean_Wm2` | mean top-of-atmosphere irradiance from solar geometry |
| `clearness_index_Kt` | SW / TOA |
| `DTR_C` | mean diurnal temperature range in local solar time |
| `daytime_wet_to_dry_per_yr` | daytime transitions from a wet (RH ≥ 80 %) to a dry hour per year |
| `wet_dry_cycles80_per_yr` | wet-dry cycles per year at 80 % RH |
| `VPD_mean_kPa` | mean vapour pressure deficit |
| `cloud_cover_pct`, `wind_speed_kmh`, `precipitation_mm` | mean cloud cover, mean 10 m wind speed, annual precipitation |

For the international programmes the year of each record is not tabulated; their covariates are for 1988-1990 (see the manuscript).

## Reproduction

The scripts were run with Python 3.13, pandas, numpy, statsmodels and matplotlib. Comments in the scripts are in Vietnamese. Internal file names map to the files of this dataset as follows: `CSDL_v5.csv` (after `n2_ea_v5.py`) = `programme_records_617.csv` with internal column names; `CSDL_v7_gop.csv` = `pooled_database_internal.csv`; `EV_dac_trung_v2.csv` = `independent_records_106.csv` with internal column names. Absolute paths in the scripts must be adapted.

| Step | Scripts |
|---|---|
| ERA5 download (Open-Meteo) | `n2_era5_tram.py`, `tai_v3.py` |
| Hourly covariates per cell and year | `n2_dac_trung_gio.py`, `n2_dac_trung_gio_b.py` |
| Programme records: estimation, bootstrap, specification curve | `n2_ea_v5.py`, `n2_gay_khuc_v5.py`, `n2_spec_v7.py` |
| Programme records: transfer validation, supplementary estimates, projections | `n2_v6_kiem_dinh.py`, `n2_v6_bo_sung.py`, `n2_du_bao_v5.py` |
| Vietnamese campaigns added from the classification table of Lien (2013); sensitivity for campaigns without SO2 | `xay_vn7.py`, `nhay_vn3_v10.py` |
| Independent records: assembly, covariates, out-of-sample test | `xay_ev2.py`, `xay_ev3.py`, `ev_phan_tich_v2.py`, `ev_chan_doan.py`, `ev_bo_sung_so.py`, `ev_ghi_chu_v10.py` |
| Pooled analyses | `xay_gop_v7.py`, `ev_nhay_gop.py`, `n2_v7_kiem_dinh.py`, `n2_v7_bo_sung.py` |
| Run order | `chay_v10_ct.sh` (programme records), then `chay_v10_ev.sh` (independent records and pooled analyses) |
| Figures and export of this dataset | `n2_hinh_v10.py`, `xuat_md.py` |

ERA5: Copernicus Climate Change Service, accessed through the Open-Meteo historical weather API (ERA5 model, 0.25°). NEX-GDDP-CMIP6: NASA.
