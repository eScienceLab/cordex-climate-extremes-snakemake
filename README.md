# CORDEX Climate Data Processing Workflow

This repository contains a Snakemake workflow for downloading, cropping, merging, and aggregating CORDEX climate data.

## Pipeline Overview 

This workflow automates a 20-stage climate-projection analysis originally prototyped as a [Jupyter notebook](https://github.com/eScienceLab/ClimateAdapt4EOSC-Toolkits-Sandbox/blob/main/copernicus_down_english.ipynb) for EURO-CORDEX daily datasets (`ichec_ec_earth` / `knmi_racmo22e`, `rcp_4.5` and `rcp_8.5`) over a configurable bounding box:

1. **Download, crop & annual aggregation (early cells):** Fetches CDS variables, subsets to `lat_min`/`lat_max`/`lon_min`/`lon_max`, and builds annual means/sums and spatial-mean time series.
2. **Temperature, precipitation & WSDI indices (middle cells):** Computes extreme indices (including `SU`, `HD`, `TR`, `Rx5day`, `R20mm`, `CDD`, and `WSDI`), merges per-scenario tables, and generates multi-scenario comparison charts.
3. **Heatwave & thermal-comfort indices (Cells 16–17):** Produces `CDD_cooling`, `HUMIDEX`, and `WBGT_simple` outputs (spatial means, point tables, and NetCDF fields) for configured slices.
4. **Lat/lon standardisation & time-series plots (Cells 18–19):** Normalises heatwave NetCDFs to `*_latlon_<suffix>.nc` and exports annual spatial-mean CSV/TXT tables and PNG plots for `CDD`, `HUMIDEX`, and `WBGT`.
5. **Cross-scenario comparison (Cell 20):** Aligns `rcp_4.5` and `rcp_8.5` series by `Year`, reports missing values, writes combined/per-index CSV and TXT exports, and renders grouped bar PNGs.

### Smoke Test vs. Production Runs
`config/config.yaml` defaults to a short smoke-test window (`2005`–`2007`, `include_historical: false`, single `P1` and `HIST` slices). For full multi-decade runs (e.g., `1980`–`2099`), update `start_year`/`end_year`, `future_periods`, `heatwave_periods.scenarios`, and historical flags before running Snakemake.

### Feature Toggles
- Heatwave stages can be toggled independently in `config/config.yaml` via `include_heatwave_indices`, `include_heatwave_periods`, `include_heatwave_latlon`, `include_heatwave_timeseries_cdd_humidex_wbgt`, and `include_heatwave_compare_cdd_humidex_wbgt`.

## Setup & Installation

Follow these steps to set up your environment and install dependencies.

### 1. Clone the Repository & Navigate to Project Root
```bash
git clone <repository-url>
cd ClimateAdapt4EOSC-Toolkits-Sandbox-Snakemake-Workflow

```

### 2. Create and Activate a Virtual Environment

Create a dedicated virtual environment named **`cordex-snakemake-env`**:

* **macOS / Linux:**
```bash
python3 -m venv cordex-snakemake-env
source cordex-snakemake-env/bin/activate

```


* **Windows (PowerShell):**
```powershell
python -m venv cordex-snakemake-env
cordex-snakemake-env\Scripts\Activate.ps1

```



### 3. Install Dependencies from `pyproject.toml`

Upgrade pip and install the required workflow dependencies cleanly:

```bash
pip install --upgrade pip
pip install .

```

### 4. Configure Your Environment Secrets

Create a `.env` file in the project's root directory to securely manage your Copernicus Climate Data Store (CDS) credentials:

```env
CDSAPI_URL=[https://cds.climate.copernicus.eu/api](https://cds.climate.copernicus.eu/api)
CDSAPI_KEY=YOUR_USER_ID:YOUR_API_KEY

```

Or you can use the file `.env-example` provided to you. Update your API Key in the file and then rename it to `.env`

## Running the Entire Workflow

1. **Execute the workflow** using multiple CPU cores:
```bash
snakemake --cores <number_of_cores>
```

2. **Preview what will run (dry run) - optional:** Check the steps Snakemake plans to take without actually running them or downloading data yet.
```bash
snakemake -n --cores <number_of_cores>
```

## Running the Individual Rules

1. **Running an Individual Rule**

   To test or re-run a single rule without executing the entire workflow (for example, after updating a script or `config/config.yaml`), use `--forcerun` with the rule name:

   ```bash
   snakemake -c1 --configfile config/config.yaml --forcerun <rule-name>
   ```

2. **Preview an Individual Rule (Dry Run)**

    Add -n to preview which jobs Snakemake would run for a single rule without executing them:

    ```bash
    snakemake -n -c1 --configfile config/config.yaml --forcerun <rule-name>
    ```

## Generate a workflow DAG (optional)

Visualize the planned workflow graph as a PNG or SVG.

```bash
snakemake --dag | dot -Tsvg > dag.svg
```
