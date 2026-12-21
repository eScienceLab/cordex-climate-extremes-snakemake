"""Compute multi-period annual heatwave indices (CDD_cooling, Humidex, WBGT_simple) from NetCDF TX/RH data.

Supports both standalone CLI execution and Snakemake integration, exporting
compressed NetCDF fields, spatial-mean time series, and point-level CSV/TXT tables.
"""
import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from pythermalcomfort.models import humidex as pt_humidex
from pythermalcomfort.utilities import dew_point_tmp
import thermofeel

logger = logging.getLogger(__name__)


def configure_logging() -> None:
    """Configure root logging with timestamps, levels, and logger names.

    Sets the default logging level to ``logging.INFO`` and applies a
    ``"%(asctime)s [%(levelname)s] %(name)s: %(message)s"`` format via
    :func:`logging.basicConfig`.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def open_ds(nc_path: Path) -> xr.Dataset:
    """Open a NetCDF dataset with decoded times and validate basic structure.

    Checks that ``nc_path`` exists before opening it with ``xarray``, wraps
    read/decode failures in a ``RuntimeError``, and verifies that the dataset
    contains at least one data variable and a ``time`` dimension or
    coordinate—closing the file handle before raising if validation fails.

    Args:
        nc_path: Path to the NetCDF file to open.

    Returns:
        An opened ``xarray.Dataset`` with decoded times, data variables, and a
        ``time`` dimension or coordinate.

    Raises:
        FileNotFoundError: If ``nc_path`` does not exist on disk.
        RuntimeError: If ``xarray.open_dataset`` fails with ``OSError`` or
            ``ValueError``.
        ValueError: If the dataset has no data variables or lacks a ``time``
            dimension/coordinate.
    """
    if not nc_path.exists():
        raise FileNotFoundError(f"NetCDF file not found: {nc_path.resolve()}")

    try:
        ds = xr.open_dataset(nc_path, decode_times=True)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Failed to open NetCDF dataset '{nc_path}': {exc}") from exc

    if len(ds.data_vars) == 0:
        ds.close()
        raise ValueError(f"No data_vars found in '{nc_path}'.")

    if "time" not in ds.coords and "time" not in ds.dims:
        ds.close()
        raise ValueError(f"Missing 'time' dimension/coordinate in '{nc_path}'.")

    return ds


def find_main_variable(ds: xr.Dataset, preferred_keywords: list[str] | None = None) -> str:
    """Select the primary data variable containing a ``time`` dimension.

    Filters ``ds.data_vars`` to variables with a ``"time"`` dimension, returns
    it immediately if there is only one match, and otherwise ranks candidates
    by counting case-insensitive matches against ``preferred_keywords``.

    Args:
        ds: Input ``xarray.Dataset`` to inspect.
        preferred_keywords: Optional list of substrings used to score candidate
            variable names when multiple time-indexed variables exist.

    Returns:
        Name of the selected variable in ``ds``.

    Raises:
        ValueError: If no variable in ``ds`` includes a ``"time"`` dimension.
    """
    candidates = [v for v in ds.data_vars if "time" in ds[v].dims]
    if not candidates:
        raise ValueError(
            f"No variable with 'time' dimension found. Available variables: {list(ds.data_vars)}"
        )

    if len(candidates) == 1:
        return candidates[0]

    keywords = [kw.lower() for kw in (preferred_keywords or [])]
    scored = sorted(
        ((sum(1 for kw in keywords if kw in v.lower()), v) for v in candidates),
        reverse=True,
    )
    return scored[0][1]


def to_celsius_if_needed(da: xr.DataArray) -> xr.DataArray:
    """Convert a temperature DataArray from Kelvin to Celsius when needed.

    Checks ``units`` metadata first (``"k"`` or ``"kelvin"``). When ``units``
    is empty or missing, falls back to a heuristic using the spatial mean of
    the first ``time`` slice—converting if it exceeds ``100.0``—and logs any
    extraction errors at debug level before returning ``da`` unchanged.

    Args:
        da: Input ``xarray.DataArray`` representing temperature.

    Returns:
        A new ``xarray.DataArray`` in Celsius with ``units`` set to ``"C"`` if
        Kelvin is detected, or ``da`` unchanged otherwise.
    """
    units = str(da.attrs.get("units", "")).strip().lower()

    if units in {"k", "kelvin"}:
        out = da - 273.15
        out.attrs = dict(da.attrs)
        out.attrs["units"] = "C"
        return out

    if units == "":
        try:
            sample = float(da.isel(time=0).mean(skipna=True).values)
            if sample > 100.0:
                out = da - 273.15
                out.attrs = dict(da.attrs)
                out.attrs["units"] = "C"
                return out
        except (ValueError, TypeError, IndexError) as exc:
            logger.debug("Could not infer Kelvin units from sample value: %s", exc)

    return da


def rh_to_percent_if_needed(da: xr.DataArray) -> xr.DataArray:
    """Convert fractional relative humidity to percentage when needed.

    Returns ``da`` unchanged if ``units`` metadata already indicates percent
    (``"%"``, ``"percent"``, or ``"percentage"``). Otherwise inspects the
    maximum value across ``da`` and scales by ``100.0`` (updating ``units`` to
    ``"%"``) if that maximum is at most ``1.5``, logging any inspection errors
    at debug level.

    Args:
        da: Input ``xarray.DataArray`` representing relative humidity.

    Returns:
        A ``DataArray`` in percent units if fractional scaling was applied, or
        ``da`` unchanged otherwise.
    """
    units = str(da.attrs.get("units", "")).strip().lower()

    if units in {"%", "percent", "percentage"}:
        return da

    try:
        vmax = float(da.max(skipna=True).values)
        if vmax <= 1.5:
            out = da * 100.0
            out.attrs = dict(da.attrs)
            out.attrs["units"] = "%"
            return out
    except (ValueError, TypeError) as exc:
        logger.debug("Could not infer fractional RH units from max value: %s", exc)

    return da


def annual_aggregate(da: xr.DataArray, how: str) -> xr.DataArray:
    """Aggregate a time-indexed DataArray to annual values.

    Groups ``da`` by ``time.year`` and reduces along ``time`` ignoring ``NaN``
    values using ``"mean"``, ``"max"``, or ``"sum"`` (case-insensitive,
    whitespace-trimmed).

    Args:
        da: Input ``xarray.DataArray`` with a ``time`` coordinate.
        how: Aggregation method name (``"mean"``, ``"max"``, or ``"sum"``).

    Returns:
        An ``xarray.DataArray`` indexed by ``year``.

    Raises:
        ValueError: If ``how`` is not one of the supported aggregation methods.
    """
    agg = how.lower().strip()
    if agg == "mean":
        return da.groupby("time.year").mean("time", skipna=True)
    if agg == "max":
        return da.groupby("time.year").max("time", skipna=True)
    if agg == "sum":
        return da.groupby("time.year").sum("time", skipna=True)
    raise ValueError(f"Unsupported annual aggregation method: '{how}'")


def apply_cooling_season_mask(
    da: xr.DataArray, cooling_start: str, cooling_end: str
) -> xr.DataArray:
    """Mask a time-indexed DataArray to dates within the cooling season.

    Formats ``da["time"]`` as ``"%m-%d"`` strings, builds a boolean mask for
    dates falling inclusively between ``cooling_start`` and ``cooling_end``,
    and applies it with :meth:`xarray.DataArray.where` (setting outside dates
    to ``NaN``).

    Args:
        da: Input ``xarray.DataArray`` with a datetime-like ``time``
            coordinate.
        cooling_start: Inclusive start date formatted as ``"MM-DD"`` (e.g.,
            ``"05-01"``).
        cooling_end: Inclusive end date formatted as ``"MM-DD"`` (e.g.,
            ``"09-30"``).

    Returns:
        A masked ``xarray.DataArray`` retaining values inside the cooling
        season and ``NaN`` elsewhere.
    """
    mmdd = da["time"].dt.strftime("%m-%d")
    mask = (mmdd >= cooling_start) & (mmdd <= cooling_end)
    return da.where(mask)


def spatial_mean_over_non_year_dims(da: xr.DataArray) -> xr.DataArray:
    """Average a DataArray over all dimensions except ``year``.

    Computes a ``NaN``-ignoring mean across every dimension in ``da.dims``
    other than ``"year"``. If ``"year"`` is the only dimension (or no other
    dimensions exist), returns ``da`` unchanged.

    Args:
        da: Input ``xarray.DataArray`` to reduce.

    Returns:
        A ``DataArray`` averaged over non-``year`` dimensions, or ``da``
        unchanged when no reduction dimensions remain.
    """
    dims_to_mean = [d for d in da.dims if d != "year"]
    if dims_to_mean:
        return da.mean(dim=dims_to_mean, skipna=True)
    return da


def period_for_year(year: int, periods: list[dict[str, Any]]) -> str:
    """Resolve the climate period label corresponding to a given year.

    Iterates through ``periods`` in order and returns the first matching
    ``"period"`` label whose inclusive ``"start"`` and ``"end"`` bounds
    contain ``year``. Returns ``"unknown"`` if no range matches.

    Args:
        year: Calendar year to classify.
        periods: Sequence of period definitions, each containing ``"start"``,
            ``"end"``, and ``"period"`` keys.

    Returns:
        Matching period label string, or ``"unknown"`` when outside all ranges.
    """
    for p in periods:
        if int(p["start"]) <= int(year) <= int(p["end"]):
            return str(p["period"])
    return "unknown"


def annual_points_to_dataframe(
    da: xr.DataArray, periods: list[dict[str, Any]]
) -> pd.DataFrame:
    """Convert an annual DataArray into a wide DataFrame with period labels.

    Validates that ``da`` includes a ``"year"`` dimension, converts either the
    1D series or all stacked spatial dimensions (renamed ``point_0``,
    ``point_1``, ...) into a DataFrame with ``"Year"``, and inserts a
    ``"Period"`` column at index 1 using :func:`period_for_year`.

    Args:
        da: Input ``xarray.DataArray`` indexed by ``"year"`` and optional
            spatial dimensions.
        periods: Period definitions forwarded to :func:`period_for_year` to
            classify each year.

    Returns:
        A ``pandas.DataFrame`` containing ``"Year"``, ``"Period"``, and
        either the series column or ``point_<idx>`` columns.

    Raises:
        ValueError: If ``da`` is missing the ``"year"`` dimension.
    """
    if "year" not in da.dims:
        raise ValueError("DataArray is missing required 'year' dimension.")

    spatial_dims = [d for d in da.dims if d != "year"]
    if not spatial_dims:
        df = da.to_pandas().to_frame(name=da.name if da.name else "value")
        df = df.reset_index().rename(columns={"year": "Year"})
    else:
        da2 = da.stack(point=spatial_dims)
        df = da2.to_pandas()
        df.columns = [f"point_{i}" for i in range(len(df.columns))]
        df = df.reset_index().rename(columns={"year": "Year"})

    period_values = [period_for_year(int(y), periods) for y in df["Year"].values]
    df.insert(1, "Period", period_values)
    return df


def save_single_series(df: pd.DataFrame, out_dir: Path, stem: str) -> None:
    """Save a time-series DataFrame as comma-separated CSV and tab-separated TXT.

    Writes ``df`` without row indices to ``<out_dir>/<stem>.csv`` and
    ``<out_dir>/<stem>.txt``, then logs the saved filenames.

    Args:
        df: DataFrame containing the series to export.
        out_dir: Directory where the output files are written (assumed to
            exist).
        stem: Base filename without extension used for both outputs.

    Raises:
        OSError: If writing either output file fails.
    """
    out_csv = out_dir / f"{stem}.csv"
    out_txt = out_dir / f"{stem}.txt"
    df.to_csv(out_csv, index=False)
    df.to_csv(out_txt, sep="\t", index=False)
    logger.info("Saved %s and %s", out_csv.name, out_txt.name)


def save_netcdf_compressed(ds: xr.Dataset, out_path: Path) -> None:
    """Write an xarray Dataset to NetCDF using zlib compression.

    Applies ``zlib=True`` and ``complevel=4`` encoding to every variable in
    ``ds.data_vars``, closes the dataset handle deterministically via a
    context manager, and logs the saved filename.

    Args:
        ds: Dataset to serialize to disk.
        out_path: Destination NetCDF file path.

    Raises:
        OSError: If writing the NetCDF file fails.
    """
    encoding = {var: {"zlib": True, "complevel": 4} for var in ds.data_vars}
    ds.to_netcdf(out_path, encoding=encoding)
    logger.info("Saved %s", out_path.name)


def sort_and_remove_duplicate_years(da: xr.DataArray) -> xr.DataArray:
    """Sort an annual DataArray by ``year`` and drop duplicate year entries.

    Sorts ``da`` along ``"year"`` in ascending order and retains the first
    occurrence of each unique year value using positional indexing.

    Args:
        da: Input ``xarray.DataArray`` indexed by a ``"year"`` coordinate.

    Returns:
        A deduplicated ``xarray.DataArray`` sorted by ``"year"``.
    """
    da = da.sortby("year")
    values = da["year"].values
    _, unique_idx = np.unique(values, return_index=True)
    unique_idx = np.sort(unique_idx)
    return da.isel(year=unique_idx)


def combine_dataarrays(dataarrays: list[xr.DataArray]) -> xr.DataArray:
    """Concatenate annual DataArrays along ``year`` and deduplicate years.

    Joins ``dataarrays`` with an outer alignment along ``"year"`` using minimal
    coordinate merging and ``"override"`` compatibility, then delegates to
    :func:`sort_and_remove_duplicate_years`.

    Args:
        dataarrays: Non-empty sequence of annual ``xarray.DataArray`` objects
            to concatenate.

    Returns:
        A combined ``xarray.DataArray`` sorted by ``"year"`` with unique
        years.

    Raises:
        ValueError: If ``dataarrays`` is empty or cannot be concatenated.
    """
    combined = xr.concat(
        dataarrays,
        dim="year",
        coords="minimal",
        compat="override",
        join="outer",
    )
    return sort_and_remove_duplicate_years(combined)


def compute_heatwave_indices_for_period(
    period_info: dict[str, Any], settings: dict[str, Any]
) -> dict[str, xr.DataArray]:
    """Compute annual heatwave indices for a single climate period.

    Opens the period's TX and RH NetCDF files, normalizes units, aligns and
    subsets the time axis to ``[start, end]`` inclusive, computes daily and
    annual ``CDD_cooling``, ``Humidex`` (via ``pythermalcomfort`` or
    ``thermofeel``), and ``WBGT_simple``, applies optional cooling-season
    masks, and returns materialized annual ``DataArray`` objects before
    closing the input datasets.

    Args:
        period_info: Mapping with ``"period"``, ``"start"``, ``"end"``,
            ``"tx_path"``, and ``"rh_path"`` entries for the target period.
        settings: Configuration overrides for ``tbase_c``, ``cooling_start``,
            ``cooling_end``, ``humidex_engine``, ``humidex_model``,
            ``annual_agg_humidex``, ``annual_agg_wbgt``,
            ``apply_cooling_season_to_humidex``, and
            ``apply_cooling_season_to_wbgt``.

    Returns:
        Dictionary mapping ``"CDD_cooling"``, ``"Humidex"``, and
        ``"WBGT_simple"`` to loaded annual ``xarray.DataArray`` objects.

    Raises:
        FileNotFoundError: If either input NetCDF file does not exist.
        RuntimeError: If opening either NetCDF dataset fails.
        ValueError: If variables/time coordinates are missing, datasets have no
            overlapping time steps, no steps fall in ``[start, end]``, or
            ``humidex_engine`` is unsupported.
    """
    period_label = str(period_info["period"])
    start_year = int(period_info["start"])
    end_year = int(period_info["end"])
    tx_path = Path(period_info["tx_path"])
    rh_path = Path(period_info["rh_path"])

    tbase_c = float(settings.get("tbase_c", 26.0))
    cooling_start = str(settings.get("cooling_start", "05-01"))
    cooling_end = str(settings.get("cooling_end", "10-31"))
    humidex_engine = str(settings.get("humidex_engine", "pythermalcomfort")).lower().strip()
    humidex_model = str(settings.get("humidex_model", "masterson"))
    annual_agg_humidex = str(settings.get("annual_agg_humidex", "mean"))
    annual_agg_wbgt = str(settings.get("annual_agg_wbgt", "mean"))
    apply_cooling_humidex = bool(settings.get("apply_cooling_season_to_humidex", False))
    apply_cooling_wbgt = bool(settings.get("apply_cooling_season_to_wbgt", False))

    logger.info(
        "Period %s (%d-%d): TX=%s | RH=%s",
        period_label,
        start_year,
        end_year,
        tx_path,
        rh_path,
    )

    ds_tx = open_ds(tx_path)
    ds_rh = open_ds(rh_path)
    try:
        tx_var = find_main_variable(
            ds_tx, ["temperature", "maximum", "2m", "tx", "tasmax"]
        )
        rh_var = find_main_variable(
            ds_rh, ["humidity", "relative", "rh", "2m"]
        )

        tx = to_celsius_if_needed(ds_tx[tx_var])
        rh = rh_to_percent_if_needed(ds_rh[rh_var])

        tx, rh = xr.align(tx, rh, join="inner")
        if tx.sizes.get("time", 0) == 0:
            raise ValueError(
                f"No overlapping time steps after aligning TX and RH for {period_label} ({start_year}-{end_year})."
            )

        period_mask = (tx["time.year"] >= start_year) & (tx["time.year"] <= end_year)
        tx = tx.sel(time=period_mask)
        rh = rh.sel(time=period_mask)

        if tx.sizes.get("time", 0) == 0:
            raise ValueError(
                f"No time steps found within period {start_year}-{end_year}."
            )

        # 1) CDD_cooling
        tx_cooling = apply_cooling_season_mask(tx, cooling_start, cooling_end)
        cdd_daily = xr.where(tx_cooling > tbase_c, tx_cooling - tbase_c, 0.0).fillna(0.0)
        cdd_daily.name = "CDD_cooling"
        cdd_daily.attrs["long_name"] = (
            f"Cooling Degree Days daily contribution (TX - {tbase_c}C if TX>{tbase_c}C)"
        )
        cdd_daily.attrs["units"] = "C day"

        cdd_annual = annual_aggregate(cdd_daily, "sum")
        cdd_annual.name = "CDD_cooling"
        cdd_annual.attrs["long_name"] = (
            f"Annual Cooling Degree Days for cooling season {cooling_start} to {cooling_end}"
        )
        cdd_annual.attrs["units"] = "C day/year"

        # 2) Humidex
        if humidex_engine == "pythermalcomfort":
            humidex_values = pt_humidex(
                tdb=tx.values,
                rh=rh.values,
                model=humidex_model,
                round_output=False,
            ).humidex
            humidex_daily = xr.DataArray(
                humidex_values, coords=tx.coords, dims=tx.dims, name="Humidex"
            )
            humidex_daily.attrs["long_name"] = (
                f"Daily Humidex ({humidex_engine}, model={humidex_model})"
            )
            humidex_daily.attrs["units"] = "C"
        elif humidex_engine == "thermofeel":
            tdp_c = dew_point_tmp(tdb=tx.values, rh=rh.values)
            humidex_k = thermofeel.calculate_humidex(
                tx.values + 273.15,
                np.asarray(tdp_c) + 273.15,
            )
            humidex_values = np.asarray(humidex_k) - 273.15
            humidex_daily = xr.DataArray(
                humidex_values, coords=tx.coords, dims=tx.dims, name="Humidex"
            )
            humidex_daily.attrs["long_name"] = "Daily Humidex (thermofeel)"
            humidex_daily.attrs["units"] = "C"
        else:
            raise ValueError(
                f"Unsupported humidex_engine '{humidex_engine}'. Expected 'pythermalcomfort' or 'thermofeel'."
            )

        if apply_cooling_humidex:
            humidex_daily = apply_cooling_season_mask(
                humidex_daily, cooling_start, cooling_end
            )

        humidex_annual = annual_aggregate(humidex_daily, annual_agg_humidex)
        humidex_annual.name = "Humidex"
        humidex_annual.attrs["long_name"] = f"Annual {annual_agg_humidex} Humidex"
        humidex_annual.attrs["units"] = "C"

        # 3) WBGT_simple
        wbgt_simple_k = thermofeel.calculate_wbgt_simple(tx.values + 273.15, rh.values)
        wbgt_simple_c = np.asarray(wbgt_simple_k) - 273.15
        wbgt_daily = xr.DataArray(
            wbgt_simple_c, coords=tx.coords, dims=tx.dims, name="WBGT_simple"
        )
        wbgt_daily.attrs["long_name"] = "Daily simplified Wet Bulb Globe Temperature"
        wbgt_daily.attrs["units"] = "C"

        if apply_cooling_wbgt:
            wbgt_daily = apply_cooling_season_mask(
                wbgt_daily, cooling_start, cooling_end
            )

        wbgt_annual = annual_aggregate(wbgt_daily, annual_agg_wbgt)
        wbgt_annual.name = "WBGT_simple"
        wbgt_annual.attrs["long_name"] = f"Annual {annual_agg_wbgt} simplified WBGT"
        wbgt_annual.attrs["units"] = "C"

        return {
            "CDD_cooling": cdd_annual.load(),
            "Humidex": humidex_annual.load(),
            "WBGT_simple": wbgt_annual.load(),
        }
    finally:
        ds_tx.close()
        ds_rh.close()


def build_periods_from_config(
    hw_cfg: dict[str, Any],
    scenario_name: str,
    tx_prefix: str,
    rh_prefix: str,
) -> list[dict[str, Any]]:
    """Build period metadata specifications for a given climate scenario.

    Uses explicit scenario period definitions from ``hw_cfg["scenarios"]`` when
    present, resolving per-period ``tx_path`` and ``rh_path`` entries (or
    defaulting them under ``hist_dir`` or ``crop_dir``). Otherwise falls back
    to default ``HIST`` (1980–2004), ``P1`` (2025–2049), and ``P2``
    (2075–2099) period definitions.

    Args:
        hw_cfg: Heatwave configuration dictionary containing optional
            ``"hist_dir"`` and ``"scenarios"`` mappings.
        scenario_name: Key identifying the target scenario in ``hw_cfg["scenarios"]``
            and fallback ``output_cropped_<scenario_name>`` directory.
        tx_prefix: Filename prefix for daily maximum temperature NetCDF files.
        rh_prefix: Filename prefix for relative humidity NetCDF files.

    Returns:
        A list of period dictionaries, each containing ``"period"``,
        ``"start"``, ``"end"``, ``"tx_path"``, and ``"rh_path"`` keys.
    """
    hist_dir = Path(hw_cfg.get("hist_dir", "output_cropped"))
    scenarios = hw_cfg.get("scenarios", {})
    scen_cfg = scenarios.get(scenario_name)

    if scen_cfg and scen_cfg.get("periods"):
        crop_dir = Path(scen_cfg.get("crop_dir", f"output_cropped_{scenario_name}"))
        built = []
        for p in scen_cfg["periods"]:
            base_dir = hist_dir if p.get("use_hist_dir", False) else crop_dir
            start_y = int(p["start"])
            end_y = int(p["end"])
            built.append(
                {
                    "period": str(p["period"]),
                    "start": start_y,
                    "end": end_y,
                    "tx_path": Path(p.get("tx_path") or (base_dir / f"{tx_prefix}-{start_y}-{end_y}.nc")),
                    "rh_path": Path(p.get("rh_path") or (base_dir / f"{rh_prefix}-{start_y}-{end_y}.nc")),
                }
            )
        return built

    crop_dir = Path(f"output_cropped_{scenario_name}")
    return [
        {
            "period": "HIST",
            "start": 1980,
            "end": 2004,
            "tx_path": hist_dir / f"{tx_prefix}-1980-2004.nc",
            "rh_path": hist_dir / f"{rh_prefix}-1980-2004.nc",
        },
        {
            "period": "P1",
            "start": 2025,
            "end": 2049,
            "tx_path": crop_dir / f"{tx_prefix}-2025-2049.nc",
            "rh_path": crop_dir / f"{rh_prefix}-2025-2049.nc",
        },
        {
            "period": "P2",
            "start": 2075,
            "end": 2099,
            "tx_path": crop_dir / f"{tx_prefix}-2075-2099.nc",
            "rh_path": crop_dir / f"{rh_prefix}-2075-2099.nc",
        },
    ]


def run_scenario(
    scenario_name: str,
    out_dir: Path,
    periods: list[dict[str, Any]],
    settings: dict[str, Any],
) -> None:
    """Compute, combine, and export annual heatwave indices for a scenario.

    Iterates over ``periods``, validates input TX/RH NetCDF availability
    (raising ``FileNotFoundError`` when ``require_all_periods`` is true or
    skipping missing periods with a warning), computes per-period indices via
    :func:`compute_heatwave_indices_for_period`, concatenates and deduplicates
    annual fields, and exports spatial-mean CSV/TXT tables, compressed NetCDF
    datasets, and point-level tables.

    Args:
        scenario_name: Name of the climate scenario being processed.
        out_dir: Directory where tabular and NetCDF scenario outputs are saved.
        periods: Sequence of period specification dicts passed to
            :func:`compute_heatwave_indices_for_period`.
        settings: Scenario configuration overrides for ``require_all_periods``,
            ``tbase_c``, ``cooling_start``, ``cooling_end``,
            ``annual_agg_humidex``, and ``annual_agg_wbgt``.

    Raises:
        FileNotFoundError: If required TX/RH files are missing and
            ``require_all_periods`` is enabled.
        ValueError: If no periods are processed, if annual ``year`` axes
            disagree across indices, or if datasets lack required coordinates.
        OSError: If writing CSV, TXT, or NetCDF outputs fails.
    """
    require_all_periods = bool(settings.get("require_all_periods", True))
    tbase_c = float(settings.get("tbase_c", 26.0))
    cooling_start = str(settings.get("cooling_start", "05-01"))
    cooling_end = str(settings.get("cooling_end", "10-31"))
    annual_agg_humidex = str(settings.get("annual_agg_humidex", "mean"))
    annual_agg_wbgt = str(settings.get("annual_agg_wbgt", "mean"))

    out_dir.mkdir(parents=True, exist_ok=True)

    cdd_list: list[xr.DataArray] = []
    humidex_list: list[xr.DataArray] = []
    wbgt_list: list[xr.DataArray] = []
    used_periods: list[dict[str, Any]] = []

    for p in periods:
        tx_path = Path(p["tx_path"])
        rh_path = Path(p["rh_path"])
        missing = [str(pth) for pth in (tx_path, rh_path) if not pth.exists()]

        if missing:
            msg = (
                f"Missing files for {scenario_name} / {p['period']} ({p['start']}-{p['end']}):\n"
                + "\n".join(missing)
            )
            if require_all_periods:
                raise FileNotFoundError(msg)
            logger.warning("%s — skipping period %s", msg, p["period"])
            continue

        res = compute_heatwave_indices_for_period(p, settings)
        cdd_list.append(res["CDD_cooling"])
        humidex_list.append(res["Humidex"])
        wbgt_list.append(res["WBGT_simple"])
        used_periods.append(p)

    if not used_periods:
        raise ValueError(f"No periods processed for scenario '{scenario_name}'.")

    cdd_all = combine_dataarrays(cdd_list)
    humidex_all = combine_dataarrays(humidex_list)
    wbgt_all = combine_dataarrays(wbgt_list)

    try:
        cdd_ts = spatial_mean_over_non_year_dims(cdd_all)
        humidex_ts = spatial_mean_over_non_year_dims(humidex_all)
        wbgt_ts = spatial_mean_over_non_year_dims(wbgt_all)

        years = cdd_ts["year"].values
        if not np.array_equal(years, humidex_ts["year"].values):
            raise ValueError("Humidex years do not match CDD_cooling years.")
        if not np.array_equal(years, wbgt_ts["year"].values):
            raise ValueError("WBGT_simple years do not match CDD_cooling years.")

        period_col = [period_for_year(int(y), used_periods) for y in years]
        df_all = (
            pd.DataFrame(
                {
                    "Year": years.astype(int),
                    "Period": period_col,
                    "CDD_cooling": cdd_ts.values,
                    "Humidex": humidex_ts.values,
                    "WBGT_simple": wbgt_ts.values,
                }
            )
            .sort_values(["Year", "Period"])
            .reset_index(drop=True)
        )

        combined_csv = out_dir / "annual_heatwave_output_1_3_spatial_mean.csv"
        combined_txt = out_dir / "annual_heatwave_output_1_3_spatial_mean.txt"
        df_all.to_csv(combined_csv, index=False)
        df_all.to_csv(combined_txt, sep="\t", index=False)

        save_single_series(
            df_all[["Year", "Period", "CDD_cooling"]],
            out_dir,
            "CDD_cooling_annual_spatial_mean",
        )
        save_single_series(
            df_all[["Year", "Period", "Humidex"]],
            out_dir,
            "HUMIDEX_annual_spatial_mean",
        )
        save_single_series(
            df_all[["Year", "Period", "WBGT_simple"]],
            out_dir,
            "WBGT_simple_annual_spatial_mean",
        )

        periods_summary = ", ".join(
            [f"{p['period']} ({p['start']}-{p['end']})" for p in used_periods]
        )

        fields_ds = xr.Dataset(
            {
                "CDD_cooling": cdd_all,
                "Humidex": humidex_all,
                "WBGT_simple": wbgt_all,
            },
            attrs={
                "scenario": scenario_name,
                "periods": periods_summary,
                "description": (
                    f"Annual heatwave-related indices. "
                    f"CDD_cooling for {cooling_start}-{cooling_end} with Tbase={tbase_c}C. "
                    f"Humidex and WBGT_simple from TX and RH."
                ),
            },
        )
        save_netcdf_compressed(fields_ds, out_dir / "annual_heatwave_output_1_3_fields.nc")
        fields_ds.close()

        for var_name, da_var, stem in (
            ("CDD_cooling", cdd_all, "CDD_cooling_annual_fields"),
            ("Humidex", humidex_all, "HUMIDEX_annual_fields"),
            ("WBGT_simple", wbgt_all, "WBGT_simple_annual_fields"),
        ):
            ds_single = xr.Dataset({var_name: da_var})
            save_netcdf_compressed(ds_single, out_dir / f"{stem}.nc")
            ds_single.close()

        spatial_mean_ds = xr.Dataset(
            {
                "CDD_cooling": xr.DataArray(
                    df_all["CDD_cooling"].values,
                    coords={"year": df_all["Year"].values},
                    dims=("year",),
                    attrs={
                        "long_name": "Annual spatial mean Cooling Degree Days",
                        "units": "C day/year",
                    },
                ),
                "Humidex": xr.DataArray(
                    df_all["Humidex"].values,
                    coords={"year": df_all["Year"].values},
                    dims=("year",),
                    attrs={
                        "long_name": f"Annual spatial mean {annual_agg_humidex} Humidex",
                        "units": "C",
                    },
                ),
                "WBGT_simple": xr.DataArray(
                    df_all["WBGT_simple"].values,
                    coords={"year": df_all["Year"].values},
                    dims=("year",),
                    attrs={
                        "long_name": f"Annual spatial mean {annual_agg_wbgt} simplified WBGT",
                        "units": "C",
                    },
                ),
            },
            attrs={"scenario": scenario_name, "periods": periods_summary},
        )
        save_netcdf_compressed(
            spatial_mean_ds, out_dir / "annual_heatwave_output_1_3_spatial_mean.nc"
        )
        spatial_mean_ds.close()

        for var_name, stem in (
            ("CDD_cooling", "CDD_cooling_annual_spatial_mean"),
            ("Humidex", "HUMIDEX_annual_spatial_mean"),
            ("WBGT_simple", "WBGT_simple_annual_spatial_mean"),
        ):
            ds_ts = xr.Dataset(
                {
                    var_name: xr.DataArray(
                        df_all[var_name].values,
                        coords={"year": df_all["Year"].values},
                        dims=("year",),
                    )
                }
            )
            save_netcdf_compressed(ds_ts, out_dir / f"{stem}.nc")
            ds_ts.close()

        for da_var, stem in (
            (cdd_all, "CDD_cooling_annual_by_point"),
            (humidex_all, "HUMIDEX_annual_by_point"),
            (wbgt_all, "WBGT_simple_annual_by_point"),
        ):
            pts_df = annual_points_to_dataframe(da_var, used_periods)
            save_single_series(pts_df, out_dir, stem)

        logger.info(
            "Completed scenario '%s' (%s, years=%d..%d, n=%d) in %s",
            scenario_name,
            periods_summary,
            int(df_all["Year"].min()),
            int(df_all["Year"].max()),
            len(df_all),
            out_dir.resolve(),
        )
    finally:
        cdd_all.close()
        humidex_all.close()
        wbgt_all.close()


def run_from_snakemake(smk: Any) -> None:
    """Execute the heatwave scenario pipeline from a Snakemake rule object.

    Extracts ``heatwave_periods`` settings and TX/RH filename prefixes from
    ``smk.config``, resolves the scenario name from ``smk.params.scenario`` or
    ``smk.wildcards.scenario`` (defaulting to ``"rcp_4.5"``), determines the
    output directory from ``params.out_dir``, ``output.combined_csv``, or a
    configured fallback path, and runs :func:`run_scenario`.

    Args:
        smk: Snakemake execution context object exposing ``config``,
            ``params``, ``wildcards``, and ``output`` attributes.

    Raises:
        FileNotFoundError: If required TX/RH files are missing and
            ``require_all_periods`` is enabled.
        ValueError: If no periods are processed or dataset alignment fails.
        OSError: If writing scenario outputs fails.
    """
    cfg = getattr(smk, "config", {}) or {}
    hw_cfg = cfg.get("heatwave_periods", {}) if isinstance(cfg, dict) else {}
    tx_prefix = str(cfg.get("tx_filename", "maximum_2m_temperature_in_the_last_24_hours"))
    rh_prefix = str(cfg.get("rh_filename", "2m_relative_humidity"))

    scenario_name = str(
        getattr(smk.params, "scenario", None)
        or getattr(smk.wildcards, "scenario", None)
        or "rcp_4.5"
    )

    out_dir_param = getattr(smk.params, "out_dir", None)
    if out_dir_param:
        out_dir = Path(out_dir_param)
    elif getattr(smk.output, "combined_csv", None):
        out_dir = Path(smk.output.combined_csv).parent
    else:
        out_root = Path(hw_cfg.get("out_root", "output_final_merged"))
        out_dir = out_root / scenario_name / "heatwave_output_1_3"

    periods = build_periods_from_config(hw_cfg, scenario_name, tx_prefix, rh_prefix)
    run_scenario(
        scenario_name=scenario_name,
        out_dir=out_dir,
        periods=periods,
        settings=hw_cfg,
    )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for standalone heatwave index computation.

    Defines options for target scenarios, output/historical directories,
    ``CDD_cooling`` baseline and cooling-season bounds, ``Humidex`` and
    ``WBGT_simple`` engines/aggregations, optional cooling-season masking,
    and missing-period handling.

    Returns:
        Parsed ``argparse.Namespace`` containing CLI configuration values.
    """
    parser = argparse.ArgumentParser(
        description="Compute multi-period annual CDD_cooling, Humidex, and WBGT_simple indices."
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=["rcp_4.5", "rcp_8.5"],
        help="Scenario names to process.",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("output_final_merged"),
        help="Root output directory.",
    )
    parser.add_argument(
        "--hist-dir",
        type=Path,
        default=Path("output_cropped"),
        help="Directory containing historical (1980-2004) NetCDF files.",
    )
    parser.add_argument("--tbase-c", type=float, default=26.0)
    parser.add_argument("--cooling-start", type=str, default="05-01")
    parser.add_argument("--cooling-end", type=str, default="10-31")
    parser.add_argument("--humidex-engine", type=str, default="pythermalcomfort")
    parser.add_argument("--humidex-model", type=str, default="masterson")
    parser.add_argument("--annual-agg-humidex", type=str, default="mean")
    parser.add_argument("--annual-agg-wbgt", type=str, default="mean")
    parser.add_argument("--apply-cooling-season-to-humidex", action="store_true")
    parser.add_argument("--apply-cooling-season-to-wbgt", action="store_true")
    parser.add_argument("--allow-missing-periods", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run the standalone CLI heatwave index pipeline across scenarios.

    Initializes logging, parses CLI arguments, constructs the configuration
    dictionary and TX/RH filename prefixes, and executes
    :func:`run_scenario` for each requested scenario under ``args.out_root``.

    Raises:
        FileNotFoundError: If required TX/RH files are missing and
            ``--allow-missing-periods`` is not set.
        ValueError: If no periods are processed or dataset alignment fails.
        OSError: If writing scenario outputs fails.
    """
    configure_logging()
    args = parse_args()
    tx_prefix = "maximum_2m_temperature_in_the_last_24_hours"
    rh_prefix = "2m_relative_humidity"
    hw_cfg = {
        "hist_dir": str(args.hist_dir),
        "require_all_periods": not args.allow_missing_periods,
        "tbase_c": args.tbase_c,
        "cooling_start": args.cooling_start,
        "cooling_end": args.cooling_end,
        "humidex_engine": args.humidex_engine,
        "humidex_model": args.humidex_model,
        "annual_agg_humidex": args.annual_agg_humidex,
        "annual_agg_wbgt": args.annual_agg_wbgt,
        "apply_cooling_season_to_humidex": args.apply_cooling_season_to_humidex,
        "apply_cooling_season_to_wbgt": args.apply_cooling_season_to_wbgt,
    }
    for scen in args.scenarios:
        periods = build_periods_from_config(hw_cfg, scen, tx_prefix, rh_prefix)
        out_dir = args.out_root / scen / "heatwave_output_1_3"
        run_scenario(
            scenario_name=scen,
            out_dir=out_dir,
            periods=periods,
            settings=hw_cfg,
        )


if __name__ == "__main__":
    if "snakemake" in globals():
        configure_logging()
        run_from_snakemake(snakemake)
    else:
        main()
