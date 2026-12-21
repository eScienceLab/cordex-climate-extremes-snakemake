"""Compute multi-period annual precipitation indices (R20mm, Rx5day, and CDD) from NetCDF files.

Normalizes precipitation units and time steps to daily totals, aggregates
spatial means and point tables, and exports compressed NetCDF, CSV, and TXT
outputs under Snakemake execution.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr


def find_main_variable(ds: xr.Dataset) -> str:
    """Identify the primary precipitation variable with a ``time`` dimension.

    Filters ``ds.data_vars`` to variables containing ``"time"``, returns the
    only candidate if unambiguous, and otherwise ranks matches by
    case-insensitive precipitation keywords.

    Args:
        ds: Input ``xarray.Dataset`` to inspect.

    Returns:
        Name of the selected precipitation variable in ``ds``.

    Raises:
        ValueError: If no variable in ``ds`` includes a ``"time"`` dimension.
    """
    candidates = [var for var in ds.data_vars if "time" in ds[var].dims]
    if not candidates:
        raise ValueError(
            f"No data variable with 'time' dimension found. Available variables: {list(ds.data_vars)}"
        )

    if len(candidates) == 1:
        return candidates[0]

    preferred_keywords = ["precip", "precipitation", "rain", "rr", "prcp", "flux"]
    scored = []
    for var in candidates:
        score = sum(1 for kw in preferred_keywords if kw.lower() in var.lower())
        scored.append((score, var))

    scored.sort(reverse=True)
    return scored[0][1]


def infer_constant_timestep_seconds(time_coord: xr.DataArray) -> float:
    """Compute and validate a constant time step in seconds.

    Supports both ``numpy.datetime64`` and ``cftime`` time coordinates,
    requiring at least two steps and uniform spacing across the series.

    Args:
        time_coord: Coordinate or ``DataArray`` containing ordered time values.

    Returns:
        Constant time-step duration in seconds.

    Raises:
        ValueError: If fewer than two time steps exist or spacing is not
            constant.
    """
    time_values = time_coord.values
    if len(time_values) < 2:
        raise ValueError("Not enough time steps to infer time step.")

    diffs = np.diff(time_values)
    # Handle both numpy datetime64 and cftime objects
    if np.issubdtype(diffs.dtype, np.timedelta64):
        diffs_sec = (diffs / np.timedelta64(1, "s")).astype(float)
    else:
        diffs_sec = np.array([d.total_seconds() for d in diffs], dtype=float)

    if not np.allclose(diffs_sec, diffs_sec[0]):
        raise ValueError(
            f"Time step is not constant ({diffs_sec[:5]}). Cannot convert precipitation flux reliably."
        )

    return float(diffs_sec[0])


def convert_precip_to_daily_mm(da: xr.DataArray) -> xr.DataArray:
    """Convert precipitation flux, amount, or sub-daily series to ``mm/day``.

    Sorts ``da`` along ``"time"``, normalizes flux/amount/daily units,
    aggregates sub-daily steps into ``1D`` totals, and updates ``units`` and
    ``long_name`` metadata.

    Args:
        da: Input ``xarray.DataArray`` with a ``"time"`` dimension.

    Returns:
        Daily precipitation ``DataArray`` in ``mm/day``.

    Raises:
        ValueError: If ``"time"`` is missing, time spacing is non-constant, or
            the time step exceeds 24 hours.
    """
    if "time" not in da.dims:
        raise ValueError("Precipitation variable does not have a 'time' dimension.")

    da = da.sortby("time")
    units = str(da.attrs.get("units", "")).strip().lower()

    flux_units = {
        "kg m-2 s-1",
        "kg m^-2 s^-1",
        "kg/m^2/s",
        "kg m**-2 s**-1",
    }
    daily_units = {
        "mm/day",
        "mm d-1",
        "mm per day",
        "mm day-1",
    }
    amount_units = {
        "mm",
        "millimeter",
        "millimeters",
    }

    if units in daily_units:
        rr_daily = da.copy()
        rr_daily.attrs = dict(da.attrs)
        rr_daily.attrs["units"] = "mm/day"
        return rr_daily

    step_seconds = infer_constant_timestep_seconds(da["time"])

    if units in flux_units or units == "":
        rr_step = (da * step_seconds).astype("float32")
        rr_step.attrs = dict(da.attrs)
        rr_step.attrs["units"] = "mm"
    elif units in amount_units:
        rr_step = da.copy()
        rr_step.attrs = dict(da.attrs)
        rr_step.attrs["units"] = "mm"
    else:
        print(
            f"Warning: unknown precipitation units '{units}'. Continuing without unit conversion."
        )
        rr_step = da.copy()

    if np.isclose(step_seconds, 86400.0):
        rr_daily = rr_step
    elif step_seconds < 86400.0:
        rr_daily = rr_step.resample(time="1D").sum(skipna=True)
    else:
        raise ValueError(
            f"Time step is larger than daily ({step_seconds} seconds). "
            "Rx5day, R20mm, and CDD require daily data."
        )

    rr_daily.attrs = dict(rr_step.attrs)
    rr_daily.attrs["units"] = "mm/day"
    if "long_name" in rr_daily.attrs:
        rr_daily.attrs["long_name"] = (
            f"{rr_daily.attrs['long_name']} (daily precipitation in mm/day)"
        )
    else:
        rr_daily.attrs["long_name"] = "Daily precipitation in mm/day"

    return rr_daily


def max_consecutive_dry_1d(arr_1d: np.ndarray, dry_threshold: float) -> float:
    """Compute the longest run of consecutive finite values below ``dry_threshold``.

    Resets the active dry streak whenever a value is non-finite or greater than
    or equal to ``dry_threshold``.

    Args:
        arr_1d: 1D array of daily precipitation values.
        dry_threshold: Upper bound (exclusive) defining a dry day.

    Returns:
        Maximum consecutive dry-day run length as a ``float``.
    """
    max_run = 0
    current_run = 0

    for val in arr_1d:
        if np.isfinite(val) and val < dry_threshold:
            current_run += 1
            if current_run > max_run:
                max_run = current_run
        else:
            current_run = 0

    return float(max_run)


def compute_cdd_annual(rr: xr.DataArray, dry_threshold: float) -> xr.DataArray:
    """Compute annual maximum consecutive dry days (CDD) per spatial point.

    Groups daily precipitation ``rr`` by calendar year, reshapes each year's
    spatial grid into 1D series, evaluates :func:`max_consecutive_dry_1d`,
    and stacks the results into an annual ``DataArray``.

    Args:
        rr: Daily precipitation ``DataArray`` with ``"time"`` and at least one
            spatial dimension.
        dry_threshold: Precipitation threshold (in ``mm/day``) below which a
            day counts as dry.

    Returns:
        Annual CDD ``DataArray`` indexed by ``"year"`` and spatial dimensions.

    Raises:
        ValueError: If ``rr`` has no spatial/point dimensions besides ``"time"``.
    """
    other_dims = [d for d in rr.dims if d != "time"]
    if not other_dims:
        raise ValueError("No spatial/point dimension found besides 'time'.")

    rr = rr.transpose("time", *other_dims)
    years = np.unique(rr["time.year"].values)
    cdd_list = []

    for y in years:
        rr_year = rr.sel(time=rr["time.year"] == y)
        arr = rr_year.values
        arr_2d = arr.reshape(arr.shape[0], -1)
        cdd_year = np.zeros(arr_2d.shape[1], dtype=np.float32)

        for i in range(arr_2d.shape[1]):
            cdd_year[i] = max_consecutive_dry_1d(
                arr_2d[:, i], dry_threshold=dry_threshold
            )

        cdd_year = cdd_year.reshape(arr.shape[1:])
        cdd_list.append(cdd_year)

    coords = {"year": years}
    for d in other_dims:
        if d in rr.coords:
            coords[d] = rr.coords[d]

    cdd_annual = xr.DataArray(
        data=np.stack(cdd_list, axis=0),
        coords=coords,
        dims=["year"] + other_dims,
        name="CDD",
    )
    cdd_annual.attrs["long_name"] = (
        f"Annual maximum consecutive dry days (RR < {dry_threshold} mm)"
    )
    cdd_annual.attrs["units"] = "days"
    return cdd_annual


def compute_indices_for_one_file(
    nc_path: Path,
    start_year: int,
    end_year: int,
    r20_threshold: float,
    dry_threshold: float,
) -> dict[str, xr.DataArray]:
    """Compute annual ``R20mm``, ``Rx5day``, and ``CDD`` for one NetCDF file.

    Opens ``nc_path``, normalizes precipitation to daily ``mm/day``, subsets
    to ``[start_year, end_year]`` inclusive, computes the three indices,
    materializes them in memory, and closes the dataset handle.

    Args:
        nc_path: Path to the input precipitation NetCDF file.
        start_year: First calendar year to include.
        end_year: Last calendar year to include.
        r20_threshold: Minimum daily precipitation (``mm/day``) for ``R20mm``.
        dry_threshold: Maximum daily precipitation (``mm/day``) for dry days
            in ``CDD``.

    Returns:
        Dictionary mapping ``"R20mm"``, ``"Rx5day"``, and ``"CDD"`` to
        loaded annual ``xarray.DataArray`` objects.

    Raises:
        FileNotFoundError: If ``nc_path`` does not exist.
        ValueError: If no variable has ``"time"``, time conversion fails, or
            no records fall in ``[start_year, end_year]``.
    """
    if not nc_path.exists():
        raise FileNotFoundError(f"Input file not found: {nc_path}")

    ds = xr.open_dataset(nc_path, decode_times=True)
    try:
        print(f"      File: {nc_path}")
        print(f"      Dataset variables: {list(ds.data_vars)}")
        print(f"      Dataset dims: {dict(ds.sizes)}")

        var_name = find_main_variable(ds)
        da = ds[var_name]
        print(f"      Using variable: {var_name}")
        print(f"      Original units: {da.attrs.get('units', 'UNKNOWN')}")

        rr = convert_precip_to_daily_mm(da)
        rr = rr.sel(
            time=(rr["time.year"] >= start_year) & (rr["time.year"] <= end_year)
        )

        if rr.sizes.get("time", 0) == 0:
            raise ValueError(
                f"No time steps found in period {start_year}-{end_year} for file {nc_path}"
            )

        print(f"      Units after conversion: {rr.attrs.get('units', 'UNKNOWN')}")

        r20_annual = (rr >= r20_threshold).groupby("time.year").sum(dim="time")
        r20_annual.name = "R20mm"
        r20_annual.attrs["long_name"] = (
            f"Annual count of days with precipitation >= {r20_threshold} mm"
        )
        r20_annual.attrs["units"] = "days/year"

        rr_5day = rr.rolling(time=5, min_periods=5).sum()
        rx5day_annual = rr_5day.groupby("time.year").max(dim="time")
        rx5day_annual.name = "Rx5day"
        rx5day_annual.attrs["long_name"] = (
            "Annual maximum consecutive 5-day precipitation"
        )
        rx5day_annual.attrs["units"] = "mm"

        cdd_annual = compute_cdd_annual(rr, dry_threshold=dry_threshold)

        return {
            "R20mm": r20_annual.load(),
            "Rx5day": rx5day_annual.load(),
            "CDD": cdd_annual.load(),
        }
    finally:
        ds.close()


def sort_and_remove_duplicate_years(da: xr.DataArray) -> xr.DataArray:
    """Sort an annual DataArray by ``year`` and keep the first occurrence of duplicates.

    Args:
        da: Annual ``xarray.DataArray`` indexed by ``"year"``.

    Returns:
        Deduplicated ``DataArray`` ordered ascending by ``"year"``.
    """
    da = da.sortby("year")
    values = da["year"].values
    _, unique_idx = np.unique(values, return_index=True)
    unique_idx = np.sort(unique_idx)
    return da.isel(year=unique_idx)


def combine_dataarrays(dataarrays: list[xr.DataArray]) -> xr.DataArray:
    """Concatenate annual DataArrays along ``year`` and deduplicate years.

    Uses outer alignment with minimal coordinate merging and ``"override"``
    compatibility before delegating to :func:`sort_and_remove_duplicate_years`.

    Args:
        dataarrays: Non-empty list of annual ``xarray.DataArray`` objects.

    Returns:
        Combined ``DataArray`` sorted by ``"year"`` with unique years.
    """
    combined = xr.concat(
        dataarrays,
        dim="year",
        coords="minimal",
        compat="override",
        join="outer",
    )
    return sort_and_remove_duplicate_years(combined)


def spatial_mean_over_non_year_dims(da: xr.DataArray) -> xr.DataArray:
    """Average a DataArray over all dimensions except ``year``.

    Args:
        da: Input ``xarray.DataArray``.

    Returns:
        Spatially averaged ``DataArray``, or ``da`` unchanged if no non-``year``
        dimensions exist.
    """
    dims_to_mean = [d for d in da.dims if d != "year"]
    if dims_to_mean:
        return da.mean(dim=dims_to_mean, skipna=True)
    return da


def period_for_year(year: int, periods: list[dict]) -> str:
    """Map a calendar year to its matching climate period label.

    Args:
        year: Calendar year to classify.
        periods: Sequence of period dicts with ``"start"``, ``"end"``, and
            ``"period"`` keys.

    Returns:
        Matching period label, or ``"unknown"`` if no range matches.
    """
    for p in periods:
        if p["start"] <= int(year) <= p["end"]:
            return p["period"]
    return "unknown"


def annual_points_to_dataframe(da: xr.DataArray, periods: list[dict]) -> pd.DataFrame:
    """Convert an annual spatial DataArray into a wide point-level DataFrame.

    Stacks non-``"year"`` dimensions into ``point_0``, ``point_1``, ...
    columns and prepends a ``"Period"`` column using :func:`period_for_year`.

    Args:
        da: Annual ``xarray.DataArray`` containing a ``"year"`` dimension.
        periods: Period definitions used to assign ``"Period"`` labels.

    Returns:
        DataFrame indexed by ``"Year"`` with ``"Period"`` and point columns.

    Raises:
        ValueError: If ``da`` does not include a ``"year"`` dimension.
    """
    if "year" not in da.dims:
        raise ValueError("DataArray does not have a 'year' dimension.")

    spatial_dims = [d for d in da.dims if d != "year"]
    if not spatial_dims:
        df = da.to_pandas().to_frame(name=da.name if da.name else "value")
    else:
        da2 = da.stack(point=spatial_dims)
        df = da2.to_pandas()
        df.columns = [f"point_{i}" for i in range(len(df.columns))]

    df.index.name = "Year"
    period_values = [period_for_year(y, periods) for y in df.index.values]
    df.insert(0, "Period", period_values)
    return df


def save_netcdf_compressed(ds: xr.Dataset, out_path: Path) -> None:
    """Write an xarray Dataset to NetCDF with zlib compression.

    Args:
        ds: Dataset to serialize.
        out_path: Destination NetCDF file path.
    """
    encoding = {var: {"zlib": True, "complevel": 4} for var in ds.data_vars}
    ds.to_netcdf(out_path, encoding=encoding)


def build_periods_for_scenario(cfg: dict, scenario_name: str) -> list[dict]:
    """Build ordered period specs and cropped precipitation file paths.

    Includes the historical period when ``include_historical`` is enabled,
    followed by each entry in ``future_periods``.

    Args:
        cfg: Pipeline configuration dictionary.
        scenario_name: Climate scenario identifier (e.g., ``"rcp_4.5"``).

    Returns:
        List of period dictionaries containing ``"period"``, ``"start"``,
        ``"end"``, and ``"path"``.
    """
    include_historical = bool(cfg.get("include_historical", False))
    hist_start = int(cfg.get("hist_start_year", cfg["start_year"]))
    hist_end = int(cfg.get("hist_end_year", cfg["end_year"]))
    future_periods = cfg.get("future_periods", [])

    periods = []
    if include_historical:
        hist_dir = Path(cfg.get("hist_dir", "output_cropped"))
        periods.append(
            {
                "period": "HIST",
                "start": hist_start,
                "end": hist_end,
                "path": hist_dir
                / f"mean_precipitation_flux_{hist_start}_{hist_end}_CROPPED.nc",
            }
        )

    for p in future_periods:
        start = int(p["start"])
        end = int(p["end"])
        periods.append(
            {
                "period": p["period"],
                "start": start,
                "end": end,
                "path": Path(f"output_cropped_{scenario_name}/{scenario_name}")
                / f"mean_precipitation_flux_{start}_{end}_CROPPED.nc",
            }
        )

    return periods


def run_precip_indices(cfg: dict, scenario_name: str, out_dir: Path) -> None:
    """Compute, combine, and export annual precipitation indices for a scenario.

    Processes available periods via :func:`compute_indices_for_one_file`,
    concatenates and deduplicates annual fields, verifies aligned year axes,
    writes combined and per-index CSV/TXT spatial-mean and point tables, saves
    a compressed NetCDF dataset, and prints diagnostic summaries.

    Args:
        cfg: Pipeline configuration dictionary.
        scenario_name: Climate scenario identifier being processed.
        out_dir: Output directory for exported tables and NetCDF files.

    Raises:
        FileNotFoundError: If a period file is missing and
            ``require_all_periods`` is true.
        ValueError: If no periods are processed or index year axes disagree.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    require_all_periods = bool(cfg.get("require_all_periods", False))
    r20_threshold = float(cfg.get("r20_threshold", 20.0))
    dry_threshold = float(cfg.get("dry_threshold", 1.0))

    periods = build_periods_for_scenario(cfg, scenario_name)

    print("=" * 70)
    print(f"Scenario: {scenario_name}")
    print("=" * 70)

    r20_list = []
    rx5day_list = []
    cdd_list = []
    used_periods = []

    for p in periods:
        period_label = p["period"]
        nc_path = p["path"]
        start_year = p["start"]
        end_year = p["end"]

        print(f"\n   Period: {period_label} ({start_year}-{end_year})")
        if not nc_path.exists():
            msg = f"Missing file for {scenario_name} / {period_label} ({start_year}-{end_year}): {nc_path}"
            if require_all_periods:
                raise FileNotFoundError(msg)
            print(f"   {msg}")
            print("   Skipping period.")
            continue

        result = compute_indices_for_one_file(
            nc_path=nc_path,
            start_year=start_year,
            end_year=end_year,
            r20_threshold=r20_threshold,
            dry_threshold=dry_threshold,
        )
        r20_list.append(result["R20mm"])
        rx5day_list.append(result["Rx5day"])
        cdd_list.append(result["CDD"])
        used_periods.append(p)

    if not used_periods:
        raise ValueError(f"No periods processed for scenario {scenario_name}.")

    r20_all = combine_dataarrays(r20_list)
    rx5day_all = combine_dataarrays(rx5day_list)
    cdd_all = combine_dataarrays(cdd_list)

    r20_ts = spatial_mean_over_non_year_dims(r20_all)
    rx5day_ts = spatial_mean_over_non_year_dims(rx5day_all)
    cdd_ts = spatial_mean_over_non_year_dims(cdd_all)

    years = r20_ts["year"].values
    if not np.array_equal(years, rx5day_ts["year"].values):
        raise ValueError("Rx5day years do not match R20mm years.")
    if not np.array_equal(years, cdd_ts["year"].values):
        raise ValueError("CDD years do not match R20mm years.")

    period_col = [period_for_year(y, used_periods) for y in years]

    df_all = pd.DataFrame(
        {
            "Year": years,
            "Period": period_col,
            "Rx5day": rx5day_ts.values,
            "R20mm": r20_ts.values,
            "CDD": cdd_ts.values,
        }
    )

    out_all_csv = out_dir / "annual_precip_indices_spatial_mean.csv"
    out_all_txt = out_dir / "annual_precip_indices_spatial_mean.txt"
    df_all.to_csv(out_all_csv, index=False)
    df_all.to_csv(out_all_txt, sep="\t", index=False)

    for index_name, series_ts, da_all in [
        ("Rx5day", rx5day_ts, rx5day_all),
        ("R20mm", r20_ts, r20_all),
        ("CDD", cdd_ts, cdd_all),
    ]:
        df_single = df_all[["Year", "Period", index_name]]
        df_single.to_csv(out_dir / f"{index_name}_annual_spatial_mean.csv", index=False)
        df_single.to_csv(
            out_dir / f"{index_name}_annual_spatial_mean.txt", sep="\t", index=False
        )

        df_points = annual_points_to_dataframe(da_all, used_periods)
        df_points.to_csv(out_dir / f"{index_name}_annual_by_point.csv")
        df_points.to_csv(out_dir / f"{index_name}_annual_by_point.txt", sep="\t")

    out_ds = xr.Dataset(
        {
            "Rx5day": rx5day_all,
            "R20mm": r20_all,
            "CDD": cdd_all,
        }
    )
    out_ds.attrs["scenario"] = scenario_name
    out_ds.attrs["periods"] = ", ".join(
        [f"{p['period']} ({p['start']}-{p['end']})" for p in used_periods]
    )
    out_ds.attrs["description"] = (
        "Annual precipitation indices computed from original time-step precipitation files. "
        f"R20mm: annual count of days with precipitation >= {r20_threshold} mm. "
        "Rx5day: annual maximum consecutive 5-day precipitation. "
        f"CDD: annual maximum consecutive dry days with RR < {dry_threshold} mm."
    )

    out_nc = out_dir / "annual_precip_indices_by_gridpoint.nc"
    save_netcdf_compressed(out_ds, out_nc)
    out_ds.close()

    print("\nDiagnostics")
    print("Years:", int(years[0]), "->", int(years[-1]), "| count:", len(years))
    print(
        "Periods used:",
        ", ".join([f"{p['period']} ({p['start']}-{p['end']})" for p in used_periods]),
    )
    print(
        "Rx5day min/max:",
        float(np.nanmin(rx5day_ts.values)),
        float(np.nanmax(rx5day_ts.values)),
    )
    print(
        "R20mm min/max:",
        float(np.nanmin(r20_ts.values)),
        float(np.nanmax(r20_ts.values)),
    )
    print(
        "CDD min/max:", float(np.nanmin(cdd_ts.values)), float(np.nanmax(cdd_ts.values))
    )
    print("Outputs saved under:", out_dir.resolve())


if __name__ == "__main__":
    cfg = snakemake.config
    scenario_name = snakemake.wildcards.scenario
    out_dir = Path(snakemake.output.annual_nc).parent
    run_precip_indices(cfg=cfg, scenario_name=scenario_name, out_dir=out_dir)
