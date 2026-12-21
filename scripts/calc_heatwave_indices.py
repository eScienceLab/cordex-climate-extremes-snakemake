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
        raise FileNotFoundError(f"Input NetCDF file not found: {nc_path.resolve()}")

    try:
        ds = xr.open_dataset(nc_path, decode_times=True)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Failed to open NetCDF dataset '{nc_path}': {exc}") from exc

    if len(ds.data_vars) == 0:
        ds.close()
        raise ValueError(f"No data variables found in '{nc_path}'.")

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


def annual_points_to_dataframe(da: xr.DataArray) -> pd.DataFrame:
    """Convert an annual DataArray into a wide DataFrame of spatial points.

    Validates that ``da`` has a ``"year"`` dimension. If no non-``year``
    dimensions exist, converts the 1D series directly; otherwise stacks all
    spatial dimensions into a ``point`` axis, renames columns to
    ``point_0``, ``point_1``, ..., and returns a DataFrame with ``"year"``
    reset to a ``"Year"`` column.

    Args:
        da: Input ``xarray.DataArray`` indexed by ``"year"`` and optional
            spatial dimensions.

    Returns:
        A ``pandas.DataFrame`` containing ``"Year"`` and either the single
        series column or ``point_<idx>`` columns.

    Raises:
        ValueError: If ``da`` is missing the ``"year"`` dimension.
    """
    if "year" not in da.dims:
        raise ValueError("DataArray is missing required 'year' dimension.")

    spatial_dims = [d for d in da.dims if d != "year"]
    if not spatial_dims:
        df = da.to_pandas().to_frame(name=da.name if da.name else "value")
        return df.reset_index().rename(columns={"year": "Year"})

    da_stacked = da.stack(point=spatial_dims)
    df = da_stacked.to_pandas()
    df.columns = [f"point_{i}" for i in range(len(df.columns))]
    return df.reset_index().rename(columns={"year": "Year"})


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


def compute_humidex_daily(
    tx: xr.DataArray,
    rh: xr.DataArray,
    engine: str,
    model: str,
) -> xr.DataArray:
    eng = engine.lower().strip()
    if eng == "pythermalcomfort":
        humidex_values = pt_humidex(
            tdb=tx.values,
            rh=rh.values,
            model=model,
            round_output=False,
        ).humidex
        da = xr.DataArray(humidex_values, coords=tx.coords, dims=tx.dims, name="Humidex")
        da.attrs["long_name"] = f"Daily Humidex ({engine}, model={model})"
        da.attrs["units"] = "C"
        return da

    if eng == "thermofeel":
        tdp_c = dew_point_tmp(tdb=tx.values, rh=rh.values)
        humidex_k = thermofeel.calculate_humidex(
            tx.values + 273.15,
            np.asarray(tdp_c) + 273.15,
        )
        humidex_values = np.asarray(humidex_k) - 273.15
        da = xr.DataArray(humidex_values, coords=tx.coords, dims=tx.dims, name="Humidex")
        da.attrs["long_name"] = "Daily Humidex (thermofeel)"
        da.attrs["units"] = "C"
        return da

    raise ValueError(
        f"Unsupported HUMIDEX_ENGINE '{engine}'. Expected 'pythermalcomfort' or 'thermofeel'."
    )


def compute_wbgt_simple_daily(tx: xr.DataArray, rh: xr.DataArray) -> xr.DataArray:
    wbgt_simple_k = thermofeel.calculate_wbgt_simple(tx.values + 273.15, rh.values)
    wbgt_simple_c = np.asarray(wbgt_simple_k) - 273.15
    da = xr.DataArray(wbgt_simple_c, coords=tx.coords, dims=tx.dims, name="WBGT_simple")
    da.attrs["long_name"] = "Daily simplified Wet Bulb Globe Temperature"
    da.attrs["units"] = "C"
    return da


def run_heatwave_indices(
    tx_file: Path,
    rh_file: Path,
    out_dir: Path,
    period_tag: str,
    settings: dict[str, Any] | None = None,
) -> None:
    cfg = settings or {}
    tbase_c = float(cfg.get("tbase_c", 26.0))
    cooling_start = str(cfg.get("cooling_start", "05-01"))
    cooling_end = str(cfg.get("cooling_end", "10-31"))
    humidex_engine = str(cfg.get("humidex_engine", "pythermalcomfort"))
    humidex_model = str(cfg.get("humidex_model", "masterson"))
    annual_agg_humidex = str(cfg.get("annual_agg_humidex", "mean"))
    annual_agg_wbgt = str(cfg.get("annual_agg_wbgt", "mean"))
    apply_cooling_humidex = bool(cfg.get("apply_cooling_season_to_humidex", False))
    apply_cooling_wbgt = bool(cfg.get("apply_cooling_season_to_wbgt", False))

    out_dir.mkdir(parents=True, exist_ok=True)

    ds_tx = open_ds(tx_file)
    ds_rh = open_ds(rh_file)
    try:
        tx_var = find_main_variable(ds_tx, ["temperature", "maximum", "2m", "tx"])
        rh_var = find_main_variable(ds_rh, ["humidity", "relative", "rh", "2m"])

        tx = to_celsius_if_needed(ds_tx[tx_var])
        rh = rh_to_percent_if_needed(ds_rh[rh_var])

        logger.info(
            "TX var '%s' (dims=%s, units=%s) | RH var '%s' (dims=%s, units=%s)",
            tx_var,
            tx.dims,
            tx.attrs.get("units", "UNKNOWN"),
            rh_var,
            rh.dims,
            rh.attrs.get("units", "UNKNOWN"),
        )

        tx, rh = xr.align(tx, rh, join="inner")
        if tx.sizes.get("time", 0) == 0:
            raise ValueError("No overlapping time steps after aligning TX and RH datasets.")

        logger.info(
            "Aligned time range: %s -> %s (count=%d)",
            str(tx["time"].values[0]),
            str(tx["time"].values[-1]),
            tx.sizes["time"],
        )

        # 1) Cooling Degree Days (CDD)
        tx_cooling = apply_cooling_season_mask(tx, cooling_start, cooling_end)
        cdd_daily = xr.where(tx_cooling > tbase_c, tx_cooling - tbase_c, 0.0).fillna(0.0)
        cdd_daily.name = "CDD"
        cdd_daily.attrs["long_name"] = (
            f"Cooling Degree Days daily contribution (TX - {tbase_c}C if TX>{tbase_c}C)"
        )
        cdd_daily.attrs["units"] = "C day"

        cdd_annual = annual_aggregate(cdd_daily, "sum")
        cdd_annual.name = "CDD"
        cdd_annual.attrs["long_name"] = (
            f"Annual Cooling Degree Days for cooling season {cooling_start} to {cooling_end}"
        )
        cdd_annual.attrs["units"] = "C day/year"

        # 2) Humidex
        humidex_daily = compute_humidex_daily(tx, rh, humidex_engine, humidex_model)
        if apply_cooling_humidex:
            humidex_daily = apply_cooling_season_mask(
                humidex_daily, cooling_start, cooling_end
            )
        humidex_annual = annual_aggregate(humidex_daily, annual_agg_humidex)
        humidex_annual.name = "Humidex"
        humidex_annual.attrs["long_name"] = f"Annual {annual_agg_humidex} Humidex"
        humidex_annual.attrs["units"] = "C"

        # 3) Simplified WBGT
        wbgt_daily = compute_wbgt_simple_daily(tx, rh)
        if apply_cooling_wbgt:
            wbgt_daily = apply_cooling_season_mask(wbgt_daily, cooling_start, cooling_end)
        wbgt_annual = annual_aggregate(wbgt_daily, annual_agg_wbgt)
        wbgt_annual.name = "WBGT_simple"
        wbgt_annual.attrs["long_name"] = f"Annual {annual_agg_wbgt} simplified WBGT"
        wbgt_annual.attrs["units"] = "C"

        # Spatial-mean annual time series
        cdd_ts = spatial_mean_over_non_year_dims(cdd_annual)
        humidex_ts = spatial_mean_over_non_year_dims(humidex_annual)
        wbgt_ts = spatial_mean_over_non_year_dims(wbgt_annual)

        years = cdd_ts["year"].values
        if not np.array_equal(years, humidex_ts["year"].values):
            raise ValueError("Humidex years do not match CDD years.")
        if not np.array_equal(years, wbgt_ts["year"].values):
            raise ValueError("WBGT years do not match CDD years.")

        df_all = (
            pd.DataFrame(
                {
                    "Year": years.astype(int),
                    "CDD": cdd_ts.values,
                    "Humidex": humidex_ts.values,
                    "WBGT_simple": wbgt_ts.values,
                }
            )
            .sort_values("Year")
            .reset_index(drop=True)
        )

        # Combined & single-series tabular outputs
        combined_csv = out_dir / f"annual_heatwave_output_1_3_spatial_mean_{period_tag}.csv"
        combined_txt = out_dir / f"annual_heatwave_output_1_3_spatial_mean_{period_tag}.txt"
        df_all.to_csv(combined_csv, index=False)
        df_all.to_csv(combined_txt, sep="\t", index=False)

        save_single_series(df_all[["Year", "CDD"]], out_dir, f"CDD_annual_spatial_mean_{period_tag}")
        save_single_series(
            df_all[["Year", "Humidex"]], out_dir, f"HUMIDEX_annual_spatial_mean_{period_tag}"
        )
        save_single_series(
            df_all[["Year", "WBGT_simple"]],
            out_dir,
            f"WBGT_simple_annual_spatial_mean_{period_tag}",
        )

        # Annual grid NetCDF outputs
        xr.Dataset(
            {"CDD": cdd_annual, "Humidex": humidex_annual, "WBGT_simple": wbgt_annual}
        ).to_netcdf(out_dir / f"annual_heatwave_output_1_3_fields_{period_tag}.nc")

        xr.Dataset({"CDD": cdd_annual}).to_netcdf(
            out_dir / f"CDD_annual_{period_tag}.nc"
        )
        xr.Dataset({"Humidex": humidex_annual}).to_netcdf(
            out_dir / f"HUMIDEX_annual_{period_tag}.nc"
        )

        # Spatial-mean NetCDF outputs
        spatial_mean_ds = xr.Dataset(
            {
                "CDD": xr.DataArray(
                    df_all["CDD"].values,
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
            }
        )
        spatial_mean_ds.to_netcdf(
            out_dir / f"annual_heatwave_output_1_3_spatial_mean_{period_tag}.nc"
        )

        xr.Dataset({"CDD": spatial_mean_ds["CDD"]}).to_netcdf(
            out_dir / f"CDD_annual_spatial_mean_{period_tag}.nc"
        )
        xr.Dataset({"Humidex": spatial_mean_ds["Humidex"]}).to_netcdf(
            out_dir / f"HUMIDEX_annual_spatial_mean_{period_tag}.nc"
        )

        # Point-level tabular outputs
        for name, da in (
            ("CDD", cdd_annual),
            ("HUMIDEX", humidex_annual),
            ("WBGT_simple", wbgt_annual),
        ):
            pts_df = annual_points_to_dataframe(da)
            save_single_series(pts_df, out_dir, f"{name}_annual_by_point_{period_tag}")

        logger.info(
            "Completed heatwave indices (tag=%s, years=%d..%d, n=%d) in %s",
            period_tag,
            int(df_all["Year"].min()),
            int(df_all["Year"].max()),
            len(df_all),
            out_dir.resolve(),
        )
    finally:
        ds_tx.close()
        ds_rh.close()


def run_from_snakemake(smk: Any) -> None:
    cfg = getattr(smk, "config", {}) or {}
    hw_cfg = cfg.get("heatwave_indices", {}) if isinstance(cfg, dict) else {}

    tx_file = Path(getattr(smk.input, "tx", None) or smk.input[0])
    rh_file = Path(getattr(smk.input, "rh", None) or smk.input[1])

    out_dir_param = getattr(smk.params, "out_dir", None)
    if out_dir_param:
        out_dir = Path(out_dir_param)
    elif getattr(smk.output, "combined_csv", None):
        out_dir = Path(smk.output.combined_csv).parent
    else:
        out_dir = Path(smk.output[0]).parent

    period_tag = str(
        getattr(smk.params, "period_tag", None)
        or getattr(smk.wildcards, "period_tag", None)
        or getattr(smk.wildcards, "scenario", None)
        or hw_cfg.get("period_tag", "hist")
    )

    merged_settings = dict(hw_cfg)
    for key in (
        "tbase_c",
        "cooling_start",
        "cooling_end",
        "humidex_engine",
        "humidex_model",
        "annual_agg_humidex",
        "annual_agg_wbgt",
        "apply_cooling_season_to_humidex",
        "apply_cooling_season_to_wbgt",
    ):
        val = getattr(smk.params, key, None)
        if val is not None:
            merged_settings[key] = val

    run_heatwave_indices(
        tx_file=tx_file,
        rh_file=rh_file,
        out_dir=out_dir,
        period_tag=period_tag,
        settings=merged_settings,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute annual CDD, Humidex, and simplified WBGT indices from TX and RH NetCDF files."
    )
    parser.add_argument("--tx-file", type=Path, required=True, help="Path to daily max temperature (TX) NetCDF.")
    parser.add_argument("--rh-file", type=Path, required=True, help="Path to daily relative humidity (RH) NetCDF.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for heatwave indices.")
    parser.add_argument("--period-tag", type=str, default="hist", help="Period or scenario tag for output filenames.")
    parser.add_argument("--tbase-c", type=float, default=26.0)
    parser.add_argument("--cooling-start", type=str, default="05-01")
    parser.add_argument("--cooling-end", type=str, default="10-31")
    parser.add_argument("--humidex-engine", type=str, default="pythermalcomfort")
    parser.add_argument("--humidex-model", type=str, default="masterson")
    parser.add_argument("--annual-agg-humidex", type=str, default="mean")
    parser.add_argument("--annual-agg-wbgt", type=str, default="mean")
    parser.add_argument("--apply-cooling-season-to-humidex", action="store_true")
    parser.add_argument("--apply-cooling-season-to-wbgt", action="store_true")
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()
    settings = {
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
    run_heatwave_indices(
        tx_file=args.tx_file,
        rh_file=args.rh_file,
        out_dir=args.out_dir,
        period_tag=args.period_tag,
        settings=settings,
    )


if __name__ == "__main__":
    if "snakemake" in globals():
        configure_logging()
        run_from_snakemake(snakemake)
    else:
        main()
