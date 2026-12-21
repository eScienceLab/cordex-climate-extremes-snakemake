"""Compute spatial-mean annual time series and optional Plotly PNG plots for heatwave indices.

Reads converted lat/lon NetCDF fields for CDD, HUMIDEX, and WBGT, exports
per-variable and merged CSV/TSV series, and runs under Snakemake wildcards.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import plotly.graph_objects as go

DEFAULT_FILES_INFO = {
    "CDD": {
        "filename_stem": "CDD_cooling_annual_fields",
        "possible_vars": ["CDD", "CDD_cooling"],
    },
    "HUMIDEX": {
        "filename_stem": "HUMIDEX_annual_fields",
        "possible_vars": ["HUMIDEX", "Humidex", "humidex"],
    },
    "WBGT": {
        "filename_stem": "WBGT_simple_annual_fields",
        "possible_vars": ["WBGT", "WBGT_simple", "wbgt"],
    },
}

DEFAULT_SUFFIXES = {
    "rcp_4.5": "rcp_45",
    "rcp_8.5": "rcp_85",
}


def scenario_suffix(scenario: str, overrides: dict | None = None) -> str:
    """Resolve the output suffix string for a climate scenario name.

    Checks ``overrides`` first, then ``DEFAULT_SUFFIXES``, and finally falls
    back to normalizing ``scenario`` by removing dots and replacing hyphens
    with underscores.

    Args:
        scenario: Climate scenario identifier (e.g., ``"rcp_4.5"``).
        overrides: Optional mapping of scenario names to custom suffix
            strings.

    Returns:
        Normalized scenario suffix string.
    """
    if overrides and scenario in overrides:
        return str(overrides[scenario])
    if scenario in DEFAULT_SUFFIXES:
        return DEFAULT_SUFFIXES[scenario]
    return scenario.replace(".", "").replace("-", "_")


def find_variable(ds: xr.Dataset, possible_vars: list[str]) -> str:
    """Return the first matching variable name present in a Dataset.

    Iterates through ``possible_vars`` in order and returns the first key
    found in ``ds.data_vars``.

    Args:
        ds: Input ``xarray.Dataset`` to search.
        possible_vars: Ordered candidate variable names to look for.

    Returns:
        Matching variable name from ``ds.data_vars``.

    Raises:
        ValueError: If none of ``possible_vars`` exist in ``ds.data_vars``.
    """
    for var in possible_vars:
        if var in ds.data_vars:
            return var
    raise ValueError(
        f"None of {possible_vars} found. Available vars: {list(ds.data_vars)}"
    )


def get_time_years(ds: xr.Dataset, da: xr.DataArray) -> np.ndarray:
    """Extract integer calendar years from a DataArray's ``time`` or ``year`` axis.

    Inspects ``da.dims`` and returns parsed years from ``ds["time"]`` when
    ``"time"`` is present, or integer values from ``ds["year"]`` when
    ``"year"`` is present.

    Args:
        ds: Dataset containing the ``time`` or ``year`` coordinate.
        da: DataArray whose dimensions determine which coordinate to read.

    Returns:
        1D NumPy array of integer years.

    Raises:
        ValueError: If ``da`` has neither a ``"time"`` nor a ``"year"``
            dimension.
    """
    if "time" in da.dims:
        return pd.to_datetime(ds["time"].values).year
    if "year" in da.dims:
        return ds["year"].values.astype(int)
    raise ValueError(f"Variable {da.name} lacks time/year dimension: {da.dims}")


def spatial_mean(da: xr.DataArray, use_area_weights: bool = False) -> xr.DataArray:
    """Compute a spatial mean while preserving the ``time`` or ``year`` axis.

    Squeezes singleton dimensions, identifies ``"time"`` or ``"year"`` as the
    temporal axis, and averages over all remaining spatial dimensions—using
    cosine-of-latitude weighting when ``use_area_weights`` is true and both
    ``"lat"`` and ``"lon"`` are present.

    Args:
        da: Input ``xarray.DataArray`` with a ``"time"`` or ``"year"``
            dimension.
        use_area_weights: Whether to weight ``("lat", "lon")`` averages by
            ``cos(lat)`` when both coordinates are available.

    Returns:
        Spatially averaged ``DataArray`` (or ``da`` squeezed if no spatial
        dimensions remain).

    Raises:
        ValueError: If ``da`` lacks both ``"time"`` and ``"year"``
            dimensions.
    """
    da = da.squeeze(drop=True)
    time_dim = "time" if "time" in da.dims else "year" if "year" in da.dims else None
    if time_dim is None:
        raise ValueError(f"Variable {da.name} lacks time/year dimension: {da.dims}")

    spatial_dims = [d for d in da.dims if d != time_dim]
    if not spatial_dims:
        return da

    if use_area_weights and "lat" in da.dims and "lon" in da.dims:
        weights = np.cos(np.deg2rad(da["lat"]))
        return da.weighted(weights).mean(dim=("lat", "lon"), skipna=True)
    return da.mean(dim=spatial_dims, skipna=True)


def save_plot(
    years,
    values,
    clean_name: str,
    scenario: str,
    out_png: Path,
    plot_kind: str,
    width: int,
    height: int,
    scale: int,
    source_annotation: str,
) -> None:
    """Render and export an annual spatial-mean time-series plot as PNG.

    Builds a Plotly figure using either a line-with-markers trace (when
    ``plot_kind == "line"``) or a bar trace, applies layout dimensions and an
    optional source annotation, and writes the image via Kaleido/Orca.

    Args:
        years: Sequence of year labels for the x-axis.
        values: Sequence of numeric values for the y-axis.
        clean_name: Display label for the series and y-axis.
        scenario: Climate scenario identifier included in the plot title.
        out_png: Destination path for the exported PNG image.
        plot_kind: Plot style selector (``"line"`` or ``"bar"``).
        width: Figure width in pixels.
        height: Figure height in pixels.
        scale: Image export resolution multiplier.
        source_annotation: Optional footer annotation text; omitted when empty.

    Raises:
        OSError: If writing the PNG image fails.
        ValueError: If Plotly rejects the figure layout or image export backend.
    """
    fig = go.Figure()
    if plot_kind == "line":
        fig.add_trace(go.Scatter(x=years, y=values, mode="lines+markers", name=clean_name))
    else:
        fig.add_trace(go.Bar(x=years, y=values, name=clean_name))

    fig.update_layout(
        title={
            "text": f"Annual spatial-mean time series<br>{clean_name} - {scenario}",
            "x": 0.5,
            "xanchor": "center",
        },
        xaxis_title="Year",
        yaxis_title=clean_name,
        legend=dict(orientation="h", x=0, y=1),
        width=width,
        height=height,
    )
    if source_annotation:
        fig.add_annotation(
            xref="paper",
            yref="paper",
            x=1.02,
            y=-0.2,
            showarrow=False,
            text=source_annotation,
        )
    fig.write_image(str(out_png), scale=scale)


def run_scenario(scenario: str, cfg: dict, hw_periods_cfg: dict) -> None:
    """Export spatial-mean time-series tables and optional PNG plots for a scenario.

    Reads converted NetCDF files for each configured heatwave index, computes
    1D spatial means (optionally latitude-weighted), logs summary statistics,
    writes per-variable TSV files, merges all series on ``Year`` into CSV and
    TSV exports, and optionally saves Plotly PNG charts via :func:`save_plot`.

    Args:
        scenario: Climate scenario identifier matching input/output directories.
        cfg: Module configuration mapping (e.g., ``heatwave_timeseries_cdd_humidex_wbgt``).
        hw_periods_cfg: Shared ``heatwave_periods`` configuration dictionary.

    Raises:
        FileNotFoundError: If a required converted NetCDF file is missing.
        ValueError: If no matching variable exists, time/year axes are missing,
            or the reduced series is not 1D.
        OSError: If writing output tables or PNG files fails.
    """
    out_root = Path(hw_periods_cfg.get("out_root", "output_final_merged"))
    target_subdir = cfg.get("target_subdir", hw_periods_cfg.get("out_folder_name", "heatwave_output_1_3"))
    out_folder_name = cfg.get("out_folder_name", "timeseries_plots_CDD_HUMIDEX_WBGT")
    combined_stem = cfg.get("combined_stem", "CDD_HUMIDEX_WBGT_timeseries")

    plot_kind = cfg.get("plot_kind", "bar")
    use_area_weights = bool(cfg.get("use_area_weights", False))
    save_png = bool(cfg.get("save_png", True))
    plot_width = int(cfg.get("plot_width", 1100))
    plot_height = int(cfg.get("plot_height", 500))
    plot_scale = int(cfg.get("plot_scale", 2))
    source_annotation = cfg.get(
        "source_annotation", "Source: annual spatial mean from converted NetCDFs"
    )

    suffix_overrides = cfg.get("scenario_suffixes", {})
    files_info = cfg.get("files", DEFAULT_FILES_INFO)

    suffix = scenario_suffix(scenario, suffix_overrides)
    in_dir = out_root / scenario / target_subdir
    out_dir = out_root / scenario / out_folder_name
    out_dir.mkdir(parents=True, exist_ok=True)

    all_series = None

    for clean_name, info in files_info.items():
        filename_stem = info["filename_stem"]
        possible_vars = info.get("possible_vars", [clean_name])
        in_nc = in_dir / f"{filename_stem}_latlon_{suffix}.nc"

        if not in_nc.exists():
            raise FileNotFoundError(f"Missing converted NetCDF for Cell 19: {in_nc}")

        with xr.open_dataset(in_nc, decode_times=True) as ds:
            var_name = find_variable(ds, possible_vars)
            da = ds[var_name]
            years = get_time_years(ds, da)
            values = np.asarray(
                spatial_mean(da, use_area_weights=use_area_weights).values
            ).squeeze()
            if values.ndim != 1:
                raise ValueError(
                    f"Expected 1D series for {clean_name}, got shape {values.shape}"
                )

            print(
                f"[{scenario}] {clean_name} ({var_name}): years={years[0]}->{years[-1]} "
                f"n={len(years)} NaNs={int(np.isnan(values).sum())} "
                f"min={np.nanmin(values):.4f} max={np.nanmax(values):.4f} mean={np.nanmean(values):.4f}"
            )

            df_single = pd.DataFrame({"Year": years, clean_name: values})
            df_single.to_csv(
                out_dir / f"{clean_name}_timeseries_{suffix}.txt", sep="\t", index=False
            )

            all_series = (
                df_single
                if all_series is None
                else all_series.merge(df_single, on="Year", how="outer")
            )

            if save_png:
                save_plot(
                    years=years,
                    values=values,
                    clean_name=clean_name,
                    scenario=scenario,
                    out_png=out_dir / f"{clean_name}_timeseries_{suffix}.png",
                    plot_kind=plot_kind,
                    width=plot_width,
                    height=plot_height,
                    scale=plot_scale,
                    source_annotation=source_annotation,
                )

    if all_series is not None:
        all_series = all_series.sort_values("Year")
        all_series.to_csv(
            out_dir / f"{combined_stem}_{suffix}.txt", sep="\t", index=False
        )
        all_series.to_csv(out_dir / f"{combined_stem}_{suffix}.csv", index=False)


if "snakemake" in globals():
    run_scenario(
        scenario=snakemake.wildcards.scenario,
        cfg=snakemake.config.get("heatwave_timeseries_cdd_humidex_wbgt", {}),
        hw_periods_cfg=snakemake.config.get("heatwave_periods", {}),
    )
