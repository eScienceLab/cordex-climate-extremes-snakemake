"""Build annual spatially averaged time series from Snakemake NetCDF files.

Collapses non-``year`` dimensions for each variable, deduplicates colliding
column names, and exports aligned CSV, TXT, and NetCDF time series.
"""
from pathlib import Path
import pandas as pd
import xarray as xr


def spatial_mean_timeseries(ds: xr.Dataset, var: str) -> xr.DataArray:
    """Compute an annual time series by averaging a variable over non-year dims.

    Extracts ``ds[var]``, verifies that a ``"year"`` dimension is present,
    reduces all other dimensions with ``NaN``-ignoring mean, and preserves the
    variable name and metadata attributes.

    Args:
        ds: Input ``xarray.Dataset`` containing the target variable.
        var: Name of the variable in ``ds`` to average.

    Returns:
        A 1D ``xarray.DataArray`` indexed by ``year`` with copied metadata.

    Raises:
        KeyError: If ``var`` is not present in ``ds``.
        ValueError: If ``ds[var]`` lacks a ``"year"`` dimension.
    """
    da = ds[var]

    if "year" not in da.dims:
        raise ValueError(f"❌ Variable '{var}' does not have a 'year' dimension.")

    reduce_dims = [d for d in da.dims if d != "year"]

    ts = da.mean(dim=reduce_dims, skipna=True)

    ts.name = var
    ts.attrs = dict(da.attrs)

    return ts


def main():
    """Build annual spatially averaged time series from Snakemake NetCDF inputs.

    Reads annual NetCDF files injected via ``snakemake.input``, extracts each
    variable's ``year`` time series using :func:`spatial_mean_timeseries`
    (disambiguating duplicate variable names with the file stem), logs whether
    precipitation is detected, and writes CSV, TXT, and NetCDF outputs.

    Raises:
        FileNotFoundError: If no input files are provided via
            ``snakemake.input``.
        ValueError: If no time series can be extracted from the input files,
            or if a variable lacks a ``year`` dimension.
    """
    input_files = sorted(Path(p) for p in snakemake.input)

    out_csv = Path(snakemake.output.csv)
    out_txt = Path(snakemake.output.txt)
    out_nc = Path(snakemake.output.nc)

    for out_path in (out_csv, out_txt, out_nc):
        out_path.parent.mkdir(parents=True, exist_ok=True)

    if not input_files:
        print("❌ No annual_mean or annual_sum files were provided.")
        print("Current working directory:")
        print(Path.cwd())
        raise FileNotFoundError(
            "❌ No input files containing annual_mean or annual_sum were found."
        )

    print("📂 Files to be read:")
    for f in input_files:
        print(" -", f.name)

    series = {}
    found_tp = False

    for f in input_files:
        ds = xr.open_dataset(f)

        try:
            if len(ds.data_vars) == 0:
                print(f"⚠️ Skipping, no data_vars found: {f.name}")
                continue

            for var in ds.data_vars:
                ts = spatial_mean_timeseries(ds, var)

                # Output column name
                col = var

                # If the variable already exists, append the filename stem
                if col in series:
                    new_col = f"{var}__{f.stem}"
                    print(
                        f"⚠️ Variable '{var}' already exists. "
                        f"It will be saved as '{new_col}'"
                    )
                    col = new_col

                series[col] = ts.to_series()

                # Check for precipitation
                low = var.lower()
                fname = f.name.lower()

                if (
                    "precip" in low
                    or low in ["tp", "pr"]
                    or "precipitation" in low
                    or "precip" in fname
                    or "precipitation" in fname
                ):
                    found_tp = True
                    print(f"✅ Found precipitation: variable='{var}' file='{f.name}'")

        finally:
            ds.close()

    if not series:
        raise ValueError("❌ No timeseries were created from the input files.")

    # DataFrame: rows = year, columns = variables
    df = pd.DataFrame(series).sort_index()
    df.index.name = "year"

    # CSV output
    df.to_csv(out_csv, float_format="%.6f", encoding="utf-8")
    print(f"✅ Timeseries CSV -> {out_csv}")

    # TXT output
    df.to_csv(out_txt, float_format="%.6f", encoding="utf-8")
    print(f"✅ Timeseries TXT -> {out_txt}")

    # NetCDF output
    out_ds = xr.Dataset(
        {
            k: xr.DataArray(
                v.values,
                coords={"year": v.index.values},
                dims=("year",),
            )
            for k, v in df.items()
        }
    )

    out_ds.to_netcdf(out_nc)
    print(f"✅ Timeseries NetCDF -> {out_nc}")

    # Check for precipitation in final columns
    tp_cols = [
        c for c in df.columns if "precip" in c.lower() or c.lower() in ["tp", "pr"]
    ]

    if tp_cols:
        print("✅ Precipitation was included in the outputs in columns:")
        for c in tp_cols:
            print(" -", c)
    else:
        print("⚠️ No precipitation found in final output columns.")

    print("🎉 Done.")


if __name__ == "__main__":
    main()
