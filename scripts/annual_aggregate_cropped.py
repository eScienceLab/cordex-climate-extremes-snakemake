"""Batch-aggregate Snakemake NetCDF climate files into annual summaries.

Converts precipitation flux to mm/day (summed to mm/year) or Kelvin temperature
fields to Celsius (averaged annually), preserves metadata, and writes outputs.
"""

from pathlib import Path
import numpy as np
import xarray as xr


def open_ds(nc_path: Path) -> xr.Dataset:
    """Open a NetCDF dataset with decoded times and validate basic structure.

    Checks that the dataset contains at least one data variable and exposes a
    ``time`` dimension or coordinate, closing the file handle before raising if
    either check fails.

    Args:
        nc_path: Path to the NetCDF file to open.

    Returns:
        An opened ``xarray.Dataset`` containing data variables and a ``time``
        dimension or coordinate.

    Raises:
        ValueError: If the dataset has no ``data_vars`` or lacks a ``time``
            coordinate/dimension.
        OSError: If the file cannot be opened or read by xarray.
    """
    ds = xr.open_dataset(nc_path, decode_times=True)

    if len(ds.data_vars) == 0:
        ds.close()
        raise ValueError(f"❌ No data_vars found in: {nc_path}")

    if "time" not in ds.coords and "time" not in ds.dims:
        ds.close()
        raise ValueError(f"❌ Could not find 'time' dimension/coordinate in: {nc_path}")

    return ds


def is_temperature_var(var_name: str, da: xr.DataArray) -> bool:
    """ Identify temperature variables by units, metadata names, or name tokens.

    Checks CF/NetCDF metadata attributes (``units``, ``standard_name``, and
    ``long_name``) first, then falls back to substring matching on
    ``var_name`` (``temp``, ``temperature``, or ``tas``).

    Args:
        var_name: Name of the variable associated with ``da``.
        da: ``xarray.DataArray`` whose attributes are inspected.

    Returns:
        ``True`` if the variable appears to represent temperature, otherwise
        ``False``.
    """
    units = str(da.attrs.get("units", "")).strip().lower()
    stdn = str(da.attrs.get("standard_name", "")).lower()
    lnam = str(da.attrs.get("long_name", "")).lower()
    name = var_name.lower()

    if units in {"k", "kelvin"}:
        return True
    if "temperature" in stdn or "temperature" in lnam:
        return True
    if any(tok in name for tok in ["temp", "temperature", "tas"]):
        return True

    return False


def convert_temperature_k_to_c(da: xr.DataArray, kelvin_to_c: float) -> xr.DataArray:
    """Convert a temperature DataArray from Kelvin to Celsius.

    Subtracts ``kelvin_to_c`` from ``da``, copies existing metadata attributes,
    sets ``units`` to ``"C"``, and appends ``"(converted to Celsius)"`` to
    ``long_name`` (or uses a default label if ``long_name`` is absent).

    Args:
        da: Input ``xarray.DataArray`` in Kelvin.
        kelvin_to_c: Offset subtracted from ``da`` to obtain Celsius (typically
            ``273.15``).

    Returns:
        A new ``xarray.DataArray`` with Celsius values and updated metadata.
    """
    out = da - kelvin_to_c
    out.attrs = dict(da.attrs)
    out.attrs["units"] = "C"

    if "long_name" in out.attrs:
        out.attrs["long_name"] = f"{out.attrs['long_name']} (converted to Celsius)"
    else:
        out.attrs["long_name"] = "Temperature (converted to Celsius)"

    return out


def to_celsius_if_needed(da: xr.DataArray, kelvin_to_c: float) -> xr.DataArray:
    """Convert a temperature DataArray to Celsius when Kelvin is indicated.

    Checks ``units`` metadata first (``"k"`` or ``"kelvin"``). When ``units``
    is missing or empty, falls back to a heuristic using the spatial mean of
    the first ``time`` slice—converting if that mean is finite and greater than
    100 (assuming Kelvin)—and otherwise returns ``da`` unchanged.

    Args:
        da: Input ``xarray.DataArray`` representing temperature.
        kelvin_to_c: Offset passed to :func:`convert_temperature_k_to_c` when
            conversion is triggered.

    Returns:
        Converted ``xarray.DataArray`` in Celsius if Kelvin is detected, or the
        original ``da`` unchanged.
    """
    units = str(da.attrs.get("units", "")).strip().lower()

    if units in {"k", "kelvin"}:
        return convert_temperature_k_to_c(da, kelvin_to_c=kelvin_to_c)

    if units == "":
        try:
            sample_mean = float(da.isel(time=0).mean(skipna=True).values)
            if np.isfinite(sample_mean) and sample_mean > 100:
                return convert_temperature_k_to_c(da, kelvin_to_c=kelvin_to_c)
        except (KeyError, ValueError, TypeError):
            pass

    return da


def infer_constant_timestep_seconds(time_coord: xr.DataArray) -> float:
    """Infer and validate a constant time step in seconds from a time coordinate.

    Computes consecutive differences along ``time_coord``, converts them to
    seconds, and verifies that all steps match the first step within floating-point
    tolerance.

    Args:
        time_coord: One-dimensional ``xarray.DataArray`` containing datetime-like
            or timedelta-compatible coordinate values.

    Returns:
        Constant interval duration in seconds.

    Raises:
        ValueError: If ``time_coord`` has fewer than two values or if the time
            steps are not uniform.
    """
    time_values = time_coord.values

    if len(time_values) < 2:
        raise ValueError("❌ Not enough time steps to compute time step.")

    diffs_sec = np.diff(time_values) / np.timedelta64(1, "s")
    diffs_sec = diffs_sec.astype(float)

    if not np.allclose(diffs_sec, diffs_sec[0]):
        raise ValueError(
            "❌ Time step is not constant. "
            "Cannot correctly convert precipitation flux to rainfall amount."
        )

    return float(diffs_sec[0])


def convert_precip_flux_to_mm_per_timestep(
    da: xr.DataArray,
    temporal: str,
) -> xr.DataArray:
    """Convert daily-mean precipitation flux from mass flux to mm/day.

    Validates that ``da`` carries expected precipitation-flux units, matches
    ``temporal == "daily_mean"``, and has a non-empty ``time`` dimension.
    Multiplies values by ``86400`` (seconds per day), casts to ``float32``,
    copies existing metadata attributes, and updates ``units`` and
    ``long_name``.

    Args:
        da: Input ``xarray.DataArray`` containing daily-mean precipitation flux
            (expected units: ``kg m-2 s-1``, ``kg m^-2 s^-1``, ``kg/m^2/s``,
            or ``kg m**-2 s**-1``).
        temporal: Temporal resolution identifier; must be ``"daily_mean"``.

    Returns:
        A new ``xarray.DataArray`` in ``float32`` with values in ``mm/day``
        and updated metadata attributes.

    Raises:
        ValueError: If ``units`` is not in the supported flux set,
            ``temporal`` is not ``"daily_mean"``, or the ``time`` dimension
            is empty.
    """
    units = str(da.attrs.get("units", "")).strip().lower()
    expected_units = {
        "kg m-2 s-1",
        "kg m^-2 s^-1",
        "kg/m^2/s",
        "kg m**-2 s**-1",
    }

    if units not in expected_units:
        raise ValueError(
            f"Unexpected precipitation units: {units!r}. "
            "Expected daily-mean precipitation flux in kg m-2 s-1."
        )

    if temporal != "daily_mean":
        raise ValueError(f"Expected daily_mean data, got {temporal!r}.")

    if da.sizes.get("time", 0) == 0:
        raise ValueError("Precipitation data has no timestamps.")

    out = (da * 86400).astype("float32")
    out.attrs = dict(da.attrs)
    out.attrs["units"] = "mm/day"
    out.attrs["long_name"] = (
        "Daily precipitation amount derived from mean precipitation flux"
    )

    return out


def annual_aggregate_all_vars_to_file(
    nc_path: Path,
    out_path: Path,
    is_precip_file: bool,
    temporal: str,
    kelvin_to_c: float,
):
    """Aggregate all variables in a NetCDF file to annual summaries and save.

    Opens ``nc_path`` via :func:`open_ds`, converts precipitation flux to
    ``mm/day`` before summing to ``mm/year`` (or converts Kelvin temperature
    fields to Celsius before averaging annually), preserves variable and
    dataset metadata, creates parent directories if needed, and writes the
    output NetCDF file.

    Args:
        nc_path: Path to the input NetCDF file.
        out_path: Destination path for the aggregated annual NetCDF file.
        is_precip_file: Whether the dataset represents precipitation flux
            requiring daily conversion and annual summation.
        temporal: Temporal resolution identifier passed to
            :func:`convert_precip_flux_to_mm_per_timestep` (e.g.,
            ``"daily_mean"``).
        kelvin_to_c: Offset used when converting Kelvin temperature variables to
            Celsius.

    Raises:
        ValueError: If the input dataset fails validation in :func:`open_ds`
            or precipitation unit/temporal checks fail.
        OSError: If reading the input or writing ``out_path`` fails.
    """
    ds = open_ds(nc_path)
    out_vars = {}

    for var_name, da in ds.data_vars.items():
        if is_precip_file:
            da2 = convert_precip_flux_to_mm_per_timestep(da, temporal=temporal)
            annual = da2.groupby("time.year").sum("time", skipna=True)
            annual.attrs = dict(da2.attrs)
            annual.attrs["units"] = "mm/year"

            if "long_name" in annual.attrs:
                annual.attrs["long_name"] = (
                    f"{annual.attrs['long_name']} (annual total)"
                )
            else:
                annual.attrs["long_name"] = "Annual total precipitation"
        else:
            da2 = da

            if is_temperature_var(var_name, da2):
                da2 = to_celsius_if_needed(da2, kelvin_to_c=kelvin_to_c)

            annual = da2.groupby("time.year").mean("time", skipna=True)
            annual.attrs = dict(da2.attrs)

        annual.name = var_name
        out_vars[var_name] = annual

    out_ds = xr.Dataset(out_vars)
    out_ds.attrs = dict(ds.attrs)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_ds.to_netcdf(out_path)

    ds.close()
    print(f"✅ Output -> {out_path}")


def main():
    """Run annual aggregation across all Snakemake input NetCDF files.

    Reads input/output paths, precipitation filename, temporal mode, and the
    Kelvin-to-Celsius offset from ``snakemake`` and ``snakemake.config``.
    Verifies all input files exist before aggregating each dataset to its
    corresponding output file via :func:`annual_aggregate_all_vars_to_file`.

    Raises:
        FileNotFoundError: If one or more input NetCDF files are missing on
            disk.
        KeyError: If ``kelvin_to_c`` is missing from ``snakemake.config``.
        ValueError: If input validation or unit conversion fails during
            aggregation.
    """
    cfg = snakemake.config

    in_files = [Path(p) for p in snakemake.input.nc_files]
    out_files = [Path(p) for p in snakemake.output.agg_files]
    precip_file_name = str(snakemake.params.precip_file)
    temporal = str(snakemake.params.temporal)
    kelvin_to_c = float(cfg["kelvin_to_c"])

    missing = [str(p) for p in in_files if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "❌ Missing cropped input files:\n" + "\n".join(missing)
        )

    for in_path, out_path in zip(in_files, out_files):
        annual_aggregate_all_vars_to_file(
            nc_path=in_path,
            out_path=out_path,
            is_precip_file=(in_path.name == precip_file_name),
            temporal=temporal,
            kelvin_to_c=kelvin_to_c,
        )

    print("🎉 Done.")


if __name__ == "__main__":
    main()
