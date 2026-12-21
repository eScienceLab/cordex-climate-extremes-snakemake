"""Aggregate a Snakemake NetCDF climate variable into annual summaries.

Opens the input dataset, converts precipitation flux to ``mm/day`` (summed to
``mm/year``) or Kelvin temperature fields to Celsius (averaged annually),
preserves metadata attributes, and writes the annual NetCDF output.
"""

from pathlib import Path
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
    """Determine whether a DataArray represents a temperature variable.

    Checks CF/NetCDF metadata attributes (``units``, ``standard_name``, and
    ``long_name``) first, then falls back to substring matching on
    ``var_name`` (``temp``, ``temperature``, or ``tas``).

    Args:
        var_name: Name of the variable associated with ``da``.
        da: ``xarray.DataArray`` whose attributes are inspected.

    Returns:
        ``True`` if the variable appears to be a temperature field (for
        example, Kelvin units, ``temperature`` in metadata, or a matching
        variable name), otherwise ``False``.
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
    updates ``units`` to ``"C"``, and appends a conversion note to
    ``long_name``.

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
    out.attrs["long_name"] = (
        out.attrs.get("long_name", "Temperature") + " (converted to Celsius)"
    )
    return out


def convert_precip_flux_to_mm_per_timestep(da: xr.DataArray) -> xr.DataArray:
    """Convert precipitation flux from kg m-2 s-1 to mm/day.

    Multiplies ``da`` by ``86400`` (seconds per day), casts the result to
    ``float32``, copies existing attributes, and updates ``units`` and
    ``long_name``.

    Args:
        da: Input ``xarray.DataArray`` containing mean precipitation flux
            (typically in ``kg m-2 s-1``, equivalent to ``mm/s``).

    Returns:
        A new ``xarray.DataArray`` in ``float32`` with values in ``mm/day``
        and updated metadata attributes.
    """
    out = (da * 86400).astype("float32")
    out.attrs = dict(da.attrs)
    out.attrs["units"] = "mm/day"
    out.attrs["long_name"] = (
        "Daily precipitation amount derived from mean precipitation flux"
    )
    return out


def main():
    """Aggregate a NetCDF climate variable to annual summaries for Snakemake.

    Reads the input dataset injected via ``snakemake``, converts precipitation
    flux to daily totals before summing to ``mm/year``, converts Kelvin
    temperature variables to Celsius before computing annual means, preserves
    variable and dataset metadata, and writes the resulting NetCDF file.

    Raises:
        KeyError: If ``kelvin_to_c`` is missing from ``snakemake.config``.
        ValueError: If the input NetCDF lacks data variables or a ``time``
            dimension/coordinate (propagated from :func:`open_ds`).
    """
    cfg = snakemake.config

    input_path = Path(snakemake.input.nc_file)
    output_path = Path(snakemake.output.annual_nc)
    variable = snakemake.wildcards.variable
    kelvin_to_c = float(cfg["kelvin_to_c"])
    is_precip = variable == "mean_precipitation_flux"

    print(f"Aggregating annually for {variable} from {input_path}...")

    ds = open_ds(input_path)
    out_vars = {}

    for var_name, da in ds.data_vars.items():
        if is_precip:
            da2 = convert_precip_flux_to_mm_per_timestep(da)
            annual = da2.groupby("time.year").sum("time", skipna=True)
            annual.attrs = dict(da2.attrs)
            annual.attrs["units"] = "mm/year"
            annual.attrs["long_name"] = (
                annual.attrs.get("long_name", "Precipitation") + " (annual total)"
            )
        else:
            da2 = da
            if is_temperature_var(var_name, da2):
                units = str(da2.attrs.get("units", "")).strip().lower()
                if units in {"k", "kelvin"}:
                    da2 = convert_temperature_k_to_c(da2, kelvin_to_c=kelvin_to_c)
            annual = da2.groupby("time.year").mean("time", skipna=True)
            annual.attrs = dict(da2.attrs)

        annual.name = var_name
        out_vars[var_name] = annual

    out_ds = xr.Dataset(out_vars)
    out_ds.attrs = dict(ds.attrs)
    out_ds.to_netcdf(output_path)
    ds.close()

    print(f"✅ Saved annual aggregate to: {output_path}")


if __name__ == "__main__":
    main()
