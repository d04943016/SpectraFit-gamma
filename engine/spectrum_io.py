"""Spectrum file I/O: parse .txt, .csv, .xlsx spectrum files."""

import os
import numpy as np


def parse_spectrum_file(filepath):
    """Parse a two-column spectrum file (wavelength, intensity).

    Supports .txt, .csv (space/tab/comma delimited) and .xlsx.
    Automatically skips header rows (lines starting with non-numeric characters).

    Args:
        filepath: Path to the spectrum file.

    Returns:
        Tuple of (wavelength_array, intensity_array) as numpy arrays.

    Raises:
        ValueError: If file is empty, has wrong format, or has < 2 data rows.
    """
    extension = os.path.splitext(filepath)[1].lower()

    if extension == '.xlsx':
        return _parse_xlsx(filepath)
    else:
        return _parse_text(filepath)


def _parse_text(filepath):
    """Parse a text-based spectrum file (.txt or .csv)."""
    wavelength_values = []
    intensity_values = []

    with open(filepath, 'r') as file_handle:
        for line in file_handle:
            line = line.strip()
            if not line:
                continue

            for delimiter in [',', '\t', ' ']:
                parts = [part.strip() for part in line.split(delimiter) if part.strip()]
                if len(parts) >= 2:
                    try:
                        wavelength = float(parts[0])
                        intensity = float(parts[1])
                        wavelength_values.append(wavelength)
                        intensity_values.append(intensity)
                        break
                    except ValueError:
                        continue

    if len(wavelength_values) < 2:
        raise ValueError(
            f"Could not parse at least 2 data rows from '{os.path.basename(filepath)}'. "
            f"Expected two-column format: wavelength intensity."
        )

    return np.array(wavelength_values), np.array(intensity_values)


def _parse_xlsx(filepath):
    """Parse an Excel .xlsx spectrum file (first two columns of first sheet)."""
    import openpyxl

    workbook = openpyxl.load_workbook(filepath, read_only=True, data_only=True)
    sheet = workbook.active

    wavelength_values = []
    intensity_values = []

    for row in sheet.iter_rows(min_col=1, max_col=2, values_only=True):
        if row[0] is None or row[1] is None:
            continue
        try:
            wavelength = float(row[0])
            intensity = float(row[1])
            wavelength_values.append(wavelength)
            intensity_values.append(intensity)
        except (ValueError, TypeError):
            continue

    workbook.close()

    if len(wavelength_values) < 2:
        raise ValueError(
            f"Could not parse at least 2 data rows from '{os.path.basename(filepath)}'. "
            f"Expected first two columns: wavelength, intensity."
        )

    return np.array(wavelength_values), np.array(intensity_values)


def align_spectra_to_common_wavelength(wavelength_arrays, intensity_arrays):
    """Interpolate multiple spectra onto a common wavelength axis.

    The common axis is the intersection of all wavelength ranges,
    sampled at 1 nm intervals.

    Args:
        wavelength_arrays: List of wavelength arrays.
        intensity_arrays: List of intensity arrays (same length as wavelength_arrays).

    Returns:
        Tuple of (common_wavelength, list_of_interpolated_intensities, wavelength_range_warning).
        wavelength_range_warning is a string if the common range is significantly
        smaller than any input range, otherwise None.
    """
    if not wavelength_arrays:
        raise ValueError("No spectra provided for alignment.")

    common_minimum_wavelength = max(wavelength.min() for wavelength in wavelength_arrays)
    common_maximum_wavelength = min(wavelength.max() for wavelength in wavelength_arrays)

    if common_minimum_wavelength >= common_maximum_wavelength:
        raise ValueError("Spectra have no overlapping wavelength range.")

    wavelength_range_warning = None
    common_range = common_maximum_wavelength - common_minimum_wavelength
    for wavelength in wavelength_arrays:
        original_range = wavelength.max() - wavelength.min()
        if original_range > 0 and common_range / original_range < 0.8:
            wavelength_range_warning = (
                f"Common wavelength range ({common_minimum_wavelength:.0f}–"
                f"{common_maximum_wavelength:.0f} nm) is significantly smaller "
                f"than some input spectra. Check wavelength ranges."
            )
            break

    common_wavelength = np.arange(
        np.ceil(common_minimum_wavelength),
        np.floor(common_maximum_wavelength) + 1,
        1.0
    )

    interpolated_intensities = []
    for wavelength, intensity in zip(wavelength_arrays, intensity_arrays):
        interpolated = np.interp(common_wavelength, wavelength, intensity)
        interpolated_intensities.append(interpolated)

    return common_wavelength, interpolated_intensities, wavelength_range_warning


def normalize_spectrum_area(wavelength, intensity):
    """Normalize spectrum so its area (integral) equals 1.

    Used for cavity-modified spectra (photon-number-normalized).

    Args:
        wavelength: Wavelength array (nm).
        intensity: Intensity array.

    Returns:
        Normalized intensity array.
    """
    area = np.trapezoid(intensity, wavelength)
    if area <= 0:
        raise ValueError("Spectrum area is zero or negative; cannot normalize.")
    return intensity / area
