"""Core EL spectrum fitting: MSE minimization to extract exciton partition ratios.

Implements the matrix-based fitting approach from:
CCWu 2022, Organic Electronics 104, 106474 (Eq. 1-9).
"""

import numpy as np


def fit_el_spectrum(experimental_el_spectrum, cavity_modified_spectra):
    """Fit a single white EL spectrum as a weighted sum of cavity-modified spectra.

    Solves: SpCal_White(λ) = A * SpCal_1(λ) + B * SpCal_2(λ) + ...
    by minimizing MSE between experimental and reconstructed spectra.

    Args:
        experimental_el_spectrum: 1D numpy array of the experimental white EL spectrum.
        cavity_modified_spectra: List of 1D numpy arrays, one per emitter.

    Returns:
        Dict with keys:
            coefficients: list of fitted coefficients [A, B, ...]
            exciton_partition_ratios: list of gamma values (coefficients normalized to sum=1)
            reconstructed_spectrum: list (1D)
            residual: list (1D, experimental - reconstructed)
            mean_square_error: float
            r_squared: float
            warning: str (only present if any coefficient is negative)
    """
    number_of_emitters = len(cavity_modified_spectra)
    number_of_wavelengths = len(experimental_el_spectrum)

    # Build matrix M (Eq. 5-7): M[i][j] = sum(SpCal_i * SpCal_j)
    coefficient_matrix = np.zeros((number_of_emitters, number_of_emitters))
    for i in range(number_of_emitters):
        for j in range(number_of_emitters):
            coefficient_matrix[i][j] = np.sum(
                cavity_modified_spectra[i] * cavity_modified_spectra[j]
            )

    # Build right-hand-side vector: rhs[i] = sum(SpExp * SpCal_i)
    right_hand_side = np.zeros(number_of_emitters)
    for i in range(number_of_emitters):
        right_hand_side[i] = np.sum(
            experimental_el_spectrum * cavity_modified_spectra[i]
        )

    # Solve M @ coefficients = rhs (Eq. 8)
    try:
        coefficients = np.linalg.solve(coefficient_matrix, right_hand_side)
    except np.linalg.LinAlgError:
        # Singular matrix — spectra are linearly dependent or zero
        coefficients = np.zeros(number_of_emitters)

    # Compute exciton partition ratios (Eq. 9)
    coefficient_sum = np.sum(coefficients)
    if abs(coefficient_sum) < 1e-30:
        exciton_partition_ratios = np.zeros(number_of_emitters)
    else:
        exciton_partition_ratios = coefficients / coefficient_sum

    # Compute reconstructed spectrum
    reconstructed_spectrum = np.zeros(number_of_wavelengths)
    for i in range(number_of_emitters):
        reconstructed_spectrum += coefficients[i] * cavity_modified_spectra[i]

    # Compute residual
    residual = experimental_el_spectrum - reconstructed_spectrum

    # Compute MSE
    mean_square_error = float(np.mean(residual ** 2))

    # Compute R-squared
    total_sum_of_squares = np.sum(
        (experimental_el_spectrum - np.mean(experimental_el_spectrum)) ** 2
    )
    residual_sum_of_squares = np.sum(residual ** 2)
    if total_sum_of_squares == 0:
        r_squared = 1.0
    else:
        r_squared = float(1.0 - residual_sum_of_squares / total_sum_of_squares)

    result = {
        'coefficients': coefficients.tolist(),
        'exciton_partition_ratios': exciton_partition_ratios.tolist(),
        'reconstructed_spectrum': reconstructed_spectrum.tolist(),
        'residual': residual.tolist(),
        'mean_square_error': mean_square_error,
        'r_squared': r_squared,
    }

    if any(c < 0 for c in coefficients):
        result['warning'] = (
            'Negative fitting coefficient(s) detected. This may indicate that '
            'the cavity-modified spectra do not well represent the emitters '
            'in the actual device structure.'
        )

    return result


def fit_multiple_el_spectra(experimental_el_spectra, cavity_modified_spectra, labels):
    """Fit multiple EL spectra against the same set of cavity-modified spectra.

    Args:
        experimental_el_spectra: List of 1D numpy arrays (one per bias voltage).
        cavity_modified_spectra: List of 1D numpy arrays (one per emitter).
        labels: List of label strings (one per EL spectrum).

    Returns:
        Dict with keys:
            per_spectrum_results: list of fit_el_spectrum() result dicts, each with 'label' key.
            summary: dict with mean/std of gamma, coefficients, MSE, R².
    """
    per_spectrum_results = []
    for i, el_spectrum in enumerate(experimental_el_spectra):
        result = fit_el_spectrum(el_spectrum, cavity_modified_spectra)
        result['label'] = labels[i] if i < len(labels) else f'Spectrum {i + 1}'
        per_spectrum_results.append(result)

    all_exciton_partition_ratios = np.array(
        [r['exciton_partition_ratios'] for r in per_spectrum_results]
    )
    all_coefficients = np.array(
        [r['coefficients'] for r in per_spectrum_results]
    )
    all_mean_square_errors = np.array(
        [r['mean_square_error'] for r in per_spectrum_results]
    )
    all_r_squared = np.array(
        [r['r_squared'] for r in per_spectrum_results]
    )

    summary = {
        'mean_exciton_partition_ratios': np.mean(all_exciton_partition_ratios, axis=0).tolist(),
        'std_exciton_partition_ratios': np.std(all_exciton_partition_ratios, axis=0).tolist(),
        'mean_coefficients': np.mean(all_coefficients, axis=0).tolist(),
        'std_coefficients': np.std(all_coefficients, axis=0).tolist(),
        'mean_mean_square_error': float(np.mean(all_mean_square_errors)),
        'mean_r_squared': float(np.mean(all_r_squared)),
    }

    return {
        'per_spectrum_results': per_spectrum_results,
        'summary': summary,
    }
