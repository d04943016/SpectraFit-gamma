import unittest
import os
import tempfile
import numpy as np

from engine.spectrum_io import parse_spectrum_file
from engine.spectrum_io import align_spectra_to_common_wavelength, normalize_spectrum_area
from engine.spectrum_fitter import fit_el_spectrum, fit_multiple_el_spectra
from engine.color_science import (
    calculate_color_metrics,
    get_cie_1931_spectral_locus,
    get_planckian_locus,
    get_cie_1976_spectral_locus,
)


class TestParseSpectrumTxt(unittest.TestCase):
    """Test .txt spectrum parsing with various delimiters."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir)

    def _write_file(self, filename, content):
        filepath = os.path.join(self.temp_dir, filename)
        with open(filepath, 'w') as f:
            f.write(content)
        return filepath

    def test_parse_space_delimited_txt(self):
        content = "380 0.1\n400 0.5\n420 0.9\n440 0.5\n460 0.1\n"
        filepath = self._write_file('test.txt', content)
        wavelength, intensity = parse_spectrum_file(filepath)
        np.testing.assert_array_almost_equal(wavelength, [380, 400, 420, 440, 460])
        np.testing.assert_array_almost_equal(intensity, [0.1, 0.5, 0.9, 0.5, 0.1])

    def test_parse_tab_delimited_txt(self):
        content = "380\t0.1\n400\t0.5\n420\t0.9\n"
        filepath = self._write_file('test.txt', content)
        wavelength, intensity = parse_spectrum_file(filepath)
        np.testing.assert_array_almost_equal(wavelength, [380, 400, 420])
        np.testing.assert_array_almost_equal(intensity, [0.1, 0.5, 0.9])

    def test_parse_comma_delimited_csv(self):
        content = "380,0.1\n400,0.5\n420,0.9\n"
        filepath = self._write_file('test.csv', content)
        wavelength, intensity = parse_spectrum_file(filepath)
        np.testing.assert_array_almost_equal(wavelength, [380, 400, 420])

    def test_skip_header_lines(self):
        content = "Wavelength Intensity\nnm a.u.\n380 0.1\n400 0.5\n420 0.9\n"
        filepath = self._write_file('test.txt', content)
        wavelength, intensity = parse_spectrum_file(filepath)
        np.testing.assert_array_almost_equal(wavelength, [380, 400, 420])

    def test_parse_xlsx(self):
        import openpyxl
        filepath = os.path.join(self.temp_dir, 'test.xlsx')
        workbook = openpyxl.Workbook()
        sheet = workbook.active
        for row in [(380, 0.1), (400, 0.5), (420, 0.9)]:
            sheet.append(row)
        workbook.save(filepath)
        wavelength, intensity = parse_spectrum_file(filepath)
        np.testing.assert_array_almost_equal(wavelength, [380, 400, 420])
        np.testing.assert_array_almost_equal(intensity, [0.1, 0.5, 0.9])

    def test_empty_file_raises(self):
        filepath = self._write_file('empty.txt', '')
        with self.assertRaises(ValueError):
            parse_spectrum_file(filepath)

    def test_single_column_raises(self):
        filepath = self._write_file('bad.txt', '380\n400\n420\n')
        with self.assertRaises(ValueError):
            parse_spectrum_file(filepath)


class TestWavelengthAlignment(unittest.TestCase):
    """Test wavelength alignment across multiple spectra."""

    def test_align_identical_wavelength_axes(self):
        wavelength_a = np.arange(400, 700, 1.0)
        intensity_a = np.sin(wavelength_a / 50)
        wavelength_b = np.arange(400, 700, 1.0)
        intensity_b = np.cos(wavelength_b / 50)

        common_wl, interpolated, warning = align_spectra_to_common_wavelength(
            [wavelength_a, wavelength_b], [intensity_a, intensity_b]
        )
        self.assertEqual(len(common_wl), 300)
        self.assertIsNone(warning)
        np.testing.assert_array_almost_equal(interpolated[0], intensity_a)

    def test_align_different_ranges(self):
        wavelength_a = np.arange(380, 780, 1.0)
        intensity_a = np.ones(400)
        wavelength_b = np.arange(400, 700, 1.0)
        intensity_b = np.ones(300) * 2.0

        common_wl, interpolated, warning = align_spectra_to_common_wavelength(
            [wavelength_a, wavelength_b], [intensity_a, intensity_b]
        )
        self.assertAlmostEqual(common_wl[0], 400.0)
        self.assertAlmostEqual(common_wl[-1], 699.0)
        np.testing.assert_array_almost_equal(interpolated[0], np.ones(300))
        np.testing.assert_array_almost_equal(interpolated[1], np.ones(300) * 2.0)

    def test_align_warns_on_significant_range_reduction(self):
        wavelength_a = np.arange(300, 900, 1.0)
        intensity_a = np.ones(600)
        wavelength_b = np.arange(450, 550, 1.0)
        intensity_b = np.ones(100)

        _, _, warning = align_spectra_to_common_wavelength(
            [wavelength_a, wavelength_b], [intensity_a, intensity_b]
        )
        self.assertIsNotNone(warning)

    def test_align_no_overlap_raises(self):
        wavelength_a = np.arange(400, 500, 1.0)
        intensity_a = np.ones(100)
        wavelength_b = np.arange(600, 700, 1.0)
        intensity_b = np.ones(100)

        with self.assertRaises(ValueError):
            align_spectra_to_common_wavelength(
                [wavelength_a, wavelength_b], [intensity_a, intensity_b]
            )


class TestNormalizeSpectrum(unittest.TestCase):
    """Test area normalization for cavity-modified spectra."""

    def test_normalized_area_equals_one(self):
        wavelength = np.arange(400, 700, 1.0)
        intensity = np.exp(-0.5 * ((wavelength - 550) / 30) ** 2)

        normalized = normalize_spectrum_area(wavelength, intensity)
        area = np.trapezoid(normalized, wavelength)
        self.assertAlmostEqual(area, 1.0, places=5)

    def test_zero_area_raises(self):
        wavelength = np.arange(400, 700, 1.0)
        intensity = np.zeros(300)

        with self.assertRaises(ValueError):
            normalize_spectrum_area(wavelength, intensity)


class TestFitElSpectrum(unittest.TestCase):
    """Test core EL spectrum fitting algorithm."""

    def _make_test_spectra(self):
        """Create two Gaussian cavity-modified spectra for testing."""
        wavelength = np.arange(380, 781, 1.0)
        blue_spectrum = np.exp(-0.5 * ((wavelength - 480) / 40) ** 2)
        red_spectrum = np.exp(-0.5 * ((wavelength - 610) / 25) ** 2)
        return wavelength, blue_spectrum, red_spectrum

    def test_fit_two_emitters_perfect(self):
        """Perfect (noiseless) spectrum should recover exact gamma."""
        wavelength, blue, red = self._make_test_spectra()
        target_gamma_blue = 0.55
        target_gamma_red = 0.45
        synthetic_el = target_gamma_blue * blue + target_gamma_red * red

        result = fit_el_spectrum(synthetic_el, [blue, red])

        self.assertAlmostEqual(result['exciton_partition_ratios'][0], target_gamma_blue, places=5)
        self.assertAlmostEqual(result['exciton_partition_ratios'][1], target_gamma_red, places=5)
        self.assertAlmostEqual(result['r_squared'], 1.0, places=5)
        self.assertAlmostEqual(result['mean_square_error'], 0.0, places=10)

    def test_fit_two_emitters_noisy(self):
        """Noisy spectrum should recover gamma within tolerance."""
        np.random.seed(42)
        wavelength, blue, red = self._make_test_spectra()
        target_gamma_blue = 0.55
        synthetic_el = target_gamma_blue * blue + 0.45 * red
        noise = np.random.normal(0, 0.005, len(wavelength))
        noisy_el = synthetic_el + noise

        result = fit_el_spectrum(noisy_el, [blue, red])

        self.assertAlmostEqual(result['exciton_partition_ratios'][0], target_gamma_blue, places=1)
        self.assertGreater(result['r_squared'], 0.99)

    def test_fit_three_emitters(self):
        """Three-emitter fit should work correctly."""
        wavelength = np.arange(380, 781, 1.0)
        blue_spectrum = np.exp(-0.5 * ((wavelength - 460) / 30) ** 2)
        green_spectrum = np.exp(-0.5 * ((wavelength - 530) / 25) ** 2)
        red_spectrum = np.exp(-0.5 * ((wavelength - 620) / 25) ** 2)

        synthetic_el = 0.4 * blue_spectrum + 0.35 * green_spectrum + 0.25 * red_spectrum

        result = fit_el_spectrum(synthetic_el, [blue_spectrum, green_spectrum, red_spectrum])

        self.assertAlmostEqual(result['exciton_partition_ratios'][0], 0.4, places=3)
        self.assertAlmostEqual(result['exciton_partition_ratios'][1], 0.35, places=3)
        self.assertAlmostEqual(result['exciton_partition_ratios'][2], 0.25, places=3)

    def test_fit_returns_reconstructed_spectrum(self):
        wavelength, blue, red = self._make_test_spectra()
        synthetic_el = 0.6 * blue + 0.4 * red

        result = fit_el_spectrum(synthetic_el, [blue, red])

        np.testing.assert_array_almost_equal(
            result['reconstructed_spectrum'], synthetic_el, decimal=5
        )

    def test_fit_returns_residual(self):
        wavelength, blue, red = self._make_test_spectra()
        synthetic_el = 0.6 * blue + 0.4 * red

        result = fit_el_spectrum(synthetic_el, [blue, red])

        expected_residual = synthetic_el - np.array(result['reconstructed_spectrum'])
        np.testing.assert_array_almost_equal(
            result['residual'], expected_residual, decimal=10
        )

    def test_fit_negative_coefficient_warning(self):
        """If a coefficient is negative, result should include a warning."""
        wavelength, blue, red = self._make_test_spectra()
        weird_el = blue - 0.3 * red + 0.5

        result = fit_el_spectrum(weird_el, [blue, red])

        has_negative = any(c < 0 for c in result['coefficients'])
        if has_negative:
            self.assertIn('warning', result)


class TestFitMultipleElSpectra(unittest.TestCase):
    """Test batch fitting of multiple EL spectra."""

    def test_fit_multiple_returns_per_spectrum_results(self):
        wavelength = np.arange(380, 781, 1.0)
        blue = np.exp(-0.5 * ((wavelength - 480) / 40) ** 2)
        red = np.exp(-0.5 * ((wavelength - 610) / 25) ** 2)

        el_spectra = [
            0.56 * blue + 0.44 * red,
            0.55 * blue + 0.45 * red,
            0.54 * blue + 0.46 * red,
        ]
        labels = ['6V', '7V', '8V']

        results = fit_multiple_el_spectra(el_spectra, [blue, red], labels)

        self.assertEqual(len(results['per_spectrum_results']), 3)
        self.assertAlmostEqual(
            results['per_spectrum_results'][0]['exciton_partition_ratios'][0], 0.56, places=3
        )
        self.assertIn('mean_exciton_partition_ratios', results['summary'])
        self.assertIn('std_exciton_partition_ratios', results['summary'])

    def test_fit_multiple_summary_statistics(self):
        wavelength = np.arange(380, 781, 1.0)
        blue = np.exp(-0.5 * ((wavelength - 480) / 40) ** 2)
        red = np.exp(-0.5 * ((wavelength - 610) / 25) ** 2)

        el_spectra = [0.55 * blue + 0.45 * red] * 5
        labels = ['6V', '7V', '8V', '9V', '10V']

        results = fit_multiple_el_spectra(el_spectra, [blue, red], labels)

        mean_gamma = results['summary']['mean_exciton_partition_ratios']
        std_gamma = results['summary']['std_exciton_partition_ratios']
        self.assertAlmostEqual(mean_gamma[0], 0.55, places=3)
        self.assertAlmostEqual(std_gamma[0], 0.0, places=3)


class TestColorScience(unittest.TestCase):
    """Test color science calculations: CIE coordinates, CCT, CRI."""

    def _make_d65_spectrum(self):
        """Create an approximate D65 illuminant spectrum."""
        from engine.color_science import _daylight_illuminant_spectrum, CMF_WAVELENGTH
        wavelength = CMF_WAVELENGTH.copy()
        intensity = _daylight_illuminant_spectrum(wavelength, 6504.0)
        return wavelength, intensity

    def test_d65_illuminant_coordinates(self):
        """D65 should have xy approximately (0.3127, 0.3290)."""
        wavelength, intensity = self._make_d65_spectrum()
        result = calculate_color_metrics(wavelength, intensity)
        self.assertAlmostEqual(result['cie_1931_x'], 0.3127, places=2)
        self.assertAlmostEqual(result['cie_1931_y'], 0.3290, places=2)

    def test_monochromatic_on_spectral_locus(self):
        """A monochromatic source should lie on the spectral locus."""
        # Create a narrow Gaussian centered at 550nm (green)
        wavelength = np.arange(380, 781, 1.0)
        intensity = np.exp(-0.5 * ((wavelength - 550.0) / 2.0) ** 2)

        result = calculate_color_metrics(wavelength, intensity)
        spectral_locus_x, spectral_locus_y = get_cie_1931_spectral_locus()

        # The 550nm point on the spectral locus (index 34 in 5nm grid)
        index_550 = 34  # (550 - 380) / 5
        self.assertAlmostEqual(result['cie_1931_x'], spectral_locus_x[index_550], places=1)
        self.assertAlmostEqual(result['cie_1931_y'], spectral_locus_y[index_550], places=1)

    def test_cct_reasonable_range(self):
        """CCT for a warm white should be 2700-6500K."""
        from engine.color_science import _planckian_spectrum, CMF_WAVELENGTH
        # Create a 3000K blackbody spectrum
        wavelength = CMF_WAVELENGTH.copy()
        intensity = _planckian_spectrum(wavelength, 3000.0)

        result = calculate_color_metrics(wavelength, intensity)
        self.assertGreater(result['correlated_color_temperature'], 2700)
        self.assertLess(result['correlated_color_temperature'], 3500)

    def test_cct_for_cool_white(self):
        """CCT for a 6500K blackbody should be close to 6500K."""
        from engine.color_science import _planckian_spectrum, CMF_WAVELENGTH
        wavelength = CMF_WAVELENGTH.copy()
        intensity = _planckian_spectrum(wavelength, 6500.0)

        result = calculate_color_metrics(wavelength, intensity)
        self.assertGreater(result['correlated_color_temperature'], 6000)
        self.assertLess(result['correlated_color_temperature'], 7000)

    def test_chromaticity_coordinates_sum_constraint(self):
        """CIE 1931 x + y should be less than 1 for any visible spectrum."""
        wavelength = np.arange(380, 781, 1.0)
        intensity = np.ones_like(wavelength)

        result = calculate_color_metrics(wavelength, intensity)
        self.assertLess(result['cie_1931_x'] + result['cie_1931_y'], 1.0)
        self.assertGreater(result['cie_1931_x'], 0.0)
        self.assertGreater(result['cie_1931_y'], 0.0)

    def test_cie_1976_relationship_to_1960(self):
        """CIE 1976 u' should equal CIE 1960 u, and v' = 1.5 * v."""
        wavelength = np.arange(380, 781, 1.0)
        intensity = np.exp(-0.5 * ((wavelength - 500.0) / 50.0) ** 2)

        result = calculate_color_metrics(wavelength, intensity)
        self.assertAlmostEqual(result['cie_1976_u_prime'], result['cie_1960_u'], places=10)
        self.assertAlmostEqual(result['cie_1976_v_prime'], 1.5 * result['cie_1960_v'], places=10)

    def test_all_return_values_are_python_floats(self):
        """All returned values should be plain Python floats for JSON serialization."""
        wavelength = np.arange(380, 781, 1.0)
        intensity = np.ones_like(wavelength)

        result = calculate_color_metrics(wavelength, intensity)
        for key, value in result.items():
            if value is not None:
                self.assertIsInstance(value, float,
                                     f"{key} should be a Python float, got {type(value)}")

    def test_spectral_locus_length(self):
        """Spectral locus should have the same length as CMF wavelength array."""
        from engine.color_science import CMF_WAVELENGTH
        x_locus, y_locus = get_cie_1931_spectral_locus()
        self.assertEqual(len(x_locus), len(CMF_WAVELENGTH))
        self.assertEqual(len(y_locus), len(CMF_WAVELENGTH))

    def test_planckian_locus_shape(self):
        """Planckian locus should return arrays of requested length."""
        x_locus, y_locus, temperatures = get_planckian_locus(
            temperature_min=2000, temperature_max=10000, num_points=50
        )
        self.assertEqual(len(x_locus), 50)
        self.assertEqual(len(y_locus), 50)
        self.assertEqual(len(temperatures), 50)

    def test_cie_1976_spectral_locus(self):
        """CIE 1976 spectral locus should return valid arrays."""
        u_prime_locus, v_prime_locus = get_cie_1976_spectral_locus()
        from engine.color_science import CMF_WAVELENGTH
        self.assertEqual(len(u_prime_locus), len(CMF_WAVELENGTH))
        self.assertEqual(len(v_prime_locus), len(CMF_WAVELENGTH))

    def test_cri_for_blackbody(self):
        """A blackbody radiator should have CRI = 100 (or very close)."""
        from engine.color_science import _planckian_spectrum, CMF_WAVELENGTH
        wavelength = CMF_WAVELENGTH.copy()
        intensity = _planckian_spectrum(wavelength, 3000.0)

        result = calculate_color_metrics(wavelength, intensity)
        if result['color_rendering_index'] is not None:
            self.assertGreater(result['color_rendering_index'], 95)


if __name__ == '__main__':
    unittest.main()
