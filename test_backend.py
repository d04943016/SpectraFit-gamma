import unittest
import os
import tempfile
import numpy as np

from engine.spectrum_io import parse_spectrum_file
from engine.spectrum_io import align_spectra_to_common_wavelength, normalize_spectrum_area
from engine.spectrum_fitter import fit_el_spectrum, fit_multiple_el_spectra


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


if __name__ == '__main__':
    unittest.main()
