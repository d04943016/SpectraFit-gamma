import unittest
import os
import tempfile
import numpy as np

from engine.spectrum_io import parse_spectrum_file
from engine.spectrum_io import align_spectra_to_common_wavelength, normalize_spectrum_area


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


if __name__ == '__main__':
    unittest.main()
