import unittest
import os
import tempfile
import numpy as np

from engine.spectrum_io import parse_spectrum_file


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


if __name__ == '__main__':
    unittest.main()
