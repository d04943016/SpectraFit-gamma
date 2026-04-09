import unittest
import os
import io
import numpy as np

from app import app, sessions, UPLOAD_DIR


class TestE2EBase(unittest.TestCase):
    """Base class for E2E tests with session helpers."""

    def setUp(self):
        app.config['TESTING'] = True
        self.client = app.test_client()
        sessions.clear()

    def _new_session(self):
        response = self.client.post('/init_session')
        return response.get_json()['session_id']

    def _make_spectrum_file(self, wavelength_start, wavelength_end, peak, sigma):
        """Create an in-memory spectrum file."""
        wavelength = np.arange(wavelength_start, wavelength_end + 1, 1.0)
        intensity = np.exp(-0.5 * ((wavelength - peak) / sigma) ** 2)
        content = '\n'.join(f'{w:.1f} {i:.8e}' for w, i in zip(wavelength, intensity))
        return io.BytesIO(content.encode())


class TestSessionIsolation(TestE2EBase):

    def test_sessions_do_not_share_data(self):
        session_id_a = self._new_session()
        session_id_b = self._new_session()

        self.client.post(
            '/api/upload_cavity_modified_spectrum',
            data={
                'session_id': session_id_a,
                'emitter_index': '0',
                'file': (self._make_spectrum_file(380, 780, 480, 34), 'blue.txt'),
            },
            content_type='multipart/form-data',
        )

        from app import get_session
        session_b = get_session(session_id_b)
        self.assertEqual(len(session_b['cavity_modified_spectra']), 0)


class TestUploadCavityModifiedSpectrum(TestE2EBase):

    def test_upload_and_verify_stored(self):
        session_id = self._new_session()
        response = self.client.post(
            '/api/upload_cavity_modified_spectrum',
            data={
                'session_id': session_id,
                'emitter_index': '0',
                'file': (self._make_spectrum_file(380, 780, 480, 34), 'blue.txt'),
            },
            content_type='multipart/form-data',
        )
        data = response.get_json()
        self.assertEqual(data['emitter_index'], 0)
        self.assertEqual(data['filename'], 'blue.txt')
        self.assertEqual(data['num_points'], 401)


class TestUploadElSpectrum(TestE2EBase):

    def test_upload_multiple_files(self):
        session_id = self._new_session()
        response = self.client.post(
            '/api/upload_el_spectrum',
            data={
                'session_id': session_id,
                'files': [
                    (self._make_spectrum_file(380, 780, 500, 60), 'EL_6V.txt'),
                    (self._make_spectrum_file(380, 780, 500, 60), 'EL_7V.txt'),
                ],
            },
            content_type='multipart/form-data',
        )
        data = response.get_json()
        self.assertEqual(len(data['uploaded']), 2)
        self.assertEqual(data['uploaded'][0]['label'], 'EL_6V')
        self.assertEqual(data['uploaded'][1]['label'], 'EL_7V')


class TestLoadExample(TestE2EBase):

    def test_load_example_data(self):
        session_id = self._new_session()
        response = self.client.post(
            '/api/load_example',
            json={'session_id': session_id},
        )
        data = response.get_json()
        self.assertEqual(data['emitter_count'], 2)
        self.assertEqual(len(data['cavity_modified_spectra']), 2)
        self.assertEqual(len(data['el_spectra']), 5)


class TestFit(TestE2EBase):

    def test_fit_with_example_data(self):
        session_id = self._new_session()
        self.client.post('/api/load_example', json={'session_id': session_id})
        response = self.client.post('/api/fit', json={'session_id': session_id})
        data = response.get_json()

        self.assertEqual(data['number_of_emitters'], 2)
        self.assertEqual(data['number_of_el_spectra'], 5)
        self.assertEqual(len(data['per_spectrum_results']), 5)

        for result in data['per_spectrum_results']:
            gamma_blue = result['exciton_partition_ratios'][0]
            self.assertGreater(gamma_blue, 0.50)
            self.assertLess(gamma_blue, 0.60)
            self.assertGreater(result['r_squared'], 0.99)

        mean_gamma = data['summary']['mean_exciton_partition_ratios'][0]
        self.assertAlmostEqual(mean_gamma, 0.55, places=1)

    def test_fit_without_enough_data(self):
        session_id = self._new_session()
        response = self.client.post('/api/fit', json={'session_id': session_id})
        self.assertEqual(response.status_code, 400)
        self.assertIn('error', response.get_json())


class TestDownloadResults(TestE2EBase):

    def test_download_csv(self):
        session_id = self._new_session()
        self.client.post('/api/load_example', json={'session_id': session_id})
        self.client.post('/api/fit', json={'session_id': session_id})

        response = self.client.post(
            '/api/download_results', json={'session_id': session_id}
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn('text/csv', response.content_type)
        content = response.data.decode()
        lines = content.strip().split('\n')
        # Header + 5 data rows + 1 summary row
        self.assertEqual(len(lines), 7)

    def test_download_without_fit_returns_error(self):
        session_id = self._new_session()
        response = self.client.post(
            '/api/download_results', json={'session_id': session_id}
        )
        self.assertEqual(response.status_code, 400)


if __name__ == '__main__':
    unittest.main()
