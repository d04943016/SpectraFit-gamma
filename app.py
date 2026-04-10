#!/usr/bin/env python3
"""SpectraFit-γ (Exciton Ratio Extractor) — Flask web application."""

import io
import os
import csv
import re
import uuid
import time
import shutil
import tempfile
import threading
import numpy as np
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename

from engine.spectrum_io import (
    parse_spectrum_file,
    align_spectra_to_common_wavelength,
    normalize_spectrum_area,
)
from engine.spectrum_fitter import fit_multiple_el_spectra
from engine.color_science import (
    calculate_color_metrics,
    get_cie_1931_spectral_locus,
    get_planckian_locus,
    get_cie_1976_spectral_locus,
    generate_chromaticity_image,
)

# ── Flask app setup ───────────────────────────────────────────────────────────
_BASE = os.path.dirname(os.path.abspath(__file__))
_TEMPLATE_DIR = os.path.join(_BASE, 'templates')
_EXAMPLE_DIR = os.path.join(_BASE, 'example')
UPLOAD_DIR = os.path.join(tempfile.gettempdir(), 'white_oled_exciton_uploads')

app = Flask(__name__, template_folder=_TEMPLATE_DIR)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB upload limit

ALLOWED_EXTENSIONS = {'.txt', '.csv', '.xlsx'}
_UUID_PATTERN = re.compile(r'^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$')

# ── Session management ────────────────────────────────────────────────────────
SESSION_TIMEOUT = 24 * 3600
MAX_SESSIONS = 100
MAX_EMITTERS = 6
MAX_EL_SPECTRA = 50
DEFAULT_SESSION = '_default'
_sessions_lock = threading.Lock()
sessions = {}


def _is_valid_session_id(session_id):
    """Validate session ID is a UUID or the default."""
    return session_id == DEFAULT_SESSION or bool(_UUID_PATTERN.match(session_id))


def _is_allowed_file(filename):
    """Check file extension is in the allowlist."""
    return os.path.splitext(filename)[1].lower() in ALLOWED_EXTENSIONS


def _new_session_state():
    return {
        'last_seen': time.time(),
        'emitter_names': [],
        'cavity_modified_spectra': {},
        'el_spectra': {},
        'fit_results': None,
    }


def get_session(session_id):
    with _sessions_lock:
        if session_id not in sessions:
            sessions[session_id] = _new_session_state()
        else:
            sessions[session_id]['last_seen'] = time.time()
        return sessions[session_id]


def cleanup_session(session_id):
    with _sessions_lock:
        sessions.pop(session_id, None)
    session_upload_directory = os.path.join(UPLOAD_DIR, session_id)
    if os.path.exists(session_upload_directory):
        shutil.rmtree(session_upload_directory)


def cleanup_expired_sessions():
    now = time.time()
    with _sessions_lock:
        expired_session_ids = [
            session_id for session_id, state in list(sessions.items())
            if now - state['last_seen'] > SESSION_TIMEOUT
        ]
    for session_id in expired_session_ids:
        cleanup_session(session_id)


def _get_session_id(request_object):
    if request_object.is_json and request_object.json:
        value = request_object.json.get('session_id')
        if value and _is_valid_session_id(value):
            return value
    value = request_object.form.get('session_id') or request_object.args.get('session_id')
    if value and _is_valid_session_id(value):
        return value
    return DEFAULT_SESSION


# Clean uploads on server start
if os.path.exists(UPLOAD_DIR):
    shutil.rmtree(UPLOAD_DIR)
os.makedirs(UPLOAD_DIR, exist_ok=True)


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/init_session', methods=['POST'])
def init_session_route():
    cleanup_expired_sessions()
    if len(sessions) >= MAX_SESSIONS:
        return jsonify({'error': 'Too many active sessions. Try again later.'}), 429
    session_id = str(uuid.uuid4())
    get_session(session_id)
    return jsonify({'session_id': session_id})


@app.route('/cleanup', methods=['POST'])
def cleanup_route():
    session_id = request.form.get('session_id') or (request.json or {}).get('session_id')
    if session_id and _is_valid_session_id(session_id):
        cleanup_session(session_id)
    return jsonify({'ok': True})


@app.route('/api/upload_cavity_modified_spectrum', methods=['POST'])
def upload_cavity_modified_spectrum():
    session_id = _get_session_id(request)
    session = get_session(session_id)
    try:
        emitter_index = int(request.form.get('emitter_index', 0))
    except (ValueError, TypeError):
        return jsonify({'error': 'Invalid emitter index.'}), 400
    if emitter_index < 0 or emitter_index >= MAX_EMITTERS:
        return jsonify({'error': f'Emitter index must be 0-{MAX_EMITTERS - 1}.'}), 400

    uploaded_file = request.files.get('file')
    if not uploaded_file or not uploaded_file.filename:
        return jsonify({'error': 'No file provided.'}), 400

    safe_name = secure_filename(uploaded_file.filename)
    if not safe_name or not _is_allowed_file(safe_name):
        return jsonify({'error': 'Invalid file type. Allowed: .txt, .csv, .xlsx'}), 400

    upload_directory = os.path.join(UPLOAD_DIR, session_id, 'cavity_modified')
    os.makedirs(upload_directory, exist_ok=True)
    filepath = os.path.join(upload_directory, safe_name)
    uploaded_file.save(filepath)

    try:
        wavelength, intensity = parse_spectrum_file(filepath)
        normalized_intensity = normalize_spectrum_area(wavelength, intensity)
    except ValueError as error:
        return jsonify({'error': str(error)}), 400

    session['cavity_modified_spectra'][emitter_index] = {
        'filename': uploaded_file.filename,
        'wavelength': wavelength.tolist(),
        'intensity': normalized_intensity.tolist(),
    }
    session['fit_results'] = None

    return jsonify({
        'emitter_index': emitter_index,
        'filename': uploaded_file.filename,
        'wavelength_range': [float(wavelength.min()), float(wavelength.max())],
        'num_points': len(wavelength),
    })


@app.route('/api/upload_el_spectrum', methods=['POST'])
def upload_el_spectrum():
    session_id = _get_session_id(request)
    session = get_session(session_id)

    files = request.files.getlist('files')
    if not files:
        return jsonify({'error': 'No files provided.'}), 400

    upload_directory = os.path.join(UPLOAD_DIR, session_id, 'el_spectra')
    os.makedirs(upload_directory, exist_ok=True)

    uploaded_file_info = []
    errors = []

    existing_indices = list(session['el_spectra'].keys())
    if len(existing_indices) >= MAX_EL_SPECTRA:
        return jsonify({'error': f'Maximum {MAX_EL_SPECTRA} EL spectra allowed.'}), 400
    next_index = max(existing_indices) + 1 if existing_indices else 0

    for uploaded_file in files:
        if not uploaded_file.filename:
            continue
        safe_name = secure_filename(uploaded_file.filename)
        if not safe_name or not _is_allowed_file(safe_name):
            errors.append(f'{uploaded_file.filename}: Invalid file type. Allowed: .txt, .csv, .xlsx')
            continue
        filepath = os.path.join(upload_directory, safe_name)
        uploaded_file.save(filepath)

        try:
            wavelength, intensity = parse_spectrum_file(filepath)
        except ValueError as error:
            errors.append(f'{safe_name}: {str(error)}')
            continue

        label = os.path.splitext(safe_name)[0]
        session['el_spectra'][next_index] = {
            'filename': uploaded_file.filename,
            'label': label,
            'wavelength': wavelength.tolist(),
            'intensity': intensity.tolist(),
        }
        uploaded_file_info.append({
            'index': next_index,
            'filename': uploaded_file.filename,
            'label': label,
            'wavelength_range': [float(wavelength.min()), float(wavelength.max())],
            'num_points': len(wavelength),
        })
        next_index += 1

    session['fit_results'] = None

    result = {'uploaded': uploaded_file_info}
    if errors:
        result['errors'] = errors
    return jsonify(result)


@app.route('/api/remove_el_spectrum', methods=['POST'])
def remove_el_spectrum():
    session_id = _get_session_id(request)
    session = get_session(session_id)
    data = request.get_json() or {}
    try:
        spectrum_index = int(data.get('index', -1))
    except (ValueError, TypeError):
        return jsonify({'error': 'Invalid index.'}), 400

    if spectrum_index in session['el_spectra']:
        del session['el_spectra'][spectrum_index]
        session['fit_results'] = None
        return jsonify({'ok': True})
    return jsonify({'error': 'Spectrum not found.'}), 404


@app.route('/api/remove_cavity_modified_spectrum', methods=['POST'])
def remove_cavity_modified_spectrum():
    session_id = _get_session_id(request)
    session = get_session(session_id)
    data = request.get_json() or {}
    try:
        emitter_index = int(data.get('emitter_index', -1))
    except (ValueError, TypeError):
        return jsonify({'error': 'Invalid emitter index.'}), 400

    if emitter_index in session['cavity_modified_spectra']:
        del session['cavity_modified_spectra'][emitter_index]
        session['fit_results'] = None
        return jsonify({'ok': True})
    return jsonify({'error': 'Spectrum not found.'}), 404


@app.route('/api/update_el_label', methods=['POST'])
def update_el_label():
    session_id = _get_session_id(request)
    session = get_session(session_id)
    data = request.get_json() or {}
    try:
        spectrum_index = int(data.get('index', -1))
    except (ValueError, TypeError):
        return jsonify({'error': 'Invalid index.'}), 400
    new_label = str(data.get('label', ''))[:200]  # limit label length

    if spectrum_index in session['el_spectra']:
        session['el_spectra'][spectrum_index]['label'] = new_label
        return jsonify({'ok': True})
    return jsonify({'error': 'Spectrum not found.'}), 404


@app.route('/api/load_example', methods=['POST'])
def load_example():
    session_id = _get_session_id(request)
    session = get_session(session_id)

    session['cavity_modified_spectra'] = {}
    session['el_spectra'] = {}
    session['fit_results'] = None

    cavity_files = [
        (0, 'cavity_modified_spectrum_blue.txt', 'Emitter 1'),
        (1, 'cavity_modified_spectrum_red.txt', 'Emitter 2'),
    ]
    for emitter_index, filename, emitter_name in cavity_files:
        filepath = os.path.join(_EXAMPLE_DIR, filename)
        wavelength, intensity = parse_spectrum_file(filepath)
        normalized_intensity = normalize_spectrum_area(wavelength, intensity)
        session['cavity_modified_spectra'][emitter_index] = {
            'filename': filename,
            'wavelength': wavelength.tolist(),
            'intensity': normalized_intensity.tolist(),
        }

    el_files = [
        (0, 'EL_6V.txt', '6V'),
        (1, 'EL_7V.txt', '7V'),
        (2, 'EL_8V.txt', '8V'),
        (3, 'EL_9V.txt', '9V'),
        (4, 'EL_10V.txt', '10V'),
    ]
    for spectrum_index, filename, label in el_files:
        filepath = os.path.join(_EXAMPLE_DIR, filename)
        wavelength, intensity = parse_spectrum_file(filepath)
        session['el_spectra'][spectrum_index] = {
            'filename': filename,
            'label': label,
            'wavelength': wavelength.tolist(),
            'intensity': intensity.tolist(),
        }

    session['emitter_names'] = ['Emitter 1', 'Emitter 2']

    return jsonify({
        'emitter_count': 2,
        'emitter_names': session['emitter_names'],
        'cavity_modified_spectra': [
            {'emitter_index': i, 'filename': d['filename']}
            for i, d in session['cavity_modified_spectra'].items()
        ],
        'el_spectra': [
            {'index': i, 'filename': d['filename'], 'label': d['label']}
            for i, d in session['el_spectra'].items()
        ],
    })


@app.route('/api/fit', methods=['POST'])
def fit():
    session_id = _get_session_id(request)
    session = get_session(session_id)

    cavity_modified_spectra_data = session['cavity_modified_spectra']
    el_spectra_data = session['el_spectra']

    if len(cavity_modified_spectra_data) < 2:
        return jsonify({'error': 'At least 2 cavity-modified spectra are required.'}), 400
    if len(el_spectra_data) < 1:
        return jsonify({'error': 'At least 1 EL spectrum is required.'}), 400

    sorted_cavity_indices = sorted(cavity_modified_spectra_data.keys())
    sorted_el_indices = sorted(el_spectra_data.keys())

    all_wavelength_arrays = []
    all_intensity_arrays = []

    for index in sorted_cavity_indices:
        data = cavity_modified_spectra_data[index]
        all_wavelength_arrays.append(np.array(data['wavelength']))
        all_intensity_arrays.append(np.array(data['intensity']))

    for index in sorted_el_indices:
        data = el_spectra_data[index]
        all_wavelength_arrays.append(np.array(data['wavelength']))
        all_intensity_arrays.append(np.array(data['intensity']))

    try:
        common_wavelength, aligned_intensities, wavelength_warning = \
            align_spectra_to_common_wavelength(all_wavelength_arrays, all_intensity_arrays)
    except ValueError as error:
        return jsonify({'error': str(error)}), 400

    number_of_emitters = len(sorted_cavity_indices)
    aligned_cavity_spectra = aligned_intensities[:number_of_emitters]
    aligned_el_spectra = aligned_intensities[number_of_emitters:]
    labels = [el_spectra_data[i]['label'] for i in sorted_el_indices]

    fit_results = fit_multiple_el_spectra(
        aligned_el_spectra, aligned_cavity_spectra, labels
    )

    # Calculate color metrics for each EL spectrum
    for i, el_spectrum in enumerate(aligned_el_spectra):
        color_metrics = calculate_color_metrics(common_wavelength, np.array(el_spectrum))
        fit_results['per_spectrum_results'][i]['color_metrics'] = color_metrics

    session['fit_results'] = fit_results

    emitter_names = session.get('emitter_names', [])
    if not emitter_names:
        emitter_names = [f'Emitter {i + 1}' for i in range(number_of_emitters)]

    # Chromaticity diagram locus data
    locus_1931_x, locus_1931_y = get_cie_1931_spectral_locus()
    locus_1976_u, locus_1976_v = get_cie_1976_spectral_locus()
    planckian_x, planckian_y, planckian_temperatures = get_planckian_locus()
    # Convert Planckian locus to 1976 coordinates
    planckian_u = [4 * x / (-2 * x + 12 * y + 3) if (-2 * x + 12 * y + 3) != 0 else 0
                   for x, y in zip(planckian_x, planckian_y)]
    planckian_v = [9 * y / (-2 * x + 12 * y + 3) if (-2 * x + 12 * y + 3) != 0 else 0
                   for x, y in zip(planckian_x, planckian_y)]

    response = {
        'common_wavelength': common_wavelength.tolist(),
        'emitter_names': emitter_names,
        'number_of_emitters': number_of_emitters,
        'number_of_el_spectra': len(aligned_el_spectra),
        'wavelength_range': [float(common_wavelength.min()), float(common_wavelength.max())],
        'cavity_modified_spectra': [s.tolist() for s in aligned_cavity_spectra],
        'per_spectrum_results': fit_results['per_spectrum_results'],
        'summary': fit_results['summary'],
        'chromaticity_locus': {
            'cie_1931': {'x': locus_1931_x.tolist(), 'y': locus_1931_y.tolist()},
            'cie_1976': {'u_prime': locus_1976_u.tolist(), 'v_prime': locus_1976_v.tolist()},
            'planckian': {
                'cie_1931_x': planckian_x.tolist(), 'cie_1931_y': planckian_y.tolist(),
                'cie_1976_u_prime': planckian_u, 'cie_1976_v_prime': planckian_v,
                'temperatures': planckian_temperatures.tolist(),
            },
        },
    }
    if wavelength_warning:
        response['wavelength_warning'] = wavelength_warning

    return jsonify(response)


@app.route('/api/download_results', methods=['POST'])
def download_results():
    session_id = _get_session_id(request)
    session = get_session(session_id)

    fit_results = session.get('fit_results')
    if not fit_results:
        return jsonify({'error': 'No fit results available. Run fitting first.'}), 400

    emitter_names = session.get('emitter_names', [])
    number_of_emitters = len(fit_results['per_spectrum_results'][0]['exciton_partition_ratios'])
    if not emitter_names:
        emitter_names = [f'Emitter {i + 1}' for i in range(number_of_emitters)]

    buffer = io.StringIO()
    writer = csv.writer(buffer)

    header = ['Label']
    for name in emitter_names:
        header.append(f'gamma_{name}')
    for name in emitter_names:
        header.append(f'Coefficient_{name}')
    header.extend(['MSE', 'R_squared',
                   'CIE1931_x', 'CIE1931_y', 'CIE1960_u', 'CIE1960_v',
                   'CIE1976_u_prime', 'CIE1976_v_prime', 'CCT_K', 'CRI_Ra'])
    writer.writerow(header)

    for result in fit_results['per_spectrum_results']:
        row = [result['label']]
        for gamma in result['exciton_partition_ratios']:
            row.append(f'{gamma:.6f}')
        for coefficient in result['coefficients']:
            row.append(f'{coefficient:.6e}')
        row.append(f'{result["mean_square_error"]:.6e}')
        row.append(f'{result["r_squared"]:.6f}')
        cm = result.get('color_metrics', {})
        row.append(f'{cm.get("cie_1931_x", 0):.4f}')
        row.append(f'{cm.get("cie_1931_y", 0):.4f}')
        row.append(f'{cm.get("cie_1960_u", 0):.4f}')
        row.append(f'{cm.get("cie_1960_v", 0):.4f}')
        row.append(f'{cm.get("cie_1976_u_prime", 0):.4f}')
        row.append(f'{cm.get("cie_1976_v_prime", 0):.4f}')
        row.append(f'{cm.get("correlated_color_temperature", 0):.0f}')
        cri = cm.get('color_rendering_index')
        row.append(f'{cri:.1f}' if cri is not None else 'N/A')
        writer.writerow(row)

    summary = fit_results['summary']
    summary_row = ['Mean +/- Std']
    for i in range(number_of_emitters):
        mean = summary['mean_exciton_partition_ratios'][i]
        std = summary['std_exciton_partition_ratios'][i]
        summary_row.append(f'{mean:.6f} +/- {std:.6f}')
    for i in range(number_of_emitters):
        mean = summary['mean_coefficients'][i]
        std = summary['std_coefficients'][i]
        summary_row.append(f'{mean:.6e} +/- {std:.6e}')
    summary_row.append(f'{summary["mean_mean_square_error"]:.6e}')
    summary_row.append(f'{summary["mean_r_squared"]:.6f}')
    writer.writerow(summary_row)

    buffer.seek(0)
    return send_file(
        io.BytesIO(buffer.getvalue().encode()),
        mimetype='text/csv',
        as_attachment=True,
        download_name='fit_results.csv',
    )


# Cache chromaticity images (expensive to generate)
_chromaticity_image_cache = {}


@app.route('/api/chromaticity_image', methods=['GET'])
def chromaticity_image():
    color_space = request.args.get('color_space', 'cie1931')
    if color_space not in ('cie1931', 'cie1960', 'cie1976'):
        return jsonify({'error': 'Invalid color space'}), 400

    if color_space not in _chromaticity_image_cache:
        _chromaticity_image_cache[color_space] = generate_chromaticity_image(
            color_space=color_space, resolution=400
        )

    return jsonify(_chromaticity_image_cache[color_space])


# ── Heartbeat: auto-shutdown when browser closes ─────────────────────────────
_last_heartbeat = time.time()
_HEARTBEAT_TIMEOUT = 15  # seconds without heartbeat before shutdown


def _watchdog():
    """Background thread: shutdown server if no heartbeat received."""
    while True:
        time.sleep(3)
        if time.time() - _last_heartbeat > _HEARTBEAT_TIMEOUT:
            print('\n[Server] No browser heartbeat — shutting down.')
            os._exit(0)


@app.route('/api/heartbeat', methods=['POST'])
def heartbeat():
    global _last_heartbeat
    _last_heartbeat = time.time()
    return '', 204


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    import webbrowser

    port = int(os.environ.get('PORT', 5002))
    auto_shutdown = os.environ.get('AUTO_SHUTDOWN', '1') == '1'

    if auto_shutdown and os.environ.get('WERKZEUG_RUN_MAIN') != 'true':
        threading.Thread(target=_watchdog, daemon=True).start()

    app.run(debug=False, port=port)
