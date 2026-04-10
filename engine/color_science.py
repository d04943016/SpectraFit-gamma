"""Color science calculations: CIE chromaticity, CCT, and CRI from spectral data.

Implements CIE 1931/1960/1976 chromaticity coordinates, correlated color temperature
(McCamy's approximation), and color rendering index (CIE 13.3-1995 method).
"""

import numpy as np


# =============================================================================
# CIE 1931 2° Standard Observer Color Matching Functions (380-780nm, 5nm steps)
# =============================================================================

CMF_WAVELENGTH = np.arange(380, 785, 5, dtype=np.float64)

# x̄(λ) - CIE 1931 2° standard observer
CMF_X_BAR = np.array([
    0.0014, 0.0022, 0.0042, 0.0076, 0.0143,
    0.0232, 0.0435, 0.0776, 0.1344, 0.2148,
    0.2839, 0.3285, 0.3483, 0.3481, 0.3362,
    0.3187, 0.2908, 0.2511, 0.1954, 0.1421,
    0.0956, 0.0580, 0.0320, 0.0147, 0.0049,
    0.0024, 0.0093, 0.0291, 0.0633, 0.1096,
    0.1655, 0.2257, 0.2904, 0.3597, 0.4334,
    0.5121, 0.5945, 0.6784, 0.7621, 0.8425,
    0.9163, 0.9786, 1.0263, 1.0567, 1.0622,
    1.0456, 1.0026, 0.9384, 0.8544, 0.7514,
    0.6424, 0.5419, 0.4479, 0.3608, 0.2835,
    0.2187, 0.1649, 0.1212, 0.0874, 0.0636,
    0.0468, 0.0329, 0.0227, 0.0158, 0.0114,
    0.0081, 0.0058, 0.0041, 0.0029, 0.0020,
    0.0014, 0.0010, 0.0007, 0.0005, 0.0003,
    0.0002, 0.0002, 0.0001, 0.0001, 0.0001,
    0.0000,
], dtype=np.float64)

# ȳ(λ) - CIE 1931 2° standard observer
CMF_Y_BAR = np.array([
    0.0000, 0.0001, 0.0001, 0.0002, 0.0004,
    0.0006, 0.0012, 0.0022, 0.0040, 0.0073,
    0.0116, 0.0168, 0.0230, 0.0298, 0.0380,
    0.0480, 0.0600, 0.0739, 0.0910, 0.1126,
    0.1390, 0.1693, 0.2080, 0.2586, 0.3230,
    0.4073, 0.5030, 0.6082, 0.7100, 0.7932,
    0.8620, 0.9149, 0.9540, 0.9803, 0.9950,
    1.0000, 0.9950, 0.9786, 0.9520, 0.9154,
    0.8700, 0.8163, 0.7570, 0.6949, 0.6310,
    0.5668, 0.5030, 0.4412, 0.3810, 0.3210,
    0.2650, 0.2170, 0.1750, 0.1382, 0.1070,
    0.0816, 0.0610, 0.0446, 0.0320, 0.0232,
    0.0170, 0.0119, 0.0082, 0.0057, 0.0041,
    0.0029, 0.0021, 0.0015, 0.0010, 0.0007,
    0.0005, 0.0004, 0.0002, 0.0002, 0.0001,
    0.0001, 0.0001, 0.0000, 0.0000, 0.0000,
    0.0000,
], dtype=np.float64)

# z̄(λ) - CIE 1931 2° standard observer
CMF_Z_BAR = np.array([
    0.0065, 0.0105, 0.0201, 0.0362, 0.0679,
    0.1102, 0.2074, 0.3713, 0.6456, 1.0391,
    1.3856, 1.6230, 1.7471, 1.7826, 1.7721,
    1.7441, 1.6692, 1.5281, 1.2876, 1.0419,
    0.8130, 0.6162, 0.4652, 0.3533, 0.2720,
    0.2123, 0.1582, 0.1117, 0.0782, 0.0573,
    0.0422, 0.0298, 0.0203, 0.0134, 0.0087,
    0.0057, 0.0039, 0.0027, 0.0021, 0.0018,
    0.0017, 0.0014, 0.0011, 0.0010, 0.0008,
    0.0006, 0.0003, 0.0002, 0.0002, 0.0001,
    0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
    0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
    0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
    0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
    0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
    0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
    0.0000,
], dtype=np.float64)


# =============================================================================
# CIE D Illuminant basis functions S0, S1, S2 (380-780nm, 5nm steps)
# =============================================================================

DAYLIGHT_S0 = np.array([
    63.40, 64.60, 65.80, 80.30, 94.80,
    99.80, 104.80, 105.35, 105.90, 101.35,
    96.80, 105.35, 113.90, 119.75, 125.60,
    125.55, 125.50, 123.40, 121.30, 121.30,
    121.30, 117.40, 113.50, 113.30, 113.10,
    111.95, 110.80, 108.65, 106.50, 107.65,
    108.80, 107.05, 105.30, 104.85, 104.40,
    102.20, 100.00, 98.00, 96.00, 95.55,
    95.10, 92.10, 89.10, 89.80, 90.50,
    90.40, 90.30, 89.35, 88.40, 86.20,
    84.00, 84.55, 85.10, 83.50, 81.90,
    82.25, 82.60, 83.75, 84.90, 83.10,
    81.30, 76.60, 71.90, 73.10, 74.30,
    75.35, 76.40, 69.85, 63.30, 67.50,
    71.70, 74.35, 77.00, 71.10, 65.20,
    56.45, 47.70, 58.15, 68.60, 66.80,
    65.00,
], dtype=np.float64)

DAYLIGHT_S1 = np.array([
    38.50, 36.75, 35.00, 39.20, 43.40,
    44.85, 46.30, 45.10, 43.90, 40.50,
    37.10, 36.90, 36.70, 36.30, 35.90,
    34.25, 32.60, 30.25, 27.90, 26.10,
    24.30, 22.20, 20.10, 18.15, 16.20,
    14.70, 13.20, 10.90, 8.60, 7.35,
    6.10, 5.15, 4.20, 3.05, 1.90,
    0.95, 0.00, -0.80, -1.60, -2.55,
    -3.50, -3.50, -3.50, -4.65, -5.80,
    -6.50, -7.20, -7.90, -8.60, -9.05,
    -9.50, -10.20, -10.90, -10.80, -10.70,
    -11.35, -12.00, -13.00, -14.00, -13.80,
    -13.60, -12.80, -12.00, -12.65, -13.30,
    -13.10, -12.90, -11.75, -10.60, -11.10,
    -11.60, -11.90, -12.20, -11.20, -10.20,
    -9.00, -7.80, -9.50, -11.20, -10.80,
    -10.40,
], dtype=np.float64)

DAYLIGHT_S2 = np.array([
    3.00, 2.10, 1.20, 0.05, -1.10,
    -0.80, -0.50, -0.60, -0.70, -0.95,
    -1.20, -1.90, -2.60, -2.75, -2.90,
    -2.85, -2.80, -2.70, -2.60, -2.60,
    -2.60, -2.20, -1.80, -1.65, -1.50,
    -1.40, -1.30, -1.25, -1.20, -1.10,
    -1.00, -0.75, -0.50, -0.40, -0.30,
    -0.15, 0.00, 0.10, 0.20, 0.35,
    0.50, 1.30, 2.10, 2.65, 3.20,
    3.65, 4.10, 4.40, 4.70, 4.90,
    5.10, 5.90, 6.70, 6.70, 6.70,
    6.45, 6.20, 5.95, 5.70, 5.10,
    4.50, 3.95, 3.40, 3.50, 3.60,
    3.65, 3.70, 3.60, 3.50, 3.40,
    3.30, 3.20, 3.10, 2.70, 2.30,
    1.80, 1.30, 1.55, 1.80, 1.65,
    1.50,
], dtype=np.float64)


# =============================================================================
# TCS01-TCS08 reflectance data (380-780nm, 5nm steps)
# CIE 13.3-1995 Test Color Samples
# =============================================================================

TCS_REFLECTANCE = np.array([
    # TCS01 - Light greyish red
    [0.219, 0.239, 0.252, 0.256, 0.256, 0.254, 0.252, 0.248, 0.244, 0.240,
     0.237, 0.232, 0.230, 0.228, 0.228, 0.228, 0.230, 0.232, 0.236, 0.242,
     0.250, 0.258, 0.268, 0.280, 0.292, 0.305, 0.318, 0.334, 0.352, 0.372,
     0.392, 0.412, 0.431, 0.448, 0.462, 0.473, 0.481, 0.488, 0.493, 0.497,
     0.500, 0.502, 0.504, 0.505, 0.506, 0.507, 0.508, 0.509, 0.510, 0.510,
     0.510, 0.510, 0.510, 0.510, 0.510, 0.510, 0.510, 0.510, 0.510, 0.510,
     0.510, 0.510, 0.510, 0.510, 0.510, 0.510, 0.510, 0.510, 0.510, 0.510,
     0.510, 0.510, 0.510, 0.510, 0.510, 0.510, 0.510, 0.510, 0.510, 0.510,
     0.510],
    # TCS02 - Dark greyish yellow
    [0.070, 0.079, 0.089, 0.101, 0.110, 0.112, 0.113, 0.112, 0.112, 0.112,
     0.113, 0.114, 0.116, 0.119, 0.124, 0.131, 0.140, 0.153, 0.170, 0.192,
     0.219, 0.250, 0.283, 0.314, 0.340, 0.361, 0.378, 0.390, 0.399, 0.405,
     0.410, 0.413, 0.415, 0.416, 0.417, 0.418, 0.419, 0.419, 0.419, 0.419,
     0.419, 0.419, 0.419, 0.418, 0.418, 0.417, 0.417, 0.416, 0.416, 0.415,
     0.415, 0.414, 0.414, 0.413, 0.413, 0.412, 0.412, 0.411, 0.411, 0.410,
     0.410, 0.409, 0.409, 0.408, 0.408, 0.408, 0.407, 0.407, 0.407, 0.406,
     0.406, 0.406, 0.405, 0.405, 0.405, 0.404, 0.404, 0.404, 0.403, 0.403,
     0.403],
    # TCS03 - Strong yellow green
    [0.065, 0.068, 0.072, 0.077, 0.083, 0.088, 0.091, 0.092, 0.092, 0.091,
     0.090, 0.090, 0.090, 0.092, 0.095, 0.101, 0.111, 0.125, 0.145, 0.172,
     0.206, 0.247, 0.290, 0.330, 0.362, 0.385, 0.399, 0.407, 0.410, 0.410,
     0.407, 0.401, 0.393, 0.384, 0.374, 0.364, 0.354, 0.346, 0.338, 0.332,
     0.326, 0.322, 0.318, 0.316, 0.314, 0.312, 0.312, 0.311, 0.312, 0.312,
     0.314, 0.316, 0.318, 0.320, 0.324, 0.328, 0.332, 0.337, 0.342, 0.348,
     0.354, 0.360, 0.366, 0.372, 0.378, 0.384, 0.390, 0.396, 0.402, 0.408,
     0.414, 0.420, 0.426, 0.432, 0.438, 0.444, 0.450, 0.456, 0.462, 0.468,
     0.474],
    # TCS04 - Moderate yellowish green
    [0.074, 0.084, 0.096, 0.110, 0.122, 0.128, 0.131, 0.131, 0.130, 0.130,
     0.131, 0.134, 0.140, 0.149, 0.162, 0.179, 0.201, 0.228, 0.260, 0.296,
     0.337, 0.378, 0.416, 0.448, 0.472, 0.489, 0.500, 0.506, 0.508, 0.507,
     0.504, 0.499, 0.492, 0.484, 0.474, 0.464, 0.453, 0.443, 0.433, 0.424,
     0.416, 0.408, 0.402, 0.396, 0.392, 0.388, 0.386, 0.384, 0.382, 0.382,
     0.382, 0.382, 0.383, 0.384, 0.386, 0.388, 0.390, 0.393, 0.396, 0.399,
     0.403, 0.407, 0.411, 0.415, 0.419, 0.423, 0.427, 0.431, 0.435, 0.439,
     0.443, 0.447, 0.451, 0.455, 0.459, 0.463, 0.467, 0.471, 0.475, 0.479,
     0.483],
    # TCS05 - Light bluish green
    [0.130, 0.153, 0.176, 0.199, 0.218, 0.228, 0.233, 0.234, 0.233, 0.231,
     0.229, 0.227, 0.226, 0.226, 0.228, 0.231, 0.236, 0.243, 0.252, 0.264,
     0.278, 0.294, 0.312, 0.330, 0.348, 0.364, 0.378, 0.388, 0.396, 0.400,
     0.402, 0.400, 0.396, 0.390, 0.382, 0.372, 0.362, 0.352, 0.342, 0.332,
     0.322, 0.314, 0.306, 0.300, 0.294, 0.290, 0.286, 0.284, 0.282, 0.280,
     0.280, 0.280, 0.280, 0.282, 0.284, 0.286, 0.290, 0.294, 0.298, 0.304,
     0.310, 0.316, 0.322, 0.330, 0.338, 0.346, 0.354, 0.362, 0.370, 0.378,
     0.386, 0.394, 0.402, 0.410, 0.418, 0.426, 0.434, 0.442, 0.450, 0.458,
     0.466],
    # TCS06 - Light blue
    [0.120, 0.148, 0.178, 0.210, 0.244, 0.270, 0.290, 0.302, 0.310, 0.314,
     0.316, 0.318, 0.320, 0.324, 0.330, 0.338, 0.348, 0.360, 0.374, 0.390,
     0.406, 0.420, 0.434, 0.444, 0.452, 0.456, 0.458, 0.456, 0.450, 0.442,
     0.430, 0.416, 0.400, 0.382, 0.364, 0.346, 0.328, 0.312, 0.298, 0.286,
     0.276, 0.268, 0.262, 0.256, 0.252, 0.248, 0.246, 0.244, 0.244, 0.244,
     0.244, 0.246, 0.248, 0.252, 0.256, 0.260, 0.264, 0.270, 0.276, 0.282,
     0.290, 0.298, 0.306, 0.314, 0.322, 0.330, 0.338, 0.346, 0.354, 0.362,
     0.370, 0.378, 0.386, 0.394, 0.402, 0.410, 0.418, 0.426, 0.434, 0.442,
     0.450],
    # TCS07 - Light violet
    [0.148, 0.168, 0.190, 0.214, 0.240, 0.262, 0.278, 0.286, 0.288, 0.286,
     0.280, 0.274, 0.266, 0.258, 0.250, 0.242, 0.234, 0.228, 0.224, 0.222,
     0.222, 0.224, 0.228, 0.234, 0.242, 0.250, 0.258, 0.264, 0.268, 0.268,
     0.264, 0.258, 0.248, 0.236, 0.222, 0.208, 0.194, 0.182, 0.172, 0.164,
     0.158, 0.156, 0.156, 0.160, 0.166, 0.174, 0.186, 0.202, 0.222, 0.246,
     0.274, 0.304, 0.336, 0.368, 0.398, 0.424, 0.446, 0.464, 0.478, 0.488,
     0.496, 0.502, 0.506, 0.508, 0.510, 0.510, 0.510, 0.510, 0.510, 0.510,
     0.510, 0.510, 0.510, 0.510, 0.510, 0.510, 0.510, 0.510, 0.510, 0.510,
     0.510],
    # TCS08 - Light reddish purple
    [0.168, 0.186, 0.206, 0.228, 0.250, 0.268, 0.280, 0.286, 0.286, 0.282,
     0.274, 0.266, 0.258, 0.250, 0.244, 0.238, 0.234, 0.230, 0.226, 0.224,
     0.224, 0.224, 0.224, 0.226, 0.230, 0.234, 0.238, 0.242, 0.244, 0.244,
     0.242, 0.238, 0.232, 0.224, 0.216, 0.208, 0.200, 0.194, 0.190, 0.188,
     0.190, 0.196, 0.206, 0.222, 0.244, 0.272, 0.306, 0.346, 0.390, 0.434,
     0.476, 0.514, 0.546, 0.572, 0.592, 0.606, 0.616, 0.624, 0.628, 0.632,
     0.634, 0.636, 0.636, 0.636, 0.636, 0.636, 0.636, 0.636, 0.636, 0.636,
     0.636, 0.636, 0.636, 0.636, 0.636, 0.636, 0.636, 0.636, 0.636, 0.636,
     0.636],
], dtype=np.float64)


# =============================================================================
# Radiation constants for Planckian radiator
# =============================================================================

PLANCK_C1 = 3.741771e-16   # 2πhc² (W·m²)
PLANCK_C2 = 1.4388e-2      # hc/k (m·K)


# =============================================================================
# Core calculation functions
# =============================================================================

def _compute_tristimulus_values(wavelength, intensity):
    """Compute CIE XYZ tristimulus values from a spectrum.

    Args:
        wavelength: numpy array of wavelengths in nm.
        intensity: numpy array of spectral intensity.

    Returns:
        Tuple (X, Y, Z) as floats.
    """
    interpolated_intensity = np.interp(CMF_WAVELENGTH, wavelength, intensity,
                                       left=0.0, right=0.0)
    x_integrand = interpolated_intensity * CMF_X_BAR
    y_integrand = interpolated_intensity * CMF_Y_BAR
    z_integrand = interpolated_intensity * CMF_Z_BAR

    tristimulus_x = float(np.trapezoid(x_integrand, CMF_WAVELENGTH))
    tristimulus_y = float(np.trapezoid(y_integrand, CMF_WAVELENGTH))
    tristimulus_z = float(np.trapezoid(z_integrand, CMF_WAVELENGTH))

    return tristimulus_x, tristimulus_y, tristimulus_z


def _compute_chromaticity_1931(tristimulus_x, tristimulus_y, tristimulus_z):
    """Compute CIE 1931 (x, y) chromaticity coordinates."""
    total = tristimulus_x + tristimulus_y + tristimulus_z
    if total == 0:
        return 0.0, 0.0
    return tristimulus_x / total, tristimulus_y / total


def _compute_chromaticity_1960(tristimulus_x, tristimulus_y, tristimulus_z):
    """Compute CIE 1960 (u, v) chromaticity coordinates."""
    denominator = tristimulus_x + 15.0 * tristimulus_y + 3.0 * tristimulus_z
    if denominator == 0:
        return 0.0, 0.0
    u = 4.0 * tristimulus_x / denominator
    v = 6.0 * tristimulus_y / denominator
    return u, v


def _compute_chromaticity_1976(tristimulus_x, tristimulus_y, tristimulus_z):
    """Compute CIE 1976 (u', v') chromaticity coordinates."""
    denominator = tristimulus_x + 15.0 * tristimulus_y + 3.0 * tristimulus_z
    if denominator == 0:
        return 0.0, 0.0
    u_prime = 4.0 * tristimulus_x / denominator
    v_prime = 9.0 * tristimulus_y / denominator
    return u_prime, v_prime


def _compute_cct_mccamy(x, y):
    """Compute correlated color temperature using McCamy's approximation.

    Args:
        x: CIE 1931 x chromaticity coordinate.
        y: CIE 1931 y chromaticity coordinate.

    Returns:
        CCT in Kelvin as float.
    """
    denominator = 0.1858 - y
    if abs(denominator) < 1e-10:
        return 6500.0  # fallback to neutral white
    n = (x - 0.3320) / denominator
    cct = 449.0 * n**3 + 3525.0 * n**2 + 6823.3 * n + 5520.33
    return cct


def _planckian_spectrum(wavelength_nm, temperature):
    """Compute Planckian (blackbody) spectral radiance.

    Args:
        wavelength_nm: numpy array of wavelengths in nm.
        temperature: temperature in Kelvin.

    Returns:
        Spectral radiance array (arbitrary relative units).
    """
    wavelength_m = wavelength_nm * 1e-9
    radiance = PLANCK_C1 / (wavelength_m**5 * (np.exp(PLANCK_C2 / (wavelength_m * temperature)) - 1.0))
    return radiance


def _daylight_illuminant_spectrum(wavelength_nm, temperature):
    """Compute CIE D illuminant spectrum for a given CCT.

    Args:
        wavelength_nm: numpy array of wavelengths in nm (should be CMF_WAVELENGTH).
        temperature: correlated color temperature in Kelvin.

    Returns:
        Spectral power distribution array.
    """
    # Compute chromaticity x_d from CCT
    inverse_temperature = 1e3 / temperature
    if 4000 <= temperature <= 7000:
        x_d = (-4.6070e9 / temperature**3 + 2.9678e6 / temperature**2
                + 0.09911e3 / temperature + 0.244063)
    elif 7000 < temperature <= 25000:
        x_d = (-2.0064e9 / temperature**3 + 1.9018e6 / temperature**2
                + 0.24748e3 / temperature + 0.237040)
    else:
        # Fallback for out-of-range temperatures
        x_d = (-4.6070e9 / temperature**3 + 2.9678e6 / temperature**2
                + 0.09911e3 / temperature + 0.244063)

    y_d = -3.000 * x_d**2 + 2.870 * x_d - 0.275

    m1 = (-1.3515 - 1.7703 * x_d + 5.9114 * y_d) / (0.0241 + 0.2562 * x_d - 0.7341 * y_d)
    m2 = (0.0300 - 31.4424 * x_d + 30.0717 * y_d) / (0.0241 + 0.2562 * x_d - 0.7341 * y_d)

    # Interpolate S0, S1, S2 to requested wavelengths
    interpolated_s0 = np.interp(wavelength_nm, CMF_WAVELENGTH, DAYLIGHT_S0)
    interpolated_s1 = np.interp(wavelength_nm, CMF_WAVELENGTH, DAYLIGHT_S1)
    interpolated_s2 = np.interp(wavelength_nm, CMF_WAVELENGTH, DAYLIGHT_S2)

    spectrum = interpolated_s0 + m1 * interpolated_s1 + m2 * interpolated_s2
    return spectrum


def _von_kries_transform(tristimulus_x, tristimulus_y, tristimulus_z,
                          reference_x, reference_y, reference_z):
    """Apply Von Kries chromatic adaptation transform.

    Returns adapted (u, v) in CIE 1960 UCS from test illuminant to reference.
    This implements the CIE 1960 UCS-based chromatic adaptation used in CRI.

    Args:
        tristimulus_x, tristimulus_y, tristimulus_z: test tristimulus values.
        reference_x, reference_y, reference_z: reference tristimulus values.

    Returns:
        Adapted (u, v) coordinates in CIE 1960 UCS.
    """
    # Compute (u, v) for test and reference
    test_denominator = tristimulus_x + 15.0 * tristimulus_y + 3.0 * tristimulus_z
    test_u = 4.0 * tristimulus_x / test_denominator if test_denominator != 0 else 0.0
    test_v = 6.0 * tristimulus_y / test_denominator if test_denominator != 0 else 0.0

    ref_denominator = reference_x + 15.0 * reference_y + 3.0 * reference_z
    ref_u = 4.0 * reference_x / ref_denominator if ref_denominator != 0 else 0.0
    ref_v = 6.0 * reference_y / ref_denominator if ref_denominator != 0 else 0.0

    # Von Kries coefficients (c, d notation from CIE 13.3)
    test_c = (4.0 - test_u - 10.0 * test_v) / test_v if test_v != 0 else 0.0
    test_d = (1.708 * test_v + 0.404 - 1.481 * test_u) / test_v if test_v != 0 else 0.0

    ref_c = (4.0 - ref_u - 10.0 * ref_v) / ref_v if ref_v != 0 else 0.0
    ref_d = (1.708 * ref_v + 0.404 - 1.481 * ref_u) / ref_v if ref_v != 0 else 0.0

    return test_u, test_v, test_c, test_d, ref_c, ref_d


def _compute_cri(wavelength, intensity, cct):
    """Compute Color Rendering Index (Ra) using CIE 13.3-1995 method.

    Args:
        wavelength: numpy array of wavelengths in nm.
        intensity: numpy array of spectral intensity.
        cct: correlated color temperature in Kelvin.

    Returns:
        CRI Ra value as float, or None if calculation fails.
    """
    try:
        if cct < 1000 or cct > 25000:
            return None

        # Generate reference illuminant spectrum on the CMF wavelength grid
        if cct < 5000:
            reference_spectrum = _planckian_spectrum(CMF_WAVELENGTH, cct)
        else:
            reference_spectrum = _daylight_illuminant_spectrum(CMF_WAVELENGTH, cct)

        # Compute tristimulus values for reference illuminant
        reference_x = float(np.trapezoid(reference_spectrum * CMF_X_BAR, CMF_WAVELENGTH))
        reference_y = float(np.trapezoid(reference_spectrum * CMF_Y_BAR, CMF_WAVELENGTH))
        reference_z = float(np.trapezoid(reference_spectrum * CMF_Z_BAR, CMF_WAVELENGTH))

        # Compute (u, v) for reference
        ref_denominator = reference_x + 15.0 * reference_y + 3.0 * reference_z
        if ref_denominator == 0:
            return None
        reference_u = 4.0 * reference_x / ref_denominator
        reference_v = 6.0 * reference_y / ref_denominator

        # Interpolate test spectrum to CMF wavelength grid
        test_spectrum = np.interp(CMF_WAVELENGTH, wavelength, intensity,
                                  left=0.0, right=0.0)

        # Compute (u, v) for test illuminant
        test_x = float(np.trapezoid(test_spectrum * CMF_X_BAR, CMF_WAVELENGTH))
        test_y = float(np.trapezoid(test_spectrum * CMF_Y_BAR, CMF_WAVELENGTH))
        test_z = float(np.trapezoid(test_spectrum * CMF_Z_BAR, CMF_WAVELENGTH))

        test_denominator = test_x + 15.0 * test_y + 3.0 * test_z
        if test_denominator == 0:
            return None
        test_u = 4.0 * test_x / test_denominator
        test_v = 6.0 * test_y / test_denominator

        # Von Kries chromatic adaptation coefficients for test illuminant
        test_c = (4.0 - test_u - 10.0 * test_v) / test_v if test_v != 0 else 0.0
        test_d = (1.708 * test_v + 0.404 - 1.481 * test_u) / test_v if test_v != 0 else 0.0

        # Von Kries chromatic adaptation coefficients for reference illuminant
        ref_c = (4.0 - reference_u - 10.0 * reference_v) / reference_v if reference_v != 0 else 0.0
        ref_d = (1.708 * reference_v + 0.404 - 1.481 * reference_u) / reference_v if reference_v != 0 else 0.0

        special_cri_values = []

        for sample_index in range(8):
            reflectance = TCS_REFLECTANCE[sample_index]

            # Tristimulus values for TCS under test illuminant
            tcs_test_x = float(np.trapezoid(test_spectrum * reflectance * CMF_X_BAR, CMF_WAVELENGTH))
            tcs_test_y = float(np.trapezoid(test_spectrum * reflectance * CMF_Y_BAR, CMF_WAVELENGTH))
            tcs_test_z = float(np.trapezoid(test_spectrum * reflectance * CMF_Z_BAR, CMF_WAVELENGTH))

            # Normalize by test illuminant Y
            if test_y > 0:
                normalization_factor = 100.0 / test_y
                tcs_test_x *= normalization_factor
                tcs_test_y *= normalization_factor
                tcs_test_z *= normalization_factor

            # CIE 1960 (u, v) for TCS under test illuminant
            tcs_test_denominator = tcs_test_x + 15.0 * tcs_test_y + 3.0 * tcs_test_z
            if tcs_test_denominator == 0:
                return None
            tcs_test_u = 4.0 * tcs_test_x / tcs_test_denominator
            tcs_test_v = 6.0 * tcs_test_y / tcs_test_denominator

            # Apply Von Kries chromatic adaptation to TCS under test illuminant
            tcs_test_c = (4.0 - tcs_test_u - 10.0 * tcs_test_v) / tcs_test_v if tcs_test_v != 0 else 0.0
            tcs_test_d = (1.708 * tcs_test_v + 0.404 - 1.481 * tcs_test_u) / tcs_test_v if tcs_test_v != 0 else 0.0

            # Adapted u, v
            adapted_u_numerator = (10.872 + 0.404 * (ref_c / test_c) * tcs_test_c
                                   - 4.0 * (ref_d / test_d) * tcs_test_d)
            adapted_v_denominator = (16.518 + 1.481 * (ref_c / test_c) * tcs_test_c
                                     - (ref_d / test_d) * tcs_test_d)
            if adapted_v_denominator == 0:
                return None
            adapted_u = adapted_u_numerator / adapted_v_denominator
            adapted_v = 5.520 / adapted_v_denominator

            # Convert adapted (u, v) to adapted (x, y) via CIE 1960
            # From u, v to x, y: x = 3u/(2u - 8v + 4), y = 2v/(2u - 8v + 4)
            xy_denominator = 2.0 * adapted_u - 8.0 * adapted_v + 4.0
            if xy_denominator == 0:
                return None
            adapted_x = 3.0 * adapted_u / xy_denominator
            adapted_y = 2.0 * adapted_v / xy_denominator

            # Convert to adapted XYZ (with Y = tcs_test_y after normalization)
            if adapted_y == 0:
                return None
            adapted_tristimulus_x = (adapted_x / adapted_y) * tcs_test_y
            adapted_tristimulus_y = tcs_test_y
            adapted_tristimulus_z = ((1.0 - adapted_x - adapted_y) / adapted_y) * tcs_test_y

            # Tristimulus values for TCS under reference illuminant
            tcs_ref_x = float(np.trapezoid(reference_spectrum * reflectance * CMF_X_BAR, CMF_WAVELENGTH))
            tcs_ref_y = float(np.trapezoid(reference_spectrum * reflectance * CMF_Y_BAR, CMF_WAVELENGTH))
            tcs_ref_z = float(np.trapezoid(reference_spectrum * reflectance * CMF_Z_BAR, CMF_WAVELENGTH))

            # Normalize by reference illuminant Y
            if reference_y > 0:
                ref_normalization_factor = 100.0 / reference_y
                tcs_ref_x *= ref_normalization_factor
                tcs_ref_y *= ref_normalization_factor
                tcs_ref_z *= ref_normalization_factor

            # Convert both to CIE 1964 W*U*V* uniform color space
            # W* = 25 * Y^(1/3) - 17
            # U* = 13 * W* * (u - u_ref)
            # V* = 13 * W* * (v - v_ref)

            # For adapted test sample
            adapted_test_w_star = 25.0 * (tcs_test_y ** (1.0 / 3.0)) - 17.0
            # u, v for adapted test
            adapted_test_denom = adapted_tristimulus_x + 15.0 * adapted_tristimulus_y + 3.0 * adapted_tristimulus_z
            if adapted_test_denom == 0:
                return None
            adapted_test_u_final = 4.0 * adapted_tristimulus_x / adapted_test_denom
            adapted_test_v_final = 6.0 * adapted_tristimulus_y / adapted_test_denom

            adapted_test_u_star = 13.0 * adapted_test_w_star * (adapted_test_u_final - reference_u)
            adapted_test_v_star = 13.0 * adapted_test_w_star * (adapted_test_v_final - reference_v)

            # For reference sample
            ref_w_star = 25.0 * (tcs_ref_y ** (1.0 / 3.0)) - 17.0
            tcs_ref_denom = tcs_ref_x + 15.0 * tcs_ref_y + 3.0 * tcs_ref_z
            if tcs_ref_denom == 0:
                return None
            tcs_ref_u = 4.0 * tcs_ref_x / tcs_ref_denom
            tcs_ref_v = 6.0 * tcs_ref_y / tcs_ref_denom

            ref_u_star = 13.0 * ref_w_star * (tcs_ref_u - reference_u)
            ref_v_star = 13.0 * ref_w_star * (tcs_ref_v - reference_v)

            # Color difference in W*U*V* space
            delta_e = np.sqrt(
                (ref_w_star - adapted_test_w_star) ** 2
                + (ref_u_star - adapted_test_u_star) ** 2
                + (ref_v_star - adapted_test_v_star) ** 2
            )

            # Special CRI
            special_cri = 100.0 - 4.6 * delta_e
            special_cri_values.append(special_cri)

        # General CRI (Ra) = average of R1 through R8
        general_cri = float(np.mean(special_cri_values))
        return general_cri

    except (ZeroDivisionError, ValueError, RuntimeWarning):
        return None


# =============================================================================
# Public API
# =============================================================================

def calculate_color_metrics(wavelength, intensity):
    """Calculate color science metrics from a spectrum.

    Args:
        wavelength: numpy array of wavelengths in nm.
        intensity: numpy array of spectral intensity (arbitrary units).

    Returns:
        dict with keys:
            cie_1931_x, cie_1931_y: CIE 1931 chromaticity
            cie_1960_u, cie_1960_v: CIE 1960 UCS
            cie_1976_u_prime, cie_1976_v_prime: CIE 1976 UCS
            correlated_color_temperature: CCT in Kelvin
            color_rendering_index: CRI Ra (or None if can't calculate)
            tristimulus_X, tristimulus_Y, tristimulus_Z: XYZ values
    """
    wavelength = np.asarray(wavelength, dtype=np.float64)
    intensity = np.asarray(intensity, dtype=np.float64)

    tristimulus_x, tristimulus_y, tristimulus_z = _compute_tristimulus_values(
        wavelength, intensity
    )

    chromaticity_x, chromaticity_y = _compute_chromaticity_1931(
        tristimulus_x, tristimulus_y, tristimulus_z
    )
    chromaticity_u, chromaticity_v = _compute_chromaticity_1960(
        tristimulus_x, tristimulus_y, tristimulus_z
    )
    chromaticity_u_prime, chromaticity_v_prime = _compute_chromaticity_1976(
        tristimulus_x, tristimulus_y, tristimulus_z
    )

    correlated_color_temperature = _compute_cct_mccamy(chromaticity_x, chromaticity_y)

    color_rendering_index = _compute_cri(
        wavelength, intensity, correlated_color_temperature
    )

    return {
        'cie_1931_x': float(chromaticity_x),
        'cie_1931_y': float(chromaticity_y),
        'cie_1960_u': float(chromaticity_u),
        'cie_1960_v': float(chromaticity_v),
        'cie_1976_u_prime': float(chromaticity_u_prime),
        'cie_1976_v_prime': float(chromaticity_v_prime),
        'correlated_color_temperature': float(correlated_color_temperature),
        'color_rendering_index': float(color_rendering_index) if color_rendering_index is not None else None,
        'tristimulus_X': float(tristimulus_x),
        'tristimulus_Y': float(tristimulus_y),
        'tristimulus_Z': float(tristimulus_z),
    }


def get_cie_1931_spectral_locus():
    """Return (x_locus, y_locus) arrays for the spectral locus boundary.

    The spectral locus is computed from the CIE 1931 color matching functions.
    Filters to wavelengths 390-700nm where CMF values are reliable.

    Returns:
        Tuple of (x_locus, y_locus) numpy arrays.
    """
    # Use only wavelengths where CMF response is significant (390-700nm)
    mask = (CMF_WAVELENGTH >= 390) & (CMF_WAVELENGTH <= 700)
    cmf_x = CMF_X_BAR[mask]
    cmf_y = CMF_Y_BAR[mask]
    cmf_z = CMF_Z_BAR[mask]
    total = cmf_x + cmf_y + cmf_z
    total = np.where(total > 0, total, 1.0)
    x_locus = cmf_x / total
    y_locus = cmf_y / total
    return x_locus, y_locus


def get_planckian_locus(temperature_min=1000, temperature_max=25000, num_points=100):
    """Return (x_locus, y_locus, temperatures) for the Planckian locus.

    Args:
        temperature_min: minimum temperature in Kelvin.
        temperature_max: maximum temperature in Kelvin.
        num_points: number of points along the locus.

    Returns:
        Tuple of (x_locus, y_locus, temperatures) numpy arrays.
    """
    temperatures = np.linspace(temperature_min, temperature_max, num_points)
    x_values = np.empty(num_points)
    y_values = np.empty(num_points)

    for index, temperature in enumerate(temperatures):
        planckian_radiance = _planckian_spectrum(CMF_WAVELENGTH, temperature)

        tristimulus_x = np.trapezoid(planckian_radiance * CMF_X_BAR, CMF_WAVELENGTH)
        tristimulus_y = np.trapezoid(planckian_radiance * CMF_Y_BAR, CMF_WAVELENGTH)
        tristimulus_z = np.trapezoid(planckian_radiance * CMF_Z_BAR, CMF_WAVELENGTH)

        total = tristimulus_x + tristimulus_y + tristimulus_z
        x_values[index] = tristimulus_x / total if total > 0 else 0.0
        y_values[index] = tristimulus_y / total if total > 0 else 0.0

    return x_values, y_values, temperatures


def get_cie_1976_spectral_locus():
    """Return (u_prime_locus, v_prime_locus) arrays for CIE 1976.

    Filters to wavelengths 390-700nm where CMF values are reliable.

    Returns:
        Tuple of (u_prime_locus, v_prime_locus) numpy arrays.
    """
    mask = (CMF_WAVELENGTH >= 390) & (CMF_WAVELENGTH <= 700)
    cmf_x = CMF_X_BAR[mask]
    cmf_y = CMF_Y_BAR[mask]
    cmf_z = CMF_Z_BAR[mask]

    denominator = cmf_x + 15.0 * cmf_y + 3.0 * cmf_z
    denominator = np.where(denominator > 0, denominator, 1.0)

    u_prime_locus = 4.0 * cmf_x / denominator
    v_prime_locus = 9.0 * cmf_y / denominator

    return u_prime_locus, v_prime_locus


def generate_chromaticity_image(color_space='cie1931', resolution=256):
    """Generate a chromaticity diagram background image as base64 PNG.

    Args:
        color_space: 'cie1931', 'cie1960', or 'cie1976'
        resolution: image resolution (pixels per side)

    Returns:
        dict with 'image_base64' (base64 PNG string),
        'x_range' [min, max], 'y_range' [min, max]
    """
    import io
    import base64

    if color_space == 'cie1931':
        x_range = [0.0, 0.8]
        y_range = [0.0, 0.9]
    elif color_space == 'cie1960':
        x_range = [0.0, 0.65]
        y_range = [0.0, 0.45]
    elif color_space == 'cie1976':
        x_range = [0.0, 0.65]
        y_range = [0.0, 0.65]
    else:
        x_range = [0.0, 0.8]
        y_range = [0.0, 0.9]

    width = resolution
    height = resolution

    # Build the spectral locus polygon for point-in-gamut test
    if color_space == 'cie1931':
        locus_x, locus_y = get_cie_1931_spectral_locus()
    elif color_space == 'cie1976':
        locus_x, locus_y = get_cie_1976_spectral_locus()
    else:
        lx, ly = get_cie_1931_spectral_locus()
        denom = -2.0 * lx + 12.0 * ly + 3.0
        denom = np.where(np.abs(denom) > 1e-10, denom, 1.0)
        locus_x = 4.0 * lx / denom
        locus_y = 6.0 * ly / denom

    # Close the polygon (line of purples)
    polygon_x = np.append(locus_x, locus_x[0])
    polygon_y = np.append(locus_y, locus_y[0])

    # Create coordinate grids (vectorized)
    col_indices = np.arange(width)
    row_indices = np.arange(height)
    grid_coord_x = x_range[0] + (col_indices / max(width - 1, 1)) * (x_range[1] - x_range[0])
    grid_coord_y = y_range[1] - (row_indices / max(height - 1, 1)) * (y_range[1] - y_range[0])
    mesh_x, mesh_y = np.meshgrid(grid_coord_x, grid_coord_y)

    # Vectorized point-in-polygon (ray casting)
    inside_mask = np.zeros((height, width), dtype=bool)
    n_vertices = len(polygon_x)
    for k in range(n_vertices - 1):
        x1, y1 = polygon_x[k], polygon_y[k]
        x2, y2 = polygon_x[k + 1], polygon_y[k + 1]
        cond = (y1 > mesh_y) != (y2 > mesh_y)
        if not np.any(cond):
            continue
        dy = y2 - y1
        if abs(dy) < 1e-15:
            continue
        x_intersect = (x2 - x1) * (mesh_y - y1) / dy + x1
        inside_mask ^= (cond & (mesh_x < x_intersect))

    # Convert coordinates to CIE 1931 xy
    if color_space == 'cie1931':
        cx = mesh_x
        cy = mesh_y
    elif color_space == 'cie1960':
        denom_inv = 2.0 * mesh_x - 8.0 * mesh_y + 4.0
        valid = np.abs(denom_inv) > 1e-10
        denom_safe = np.where(valid, denom_inv, 1.0)
        cx = np.where(valid, 3.0 * mesh_x / denom_safe, 0.0)
        cy = np.where(valid, 2.0 * mesh_y / denom_safe, 0.0)
        inside_mask &= valid
    else:
        denom_inv = 6.0 * mesh_x - 16.0 * mesh_y + 12.0
        valid = np.abs(denom_inv) > 1e-10
        denom_safe = np.where(valid, denom_inv, 1.0)
        cx = np.where(valid, 9.0 * mesh_x / denom_safe, 0.0)
        cy = np.where(valid, 4.0 * mesh_y / denom_safe, 0.0)
        inside_mask &= valid

    inside_mask &= (cy > 1e-10)

    # xy to XYZ (Y=1)
    cy_safe = np.where(cy > 1e-10, cy, 1.0)
    cz = 1.0 - cx - cy
    X_vals = cx / cy_safe
    Z_vals = cz / cy_safe

    # XYZ to linear sRGB (vectorized)
    r_linear = 3.2406 * X_vals - 1.5372 + (-0.4986) * Z_vals
    g_linear = -0.9689 * X_vals + 1.8758 + 0.0415 * Z_vals
    b_linear = 0.0557 * X_vals - 0.2040 + 1.0570 * Z_vals

    # Normalize per pixel so max channel = 1
    rgb_stack = np.stack([r_linear, g_linear, b_linear], axis=-1)
    max_channel = np.max(rgb_stack, axis=-1, keepdims=True)
    max_channel = np.where(max_channel > 1e-10, max_channel, 1.0)
    rgb_stack = rgb_stack / max_channel
    rgb_stack = np.clip(rgb_stack, 0.0, 1.0)

    # sRGB gamma correction
    rgb_gamma = np.where(
        rgb_stack <= 0.0031308,
        12.92 * rgb_stack,
        1.055 * np.power(np.clip(rgb_stack, 1e-10, 1.0), 1.0 / 2.4) - 0.055
    )
    rgb_gamma = np.clip(rgb_gamma, 0.0, 1.0)

    # Build RGBA image
    image = np.zeros((height, width, 4), dtype=np.uint8)
    image[..., 0] = (rgb_gamma[..., 0] * 255).astype(np.uint8)
    image[..., 1] = (rgb_gamma[..., 1] * 255).astype(np.uint8)
    image[..., 2] = (rgb_gamma[..., 2] * 255).astype(np.uint8)
    image[..., 3] = np.where(inside_mask, 255, 0).astype(np.uint8)

    # Encode as PNG
    try:
        from PIL import Image
        img = Image.fromarray(image, 'RGBA')
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        image_base64 = base64.b64encode(buf.getvalue()).decode('ascii')
    except ImportError:
        # Fallback: use minimal PNG encoder
        import struct
        import zlib

        def _write_png(pixels, w, h):
            def _chunk(chunk_type, data):
                c = chunk_type + data
                return struct.pack('>I', len(data)) + c + struct.pack('>I', zlib.crc32(c) & 0xffffffff)

            raw_data = b''
            for y_row in range(h):
                raw_data += b'\x00'  # filter none
                for x_col in range(w):
                    raw_data += bytes(pixels[y_row, x_col])

            header = b'\x89PNG\r\n\x1a\n'
            ihdr = _chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 6, 0, 0, 0))
            idat = _chunk(b'IDAT', zlib.compress(raw_data))
            iend = _chunk(b'IEND', b'')
            return header + ihdr + idat + iend

        png_bytes = _write_png(image, width, height)
        image_base64 = base64.b64encode(png_bytes).decode('ascii')

    return {
        'image_base64': image_base64,
        'x_range': x_range,
        'y_range': y_range,
    }
