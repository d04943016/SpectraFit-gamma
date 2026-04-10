# SpectraFit-&gamma;

**Exciton Ratio Extractor**

A web-based tool for decomposing white OLED electroluminescence (EL) spectra into individual emitter contributions, extracting exciton partition ratios (&gamma;) with optical microcavity effects taken into account.

![Main Page](docs/screenshots/01_main_page.png)

---

## Purpose

In white OLEDs with multiple emitters in a single emitting layer, understanding the contribution of each emitter to the total emission is critical for device optimization. However, directly decomposing the EL spectrum using intrinsic (PL) spectra is **incorrect** because the device's optical microcavity modifies both the spectral shape and intensity of each emitter's emission.

**SpectraFit-&gamma;** solves this by fitting experimental EL spectra using **cavity-modified spectra** &mdash; the emission spectra of each emitter pre-computed within the actual device optical structure.

---

## Method

### Spectral Fitting (Eq. 1)

The white EL spectrum is modeled as a weighted sum of cavity-modified emitter spectra:

$$Sp_{Cal,White}(\lambda) = A \cdot Sp_{Cal,1}(\lambda) + B \cdot Sp_{Cal,2}(\lambda) + \cdots$$

where:
- $Sp_{Cal,i}(\lambda)$ is the cavity-modified spectrum of emitter $i$ (computed via dipole-based electromagnetic simulation)
- $A, B, \ldots$ are fitting coefficients representing emission contributions

### MSE Minimization (Eq. 2-8)

Coefficients are determined by minimizing the mean square error (MSE):

$$MSE = \sum_i \left[ Sp_{Exp,White}(\lambda_i) - Sp_{Cal,White}(\lambda_i) \right]^2$$

This yields a linear system $\mathbf{M} \cdot \mathbf{c} = \mathbf{b}$ where:

$$M_{ij} = \sum_k Sp_{Cal,i}(\lambda_k) \cdot Sp_{Cal,j}(\lambda_k)$$

$$b_i = \sum_k Sp_{Exp,White}(\lambda_k) \cdot Sp_{Cal,i}(\lambda_k)$$

Solved analytically via matrix inversion.

### Exciton Partition Ratio (Eq. 9)

$$\gamma_i = \frac{c_i}{\sum_j c_j}$$

where $\gamma_i$ represents the fraction of total excitons that form on emitter $i$ during electroluminescence.

### Color Science

For each EL spectrum, the tool also calculates:
- **CIE 1931** (x, y) chromaticity coordinates
- **CIE 1960** (u, v) uniform chromaticity scale
- **CIE 1976** (u', v') uniform chromaticity scale
- **CCT** &mdash; Correlated Color Temperature (McCamy's approximation)
- **CRI** &mdash; Color Rendering Index Ra (CIE 13.3-1995 method)

---

## Features

| Feature | Description |
|---------|-------------|
| **Multi-emitter fitting** | Support for 2&ndash;6 emitters |
| **Batch fitting** | Fit multiple EL spectra (e.g., different bias voltages) in one session |
| **File formats** | .txt, .csv, .xlsx |
| **Interactive charts** | Overview (all spectra), Detail (single spectrum decomposition + residual), Chromaticity diagram |
| **Chromaticity diagram** | CIE 1931/1960/1976 with color gamut background, Planckian locus |
| **Color metrics** | CIE coordinates, CCT, CRI for each spectrum |
| **Figure controls** | Line width, marker size/symbol, fonts, axis ranges, per-trace color/visibility |
| **Export** | Download results as CSV, export charts as PNG/SVG |
| **Dark/Light theme** | Toggle between themes |
| **Example data** | Built-in example dataset for immediate testing |

---

## Screenshots

### Overview Tab
All EL spectra overlaid with experimental (solid + markers) and fitted (dashed) curves.

![Overview](docs/screenshots/02_overview.png)

### Detail Tab
Single spectrum decomposition showing each emitter's contribution, with residual subplot.

![Detail](docs/screenshots/03_detail.png)

### Results Tab
Fitting parameters (&gamma;, coefficients, MSE, R&sup2;) and color science metrics (CIE coordinates, CCT, CRI).

![Results](docs/screenshots/04_results.png)

### Chromaticity Tab
Interactive chromaticity diagram with color gamut background, switchable between CIE 1931/1960/1976.

![Chromaticity](docs/screenshots/05_chromaticity.png)

---

## Installation

### Requirements
- Python 3.8+
- pip

### Steps

```bash
# Clone or download the project
cd SpectraFit-gamma

# Install dependencies
pip install -r requirements.txt
```

### Dependencies
| Package | Purpose |
|---------|---------|
| Flask | Web server |
| NumPy | Numerical computation |
| openpyxl | Excel file parsing |
| Pillow | Chromaticity diagram image generation |

---

## Usage

### Quick Start (Double-Click)

| Platform | File | Action |
|----------|------|--------|
| **macOS** | `launch.command` | Double-click |
| **Windows** | `launch.bat` | Double-click |
| **Linux** | `launch.sh` | `chmod +x launch.sh && ./launch.sh` |

The launcher will:
1. Install dependencies (if needed)
2. Start the server on `http://localhost:5002`
3. Open your browser automatically
4. Auto-shutdown when you close the browser tab

### Manual Start

```bash
cd SpectraFit-gamma
python app.py
# Open http://localhost:5002 in your browser
```

### Workflow

1. **Set up emitters** &mdash; Specify the number of emitters (2&ndash;6) and upload a cavity-modified spectrum for each
2. **Upload EL spectra** &mdash; Upload one or more experimental white OLED EL spectra
3. **Fit** &mdash; Click "Fit" to decompose all EL spectra
4. **Analyze** &mdash; Review results across four tabs:
   - **Overview**: All spectra with fits overlaid
   - **Detail**: Per-spectrum decomposition with residual
   - **Results**: Numerical results table + color science metrics
   - **Chromaticity**: Color coordinate diagram
5. **Export** &mdash; Download CSV or export charts as PNG/SVG

### Input File Format

Two-column text files (wavelength in nm, intensity in a.u.):

```
380.0 0.00012940
381.0 0.00014127
382.0 0.00015409
...
```

Supported delimiters: space, tab, comma. Header lines (non-numeric) are automatically skipped. Excel (.xlsx) files use the first two columns.

**Cavity-modified spectra** are area-normalized automatically upon upload.

### Example Data

Click **"Load Example"** to load a built-in dataset simulating a white OLED with:
- Blue TADF emitter (peak ~480 nm)
- Orange-red phosphorescent emitter (peak ~610 nm)
- 5 EL spectra at different bias voltages (6V&ndash;10V)

Expected result: &gamma;<sub>blue</sub> &asymp; 0.55 &pm; 0.01, R&sup2; > 0.998

---

## Reference

C.-W. Huang, T.-A. Lin, W.-K. Lee, C.-H. Lu, T. Chatterjee, C.-H. Chou, K.-T. Wong, and C.-C. Wu, "Analyses of emission efficiencies of white organic light-emitting diodes having multiple emitters in single emitting layer," *Organic Electronics*, **104**, 106474 (2022).

---

## Author

**Wei-Kai Lee** &mdash; CCWu Lab, National Taiwan University

---

## License

For academic and research use.
