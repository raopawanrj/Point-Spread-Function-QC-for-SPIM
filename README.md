# PSF QC Pipeline

**Automated Point Spread Function quality control for multi-channel light-sheet fluorescence microscopy**

A two-stage Python pipeline that (1) segments sub-diffraction fluorescent beads from multi-channel OME-TIFF z-stacks and measures FWHM across the field of view, and (2) appends results to a longitudinal database, generates Levey-Jennings control charts, and produces a formatted Word report — all with GPU acceleration via PyTorch and pyclesperanto.

---

## Table of Contents

- [Overview](#overview)
- [How It Works](#how-it-works)
  - [Stage 1 — PSF Measurement (`psf_cal_stats.py`)](#stage-1--psf-measurement-psf_cal_statspy)
  - [Stage 2 — Reporting (`psf_report_generator.py`)](#stage-2--reporting-psf_report_generatorpy)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Configuration](#configuration)
  - [Stage 1 configuration](#stage-1-configuration)
  - [Stage 2 configuration](#stage-2-configuration)
- [Running the Pipeline](#running-the-pipeline)
- [Understanding the Outputs](#understanding-the-outputs)
- [Example Data](#example-data)
- [Adapting to Your System](#adapting-to-your-system)
- [Scientific Background](#scientific-background)
- [Dependencies](#dependencies)
- [License](#license)

---

## Overview

Monitoring the Point Spread Function (PSF) of a fluorescence microscope over time is a rigorous way to detect optical drift, alignment failures, or degraded components before they compromise experimental data. This pipeline was developed for routine QC on a multi-channel light-sheet fluorescence microscope and is designed to be adapted for any system where:

- Beads are imaged as a multi-channel OME-TIFF z-stack
- The image data fits a `(C, Z, Y, X)` array layout (standard Micro-Manager output)
- A GPU is available (CPU fallback is supported)

The output is a longitudinal Levey-Jennings (control chart) record per channel and per spatial region of the field of view, with automated pass/caution/fail classification against ±2 SD and ±3 SD limits established from a baseline period.

---

## How It Works

### Stage 1 — PSF Measurement (`psf_cal_stats.py`)

```
OME-TIFF z-stack (C × Z × Y × X)
        │
        ▼
  [GPU] Maximum Intensity Projection (MIP) per channel
        │
        ▼
  Field of view tiled into N × N sections (default 300 × 300 px)
  with a configurable margin excluded from all edges
        │
        ▼
  Phase 1 — Voronoi-Otsu bead segmentation (aggressive intensity clip)
        │
        ▼
  Phase 2 — Outlier detection: tiles with anomalously low bead counts
            are re-segmented with a lenient clip
        │
        ▼
  Phase 3 — Per-bead Gaussian fitting along X, Y, Z projections
            → FWHM_x, FWHM_y, FWHM_z (physical units via voxel size)
            → Combined FWHM = ∛(FWHM_x × FWHM_y × FWHM_z)
        │
        ▼
  Five spatial groups aggregated:
    Upper Left | Upper Right | Middle | Lower Left | Lower Right
        │
        ▼
  Outputs (written to PSF_files/ next to the input image):
    • MIP plots (PNG)
    • Center-analysis section overlay plots (PNG)
    • FWHM heatmap images (PNG)
    • Per-section CSV  (section label, object count, median FWHM)
    • Per-group CSV    (group, total objects, mean FWHM, std dev)
```

**Why two-pass segmentation?**
In practice, intensity variations across a large field of view can cause Voronoi-Otsu to miss beads in low-signal regions when a single global clip threshold is used. Phase 1 uses an aggressive clip (top 0.001% of voxels) to suppress bright artefacts that would swamp dimmer beads. Tiles that return suspiciously few objects relative to their spatial neighbours are flagged as outliers and re-processed in Phase 2 with a more lenient clip (top 0.05%), recovering beads that were initially invisible.

**Why a combined cubic FWHM?**
A single scalar summarises the 3-D resolution in a way that is comparable across channels and positions. The geometric mean ∛(FWHM_x · FWHM_y · FWHM_z) is used rather than the arithmetic mean because resolution is multiplicatively degraded by each factor (aberration, misalignment, sample scatter).

---

### Stage 2 — Reporting (`psf_report_generator.py`)

```
Per-section CSVs from Stage 1
        │
        ▼
  Group-level statistics (mean, SD, total objects) per channel
        │
        ▼
  Appended to master longitudinal workbook (one sheet per channel)
        │
        ▼
  Levey-Jennings control charts — per group, per channel
    • ±2 SD band (green)  → Caution if outside
    • ±3 SD band (amber)  → Needs Review if outside
    • Blue = Pass, Orange = Caution, Red = Needs Review
        │
        ▼
  Word document report:
    • Title page with date, workstation name, signature table
    • Summary table: overall pass/fail per channel
    • Detailed FWHM vs. limits table per channel
    • Per-channel detail pages: stats table + heatmap + MIP + LJ plot
```

A GUI folder-picker (tkinter) is used so the script can be run without editing paths on each new data collection day.

---

## Repository Structure

```
psf_qc_pipeline/
│
├── psf_cal_stats.py           # Stage 1 — bead segmentation & FWHM measurement
├── psf_report_generator.py    # Stage 2 — longitudinal tracking & report generation
│
├── data/
│   └── example/
│       ├── psf_limit_values.xlsx    # Example control-limit reference file
│       └── master_psf_data.xlsx     # Example longitudinal database (60 synthetic runs)
│
├── outputs/                   # Placeholder — pipeline writes outputs here by default
│
├── requirements.txt
└── README.md
```

---

## Installation

**Python 3.9 or later is required.**

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/psf_qc_pipeline.git
cd psf_qc_pipeline
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### GPU support (strongly recommended for Stage 1)

PyTorch with CUDA gives roughly 5–10× speedup on typical z-stack sizes. Install the CUDA-enabled wheel for your driver version from [pytorch.org/get-started](https://pytorch.org/get-started/locally/), then re-run the install above. The script will detect CUDA automatically and fall back to CPU if it is not available.

---

## Configuration

### Stage 1 configuration

Open `psf_cal_stats.py` and edit the **USER CONFIGURATION** block near the top:

```python
# Path to your OME-TIFF bead image
BEAD_IMAGE_PATH = r'path/to/your/bead_image.ome.tif'

# Z range to analyse
Z_START = 1
Z_END   = 100

# Tile size, step, and edge margin (all in pixels)
SECTION_SIZE = 300
STEP_SIZE    = 300
MARGIN       = 300

# Voxel dimensions matching your microscope calibration (µm)
VOXEL_X = 0.298
VOXEL_Y = 0.298
VOXEL_Z = 3.0

# Spatial group definitions (tile index ranges — see docstring in script)
GROUP_INDICES = { ... }
```

**About `GROUP_INDICES`:** Tiles are numbered in row-major order (left→right, top→bottom) within the usable area after the margin is applied. Each group specifies one or more (start, end) index pairs. Use the center-analysis overlay plot output to verify your tile numbering visually before committing to a group definition.

### Stage 2 configuration

Open `psf_report_generator.py` and set:

```python
MASTER_EXCEL_PATH = r'path/to/your/master_psf_data.xlsx'
LIMITS_FILE_PATH  = r'path/to/your/psf_limit_values.xlsx'
```

See the **Example Data** section below for the expected file formats.

---

## Running the Pipeline

### Stage 1

```bash
python psf_cal_stats.py
```

Outputs are written to a `PSF_files/` subdirectory created next to `BEAD_IMAGE_PATH`.

### Stage 2

```bash
python psf_report_generator.py
```

A folder-picker dialog will open. Select the `PSF_files/` folder from Stage 1. The script will:
1. Read the per-section CSVs
2. Compute group statistics
3. Append a new row to `MASTER_EXCEL_PATH`
4. Generate Levey-Jennings plots
5. Write the final report to the same folder

---

## Understanding the Outputs

| Output file | Description |
|---|---|
| `channel_N_mip.png` | Maximum Intensity Projection across the Z range |
| `channel_N_center_analysis_plot.png` | MIP with group tile boundaries overlaid in red |
| `channel_N_fwhm_heatmap.png` | Spatial FWHM map across all tiles (viridis colormap) |
| `channel_N_objects_fwhm.csv` | Per-tile: section label, bead count, median combined FWHM |
| `channel_N_group_stats.csv` | Per-group: group name, total beads, mean FWHM, std dev |
| `channel_N_timeseries_plot.png` | Levey-Jennings control chart (generated by Stage 2) |
| `<DATE>_<HOST>_Bead_Analysis_Report.docx` | Complete automated Word report |

**Reading the Levey-Jennings plot:**
- Green band = ±2 SD from baseline mean → normal operating range
- Amber band = ±2–3 SD → caution zone; investigate if multiple consecutive points appear here
- Points outside ±3 SD are coloured red and trigger a "Needs Review" flag in the report

---

## Example Data

`data/example/` contains synthetic datasets that match the expected file formats exactly:

- **`psf_limit_values.xlsx`** — 20 rows (4 channels × 5 positions) with ±2 SD and ±3 SD limits derived from a realistic FWHM baseline. Values are in µm.
- **`master_psf_data.xlsx`** — 60 synthetic daily runs across 4 channels. A mild upward drift event is embedded around days 35–40 to demonstrate how the Levey-Jennings chart responds.

These files can be used to test Stage 2 without needing real bead data. Point `MASTER_EXCEL_PATH` and `LIMITS_FILE_PATH` at these files, then run Stage 2 against any folder containing the correctly named CSV outputs (or generate dummy CSVs matching the expected column names).

---

## Adapting to Your System

| Parameter | Where to change | Notes |
|---|---|---|
| Voxel size | `VOXEL_X / Y / Z` in `psf_cal_stats.py` | Match your camera pixel size and Z step |
| Image shape | Auto-detected from `tifffile.imread` | Must be `(C, Z, Y, X)`; reorder if needed |
| Tile size / margin | `SECTION_SIZE`, `STEP_SIZE`, `MARGIN` | Adjust for your FOV and prep geometry |
| Spatial groups | `GROUP_INDICES` | Define any number of named groups |
| Number of channels | Auto-detected | Works for any number ≥ 1 |
| Channel wavelengths | `CHANNEL_WAVELENGTHS` in `psf_report_generator.py` | Used for axis labels only |
| Control limits | `psf_limit_values.xlsx` | Establish from ≥2 weeks of stable baseline data |
| SD thresholds | Coloured bands in the LJ plot | ±2 SD = caution, ±3 SD = fail — standard SPC conventions |

**Establishing your own control limits:**
1. Run Stage 1 on bead images collected over at least 10–14 days under stable, well-aligned conditions.
2. For each channel × position combination, compute the mean and SD of the daily Avg FWHM values.
3. Populate `psf_limit_values.xlsx` with `mean ± 2·SD` and `mean ± 3·SD`.
4. Update `LIMITS_FILE_PATH` and begin using Stage 2 for ongoing monitoring.

---

## Scientific Background

The PSF describes how a point source of light is rendered by the optical system — it is the fundamental measure of spatial resolution. In light-sheet fluorescence microscopy the PSF is highly non-uniform across the field of view because the excitation is a Gaussian beam whose waist (minimum width) is located at a single axial position. Regions far from the beam waist produce elongated, aberrated PSFs even when the optics are perfectly aligned.

This spatial heterogeneity means that a single FOV-averaged FWHM number is insufficient for QC. This pipeline instead tracks five spatially distinct regions independently, making it possible to:

- Distinguish a global alignment failure (all positions degrade simultaneously) from a local one (only corner positions degrade — consistent with a tilt in the illumination beam)
- Track the relative contribution of lateral (X/Y) vs. axial (Z) resolution separately via the heatmaps before combining into the scalar FWHM

**Bead choice:** 0.2 µm fluorescent beads (e.g. TetraSpeck, Thermo Fisher T7280) are smaller than the diffraction limit at all visible wavelengths, making them suitable PSF probes. Larger beads convolve the bead geometry into the measurement and systematically overestimate the PSF width.

---

## Dependencies

See `requirements.txt`. Key packages:

| Package | Purpose |
|---|---|
| `torch` | GPU-accelerated array operations and MIP computation |
| `tifffile` | Reading OME-TIFF z-stacks |
| `pyclesperanto_prototype` | GPU-accelerated bead segmentation (Voronoi-Otsu) |
| `scipy` | Gaussian curve fitting |
| `scikit-image` | Image processing utilities |
| `matplotlib` | Plotting (heatmaps, MIPs, LJ charts) |
| `numpy` | Numerical operations |
| `pandas` | Data aggregation and Excel I/O |
| `openpyxl` | Reading/writing the master Excel workbook |
| `python-docx` | Generating the Word report |
| `chardet` | Robust CSV encoding detection |

---

## License

MIT License. See `LICENSE` for details.
