# -*- coding: utf-8 -*-
"""
psf_cal_stats.py
================
Point Spread Function (PSF) Analysis for Multi-Channel Light-Sheet Fluorescence Microscopy

Segments sub-diffraction fluorescent beads from a multi-channel OME-TIFF z-stack,
fits a Gaussian to each bead's axial and lateral projections, and reports
FWHM (Full Width at Half Maximum) statistics per spatial group across the field of view.

Outputs (written to a PSF_files/ subdirectory next to the input image):
  - Maximum Intensity Projection (MIP) plots per channel
  - Center-analysis section overlay plots per channel
  - FWHM heatmap images per channel
  - Per-section CSV: section label, object count, median FWHM
  - Per-group CSV: group name, total objects, mean FWHM, std dev FWHM

Dependencies:
  torch, tifffile, pyclesperanto_prototype, scipy, scikit-image, matplotlib, numpy

GPU: CUDA strongly recommended. Falls back to CPU automatically.

Usage:
  Edit the USER CONFIGURATION block below, then run:
      python psf_cal_stats.py
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import numpy as np
import time
import csv
import gc
import tifffile
import pyclesperanto_prototype as cle
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import skimage.measure  # noqa: F401  (retained for compatibility)


# =============================================================================
# USER CONFIGURATION — edit these values before running
# =============================================================================

# Full path to the multi-channel OME-TIFF bead image.
# Expected array shape after tifffile.imread: (C, Z, Y, X)
BEAD_IMAGE_PATH = r'path/to/your/bead_image.ome.tif'

# Z-slice range to analyse (Python slice notation: start inclusive, stop exclusive)
Z_START = 1
Z_END   = 100

# Spatial tiling parameters (pixels)
SECTION_SIZE = 300   # side length of each square analysis tile
STEP_SIZE    = 300   # step between tile origins (set equal to SECTION_SIZE for no overlap)
MARGIN       = 300   # pixels excluded from all four edges to avoid prep-tube artefacts

# Voxel dimensions (µm). Adjust to match your microscope's calibration.
VOXEL_X = 0.298
VOXEL_Y = 0.298
VOXEL_Z = 3.0

# Spatial groups: each entry maps a display name to a list of tile-index ranges.
# Tile indices follow row-major order over the tiled FOV (left→right, top→bottom).
# Each range tuple is read in pairs: (start_inclusive, end_inclusive, ...).
# Adjust these to match your FOV tiling layout.
GROUP_INDICES = {
    'Group1_TopLeft':  [(0, 1, 8, 9)],
    'Group2_TopRight': [(6, 7, 14, 15)],
    'Group4_BotLeft':  [(48, 49, 56, 57)],
    'Group5_BotRight': [(54, 55, 62, 63)],
    'Group_Center':    [(27, 28, 35, 36)],
}

# Segmentation / outlier-detection settings
ANALYSIS_CONFIG = {
    'pass_1_clipping_percentile': 0.99999,  # aggressive clip for initial bead detection
    'pass_2_clipping_percentile': 0.9995,   # lenient clip for re-processing low-count tiles
    'use_background_subtraction': True,
    'background_radius_pixels':  15,
    'outlier_threshold_factor':  0.2,       # tile flagged if count < factor × median(neighbours)
}

# =============================================================================
# END OF USER CONFIGURATION
# =============================================================================


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def gaussian(x, a, x0, sigma, offset):
    """Standard Gaussian for curve fitting."""
    return a * np.exp(-(x - x0) ** 2 / (2 * sigma ** 2)) + offset


def fit_gaussian_and_get_fwhm(profile):
    """
    Fit a Gaussian to a 1-D intensity profile and return FWHM in index units.
    Returns 0 if the fit fails or the profile is flat.
    """
    x = np.arange(len(profile))
    y = profile.astype(float)
    if y.max() <= y.min():
        return 0
    p0 = [y.max() - y.min(), float(np.argmax(y)), len(y) / 4.0, y.min()]
    try:
        popt, _ = curve_fit(gaussian, x, y, p0=p0)
        return 2.35482 * abs(popt[2])
    except RuntimeError:
        return 0


def normalize_image_torch(image_tensor):
    """
    Clip to the 1st–99th percentile and rescale to uint8 for display.
    Returns a NumPy array.
    """
    if image_tensor.max() == image_tensor.min():
        return torch.zeros_like(image_tensor, dtype=torch.uint8).numpy()
    p_low, p_high = torch.quantile(image_tensor.float(), torch.tensor([0.01, 0.99]))
    clipped = torch.clamp(image_tensor, p_low, p_high)
    normalized = (clipped - clipped.min()) / (clipped.max() - clipped.min()) * 255.0
    return normalized.byte().numpy()


def get_indices_for_group(group_ranges_list):
    """
    Expand a list of range-tuples (read in (start, end) pairs) into a flat
    list of tile indices.

    Example
    -------
    get_indices_for_group([(0, 1, 8, 9)])
    → [0, 1, 8, 9]
    """
    indices = []
    for group_range in group_ranges_list:
        for i in range(0, len(group_range), 2):
            indices.extend(range(group_range[i], group_range[i + 1] + 1))
    return indices


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def plot_center_analysis(mip_numpy, group_indices, image_shape,
                         margin, section_size, step_size,
                         output_directory, channel_index):
    """
    Overlay analysis tile boundaries on a MIP image and save to disk.
    Highlighted tiles correspond to the sections included in each spatial group.
    """
    print(f'  Generating center-analysis overlay for channel {channel_index + 1}…')
    y_max, x_max = image_shape[1], image_shape[2]

    section_coords = [
        (y_s, x_s)
        for y_s in range(margin, y_max - margin - section_size + 1, step_size)
        for x_s in range(margin, x_max - margin - section_size + 1, step_size)
    ]

    all_indices = set()
    for ranges in group_indices.values():
        all_indices.update(get_indices_for_group(ranges))

    plt.figure(figsize=(12, 12))
    plt.imshow(mip_numpy, cmap='gray')
    for idx in sorted(all_indices):
        if 0 <= idx < len(section_coords):
            y_s, x_s = section_coords[idx]
            rect = plt.Rectangle(
                (x_s, y_s), section_size, section_size,
                edgecolor='red', facecolor='none', lw=2, linestyle='--'
            )
            plt.gca().add_patch(rect)
    plt.title(f'Analysis Sections — Channel {channel_index + 1}')
    plt.xlabel('X (pixels)')
    plt.ylabel('Y (pixels)')
    out_path = os.path.join(output_directory, f'channel_{channel_index + 1}_center_analysis_plot.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {out_path}')


def process_and_plot_mip(image_tensor, channel_index, z_slice_range,
                         output_directory, device,
                         group_indices, margin, section_size, step_size):
    """
    Compute and save the Maximum Intensity Projection (MIP) for one channel,
    then call plot_center_analysis to overlay tile boundaries.

    MIP is computed in GPU chunks to avoid OOM on large z-stacks.
    """
    print(f'  Computing MIP for channel {channel_index + 1}…')
    channel_data = image_tensor[channel_index]
    z_chunk_size = 50
    final_mip = None

    for z0 in range(z_slice_range.start, z_slice_range.stop, z_chunk_size):
        z1 = min(z0 + z_chunk_size, z_slice_range.stop)
        chunk_gpu = channel_data[z0:z1, :, :].to(device)
        mip_chunk = torch.max(chunk_gpu, dim=0).values.cpu()
        final_mip = mip_chunk if final_mip is None else torch.maximum(final_mip, mip_chunk)
        del chunk_gpu
        gc.collect()
        torch.cuda.empty_cache()

    if final_mip is None:
        print('  Warning: no data processed for MIP.')
        return

    norm = normalize_image_torch(final_mip)
    mip_path = os.path.join(output_directory, f'channel_{channel_index + 1}_mip.png')
    plt.figure(figsize=(10, 10))
    plt.imshow(norm, cmap='gray')
    plt.title(f'MIP — Channel {channel_index + 1}  (Z {z_slice_range.start}–{z_slice_range.stop})')
    plt.xlabel('X (pixels)')
    plt.ylabel('Y (pixels)')
    plt.colorbar(label='Intensity')
    plt.savefig(mip_path)
    plt.close()
    print(f'  Saved: {mip_path}')

    plot_center_analysis(
        mip_numpy=norm,
        group_indices=group_indices,
        image_shape=image_tensor[channel_index].shape,
        margin=margin,
        section_size=section_size,
        step_size=step_size,
        output_directory=output_directory,
        channel_index=channel_index,
    )


# ---------------------------------------------------------------------------
# Main analysis routine
# ---------------------------------------------------------------------------

def main():
    # ── Device selection ──────────────────────────────────────────────────
    if torch.cuda.is_available():
        device = torch.device('cuda:0')
        try:
            nvidia_devices = [n for n in cle.available_device_names() if 'NVIDIA' in n]
            cle.select_device(nvidia_devices[0])
        except IndexError:
            cle.select_device()
        print(f'PyTorch device : {torch.cuda.get_device_name(device)}')
        print(f'Pyclesperanto   : {cle.get_device().name}')
    else:
        device = torch.device('cpu')
        print('CUDA not available — running on CPU (expect longer runtimes).')

    # ── Load image ────────────────────────────────────────────────────────
    print(f'\nLoading: {BEAD_IMAGE_PATH}')
    bead_image = torch.from_numpy(tifffile.imread(BEAD_IMAGE_PATH)).float()
    # Expected shape: (C, Z, Y, X)
    print(f'Image shape (C, Z, Y, X): {tuple(bead_image.shape)}')

    fixed_z_slice = slice(Z_START, Z_END)
    base_path      = os.path.dirname(BEAD_IMAGE_PATH)
    output_dir     = os.path.join(base_path, 'PSF_files')
    os.makedirs(output_dir, exist_ok=True)

    start_time = time.time()
    n_channels  = bead_image.shape[0]

    for ch_idx in range(n_channels):
        print(f'\n{"=" * 60}')
        print(f'  Processing channel {ch_idx + 1} / {n_channels}')
        print(f'{"=" * 60}')
        ch_start = time.time()

        process_and_plot_mip(
            bead_image, ch_idx, fixed_z_slice,
            output_dir, device,
            GROUP_INDICES, MARGIN, SECTION_SIZE, STEP_SIZE,
        )

        channel_image = bead_image[ch_idx]
        y_max, x_max  = channel_image.shape[1], channel_image.shape[2]

        section_coords = [
            (y_s, x_s)
            for y_s in range(MARGIN, y_max - MARGIN - SECTION_SIZE + 1, STEP_SIZE)
            for x_s in range(MARGIN, x_max - MARGIN - SECTION_SIZE + 1, STEP_SIZE)
        ]
        n_cols = (x_max - 2 * MARGIN - SECTION_SIZE) // STEP_SIZE + 1
        n_rows = (y_max - 2 * MARGIN - SECTION_SIZE) // STEP_SIZE + 1

        # ── Phase 1: Initial scan (aggressive clip) ───────────────────────
        print('\n  Phase 1 — initial scan (aggressive clipping) …')
        initial_scan = []
        for y_s, x_s in section_coords:
            crop = channel_image[fixed_z_slice,
                                 y_s:y_s + SECTION_SIZE,
                                 x_s:x_s + SECTION_SIZE].to(device)
            clip_val = np.quantile(
                crop.cpu().numpy().flatten(),
                ANALYSIS_CONFIG['pass_1_clipping_percentile']
            )
            seg_input = torch.clamp(crop, max=clip_val)
            cle_img   = cle.push(seg_input)
            blurred   = cle.gaussian_blur(cle_img, sigma_x=0.5, sigma_y=0.5, sigma_z=0.5)
            segmented = cle.voronoi_otsu_labeling(blurred, spot_sigma=0.55, outline_sigma=1)
            count     = int(cle.maximum_of_all_pixels(segmented))
            initial_scan.append({'count': count, 'tensor': crop, 'segmented': segmented})
            del cle_img, blurred
            gc.collect()
            torch.cuda.empty_cache()

        # ── Phase 2: Outlier detection & re-processing ────────────────────
        print('\n  Phase 2 — outlier detection & lenient re-segmentation …')
        count_map = np.array([r['count'] for r in initial_scan]).reshape(n_rows, n_cols)
        final_segs = [None] * len(initial_scan)

        for i, result in enumerate(initial_scan):
            row, col = divmod(i, n_cols)
            count    = count_map[row, col]
            neighbours = [
                count_map[row + dr, col + dc]
                for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                if (dr, dc) != (0, 0)
                and 0 <= row + dr < n_rows
                and 0 <= col + dc < n_cols
            ]
            median_nb = np.median(neighbours) if neighbours else 0
            threshold = ANALYSIS_CONFIG['outlier_threshold_factor']

            if count < 10 and count < median_nb * threshold:
                print(f'    Outlier at tile {i} (count={count}, '
                      f'neighbour median={median_nb:.1f}) → re-processing …')
                crop     = result['tensor']
                clip_val = np.quantile(
                    crop.cpu().numpy().flatten(),
                    ANALYSIS_CONFIG['pass_2_clipping_percentile']
                )
                seg_input = torch.clamp(crop, max=clip_val)
                cle_img   = cle.push(seg_input)
                blurred   = cle.gaussian_blur(cle_img, sigma_x=0.5, sigma_y=0.5, sigma_z=0.5)
                final_segs[i] = cle.voronoi_otsu_labeling(blurred, spot_sigma=0.55, outline_sigma=1)
            else:
                final_segs[i] = result['segmented']

        # ── Phase 3: FWHM measurement ─────────────────────────────────────
        print('\n  Phase 3 — FWHM measurements …')
        fwhm_all_tiles   = []
        section_data_out = []   # (label, n_objects, median_fwhm)

        for i, segmented in enumerate(final_segs):
            y_s, x_s = section_coords[i]
            crop      = initial_scan[i]['tensor']

            cle_orig  = cle.push(crop)
            measured  = cle.top_hat_box(cle_orig, radius_x=15, radius_y=15, radius_z=15)

            n_labels = int(cle.maximum_of_all_pixels(segmented))
            fwhm_section = []

            if n_labels > 0:
                for label_id in range(1, min(n_labels, 1000) + 1):
                    mask   = cle.equal_constant(segmented, constant=label_id)
                    masked = cle.mask(measured, mask)

                    z_proj = cle.pull(cle.maximum_z_projection(masked))
                    x_proj = cle.pull(cle.maximum_x_projection(masked))
                    y_proj = cle.pull(cle.maximum_y_projection(masked))

                    # Sum projections to 1-D profiles, convert to physical units
                    z_profile = np.sum(x_proj, axis=1)
                    x_profile = np.sum(x_proj, axis=1)
                    y_profile = np.sum(z_proj, axis=1)

                    fwhm_z = fit_gaussian_and_get_fwhm(z_profile) * VOXEL_Z
                    fwhm_x = fit_gaussian_and_get_fwhm(x_profile) * VOXEL_X
                    fwhm_y = fit_gaussian_and_get_fwhm(y_profile) * VOXEL_Y

                    product = abs(fwhm_x) * abs(fwhm_y) * abs(fwhm_z)
                    combined = np.cbrt(product) if product > 0 else 0
                    fwhm_section.append(combined)

            cleaned = [v for v in fwhm_section if v > 0]
            median_fwhm = np.median(cleaned) if cleaned else np.nan
            fwhm_all_tiles.append(median_fwhm)

            label = (f'Section Y({y_s}:{y_s + SECTION_SIZE}) '
                     f'X({x_s}:{x_s + SECTION_SIZE})')
            section_data_out.append((label, n_labels, median_fwhm))

        # ── Outputs ───────────────────────────────────────────────────────
        print(f'\n  Channel {ch_idx + 1} completed in '
              f'{time.time() - ch_start:.1f} s')

        # FWHM heatmap
        valid = [v for v in fwhm_all_tiles if not np.isnan(v)]
        if valid:
            grid = np.array(fwhm_all_tiles).reshape(n_rows, n_cols)
            plt.figure(figsize=(10, 8))
            plt.imshow(grid, cmap='viridis', interpolation='nearest')
            plt.colorbar(label='Combined FWHM (µm)')
            plt.title(f'FWHM Heatmap — Channel {ch_idx + 1}')
            hm_path = os.path.join(output_dir, f'channel_{ch_idx + 1}_fwhm_heatmap.png')
            plt.savefig(hm_path)
            plt.close()
            print(f'  Saved: {hm_path}')

        # Per-section CSV
        sec_csv = os.path.join(output_dir, f'channel_{ch_idx + 1}_objects_fwhm.csv')
        with open(sec_csv, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['Section', 'Objects Count', 'Median FWHM (µm)'])
            w.writerows(section_data_out)
        print(f'  Saved: {sec_csv}')

        # Per-group CSV
        grp_csv = os.path.join(output_dir, f'channel_{ch_idx + 1}_group_stats.csv')
        with open(grp_csv, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['Group', 'Total Objects', 'Avg FWHM (µm)', 'Std Dev FWHM (µm)'])
            for grp_name, grp_ranges in GROUP_INDICES.items():
                idxs   = get_indices_for_group(grp_ranges)
                counts = [section_data_out[j][1]
                          for j in idxs if 0 <= j < len(section_data_out)]
                fwhms  = [section_data_out[j][2]
                          for j in idxs if 0 <= j < len(section_data_out)]
                clean_fwhms = [v for v in fwhms if not np.isnan(v) and v > 0]
                avg  = np.mean(clean_fwhms)  if clean_fwhms else 0
                std  = np.std(clean_fwhms)   if clean_fwhms else 0
                w.writerow([grp_name, sum(counts), f'{avg:.4f}', f'{std:.4f}'])
        print(f'  Saved: {grp_csv}')

    print(f'\nTotal runtime: {time.time() - start_time:.1f} s')


if __name__ == '__main__':
    main()
    gc.collect()
