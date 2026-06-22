# -*- coding: utf-8 -*-
"""
psf_report_generator.py
========================
Longitudinal PSF Report Generator for Multi-Channel Light-Sheet Fluorescence Microscopy

This script is the second stage of the PSF QC pipeline. It consumes the per-section
CSV files produced by psf_cal_stats.py, aggregates them into group-level statistics,
appends results to a master longitudinal database (Excel), generates Levey-Jennings
(time-series control) plots per channel, and outputs a formatted Word document report.

Inputs (select via GUI folder picker):
  channel_*_objects_fwhm.csv      — raw output from psf_cal_stats.py

Configuration (edit the block below):
  MASTER_EXCEL_PATH               — path to the master longitudinal data workbook
  LIMITS_FILE_PATH                — path to the control-limit reference workbook

Outputs (written to the selected folder):
  channel_*_objects_fwhm_group_statistics.xlsx   — per-channel summary statistics
  channel_*_timeseries_plot.png                  — Levey-Jennings control charts
  <DATE>_<HOSTNAME>_Bead_Analysis_Report.docx    — full automated report

Dependencies:
  pandas, openpyxl, python-docx, matplotlib, chardet, tkinter (stdlib)

Usage:
  python psf_report_generator.py
  → A folder-picker dialog will open. Select the folder containing the CSV outputs
    from psf_cal_stats.py. The script will run automatically.
"""

import pandas as pd
import os
import glob
import chardet
import datetime
import socket
import warnings
import tkinter as tk
from tkinter import filedialog
import openpyxl

# Report generation
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH

# Plotting
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter


# =============================================================================
# USER CONFIGURATION — edit these paths before running
# =============================================================================

# Path to the master longitudinal data workbook.
# One sheet per channel, named 'Channel_1', 'Channel_2', etc.
# See data/example/master_psf_data.xlsx for the expected layout.
MASTER_EXCEL_PATH = r'path/to/your/master_psf_data.xlsx'

# Path to the control-limit reference workbook.
# Columns: Channel, Position, Upper_2SD, Lower_2SD, Upper_3SD, Lower_3SD
# See data/example/psf_limit_values.xlsx for the expected layout.
LIMITS_FILE_PATH  = r'path/to/your/psf_limit_values.xlsx'

# =============================================================================
# ANALYSIS & DISPLAY CONFIGURATION
# =============================================================================

# Internal group keys must match the Group column written by psf_cal_stats.py
GROUP_INTERNAL_NAMES = ['Group1', 'Group2', 'Group3', 'Group4', 'Group5']

# Human-readable labels used in plots and reports (order matches GROUP_INTERNAL_NAMES)
GROUP_DISPLAY_NAMES  = ['Upper Left', 'Upper Right', 'Middle', 'Lower Left', 'Lower Right']

# Channel → wavelength label mapping (used in axis titles and report headings)
CHANNEL_WAVELENGTHS  = {1: '488 nm', 2: '546 nm', 3: '594 nm', 4: '640 nm'}

# Y-axis range for Levey-Jennings plots (µm)
Y_LOWER_LIMIT    = 1
Y_UPPER_LIMIT    = 5
Y_TICK_INCREMENT = 1

# =============================================================================
# END OF USER CONFIGURATION
# =============================================================================


# ---------------------------------------------------------------------------
# Step 1 — Data extraction from per-section CSVs
# ---------------------------------------------------------------------------

def extract_data_from_folder(input_folder):
    """
    Locate channel_*_objects_fwhm.csv files in *input_folder*, compute
    group-level statistics (mean FWHM, SD, total object count), and write
    an intermediate *_group_statistics.xlsx file alongside each source CSV.

    Returns
    -------
    dict[int, pd.DataFrame]
        Mapping of channel number → DataFrame with columns
        [Group, Total Objects, Avg FWHM, SD].
    """
    print('Step 1 — Extracting group statistics from CSV files …')
    csv_files = glob.glob(os.path.join(input_folder, 'channel_*_objects_fwhm.csv'))
    if not csv_files:
        print(f'  WARNING: No CSV files found in "{input_folder}".')
        return {}

    # Tile-index ranges for each spatial group (must match psf_cal_stats.py configuration)
    groups_map = {
        'Group1': [(0, 1, 8, 9)],
        'Group2': [(6, 7, 14, 15)],
        'Group3': [(36, 37, 44, 45)],
        'Group4': [(48, 49, 56, 57)],
        'Group5': [(54, 55, 62, 63)],
    }

    all_channel_data = {}
    for file_path in sorted(csv_files):
        try:
            channel_num = int(os.path.basename(file_path).split('_')[1])
            with open(file_path, 'rb') as fh:
                encoding = chardet.detect(fh.read(20000))['encoding']
            df_raw  = pd.read_csv(file_path, encoding=encoding)

            # Normalise the FWHM column name (handle encoding artefacts in µ)
            fwhm_col = next(
                (c for c in df_raw.columns if 'FWHM' in c or 'fwhm' in c.lower()), None
            )
            obj_col  = next(
                (c for c in df_raw.columns if 'Objects' in c or 'Count' in c), None
            )
            if fwhm_col is None or obj_col is None:
                print(f'  ERROR: Could not locate FWHM or Count columns in {file_path}.')
                continue

            results = []
            for group_key in GROUP_INTERNAL_NAMES:
                ranges  = groups_map[group_key]
                indices = []
                for grp_range in ranges:
                    for i in range(0, len(grp_range), 2):
                        indices.extend(range(grp_range[i], grp_range[i + 1] + 1))
                subset       = df_raw.iloc[indices]
                fwhm_values  = pd.to_numeric(subset[fwhm_col], errors='coerce')
                total_objects = int(pd.to_numeric(subset[obj_col], errors='coerce').sum())
                results.append({
                    'Group':         group_key,
                    'Total Objects': total_objects,
                    'Avg FWHM':      fwhm_values.mean(),
                    'SD':            fwhm_values.std(ddof=1),
                })

            results_df = pd.DataFrame(results)
            all_channel_data[channel_num] = results_df

            out_name = (os.path.splitext(os.path.basename(file_path))[0]
                        + '_group_statistics.xlsx')
            results_df.to_excel(os.path.join(input_folder, out_name), index=False)
            print(f'  Channel {channel_num}: extracted → {out_name}')
        except Exception as exc:
            print(f'  ERROR processing {os.path.basename(file_path)}: {exc}')

    return all_channel_data


# ---------------------------------------------------------------------------
# Step 2 — Append to master Excel & generate Levey-Jennings plots
# ---------------------------------------------------------------------------

def update_excel_and_generate_plots(new_data_df, channel_num,
                                    master_excel_path, limits_df, output_folder):
    """
    Append today's group statistics to the master longitudinal workbook and
    generate a Levey-Jennings (time-series) control chart for each spatial group.

    The master workbook must contain a sheet named 'Channel_<N>' with a two-level
    header:  row 1 = position names, row 2 = metric names (Total objects / Avg FWHM / STD).
    See data/example/master_psf_data.xlsx for the expected structure.

    Returns
    -------
    str | None
        Path to the saved plot PNG, or None on failure.
    """
    print(f'Step 2 — Updating master workbook & plotting for channel {channel_num} …')
    sheet_name = f'Channel_{channel_num}'

    # -- Append new row to Excel -----------------------------------------------
    book = None
    try:
        book  = openpyxl.load_workbook(master_excel_path)
        sheet = book[sheet_name]

        # Find first empty data row (data starts at row 3 in the template)
        row_to_write = 3
        while sheet.cell(row=row_to_write, column=1).value is not None:
            row_to_write += 1

        sheet.cell(row=row_to_write, column=1).value = datetime.date.today()

        col_map = {
            'Group1': (2, 3, 4),
            'Group2': (5, 6, 7),
            'Group3': (8, 9, 10),
            'Group4': (11, 12, 13),
            'Group5': (14, 15, 16),
        }
        for _, row in new_data_df.iterrows():
            obj_col, fwhm_col, sd_col = col_map[row['Group']]
            sheet.cell(row=row_to_write, column=obj_col).value  = row['Total Objects']
            sheet.cell(row=row_to_write, column=fwhm_col).value = row['Avg FWHM']
            sheet.cell(row=row_to_write, column=sd_col).value   = row['SD']

        book.save(master_excel_path)
        print(f'  Master workbook updated (row {row_to_write}).')
    except Exception as exc:
        print(f'  ERROR updating Excel: {exc}')
        return None
    finally:
        if book:
            book.close()

    # -- Generate Levey-Jennings plots -----------------------------------------
    try:
        df = pd.read_excel(master_excel_path, sheet_name=sheet_name, header=[0, 1])
        channel_limits = limits_df[limits_df['Channel'] == channel_num]

        n_groups  = len(GROUP_DISPLAY_NAMES)
        fig, axes = plt.subplots(nrows=n_groups, ncols=1,
                                 figsize=(12, 5 * n_groups), sharex=True)

        for i, pos_name in enumerate(GROUP_DISPLAY_NAMES):
            ax       = axes[i]
            date_col = df.columns[0]
            fwhm_col = (pos_name, 'Avg FWHM')
            sd_col   = (pos_name, 'STD')

            if fwhm_col not in df.columns or sd_col not in df.columns:
                ax.set_title(f'{pos_name} — data not found')
                continue

            plot_df = df[[date_col, fwhm_col, sd_col]].copy()
            plot_df.columns = ['Date', 'FWHM', 'SD']
            plot_df['FWHM'] = pd.to_numeric(plot_df['FWHM'], errors='coerce')
            plot_df['SD']   = pd.to_numeric(plot_df['SD'],   errors='coerce')
            plot_df['Date'] = pd.to_datetime(plot_df['Date'], errors='coerce')
            plot_df.dropna(subset=['Date', 'FWHM', 'SD'], inplace=True)
            plot_df.sort_values('Date', inplace=True)

            pos_limits = channel_limits[channel_limits['Position'] == pos_name]
            if not pos_limits.empty:
                l2 = pos_limits['Lower_2SD'].iloc[0]
                u2 = pos_limits['Upper_2SD'].iloc[0]
                l3 = pos_limits['Lower_3SD'].iloc[0]
                u3 = pos_limits['Upper_3SD'].iloc[0]

                if pd.notna(l3) and pd.notna(u3):
                    ax.axhspan(l3, u3, color='moccasin',  alpha=0.6, label='±3 SD range')
                if pd.notna(l2) and pd.notna(u2):
                    ax.axhspan(l2, u2, color='lightgreen', alpha=0.6, label='±2 SD range')

                mask_fail = (plot_df['FWHM'] < l3) | (plot_df['FWHM'] > u3)
                mask_warn = ((plot_df['FWHM'] < l2) | (plot_df['FWHM'] > u2)) & ~mask_fail
                mask_pass = ~mask_fail & ~mask_warn

                ax.plot('Date', 'FWHM', data=plot_df, c='royalblue', alpha=0.4, zorder=1)
                ax.errorbar('Date', 'FWHM', yerr='SD',
                            data=plot_df[mask_pass], fmt='o', c='royalblue', capsize=4, zorder=2,
                            label='Pass')
                ax.errorbar('Date', 'FWHM', yerr='SD',
                            data=plot_df[mask_warn], fmt='o', c='orange',    capsize=4, zorder=2,
                            label='Caution')
                ax.errorbar('Date', 'FWHM', yerr='SD',
                            data=plot_df[mask_fail], fmt='o', c='red',       capsize=4, zorder=2,
                            label='Needs Review')

            ax.set_title(f'FWHM Time Series — {pos_name}')
            ax.set_ylabel('Avg FWHM (µm)')
            ax.set_ylim(Y_LOWER_LIMIT, Y_UPPER_LIMIT)
            ax.set_yticks(range(Y_LOWER_LIMIT, Y_UPPER_LIMIT + 1, Y_TICK_INCREMENT))
            ax.grid(axis='y', linestyle='--')
            ax.legend(loc='upper right', fontsize=8)

        axes[-1].set_xlabel('Date')
        axes[-1].xaxis.set_major_formatter(DateFormatter('%b-%d'))
        wl = CHANNEL_WAVELENGTHS.get(channel_num, 'N/A')
        fig.suptitle(f'Channel {channel_num} ({wl}) PSF Stability', fontsize=16, y=1.02)
        plt.tight_layout(rect=[0, 0, 1, 0.99])

        plot_path = os.path.join(output_folder, f'channel_{channel_num}_timeseries_plot.png')
        plt.savefig(plot_path, bbox_inches='tight')
        plt.close(fig)
        print(f'  Plot saved: {os.path.basename(plot_path)}')
        return plot_path

    except Exception as exc:
        import traceback
        print(f'  ERROR generating plot for channel {channel_num}: {exc}')
        traceback.print_exc()
        return None


# ---------------------------------------------------------------------------
# Step 3 — Word document report generation
# ---------------------------------------------------------------------------

def _add_page_number(run):
    """Insert a Word PAGE field into *run*."""
    for tag, attr, val in [
        ('w:fldChar',   'w:fldCharType', 'begin'),
        ('w:instrText', 'xml:space',     'preserve'),
        ('w:fldChar',   'w:fldCharType', 'end'),
    ]:
        el = OxmlElement(tag)
        if tag == 'w:instrText':
            el.text = 'PAGE'
        else:
            el.set(qn(attr), val)
        run._r.append(el)


def generate_psf_report(current_run_data, plot_image_paths, limits_df, folder_path):
    """
    Generate a formatted Word document (.docx) summarising the current PSF run.

    Structure
    ---------
    1. Title page   — date, hostname, signature table
    2. Summary page — overall pass/fail, per-channel status, detailed FWHM table
    3. Detail pages — per-channel statistics, heatmap, MIP, and time-series plot

    Parameters
    ----------
    current_run_data : dict[int, pd.DataFrame]
        Output of extract_data_from_folder().
    plot_image_paths : dict[int, str]
        Mapping of channel number → path to the Levey-Jennings PNG.
    limits_df : pd.DataFrame
        Loaded from LIMITS_FILE_PATH.
    folder_path : str
        Directory where the report will be saved.
    """
    print('\nStep 3 — Generating Word report …')

    # ── Determine per-channel pass/fail ──────────────────────────────────
    channel_status = {}
    for ch_num, ch_data in current_run_data.items():
        passed = True
        for i, pos_name in enumerate(GROUP_DISPLAY_NAMES):
            limits = limits_df[
                (limits_df['Channel'] == ch_num) & (limits_df['Position'] == pos_name)
            ]
            if not limits.empty:
                l3 = limits['Lower_3SD'].iloc[0]
                u3 = limits['Upper_3SD'].iloc[0]
                if pd.notna(l3) and pd.notna(u3):
                    fwhm = ch_data.iloc[i]['Avg FWHM']
                    if not (l3 <= fwhm <= u3):
                        passed = False
        channel_status[ch_num] = passed

    # ── Helper: colour-code FWHM cell ────────────────────────────────────
    def style_fwhm_cell(fwhm_cell, result_cell, value, limits):
        fwhm_cell.text = f'{value:.3f}'
        run = fwhm_cell.paragraphs[0].runs[0]
        run.font.bold = True
        if limits.empty or pd.isna(limits['Lower_2SD'].iloc[0]):
            result_cell.text = 'N/A'
            return
        l2, u2 = limits['Lower_2SD'].iloc[0], limits['Upper_2SD'].iloc[0]
        l3, u3 = limits['Lower_3SD'].iloc[0], limits['Upper_3SD'].iloc[0]
        if l2 <= value <= u2:
            result_cell.text = 'Pass'
            run.font.color.rgb = RGBColor(0, 128, 0)
        elif l3 <= value <= u3:
            result_cell.text = 'Caution'
            run.font.color.rgb = RGBColor(200, 150, 0)
        else:
            result_cell.text = 'Needs Review'
            run.font.color.rgb = RGBColor(255, 140, 0)

    # ── Build document ────────────────────────────────────────────────────
    doc = docx.Document()

    # Footer: page numbers
    footer = doc.sections[0].footer
    p = footer.paragraphs[0]
    p.text = 'Page '
    _add_page_number(p.add_run())
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT

    # -- Title page ----------------------------------------------------------
    heading = doc.add_heading('PSF ANALYSIS REPORT', level=0)
    heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
    heading.runs[0].font.size = Pt(28)
    doc.add_paragraph()
    doc.add_paragraph()

    meta = doc.add_table(rows=2, cols=2)
    meta.cell(0, 0).paragraphs[0].add_run('Date:').bold = True
    meta.cell(0, 1).text = datetime.date.today().strftime('%d-%b-%Y')
    meta.cell(1, 0).paragraphs[0].add_run('Workstation:').bold = True
    meta.cell(1, 1).text = socket.gethostname().upper()

    doc.add_paragraph()
    doc.add_paragraph()

    sig_table = doc.add_table(rows=4, cols=3)
    sig_table.style = 'Table Grid'
    for j, hdr in enumerate(['Printed Name', 'Signature', 'Date']):
        sig_table.rows[0].cells[j].text = hdr
    for i in range(1, 4):
        sig_table.cell(i, 2).text = '__ / __ / ____'

    # -- Summary page --------------------------------------------------------
    doc.add_page_break()
    doc.add_heading('Summary of Results', level=1)

    overall_pass = all(channel_status.values())
    doc.add_paragraph(
        'All channels passed the PSF quality check.'
        if overall_pass else
        'One or more channels require review. See details below.'
    )

    sum_tbl = doc.add_table(rows=1, cols=2)
    sum_tbl.style = 'Table Grid'
    sum_tbl.rows[0].cells[0].text = 'Channel'
    sum_tbl.rows[0].cells[1].text = 'Status'
    for ch_num, passed in sorted(channel_status.items()):
        cells = sum_tbl.add_row().cells
        cells[0].text = CHANNEL_WAVELENGTHS.get(ch_num, f'Ch {ch_num}')
        status_text   = '✔ Pass' if passed else '❌ Needs Review'
        run = cells[1].paragraphs[0].add_run(status_text)
        run.font.bold = True
        run.font.color.rgb = RGBColor(0, 128, 0) if passed else RGBColor(200, 60, 0)
        cells[1].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_paragraph()
    doc.add_heading('Detailed Summary — Current Run', level=2)

    for ch_num in sorted(current_run_data.keys()):
        wl = CHANNEL_WAVELENGTHS.get(ch_num, 'N/A')
        doc.add_paragraph(f'Channel {ch_num} ({wl})', style='Heading 3')
        tbl = doc.add_table(rows=1, cols=5)
        tbl.style = 'Table Grid'
        for j, hdr in enumerate(['Group', '±2 SD Limit', '±3 SD Limit', 'Avg FWHM', 'Result']):
            tbl.rows[0].cells[j].text = hdr
        for i, internal in enumerate(GROUP_INTERNAL_NAMES):
            row_data = current_run_data[ch_num][
                current_run_data[ch_num]['Group'] == internal
            ].iloc[0]
            pos_name = GROUP_DISPLAY_NAMES[i]
            limits   = limits_df[
                (limits_df['Channel'] == ch_num) & (limits_df['Position'] == pos_name)
            ]
            cells = tbl.add_row().cells
            cells[0].text = pos_name
            cells[1].text = (f"{limits['Lower_2SD'].iloc[0]:.2f} – "
                             f"{limits['Upper_2SD'].iloc[0]:.2f}"
                             if not limits.empty else 'N/A')
            cells[2].text = (f"{limits['Lower_3SD'].iloc[0]:.2f} – "
                             f"{limits['Upper_3SD'].iloc[0]:.2f}"
                             if not limits.empty else 'N/A')
            style_fwhm_cell(cells[3], cells[4], row_data['Avg FWHM'], limits)
        doc.add_paragraph()

    # -- Per-channel detail pages --------------------------------------------
    for ch_num in sorted(plot_image_paths.keys()):
        wl = CHANNEL_WAVELENGTHS.get(ch_num, 'N/A')
        doc.add_heading(f'Channel {ch_num} ({wl}) — Details', level=2)

        doc.add_paragraph('Current Run Statistics:', style='Intense Quote')
        stats_df = current_run_data[ch_num].copy()
        stats_df['Group'] = stats_df['Group'].map(
            dict(zip(GROUP_INTERNAL_NAMES, GROUP_DISPLAY_NAMES))
        )
        stats_df = stats_df.rename(columns={'Avg FWHM': 'FWHM (µm)', 'SD': 'Std Dev (µm)'})
        tbl = doc.add_table(rows=1, cols=len(stats_df.columns))
        tbl.style = 'Table Grid'
        for j, col in enumerate(stats_df.columns):
            tbl.rows[0].cells[j].text = str(col)
        for _, row in stats_df.iterrows():
            cells = tbl.add_row().cells
            for j, val in enumerate(row):
                cells[j].text = f'{val:.4f}' if isinstance(val, float) else str(val)
        doc.add_paragraph()

        heatmap_path = os.path.join(folder_path, f'channel_{ch_num}_fwhm_heatmap.png')
        if os.path.exists(heatmap_path):
            doc.add_paragraph('FWHM Heatmap:', style='Intense Quote')
            doc.add_picture(heatmap_path, width=Inches(5.0))
            doc.add_paragraph()

        mip_path = os.path.join(folder_path, f'channel_{ch_num}_center_analysis_plot.png')
        if os.path.exists(mip_path):
            doc.add_paragraph('Maximum Intensity Projection:', style='Intense Quote')
            doc.add_picture(mip_path, width=Inches(5.0))
            doc.add_paragraph()

        if ch_num in plot_image_paths:
            doc.add_page_break()
            doc.add_paragraph('Time-Series (Levey-Jennings) Plot:', style='Intense Quote')
            doc.add_picture(plot_image_paths[ch_num], width=Inches(4.5))

    # ── Save ─────────────────────────────────────────────────────────────
    date_str  = datetime.date.today().strftime('%Y%m%d')
    host      = socket.gethostname().upper()
    out_name  = f'{date_str}_{host}_Bead_Analysis_Report.docx'
    out_path  = os.path.join(folder_path, out_name)
    doc.save(out_path)
    print(f'\n  Report saved: {out_name}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    try:
        warnings.simplefilter('ignore')
        root = tk.Tk()
        root.withdraw()
        target_folder = filedialog.askdirectory(title='Select Folder Containing Raw PSF CSV Data')

        if not target_folder:
            print('No folder selected. Exiting.')
        else:
            os.chdir(target_folder)
            print(f'Working directory: {target_folder}\n')

            try:
                limits_df = pd.read_excel(LIMITS_FILE_PATH)
                print(f'Control limits loaded from: {os.path.basename(LIMITS_FILE_PATH)}\n')
            except FileNotFoundError:
                print(f'FATAL: Limits file not found at "{LIMITS_FILE_PATH}".\n'
                      'Update LIMITS_FILE_PATH in the USER CONFIGURATION block.')
                input('\nPress Enter to exit …')
                raise SystemExit(1)

            new_data = extract_data_from_folder(target_folder)

            if new_data:
                plot_paths = {}
                for ch_num, df in sorted(new_data.items()):
                    path = update_excel_and_generate_plots(
                        df, ch_num, MASTER_EXCEL_PATH, limits_df, target_folder
                    )
                    if path:
                        plot_paths[ch_num] = path

                if plot_paths:
                    generate_psf_report(new_data, plot_paths, limits_df, target_folder)
                else:
                    print('No plots generated — report will not be created.')
            else:
                print('No data extracted.')

    except SystemExit:
        raise
    except Exception as exc:
        import traceback
        print(f'\nUnexpected error: {exc}')
        traceback.print_exc()

    input('\nPress Enter to exit …')
