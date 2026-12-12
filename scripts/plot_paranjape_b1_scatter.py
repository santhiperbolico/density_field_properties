#!/usr/bin/env python
"""
Scatter plot of halo mass vs Paranjape (HALOSCOPE) linear bias b1.

Loads paths from a Haloscope pipeline JSON (``config/pipeline_haloscope_template.json``
shape), reads the LR preprocessed Parquet and FastPM CIC density grid, computes
per-halo b1 with the k^3-weighted ``<P_hm>/<P_mm>`` estimator, and writes a mass--b1
scatter figure.

Examples (repository root):

    PYTHONPATH=src python scripts/plot_paranjape_b1_scatter.py \\
        --config config/pipeline_haloscope_subbox_0_200_local.json

    PYTHONPATH=src python scripts/plot_paranjape_b1_scatter.py \\
        --config config/pipeline_haloscope_template.json \\
        --max-halos 5000
"""

import argparse
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.fft import rfftn
from tqdm import tqdm

from density_field_properties.environment_properties.cic.cic_deposit import (
    delta_field_from_saved_cic,
)
from density_field_properties.pipelines.config import (
    DEFAULT_PIPELINE_CONFIG,
    PIPELINE_TARGET_FASTPM,
    HaloscopeEnrichmentConfig,
    load_haloscope_enrichment_config,
    resolve_fastpm_boxsize_mpc_h,
    tidal_target_by_name,
)
from density_field_properties.pipelines.run_defaults import (
    default_fastpm_saved_cic_density_paths,
)
from density_field_properties.pipelines.tidal_anisotropy_run import (
    try_resolve_work_dir_cic_density_paths,
)

DEFAULT_K_MAX_H_MPC = 0.1
DEFAULT_MAX_HALOS: int | None = None
DEFAULT_HALO_BATCH_SIZE = 64
DEFAULT_PLOT_MAX_POINTS = 25_000
DEFAULT_RANDOM_SEED = 0
DEFAULT_LOG_LEVEL = "INFO"
DEFAULT_OUTPUT_FILENAME = "paranjape_b1_vs_mass.png"

SMALL_POWER = 1e-30
DEFAULT_K_BINS_H_MPC = np.array([0.02, 0.04, 0.06, 0.08, 0.10])


@dataclass(frozen=True)
class ParanjapeScatterRunSettings:
    """
    Run settings resolved from a Haloscope pipeline config and CLI overrides.
    """

    parquet_path: Path
    density_binary_path: Path
    density_info_path: Path
    box_size_mpc_h: float
    mass_column: str
    max_halos: int | None
    output_path: Path


def resolve_repo_root(config: HaloscopeEnrichmentConfig) -> Path:
    """
    Resolve ``general.repo_root`` against the current working directory.

    Parameters
    ----------
    config : HaloscopeEnrichmentConfig
        Loaded pipeline configuration.

    Returns
    -------
    Path
        Absolute repository root.
    """
    root = Path(config.general.repo_root)
    if not root.is_absolute():
        root = (Path.cwd() / root).resolve()
    return root


def resolve_under_repo(repo_root: Path, path: Path) -> Path:
    """
    Resolve a config path relative to ``repo_root`` when needed.

    Parameters
    ----------
    repo_root : Path
        Repository root directory.
    path : Path
        Path from JSON (absolute or relative).

    Returns
    -------
    Path
        Absolute path.
    """
    if path.is_absolute():
        return path
    return (repo_root / path).resolve()


def resolve_lr_parquet_path(config: HaloscopeEnrichmentConfig, repo_root: Path) -> Path:
    """
    LR preprocessed Parquet path under ``general.output_dir``.

    Parameters
    ----------
    config : HaloscopeEnrichmentConfig
        Loaded pipeline configuration.
    repo_root : Path
        Repository root for relative ``output_dir`` values.

    Returns
    -------
    Path
        Absolute path to the FastPM preprocess Parquet file.
    """
    prep = config.pipeline.preprocessing
    output_dir = resolve_under_repo(repo_root, Path(config.general.output_dir))
    return output_dir / prep.lr_parquet_name


def resolve_fastpm_density_paths(
    config: HaloscopeEnrichmentConfig,
    repo_root: Path,
) -> tuple[Path, Path]:
    """
    Resolve FastPM CIC density binary and metadata paths for b1 estimation.

    Uses the FastPM ``environment_features`` target ``work_dir`` when present;
    otherwise falls back to ``run_defaults`` cluster-local paths.

    Parameters
    ----------
    config : HaloscopeEnrichmentConfig
        Loaded pipeline configuration.
    repo_root : Path
        Repository root for relative work directories.

    Returns
    -------
    tuple[Path, Path]
        ``(density_binary, density_info_txt)`` paths.

    Raises
    ------
    FileNotFoundError
        If no density artifact pair can be resolved.
    """
    density_binary_path, density_info_path = default_fastpm_saved_cic_density_paths()
    fastpm_target = tidal_target_by_name(config, PIPELINE_TARGET_FASTPM)
    if fastpm_target is not None and fastpm_target.work_dir is not None:
        work_dir = resolve_under_repo(repo_root, Path(fastpm_target.work_dir))
        resolved = try_resolve_work_dir_cic_density_paths(work_dir)
        if resolved is not None:
            density_binary_path, density_info_path = resolved

    density_binary_path = resolve_under_repo(repo_root, density_binary_path)
    density_info_path = resolve_under_repo(repo_root, density_info_path)
    if not density_binary_path.is_file() or not density_info_path.is_file():
        raise FileNotFoundError(
            "FastPM CIC density artifacts not found: "
            f"{density_binary_path}, {density_info_path}"
        )
    return density_binary_path, density_info_path


def resolve_paranjape_scatter_settings(
    config: HaloscopeEnrichmentConfig,
    *,
    output_path: Path | None = None,
    mass_column: str | None = None,
    max_halos: int | None = None,
) -> ParanjapeScatterRunSettings:
    """
    Build plot run settings from a Haloscope pipeline config.

    Parameters
    ----------
    config : HaloscopeEnrichmentConfig
        Loaded pipeline configuration.
    output_path : Path or None, optional
        Override output PNG path (default: ``output_dir/paranjape_b1_vs_mass.png``).
    mass_column : str or None, optional
        Mass column for the x-axis (default: preprocess correction column).
    max_halos : int or None, optional
        Subsample cap before computing b1 (default: ``max_fastpm_halos`` from config).

    Returns
    -------
    ParanjapeScatterRunSettings
        Resolved paths and sampling limits.
    """
    repo_root = resolve_repo_root(config)
    prep = config.pipeline.preprocessing
    output_dir = resolve_under_repo(repo_root, Path(config.general.output_dir))
    figure_path = output_path
    if figure_path is None:
        figure_path = output_dir / DEFAULT_OUTPUT_FILENAME
    else:
        figure_path = resolve_under_repo(repo_root, figure_path)

    column = mass_column or prep.mass_correction.correction_column
    halo_cap = max_halos
    if halo_cap is None:
        halo_cap = config.max_fastpm_halos

    density_binary_path, density_info_path = resolve_fastpm_density_paths(config, repo_root)
    return ParanjapeScatterRunSettings(
        parquet_path=resolve_lr_parquet_path(config, repo_root),
        density_binary_path=density_binary_path,
        density_info_path=density_info_path,
        box_size_mpc_h=resolve_fastpm_boxsize_mpc_h(config),
        mass_column=column,
        max_halos=halo_cap,
        output_path=figure_path,
    )


def load_data(
    parquet_path: Path,
    density_binary_path: Path,
    density_info_path: Path,
    box_size_mpc_h: float,
    mass_column: str,
    max_halos: int | None,
    random_seed: int,
) -> tuple[pd.DataFrame, np.ndarray, float]:
    """
    Load the halo catalog and matter overdensity field for Paranjape b1.

    Parameters
    ----------
    parquet_path : Path
        Preprocessed halo table (must include ``x``, ``y``, ``z``, and ``mass_column``).
    density_binary_path : Path
        Saved CIC density binary.
    density_info_path : Path
        Metadata file paired with the density binary.
    box_size_mpc_h : float
        Periodic box side length in Mpc/h.
    mass_column : str
        Column used for the scatter-plot x-axis (e.g. ``M200b`` or ``M200b_cal``).
    max_halos : int or None
        Optional random subsample size before b1 (full catalog can be slow).
    random_seed : int
        Seed for reproducible subsampling.

    Returns
    -------
    tuple[pd.DataFrame, np.ndarray, float]
        Halo table, matter ``delta`` grid, and box size.
    """
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Halo parquet not found: {parquet_path}")
    if not density_binary_path.is_file():
        raise FileNotFoundError(f"Density binary not found: {density_binary_path}")
    if not density_info_path.is_file():
        raise FileNotFoundError(f"Density info file not found: {density_info_path}")

    catalog = pd.read_parquet(parquet_path)
    for column in ("x", "y", "z", mass_column):
        if column not in catalog.columns:
            raise ValueError(f"Catalog missing required column: {column}")

    if max_halos is not None and catalog.shape[0] > max_halos:
        catalog = catalog.sample(n=max_halos, random_state=random_seed).reset_index(drop=True)
        logging.info("Subsampled catalog to %d halos (max_halos=%d)", catalog.shape[0], max_halos)

    delta_field = delta_field_from_saved_cic(
        str(density_binary_path),
        str(density_info_path),
        expected_box_size=box_size_mpc_h,
    )
    logging.info(
        "Loaded %d halos and delta grid shape %s",
        catalog.shape[0],
        delta_field.shape,
    )
    return catalog, delta_field, float(box_size_mpc_h)


def catalog_b1_column_v1(  # noqa: C901
    catalog: pd.DataFrame,
    delta_field: np.ndarray,
    box_size_mpc_h: float,
    *,
    k_max_h_mpc: float = 0.1,
    log_k_bin_edges: np.ndarray | None = None,
    deconvolve_cic: bool = True,
    halo_batch_size: int = DEFAULT_HALO_BATCH_SIZE,
) -> pd.Series:
    """
    Deprecated full-grid Paranjape / HALOSCOPE halo-by-halo linear bias b1.

    Do not use in new code. Call ``catalog_b1_column`` instead.

    This version builds CIC phases on the full ``rfftn`` array of shape
    ``(n, n, n/2+1)`` for every halo (eight complex exponentials per mode)
    and then keeps only modes with ``k < k_max``. At ``n = 512`` that grid
    is ~6.7e7 modes, so almost all work is discarded and memory forces a
    batch size of one halo. ``catalog_b1_column`` is algebraically the same
    estimator (k^3-weighted ``<P_hm>/<P_mm>`` in log-k shells, eq. 8). It
    restricts the sum to integer modes with ``|i| <= ceil(k_max / k_f)``,
    factorizes the eight CIC corners into a product of one-dimensional
    two-corner sums, and folds bin averages into a coefficient per mode, so
    each halo is a matrix-vector product (~1e3 operations instead of
    ~1e8-1e9).

    Parameters
    ----------
    catalog : pd.DataFrame
        Halo table with ``x``, ``y``, ``z`` in Mpc/h.
    delta_field : np.ndarray
        Real-space matter overdensity on a cubic CIC grid.
    box_size_mpc_h : float
        Box side length in Mpc/h.
    k_max_h_mpc : float, optional
        Maximum wavenumber in h Mpc^-1.
    log_k_bin_edges : np.ndarray or None, optional
        Custom log-k bin edges; scaled defaults when ``None``.
    deconvolve_cic : bool, optional
        Apply CIC deconvolution to the matter field in Fourier space.
    halo_batch_size : int, optional
        Halos processed per batch to limit memory.

    Returns
    -------
    pd.Series
        Per-halo b1 aligned with ``catalog.index``.
    """
    positions_mpc_h = catalog[["x", "y", "z"]].to_numpy(dtype=np.float64)
    n_grid = delta_field.shape[0]
    if delta_field.shape != (n_grid, n_grid, n_grid):
        raise ValueError("delta_field must be a cubic 3D array")

    bin_edges = log_k_bin_edges
    if bin_edges is None:
        if np.isclose(k_max_h_mpc, DEFAULT_K_BINS_H_MPC[-1]):
            bin_edges = DEFAULT_K_BINS_H_MPC.copy()
        else:
            scale = k_max_h_mpc / DEFAULT_K_BINS_H_MPC[-1]
            bin_edges = DEFAULT_K_BINS_H_MPC * scale
    if bin_edges[-1] > k_max_h_mpc + 1e-12:
        raise ValueError("log_k_bin_edges must not extend beyond k_max_h_mpc")

    volume = box_size_mpc_h**3
    matter_k = rfftn(delta_field) / n_grid**3
    cell = box_size_mpc_h / n_grid
    k1d = 2.0 * np.pi * np.fft.fftfreq(n_grid, d=cell)
    kz1d = 2.0 * np.pi * np.fft.rfftfreq(n_grid, d=cell)
    kx = k1d.reshape(-1, 1, 1)
    ky = k1d.reshape(1, -1, 1)
    kz = kz1d.reshape(1, 1, -1)
    k_mag = np.sqrt(kx**2 + ky**2 + kz**2)

    if deconvolve_cic:
        factor = box_size_mpc_h / (2.0 * np.pi * n_grid)
        window = (np.sinc(kx * factor) * np.sinc(ky * factor) * np.sinc(kz * factor)) ** 2
        matter_k = matter_k / window

    k_mask_shell = (k_mag >= bin_edges[0]) & (k_mag <= bin_edges[-1]) & (k_mag > 0.0)
    if not np.any(k_mask_shell):
        raise ValueError("No modes in the requested k range; increase n_grid or k_max.")

    flat_mask = k_mask_shell.ravel()
    k_flat = k_mag.ravel()[flat_mask]
    matter_flat = matter_k.ravel()[flat_mask]
    p_mm_flat = (np.abs(matter_flat) ** 2) * volume

    n_bins = len(bin_edges) - 1
    k_centers = np.sqrt(bin_edges[1:] * bin_edges[:-1])
    shell_weights = k_centers**3

    n_halos = positions_mpc_h.shape[0]
    bias = np.zeros(n_halos, dtype=np.float64)
    dx = box_size_mpc_h / n_grid

    modes_per_halo = n_grid * n_grid * (n_grid // 2 + 1)
    bytes_per_halo = modes_per_halo * 16
    max_batch_by_memory = max(1, int(2_000_000_000 / bytes_per_halo))
    if halo_batch_size > max_batch_by_memory:
        logging.warning(
            "Reducing halo_batch_size from %d to %d for n_grid=%d",
            halo_batch_size,
            max_batch_by_memory,
            n_grid,
        )
        halo_batch_size = max_batch_by_memory

    for start in tqdm(
        range(0, n_halos, halo_batch_size),
        desc="catalog_b1_column_v1",
        unit="batch",
    ):
        end = min(start + halo_batch_size, n_halos)
        batch_positions = positions_mpc_h[start:end]
        x = batch_positions[:, 0]
        y = batch_positions[:, 1]
        z = batch_positions[:, 2]
        i_cell = np.mod(np.floor(x / dx).astype(int), n_grid)
        j_cell = np.mod(np.floor(y / dx).astype(int), n_grid)
        k_cell = np.mod(np.floor(z / dx).astype(int), n_grid)
        dx_frac = x - i_cell * dx
        dy_frac = y - j_cell * dx
        dz_frac = z - k_cell * dx

        batch_size = end - start
        deltak = np.zeros((batch_size, n_grid, n_grid, n_grid // 2 + 1), dtype=np.complex128)
        for corner in range(8):
            di = corner % 2
            dj = (corner // 2) % 2
            dk = corner // 4
            weight = (
                (dx_frac if di else dx - dx_frac)
                * (dy_frac if dj else dx - dy_frac)
                * (dz_frac if dk else dx - dz_frac)
            ) / dx**3
            corner_x = np.mod(i_cell + di, n_grid) * dx
            corner_y = np.mod(j_cell + dj, n_grid) * dx
            corner_z = np.mod(k_cell + dk, n_grid) * dx
            phase = np.exp(
                -1j
                * (
                    kx * corner_x.reshape(-1, 1, 1, 1)
                    + ky * corner_y.reshape(-1, 1, 1, 1)
                    + kz * corner_z.reshape(-1, 1, 1, 1)
                )
            )
            deltak += weight.reshape(-1, 1, 1, 1) * phase

        p_hm = deltak * np.conj(matter_k) * volume
        p_hm_flat = p_hm.reshape(batch_size, -1)[:, flat_mask].real

        ratios = []
        used_weights = []
        for bin_index in range(n_bins):
            in_bin = (k_flat >= bin_edges[bin_index]) & (k_flat < bin_edges[bin_index + 1])
            if not np.any(in_bin):
                continue
            phm_mean = p_hm_flat[:, in_bin].mean(axis=1)
            pmm_mean = float(p_mm_flat[in_bin].mean())
            ratios.append(phm_mean / (pmm_mean + SMALL_POWER))
            used_weights.append(shell_weights[bin_index])
        if not ratios:
            raise ValueError("No Fourier modes inside log-k bins; check n_grid and k_max.")
        ratio_stack = np.stack(ratios, axis=1)
        weight_array = np.asarray(used_weights, dtype=np.float64)
        bias[start:end] = (ratio_stack * weight_array).sum(axis=1) / weight_array.sum()

    return pd.Series(bias, index=catalog.index, name="b1")


def catalog_b1_column(
    catalog: pd.DataFrame,
    delta_field: np.ndarray,
    box_size_mpc_h: float,
    *,
    k_max_h_mpc: float = 0.1,
    log_k_bin_edges: np.ndarray | None = None,
    deconvolve_cic: bool = True,
    halo_batch_size: int = DEFAULT_HALO_BATCH_SIZE,
) -> pd.Series:
    """
    Paranjape / HALOSCOPE halo-by-halo linear bias b1 for every catalog row.

    Low-k estimator: in each log-k shell average ``P_hm`` and ``P_mm``, form
    the ratio, then combine shells with weights proportional to k^3 (eq. 8).
    Algebraically the same as ``catalog_b1_column_v1``, but only integer
    Fourier modes with ``k < k_max`` are kept, CIC phases are factorized per
    axis, and bin weights are folded into one coefficient per mode.

    Parameters
    ----------
    catalog : pd.DataFrame
        Halo table with ``x``, ``y``, ``z`` in Mpc/h.
    delta_field : np.ndarray
        Real-space matter overdensity on a cubic CIC grid.
    box_size_mpc_h : float
        Box side length in Mpc/h.
    k_max_h_mpc : float, optional
        Maximum wavenumber in h Mpc^-1.
    log_k_bin_edges : np.ndarray or None, optional
        Custom log-k bin edges; scaled defaults when ``None``.
    deconvolve_cic : bool, optional
        Apply CIC deconvolution to the matter field in Fourier space.
    halo_batch_size : int, optional
        Halos processed per batch to limit memory.

    Returns
    -------
    pd.Series
        Per-halo b1 aligned with ``catalog.index``.

    Raises
    ------
    ValueError
        If ``delta_field`` is not cubic, bin edges exceed ``k_max_h_mpc``,
        the k range reaches Nyquist, or no modes fall in the requested bins.
    """
    positions = np.mod(catalog[["x", "y", "z"]].to_numpy(dtype=np.float64), box_size_mpc_h)
    n_grid = delta_field.shape[0]
    if delta_field.shape != (n_grid, n_grid, n_grid):
        raise ValueError("delta_field must be a cubic 3D array")

    # Log-k bin edges, same convention as catalog_b1_column_v1.
    bin_edges = log_k_bin_edges
    if bin_edges is None:
        if np.isclose(k_max_h_mpc, DEFAULT_K_BINS_H_MPC[-1]):
            bin_edges = DEFAULT_K_BINS_H_MPC.copy()
        else:
            bin_edges = DEFAULT_K_BINS_H_MPC * (k_max_h_mpc / DEFAULT_K_BINS_H_MPC[-1])
    if bin_edges[-1] > k_max_h_mpc + 1e-12:
        raise ValueError("log_k_bin_edges must not extend beyond k_max_h_mpc")
    n_bins = len(bin_edges) - 1

    volume = box_size_mpc_h**3
    dx = box_size_mpc_h / n_grid
    k_f = 2.0 * np.pi / box_size_mpc_h

    # Integer candidate modes in the rfftn half-space (iz >= 0).
    i_max = int(np.ceil(bin_edges[-1] / k_f))
    if i_max >= n_grid // 2:
        raise ValueError("k range reaches the Nyquist frequency; increase n_grid")
    i_xy = np.arange(-i_max, i_max + 1)
    i_z = np.arange(0, i_max + 1)
    ix, iy, iz = (a.ravel() for a in np.meshgrid(i_xy, i_xy, i_z, indexing="ij"))
    k_mag = k_f * np.sqrt(ix**2 + iy**2 + iz**2)

    # Half-open bins [edge_i, edge_i+1).
    bin_id = np.digitize(k_mag, bin_edges) - 1
    keep = (k_mag > 0.0) & (bin_id >= 0) & (bin_id < n_bins)
    if not keep.any():
        raise ValueError("No modes in the requested k range; increase n_grid or k_max.")
    ix, iy, iz, bin_id = ix[keep], iy[keep], iz[keep], bin_id[keep]

    matter_k = rfftn(delta_field) / n_grid**3
    m = matter_k[ix % n_grid, iy % n_grid, iz]
    del matter_k
    if deconvolve_cic:
        # CIC window: k * dx / (2 * pi) = i / n.
        m = m / (np.sinc(ix / n_grid) * np.sinc(iy / n_grid) * np.sinc(iz / n_grid)) ** 2
    p_mm = np.abs(m) ** 2 * volume

    # Per-bin statistics and one coefficient per mode (independent of halo).
    counts = np.bincount(bin_id, minlength=n_bins)
    pmm_bin = np.bincount(bin_id, weights=p_mm, minlength=n_bins) / np.maximum(counts, 1)
    k_centers = np.sqrt(bin_edges[1:] * bin_edges[:-1])
    w_bin = np.where(counts > 0, k_centers**3, 0.0)
    coef = (
        volume
        * np.conj(m)
        * w_bin[bin_id]
        / (w_bin.sum() * counts[bin_id] * (pmm_bin[bin_id] + SMALL_POWER))
    )

    # CIC phase per axis: weighted sum of the two cell corners.
    def axis_factor(coord: np.ndarray, i_vals: np.ndarray) -> np.ndarray:
        u = coord / dx
        cell = np.floor(u)
        frac = (u - cell)[:, None]
        ph0 = np.exp(-2j * np.pi * np.outer(cell, i_vals) / n_grid)
        ph1 = ph0 * np.exp(-2j * np.pi * i_vals / n_grid)[None, :]
        return (1.0 - frac) * ph0 + frac * ph1

    n_halos = positions.shape[0]
    bias = np.empty(n_halos, dtype=np.float64)
    for start in tqdm(
        range(0, n_halos, halo_batch_size),
        desc="catalog_b1_column",
        unit="batch",
    ):
        end = min(start + halo_batch_size, n_halos)
        pos = positions[start:end]
        s = (
            axis_factor(pos[:, 0], i_xy)[:, ix + i_max]
            * axis_factor(pos[:, 1], i_xy)[:, iy + i_max]
            * axis_factor(pos[:, 2], i_z)[:, iz]
        )
        # s has shape (batch, n_modes), complex.
        bias[start:end] = (s @ coef).real

    return pd.Series(bias, index=catalog.index, name="b1")


def paranjape_b1_for_halo(
    halo: pd.Series,
    delta_field: np.ndarray,
    box_size_mpc_h: float,
    **kwargs,
) -> float:
    """
    Paranjape b1 for a single halo (one catalog row).

    Parameters
    ----------
    halo : pd.Series
        Row with ``x``, ``y``, ``z`` in Mpc/h.
    delta_field : np.ndarray
        Matter overdensity grid used by the catalog estimator.
    box_size_mpc_h : float
        Box size in Mpc/h.
    **kwargs
        Forwarded to ``catalog_b1_column`` (e.g. ``k_max_h_mpc``).

    Returns
    -------
    float
        Scalar b1 for ``halo``.
    """
    one_row = halo.to_frame().T
    return float(catalog_b1_column(one_row, delta_field, box_size_mpc_h, **kwargs).iloc[0])


def plot_mass_b1_scatter(
    catalog: pd.DataFrame,
    b1: pd.Series,
    mass_column: str,
    output_path: Path,
    *,
    plot_max_points: int = DEFAULT_PLOT_MAX_POINTS,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> None:
    """
    Save a scatter plot of log10 halo mass vs Paranjape b1.

    Parameters
    ----------
    catalog : pd.DataFrame
        Halo table containing ``mass_column``.
    b1 : pd.Series
        Per-halo bias aligned with ``catalog``.
    mass_column : str
        Mass column for the horizontal axis.
    output_path : Path
        Output PNG path (parent directories are created).
    plot_max_points : int, optional
        Cap plotted points for readability (does not affect computed b1).
    random_seed : int, optional
        Seed used when downsampling points for the figure.
    """
    masses = catalog[mass_column].to_numpy(dtype=np.float64)
    bias = b1.to_numpy(dtype=np.float64)
    finite = np.isfinite(masses) & (masses > 0.0) & np.isfinite(bias)
    masses = masses[finite]
    bias = bias[finite]
    if masses.size == 0:
        raise ValueError("No finite (mass, b1) pairs to plot.")

    if masses.size > plot_max_points:
        rng = np.random.default_rng(random_seed)
        pick = rng.choice(masses.size, size=plot_max_points, replace=False)
        masses = masses[pick]
        bias = bias[pick]

    log_mass = np.log10(masses)
    fig, axis = plt.subplots(figsize=(7.0, 5.0))
    axis.scatter(
        log_mass,
        bias,
        s=4.0,
        alpha=0.25,
        rasterized=True,
        c="C0",
        edgecolors="none",
    )
    axis.set_xlabel(r"$\log_{{10}}(M_{{200b}}\,/\,(M_\odot\,h^{{-1}}))$")
    axis.set_ylabel(r"Paranjape $b_1$ (halo-by-halo)")
    axis.set_title("Halo mass vs linear bias")
    axis.grid(True, alpha=0.3)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logging.info("Wrote scatter plot to %s", output_path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """
    Parse command-line options for the Paranjape b1 scatter script.

    Parameters
    ----------
    argv : list[str] or None, optional
        Arguments without the program name (default: ``sys.argv[1:]``).

    Returns
    -------
    argparse.Namespace
        Parsed CLI options.
    """
    parser = argparse.ArgumentParser(
        description="Plot halo mass vs Paranjape b1 from a Haloscope pipeline config."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_PIPELINE_CONFIG,
        help=f"Haloscope pipeline JSON (default: {DEFAULT_PIPELINE_CONFIG}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output PNG path (default: <output_dir>/paranjape_b1_vs_mass.png).",
    )
    parser.add_argument(
        "--mass-column",
        default=None,
        help="Mass column for x-axis (default: preprocess correction_column).",
    )
    parser.add_argument(
        "--max-halos",
        type=int,
        default=None,
        help="Subsample halos before b1 (default: preprocessing.sample.max_fastpm_halos).",
    )
    parser.add_argument(
        "--k-max",
        type=float,
        default=DEFAULT_K_MAX_H_MPC,
        help=f"Maximum k in h/Mpc (default: {DEFAULT_K_MAX_H_MPC}).",
    )
    parser.add_argument(
        "--halo-batch-size",
        type=int,
        default=DEFAULT_HALO_BATCH_SIZE,
        help=f"Halo batch size for FFT deposition (default: {DEFAULT_HALO_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--plot-max-points",
        type=int,
        default=DEFAULT_PLOT_MAX_POINTS,
        help=f"Max points drawn in the figure (default: {DEFAULT_PLOT_MAX_POINTS}).",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help=f"Random seed for subsampling (default: {DEFAULT_RANDOM_SEED}).",
    )
    parser.add_argument(
        "--log-level",
        default=DEFAULT_LOG_LEVEL,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help=f"Logging level (default: {DEFAULT_LOG_LEVEL}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """
    Load pipeline config, compute per-halo b1, and write the scatter figure.

    Parameters
    ----------
    argv : list[str] or None, optional
        Command-line arguments without the program name.

    Returns
    -------
    int
        Process exit code (0 on success).
    """
    args = parse_args(argv)

    config_path = args.config
    if not config_path.is_file():
        raise FileNotFoundError(f"Haloscope run config not found: {config_path}")

    config = load_haloscope_enrichment_config(config_path)
    settings = resolve_paranjape_scatter_settings(
        config,
        output_path=args.output,
        mass_column=args.mass_column,
        max_halos=args.max_halos,
    )

    logging.info("Config: %s", config_path)
    logging.info("LR Parquet: %s", settings.parquet_path)
    logging.info("Density: %s", settings.density_binary_path)
    logging.info("Box size (Mpc/h): %.4g", settings.box_size_mpc_h)
    logging.info("Mass column: %s", settings.mass_column)

    catalog, delta_field, box_size = load_data(
        settings.parquet_path,
        settings.density_binary_path,
        settings.density_info_path,
        settings.box_size_mpc_h,
        settings.mass_column,
        settings.max_halos,
        args.random_seed,
    )
    b1 = catalog_b1_column(
        catalog,
        delta_field,
        box_size,
        k_max_h_mpc=args.k_max,
        halo_batch_size=args.halo_batch_size,
    )
    catalog = catalog.assign(b1=b1)
    plot_mass_b1_scatter(
        catalog,
        b1,
        settings.mass_column,
        settings.output_path,
        plot_max_points=args.plot_max_points,
        random_seed=args.random_seed,
    )
    return 0


if __name__ == "__main__":
    root = logging.getLogger()
    root.setLevel(os.environ.get("LOGLEVEL", "INFO"))
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] [%(asctime)s] %(message)s")
    raise SystemExit(main())
