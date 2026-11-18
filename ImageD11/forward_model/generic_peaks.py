# -*- coding: utf-8 -*-
"""
Segmentation, connected-component labelling and cross-frame merging of
diffraction peaks for HDF5 image stacks that were **not** acquired at ID11.

Why this module
---------------
The two S3DXRD notebooks in this repository start from a ``DataSet`` object
that knows how to find ID11 master files, Eiger/Frelon detector names, scan
numbers, motors, monitors and so on::

    ImageD11/nbGui/S3DXRD/0_segment_and_label.ipynb   # ID11 / Lima pipeline
    ImageD11/nbGui/S3DXRD/0_segment_frelon.ipynb      # Frelon-ish variant

Neither can be pointed at "some HDF5 file with a stack of detector images".
This module keeps the *algorithms* exactly as the notebooks run them, but takes
the acquisition details (HDF5 key + slice, detector calibration, per-frame
omega) from the caller instead of from an ID11 master file.

The three stages, and where each one comes from
-----------------------------------------------
segmentation
    ``0_segment_and_label.ipynb`` cell 15 (``lima_segmenter.setup`` ->
    ``segment_lima`` -> ``reader``/``frmtosparse``) and
    ``0_segment_frelon.ipynb`` cell 12/19 (``options`` -> ``segment_dataset``).
    Implemented here by calling ``ImageD11.sinograms.lima_segmenter.frmtosparse``
    and ``lima_segmenter.clean`` (with ``pixels_in_spot=1``) so that the
    thresholding and the ``top_pixels`` cap are literally the notebook code.

labelling
    ``0_segment_and_label.ipynb`` cell 18 (``assemble_label.main``) and the
    ``clean()`` body it shares with cell 15. The connected components are
    ``ImageD11.sparseframe.sparse_connected_pixels`` (the C routine behind
    ``clean``); blob properties (mass, centroid, bounding box) are
    ``ImageD11.cImageD11.blobproperties`` + ``blob_moments``, which is what
    ``0_segment_frelon.ipynb`` cell 19 gets through
    ``ImageD11.frelon_peaksearch.worker.peaksearch`` and what
    ``ImageD11.sinograms.properties`` uses to build the ``pk2d`` table.

merging
    ``0_segment_and_label.ipynb`` cell 19 (``properties.main(...,
    algorithm='lmlabel')``) merges 2D peaks across frames; the reusable,
    dataset-free implementation of exactly that step is
    ``ImageD11.frelon_peaksearch.do3dmerge`` (called from
    ``0_segment_frelon.ipynb`` cell 19 via ``segment_dataset``). It groups 2D
    peaks whose centres are within ``radius`` pixels on neighbouring omega
    frames using a KD-tree plus connected components, and then averages the
    members weighted by intensity.

Everything that is *not* an algorithm (pixel -> mm, pixel -> two-theta) is
computed with the standard flat-detector relation and is only used for the
calibration metadata written next to the peaks.

Not done on purpose
-------------------
* No detector distortion model (``e2dx``/``e2dy`` splines), no dark/flat
  normalisation, no monitor normalisation: those live in ``DataSet`` and in
  ``frelon_peaksearch.worker`` and need ID11-side files. Pass a pre-corrected
  stack if you need them.
* No geometry conversion to ``tth``/``ds``/``g-vectors`` for indexing: that is
  ``ImageD11.columnfile`` / ``ImageD11.transformer`` territory.
* No 4D merge (``do4dmerge``) -- it needs per-frame ``dty``, which is an ID11
  scan-mode concept. ``merge_peaks`` merges in omega only.

Public API
----------
``DetectorCalibration``   -- distance / beam centre / pixel size / wavelength
``SegmentationOptions``   -- ``cut``, ``pixels_in_spot``, ``howmany``, mask, bg
``H5FrameStack``          -- lazy reader for one HDF5 dataset + frame slice
``segment_frame``         -- stage 1: one frame -> sparse pixels
``label_frame``           -- stage 2: sparse pixels -> labels + blob table
``segment_and_label``     -- stage 1+2 for a whole stack
``merge_peaks``           -- stage 3: cross-frame merging
``process_stack``         -- the whole pipeline in one call
``write_sparse_h5``       -- forward_model/io.py ``read_fsparse`` layout
``write_peaks_h5``        -- companion peak table (single + merged)
``self_test``             -- synthetic-data check, no external files

Command line
------------
``python ImageD11/forward_model/generic_peaks.py --self-test``
``python ImageD11/forward_model/generic_peaks.py --h5 data.h5 --key entry/data
  --slice 0:200 --distance 150 --y0 1033.5 --z0 1080.5 --pixel-size 0.075
  --energy 40 --omega-start 0 --omega-step 0.25 --out peaks.h5``
"""
from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass, field
from typing import Iterable, Iterator, Sequence

import numpy as np

import h5py

from ImageD11 import cImageD11
from ImageD11 import frelon_peaksearch
from ImageD11 import sparseframe
from ImageD11.sinograms import lima_segmenter

__all__ = [
    "DetectorCalibration",
    "SegmentationOptions",
    "H5FrameStack",
    "FrameBlobs",
    "SinglePeaks",
    "MergedPeaks",
    "PeakSegmentation",
    "segment_frame",
    "label_frame",
    "segment_and_label",
    "merge_peaks",
    "process_stack",
    "write_sparse_h5",
    "write_peaks_h5",
    "self_test",
    "main",
]

#: Column names of the single-peak table, in the order used by ``SinglePeaks``.
SINGLE_PEAK_COLUMNS = (
    "frame",      # 0-based frame index in the stack
    "label",      # label id inside that frame (1 .. nlabels)
    "y",          # slow index [pixel], intensity weighted centroid
    "z",          # fast index [pixel], intensity weighted centroid
    "omega",      # rotation angle of the frame [deg]
    "intensity",  # summed pixel intensity ("mass") of the blob
    "npixels",    # number of pixels in the blob
    "y0", "y1",   # bounding box, slow axis [pixel]
    "z0", "z1",   # bounding box, fast axis [pixel]
)

#: ``cImageD11.blobproperties`` columns we copy out, see cImageD11_docstrings.
_BLOB_COLUMNS = {
    "intensity": "s_I",
    "npixels": "s_1",
    "y": "s_raw",
    "z": "f_raw",
    "y0": "bb_mn_s",
    "y1": "bb_mx_s",
    "z0": "bb_mn_f",
    "z1": "bb_mx_f",
}


# ---------------------------------------------------------------------------
# configuration objects
# ---------------------------------------------------------------------------
@dataclass
class DetectorCalibration:
    """Flat-detector calibration, all lengths in millimetres.

    Attributes
    ----------
    distance:
        Sample to detector distance.
    y_center, z_center:
        Beam centre in pixels (slow, fast) -- the ``y0``/``z0`` of the
        notebooks (``center_row``/``center_col`` in ``app.py``-style UIs).
    pixel_size:
        Pixel size in mm. A scalar means square pixels; a ``(y, z)`` pair is
        accepted for anisotropic detectors.
    wavelength:
        Wavelength in Angstrom. Either this or ``energy_kev`` is enough.
    energy_kev:
        Photon energy in keV; converted to a wavelength when ``wavelength`` is
        not given.
    name:
        Free-form detector label, used in the HDF5 group names.
    """

    distance: float
    y_center: float
    z_center: float
    pixel_size: float | Sequence[float] = 0.075
    wavelength: float | None = None
    energy_kev: float | None = None
    name: str = "generic"

    # -- derived quantities -------------------------------------------------
    @property
    def pixel_size_yz(self) -> tuple[float, float]:
        """Pixel size as ``(y, z)`` in mm."""
        if np.isscalar(self.pixel_size):
            return float(self.pixel_size), float(self.pixel_size)
        py, pz = self.pixel_size
        return float(py), float(pz)

    @property
    def wavelength_angstrom(self) -> float:
        """Wavelength in Angstrom (``energy_kev`` converted if needed)."""
        if self.wavelength is not None:
            return float(self.wavelength)
        if self.energy_kev is not None:
            return 12.398419843320026 / float(self.energy_kev)
        raise ValueError("DetectorCalibration needs wavelength or energy_kev")

    def radius_mm(self, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Distance of ``(y, z)`` pixels from the beam centre, in mm."""
        py, pz = self.pixel_size_yz
        dy = (np.asarray(y, dtype=float) - self.y_center) * py
        dz = (np.asarray(z, dtype=float) - self.z_center) * pz
        return np.hypot(dy, dz)

    def two_theta_deg(self, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Two-theta [deg] of ``(y, z)`` pixels, flat detector approximation."""
        return np.degrees(np.arctan2(self.radius_mm(y, z), float(self.distance)))

    def as_dict(self) -> dict:
        """Plain mapping, handy for HDF5 attributes."""
        return {
            "name": self.name,
            "distance": float(self.distance),
            "y_center": float(self.y_center),
            "z_center": float(self.z_center),
            "pixel_size_y": self.pixel_size_yz[0],
            "pixel_size_z": self.pixel_size_yz[1],
            "wavelength": float(self.wavelength_angstrom),
            "energy_kev": float(self.energy_kev) if self.energy_kev else float(
                "nan"),
        }


@dataclass
class SegmentationOptions:
    """Parameters handed to the notebook segmentation code.

    Attributes
    ----------
    cut:
        First-pass threshold: pixels with ``image * mask > cut`` are kept
        (``lima_segmenter.select``).
    pixels_in_spot:
        Minimum number of pixels a connected component needs to survive;
        ``0_segment_and_label.ipynb`` cell 1 uses ``3``.
    howmany:
        Cap on pixels kept per frame; when exceeded,
        ``lima_segmenter.top_pixels`` raises the threshold in ``2**i`` steps
        (same as the notebooks).
    mask:
        2D array, **1 = usable pixel**, 0 = ignore. ``None`` means "all usable".
        Note this is the convention ``lima_segmenter.SegmenterOptions.setup``
        produces internally (``1 - edf_mask``) and what
        ``select``/``frmtosparse`` expect.
    bg:
        Optional 2D background image subtracted before thresholding, exactly as
        ``reader()`` does in ``lima_segmenter``.
    """

    cut: float = 1.0
    pixels_in_spot: int = 3
    howmany: int = 100000
    mask: np.ndarray | None = None
    bg: np.ndarray | None = None

    def validated(self) -> "SegmentationOptions":
        """Return a copy with scalar types normalised and the mask checked."""
        mask = None if self.mask is None else np.ascontiguousarray(
            np.asarray(self.mask).astype(np.uint8))
        if mask is not None:
            if mask.ndim != 2:
                raise ValueError("SegmentationOptions.mask must be 2D")
            if mask.max() > 1:
                # accept True/False-ish input but refuse ambiguous masks
                mask = (mask != 0).astype(np.uint8)
        bg = None if self.bg is None else np.asarray(self.bg, dtype=np.float32)
        if bg is not None and bg.ndim != 2:
            raise ValueError("SegmentationOptions.bg must be 2D")
        return SegmentationOptions(
            cut=float(self.cut),
            pixels_in_spot=int(self.pixels_in_spot),
            howmany=int(self.howmany),
            mask=mask,
            bg=bg,
        )


# ---------------------------------------------------------------------------
# HDF5 input
# ---------------------------------------------------------------------------
def _parse_slice(spec: str | slice | None) -> slice:
    """Turn ``"start:stop:step"`` (any part optional) into a ``slice``."""
    if spec is None:
        return slice(None)
    if isinstance(spec, slice):
        return spec
    parts = str(spec).split(":")
    if len(parts) > 3:
        raise ValueError(f"cannot parse frame slice {spec!r}")
    values = [int(p) if p.strip() else None for p in parts]
    while len(values) < 3:
        values.append(None)
    return slice(*values)


class H5FrameStack:
    """Lazy reader for a stack of detector images stored in one HDF5 dataset.

    The caller decides where the images live::

        stack = H5FrameStack("scan.h5", "entry/instrument/detector/data",
                             frame_slice="0:500:2")

    Parameters
    ----------
    filename:
        Path of the HDF5 file.
    key:
        HDF5 path of a 3D dataset ``(nframes, slow, fast)``.
    frame_slice:
        Which frames to use, as a ``slice`` or ``"start:stop:step"`` string.
    """

    def __init__(self, filename: str, key: str,
                 frame_slice: str | slice | None = None):
        self.filename = os.path.abspath(filename)
        self.key = key
        self.frame_slice = _parse_slice(frame_slice)
        self._handle: h5py.File | None = None
        with h5py.File(self.filename, "r") as handle:
            if key not in handle:
                raise KeyError(f"{key!r} not found in {filename!r}")
            dataset = handle[key]
            if dataset.ndim != 3:
                raise ValueError(
                    f"dataset {key!r} has shape {dataset.shape}, expected "
                    "(nframes, slow, fast)")
            # read the metadata while the file handle is still open
            self._shape = dataset.shape
            self._dtype = dataset.dtype

    # -- basic properties ---------------------------------------------------
    @property
    def dataset_shape(self) -> tuple[int, int, int]:
        """Full shape of the underlying dataset."""
        return self._shape

    @property
    def image_shape(self) -> tuple[int, int]:
        """``(slow, fast)`` shape of one frame."""
        return int(self._shape[1]), int(self._shape[2])

    @property
    def dtype(self):
        """Storage dtype of the images."""
        return self._dtype

    def __len__(self) -> int:
        start, stop, step = self.frame_slice.indices(self._shape[0])
        return len(range(start, stop, step))

    def frame_indices(self) -> np.ndarray:
        """The dataset frame indices selected by ``frame_slice``."""
        start, stop, step = self.frame_slice.indices(self._shape[0])
        return np.arange(start, stop, step, dtype=int)

    # -- reading ------------------------------------------------------------
    def _dataset(self) -> h5py.Dataset:
        if self._handle is None:
            self._handle = h5py.File(self.filename, "r")
        return self._handle[self.key]

    def frame(self, index: int) -> np.ndarray:
        """Read frame ``index`` (position inside the slice, not in the file)."""
        dataset = self._dataset()
        file_index = int(self.frame_indices()[index])
        return np.asarray(dataset[file_index])

    def __getitem__(self, index: int) -> np.ndarray:
        return self.frame(index)

    def __iter__(self) -> Iterator[np.ndarray]:
        dataset = self._dataset()
        for file_index in self.frame_indices():
            yield np.asarray(dataset[int(file_index)])

    def close(self) -> None:
        """Close the file handle, if it was opened."""
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __enter__(self) -> "H5FrameStack":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def __repr__(self) -> str:
        return (f"H5FrameStack({self.filename!r}, key={self.key!r}, "
                f"shape={self._shape}, slice={self.frame_slice})")


# ---------------------------------------------------------------------------
# stage 1: segmentation
# ---------------------------------------------------------------------------
def segment_frame(image: np.ndarray, options: SegmentationOptions
                  ) -> "sparseframe.sparse_frame | None":
    """Threshold one frame and reduce it to a sparse pixel list.

    This is the ``reader()``/``clean()`` step of
    ``lima_segmenter.py`` (``0_segment_and_label.ipynb`` cell 15) with
    ``pixels_in_spot=1``, i.e. only the *segmentation* half: connected
    components are left to :func:`label_frame` so that the two stages can be
    called (and inspected) separately.

    Parameters
    ----------
    image:
        2D detector image.
    options:
        :class:`SegmentationOptions`; ``mask`` and ``bg`` are applied here.

    Returns
    -------
    ``ImageD11.sparseframe.sparse_frame`` or ``None``
        Pixel list with the ``"intensity"`` array filled, or ``None`` when the
        frame has no pixel above ``cut``.
    """
    image = np.asarray(image)
    if image.ndim != 2:
        raise ValueError(f"expected a 2D frame, got shape {image.shape}")

    if options.mask is not None and options.mask.dtype != np.uint8:
        # callers reuse the validated object, so this copy happens once
        options = options.validated()
    shape = image.shape
    mask = options.mask
    if mask is None:
        mask = np.ones(shape, np.uint8)
    elif mask.shape != shape:
        raise ValueError(
            f"mask shape {mask.shape} does not match frame shape {shape}")

    # Reuse the notebook options object so that ``clean``/``top_pixels`` see
    # exactly the fields they expect (thresholds, howmany, mask).
    notebook_options = lima_segmenter.SegmenterOptions(
        cut=options.cut,
        howmany=options.howmany,
        pixels_in_spot=1,  # labelling happens in label_frame()
    )
    notebook_options.setup()          # builds .thresholds from .cut
    notebook_options.mask = mask

    working = image.astype(np.float32, copy=False)
    if options.bg is not None:
        working = working - options.bg

    # Same two calls as lima_segmenter.reader(), see 0_segment_and_label.ipynb
    # cell 15 and forward_projector.reader_frms.
    to_sparse = lima_segmenter.frmtosparse(mask, working.dtype)
    nnz, row, col, val = to_sparse(working, notebook_options.cut)
    sparse = lima_segmenter.clean(nnz, row, col, val, notebook_options)
    if sparse is None:
        return None

    # ``frmtosparse`` recycles its buffers between frames; detach before the
    # caller stores the result for a later labelling pass.
    sparse.row = sparse.row.copy()
    sparse.col = sparse.col.copy()
    sparse.pixels["intensity"] = sparse.pixels["intensity"].copy()
    return sparse


# ---------------------------------------------------------------------------
# stage 2: labelling
# ---------------------------------------------------------------------------
@dataclass
class FrameBlobs:
    """Labelled blobs of a single frame.

    Attributes
    ----------
    frame:
        0-based index inside the analysed stack.
    omega:
        Rotation angle of this frame [deg].
    labels:
        Dense 2D ``int32`` image with ``1 .. nlabels`` on blob pixels and 0
        elsewhere (the "labelled blob image").
    peaks:
        Mapping of :data:`SINGLE_PEAK_COLUMNS` to 1D arrays, one entry per blob.
    """

    frame: int
    omega: float
    labels: np.ndarray
    peaks: dict[str, np.ndarray] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(len(self.peaks["y"])) if "y" in self.peaks else 0

    @property
    def nlabels(self) -> int:
        """Number of blobs kept on this frame."""
        return len(self)


def _empty_frame_blobs(frame: int, omega: float,
                       shape: tuple[int, int]) -> FrameBlobs:
    empty = {name: np.zeros(0, dtype=np.int32 if name in ("label", "npixels")
                            else float) for name in SINGLE_PEAK_COLUMNS}
    empty["frame"] = np.full(0, frame, dtype=int)
    empty["omega"] = np.full(0, omega, dtype=float)
    return FrameBlobs(frame=frame, omega=float(omega),
                      labels=np.zeros(shape, np.int32), peaks=empty)


def label_frame(sparse: "sparseframe.sparse_frame | None",
                image: np.ndarray,
                omega: float = 0.0,
                min_pixels: int = 3,
                frame: int = 0) -> FrameBlobs:
    """Group segmented pixels into blobs and measure every blob.

    Connected components come from
    ``ImageD11.sparseframe.sparse_connected_pixels`` -- the same C routine that
    ``lima_segmenter.clean()`` uses in ``0_segment_and_label.ipynb`` cell 15 --
    and blob properties from ``cImageD11.blobproperties``/``blob_moments``,
    i.e. the same two calls that produce the peak table in
    ``0_segment_frelon.ipynb`` cell 19 and ``ImageD11.sinograms.properties``.

    Parameters
    ----------
    sparse:
        Output of :func:`segment_frame` (``None`` and empty frames allowed).
    image:
        The frame the pixels came from; used for the summed intensities.
    omega:
        Rotation angle of this frame, stored in the ``o_raw`` column.
    min_pixels:
        Minimum blob size; ``SegmentationOptions.pixels_in_spot``.
    frame:
        Frame index recorded in the table.

    Returns
    -------
    :class:`FrameBlobs`
        Labelled image plus the single-peak table of that frame.
    """
    image = np.asarray(image)
    shape = image.shape
    if sparse is None or sparse.nnz == 0:
        return _empty_frame_blobs(frame, omega, shape)

    # ``clean`` labels a float32 copy of the intensities; keep that convention.
    sparse.set_pixels("f32", sparse.pixels["intensity"].astype(np.float32))
    nblobs = sparseframe.sparse_connected_pixels(
        sparse, data_name="f32", label_name="cp", threshold=0.0)
    if nblobs <= 0:
        return _empty_frame_blobs(frame, omega, shape)

    component = sparse.pixels["cp"]
    counts = np.bincount(component, minlength=nblobs + 1)
    keep = counts[component] >= max(1, int(min_pixels))
    if not keep.any():
        return _empty_frame_blobs(frame, omega, shape)

    # Re-number the surviving components 1..n so that blobproperties sees a
    # contiguous label range (it indexes its result matrix by label).
    _, inverse = np.unique(component[keep], return_inverse=True)
    labels = np.zeros(shape, np.int32)
    labels[sparse.row[keep], sparse.col[keep]] = (inverse + 1).astype(np.int32)

    nkeep = int(labels.max())
    blobs = cImageD11.blobproperties(
        image.astype(np.float32, copy=False), labels, nkeep,
        omega=float(omega))
    cImageD11.blob_moments(blobs)

    table = {name: blobs[:, getattr(cImageD11, column)].copy()
             for name, column in _BLOB_COLUMNS.items()}
    table["label"] = np.arange(1, nkeep + 1, dtype=np.int32)
    table["frame"] = np.full(nkeep, int(frame), dtype=int)
    table["omega"] = np.full(nkeep, float(omega), dtype=float)
    return FrameBlobs(frame=int(frame), omega=float(omega),
                      labels=labels, peaks=table)


# ---------------------------------------------------------------------------
# aggregate containers
# ---------------------------------------------------------------------------
@dataclass
class SinglePeaks:
    """All 2D peaks of a stack, one row per blob.

    Every attribute is a 1D array of length :attr:`n`, in the order of
    :data:`SINGLE_PEAK_COLUMNS`. ``spot3d_id`` is filled by
    :func:`merge_peaks` and maps each 2D peak to its merged peak.
    """

    frame: np.ndarray
    label: np.ndarray
    y: np.ndarray
    z: np.ndarray
    omega: np.ndarray
    intensity: np.ndarray
    npixels: np.ndarray
    y0: np.ndarray
    y1: np.ndarray
    z0: np.ndarray
    z1: np.ndarray
    spot3d_id: np.ndarray | None = None

    def __len__(self) -> int:
        return int(len(self.y))

    @property
    def n(self) -> int:
        """Number of 2D peaks."""
        return len(self)

    def column(self, name: str) -> np.ndarray:
        """One column by name (``SINGLE_PEAK_COLUMNS`` or ``spot3d_id``)."""
        if name not in SINGLE_PEAK_COLUMNS and name != "spot3d_id":
            raise KeyError(name)
        value = getattr(self, name, None)
        if value is None:
            raise KeyError(f"column {name!r} is not populated yet")
        return value

    def as_dict(self) -> dict[str, np.ndarray]:
        """All populated columns as a mapping."""
        out = {name: getattr(self, name) for name in SINGLE_PEAK_COLUMNS}
        if self.spot3d_id is not None:
            out["spot3d_id"] = self.spot3d_id
        return out

    @classmethod
    def from_frames(cls, frames: Sequence[FrameBlobs]) -> "SinglePeaks":
        """Concatenate the per-frame tables into one flat table."""
        if not frames:
            empty = np.zeros(0, dtype=float)
            return cls(empty, np.zeros(0, np.int32), *(empty for _ in range(9)))
        columns = {
            name: np.concatenate([f.peaks[name] for f in frames])
            for name in SINGLE_PEAK_COLUMNS
        }
        return cls(
            frame=columns["frame"].astype(int),
            label=columns["label"].astype(np.int32),
            y=columns["y"].astype(float),
            z=columns["z"].astype(float),
            omega=columns["omega"].astype(float),
            intensity=columns["intensity"].astype(float),
            npixels=columns["npixels"].astype(int),
            y0=columns["y0"].astype(float),
            y1=columns["y1"].astype(float),
            z0=columns["z0"].astype(float),
            z1=columns["z1"].astype(float),
        )


@dataclass
class MergedPeaks:
    """Peaks after merging 2D blobs across neighbouring frames.

    Attributes
    ----------
    y, z:
        Intensity weighted centroid [pixel] over all merged contributions.
    omega:
        Intensity weighted mean rotation angle [deg].
    intensity:
        Summed intensity ("mass") of the merged peak.
    npixels:
        Total number of pixels merged.
    nmerged:
        How many 2D peaks contributed to each merged peak.
    """

    y: np.ndarray
    z: np.ndarray
    omega: np.ndarray
    intensity: np.ndarray
    npixels: np.ndarray
    nmerged: np.ndarray

    def __len__(self) -> int:
        return int(len(self.y))


@dataclass
class PeakSegmentation:
    """Result of :func:`process_stack`: every stage kept for inspection."""

    calibration: DetectorCalibration
    options: SegmentationOptions
    omega: np.ndarray
    image_shape: tuple[int, int]
    frames: list[FrameBlobs]
    sparse: list["sparseframe.sparse_frame | None"]
    single: SinglePeaks
    merged: MergedPeaks

    def summary(self) -> dict:
        """Small JSON-friendly description of the run."""
        return {
            "detector": self.calibration.name,
            "image_shape": list(self.image_shape),
            "n_frames": int(len(self.frames)),
            "n_single_peaks": int(len(self.single)),
            "n_merged_peaks": int(len(self.merged)),
            "omega": [float(self.omega.min()), float(self.omega.max())]
            if len(self.omega) else [],
            "cut": float(self.options.cut),
            "pixels_in_spot": int(self.options.pixels_in_spot),
        }


# ---------------------------------------------------------------------------
# stage 3: merging
# ---------------------------------------------------------------------------
def merge_peaks(single: SinglePeaks,
                omega_per_frame: Sequence[float],
                radius: float = 1.6) -> MergedPeaks:
    """Merge 2D blobs that overlap across neighbouring frames.

    Wraps ``ImageD11.frelon_peaksearch.do3dmerge`` -- the KD-tree +
    connected-components merge behind ``0_segment_frelon.ipynb`` cell 19 --
    and feeds it the columns that routine expects (``s_raw``, ``f_raw``,
    ``o_raw``, ``s_I``, ``s_1``).

    Parameters
    ----------
    single:
        Table from :func:`label_frame`/:class:`SinglePeaks`.
    omega_per_frame:
        One rotation angle per frame in the stack, ordered by frame index.
    radius:
        Maximum centre distance [pixel] for two blobs to be considered the
        same peak; ``do3dmerge``'s default is 1.6.

    Returns
    -------
    :class:`MergedPeaks`
        Merged peak list; ``single.spot3d_id`` is set as a side effect, exactly
        as ``do3dmerge`` sets ``cf_2d_dict["spot3d_id"]``.
    """
    omega_per_frame = np.asarray(omega_per_frame, dtype=float)
    if len(single) == 0:
        single.spot3d_id = np.zeros(0, np.int32)
        empty = np.zeros(0, dtype=float)
        return MergedPeaks(empty, empty, empty, empty, empty,
                           np.zeros(0, np.int32))

    n_per_frame = np.bincount(single.frame.astype(int),
                              minlength=len(omega_per_frame)).astype(int)

    peaks_2d = {
        "s_raw": single.y.astype(float),
        "f_raw": single.z.astype(float),
        "o_raw": single.omega.astype(float),
        "s_I": single.intensity.astype(float),
        "s_1": single.npixels.astype(float),
    }
    peaks_3d = frelon_peaksearch.do3dmerge(
        peaks_2d, n_per_frame, omega_per_frame, radius=radius)

    spot3d_id = np.asarray(peaks_2d["spot3d_id"]).astype(np.int32)
    single.spot3d_id = spot3d_id
    return MergedPeaks(
        y=np.asarray(peaks_3d["s_raw"], dtype=float),
        z=np.asarray(peaks_3d["f_raw"], dtype=float),
        omega=np.asarray(peaks_3d["omega"], dtype=float),
        intensity=np.asarray(peaks_3d["sum_intensity"], dtype=float),
        npixels=np.asarray(peaks_3d["Number_of_pixels"], dtype=float),
        nmerged=np.bincount(spot3d_id, minlength=len(peaks_3d["s_raw"])),
    )


# ---------------------------------------------------------------------------
# whole pipeline
# ---------------------------------------------------------------------------
def segment_and_label(frames: Iterable[np.ndarray],
                      omega: Sequence[float],
                      options: SegmentationOptions
                      ) -> tuple[list[FrameBlobs],
                                 list["sparseframe.sparse_frame | None"]]:
    """Run stages 1 and 2 over every frame of a stack.

    Parameters
    ----------
    frames:
        Iterable of 2D images (anything :class:`H5FrameStack` yields).
    omega:
        Rotation angle of each frame, same length as ``frames``.
    options:
        :class:`SegmentationOptions`.

    Returns
    -------
    ``(frame_blobs, sparse_frames)``
        Per-frame labels/tables and the intermediate sparse pixel lists (kept
        because :func:`write_sparse_h5` needs them).
    """
    options = options.validated()
    omega = np.asarray(omega, dtype=float)
    blobs: list[FrameBlobs] = []
    sparses: list["sparseframe.sparse_frame | None"] = []
    for index, image in enumerate(frames):
        if index >= len(omega):
            raise ValueError("omega has fewer entries than the frame stack")
        sparse = segment_frame(image, options)
        sparses.append(sparse)
        blobs.append(label_frame(sparse, image, omega=omega[index],
                                 min_pixels=options.pixels_in_spot,
                                 frame=index))
    if len(blobs) != len(omega):
        raise ValueError(
            f"got {len(blobs)} frames but {len(omega)} omega values")
    return blobs, sparses


def process_stack(stack: H5FrameStack,
                  calibration: DetectorCalibration,
                  omega: Sequence[float],
                  options: SegmentationOptions | None = None,
                  radius: float = 1.6) -> PeakSegmentation:
    """Full segmentation -> labelling -> merging run over an HDF5 stack.

    Parameters
    ----------
    stack:
        Reader for the image stack (:class:`H5FrameStack`).
    calibration:
        Detector calibration, carried into the output metadata.
    omega:
        Rotation angle of every frame, in stack order.
    options:
        Segmentation parameters; defaults to :class:`SegmentationOptions`.
    radius:
        Merge radius in pixels, see :func:`merge_peaks`.

    Returns
    -------
    :class:`PeakSegmentation`
    """
    options = (options or SegmentationOptions()).validated()
    omega = np.asarray(omega, dtype=float)
    frames, sparses = segment_and_label(iter(stack), omega, options)
    single = SinglePeaks.from_frames(frames)
    merged = merge_peaks(single, omega, radius=radius)
    return PeakSegmentation(
        calibration=calibration,
        options=options,
        omega=omega,
        image_shape=stack.image_shape,
        frames=frames,
        sparse=sparses,
        single=single,
        merged=merged,
    )


# ---------------------------------------------------------------------------
# stage 4 (optional): HDF5 output following forward_model/io.py
# ---------------------------------------------------------------------------
def write_sparse_h5(segmentation: PeakSegmentation,
                    filename: str,
                    overwrite: bool = True) -> str:
    """Write the sparse pixels in the layout ``io.read_fsparse`` expects.

    The layout is copied from ``forward_projector.segment_frms`` (itself an
    adaptation of ``lima_segmenter.segment_lima``): group
    ``/entry_0000/ESRF-ID11/<detector>/data`` with ``row``, ``col``,
    ``intensity``, ``nnz`` plus the scan motors ``rot``/``rot_center``/``dty``
    and the ``itype``/``nframes``/``shape0``/``shape1``/``npx`` attributes.

    Returns
    -------
    str
        The path written (``filename``).
    """
    if os.path.exists(filename):
        if not overwrite:
            return filename
        os.remove(filename)

    calibration = segmentation.calibration
    group_name = f"/entry_0000/ESRF-ID11/{calibration.name}/data"
    options = {
        "chunks": (10000,),
        "maxshape": (None,),
        "compression": "lzf",
        "shuffle": True,
    }
    nframes = len(segmentation.omega)
    nnz = np.zeros(nframes, np.uint32)
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    values: list[np.ndarray] = []
    itype = np.dtype(np.float32)
    for index, sparse in enumerate(segmentation.sparse):
        if sparse is None or sparse.nnz == 0:
            continue
        nnz[index] = sparse.nnz
        rows.append(sparse.row)
        cols.append(sparse.col)
        values.append(sparse.pixels["intensity"])
        itype = np.result_type(itype, sparse.pixels["intensity"].dtype)

    with h5py.File(filename, "w") as handle:
        group = handle.require_group(group_name)
        group.create_dataset("rot", data=segmentation.omega, dtype="float")
        group.create_dataset("rot_center", data=segmentation.omega,
                             dtype="float")
        group.create_dataset("dty", data=np.zeros(nframes, float),
                             dtype="float")
        row_dataset = group.create_dataset("row", (0,), np.uint16, **options)
        col_dataset = group.create_dataset("col", (0,), np.uint16, **options)
        sig_dataset = group.create_dataset("intensity", (0,), itype, **options)
        group.create_dataset("nnz", data=nnz, dtype=np.uint32)

        npx = 0
        if rows:
            npx = int(sum(len(r) for r in rows))
            row_dataset.resize(npx, axis=0)
            col_dataset.resize(npx, axis=0)
            sig_dataset.resize(npx, axis=0)
            cursor = 0
            for row, col, val in zip(rows, cols, values):
                row_dataset[cursor:cursor + len(row)] = row
                col_dataset[cursor:cursor + len(col)] = col
                sig_dataset[cursor:cursor + len(val)] = val
                cursor += len(val)

        group.attrs["itype"] = itype.name
        group.attrs["nframes"] = nframes
        group.attrs["shape0"] = int(segmentation.image_shape[0])
        group.attrs["shape1"] = int(segmentation.image_shape[1])
        group.attrs["npx"] = npx
    return filename


def write_peaks_h5(segmentation: PeakSegmentation,
                   filename: str,
                   overwrite: bool = True) -> str:
    """Write the single-peak table and the merged peaks to one HDF5 file.

    This is a *companion* to :func:`write_sparse_h5`: the sparse layout above
    is the one ``io.read_fsparse`` understands, while the peaks themselves have
    no forward-model counterpart (``io.write_fwd_peaks`` stores *predicted*
    peaks with grain/hkl columns that measured peaks do not carry). The group
    is ``/entry_0000/ESRF-ID11/<detector>/peaks`` with ``single`` and
    ``merged`` subgroups and the calibration as attributes.

    Returns
    -------
    str
        The path written (``filename``).
    """
    append = os.path.exists(filename)
    if append and not overwrite:
        return filename

    calibration = segmentation.calibration
    base = f"/entry_0000/ESRF-ID11/{calibration.name}/peaks"
    mode = "a" if append else "w"
    with h5py.File(filename, mode) as handle:
        group = handle.require_group(base)
        for key, value in calibration.as_dict().items():
            group.attrs[key] = value
        group.attrs["n_single"] = int(len(segmentation.single))
        group.attrs["n_merged"] = int(len(segmentation.merged))

        single = handle.require_group(f"{base}/single")
        for name in SINGLE_PEAK_COLUMNS:
            column = segmentation.single.column(name)
            dtype = np.int32 if name in ("frame", "label", "npixels") else "float"
            if name in single:
                del single[name]
            single.create_dataset(name, data=column, dtype=dtype)
        if segmentation.single.spot3d_id is not None:
            if "spot3d_id" in single:
                del single["spot3d_id"]
            single.create_dataset("spot3d_id",
                                  data=segmentation.single.spot3d_id,
                                  dtype=np.int32)

        merged = handle.require_group(f"{base}/merged")
        for name in ("y", "z", "omega", "intensity", "npixels"):
            if name in merged:
                del merged[name]
            merged.create_dataset(name, data=getattr(segmentation.merged, name),
                                  dtype="float")
        if "nmerged" in merged:
            del merged["nmerged"]
        merged.create_dataset("nmerged",
                              data=segmentation.merged.nmerged.astype(np.int32),
                              dtype=np.int32)
    return filename


# ---------------------------------------------------------------------------
# self test
# ---------------------------------------------------------------------------
def _synthetic_stack(n_frames: int = 6,
                     shape: tuple[int, int] = (48, 64),
                     n_spots: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Build a stack of Gaussian-ish spots that drift slowly across frames."""
    rng = np.random.default_rng(20261115)
    centres = [(10.0 + 6.0 * i, 12.0 + 12.0 * i) for i in range(n_spots)]
    frames = np.zeros((n_frames,) + shape, np.float32)
    for index in range(n_frames):
        image = frames[index]
        for cy, cz in centres:
            y = cy + 0.15 * index
            z = cz + 0.10 * index
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    weight = 400.0 * math.exp(-(dy * dy + dz * dz) / 1.2)
                    weight *= 1.0 + 0.02 * rng.standard_normal()
                    yy = int(round(y)) + dy
                    zz = int(round(z)) + dz
                    if 0 <= yy < shape[0] and 0 <= zz < shape[1]:
                        image[yy, zz] += weight
    omega = np.linspace(0.0, (n_frames - 1) * 0.25, n_frames)
    return frames, omega


def self_test(verbose: bool = True) -> int:
    """Run the three stages on synthetic data; return 0 on success.

    No external file, detector or network access is used.
    """
    frames, omega = _synthetic_stack()
    calibration = DetectorCalibration(
        distance=150.0, y_center=24.0, z_center=32.0,
        pixel_size=0.075, energy_kev=40.0, name="synthetic")
    options = SegmentationOptions(cut=50.0, pixels_in_spot=3)

    if verbose:
        print("self-test: synthetic stack", frames.shape,
              "omega", omega[0], "->", omega[-1])
        print("  calibration: distance %.1f mm, y0 %.1f, z0 %.1f, pixel %.3f mm,"
              " lambda %.4f A" % (calibration.distance, calibration.y_center,
                                  calibration.z_center,
                                  calibration.pixel_size_yz[0],
                                  calibration.wavelength_angstrom))

    # --- stage 1 -----------------------------------------------------------
    sparses = [segment_frame(frame, options) for frame in frames]
    assert all(s is not None and s.nnz > 0 for s in sparses), \
        "stage 1 produced an empty frame"
    if verbose:
        print("stage 1 segmentation: pixels per frame",
              [int(s.nnz) for s in sparses])

    # --- stage 2 -----------------------------------------------------------
    labelled = [label_frame(sparse, frame, omega=om,
                           min_pixels=options.pixels_in_spot, frame=i)
                for i, (sparse, frame, om) in enumerate(zip(sparses, frames, omega))]
    if verbose:
        print("stage 2 labelling: blobs per frame",
              [len(item) for item in labelled],
              "| labels image dtype", labelled[0].labels.dtype,
              "shape", labelled[0].labels.shape)
    assert all(len(item) == 3 for item in labelled), \
        "expected 3 blobs per synthetic frame"

    single = SinglePeaks.from_frames(labelled)
    if verbose:
        first = labelled[0]
        print("  first frame peaks:")
        for row in range(len(first)):
            print("    label %d  y=%.2f z=%.2f  I=%.1f  npix=%d  bbox y[%.0f:%.0f]"
                  " z[%.0f:%.0f]" % (
                      first.peaks["label"][row], first.peaks["y"][row],
                      first.peaks["z"][row], first.peaks["intensity"][row],
                      first.peaks["npixels"][row], first.peaks["y0"][row],
                      first.peaks["y1"][row], first.peaks["z0"][row],
                      first.peaks["z1"][row]))
        print("  single peak table: %d rows, columns %s"
              % (len(single), ", ".join(SINGLE_PEAK_COLUMNS)))

    # --- stage 3 -----------------------------------------------------------
    merged = merge_peaks(single, omega, radius=1.6)
    if verbose:
        print("stage 3 merging: %d 2D peaks -> %d merged peaks"
              % (len(single), len(merged)))
        for row in range(len(merged)):
            print("    y=%.2f z=%.2f omega=%.2f I=%.1f n=%d" % (
                merged.y[row], merged.z[row], merged.omega[row],
                merged.intensity[row], merged.nmerged[row]))
    assert len(merged) == 3, "expected the 3 synthetic spots to merge back to 3"
    assert single.spot3d_id is not None and len(single.spot3d_id) == len(single)

    # every 2D peak must belong to exactly one merged peak
    assert merged.nmerged.sum() == len(single), "merge lost 2D peaks"

    if verbose:
        print("self-test: OK")
    return 0


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------
def _load_auxiliary(path: str) -> np.ndarray | None:
    """Load a mask/background image from ``.npy`` or an EDF file."""
    if not path:
        return None
    if path.lower().endswith(".npy"):
        return np.load(path)
    import fabio  # dependency of the sinograms segmenters
    return np.asarray(fabio.open(path).data)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Segment, label and merge peaks from a non-ID11 HDF5 "
                    "image stack (see the module docstring).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--self-test", action="store_true",
                        help="run the built-in synthetic test and exit")

    stack = parser.add_argument_group("input stack")
    stack.add_argument("--h5", help="HDF5 file holding the image stack")
    stack.add_argument("--key", help="HDF5 path of the (nframes, slow, fast) "
                                     "dataset, e.g. entry/data")
    stack.add_argument("--slice", default=None,
                       help="frame selection, e.g. '0:200' or '::2'")

    detector = parser.add_argument_group("detector calibration")
    detector.add_argument("--distance", type=float, default=150.0,
                          help="sample to detector distance [mm]")
    detector.add_argument("--y0", type=float, default=0.0,
                          help="beam centre, slow axis [pixel]")
    detector.add_argument("--z0", type=float, default=0.0,
                          help="beam centre, fast axis [pixel]")
    detector.add_argument("--pixel-size", type=float, default=0.075,
                          help="pixel size [mm]")
    detector.add_argument("--wavelength", type=float, default=None,
                          help="wavelength [Angstrom]")
    detector.add_argument("--energy", type=float, default=None,
                          help="photon energy [keV], used when --wavelength "
                               "is not given")
    detector.add_argument("--detector", default="generic",
                          help="detector label used in the HDF5 group names")

    rotation = parser.add_argument_group("rotation")
    rotation.add_argument("--omega-start", type=float, default=0.0,
                          help="omega of the first frame [deg]")
    rotation.add_argument("--omega-step", type=float, default=0.25,
                          help="omega step per frame [deg]")
    rotation.add_argument("--omega-values", default=None,
                          help="comma separated omega list, overrides "
                               "--omega-start/--omega-step")

    segmentation = parser.add_argument_group("segmentation")
    segmentation.add_argument("--cut", type=float, default=1.0,
                              help="first threshold, image*mask > cut")
    segmentation.add_argument("--pixels-in-spot", type=int, default=3,
                              help="minimum blob size [pixels]")
    segmentation.add_argument("--howmany", type=int, default=100000,
                              help="maximum pixels kept per frame")
    segmentation.add_argument("--mask", default="",
                              help="mask image (.npy: 1=usable; EDF: 0=usable)")
    segmentation.add_argument("--bg", default="",
                              help="background image (.npy or EDF)")
    segmentation.add_argument("--radius", type=float, default=1.6,
                              help="merge radius [pixel]")

    output = parser.add_argument_group("output")
    output.add_argument("--out", default=None,
                        help="write the sparse pixels + peaks here (.h5)")
    output.add_argument("--out-sparse", default=None,
                        help="write only the sparse pixels here (.h5)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point; returns a process exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return self_test()

    if not args.h5 or not args.key:
        parser.error("--h5 and --key are required (or use --self-test)")

    calibration = DetectorCalibration(
        distance=args.distance,
        y_center=args.y0,
        z_center=args.z0,
        pixel_size=args.pixel_size,
        wavelength=args.wavelength,
        energy_kev=args.energy,
        name=args.detector,
    )
    if calibration.wavelength is None and calibration.energy_kev is None:
        parser.error("give --wavelength or --energy for the calibration")

    mask = _load_auxiliary(args.mask)
    if mask is not None:
        if args.mask.lower().endswith(".edf"):
            # EDF convention (see lima_segmenter.SegmenterOptions.setup):
            # 0 = active, 1 = masked -> ours is 1 = usable
            mask = 1 - (mask != 0).astype(np.uint8)
        else:
            # .npy convention used by this module: non-zero = usable
            mask = (mask != 0).astype(np.uint8)
    background = _load_auxiliary(args.bg)

    options = SegmentationOptions(cut=args.cut,
                                  pixels_in_spot=args.pixels_in_spot,
                                  howmany=args.howmany,
                                  mask=mask, bg=background)

    with H5FrameStack(args.h5, args.key, frame_slice=args.slice) as stack:
        if args.omega_values:
            omega = np.array([float(v) for v in args.omega_values.split(",")])
        else:
            omega = args.omega_start + args.omega_step * np.arange(len(stack))
        if len(omega) != len(stack):
            parser.error(f"{len(omega)} omega values for {len(stack)} frames")
        result = process_stack(stack, calibration, omega, options,
                               radius=args.radius)

    print(json.dumps(result.summary(), indent=2))
    if args.out:
        write_sparse_h5(result, args.out, overwrite=True)
        write_peaks_h5(result, args.out, overwrite=True)
        print("written", os.path.abspath(args.out))
    elif args.out_sparse:
        write_sparse_h5(result, args.out_sparse, overwrite=True)
        print("written", os.path.abspath(args.out_sparse))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
