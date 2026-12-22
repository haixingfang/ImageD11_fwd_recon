"""Keep experimental sparse pixels on the GPU across reconstruction requests.

ReconstructionGPU provides persistent scoring. fwd_recon_persistent connects
the existing seed-selection and DS-file workflow to one engine per run, without
modifying cuda_forward_recon or its module globals.

Example (p is from pars_conversion.convert_ImageD11pars2p):

    with ReconstructionGPU(sparse_cuda_dict, rot_angles) as gpu:
        gpu.configure(p, hkls, hkls_sf, B, y0_mm=0, Rmax_mm=0.8)
        scores = gpu.score_orientations(pos0, orientations)
        # Changing position or orientations does not upload experimental pixels.
        scores = gpu.score_orientations(pos1, refined_orientations)
        regional = gpu.score_voxels(voxels, orientations, dims_xyz, voxel_size_um)

Positions are xyz in mm, dtys are um, angles are degrees, and B uses 1/d
(no 2*pi). configure expects the existing converted p conventions. Input arrays
are never modified. The context is synchronous, single-threaded and bound to
its creating CUDA context. All sparse data must fit in available GPU memory.

The existing CUDA source is read as a literal, without importing its Python
module (which initializes CUDA and imports the full reconstruction stack).
The rotation step is derived from the full angular span to avoid cancellation
in the first float32 interval. Existing kernel assumptions, including
its attenuation model, remain. A deployed GPU comparison is required before
production use; use validate_against_legacy on a small valid dataset.
"""

from __future__ import division, print_function, unicode_literals

__author__ = "Haixing Fang"
__email__ = "haixingfang868@gmail.com"

import ast
import hashlib
import io
import sys
import os
import re
import threading
import warnings

import numpy as np

if sys.version_info[0] == 2:
    import __builtin__ as builtin_types
    string_types = (builtin_types.basestring,)
    integer_types = (int, builtin_types.long)
else:
    string_types = (str,)
    integer_types = (int,)


def _fullmatch(pattern, value):
    """Match an entire string on Python 2.7 and Python 3."""
    return re.match("(?:" + pattern + r")\Z", value)


def _shell_quote(value):
    """Quote one POSIX shell argument."""
    import shlex
    if hasattr(shlex, "quote"):
        return shlex.quote(value)
    from pipes import quote
    return quote(value)


def _submit_job(script):
    """Submit a script and report failure with captured output."""
    import subprocess
    command = ["sbatch", "--parsable", script]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               universal_newlines=True)
    stdout, stderr = process.communicate()
    if process.returncode:
        error = subprocess.CalledProcessError(process.returncode, command, output=stdout)
        error.stderr = stderr
        raise error
    return stdout.strip()


def _cuda_backend():
    """Load PyCUDA lazily and use the caller's context or create the default.

    Returns:
        tuple: CUDA driver and SourceModule compiler.
    """
    import pycuda.driver as cuda
    from pycuda.compiler import SourceModule
    cuda.init()
    if cuda.Context.get_current() is None:
        import pycuda.autoinit
    if cuda.Context.get_current() is None:
        raise RuntimeError("Activate a CUDA context before creating the engine")
    return cuda, SourceModule


def _require_translation_bounds(code):
    """Require the reviewed translation guards before accepting partial coverage.

    Args:
        code (str): CUDA source read from cuda_forward_comp.py.
    Raises:
        ValueError: If the deployed source lacks the expected guard sequence.
    """
    # Ignore comments and whitespace, but fail closed on different implementations.
    clean = re.sub(r"/\*.*?\*/|//[^\n]*", "", code, flags=re.S)
    clean = re.sub(r"\s+", "", clean)
    guard = ("if(!isfinite(dty_proj)||dty_proj<0.0f||"
             "dty_proj>(float)(nr_dty-1)){continue;}")
    indices = "dty_left=(int)floorf(dty_proj);dty_right=dty_left+1;"
    edge = ("if(dty_right>=nr_dty){dty_right=dty_left;"
            "w_dty_left=1.0f;w_dty_right=0.0f;}")
    start = clean.find(guard)
    middle = clean.find(indices, start + len(guard))
    stop = clean.find(edge, middle + len(indices))
    access = clean.find("rot_start_each_dty[dty_ind]", start)
    if start < 0 or middle < 0 or stop < 0 or access < stop:
        raise ValueError("CUDA source lacks the reviewed translation bounds guards; "
                         "update cuda_forward_comp.py before using partial scan coverage")


def _kernel_source():
    """Read the existing CUDA literal without executing the legacy module.

    Returns:
        str: Unmodified CUDA source with validated endpoint-based rotation and
            translation steps. Comments do not participate in validation.
    """
    path = os.path.join(os.path.dirname(__file__), "cuda_forward_comp.py")
    with io.open(path, encoding="utf-8-sig") as source:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source.read(), filename=path)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "cuda_code"
                for target in node.targets):
            code = ast.literal_eval(node.value)
            if isinstance(code, string_types) and "forward_voxel_kernel" in code:
                _require_translation_bounds(code)
                active = re.sub(r"/\*.*?\*/|//[^\n]*", "", code, flags=re.S)
                active = re.sub(r"\s+", "", active)
                for name, positions, count in (
                        ('rot_step', 'rot_angles', 'nr_rot'),
                        ('dty_step', 'dty_positions', 'nr_dty')):
                    expected = 'constfloat{0}=({1}[{2}-1]-{1}[0])/({2}-1);'.format(
                        name, positions, count)
                    definitions = re.findall(r'constfloat' + name + r'=[^;]*;', active)
                    if definitions != [expected]:
                        raise ValueError('Unexpected CUDA {} definition; expected endpoint-based step.'.format(name))
                return code

    raise ValueError("Expected cuda_code literal in cuda_forward_comp.py")


def _prepare_regional_reflections(cuda, kernel, Us, S, Bs, hkls, rot_angles, param,
                                  nr_Us, nr_hkl, nr_voxels, budget=None):
    """Allocate and fill the request's GPU reflection table, if useful and affordable.
    Args:
        cuda, kernel: PyCUDA driver and preparation kernel in the current context.
        Us, S, Bs, hkls, rot_angles, param: Existing device input buffers.
        nr_Us, nr_hkl, nr_voxels: Candidate, reflection and voxel counts.
        budget: Optional remaining workspace allowance in bytes.
    Returns:
        table: Owned device allocation, or None for on-the-fly GPU scoring.
    """
    if nr_voxels < 2 or nr_Us < 1 or nr_hkl < 1 or os.environ.get("IMAGED11_CACHE_REGIONAL_REFLECTIONS") == "0":
        return None
    pairs = nr_Us * nr_hkl
    # Two omega solutions, eight float32 fields per solution (see the CUDA layout).
    size = pairs * 2 * 8 * np.dtype(np.float32).itemsize
    if size > 64 * 1024**2 or (budget is not None and size > budget) or size > cuda.mem_get_info()[0]:
        return None
    try:
        table = cuda.mem_alloc(size)
    except cuda.MemoryError:
        return None
    try:
        kernel(Us, S, Bs, hkls, rot_angles, param, table, np.int32(nr_Us),
               block=(128, 1, 1), grid=((pairs + 127) // 128, 1))
    except Exception:
        table.free()
        raise
    return table


def _float_array(value, name, shape=None):
    """Validate a finite float32 array.

    Args:
        value (array-like): Numeric input.
        name (str): Error context.
        shape (tuple, optional): Required exact shape.
    Returns:
        numpy.ndarray: C-contiguous float32 values.
    """
    array = np.ascontiguousarray(value, dtype=np.float32)
    if shape is not None and array.shape != shape:
        raise ValueError("{} must have shape {}".format(name, shape))
    if not np.isfinite(array).all():
        raise ValueError("{} must be finite".format(name))
    return array


def _integer_array(value, dtype, name):
    """Convert integers without silent truncation or unsigned wrapping.

    Args:
        value (array-like): Integer input.
        dtype (str): Destination integer dtype.
        name (str): Error context.
    Returns:
        numpy.ndarray: Contiguous flattened integer array.
    """
    array = np.asarray(value)
    limits = np.iinfo(dtype)
    if array.dtype.kind not in "iu":
        raise ValueError("{} must have integer dtype".format(name))
    if array.size and (array.min() < limits.min or array.max() > limits.max):
        raise ValueError("{} exceeds {}".format(name, dtype))
    return np.ascontiguousarray(array, dtype=dtype).reshape(-1)


def _grid(value, name, tolerance_percent=3.5):
    """
    Validate increasing positions against an endpoint-based uniform grid.
    Args:
        value:
            One-dimensional scan positions.
        name:
            Name used in error messages.
        tolerance_percent:
            Maximum position deviation as a percentage of one translation step.
            For example, 1.0 permits a deviation of 1%.
    Returns:
        array:
            Original positions as a contiguous float32 array.
    """
    if not np.isfinite(tolerance_percent) or not 0 <= tolerance_percent < 50:
        raise ValueError('tolerance_percent must be in [0, 50).')

    positions = np.asarray(value, dtype=np.float64)
    if positions.ndim != 1 or positions.size < 2 or not np.isfinite(positions).all():
        raise ValueError('{} needs at least two finite coordinates.'.format(name))
    if np.any(np.diff(positions) <= 0):
        raise ValueError('{} must be strictly increasing.'.format(name))
    step = (positions[-1] - positions[0])/(positions.size - 1)
    nominal = np.linspace(positions[0], positions[-1], positions.size)
    residual_percent = 100*np.max(np.abs(positions - nominal))/step
    if residual_percent > tolerance_percent:
        raise ValueError('{} deviates by {:.6g}% of one translation step; tolerance is {}%.'.format(name, residual_percent, tolerance_percent))
    array = np.ascontiguousarray(positions, dtype=np.float32)
    if np.any(np.diff(array) <= 0):
        raise ValueError('{} cannot be represented as increasing float32 coordinates.'.format(name))
    return array


def _normalize_translation_blocks(sparse, tolerance_percent=3.5):
    """Return increasing translations without modifying caller-owned arrays.

    Reverse complete pixel blocks for descending scans. Frame offsets remain
    relative to each block; absolute translation offsets are rebuilt. Ascending
    scans reuse their arrays. The tolerance is a percentage of the nominal step.
    """
    dtys = np.asarray(sparse['dtys'], dtype=np.float64)
    if dtys.ndim != 1 or len(dtys) < 2 or not np.isfinite(dtys).all():
        raise ValueError('dtys needs at least two finite coordinates.')
    steps = np.diff(dtys)
    if np.all(steps > 0):
        _grid(dtys, 'dtys', tolerance_percent)
        return sparse
    elif np.all(steps < 0):
        _grid(dtys[::-1], 'dtys', tolerance_percent)
    else:
        raise ValueError('Translation positions must be strictly monotonic.')

    nr_dty = len(dtys)
    offsets = _integer_array(sparse['dty_indices'], 'int64', 'dty_indices')
    count = len(sparse['rows'])
    if offsets.shape != (nr_dty,) or offsets[0] != 0:
        raise ValueError('dty_indices must start at zero, one entry per dty')
    ends = np.append(offsets[1:], count)
    if np.any(offsets < 0) or np.any(ends < offsets) or np.any(ends > count):
        raise ValueError('Invalid absolute dty offsets')
    starts = _integer_array(sparse['nnzs_sum'], 'int64', 'nnzs_sum')
    if starts.size == 0 or starts.size % nr_dty:
        raise ValueError('nnzs_sum must contain every dty/rotation frame')
    nr_rot = starts.size // nr_dty
    matrix = starts.reshape(nr_dty, nr_rot)
    sizes = ends - offsets
    if (np.any(matrix[:, 0] != 0) or np.any(np.diff(matrix, axis=1) < 0)
            or np.any(matrix < 0) or np.any(matrix > sizes[:, None])):
        raise ValueError('Invalid relative frame offsets')
    result = dict(sparse)
    result['dtys'] = np.asarray(sparse['dtys'])[::-1].copy()
    new_offsets = np.zeros(nr_dty, dtype=np.int64)
    new_offsets[1:] = np.cumsum(sizes[::-1][:-1])
    result['dty_indices'] = new_offsets
    for key in ('rows', 'cols', 'intensities'):
        source = np.asarray(sparse[key])
        if source.ndim != 1 or len(source) != count:
            raise ValueError('Sparse pixel arrays must have equal lengths')
        target = np.empty_like(source)
        for destination, original in enumerate(range(nr_dty - 1, -1, -1)):
            begin = new_offsets[destination]
            target[begin:begin + sizes[original]] = source[offsets[original]:ends[original]]
        result[key] = target
    for key in ('nnzs_sum', 'nnzs', 'rots', 'dty_positions', 'rot_angles'):
        if key not in sparse:
            continue
        value = np.asarray(sparse[key])
        if value.size != nr_dty * nr_rot:
            raise ValueError('{} must contain one value per frame'.format(key))
        result[key] = value.reshape(nr_dty, nr_rot)[::-1].copy().reshape(value.shape)
    if 'rot_start_each_dty' in sparse:
        value = np.asarray(sparse['rot_start_each_dty'])
        if value.shape != (nr_dty,):
            raise ValueError('rot_start_each_dty must contain one value per translation')
        result['rot_start_each_dty'] = value[::-1].copy()
    return result


def _rotation_grid(value, tolerance):
    """Approximate measured angles by an endpoint-anchored uniform grid.

    Args:
        value (array-like): Strictly increasing measured rotation centres, degrees.
        tolerance (float): Maximum allowed residual in nominal frame intervals.
    Returns:
        tuple: Float32 nominal grid, float64 nominal step and maximum frame residual.
    """
    if not np.isfinite(tolerance) or not 0 <= tolerance < 0.5:
        raise ValueError("rotation_tolerance_frames must be in [0, 0.5)")
    angles = np.asarray(value, dtype=np.float64)
    if angles.ndim != 1 or len(angles) < 2 or not np.isfinite(angles).all():
        raise ValueError("rot_angles needs at least two finite coordinates")
    if np.any(np.diff(angles) <= 0):
        raise ValueError("rot_angles must be strictly increasing")
    step = (angles[-1] - angles[0]) / (len(angles) - 1)
    nominal = np.linspace(angles[0], angles[-1], len(angles))
    residual = float(np.max(np.abs(angles - nominal)) / step)
    if residual > tolerance:
        raise ValueError("Rotation residual {:.6g} frames exceeds tolerance {:.6g}".format(
            residual, tolerance))
    grid = _float_array(nominal, "nominal rotation grid")
    if np.any(np.diff(grid) <= 0):
        raise ValueError("Rotation grid cannot be represented in float32")
    return grid, float(step), residual


def _sparse_pixels_are_sorted(pixel_y, pixel_z, dty_indices, nnzs_sum, nr_rot, nr_dty):
    """Check detector (z, y) ordering once within each sparse frame.

    Args:
        pixel_y (numpy array): Contiguous detector columns.
        pixel_z (numpy array): Contiguous detector rows.
        dty_indices (numpy array): Int64 starts of translation blocks.
        nnzs_sum (numpy array): Int64 frame starts relative to each block.
        nr_rot (int): Frames per translation block.
        nr_dty (int): Number of translation blocks.

    Returns:
        bool: True when the frame layout supports an ordered detector search.
        Unsorted pixels or an unrecognized layout use the legacy linear scan.
        No input is reordered or modified.
    """
    if (nr_rot < 1 or nr_dty < 1 or pixel_y.size != pixel_z.size or
            dty_indices.size != nr_dty or nnzs_sum.size != nr_rot * nr_dty):
        return False
    offsets = nnzs_sum.reshape(nr_dty, nr_rot)
    if np.any(offsets[:, 0] != 0):
        return False
    starts = (dty_indices[:, None] + offsets).reshape(-1)
    count = pixel_y.size
    if (starts[0] != 0 or np.any(starts < 0) or np.any(starts > count) or
            np.any(starts[1:] < starts[:-1])):
        return False
    chunk_size = 1000000
    for start in range(1, count, chunk_size):
        end = min(start + chunk_size, count)
        rows = pixel_z[start:end]
        previous_rows = pixel_z[start - 1:end - 1]
        out_of_order = ((rows < previous_rows) |
                        ((rows == previous_rows) &
                         (pixel_y[start:end] < pixel_y[start - 1:end - 1])))
        first = np.searchsorted(starts, start, side='left')
        last = np.searchsorted(starts, end, side='left')
        out_of_order[starts[first:last] - start] = False
        if np.any(out_of_order):
            return False
    return True


class ReconstructionGPU(object):
    """Own persistent sparse buffers and reusable scoring workspaces."""

    def __init__(self, sparse_cuda_dict, rot_angles, batch_size=8192,
                 memory_fraction=0.9, rotation_tolerance_frames=0.05,
                 translation_tolerance_percent=3.5):
        """Upload one experimental dataset and compile its scoring kernels.

        Args:
            sparse_cuda_dict (dict): rows/cols/intensities, dty_indices (absolute
                pixel offsets), nnzs_sum (relative frame START offsets per dty), dtys
                in um, and optional rot_start_each_dty in degrees.
            rot_angles (array-like): Increasing measured rotation centres, degrees.
                Approximated by a uniform grid anchored at both endpoints.
            batch_size (int): Maximum paired evaluations or voxels per launch.
            memory_fraction (float): Fraction of initially free VRAM available
                to this object's buffers; also reserves space for other users.
            rotation_tolerance_frames (float): Maximum measured deviation from
                the nominal grid, in frame intervals; defaults to 0.05.
                Per-translation rotation origins are preserved, not re-centred.
            translation_tolerance_percent (float): Maximum translation deviation
                from the endpoint grid, as a percentage of one step; default 3.5.
                Descending scans are reversed by complete translation blocks.
        Raises:
            MemoryError: If the data/workspace do not fit; no silent streaming.
            ValueError: For unsupported scan layouts or unsafe integer conversion.
        """
        if isinstance(batch_size, bool) or int(batch_size) != batch_size or not 1 <= batch_size < 2**31:
            raise ValueError("batch_size must be a positive integer")
        if not np.isfinite(memory_fraction) or not 0 < memory_fraction < 1:
            raise ValueError("memory_fraction must be between zero and one")
        self.batch_size = int(batch_size)
        self._buffers = {}
        self._closed = False
        self._configured = False
        self.stats = dict(sparse_uploads=0, sparse_bytes=0, request_bytes=0,
                          allocations=0, launches=0)
        self._thread = threading.current_thread().ident
        self.rot_angles, self.rotation_step_deg, self.rotation_residual_frames = _rotation_grid(
            rot_angles, rotation_tolerance_frames)
        self.rot_angles.setflags(write=False)
        sparse_cuda_dict = _normalize_translation_blocks(
            sparse_cuda_dict, translation_tolerance_percent)
        self.dtys = _grid(sparse_cuda_dict["dtys"], "dtys",
                          translation_tolerance_percent).copy()
        self.dtys.setflags(write=False)
        self.nr_rot, self.nr_dty = len(self.rot_angles), len(self.dtys)
        offsets = _integer_array(sparse_cuda_dict["dty_indices"], "int64", "dty_indices")
        starts = _integer_array(sparse_cuda_dict["nnzs_sum"], "int64", "nnzs_sum")
        pixels = {}
        for key in ("rows", "cols", "intensities"):
            value = sparse_cuda_dict[key]
            if np.asarray(value).ndim != 1:
                raise ValueError("{} must be one-dimensional".format(key))
            pixels[key] = _integer_array(value, "uint16", key)
        count = len(pixels["rows"])
        if not count or any(len(a) != count for a in pixels.values()):
            raise ValueError("Sparse pixel arrays must be nonempty with equal lengths")
        if offsets.shape != (self.nr_dty,) or offsets[0] != 0:
            raise ValueError("dty_indices must start at zero, one entry per dty")
        ends = np.append(offsets[1:], count)
        if np.any(offsets < 0) or np.any(ends < offsets) or np.any(ends > count):
            raise ValueError("Invalid absolute dty offsets")
        if starts.size != self.nr_dty * self.nr_rot:
            raise ValueError("nnzs_sum must contain every dty/rotation frame")
        matrix = starts.reshape(self.nr_dty, self.nr_rot)
        if np.any(matrix[:, 0] != 0) or np.any(np.diff(matrix, axis=1) < 0):
            raise ValueError("nnzs_sum must contain relative nondecreasing offsets")
        if np.any(matrix < 0) or np.any(matrix > (ends - offsets)[:, None]):
            raise ValueError("Frame offsets exceed their dty pixel range")
        if "nr_rot_per_dty" in sparse_cuda_dict:
            if sparse_cuda_dict["nr_rot_per_dty"] != self.nr_rot:
                raise ValueError("nr_rot_per_dty does not match rot_angles")
        if "nnzs" in sparse_cuda_dict:
            counts = _integer_array(sparse_cuda_dict["nnzs"], "int64", "nnzs")
            if counts.size != starts.size or np.any(counts < 0):
                raise ValueError("nnzs must contain a nonnegative count per frame")
            counts = counts.reshape(self.nr_dty, self.nr_rot)
            expected = np.diff(np.column_stack((matrix, ends - offsets)), axis=1)
            if not np.array_equal(counts, expected):
                raise ValueError("nnzs disagrees with frame start offsets or pixel lengths")
        rot_starts = sparse_cuda_dict.get(
            "rot_start_each_dty", np.full(self.nr_dty, self.rot_angles[0]))
        rot_starts = _float_array(rot_starts, "rot_start_each_dty", (self.nr_dty,))
        self._cuda, compiler = _cuda_backend()
        self._context = self._cuda.Context.get_current()
        self._budget = int(self._cuda.mem_get_info()[0] * memory_fraction)
        arrays = dict(pixel_exp_y=pixels["cols"], pixel_exp_z=pixels["rows"],
                      pixel_exp_int=pixels["intensities"], dty_indices=offsets,
                      nnzs_sum=starts, dty_positions=self.dtys,
                      rot_angles=self.rot_angles, rot_start_each_dty=rot_starts)
        required = sum(a.nbytes for a in arrays.values())
        if required > self._budget:
            self._closed = True
            raise MemoryError("Sparse data need {:.2f} GiB; budget is {:.2f} GiB".format(
                required / 2**30, self._budget / 2**30))
        try:
            self._sorted_pixel_search = _sparse_pixels_are_sorted(
                pixels["cols"], pixels["rows"], offsets, starts,
                self.nr_rot, self.nr_dty)
            code = _kernel_source()
            if self._sorted_pixel_search:
                code = "#define IMAGED11_SORTED_SPARSE_PIXELS 1\n" + code
            self.kernel_sha256 = hashlib.sha256(code.encode()).hexdigest()
            self._module = compiler(code)
            self._paired_kernel = self._module.get_function("forward_comp_kernel")
            self._voxel_kernel = self._module.get_function("forward_voxel_kernel")
            self._reflection_kernel = self._module.get_function("prepare_regional_reflections")
            for name, array in arrays.items():
                self._put(name, array, sparse=True)
        except Exception:
            self.close()
            raise

    def _check(self):
        """Reject closed objects and use from another thread or CUDA context."""
        if self._closed:
            raise RuntimeError("GPU engine is closed")
        if threading.current_thread().ident != self._thread or self._cuda.Context.get_current() != self._context:
            raise RuntimeError("Use the engine on its creating thread and CUDA context")

    def _buffer(self, name, size):
        """Reuse a device buffer, growing it only when necessary.

        Args:
            name (str): Buffer identity.
            size (int): Minimum byte capacity.
        Returns:
            DeviceAllocation: Owned GPU allocation.
        """
        self._check()
        previous = self._buffers.get(name)
        if previous is not None and previous[1] >= size:
            return previous[0]
        allocated = sum(item[1] for item in self._buffers.values())
        if allocated + size > self._budget or size > self._cuda.mem_get_info()[0]:
            raise MemoryError("GPU workspace does not fit; reduce batch_size or use a larger GPU")
        pointer = self._cuda.mem_alloc(size)
        if previous is not None:
            previous[0].free()
        self._buffers[name] = (pointer, size)
        self.stats["allocations"] += 1
        return pointer

    def _put(self, name, array, sparse=False):
        """Upload data to a reusable buffer.

        Args:
            name (str): Buffer identity.
            array (numpy.ndarray): Contiguous input.
            sparse (bool): Mark experimental data for upload accounting.
        Returns:
            DeviceAllocation: Destination pointer.
        """
        pointer = self._buffer(name, array.nbytes)
        self._cuda.memcpy_htod(pointer, array)
        key = "sparse_bytes" if sparse else "request_bytes"
        self.stats[key] += array.nbytes
        if sparse:
            self.stats["sparse_uploads"] += 1
        return pointer

    def configure(self, p, hkls, hkls_sf, B, hkls_weight=None, y0_mm=0.0,
                  Rmax_mm=1.0, int_factor=100.0, tol_pixel=0.5, f2scan=False):
        """Set or replace small physics inputs without touching sparse buffers.

        Args:
            p (dict): Output of convert_ImageD11pars2p, with its original units.
            hkls (array-like): Shape (h,3), nonzero integer reflections.
            hkls_sf (array-like): Shape (h,), nonnegative reflection intensities.
            B (array-like): Shape (3,3), reciprocal basis in inverse angstrom.
            hkls_weight (array-like, optional): Shape (h,), nonnegative weights;
                defaults to one, so pass twin weights explicitly when required.
            y0_mm (float): Translation origin in mm, unlike some legacy wrappers.
            Rmax_mm (float): Sample radius in mm for the existing attenuation model.
            int_factor (float): Positive predicted-intensity scale.
            tol_pixel (float): Positive detector matching width, pixels.
            f2scan (bool): Apply the existing half-translation-bin convention.
        Notes:
            Failed uploads invalidate configuration; configure again before scoring.
            Changing the measured dataset requires a new engine.
        """
        self._check()
        hkl = _float_array(hkls, "hkls")
        if hkl.ndim != 2 or hkl.shape[1] != 3 or not len(hkl):
            raise ValueError("hkls must have shape (h,3), h > 0")
        if np.any(hkl != np.rint(hkl)) or np.any(np.all(hkl == 0, axis=1)):
            raise ValueError("hkls must be nonzero integer reflections")
        sf = _float_array(hkls_sf, "hkls_sf", (len(hkl),))
        weights = _float_array(np.ones(len(hkl)) if hkls_weight is None else hkls_weight,
                               "hkls_weight", (len(hkl),))
        if np.any(sf < 0) or np.any(weights < 0):
            raise ValueError("Reflection intensities and weights must be nonnegative")
        basis = _float_array(B, "B", (3, 3))
        if np.linalg.det(basis) <= 0:
            raise ValueError("B must be nonsingular and right-handed")
        rotation = _float_array(p["RotDet"], "RotDet", (3, 3))
        sample = _float_array(p["S"], "S", (3, 3))
        wedge = float(p.get("wedge", 0))
        angle = np.deg2rad(wedge)
        sample = _float_array(np.dot(np.array([[np.cos(angle), 0, np.sin(angle)],
                                       [0, 1, 0],
                                       [-np.sin(angle), 0, np.cos(angle)]]), sample), "S")
        values = [p["Energy"], self.nr_rot, len(hkl), p["Lsam2det"],
                  p["dety00"], p["detz00"], p["dety0"], p["detz0"],
                  p["pixelysize"], p["pixelzsize"], p["detysize"], p["detzsize"],
                  p["BeamStopY"][0], p["BeamStopY"][1],
                  p["BeamStopZ"][0], p["BeamStopZ"][1], y0_mm, int_factor,
                  Rmax_mm, int(bool(p["flip_lr_flag"])), int(bool(p["flip_ud_flag"])),
                  self.nr_dty, tol_pixel]
        base = _float_array(values, "geometry")
        if np.any(base[[0, 3, 8, 9, 10, 11, 17, 18, 22]] <= 0):
            raise ValueError("Energy, distances, sizes and scoring scales must be positive")
        if np.any(base[[1, 2, 10, 11, 21]] != np.rint(base[[1, 2, 10, 11, 21]])):
            raise ValueError("Detector and scan dimensions must be integers")
        self._configured = False
        for name, array in dict(hkl=hkl, hkls_sf=sf, hkls_weight=weights,
                                RotDet=rotation, S=sample).items():
            self._put(name, array)
        self._base, self._B, self._f2scan = base, basis.copy(), int(bool(f2scan))
        self._configured = True

    def _ready(self):
        """Require a live, fully configured engine."""
        self._check()
        if not self._configured:
            raise RuntimeError("Call configure before scoring")

    def _combinations(self, positions, orientations, Bs):
        """Validate paired or shared reciprocal bases.

        Args:
            positions (array-like): Shape (n,3), xyz mm.
            orientations (array-like): Shape (n,3,3), crystal-to-sample rotations.
            Bs (array-like or None): Shape (3,3) or (n,3,3); default configured B.
        Returns:
            tuple: Position, orientation and broadcast basis arrays.
        """
        self._ready()
        pos = _float_array(positions, "positions")
        Us = _float_array(orientations, "orientations")
        if pos.ndim != 2 or pos.shape[1] != 3 or Us.shape != (len(pos), 3, 3):
            raise ValueError("Paired positions and orientations need shapes (n,3) and (n,3,3)")
        bases = _float_array(self._B if Bs is None else Bs, "Bs")
        if bases.shape == (3, 3):
            bases = np.broadcast_to(bases, (len(pos), 3, 3))
        if bases.shape != Us.shape:
            raise ValueError("Bs must be (3,3) or (n,3,3)")
        return pos, Us, bases

    def _launch(self, positions, Us, Bs, parameters, voxel=False):
        """Score one paired batch or a regional request in bounded voxel batches.

        Args:
            positions (numpy.ndarray): Paired xyz or regional voxel records.
            Us (numpy.ndarray): Candidate matrices.
            Bs (numpy.ndarray): Reciprocal matrices.
            parameters (numpy.ndarray): Correct paired or voxel parameter layout.
            voxel (bool): Select the regional winner kernel.
        Returns:
            numpy.ndarray: Four paired-score or ten regional-result columns.
        """
        output = np.empty((len(positions), 10 if voxel else 4), dtype=np.float32)
        if not len(positions):
            return output
        batch_size = min(self.batch_size, len(positions)) if voxel else len(positions)
        d_param = self._put("param", parameters)
        d_Us = self._put("Us", Us)
        d_Bs = self._put("Bs", np.ascontiguousarray(Bs, dtype=np.float32))
        d_S = self._buffers["S"][0]
        self._buffer("positions", batch_size * positions.shape[1] * np.dtype(np.float32).itemsize)
        destination = self._buffer("output", batch_size * output.shape[1] * output.itemsize)
        names = ("hkl", "hkls_sf", "hkls_weight", "dty_indices", "nnzs_sum",
                 "pixel_exp_y", "pixel_exp_z", "pixel_exp_int", "dty_positions",
                 "rot_angles", "rot_start_each_dty", "RotDet", "param")
        inputs = [d_Us, d_S, d_Bs] + [self._buffers[name][0] for name in names]
        table = None
        if voxel:
            remaining = self._budget - sum(item[1] for item in self._buffers.values())
            table = _prepare_regional_reflections(
                self._cuda, self._reflection_kernel, d_Us, d_S, d_Bs, self._buffers["hkl"][0],
                self._buffers["rot_angles"][0], d_param, len(Us), int(parameters[2]), len(positions), remaining)
            if table is not None:
                self.stats["reflection_precomputes"] = self.stats.get("reflection_precomputes", 0) + 1
        try:
            for start in range(0, len(positions), batch_size):
                batch = positions[start:start + batch_size]
                d_pos = self._put("positions", np.ascontiguousarray(batch, dtype=np.float32))
                args = [d_pos] + inputs + [destination, np.int32(len(batch))]
                if voxel:
                    args.extend((np.int32(len(Us)), table if table is not None else np.uintp(0)))
                    # Full warps are necessary for the existing winner reduction.
                    self._voxel_kernel(*args, block=(64, 1, 1), grid=(len(batch), 1))
                else:
                    self._paired_kernel(*args, block=(256, 1, 1), grid=((len(batch) + 255) // 256, 1))
                self._cuda.memcpy_dtoh(output[start:start + batch_size], destination)
                self.stats["launches"] += 1
        finally:
            if table is not None:
                table.free()
        return output

    def score_pairs(self, positions, orientations, Bs=None):
        """Score corresponding position/orientation pairs in bounded batches.

        Args:
            positions (array-like): Shape (n,3), sample xyz in mm.
            orientations (array-like): Shape (n,3,3), rotation matrices.
            Bs (array-like, optional): Shared (3,3) or paired (n,3,3) reciprocal B.
        Returns:
            numpy.ndarray: Shape (n,4): weighted simulated count, matched count,
                completeness, normalized intensity score. Input order is retained.
        """
        pos, Us, bases = self._combinations(positions, orientations, Bs)
        output = np.empty((len(pos), 4), dtype=np.float32)
        parameters = np.append(self._base, self._f2scan).astype(np.float32)
        for start in range(0, len(pos), self.batch_size):
            stop = start + self.batch_size
            output[start:stop] = self._launch(pos[start:stop], Us[start:stop],
                                               bases[start:stop], parameters)
        return output

    def score_orientations(self, position, orientations, Bs=None):
        """Score all candidate orientations at one physical position.

        Args:
            position (array-like): Shape (3,), sample xyz in mm.
            orientations (array-like): Shape (n,3,3), candidate rotations.
            Bs (array-like, optional): Shared or candidate-dependent B matrices.
        Returns:
            numpy.ndarray: Shape (n,4), paired-score columns, unsorted.
        """
        point = _float_array(position, "position", (3,))
        return self.score_pairs(np.broadcast_to(point, (len(orientations), 3)), orientations, Bs)

    def iter_scores(self, positions, orientations, Bs=None):
        """Yield every position/orientation combination without a full score matrix.

        Args:
            positions (array-like): Shape (m,3), sample xyz in mm.
            orientations (array-like): Shape (n,3,3), candidate rotations.
            Bs (array-like, optional): Shared or orientation-dependent B.
        Returns:
            iterator: Tuples (position_indices, orientation_indices, scores);
                each score block has at most batch_size rows and four columns.
        """
        self._ready()
        pos = _float_array(positions, "positions")
        Us = _float_array(orientations, "orientations")
        if pos.ndim != 2 or pos.shape[1:] != (3,) or Us.ndim != 3 or Us.shape[1:] != (3, 3):
            raise ValueError("Expected positions (m,3) and orientations (n,3,3)")
        bases = _float_array(self._B if Bs is None else Bs, "Bs")
        if bases.shape == (3, 3):
            bases = np.broadcast_to(bases, Us.shape)
        if bases.shape != Us.shape:
            raise ValueError("Bs must be shared or one matrix per orientation")
        for start in range(0, len(pos) * len(Us), self.batch_size):
            indices = np.arange(start, min(start + self.batch_size, len(pos) * len(Us)))
            pi, ui = indices // len(Us), indices % len(Us)
            yield pi, ui, self.score_pairs(pos[pi], Us[ui], bases[ui])

    def score_voxels(self, voxels, orientations, dims_xyz, voxel_size_um,
                     Bs=None, intensity_drop_off=0.99):
        """Select one best candidate per voxel using the existing regional kernel.

        Args:
            voxels (array-like): Shape (m,5): x,y,z pixel indices, previous
                completeness and previous intensity score; replace unknowns by zero.
            orientations (array-like): Shape (n,3,3), a nonempty candidate set.
            dims_xyz (sequence): Three positive integer map dimensions in x,y,z.
            voxel_size_um (float): Positive isotropic voxel size in um.
            Bs (array-like, optional): Shared or candidate-dependent B matrices.
            intensity_drop_off (float): Allowed fractional intensity decrease, [0,1].
        Returns:
            numpy.ndarray: Shape (m,10): x,y,z,old_comp,old_int,simulated,matched,
                intensity,accept_flag,candidate_index. No DS is mutated.
        Notes:
            Uses legacy integer-centred coordinates (dimension // 2).
            All candidates participate in each winner reduction; only voxel
            batches are split. The returned winner index refers to the input list.
        """
        self._ready()
        rows = _float_array(voxels, "voxels")
        dims = np.asarray(dims_xyz)
        if dims.shape != (3,) or np.any(dims < 1) or np.any(dims >= 2**24) or np.any(dims != np.rint(dims)):
            raise ValueError("dims_xyz must contain three positive integers")
        if rows.ndim != 2 or rows.shape[1] != 5:
            raise ValueError("voxels must have shape (m,5)")
        if np.any(rows[:, :3] != np.rint(rows[:, :3])) or np.any(rows[:, :3] < 0) or np.any(rows[:, :3] >= dims):
            raise ValueError("Voxel coordinates must be integer indices inside dims_xyz")
        if np.any(rows[:, 3:] < 0) or not np.isfinite(voxel_size_um) or voxel_size_um <= 0:
            raise ValueError("Previous scores must be nonnegative; voxel size must be positive")
        if not np.isfinite(intensity_drop_off) or not 0 <= intensity_drop_off <= 1:
            raise ValueError("intensity_drop_off must be between zero and one")
        if not 0 < len(orientations) < 2**24:
            raise ValueError("Provide between one and 2**24-1 candidate orientations")
        Us = _float_array(orientations, "orientations")
        # Validate candidate matrices without constructing a Cartesian product.
        positions = (rows[:, :3] - (dims // 2) + 0.5) * voxel_size_um / 1000
        if len(rows):
            self._combinations(positions, np.broadcast_to(np.eye(3), (len(rows), 3, 3)), None)
        _, Us, bases = self._combinations(np.zeros((len(Us), 3)), Us, Bs)
        parameters = np.concatenate((self._base, dims,
                                     [voxel_size_um, intensity_drop_off, self._f2scan])).astype(np.float32)
        return self._launch(rows, Us, bases, parameters, voxel=True)

    def close(self):
        """Release owned GPU buffers; repeated calls are harmless."""
        if self._closed:
            return
        if not hasattr(self, "_cuda"):
            self._closed = True
            return
        self._check()
        failures = []
        for pointer, _ in self._buffers.values():
            try:
                pointer.free()
            except Exception as error:
                failures.append(error)
        self._buffers.clear()
        self._configured = False
        self._closed = True
        if failures:
            raise RuntimeError("CUDA buffer cleanup failed: {}".format(failures[0]))

    def __enter__(self):
        """Return this live engine.

        Returns:
            ReconstructionGPU: Context-managed instance.
        """
        self._check()
        return self

    def __exit__(self, exception_type, exception, traceback):
        """Release buffers on success or failure.

        Args:
            exception_type (type or None): Exception class.
            exception (Exception or None): Active exception.
            traceback (object): Exception traceback.
        """
        self.close()

    def __del__(self):
        """Attempt best-effort cleanup during object destruction."""
        try:
            self.close()
        except Exception:
            pass


def validate_against_legacy(sparse_cuda_dict, rot_angles, p, hkls, hkls_sf, B,
                            positions, orientations, **configuration):
    """Compare persistent requests with the existing ForwardComp allocation path.

    Args:
        sparse_cuda_dict (dict): Small experimental subset, at most 1e6 pixels,
            with valid rebuilt frame offsets.
        rot_angles (array-like): Uniform increasing rotation centres in degrees.
        p (dict): Converted ImageD11 geometry.
        hkls (array-like): Shape (h,3), reflection indices.
        hkls_sf (array-like): Shape (h,), reflection intensities.
        B (array-like): Shared (3,3) reciprocal basis, without 2*pi.
        positions (array-like): Shape (n,3), physical sample positions in mm.
        orientations (array-like): Shape (n,3,3), paired candidate rotations.
        **configuration: Additional configure arguments, e.g. y0_mm, Rmax_mm,
            hkls_weight, tol_pixel and f2scan.
    Returns:
        dict: passed, maximum absolute score difference, kernel_sha256 and
            upload counters. AssertionError signals a comparison failure.
    Notes:
        Requires a CUDA host with PyCUDA and its compiler. Runs the original
        ForwardComp class from its source AST to avoid legacy import side
        effects. Both paths use the nominal rotation grid and full-span step.
        It checks allocation-path parity, not unmodified legacy angle handling.
        Regional winner scores are also compared against explicit paired scores;
        tied winners may have different indices but must have equal completeness.
    """
    if len(sparse_cuda_dict["rows"]) > 1000000:
        raise ValueError("Use a small dataset (at most 1e6 pixels) for GPU validation")
    if not len(positions):
        raise ValueError("Provide at least one paired evaluation")
    with ReconstructionGPU(sparse_cuda_dict, rot_angles, batch_size=3) as gpu:
        gpu.configure(p, hkls, hkls_sf, B, **configuration)
        actual = gpu.score_pairs(positions, orientations)
        sparse_bytes = gpu.stats["sparse_bytes"]
        repeated = gpu.score_pairs(positions, orientations)
        np.testing.assert_allclose(actual, repeated, rtol=1e-6, atol=1e-7)
        assert gpu.stats["sparse_bytes"] == sparse_bytes
        source_path = os.path.join(os.path.dirname(__file__), "cuda_forward_comp.py")
        with io.open(source_path, encoding="utf-8-sig") as source:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(source.read(), filename=source_path)
        nodes = [node for node in tree.body
                 if isinstance(node, ast.ClassDef) and node.name == "ForwardComp"]
        if len(nodes) != 1:
            raise ValueError("Could not locate the legacy ForwardComp class")
        _, compiler = _cuda_backend()
        namespace = dict(np=np, cuda=gpu._cuda, SourceModule=compiler,
                         cuda_code=_kernel_source())
        module = ast.Module(body=nodes)
        if hasattr(ast, "TypeIgnore"):
            module.type_ignores = []
        eval(compile(module, source_path, "exec"), namespace)
        reference = namespace["ForwardComp"]()
        try:
            weights = configuration.get("hkls_weight")
            weights = np.ones(len(hkls)) if weights is None else weights
            parameters = np.append(gpu._base, gpu._f2scan).astype(np.float32)
            rot_starts = sparse_cuda_dict.get(
                "rot_start_each_dty", np.full(gpu.nr_dty, gpu.rot_angles[0]))
            reference.allocate_sparse_data(
                np.asarray(hkls), np.asarray(hkls_sf), np.asarray(weights),
                np.asarray(sparse_cuda_dict["dty_indices"]),
                np.asarray(sparse_cuda_dict["nnzs_sum"]),
                np.asarray(sparse_cuda_dict["cols"]),
                np.asarray(sparse_cuda_dict["rows"]),
                np.asarray(sparse_cuda_dict["intensities"]), gpu.dtys,
                gpu.rot_angles, np.asarray(rot_starts), np.asarray(p["RotDet"]), parameters)
            sample = _float_array(p["S"], "S", (3, 3))
            angle = np.deg2rad(p.get("wedge", 0))
            sample = _float_array(np.dot(np.array([[np.cos(angle), 0, np.sin(angle)],
                               [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]]), sample), "S")
            expected = reference.run(np.asarray(positions), np.asarray(orientations),
                                     sample, np.broadcast_to(B, (len(positions), 3, 3)))
        finally:
            reference.cleanup()
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
        # Compare against the exact legacy integer-centre coordinate conversion.
        voxels = np.array([[1, 1, 0, 0, 0]], dtype=np.float32)
        physical = np.array([.0005, .0005, .0005])
        regional = gpu.score_voxels(voxels, orientations, [3, 3, 1], 1)
        pair_scores = gpu.score_orientations(physical, orientations)
        winner = int(regional[0, 9])
        np.testing.assert_allclose(pair_scores[winner, 2], pair_scores[:, 2].max(),
                                   rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(regional[0, 5:8], pair_scores[winner, [0, 1, 3]],
                                   rtol=1e-5, atol=1e-6)
        return dict(passed=True, max_absolute_difference=float(np.max(np.abs(actual - expected))),
                    kernel_sha256=gpu.kernel_sha256, stats=dict(gpu.stats))



def _private_module(module):
    """Copy function bindings into a private namespace without global patching.

    Args:
        module (module): Existing reconstruction or computation module.
    Returns:
        module: Functions sharing a private globals dictionary.
    """
    import types
    proxy = types.ModuleType(module.__name__ + "_persistent")
    proxy.__dict__.update(vars(module))
    for name, value in vars(module).items():
        if isinstance(value, types.FunctionType) and value.__globals__ is vars(module):
            clone = types.FunctionType(value.__code__, proxy.__dict__, value.__name__,
                                       value.__defaults__, value.__closure__)
            if hasattr(value, "__kwdefaults__"):
                clone.__kwdefaults__ = value.__kwdefaults__
            proxy.__dict__[name] = clone
    return proxy


class _ReconstructionSession(object):
    """Bridge legacy calculator lifetimes to one persistent GPU owner."""

    def __init__(self, options, f2scan):
        """Keep engine options and the acquisition mode for this run.

        Args:
            options (dict): ReconstructionGPU constructor options.
            f2scan (bool): Acquisition mode, including orientation-search calls.
        """
        self.options = options
        self.f2scan = f2scan
        self.sparse = None
        self.gpu = None
        self.error = None

    def calculator(self):
        """Return a short-lived legacy interface sharing this session.

        Returns:
            _PersistentCalculator: Adapter with request-local geometry.
        """
        return _PersistentCalculator(self)


class _PersistentCalculator(object):
    """Implement the ForwardComp methods used by the existing Python workflow."""

    def __init__(self, session):
        """Retain the shared owner.

        Args:
            session (_ReconstructionSession): Persistent owner for the whole run.
        """
        self.session = session

    def allocate_sparse_data(self, hkl, hkls_sf, hkls_weight, dty_indices,
                             nnzs_sum, pixel_exp_y, pixel_exp_z, pixel_exp_int,
                             dty_positions, rot_angles, rot_start_each_dty,
                             RotDet, param):
        """Validate dataset identity and upload sparse arrays only on first use.

        Args:
            hkl, hkls_sf, hkls_weight (array-like): Reflection data.
            dty_indices, nnzs_sum (array-like): Absolute and relative start offsets.
            pixel_exp_y, pixel_exp_z, pixel_exp_int (array-like): Full pixel arrays.
            dty_positions (array-like): Translation grid, um.
            rot_angles, rot_start_each_dty (array-like): Rotation grid and origins, deg.
            RotDet (array-like): Detector rotation matrix.
            param (array-like): Existing paired or regional parameter layout.
        """
        owner = self.session
        try:
            if owner.sparse is None:
                raise RuntimeError("Legacy workflow did not register its sparse dataset")
            for key, value in (("cols", pixel_exp_y), ("rows", pixel_exp_z),
                               ("intensities", pixel_exp_int)):
                original, incoming = np.asarray(owner.sparse[key]), np.asarray(value)
                if (original.shape != incoming.shape or original.dtype != incoming.dtype or
                        original.strides != incoming.strides or
                        original.ctypes.data != incoming.ctypes.data):
                    raise ValueError("Persistent reconstruction requires the full unchanged sparse arrays; dty streaming is unsupported")
            sparse = dict(owner.sparse, dtys=dty_positions,
                          rot_start_each_dty=rot_start_each_dty)
            for key, value in (("dty_indices", dty_indices), ("nnzs_sum", nnzs_sum)):
                if not np.array_equal(np.asarray(sparse[key]).ravel(), np.asarray(value).ravel()):
                    raise ValueError("Sparse frame offsets changed during reconstruction")
            if owner.gpu is None:
                owner.gpu = ReconstructionGPU(sparse, rot_angles, **owner.options)
                owner.origins = np.asarray(rot_start_each_dty).copy()
            else:
                grid, _, _ = _rotation_grid(rot_angles, owner.options["rotation_tolerance_frames"])
                if (not np.array_equal(grid, owner.gpu.rot_angles) or
                        not np.array_equal(np.asarray(dty_positions, dtype=np.float32), owner.gpu.dtys) or
                        not np.array_equal(rot_start_each_dty, owner.origins)):
                    raise ValueError("Scan geometry changed during persistent reconstruction")
            self.param = _float_array(param, "legacy parameters").reshape(-1)
            if len(self.param) not in (24, 29):
                raise ValueError("Unsupported legacy scoring parameter layout")
            if (self.param[1] != owner.gpu.nr_rot or self.param[21] != owner.gpu.nr_dty or
                    self.param[2] != np.asarray(hkl).size // 3):
                raise ValueError("Legacy geometry dimensions disagree with uploaded data")
            self.reflections = (hkl, hkls_sf, hkls_weight)
            self.rotation = RotDet
        except Exception as error:
            owner.error = error
            raise

    def _configure(self, S, Bs):
        """Translate legacy geometry while preserving its already-applied wedge.

        Args:
            S (array-like): Wedge-corrected sample matrix.
            Bs (array-like): Reciprocal bases, one per orientation.
        Returns:
            ReconstructionGPU: Configured shared engine.
        """
        values = self.param
        names = ("Energy", "Lsam2det", "dety00", "detz00", "dety0", "detz0",
                 "pixelysize", "pixelzsize", "detysize", "detzsize")
        p = dict(zip(names, values[[0, 3, 4, 5, 6, 7, 8, 9, 10, 11]]))
        p.update(BeamStopY=values[12:14], BeamStopZ=values[14:16],
                 flip_lr_flag=values[19], flip_ud_flag=values[20],
                 RotDet=np.asarray(self.rotation).reshape(3, 3),
                 S=np.asarray(S).reshape(3, 3), wedge=0)
        hkl, sf, weights = self.reflections
        gpu = self.session.gpu
        gpu.configure(p, np.asarray(hkl).reshape(-1, 3), sf,
                      np.asarray(Bs).reshape(-1, 3, 3)[0], hkls_weight=weights,
                      y0_mm=values[16], int_factor=values[17], Rmax_mm=values[18],
                      tol_pixel=values[22], f2scan=self.session.f2scan)
        return gpu

    def run(self, pos, Us, S, Bs):
        """Score paired positions/orientations in bounded GPU batches.

        Args:
            pos, Us, S, Bs (array-like): Legacy position and matrix arrays.
        Returns:
            numpy.ndarray: Four legacy score columns in input order.
        """
        try:
            gpu = self._configure(S, Bs)
            return gpu.score_pairs(np.asarray(pos).reshape(-1, 3),
                                   np.asarray(Us).reshape(-1, 3, 3),
                                   np.asarray(Bs).reshape(-1, 3, 3))
        except Exception as error:
            self.session.error = error
            raise

    def run_fwd_voxel(self, voxel_list, Us, S, Bs):
        """Score regional candidates using current DS scores from the legacy caller.

        Args:
            voxel_list, Us, S, Bs (array-like): Legacy voxel and matrix arrays.
        Returns:
            numpy.ndarray: Ten legacy regional result columns.
        """
        try:
            if len(self.param) != 29:
                raise ValueError("Regional scoring requires 29 geometry parameters")
            gpu = self._configure(S, Bs)
            return gpu.score_voxels(np.asarray(voxel_list).reshape(-1, 5),
                                    np.asarray(Us).reshape(-1, 3, 3),
                                    self.param[23:26], self.param[26],
                                    Bs=np.asarray(Bs).reshape(-1, 3, 3),
                                    intensity_drop_off=self.param[27])
        except Exception as error:
            self.session.error = error
            raise

    def cleanup(self):
        """Keep shared buffers alive until the entire reconstruction finishes."""
        pass


def _persistent_workflow(legacy, session):
    """Bind original orchestration and helpers to private calculator adapters.

    Args:
        legacy (module): Imported cuda_forward_recon module.
        session (_ReconstructionSession): Owner for this invocation only.
    Returns:
        function: Original fwd_recon code with isolated dependency bindings.
    """
    recon = _private_module(legacy)
    comp = _private_module(legacy.cuda_forward_comp)
    sparse = _private_module(legacy.cuda_sparse_pixel)
    original_delete = sparse.sparse_cuda_dict_delete_keys

    def register(sparse_cuda_dict, keys_to_delete=None, verbose=1):
        """Capture full sparse metadata without deleting caller-owned dictionary keys."""
        result = original_delete(dict(sparse_cuda_dict), keys_to_delete, verbose)
        result = _normalize_translation_blocks(
            result, session.options.get('translation_tolerance_percent', 3.5))
        session.sparse = result
        return result

    sparse.sparse_cuda_dict_delete_keys = register
    plan_dty = comp._scoring_dty_ranges

    def scoring_dty_ranges(sparse_data, nr_rot, nr_hkl):
        """Reuse an already uploaded grid without budgeting for a second copy."""
        if session.gpu is not None:
            return [(0, len(sparse_data['dtys']))]
        return plan_dty(sparse_data, nr_rot, nr_hkl)

    def refine_shape(*args, **kwargs):
        """Release scoring buffers before projecting grains and running ASTRA."""
        if session.error is not None:
            raise RuntimeError("Persistent GPU scoring failed: {}".format(session.error))
        if session.gpu is not None:
            session.gpu.close()
        return legacy.refine_grainmap_shape(*args, **kwargs)

    recon.refine_grainmap_shape = refine_shape
    comp._scoring_dty_ranges = scoring_dty_ranges
    comp._chunk_calculator = legacy.cuda_forward_comp._chunk_calculator
    comp.ForwardComp = session.calculator
    comp.cuda_sparse_pixel = sparse
    recon.cuda_forward_comp = comp
    recon.cuda_sparse_pixel = sparse
    return recon.fwd_recon


def fwd_recon_persistent(dset_file, phase_str, *args, **kwargs):
    """Run the existing reconstruction workflow with one persistent GPU engine.

    Args:
        dset_file (str): Existing ImageD11 dataset filename.
        phase_str (str): Phase name in its parameter file.
        *args: Remaining positional arguments of cuda_forward_recon.fwd_recon.
        **kwargs: All existing fwd_recon keywords, plus gpu_batch_size (8192),
            gpu_memory_fraction (0.9), rotation_tolerance_frames (0.05),
            translation_tolerance_percent (3.5, percent of one step), and
            gpu_stats (optional dictionary populated with final upload counters).
    Returns:
        dict: Reconstructed DS, as returned by the original fwd_recon.
    Notes:
        Preserves the original seed selection, sorting, DS updates, final passes,
        plotting and output file writes (including replacement of existing outputs).
        The input DS can be mutated, as in the original workflow. Sparse pixels
        must fit on one GPU; translation streaming is rejected. CPU preparation
        in existing helpers is retained. No imported module globals are patched.
        Descending translations are normalized once before legacy preparation;
        pixel arrays are copied blockwise and caller-owned arrays are unchanged.
        The root f2scan option applies to all scoring stages. Measured angles use
        the engine's nominal-grid approximation. CUDA validation is still required.
    """
    import importlib
    import inspect
    legacy = importlib.import_module("ImageD11.forward_model.cuda_forward_recon")
    options = dict(batch_size=kwargs.pop("gpu_batch_size", 8192),
                   memory_fraction=kwargs.pop("gpu_memory_fraction", 0.9),
                   rotation_tolerance_frames=kwargs.pop("rotation_tolerance_frames", 0.05),
                   translation_tolerance_percent=kwargs.pop("translation_tolerance_percent", 3.5))
    stats = kwargs.pop("gpu_stats", None)
    if stats is not None and not isinstance(stats, dict):
        raise ValueError("gpu_stats must be a dictionary")
    bound = inspect.getcallargs(legacy.fwd_recon, dset_file, phase_str, *args, **kwargs)
    session = _ReconstructionSession(options, bound.get("f2scan", False))
    try:
        result = _persistent_workflow(legacy, session)(**bound)
        if session.error is not None:
            raise RuntimeError("Persistent GPU scoring failed inside the legacy workflow: {}".format(session.error))
        return result
    finally:
        if session.gpu is not None:
            if stats is not None:
                stats.update(session.gpu.stats)
                stats["kernel_sha256"] = session.gpu.kernel_sha256
            session.gpu.close()



def _write_run_config(path, config):
    """Write JSON settings and numeric arrays to a companion HDF5 file.

    Args:
        path (str): New JSON configuration filename.
        config (dict): Run settings, including optional DS, OR and sparse arrays.
    """
    import json
    import h5py
    arrays_path = os.path.splitext(path)[0] + ".h5"
    with h5py.File(arrays_path, "w") as arrays:
        def encode(value):
            """Encode nested values without pickle or executable representations."""
            if isinstance(value, np.ndarray):
                if value.dtype.kind not in "biufc":
                    raise ValueError("Only numeric/Boolean arrays can be stored in job configuration")
                key = str(len(arrays))
                arrays.create_dataset(key, data=value)
                return {"__array__": key}
            if isinstance(value, np.generic):
                return encode(value.item())
            if isinstance(value, dict):
                if "__array__" in value or any(not isinstance(k, string_types) for k in value):
                    raise ValueError("Configuration keys must be strings; __array__ is reserved")
                return {k: encode(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [encode(v) for v in value]
            if value is None or isinstance(value, string_types + integer_types + (bool, float)):
                return value
            raise ValueError("Unsupported configuration value: {}".format(type(value).__name__))
        encoded = encode(config)
    with io.open(path, "w", encoding="utf-8") as stream:
        stream.write(json.dumps(encoded, indent=2, allow_nan=False))


def _read_run_config(path):
    """Restore JSON settings and companion numeric arrays.

    Args:
        path (str): JSON configuration filename.
    Returns:
        dict: Restored run configuration.
    """
    import json
    import h5py
    with io.open(path, encoding="utf-8") as stream:
        config = json.load(stream)
    with h5py.File(os.path.splitext(path)[0] + ".h5", "r") as arrays:
        def decode(value):
            """Restore numeric datasets and nested containers."""
            if isinstance(value, dict):
                if set(value) == {"__array__"}:
                    return arrays[value["__array__"]][()]
                return {k: decode(v) for k, v in value.items()}
            if isinstance(value, list):
                return [decode(v) for v in value]
            return value
        return decode(config)


def _execute_reconstruction(config, stats):
    """Execute one backend in the active Python process.

    Args:
        config (dict): Dataset, phase, backend, environment and reconstruction options.
        stats (dict): Receives persistent-engine counters.
    Returns:
        dict: Reconstructed DS.
    """
    import importlib
    import sys
    expected = config["conda_env"]
    if os.path.basename(os.path.normpath(sys.prefix)) != expected:
        raise RuntimeError("Run this process in environment {}; current prefix is {}".format(expected, sys.prefix))        
    phase = config["phase_str"]
    if phase is None:
        from ImageD11.sinograms import dataset
        phases = dataset.load(config["dset_file"]).get_phases_from_disk().unitcells
        if len(phases) != 1:
            raise ValueError("Specify phase_str when the dataset contains multiple phases")
        phase = next(iter(phases))
    with io.open(__file__, "rb") as stream:
        digest = hashlib.sha256(stream.read()).hexdigest()
    sys.stdout.write("Reconstruction backend: {}\n".format(config["backend"]))
    sys.stdout.write("Python: {}; environment: {}\n".format(sys.executable, sys.prefix))
    sys.stdout.write("Engine: {}; SHA256: {}\n".format(__file__, digest))
    sys.stdout.flush()
    options = dict(config["options"])
    if config["backend"] == "persistent":
        options["gpu_stats"] = stats
        return fwd_recon_persistent(config["dset_file"], phase, **options)
    legacy = importlib.import_module("ImageD11.forward_model.cuda_forward_recon")
    return legacy.fwd_recon(config["dset_file"], phase, **options)


class run_fwd_recon(object):
    """Launch the same reconstruction locally or as a single-GPU SLURM job."""
    def __init__(self, wkdir, phase_str=None, dsmin=None, dsmax=None, y0=0,
         is_um_by_default=True, dmins=None, phase_id=0, minComp=0.45,
         use_cluster=True, cpu_memory=350, script_name='fwd_recon_slurm.sh',
         backend='persistent', dset_file=None, partition='low-gpu',
         cpus_per_task=24, walltime='48:00:00', conda_env='jupyter-slurm',
         module_name='jupyter-slurm/2025.04.5', python_executable='python3',
         code_path=None, **kwargs):
        """Configure a run without submitting it or initializing CUDA.

        Args:
            wkdir (str): Dataset/analysis directory, accessible on the execution host.
            phase_str (str, optional): Phase; omitted only for single-phase datasets.
            dsmin, dsmax (float, optional): Reciprocal-spacing limits, inverse angstrom.
            y0 (float): Rotation-axis offset in units selected below.
            is_um_by_default (bool): Interpret legacy lengths in micrometres.
            dmins (list, optional): Seed spacings; None retains fwd_recon defaults.
            phase_id (int): Output phase identifier.
            minComp (float): Minimum candidate completeness.
            use_cluster (bool): Submit SLURM when True; otherwise return DS locally.
            cpu_memory (int): SLURM host-memory request in GiB.
            script_name (str): Submission script basename within a unique job folder.
            backend (str): persistent or legacy.
            dset_file (str, optional): Explicit dataset path; otherwise require one match.
            partition (str): Site-specific SLURM partition.
            cpus_per_task (int): CPU cores for one process; defaults preserve old launcher.
            walltime (str): SLURM time limit, HH:MM:SS or D-HH:MM:SS.
            conda_env (str): Required environment for local and cluster execution.
            module_name (str): Conda command or absolute path on the cluster host.
            code_path (str, optional): Shared ImageD11 checkout root; defaults to this checkout.
            **kwargs: Use merge_flag=dict(tomo_options=dict(occupancy_threshold=0.5,
                niter=30)) to refine merged shapes with EM_CUDA after indexing.
                Other fwd_recon options and, for persistent mode,
                gpu_batch_size, gpu_memory_fraction, rotation_tolerance_frames,
                and translation_tolerance_percent (default 3.5 percent of a step).
                Large numeric arrays are stored in a job-specific HDF5 file.
        Notes:
            Submit from a Linux host with sbatch and shared dataset/code paths.
            No site-specific module is loaded implicitly. Conda and CUDA must be
            available there. Original reconstruction output/autoload behavior is retained.
        """
        if backend not in ("persistent", "legacy"):
            raise ValueError("backend must be persistent or legacy")
        self.wkdir = os.path.abspath(wkdir)
        if not os.path.isdir(self.wkdir):
            raise ValueError("wkdir must be an existing directory")
        if dset_file is None:
            matches = sorted(name for name in os.listdir(self.wkdir) if name.endswith("_dataset.h5"))
            if len(matches) != 1:
                raise ValueError("Specify dset_file: expected exactly one *_dataset.h5 in wkdir")
            dset_file = matches[0]
        if not os.path.isabs(dset_file):
            dset_file = os.path.join(self.wkdir, dset_file)
        if not os.path.isfile(dset_file):
            raise ValueError("Dataset file does not exist: {}".format(dset_file))
        if os.path.basename(script_name) != script_name or not _fullmatch(r"[A-Za-z0-9_.-]+", script_name):
            raise ValueError("script_name must be a simple filename")
        if not _fullmatch(r"[A-Za-z0-9_,.-]+", partition):
            raise ValueError("Invalid SLURM partition")
        if not _fullmatch(r"(?:[0-9]+-)?[0-9]+:[0-5][0-9]:[0-5][0-9]", walltime):
            raise ValueError("walltime must be HH:MM:SS or D-HH:MM:SS")
        if not _fullmatch(r"[A-Za-z0-9_.-]+", conda_env):
            raise ValueError("conda_env must be an environment name")
        for name, value in (("cpu_memory", cpu_memory), ("cpus_per_task", cpus_per_task)):
            if isinstance(value, bool) or int(value) != value or value < 1:
                raise ValueError("{} must be a positive integer".format(name))
        # Validate keyword names without importing the CUDA reconstruction stack.
        path = os.path.join(os.path.dirname(__file__), "cuda_forward_recon.py")
        with io.open(path, encoding="utf-8-sig") as stream:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(stream.read())
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == "fwd_recon")
        allowed = {getattr(arg, "arg", getattr(arg, "id", None)) for arg in function.args.args}
        engine_options = {"gpu_batch_size", "gpu_memory_fraction", "rotation_tolerance_frames", "translation_tolerance_percent"}
        if backend == "persistent":
            allowed.update(engine_options)
        invalid = set(kwargs) - allowed
        if invalid:
            raise ValueError("Unsupported reconstruction options: {}".format(sorted(invalid)))
        options = dict(kwargs, dsmin=dsmin, dsmax=dsmax, y0=y0,
                       is_um_by_default=is_um_by_default, dmins=dmins,
                       phase_id=phase_id, minComp=minComp)
        self.module_name = module_name
        self.python_executable = python_executable
        self.config = dict(dset_file=os.path.abspath(dset_file), phase_str=phase_str,
                           backend=backend, conda_env=conda_env, options=options)
        self.use_cluster = use_cluster
        self.cpu_memory, self.cpus_per_task = int(cpu_memory), int(cpus_per_task)
        self.partition, self.walltime, self.script_name = partition, walltime, script_name
        self.python_executable = python_executable
        self.code_path = os.path.abspath(code_path or os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
        self.gpu_stats = {}
        self.job_info = None


    def generate_slurm_script(self):
        """
        Write an ESRF-compatible SLURM script and reconstruction configuration.
        Returns:
            script:
                Absolute path of the generated SLURM script.
        """
        import uuid
        if os.name == 'nt':
            raise RuntimeError('Generate and submit SLURM jobs from the ESRF Linux cluster.')
        engine = os.path.join(self.code_path, 'ImageD11', 'forward_model', 'cuda_recon_engine.py')
        if not os.path.isfile(engine):
            raise ValueError('code_path does not contain cuda_recon_engine.py')
        job_dir = os.path.join(self.wkdir, 'slurm_fwd_recon', uuid.uuid4().hex)
        os.makedirs(job_dir)
    
        config_path = os.path.join(job_dir, 'config.json')
        _write_run_config(config_path, self.config)
    
        script = os.path.join(job_dir, self.script_name)
        stdout = os.path.join(job_dir, 'fwd_recon_slurm_%j.out')
        stderr = os.path.join(job_dir, 'fwd_recon_slurm_%j.err')
        command = [self.python_executable, '-u', engine, '--config', config_path]
    
        lines = [
            '#!/bin/bash',
            '#SBATCH --job-name=cuda_fwd_recon',
            '#SBATCH --output={}'.format(_shell_quote(stdout)),
            '#SBATCH --error={}'.format(_shell_quote(stderr)),
            '#SBATCH --partition={}'.format(self.partition),
            '#SBATCH --gres=gpu:1',
            '#SBATCH --nodes=1',
            '#SBATCH --ntasks-per-node=1',
            '#SBATCH --cpus-per-task={}'.format(self.cpus_per_task),
            '#SBATCH --mem={}G'.format(self.cpu_memory),
            '#SBATCH --time={}'.format(self.walltime),
            '',
            'echo "===== JOB START ====="',
            'date',
            '',
            'set -eo pipefail',
            '',
            'if [ "${CONDA_DEFAULT_ENV:-}" != "jupyter-slurm" ]; then',
            '    module load {}'.format(_shell_quote(self.module_name)),
            'fi',
            '',
            'set -u',
            'export OMP_NUM_THREADS=1',
            'export OPENBLAS_NUM_THREADS=1',
            'export MKL_NUM_THREADS=1',
            'export PYTHONPATH={}'.format(_shell_quote(self.code_path)),
            'export PYTHONDONTWRITEBYTECODE=1',
            '',
            'cd {}'.format(_shell_quote(self.wkdir)),
            '',
            'echo "Python executable: $(which python3)"',
            'echo "Conda environment: ${CONDA_DEFAULT_ENV:-none}"',
            '',
            " ".join(_shell_quote(value) for value in command),
            '',
            'echo "===== JOB END ====="',
            'date'
        ]
        with io.open(script, 'w', encoding='utf-8', newline='\n') as stream:
            stream.write('\n'.join(lines) + '\n')
        self.job_info = dict(script=script, config=config_path, stdout=stdout, stderr=stderr,
                             stats=os.path.join(job_dir, 'gpu_stats.json'))    
        return script
        

    def run(self):
        """Execute locally or submit one SLURM job with checked error handling.

        Returns:
            dict: DS locally; job ID and paths for cluster submission.
        """
        if not self.use_cluster:
            self.gpu_stats.clear()
            return _execute_reconstruction(self.config, self.gpu_stats)
        script = self.generate_slurm_script()
        response = _submit_job(script)
        if not _fullmatch(r"[0-9]+(?:;[^\s;]+)?", response):
            raise RuntimeError("Unexpected sbatch response: {}".format(response))
        job_id = response.split(";", 1)[0]
        self.job_info["job_id"] = job_id
        self.job_info["stdout"] = self.job_info["stdout"].replace("%j", job_id)
        self.job_info["stderr"] = self.job_info["stderr"].replace("%j", job_id)
        return dict(self.job_info)


def _run_job_file(path):
    """Run a saved job configuration and persist GPU counters even on failure.

    Args:
        path (str): JSON settings with companion HDF5 arrays.
    """
    import json
    stats = {}
    try:
        _execute_reconstruction(_read_run_config(path), stats)
    finally:
        with io.open(os.path.join(os.path.dirname(path), "gpu_stats.json"), "w", encoding="utf-8") as stream:
            stream.write(json.dumps(stats, indent=2))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run a saved grain reconstruction configuration")
    parser.add_argument("--config", required=True)
    _run_job_file(parser.parse_args().config)
