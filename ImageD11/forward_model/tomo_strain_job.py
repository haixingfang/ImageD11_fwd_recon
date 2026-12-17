"""Run one joint tomographic strain fit locally or from a shared Slurm directory."""
from __future__ import division

import inspect
import json
import logging
import os
import re
import subprocess
import sys
import tempfile

import h5py
import numpy as np

from ImageD11.forward_model import cuda_tomo_refinement as morphology

try:
    from shlex import quote
except ImportError:
    from pipes import quote

_SPARSE_KEYS = ('rows', 'cols', 'intensities', 'nnzs', 'nnzs_sum', 'dty_indices',
                'dtys', 'rots', 'nr_rot_per_dty')


def _write(group, values):
    """Keep map and candidate arrays directly accessible from HDF5."""
    metadata = {}
    for name, value in values.items():
        key = str(name)
        if key == 'history' and isinstance(value, list):
            steps = group.create_group(key)
            for i, step in enumerate(value):
                _write(steps.create_group(str(i)), step)
        elif isinstance(value, dict):
            _write(group.create_group(key), value)
        elif value is None or key == 'limiting_axes':
            metadata[key] = value
        elif group.name != '/DS' and np.isscalar(value):
            item = value.item() if isinstance(value, np.generic) else value
            metadata[key] = item.decode('utf8') if isinstance(item, bytes) else item
        else:
            group.create_dataset(key, data=value)
    if metadata:
        group.attrs['strain_metadata'] = json.dumps(metadata)


def _read(group):
    data = json.loads(group.attrs.get('strain_metadata', '{}'))
    for key, item in group.items():
        if isinstance(item, h5py.Dataset):
            value = item[()]
            if isinstance(value, bytes):
                value = value.decode('utf8')
        elif key == 'history':
            value = [_read(item[str(i)]) for i in range(len(item))]
        else:
            value = _read(item)
        data[int(key) if group.name == '/grains' else key] = value
    return data


def read_tomo_strain_result(filename):
    """Restore the same fit dictionary as refine_grainmap_strain, including failed trials."""
    with h5py.File(filename, 'r') as source:
        if 'grains' not in source or 'tomo_labels' not in source:
            raise ValueError('Expected a tomographic strain result in {}'.format(filename))
        return _read(source)


def _result_path(input_file):
    return os.path.join(os.path.dirname(input_file), 'tomo_strain.h5')


def run_job(input_file):
    """Worker shared by local runs and the batch script."""
    from ImageD11.forward_model.cuda_tomo_strain import refine_grainmap_strain
    output = _result_path(input_file)
    if os.path.exists(output):
        raise IOError('Result already exists in {}'.format(output))
    with h5py.File(input_file, 'r') as source:
        options = _read(source['options'])
        ds = _read(source['DS'])
        if 'sparse_cuda_dict' in source:
            sparse = _read(source['sparse_cuda_dict'])
        else:
            from ImageD11.forward_model.cuda_sparse_pixel import read_sparse_cuda
            path = source.attrs['cuda_peakfile']
            logging.info('Reading sparse pixels from %s', path)
            sparse = read_sparse_cuda(path)
    logging.info('Input %s, phase %s, grain IDs %s', input_file, options['phase_str'],
                 'all' if options['grain_ids'] is None else options['grain_ids'])
    result = refine_grainmap_strain(DS=ds, sparse_cuda_dict=sparse, **options)
    # A preempted job can restart without exposing a partial fit to the notebook.
    with h5py.File(output + '.partial', 'w') as target:
        for key in ('window', 'sigma', 'max_strain', 'phase_str', 'y0'):
            target.attrs[key] = options[key]
        _write(target, result)
    os.rename(output + '.partial', output)
    reports = list(result['grains'].values())
    logging.info('Saved %s for %d grains, %d shapes and %d strain fits accepted', output,
                 len(reports), sum(g['shape_accepted'] for g in reports),
                 sum(g['strain_accepted'] for g in reports))
    return result


class run_tomo_strain(object):
    """Submit a single joint fit, preserving competition for measured pixels.

    wkdir must be accessible from the compute node. Paths are relative to wkdir.
    DS can be a cleaned dictionary or a flat DS HDF5 file. Supply cuda_peakfile
    for an existing sparse file (default sparse_cuda_filter.h5), or supply
    sparse_cuda_dict to snapshot the in-memory measurements. No refiltering
    is performed. Other options pass through to refine_grainmap_strain.

    With use_cluster=True, run() returns the Slurm ID. With use_cluster=False
    it returns the fit. Both write result_file alongside the staged input.
    Each completed outer iteration also updates tmap_file in that directory.
    Optionally give a tmap_file path relative to wkdir for a dedicated output.
    Set keep_iterations=False for only the latest TensorMap, or save_tmap=False
    to disable TensorMap export entirely.
    """

    def __init__(self, wkdir, phase_str, DS, y0, sigma, window, max_strain, grain_ids=None,
                 dset_file=None, cuda_peakfile=None, sparse_cuda_dict=None, use_cluster=True,
                 cpu_memory=350, script_name='tomo_strain_slurm.sh', partition='low-gpu',
                 save_tmap=True, keep_iterations=True, tmap_file=None, **kwargs):
        self.wkdir = os.path.abspath(wkdir)
        if not isinstance(cpu_memory, (int, np.integer)) or cpu_memory <= 0:
            raise ValueError('cpu_memory must be a positive integer in GB')
        if not re.match(r'^[a-zA-Z0-9_.-]+\Z', partition):
            raise ValueError('Expected a single Slurm partition name')
        if not re.match(r'^[a-zA-Z0-9_.-]+\.sh\Z', script_name):
            raise ValueError('Supply a .sh filename without directories')
        if cuda_peakfile is not None and sparse_cuda_dict is not None:
            raise ValueError('Supply only one of cuda_peakfile and sparse_cuda_dict')
        if dset_file is None and any(kwargs.get(k) is None for k in ('geometry', 'B0', 'frame_width', 'fwd_peaks')):
            files = [f for f in os.listdir(self.wkdir) if f.endswith('_dataset.h5')]
            if len(files) != 1:
                raise ValueError('Specify dset_file when wkdir does not contain exactly one *_dataset.h5')
            dset_file = files[0]
        self.dset_file = self._file(dset_file) if dset_file is not None else None
        self.DS = DS
        self.sparse_cuda_dict = sparse_cuda_dict
        self.cuda_peakfile = None
        if sparse_cuda_dict is None:
            self.cuda_peakfile = self._file(cuda_peakfile or 'sparse_cuda_filter.h5')
            with h5py.File(self.cuda_peakfile, 'r') as source:
                missing = set(_SPARSE_KEYS).difference(source.keys())
        else:
            missing = set(_SPARSE_KEYS).difference(sparse_cuda_dict)
        if missing:
            raise ValueError('Missing sparse fields {}'.format(sorted(missing)))
        self.save_tmap = save_tmap
        self._tmap_path = tmap_file
        self.tmap_file = None
        self.args = dict(kwargs, dset_file=self.dset_file, phase_str=phase_str, grain_ids=grain_ids,
                         keep_iterations=keep_iterations,
                         y0=y0, sigma=sigma, window=window, max_strain=max_strain)
        self.use_cluster = use_cluster
        self.cpu_memory = cpu_memory
        self.partition = partition
        self.script_name = script_name
        self.script_path = self.input_file = self.result_file = self.job_id = None

    def _file(self, name):
        path = os.path.abspath(os.path.join(self.wkdir, name))
        if not os.path.isfile(path):
            raise IOError('Cannot find {}'.format(path))
        return path

    def _stage(self):
        from ImageD11.forward_model.cuda_tomo_strain import refine_grainmap_strain
        from ImageD11.forward_model.cuda_forward_strain import _positive_vector
        ds = self.DS
        if not isinstance(ds, dict):
            with h5py.File(self._file(ds), 'r') as source:
                ds = _read(source['DS'] if 'DS' in source else source)
        missing = sorted(set(('labels', 'U', 'B', 'mask', 'voxel_size')).difference(ds))
        if missing:
            raise ValueError('Missing DS fields {}'.format(missing))
        options = dict(self.args)
        bound = inspect.getcallargs(refine_grainmap_strain, DS=ds, sparse_cuda_dict=None, **options)
        if options.get('merge_options') is not None:
            from ImageD11.forward_model.sparse_pixel_merge import affine_schedule
            affine_schedule(bound['merge_options'], bound['max_outer'])
        _positive_vector(options['sigma'], 4, 'sigma')
        _positive_vector(options['window'], 3, 'window')
        if not 0 < options['max_strain'] < 1./3.:
            raise ValueError('Check max_strain')
        ids = sorted(morphology.get_grain_properties(ds, grain_ids=options['grain_ids']))
        if options['grain_ids'] is not None:
            options['grain_ids'] = ids
        folder = os.path.join(self.wkdir, 'slurm_tomo_strain')
        if not os.path.isdir(folder):
            os.makedirs(folder)
        directory = tempfile.mkdtemp(prefix='fit_', dir=folder)
        self.input_file = os.path.join(directory, 'input.h5')
        self.result_file = _result_path(self.input_file)
        self.tmap_file = None
        if self.save_tmap:
            stem = os.path.splitext(os.path.basename(self.dset_file or 'sample.h5'))[0]
            if stem.endswith('_dataset'):
                stem = stem[:-len('_dataset')]
            phase = options['phase_str'].replace('/', '_').replace('\\', '_')
            name = '{}_fwd_refined_tmap_{}.h5'.format(stem, phase)
            self.tmap_file = os.path.join(directory, name)
            if self._tmap_path is not None:
                self.tmap_file = os.path.abspath(os.path.join(self.wkdir, self._tmap_path))
                if os.path.exists(self.tmap_file):
                    raise IOError('TensorMap output already exists in {}'.format(self.tmap_file))
                if not os.path.isdir(os.path.dirname(self.tmap_file)):
                    raise IOError('Missing TensorMap directory for {}'.format(self.tmap_file))
            print('TensorMap file {}'.format(self.tmap_file))
        options['tmap_file'] = self.tmap_file
        with h5py.File(self.input_file, 'w') as target:
            _write(target.create_group('options'), options)
            _write(target.create_group('DS'), ds)
            if self.sparse_cuda_dict is None:
                target.attrs['cuda_peakfile'] = self.cuda_peakfile
            else:
                keys = _SPARSE_KEYS + ('rot_angles', 'dty_positions', 'rot_start_each_dty')
                _write(target.create_group('sparse_cuda_dict'),
                       dict((k, self.sparse_cuda_dict[k]) for k in keys if k in self.sparse_cuda_dict))
        print('Staged {} grains in {}'.format(len(ids), self.input_file))
        print('Result file {}'.format(self.result_file))
        return directory

    def generate_slurm_script(self):
        """Freeze the current inputs in a new directory and return the script path."""
        directory = self._stage()
        code = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        script = """#!/bin/bash
#SBATCH --job-name=cuda_tomo_strain
#SBATCH --output="{folder}/tomo_strain_%j.out"
#SBATCH --error="{folder}/tomo_strain_%j.err"
#SBATCH --partition={partition}
#SBATCH --gres=gpu:1
#SBATCH --nodes=1 --cpus-per-task=24 --ntasks-per-node=1
#SBATCH --mem={memory}G
#SBATCH --time=48:00:00

set -e
module load jupyter-slurm/2025.04.5
cd {workdir}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH={code}:"${{PYTHONPATH:-}}"
echo "===== JOB START ====="
date
python3 -u -m ImageD11.forward_model.tomo_strain_job {input_file}
echo "===== JOB END ====="
date
""".format(folder=directory, partition=self.partition, memory=self.cpu_memory,
           workdir=quote(self.wkdir), code=quote(code), input_file=quote(self.input_file))
        self.script_path = os.path.join(directory, self.script_name)
        with open(self.script_path, 'wb') as output:
            output.write(script.encode('utf8'))
        self.job_id = None
        return self.script_path

    def run(self):
        """Submit the prepared script once or execute the same worker locally."""
        if not self.use_cluster:
            if self.input_file is None or os.path.exists(self.result_file):
                self._stage()
            return run_job(self.input_file)
        if self.job_id is not None:
            raise RuntimeError('Already submitted job {}. Generate a new script to rerun.'.format(self.job_id))
        if self.script_path is None:
            self.generate_slurm_script()
        response = subprocess.check_output(['sbatch', '--parsable', self.script_path])
        self.job_id = response.decode('utf8').strip().split(';')[0]
        print('Submitted Slurm job {} from {}'.format(self.job_id, self.script_path))
        return self.job_id


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    run_job(sys.argv[1])
