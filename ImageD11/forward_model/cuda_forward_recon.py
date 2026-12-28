# cuda_forward_recon.py
# reconstruct grain and strain maps using a forward model approach
# calls many functions in cuda_forward_calc.py and cuda_forward_comp.py
# Two distinct methods to perform reconstruction:
# 1) fwd_recon, ranking completeness of seeding points followed by local sampling
# 2) fwd_recon_G, ranking matched G vectors followed by local sampling
# essetial required inputs:
#         ImageD11 dataset object
#         sparse files
#         phase_str
#         ds_max
#         y0
# since March 2026
# Haixing Fang, haixing.fang@esrf.fr

try:
    import pycuda.driver as cuda
    import pycuda.autoinit
    from pycuda.compiler import SourceModule
except Exception as e:
    print("no CUDA-capable device")
    print(e)
import atexit
import hashlib
import numpy as np
from scipy.spatial import KDTree
from scipy.ndimage import distance_transform_edt
from functools import partial
import matplotlib.pyplot as plt
import h5py
import os, sys, glob
import argparse
import logging
import time
from timeit import default_timer as timer

import ImageD11.sinograms.dataset
import ImageD11.parameters
import ImageD11.cImageD11
import ImageD11.sinograms

from ImageD11.forward_model import pars_conversion
from ImageD11.forward_model import forward_model
from ImageD11.forward_model import io
from ImageD11.forward_model import grainmaps
from ImageD11.forward_model import forward_projector
from ImageD11.forward_model import ori_converter
from ImageD11.forward_model import regional_indexing

from ImageD11.peakselect import select_ring_peaks_by_intensity
from ImageD11.sinograms.tensor_map import TensorMap

import inspect
import xfab
import fabio
import subprocess

try:
    from ImageD11.forward_model import cuda_forward_calc
    from ImageD11.forward_model import cuda_forward_comp
    from ImageD11.forward_model import cuda_sparse_pixel
except Exception as e:
    print("Failed to import: {}".format(e))
    print("Try again with the import")
    import cuda_sparse_pixel
    import cuda_forward_calc
    import cuda_forward_comp

logging.basicConfig(
    level=logging.INFO,
    stream=sys.stdout,
    force=True
)


class _ReconCache(object):
    """Immutable CPU-side context shared by one fwd_recon invocation.

    Holds dataset, geometry, phase, mask and reflection quantities that are
    identical for every seed position. Downstream scoring functions accept this
    object via the ``_cache`` keyword and skip reloading/recomputing these
    values. The object is write-protected so callers cannot accidentally mutate
    the shared context. ``cuda_recon_engine`` passes ``_cache=None`` implicitly,
    which keeps the legacy loading path unchanged.
    """

    __slots__ = ("ds", "p", "ucell", "crystal_system", "voxel_size",
                 "sample_mask_file", "Rmax_from_mask",
                 "dsmax", "hkls", "hkls_sf", "hkls_weight", "B0",
                 "RotDet", "S", "rot_angles", "nr_rot",
                 "rot_start_each_dty", "flip_lr_flag", "flip_ud_flag")

    def __init__(self, **kwargs):
        unknown = set(kwargs) - set(self.__slots__)
        if unknown:
            raise ValueError("Unknown _ReconCache fields: {}".format(sorted(unknown)))
        for key, value in kwargs.items():
            object.__setattr__(self, key, value)
        for key in ("rot_angles", "hkls", "hkls_sf", "hkls_weight"):
            value = getattr(self, key, None)
            if isinstance(value, np.ndarray):
                value.setflags(write=False)

    def __setattr__(self, name, value):
        raise AttributeError("_ReconCache is immutable")


def _build_recon_cache(dset_file, phase_str, sample_mask_file, voxel_size,
                       dsmax, y0, is_um_by_default, SF_normalized,
                       twin_recon, f2scan, ds=None, sparse_cuda_dict=None,
                       ds_tol=0.005, chunk_size=50, cuda_peakfile='sparse_cuda.h5',
                       prefiltered=False, verbose=1, hkls=None, hkls_sf=None, mask_radius_mm=None):
    """Load all phase/geometry/mask quantities once for a reconstruction run.

    The body mirrors the original inline reading logic line by line so numeric
    values stay bit-identical. ``Rmax_from_mask`` follows the mask-bounding-box
    formula used by ``fwd_comp_for_one_position``. ``ds_fwd_voxel`` keeps its
    own Rmax computation because that one is based on ``DS['mask']`` (dynamic),
    not the on-disk mask file.
    """
    if ds is None:
        ds = ImageD11.sinograms.dataset.load(dset_file)
    if verbose >= 2:
        logging.info('Loading par file:')
        logging.info(ds.parfile)
    pars = ImageD11.parameters.read_par_file(ds.parfile)
    p = pars_conversion.convert_ImageD11pars2p(pars)
    ds.phases = ds.get_phases_from_disk()
    ucell = ds.phases.unitcells[phase_str]
    crystal_system = cuda_forward_comp.get_crystal_system_from_spacegroup(ucell.spacegroup)

    if voxel_size is None:
        voxel_size = ds.ystep

    Rmax_from_mask = mask_radius_mm
    if Rmax_from_mask is None:
        if sample_mask_file is None:
            sample_mask_file = os.path.join(ds.analysispath, 'sample_mask.edf')
        elif not os.path.isabs(sample_mask_file):
            sample_mask_file = os.path.join(ds.analysispath, sample_mask_file)
        if verbose >= 0:
            logging.info("Loading sample mask from {}".format(sample_mask_file))
        mask = np.rot90(fabio.open(sample_mask_file).data)
        mask_ind = np.argwhere(mask)
        pitch = voxel_size/1000. if is_um_by_default else voxel_size
        Rmax_from_mask = pitch*np.sqrt(np.sum(np.ptp(mask_ind, axis=0)**2))/2

    ttheta = np.arctan(np.sqrt((p['detysize']/2*p['pixelysize'])**2 + (p['detzsize']/2*p['pixelzsize'])**2) / p['Lsam2det'])
    if dsmax is None:
        dsmax = 2*np.sin(ttheta/2)/p['wavelength']

    if sparse_cuda_dict is None:
        sparse_cuda_dict = cuda_sparse_pixel.auto_load_and_filter_sparse_cuda(
            dset_file, phase_str, dsmax=dsmax, ds_tol=ds_tol, y0=y0,
            is_um_by_default=is_um_by_default, cuda_peakfile=cuda_peakfile,
            chunk_size=chunk_size, f2scan=f2scan, prefiltered=prefiltered,
            verbose=verbose)

    if hkls is None or hkls_sf is None:
        if SF_normalized is None:
            try:
                cf = ds.get_cf_2d()
                ds.update_colfile_pars(cf)
                cf_strong = select_ring_peaks_by_intensity(cf, frac=0.99, dsmax=dsmax, dstol=0.005,
                                                           ucell=ucell, doplot=None)
                hkls, hkls_sf = cuda_forward_comp.get_SF_normalized_from_cf(cf_strong, ucell, dsmax=dsmax)
            except Exception as e:
                logging.error("Failed to compute hkls_sf: {}".format(e))
                logging.info("I am going to roughly estimate the structure factor")
                _, hkls = forward_model.get_hkls(ucell, dsmax=dsmax, verbose=verbose)
                hkls_sf = np.empty(hkls.shape[0], dtype='float')
                for i, hkl in enumerate(hkls):
                    hkls_sf[i] = 1 / (hkl[0]**2 + hkl[1]**2 + hkl[2]**2)
                hkls_sf = hkls_sf/max(hkls_sf)*100
        else:
            ucell.makerings(dsmax+0.1)
            hkls, hkls_sf = cuda_forward_comp.get_SF_normalized_from_cf(
                None, ucell=ucell, dsmax=dsmax, SF_normalized=SF_normalized, verbose=verbose)

    hkls_weight = cuda_forward_comp.get_hkls_weight(twin_recon, crystal_system, hkls)
    B0 = xfab.tools.form_b_mat(ucell.lattice_parameters)/(2*np.pi)

    RotDet = p['RotDet']
    S = p['S']
    if p['wedge'] != 0:
        print('Got non-zero wedge angle: {} deg'.format(p['wedge']))
        w = np.radians(p['wedge'])
        W = np.array([[np.cos(w), 0, np.sin(w)],
                      [0, 1, 0],
                      [-np.sin(w), 0, np.cos(w)]], dtype='float')
        S = np.dot(W, S)

    if ds.omega.shape[0] > 1:
        rot_angles = np.asarray(ds.omega[0]).copy()
        rot_angles.sort()
        nr_rot = rot_angles.shape[0]
    else:
        rot_angles = np.asarray(ds.obincens).copy()
        rot_angles.sort()
        nr_rot = len(rot_angles)

    if 'rot_start_each_dty' in sparse_cuda_dict.keys():
        rot_start_each_dty = np.asarray(sparse_cuda_dict['rot_start_each_dty'])
    else:
        rot_start_each_dty = np.repeat(rot_angles[0], sparse_cuda_dict['dtys'].shape[0])

    flip_lr_flag = 1 if p['flip_lr_flag'] else 0
    flip_ud_flag = 1 if p['flip_ud_flag'] else 0

    return _ReconCache(
        ds=ds, p=p, ucell=ucell, crystal_system=crystal_system,
        voxel_size=voxel_size, sample_mask_file=sample_mask_file,
        Rmax_from_mask=Rmax_from_mask,
        dsmax=dsmax, hkls=hkls, hkls_sf=hkls_sf, hkls_weight=hkls_weight,
        B0=B0, RotDet=RotDet, S=S, rot_angles=rot_angles, nr_rot=nr_rot,
        rot_start_each_dty=rot_start_each_dty,
        flip_lr_flag=flip_lr_flag, flip_ud_flag=flip_ud_flag)


# CUDA kernel code to do reconstruction for scanning 3DXRD
# It requires:
#            - a sample mask, the reconstructed grain map will have the same dimension as the mask
#            - geometry parameters
#            - ds dataset class
#            - phase_str
#            - y0 in [um], which is not recorded with ds yet; it should be saved within ds in the future


cuda_code = """
#define PI 3.1415926f

__device__ void find_omega_solution(float const *Gw, float const Glen, float const theta, float *Omega_sol)
{
    float a, b, c, d, sqD;
    float comega, somega;
    a = Gw[0]/Glen;
    b = -Gw[1]/Glen;
    c = (cos(2*theta)-1)/sqrt(2*(1-cos(2*theta)));
    d = a*a + b*b;
    sqD = d - c*c;

    if (sqD > 0){
        sqD=sqrt(sqD);
        comega = (a*c + b*sqD)/d;
        somega = (b*c - a*sqD)/d;
        Omega_sol[0] = acos(comega);
        if (somega < 0)
        {
            Omega_sol[0] = -Omega_sol[0];
        }
        comega = comega - 2*b*sqD/d;
        somega = somega + 2*a*sqD/d;
        Omega_sol[1] = acos(comega);
        if (somega < 0){
            Omega_sol[1] = -Omega_sol[1];
        }
        // bring the solution to the range of [0 2*pi]
        for (int m = 0; m < 2; m++){
            if (Omega_sol[m] < 0){
                Omega_sol[m] =2*PI+Omega_sol[m];
            }
        }
    }
    else{
        Omega_sol[0] = NAN;
        Omega_sol[1] = NAN;
    }
}


/* The computational routine */
__device__ void Forward_Gt(float const *U, float const *S, float const *B, float const *hkl,
                           float const *rot_angles, int const nr_hkl, int const nr_rot,
                           float const Klen, float const tth_max, int const idx, float *Out)
{
    // temp parameters during computation
    float omega, Glen;
    float Omega_sol[2];
    float Omega[9]= {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    float tmp[3],tmp1[3],Gw[3], Gt[3];
    // const float rot_step = rot_angles[1]-rot_angles[0];
    const float rot_step = (rot_angles[nr_rot-1] - rot_angles[0]) / (nr_rot-1);
    float theta, rot, tth_deg;
    float konst;
    int count = 0;
    
    // initialize
    for (int k = 0; k < nr_hkl*2*20; k++){
        Out[k] = 0.0f;
    }
    for (int j = 0; j < nr_hkl; j++){
        // matrix multiplication S*U*B*hkl
        // matrices are stored like this:
        // m(0) m(1) m(2)
        // M = m(3) m(4) m(5)
        // m(6) m(7) m(8)
        tmp[0]=B[0]*hkl[0+j*3] + B[1]*hkl[1+j*3] + B[2]*hkl[2+j*3];
        tmp[1]=B[3]*hkl[0+j*3] + B[4]*hkl[1+j*3] + B[5]*hkl[2+j*3];
        tmp[2]=B[6]*hkl[0+j*3] + B[7]*hkl[1+j*3] + B[8]*hkl[2+j*3];
        tmp1[0]=U[0]*tmp[0] + U[1]* tmp[1] + U[2]* tmp[2];
        tmp1[1]=U[3]*tmp[0] + U[4]* tmp[1] + U[5]* tmp[2];
        tmp1[2]=U[6]*tmp[0] + U[7]* tmp[1] + U[8]* tmp[2];
        Gw[0]=S[0]*tmp1[0] + S[1]* tmp1[1] + S[2]* tmp1[2];
        Gw[1]=S[3]*tmp1[0] + S[4]* tmp1[1] + S[5]* tmp1[2];
        Gw[2]=S[6]*tmp1[0] + S[7]* tmp1[1] + S[8]* tmp1[2];

        Glen = sqrt(Gw[0]*Gw[0] + Gw[1]*Gw[1] + Gw[2]*Gw[2]);
        
        if (Glen/(2*Klen) >= 1.0f || Glen/(2*Klen) <= -1.0f) continue;
        theta = asin(Glen/(2*Klen));
        tth_deg = 2*theta*180/PI; // [deg]
        
        // find Omega
        find_omega_solution(Gw, Glen, theta, Omega_sol);
        for (int i = 0; i < 2; i++){
            if (!isnan(Omega_sol[i])){
                // bring the omega solution from [0, 2*pi] to [rot_start, 2*pi+rot_start]
                if (rot_angles[0] < 0 && Omega_sol[i]>(2*PI + rot_angles[0]*PI/180)) {
                    omega = Omega_sol[i] - 2*PI; // [rad]
                }
                else {
                    omega = Omega_sol[i]; // [rad]
                }
                rot = omega*180/PI;   // rotation angle [deg]
                Omega[0] = cos(omega);
                Omega[1] = -sin(omega);
                Omega[3] = sin(omega);
                Omega[4] = cos(omega);

                Gt[0]=Omega[0]*Gw[0] + Omega[1]* Gw[1] + Omega[2]* Gw[2];
                Gt[1]=Omega[3]*Gw[0] + Omega[4]* Gw[1] + Omega[5]* Gw[2];
                Gt[2]=Omega[6]*Gw[0] + Omega[7]* Gw[1] + Omega[8]* Gw[2];

                konst=sqrt(Gt[1]*Gt[1]+Gt[2]*Gt[2]);

                // Check for division by zero
                if (konst < 1e-10f) continue;

                // hit in the experimental rotation range
                if (rot>rot_angles[0]-rot_step/2 && rot<rot_angles[nr_rot-1]+rot_step/2 && tth_deg<tth_max){
                    // save outputs
                    if (count < nr_hkl*2) {
                        int output_index = count * 20;
                        Out[output_index+0] = rot;                 // omega angle [deg]
                        Out[output_index+1] = hkl[0+j*3];          // h
                        Out[output_index+2] = hkl[1+j*3];          // k
                        Out[output_index+3] = hkl[2+j*3];          // l
                        Out[output_index+4] = 2*theta*180/PI;      // 2-theta [deg]
                        Out[output_index+5] = Gw[0];               // export G vector in sample system, to be consistent with ImageD11 column file, [gx, gy, gz]
                        Out[output_index+6] = Gw[1];
                        Out[output_index+7] = Gw[2];
                        Out[output_index+8] = konst;
                        Out[output_index+9] = Glen;               // 1/d_hkl because B does not contain 2*pi, so no need to divided by 2*pi here [angstrom^-1]
                        Out[output_index+10] = idx;
                        for (int m = 0; m < 9; m++){
                            Out[output_index+11+m] = U[m];
                        }
                        count++;
                    }
                }
            } // end if for valid or not of an omega solution
        } // end loop for all omega solutions
    } // end loop for all the hkl families
}


/*
* Device code
*/
 __global__ void forward_Gt_kernel(
                   float const * __restrict__ Us,                 // list of U matrices
                   float const * __restrict__ S,                  // 3*3 S matrix
                   float const * __restrict__ B,                 // 3*3 B matrix
                   float const * __restrict__ hkl,
                   float const * __restrict__ rot_angles,
                   float const * __restrict__ param,             // 4 parameters
                   float* __restrict__ Output,                   // Output for each position [nr_U * nr_hkl*2*20]
                   int const nr_U)                          
 {
        // get parameters from input arguments
        // const float Klen = 2*PI*param[0]/12.3984; // param[0] is X-ray energy in keV
        const float Klen = param[0]/12.3984; // param[0] is X-ray energy in keV, not adding 2*pi to be consistent with B matrix that has no 2*pi
        const int nr_hkl = (int)param[1];
        const int nr_rot = (int)param[2];
        const float tth_max = param[3];

        // temp parameters during computation
        float U[9];
        int const idx = blockDim.x * blockIdx.x + threadIdx.x;
        if (idx < nr_U){
            // U matrix
            for(int i=0; i<9; i++) {
                U[i] = Us[idx*9+i];
            }

            // Calculate output offset for this position
            const int output_offset = idx * nr_hkl * 2 * 20;
            float* U_output = &Output[output_offset];

            // Call ForwardCalc with pre-allocated output section
            Forward_Gt(U, S, B, hkl, rot_angles, nr_hkl, nr_rot, Klen, tth_max, idx, U_output);
        } // end loop for all the U orientations
}


/* The computational routine */
__device__ void Forward_Gt_match(float const *pos, float const *U, float const *S, float const *B,
                          float const *hkl, long long const *omega_indices, float const *cf_gx,
                          float const *cf_gy, float const *cf_gz, float const *cf_sum_intensity,
                          float const *rot_angles, float const *rot_angles_temp, float const *RotDet, int const nr_hkl,
                          int const nr_rot, int const nr_rot_temp, float const y0, float const Lsam2det,
                          float const dety00, float const detz00, float const dety0, float const detz0,
                          float const Klen, float const pixelysize, float const pixelzsize,
                          int const detysize, int const detzsize, float const BeamStopY0,
                          float const BeamStopY1, float const BeamStopZ0, float const BeamStopZ1,
                          int const flip_lr_flag, int const flip_ud_flag, float const ang_threshold, float const dty_middle,
                          float *Out)
{
    // temp parameters during computation
    float omega, Glen;
    float Omega_sol[2];
    // float pos1_temp;
    float Omega[9]= {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    float tmp[3],tmp1[3],Gw[3], Gt[3];
    float theta, rot;
    float diffvec, konst, dety22, detz22, t;
    float SamposW[3], center[3];
    float K_out_unit[3], dg[3];
    float dety, detz;
    int pixel_det[2];
    // const float rot_step = rot_angles[1]-rot_angles[0];
    const float rot_step = (rot_angles[nr_rot-1] - rot_angles[0]) / (nr_rot-1);
    
    float dty, denom1, denom2;
    int proj_ind_start;
    
    // define int64 for indices
    long long StartInd, EndInd;

    float K_exp_norm, ang;

    // define the extra half range to consider searching
    int N_extra;
    N_extra = round(ang_threshold/(10*rot_step));
    if (N_extra < 1){
        N_extra = 1;  // it needs to be >= 1
    }
    
    // initialize
    for (int k = 0; k < 5; k++){
        Out[k] = 0.0f;
    }
    for (int j = 0; j < nr_hkl; j++){
        // matrix multiplication S*U*B*hkl
        // matrices are stored like this:
        // m(0) m(1) m(2)
        // M = m(3) m(4) m(5)
        // m(6) m(7) m(8)
        tmp[0]=B[0]*hkl[0+j*3] + B[1]*hkl[1+j*3] + B[2]*hkl[2+j*3];
        tmp[1]=B[3]*hkl[0+j*3] + B[4]*hkl[1+j*3] + B[5]*hkl[2+j*3];
        tmp[2]=B[6]*hkl[0+j*3] + B[7]*hkl[1+j*3] + B[8]*hkl[2+j*3];
        tmp1[0]=U[0]*tmp[0] + U[1]* tmp[1] + U[2]* tmp[2];
        tmp1[1]=U[3]*tmp[0] + U[4]* tmp[1] + U[5]* tmp[2];
        tmp1[2]=U[6]*tmp[0] + U[7]* tmp[1] + U[8]* tmp[2];
        Gw[0]=S[0]*tmp1[0] + S[1]* tmp1[1] + S[2]* tmp1[2];
        Gw[1]=S[3]*tmp1[0] + S[4]* tmp1[1] + S[5]* tmp1[2];
        Gw[2]=S[6]*tmp1[0] + S[7]* tmp1[1] + S[8]* tmp1[2];

        Glen = sqrt(Gw[0]*Gw[0] + Gw[1]*Gw[1] + Gw[2]*Gw[2]);
        
        if (Glen/(2*Klen) >= 1.0f || Glen/(2*Klen) <= -1.0f) continue;
        theta = asin(Glen/(2*Klen));
        
        // find Omega
        find_omega_solution(Gw, Glen, theta, Omega_sol);
        for (int i = 0; i < 2; i++){
            if (!isnan(Omega_sol[i])){
                // bring the omega solution from [0, 2*pi] to [rot_start, 2*pi+rot_start]
                if (rot_angles[0] < 0 && Omega_sol[i]>(2*PI + rot_angles[0]*PI/180)) {
                    omega = Omega_sol[i] - 2*PI; // [rad]
                }
                else {
                    omega = Omega_sol[i]; // [rad]
                }
                rot = omega*180/PI;   // rotation angle [deg]
                Omega[0] = cos(omega);
                Omega[1] = -sin(omega);
                Omega[3] = sin(omega);
                Omega[4] = cos(omega);
                // find dty values where the voxel is in the beam, see ImageD11.sinograms.geometry.dty_values_grain_in_beam_sincos
                dty = y0 - pos[0] * Omega[3] - pos[1] * Omega[4];    // pos is the position in sample coordinate system
                // pos1_temp = pos[1] + dty - dty_middle/1000;          // pos is updated to be the sample position where the voxel is translated to be in the beam system

                // SamposW is laboratory position
                tmp[0]=S[0]*pos[0] + S[1]* pos[1] + S[2]* pos[2];
                tmp[1]=S[3]*pos[0] + S[4]* pos[1] + S[5]* pos[2];
                tmp[2]=S[6]*pos[0] + S[7]* pos[1] + S[8]* pos[2];
                SamposW[0]=Omega[0]*tmp[0] + Omega[1]* tmp[1] + Omega[2]* tmp[2];
                SamposW[1]=Omega[3]*tmp[0] + Omega[4]* tmp[1] + Omega[5]* tmp[2];
                SamposW[2]=Omega[6]*tmp[0] + Omega[7]* tmp[1] + Omega[8]* tmp[2];
                SamposW[1]+=(dty - y0);
                // pos1_temp = SamposW[1];
                
                Gt[0]=Omega[0]*Gw[0] + Omega[1]* Gw[1] + Omega[2]* Gw[2];
                Gt[1]=Omega[3]*Gw[0] + Omega[4]* Gw[1] + Omega[5]* Gw[2];
                Gt[2]=Omega[6]*Gw[0] + Omega[7]* Gw[1] + Omega[8]* Gw[2];

                center[0] = Lsam2det-SamposW[0];
                center[1] = SamposW[1];
                center[2] = SamposW[2];

                diffvec = (Lsam2det-SamposW[0])*tan(2*theta); // [mm]
                konst=sqrt(Gt[1]*Gt[1]+Gt[2]*Gt[2]);

                // Check for division by zero
                if (konst < 1e-10f) continue;
                
                dety22 = (center[1]+ (diffvec*Gt[1]/konst)); // dety [mm]
                detz22 = (center[2]+ (diffvec*Gt[2]/konst)); // detz [mm]

                // Calculate denominator with safety check
                denom1 = sqrt((Lsam2det-SamposW[0])*(Lsam2det-SamposW[0]) +
                                   (dety22-SamposW[1])*(dety22-SamposW[1]) +
                                   (detz22-SamposW[2])*(detz22-SamposW[2]));
                if (denom1 < 1e-10f) continue;
                
                K_out_unit[0] = (Lsam2det - SamposW[0]) / denom1;
                K_out_unit[1] = (dety22 - SamposW[1]) / denom1;
                K_out_unit[2] = (detz22 - SamposW[2]) / denom1;

                denom2 = (RotDet[0]*K_out_unit[0] + RotDet[3]*K_out_unit[1] + RotDet[6]*K_out_unit[2]);
                if (fabs(denom2) < 1e-10f) continue;
                t = (RotDet[0]*(Lsam2det-SamposW[0]) + RotDet[3]*(dety00-SamposW[1]) + RotDet[6]*(detz00-SamposW[2])) / denom2;

                dg[0] = SamposW[0] + t*K_out_unit[0] - Lsam2det;
                dg[1] = SamposW[1] + t*K_out_unit[1] - dety00;
                dg[2] = SamposW[2] + t*K_out_unit[2] - detz00;
                dety22 = RotDet[1]*dg[0] + RotDet[4]*dg[1] + RotDet[7]*dg[2]; // [mm]
                detz22 = RotDet[2]*dg[0] + RotDet[5]*dg[1] + RotDet[8]*dg[2]; // [mm]

                //printf("det = [%f %f]", dety22, detz22);
                dety = -dety22/pixelysize+dety0; // [pixel]
                detz = -detz22/pixelzsize+detz0; // [pixel]

                if (flip_lr_flag==1){
                    dety=detysize-dety+2*(dety0-detysize/2);
                }
                if (flip_ud_flag==1){
                    detz=detzsize-detz+2*(detz0-detzsize/2);
                }
                pixel_det[0] = round(dety);
                pixel_det[1] = round(detz);
                // hit onto the detector
                if (rot>rot_angles[0]-rot_step/2 && rot<rot_angles[nr_rot-1]+rot_step/2 &&
                    pixel_det[0]>=1 && pixel_det[0]<=detysize && pixel_det[1]>=1 && pixel_det[1]<=detzsize &&
                    !(pixel_det[0]>=BeamStopY0 && pixel_det[0]<=BeamStopY1 && 
                        pixel_det[1]>=BeamStopZ0 && pixel_det[1]<=BeamStopZ1)){

                    // printf("dty, rot = [%f %f], pixel_det = [%d %d]", dty, rot, pixel_det[0], pixel_det[1]);
                    
                    Out[0] += 1; // Nr_simu
                    
                    // find rotation angle (i.e. projection) indices
                    // proj_ind_start = round((rot-rot_angles_temp[0]-rot_step/2)/rot_step);
                    // if (proj_ind_start<N_extra){
                    //    proj_ind_start = N_extra;
                    // }
                    // if (proj_ind_start>nr_rot_temp-N_extra){
                    //    proj_ind_start = nr_rot_temp-N_extra-1;
                    //}
                    // find StartInd and EndInd to look for corresponding experimental peaks
                    // StartInd = omega_indices[proj_ind_start-N_extra];
                    // EndInd = omega_indices[proj_ind_start+N_extra];

                    // Locate the omega bin containing the predicted rotation.
                    proj_ind_start = (int)floorf((rot - rot_angles_temp[0])/rot_step + 0.5f);
                    // Search the central bin and N_extra bins on each side.
                    int first_bin = proj_ind_start - N_extra;
                    int end_bin = proj_ind_start + N_extra + 1;
                    if (first_bin < 0) {
                        first_bin = 0;
                    }
                    if (end_bin > nr_rot_temp) {
                        end_bin = nr_rot_temp;
                    }
                    if (first_bin >= end_bin) {
                        continue;
                    }
                    StartInd = omega_indices[first_bin];
                    EndInd = omega_indices[end_bin];

                    // linear search
                    bool matched = false;
                    long long best_match_index = -1;
                    float best_ang = ang_threshold;
                    for (long long k = StartInd; k < EndInd; k++) {
                        float gx = static_cast<float>(cf_gx[k]);
                        float gy = static_cast<float>(cf_gy[k]);
                        float gz = static_cast<float>(cf_gz[k]);
                        K_exp_norm = sqrt(gx*gx + gy*gy + gz*gz);
                        if (K_exp_norm < 1e-10f) continue;

                        // angle between the g vectors
                        ang = acos((Gw[0]*gx + Gw[1]*gy + Gw[2]*gz)/(Glen*K_exp_norm))*180/PI; // [deg]
                        if (ang < best_ang) {
                            best_ang = ang;
                            best_match_index = k;
                            matched = true;
                        }
                        // if (ang < ang_threshold){
                        //    Out[1] += 1.0;                        // Nr_intersect
                        //    Out[3] += (float)cf_sum_intensity[k]; // accumulated intensity
                        //    Out[4] += ang;                        // accumulated angle difference [deg]
                        //    break;
                        // }
                    }
                    // Update the outputs only once for this hkl and omega solution
                    if (matched) {
                        Out[1] += 1.0f;                                                    // Nr_intersect
                        Out[3] += static_cast<float>(cf_sum_intensity[best_match_index]);  // accumulated intensity
                        Out[4] += best_ang;                                                // accumulated angle difference [deg]
                    }
                } // end for expected pixels on the detector
            } // end if for valid or not of an omega solution
        } // end loop for all omega solutions
    } // end loop for all the hkl families
    
    // calculate completeness
    if (Out[0] > 0)
        Out[2] = Out[1]/Out[0];
    else
        Out[2] = 0.0;
}

/*
* Device code
*/
 __global__ void forward_Gt_match_kernel(
                   float const * __restrict__ pos,                // diffraction position [mm]
                   float const * __restrict__ Us,                 // list of U matrices
                   float const * __restrict__ S,                  // 3*3 S matrix
                   float const * __restrict__ B,                 // 3*3 B matrix
                   float const * __restrict__ hkl,
                   long long const * __restrict__ omega_indices,
                   float const * __restrict__ cf_gx,
                   float const * __restrict__ cf_gy,
                   float const * __restrict__ cf_gz,
                   float const * __restrict__ cf_sum_intensity,
                   float const * __restrict__ rot_angles,
                   float const * __restrict__ rot_angles_temp,
                   float const * __restrict__ RotDet,
                   float const * __restrict__ param,             // 22 parameters
                   float* __restrict__ Output,                   // Output for each position [nr_U * 5]
                   int const nr_U)                      
 {
        // get parameters from input arguments
        // const float Klen = 2*PI*param[0]/12.3984; // param[0] is X-ray energy in keV
        const float Klen = param[0]/12.3984; // param[0] is X-ray energy in keV, not adding 2*pi to be consistent with B matrix that has no 2*pi
        const int nr_rot = (int)param[1];
        const int nr_hkl = (int)param[2];
        const float Lsam2det = param[3];
        const float dety00 = param[4];
        const float detz00 = param[5];
        const float dety0 = param[6];
        const float detz0 = param[7];    
        const float pixelysize = param[8];
        const float pixelzsize = param[9];
        const int   detysize = (int)param[10];
        const int   detzsize = (int)param[11];
        const float BeamStopY0 = param[12];
        const float BeamStopY1 = param[13];
        const float BeamStopZ0 = param[14];
        const float BeamStopZ1 = param[15];
        const float y0         = param[16];
        const int flip_lr_flag = (int)param[17];
        const int flip_ud_flag = (int)param[18];
        const int nr_rot_temp = (int)param[19];
        const float ang_threshold = param[20];
        const float dty_middle = param[21];

        // temp parameters during computation
        float U[9];
        int const idx = blockDim.x * blockIdx.x + threadIdx.x;
        if (idx < nr_U){
            // U matrix
            for(int i=0; i<9; i++) {
                U[i] = Us[idx*9+i];
            }

            // Calculate output offset for this position
            const int output_offset = idx * 5;
            float* U_output = &Output[output_offset];

            // Call ForwardCalc with pre-allocated output section
            Forward_Gt_match(pos, U, S, B, hkl, omega_indices, cf_gx, cf_gy, cf_gz, cf_sum_intensity,
                        rot_angles, rot_angles_temp, RotDet, nr_hkl, nr_rot, nr_rot_temp, y0, Lsam2det,
                        dety00, detz00, dety0, detz0, Klen, pixelysize, pixelzsize, detysize, detzsize,
                        BeamStopY0, BeamStopY1, BeamStopZ0, BeamStopZ1, flip_lr_flag, flip_ud_flag, ang_threshold,
                        dty_middle, U_output);
        } // end loop for all the U orientations
}

"""

# Compile once for the CUDA code at module import
try:
    mod = SourceModule(cuda_code)
    forward_Gt_kernel = mod.get_function("forward_Gt_kernel")
except Exception as e:
    print("CUDA compilation error: {}".format(e))
    forward_Gt_kernel = None
    
# Global list to track allocated memory for cleanup
allocated_memory = []

def cleanup_gpu_memory():
    """Clean up all allocated GPU memory"""
    for mem in allocated_memory:
        try:
            mem.free()
        except:
            pass
    allocated_memory.clear()

# Register cleanup function
atexit.register(cleanup_gpu_memory)

class ForwardGt:
    def __init__(self):
        """Initialize the CUDA kernel once"""
        try:
            self.mod = SourceModule(cuda_code)
            self.kernel = self.mod.get_function("forward_Gt_kernel")
            self.allocated_memory = []
        except Exception as e:
            print("CUDA compilation error: {}".format(e))
            self.kernel = None
        
    def __del__(self):
        """Cleanup when object is destroyed"""
        self.cleanup()
        
    def cleanup(self):
        """Free all GPU memory"""
        for mem in self.allocated_memory:
            try:
                mem.free()
            except:
                pass
        self.allocated_memory = []
    
    def run(self, Us, S, B, hkl, rot_angles, param):
        """
        Python wrapper for the CUDA forward calculation kernel for a chunk
        
        Parameters:
        -----------
        - Us: float32 array of shape (nr_U * 9,) for current chunk
        - S: float32 arrays of shape (9,)
        - B: float32 array of shape (9,) for current chunk
        - hkl: float 32 array of hkl indices
        - rot_angles: rotation angles in degrees
        - param: 4 parameters
        
        Returns:
        --------
        fwd_Gt: float32 array N*19 for current chunk
        """
        if self.kernel is None:
            raise RuntimeError("CUDA kernel failed to compile")

        # Convert inputs for current chunk
        Us = np.ascontiguousarray(Us.astype(np.float32).flatten())
        S = np.ascontiguousarray(S.astype(np.float32).flatten())
        B = np.ascontiguousarray(B.astype(np.float32).flatten())

        hkl = np.ascontiguousarray(hkl.astype(np.float32).flatten())
        rot_angles = np.ascontiguousarray(rot_angles.astype(np.float32))
        param = np.ascontiguousarray(param.astype(np.float32))
        
        nr_U = len(Us) // 9
        nr_hkl = int(param[1])
        
        # Verify array sizes for current chunk
        if len(Us) != nr_U * 9:
            raise ValueError("Us size mismatch: expected {}, got {}".format(nr_U*9, len(Us)))
        if len(B) != 9:
            raise ValueError("B size mismatch: expected {}, got {}".format(9, len(B)))
        
        # Output array for current chunk
        output = np.zeros((nr_U * nr_hkl * 2 * 20), dtype=np.float32)
        
        # Allocate device memory for chunk-specific data
        d_Us = cuda.mem_alloc(Us.nbytes)
        d_S = cuda.mem_alloc(S.nbytes)
        d_B = cuda.mem_alloc(B.nbytes)
        d_hkl = cuda.mem_alloc(hkl.nbytes)
        d_rot_angles = cuda.mem_alloc(rot_angles.nbytes)
        d_param = cuda.mem_alloc(param.nbytes)
        d_output = cuda.mem_alloc(output.nbytes)
        
        # Track allocated memory for cleanup
        chunk_memory = [d_Us, d_S, d_B, d_hkl, d_rot_angles, d_param, d_output]
        self.allocated_memory.extend(chunk_memory)
        
        # Copy chunk data to device
        cuda.memcpy_htod(d_Us, Us)
        cuda.memcpy_htod(d_S, S)
        cuda.memcpy_htod(d_B, B)
        cuda.memcpy_htod(d_hkl, hkl)
        cuda.memcpy_htod(d_rot_angles, rot_angles)
        cuda.memcpy_htod(d_param, param)
        
        # Configure kernel launch
        threads_per_block = min(512, nr_U)
        blocks_per_grid = (nr_U + threads_per_block - 1) // threads_per_block
        
        # Launch kernel with pre-allocated cf data
        self.kernel(
            d_Us, d_S, d_B, d_hkl, d_rot_angles, d_param,
            d_output, np.int32(nr_U),
            block=(threads_per_block, 1, 1),
            grid=(blocks_per_grid, 1)
        )
        
        # Copy result back to host
        cuda.memcpy_dtoh(output, d_output)
        
        # Free chunk-specific memory immediately to save GPU memory
        for mem in chunk_memory:
            try:
                mem.free()
            except:
                pass
        # Remove from allocated_memory list
        self.allocated_memory = [m for m in self.allocated_memory if m not in chunk_memory]
        
        # Reshape output to (nr_U * max_records_per_U, 20)
        output_reshaped = output.reshape(-1, 20)
        print('Output with a shape of {}'.format(output_reshaped.shape))
        
        # Calculate total non-zero records and create final output with only valid records
        final_output = output_reshaped[output_reshaped[:,4]>0, :] # tth must be > 0
        print('Effective output with a shape of {}'.format(final_output.shape))
        
        del output, output_reshaped
        
        return final_output


class ForwardGt_match:
    def __init__(self):
        """Initialize the CUDA kernel once"""
        try:
            self.mod = SourceModule(cuda_code)
            self.kernel = self.mod.get_function("forward_Gt_match_kernel")
            self.allocated_memory = []
            self.cf_data_allocated = False
        except Exception as e:
            print("CUDA compilation error: {}".format(e))
            self.kernel = None
        
    def __del__(self):
        """Cleanup when object is destroyed"""
        self.cleanup()
        
    def cleanup(self):
        """Free all GPU memory"""
        for mem in self.allocated_memory:
            try:
                mem.free()
            except:
                pass
        self.allocated_memory = []
        self.cf_data_allocated = False
    
    def allocate_cf_data(self, hkl, omega_indices, cf_gx, cf_gy, cf_gz, cf_sum_intensity, rot_angles, rot_angles_temp, RotDet, param):
        """
        Allocate cf data on GPU once - this data is reused for all chunks
        This is required because cf_gx, cf_gy, cf_gz is memory consuming !
        """
        if self.cf_data_allocated:
            return
            
        # Convert inputs
        self.hkl = np.ascontiguousarray(hkl.astype(np.float32).flatten())
        self.omega_indices = np.ascontiguousarray(omega_indices.astype(np.int64).flatten())
        self.cf_gx = np.ascontiguousarray(cf_gx.astype(np.float32).flatten())
        self.cf_gy = np.ascontiguousarray(cf_gy.astype(np.float32).flatten())
        self.cf_gz = np.ascontiguousarray(cf_gz.astype(np.float32).flatten())
        self.cf_sum_intensity = np.ascontiguousarray(cf_sum_intensity.astype(np.float32).flatten())
        self.rot_angles = np.ascontiguousarray(rot_angles.astype(np.float32))
        self.rot_angles_temp = np.ascontiguousarray(rot_angles_temp.astype(np.float32))        
        self.RotDet = np.ascontiguousarray(RotDet.astype(np.float32).flatten())
        self.param = np.ascontiguousarray(param.astype(np.float32))
        
        # Allocate device memory for the inputs
        self.d_hkl = cuda.mem_alloc(self.hkl.nbytes)
        self.d_omega_indices = cuda.mem_alloc(self.omega_indices.nbytes)
        self.d_cf_gx = cuda.mem_alloc(self.cf_gx.nbytes)
        self.d_cf_gy = cuda.mem_alloc(self.cf_gy.nbytes)
        self.d_cf_gz = cuda.mem_alloc(self.cf_gz.nbytes)
        self.d_cf_sum_intensity = cuda.mem_alloc(self.cf_sum_intensity.nbytes)
        self.d_rot_angles = cuda.mem_alloc(self.rot_angles.nbytes)
        self.d_rot_angles_temp = cuda.mem_alloc(self.rot_angles_temp.nbytes)
        self.d_RotDet = cuda.mem_alloc(self.RotDet.nbytes)
        self.d_param = cuda.mem_alloc(self.param.nbytes)
        
        # Copy data to device
        cuda.memcpy_htod(self.d_hkl, self.hkl)
        cuda.memcpy_htod(self.d_omega_indices, self.omega_indices)
        cuda.memcpy_htod(self.d_cf_gx, self.cf_gx)
        cuda.memcpy_htod(self.d_cf_gy, self.cf_gy)
        cuda.memcpy_htod(self.d_cf_gz, self.cf_gz)
        cuda.memcpy_htod(self.d_cf_sum_intensity, self.cf_sum_intensity)
        cuda.memcpy_htod(self.d_rot_angles, self.rot_angles)
        cuda.memcpy_htod(self.d_rot_angles_temp, self.rot_angles_temp)
        cuda.memcpy_htod(self.d_RotDet, self.RotDet)
        cuda.memcpy_htod(self.d_param, self.param)
        
        # Track allocated memory
        self.allocated_memory.extend([
            self.d_hkl, self.d_omega_indices, self.d_cf_gx,
            self.d_cf_gy, self.d_cf_gz, self.d_cf_sum_intensity,
            self.d_rot_angles, self.d_rot_angles_temp, self.d_RotDet, self.d_param
        ])        
        self.cf_data_allocated = True
    
    def run(self, pos, Us, S, B):
        """
        Python wrapper for the CUDA forward calculation kernel for a chunk
        
        Parameters:
        -----------
        - pos: float32 array of shape (3,) for current chunk
        - Us: float32 array of shape (nr_U * 9,) for current chunk
        - S: float32 arrays of shape (9,)
        - B: float32 array of shape (9,) for current chunk
        
        Returns:
        --------
        fwd_Gt: float32 array N*5 for current chunk
        """
        if self.kernel is None:
            raise RuntimeError("CUDA kernel failed to compile")
            
        if not self.cf_data_allocated:
            raise RuntimeError("cf data not allocated. Call allocate_cf_data() first")

        # Convert inputs for current chunk
        pos = np.ascontiguousarray(pos.astype(np.float32).flatten())
        Us = np.ascontiguousarray(Us.astype(np.float32).flatten())
        S = np.ascontiguousarray(S.astype(np.float32).flatten())
        B = np.ascontiguousarray(B.astype(np.float32).flatten())
        
        nr_U = len(Us) // 9
        
        # Verify array sizes for current chunk
        if len(pos) != 3:
            raise ValueError("pos size mismatch: expected {}, got {}".format(3, len(pos)))
        if len(Us) != nr_U * 9:
            raise ValueError("Us size mismatch: expected {}, got {}".format(nr_U*9, len(Us)))
        if len(B) != 9:
            raise ValueError("B size mismatch: expected {}, got {}".format(9, len(B)))
        
        # Output array for current chunk
        output = np.zeros((nr_U * 5), dtype='float32')
        
        # Allocate device memory for chunk-specific data
        d_pos = cuda.mem_alloc(pos.nbytes)
        d_Us = cuda.mem_alloc(Us.nbytes)
        d_S = cuda.mem_alloc(S.nbytes)
        d_B = cuda.mem_alloc(B.nbytes)
        d_output = cuda.mem_alloc(output.nbytes)
        
        # Track allocated memory for cleanup
        chunk_memory = [d_pos, d_Us, d_S, d_B, d_output]
        self.allocated_memory.extend(chunk_memory)
        
        # Copy chunk data to device
        cuda.memcpy_htod(d_pos, pos)
        cuda.memcpy_htod(d_Us, Us)
        cuda.memcpy_htod(d_S, S)
        cuda.memcpy_htod(d_B, B)
        
        # Configure kernel launch
        threads_per_block = min(512, nr_U)
        blocks_per_grid = (nr_U + threads_per_block - 1) // threads_per_block
        
        # Launch kernel with pre-allocated cf data
        self.kernel(
            d_pos, d_Us, d_S, d_B, self.d_hkl,
            self.d_omega_indices, self.d_cf_gx, self.d_cf_gy, self.d_cf_gz, self.d_cf_sum_intensity,
            self.d_rot_angles, self.d_rot_angles_temp, self.d_RotDet, self.d_param,
            d_output, np.int32(nr_U),
            block=(threads_per_block, 1, 1),
            grid=(blocks_per_grid, 1)
        )
        
        # Copy result back to host
        cuda.memcpy_dtoh(output, d_output)
        
        # Free chunk-specific memory immediately to save GPU memory
        for mem in chunk_memory:
            try:
                mem.free()
            except:
                pass
        # Remove from allocated_memory list
        self.allocated_memory = [m for m in self.allocated_memory if m not in chunk_memory]
        
        # Reshape output to (nr_U * 5)
        fwd_Gt_match = output.reshape(-1, 5)
        
        return fwd_Gt_match

        
def B_local_sampling(ucell0, max_strain = 2e-3, num_samples = 10, verbose = 1):
    """"
    generate of local sampled B matrices from a given strain-free lattice parameters
    Args:
        ucell0 <array>, [a, b, c, alpha, beta, gamma] in angstrom and in degrees
        max_strain <float>, maximum strain value
        num_samples <int>, number of B matrices to be uniformly sampled from the lattice parameter range
        verbose (int): verbose level 0, 1, 2
    Returns:
        Bs <numpy array>, B matrices array, not that it does not contain 2*pi
        latticepars <numpy array>, lattice parameters array
    """
    max_strain = np.abs(max_strain)
    lattice_ranges = {'a': (ucell0[0]*(1-max_strain), ucell0[0]*(1+max_strain)),
                      'b': (ucell0[1]*(1-max_strain), ucell0[1]*(1+max_strain)),
                      'c': (ucell0[2]*(1-max_strain), ucell0[2]*(1+max_strain)),
                      'alpha': (ucell0[3]*(1-max_strain*0.5), ucell0[3]*(1+max_strain*0.5)),
                      'beta': (ucell0[4]*(1-max_strain*0.5), ucell0[4]*(1+max_strain*0.5)),
                      'gamma': (ucell0[5]*(1-max_strain*0.5), ucell0[5]*(1+max_strain*0.5))}
    if verbose > 1:
        logging.info("lattice ranges: {}".format(lattice_ranges))
    Bs = []
    latticepars = []
    if num_samples > 1:
        for _ in range(num_samples):
            a = np.random.uniform(lattice_ranges['a'][0], lattice_ranges['a'][1])
            b = np.random.uniform(lattice_ranges['b'][0], lattice_ranges['b'][1])
            c = np.random.uniform(lattice_ranges['c'][0], lattice_ranges['c'][1])
            alpha = np.random.uniform(lattice_ranges['alpha'][0], lattice_ranges['alpha'][1])
            beta = np.random.uniform(lattice_ranges['beta'][0], lattice_ranges['beta'][1])
            gamma = np.random.uniform(lattice_ranges['gamma'][0], lattice_ranges['gamma'][1])
            B = xfab.tools.form_b_mat(np.array([a, b, c, alpha, beta, gamma])) # in xfab, there is a pre-factor of 2*pi
            Bs.append(B/(2*np.pi))   # remove 2*pi to be consistent with ImageD11
            latticepars.append([a, b, c, alpha, beta, gamma])
    else:
        # assum num_samples == 1
        B = xfab.tools.form_b_mat(ucell0) # in xfab, there is a pre-factor of 2*pi
        Bs.append(B/(2*np.pi))   # remove 2*pi to be consistent with ImageD11
        latticepars.append(ucell0)
    return np.array(Bs), np.array(latticepars)


def B_local_sampling_for_ucell_list(ucell_list, max_strain=2e-3, num_samples=10, verbose=1):
    """
    Generate locally sampled B matrices from multiple lattice parameters
    Args:
        ucell_list <list or array>: List of [a, b, c, alpha, beta, gamma] arrays
                                   each in angstrom and degrees
        max_strain <float>: maximum strain value
        num_samples <int>: number of B matrices to be uniformly sampled from 
                          the lattice parameter range for each ucell0
        verbose (int): verbose level 0, 1, 2
    Returns:
        Bs_all <numpy array>: Combined B matrices array from all inputs, 
                             not that it does not contain 2*pi
        latticepars_all <numpy array>: Combined lattice parameters array from all inputs
    """
    Bs_all = []
    latticepars_all = []
    for idx, ucell0 in enumerate(ucell_list):
        Bs, latticepars = B_local_sampling(ucell0, max_strain, num_samples, verbose)
        Bs_all.append(Bs)
        latticepars_all.append(latticepars)
    
    # Concatenate all resultss
    Bs_all = np.concatenate(Bs_all, axis=0)
    latticepars_all = np.concatenate(latticepars_all, axis=0)
    if verbose > 1:
        logging.info("Total samples generated: {}".format(len(Bs_all)))
        logging.info("Bs shape: {}".format(Bs_all.shape))
        logging.info("Lattice parameters shape: {}".format(latticepars_all.shape))
    
    return Bs_all, latticepars_all


def ori_local_sampling(U, nr=8, gridsize=0.002, max_orientations=2000, verbose=1):
    """
    Generate a list of U orientations (OR_local as a dict) around one single input U
    Typical examples of local sampled orientation distribution:
        1) nr = 6, gridsize = 0.005, 0.002, 0.001, 0.0005, yield 2.5+-0.9, 1.0+-0.4, 0.50+-0.18, 0.25+-0.09 degrees, respectively
        2) nr = 8, gridsize = 0.005, 0.002, 0.001, 0.0005, yield 3.2+-1.1, 1.3+-0.5, 0.64+-0.23, 0.32+-0.11 degrees, respectively
        3) nr = 10, gridsize = 0.005, 0.002, 0.001, 0.0005, yield 7.7+-2.8, 3.1+-1.1, 1.57+-0.56, 0.79+-0.28 degrees, respectively
    Args:
        U: orientation matrix 3*3 array
        nr: number of grid points in each dimension,
            10: 1332 orientations
            9: 1001 orientations
            8: 730 orientations
            6: 344 orientations
            5: 217 orientations
            4: 126 orientations
            3: 65 orientations
        gridsize: step size for sampling grid (default 0.002), testing for nr = 5:
            0.0005 for 0.06 deg, maximum up to 0.25 deg
            0.001 for 0.12 deg, maximum up to 0.5 deg
            0.002 for 0.25 deg, maximum up to 1.0 deg
            0.004 for 0.25 deg, maximum up to 2.0 deg
            0.005 for 0.6 deg, maximum up to 2.5 deg
        max_orientations (int): maximum number of orientations
        verbose (int): verbose level 0, 1, 2
    Returns:
        OR_local: dictionary of of sampled local orientations
    """
    if not isinstance(U, np.ndarray):
        U = np.array(U, dtype='float')
    ori0 = ori_converter.u2quat(U)
        # check the rotation angle of the input quaternion
    _, theta = ori_converter.quat2axangle(ori0)
    if np.rad2deg(theta) >= 120 and verbose >= 1:
        # For q = [w, x, y, z], w represents the rotation angle, if rotation angle > 120, it means w < 0.5, then grid sampling may not map to the fundamental zone in some cases
        logging.info('Warning: the local sampled orientations may have large misorientations with respect to the reference as w = {} that is >= 120 deg'.format(np.rad2deg(theta)))
    if max_orientations > 1:
        # Limit the total number of orientations
        total_orientations = 2*nr**3
        if total_orientations > max_orientations:
            # Reduce nr to stay within limits
            nr = int(max_orientations**(1/3)) - 1
            print("Warning: Reduced sampling grid to nr={} to limit memory".format(nr))
        # Create grid around the center orientation
        bgrid = np.linspace(ori0[1] - gridsize * nr/2, 
                       ori0[1] + gridsize * nr/2, nr + 1)
        cgrid = np.linspace(ori0[2] - gridsize * nr/2, 
                       ori0[2] + gridsize * nr/2, nr + 1)
        dgrid = np.linspace(ori0[3] - gridsize * nr/2, 
                       ori0[3] + gridsize * nr/2, nr + 1)    
        if len(bgrid) < 10:
            # Small grid case - use explicit loops
            q = [ori0]
            for bi in bgrid:
                for cj in cgrid:
                    for dk in dgrid:
                        if (bi**2 + cj**2 + dk**2) <= 1:
                            w = np.sqrt(1 - (bi**2 + cj**2 + dk**2))
                            q.append([w, bi, cj, dk])
                        else:
                            q.append([0, 0, 0, 0])
            q = np.array(q)
        else:
            # Large grid case - use meshgrid for efficiency
            Bgrid, Cgrid, Dgrid = np.meshgrid(bgrid, cgrid, dgrid, indexing='ij')
            
            # Calculate w component
            W = np.sqrt(1 - (Bgrid**2 + Cgrid**2 + Dgrid**2))
            
            # Handle invalid quaternions (where w would be imaginary)
            invalid = (1 - (Bgrid**2 + Cgrid**2 + Dgrid**2)) < 0
            W[invalid] = 0
            Bgrid[invalid] = 0
            Cgrid[invalid] = 0
            Dgrid[invalid] = 0
            
            # Reshape into list of quaternions
            q = np.column_stack([
                W.ravel(),
                Bgrid.ravel(),
                Cgrid.ravel(),
                Dgrid.ravel()
            ])
            
            # Add the center orientation
            q = np.vstack([q, ori0])
            del Bgrid, Cgrid, Dgrid, W
        q = q[~np.all(q == 0, axis=1)]
    else:
        # assuming no discretization is asked, make it as a list
        q = [np.asarray(ori0)]
        
    U = []
    euler_angle = []
    rod = []
    for q0 in q:
        U.append(ori_converter.quat2u(q0))
        euler_angle.append(ori_converter.quat2euler(q0))
        rod.append(ori_converter.quat2rod(q0))
    OR_local = {}
    OR_local['len'] = len(rod)
    OR_local['quat'] = q
    OR_local['U'] = np.asarray(U, dtype='float')
    OR_local['euler_angle'] = np.asarray(euler_angle, dtype='float')
    OR_local['rod'] = np.asarray(rod, dtype='float')
    if verbose >= 1:
        logging.info('Generated {} orientations'.format(OR_local['len']))

    return OR_local


def ori_local_sampling_for_U_list(U_list, nr=8, gridsize=0.002, chunk_size=500):
    """
    Generate a list of U orientations (OR_all as a dict) for the first number of U orientation list
    The "first number" is defined by chunk_size
    Typical examples of local sampled orientation distribution:
        1) nr = 6, gridsize = 0.005, 0.002, 0.001, 0.0005, yield 2.5+-0.9, 1.0+-0.4, 0.50+-0.18, 0.25+-0.09 degrees, respectively
        2) nr = 8, gridsize = 0.005, 0.002, 0.001, 0.0005, yield 3.2+-1.1, 1.3+-0.5, 0.64+-0.23, 0.32+-0.11 degrees, respectively
        3) nr = 10, gridsize = 0.005, 0.002, 0.001, 0.0005, yield 7.7+-2.8, 3.1+-1.1, 1.57+-0.56, 0.79+-0.28 degrees, respectively
    Args:
        U_list: orientation matrix N*3*3 array
        nr: number of grid points in each dimension,
            10: 1332 orientations
            9: 1001 orientations
            8: 730 orientations
            6: 344 orientations
            5: 217 orientations
            4: 126 orientations
            3: 54 orientations
        gridsize: step size for sampling grid (default 0.002), testing for nr = 5:
            0.0005 for 0.06 deg, maximum up to 0.25 deg
            0.001 for 0.12 deg, maximum up to 0.5 deg
            0.002 for 0.25 deg, maximum up to 1.0 deg
            0.004 for 0.25 deg, maximum up to 2.0 deg
            0.005 for 0.6 deg, maximum up to 2.5 deg
        chunk_size (int): maximum number of orientations in U_list to be locally sampled, 500 by default
    Returns:
        OR_all: dictionary of of sampled local orientations
    """
    OR_all = {}
    OR_all['euler_angle'] = []
    OR_all['rod'] = []
    OR_all['quat'] = []
    OR_all['U'] = []
    for i, U0 in enumerate(U_list):
        if i < chunk_size:
            OR_local = ori_local_sampling(U0, nr=nr, gridsize=gridsize, verbose=0)
            for key in OR_local.keys():
                if key in ['euler_angle', 'rod', 'quat', 'U']:
                    OR_all[key].append(OR_local[key])
    for key in ['euler_angle', 'rod', 'quat', 'U']:
        OR_all[key] = np.concatenate(OR_all[key], axis=0).astype('float')
    OR_all['len'] = len(OR_all['rod'])
    return OR_all


def OR_mis_angle(OR, crystal_system ='cubic', idx=0, plot_flag=True):
    """
    Compute misorientation angles for OR dict
    Args:
        OR (dict): OR dict containing dict_keys(['len', 'quat', 'U', 'euler_angle', 'rod']), normally generated by ori_local_sampling or ori_discretize_mtex
        crystal_system (str): crystal system in one of ['cubic', 'hexagonal', 'orthorhombic', 'tetragonal', 'trigonal', 'monoclinic', 'triclinic']
        idx (int): indice of orientation in the dict to serve as U0, 0 by default
    Returns:
        OR (dict): updated OR dict containing extra "mis_angles_deg", "mis_axes" and "mis_axes_xyz".
            The angles are the physical minimum disorientations. The axes are one canonical but
            representative-dependent choice among symmetry-equivalent minima: they are not reduced
            to a fundamental zone, so compare axes across grains only after accounting for the
            crystal symmetry. "mis_axes" is in the first orientation's crystal frame and
            "mis_axes_xyz" is the same axis in the sample frame.
    """
    if crystal_system in ['cubic', 'hexagonal', 'orthorhombic', 'tetragonal', 'trigonal', 'monoclinic', 'triclinic']:
        crystal_structure = grainmaps.Symmetry[crystal_system]
    else:
        raise ValueError('{} is not supported.'.format(crystal_system))
    if not isinstance(OR, dict):
        raise TypeError("OR_local must be a dictionary")
    assert 'U' in OR.keys(), "OR dict must contain U keys"
    
    ori1_list = np.tile(OR['U'][0,:,:].T, (OR['U'].shape[0], 1, 1))
    ori2_list = np.transpose(OR['U'], (0, 2, 1))
    angles, axes, axes_xyz = grainmaps.disorientation_list(ori1_list, ori2_list, crystal_structure=crystal_structure)

    OR['mis_angles_deg'] = np.rad2deg(angles)
    OR['mis_axes'] = np.asarray(axes, dtype='float')
    OR['mis_axes_xyz'] = np.asarray(axes_xyz, dtype='float')
    print('Average disorientations are {} +- {} degrees for the total {} ORs'.format(np.mean(OR['mis_angles_deg']), np.std(OR['mis_angles_deg']), OR['len']))
    if plot_flag:
        plt.figure(figsize=(8,6))
        plt.hist(OR['mis_angles_deg'])
        plt.xlabel('Misorientation ($^{o}$)')
        plt.ylabel('Counts')
    return OR


def ori_discretize_mtex(crystal_system, plot_flag=False, verbose=1):
    """
    Read pre-generate discretized orientations with a distance of ~2.7 degrees with mtex.
    Args:
        crystal_system or space group number (str or int): 'orthorhombic', 'tetragonal', 'trigonal', 'hexagonal', 'cubic_m3', 'cubic', 'g', 'h', 'i', 'j', 'k', 'l'
                                                        or if it is int,
                                                        take it as space group number, in the range of 1-230
        plot_flag (bool): whether to plot the Rodrigues points (default: False)
        verbose (int): 0, 1 or 2, verbose level
    Returns:
        OR (dict): dictionary containing euler_angle, rod, quat, U orientation matrix, crystal_system and sgno
    """

    # Apply crystal system specific filters
    if isinstance(crystal_system, str):
        crystal_system_lower = crystal_system.lower()
        sgno = 0
    else:
        crystal_system_lower = ''
        sgno = int(crystal_system)
        if (sgno>=1 and sgno<=2):
            crystal_system_lower = 'triclinic'
        elif (sgno>=3 and sgno<=15):
            crystal_system_lower = 'monoclinic'
        elif (sgno>=16 and sgno<=74):
            crystal_system_lower = 'orthorhombic'
        elif (sgno>=75 and sgno<=142):
            crystal_system_lower = 'tetragonal'
        elif (sgno>=143 and sgno<=167):
            crystal_system_lower = 'trigonal'
        elif (sgno>=168 and sgno<=194):
            crystal_system_lower = 'hexagonal'
        elif (sgno>=195 and sgno<=230):
            crystal_system_lower = 'cubic'
    # filedir = os.path.split(inspect.getfile(cuda_forward_recon))[0]  # the path of the current file
    filedir = os.path.split(os.path.abspath(inspect.getfile(inspect.currentframe())))[0] # the path of the current file
    if crystal_system_lower in ['cubic', 'hexagonal']:
        filename = os.path.join(filedir, 'ori_rod_{}_2deg.txt'.format(crystal_system_lower))
    else:
        filename = os.path.join(filedir, 'ori_rod_{}_2p7deg.txt'.format(crystal_system_lower))
    if os.path.exists(filename):
        R = np.loadtxt(filename, delimiter=',')
    else:
        # raise FileNotFoundError("{} does not exist!".format(filename)) # FileNotFoundError was introduced in Python 3.3
        raise ValueError("{} does not exist!".format(filename))

    q = []
    euler_angles = []
    U = []
    for R_element in R:
        q_element = ori_converter.rod2quat(R_element)
        euler_ZXZ = ori_converter.quat2euler(q_element)
        U_element = ori_converter.quat2u(q_element)
        q.append(q_element)
        euler_angles.append(euler_ZXZ)
        U.append(U_element)
    q = np.array(q, dtype='float')
    euler_angles = np.array(euler_ZXZ, dtype='float')
    U = np.array(U, dtype='float')
    
    # Create output dictionary
    OR = {
        'len': len(R),
        'euler_angle': np.degrees(euler_angles),
        'rod': R,
        'quat': q,
        'U': U,
        'crystal_system': crystal_system,
        'sgno': sgno
    }
    
    if verbose >= 1:
        logging.info("Rodrigues value range for {0}:".format(crystal_system_lower))
        logging.info("Min: [{0:.4f} {1:.4f} {2:.4f}]".format(R[:, 0].min(), R[:, 1].min(), R[:, 2].min()))
        logging.info("Max: [{0:.4f} {1:.4f} {2:.4f}]".format(R[:, 0].max(), R[:, 1].max(), R[:, 2].max()))
        logging.info("Generated {} Rodrigues vectors".format(len(R)))
    
    # Optional plotting
    if plot_flag:
        from mpl_toolkits.mplot3d import Axes3D
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(R[:, 0], R[:, 1], R[:, 2], c='r', marker='o', alpha=0.6, s=1)
        ax.set_xlabel('R1')
        ax.set_ylabel('R2')
        ax.set_zlabel('R3')
        ax.set_title('Rodrigues Space: {}'.format(crystal_system))
        plt.show()
    
    return OR


def convert_pxy2sxy(pxy, pixelsize=(1,1), dim=(299,299), is_um_by_default=True):
    """
    convert indices of px and py in the grain map with a dimension of dim to sample position sx, sy
    Normally the grain map is plotted with something like plt.imshow(gm.DS['ipf_z'][0,...], origin='lower')
    Then the coordinate is like the following:
    Y-axis  ^
            |
            |
            |
            |____________________>   X-axis
    The indices, i.e. pxy, should be swapped from the readings of the coordinates in the plot
    Input rows are (y, x). The physical origin lies at the centre of the map,
    halfway between the two middle voxels on any even-sized axis.
    Args:
        pxy: N*2 numpy array, ordered (row, column).
        pixelsize: (y, x) pitches in um, or mm if is_um_by_default is False.
        dim: dimensions of the grain map
        is_um_by_default: flag of pixel size unit in um
    Returns:
        sxyz: N*3 numpy array indicating position in sample space, follows xyz [um]
    """
    pxy = np.asarray(pxy, dtype='float')
    pxy = pxy.reshape(-1, 2)  # Reshape to Nx2
    # Same voxel centres as get_voxel_list_from_DS and forward_voxel_kernel.
    sx = (pxy[:, 1] - (dim[1] - 1)*0.5)*pixelsize[1]
    sy = (pxy[:, 0] - (dim[0] - 1)*0.5)*pixelsize[0]
    sz = np.zeros_like(sx)
    sxyz = np.vstack([sx,sy,sz]).T
    if not is_um_by_default:
        return np.squeeze(sxyz)*1000.0
    else:
        return np.squeeze(sxyz)


def _remaining_indexer_orientations(candidates, tested):
    """Keep unique untested matrices in input order, rounded to six decimals."""
    candidates = np.asarray(candidates).reshape(-1, 3, 3)
    tested = np.asarray(tested).reshape(-1, 3, 3)
    seen = set(tuple(row) for row in np.round(tested.reshape(-1, 9), 6))
    keep = []
    for i, row in enumerate(np.round(candidates.reshape(-1, 9), 6)):
        key = tuple(row)
        if key not in seen:
            seen.add(key)
            keep.append(i)
    return candidates[np.asarray(keep, dtype=int)]

    
def generate_seeding_points(mask, dmin, plot_flag=False, verbose=1, center_bias=0.4):
    """
    Generate seeding points biased toward the center using distance transform + FPS
    Args:
        mask (numpy array): 2D or 3D mask (1 = active)
        dmin (int): minimum distance between points [pixel]
        plot_flag (bool): plot result (2D only)
        verbose (int): verbosity level
        center_bias (float): strength of center bias
                            0.0 â†’ pure uniform FPS
                            0.3-0.4 â†’ mild center bias (recommended)
                            1.0 â†’ strong center bias
    Returns:
        seed_list (numpy array): indices of generated points
    """

    if len(mask.shape) == 3 and mask.shape[0] == 1:
        mask = np.squeeze(mask)
    dmin = int(dmin)
    # Distance transform (key improvement)
    dist_map = distance_transform_edt(mask)

    # Remove boundary voxels (important!)
    valid_mask = dist_map > (dmin / 3)
    all_indices = np.argwhere(valid_mask)
    if len(all_indices) == 0:
        raise RuntimeError("No valid interior points found. Try reducing dmin or increasing TrustComp.")

    # Estimate number of points
    if len(mask.shape) == 2:
        n_points = max(int(all_indices.shape[0] / dmin**2), 3)
    elif len(mask.shape) == 3:
        n_points = max(int(all_indices.shape[0] / dmin**3), 3)
    else:
        raise ValueError("Mask must be 2D or 3D")

    if verbose >= 1:
        logging.info("Generating ~{} centered points with dmin = {}".format(n_points, dmin))

    # Normalize center distance (0â€“1)
    dist_values = dist_map[valid_mask]
    dist_norm = dist_values / np.max(dist_values)

    # --- Initialize randomly but biased ---
    prob = dist_norm / np.sum(dist_norm)
    first_idx = np.random.choice(len(all_indices), p=prob)
    seed_list = all_indices[first_idx:first_idx+1]

    seed_tree = KDTree(seed_list)
    min_distances, _ = seed_tree.query(all_indices)

    # Weighted farthest point sampling
    for i in range(1, n_points):
        # Normalize distances (important!)
        dist_term = min_distances / (np.max(min_distances) + 1e-8)
        # combine spacing + center preference
        score = (1 - center_bias) * dist_term + center_bias * dist_norm
        farthest_idx = np.argmax(score)
        farthest_distance = min_distances[farthest_idx]
        if farthest_distance < dmin:
            if verbose >= 1:
                logging.warning("Stopped at {} points (distance constraint reached)".format(i))
            break
        new_point = all_indices[farthest_idx:farthest_idx+1]
        seed_list = np.vstack([seed_list, new_point])
        # update KDTree
        seed_tree = KDTree(seed_list)
        min_distances, _ = seed_tree.query(all_indices)
        if verbose >= 2 and (i+1) % 200 == 0:
            logging.info("{} points generated...".format(i+1))
    if verbose >= 1:
        logging.info("Generated {} centered points".format(len(seed_list)))

    if plot_flag and len(mask.shape) == 2:
        plt.figure(figsize=(8, 6))
        plt.imshow(mask, cmap='gray', alpha=0.5, origin='lower')
        plt.scatter(seed_list[:, 1], seed_list[:, 0],
                    c='red', s=30, alpha=0.8,
                    label='{} points'.format(len(seed_list)))
        plt.title('Centered seeding (dmin = {} pixels)'.format(dmin))
        plt.legend()
        plt.axis('equal')
        plt.tight_layout()
        plt.show()
    return seed_list


def generate_local_minimum(im, footprint_size = (10, 10), plot_flag = False):
    """
    Using scipy.ndimage.minimum_filter to find the local minima of a 2D image, which is typically a completeness map
    Args:
        im (numpy array): 2D or 3D completeness map, i.e. im = DS['completeness'][0, ...]
        footprint (numpy array): 2D kernel for minimum_filter [pixel]
        footprint_size (tuple): `size` gives the shape that is taken from the input array, at every element
                    position, to define the input to the filter function.
                    `footprint` is a boolean array that specifies (implicitly) a
                    shape, but also which of the elements within this shape will get
                    passed to the filter function. Thus ``size=(n,m)`` is equivalent
                    to ``footprint=np.ones((n,m))``.
        plot_flag (bool): plot result (2D only)
    Returns:
        seed_list (numpy array): indices of generated points
    """

    if len(im.shape) == 3 and im.shape[0] == 1:
        im = np.squeeze(im)
    from scipy.ndimage import minimum_filter
    footprint = np.ones((footprint_size[0], footprint_size[1]))
    
    # Find local minima
    local_min = (im == minimum_filter(im, footprint=footprint))
    # Threshold the map
    threshold = np.nanpercentile(im, 90)
    valley_mask = (im < threshold) & local_min
    seed_list = np.argwhere(valley_mask==True)

    if plot_flag and len(im.shape) == 2:
        plt.figure(figsize=(8, 6))
        plt.imshow(im, cmap='gray', alpha=0.5, origin='lower')
        plt.scatter(seed_list[:, 1], seed_list[:, 0],
                    c='red', s=30, alpha=0.8,
                    label='{} points'.format(len(seed_list)))
        plt.title('Centered seeding pixels)')
        plt.legend()
        plt.axis('equal')
        plt.tight_layout()
        plt.show()            
    return seed_list


def generate_seeding_points_deprecated(mask, dmin, plot_flag=False, verbose=1):
    """
    Deprecated: it is too uniform and has been replaced by generate_seeding_points
    Generate random coordinates using with inter-distances larger than dmin
    Args:
        mask (numpy array): 2D or 3D, mask of active sample voxels, 1-active, 0-inactive
        dmin (int): minimum distance allowed to generate the random coordinates [pixel]
        plot_flag (bool): flag for plotting
        verbose (int): verbose level, 0, 1, 2
    Returns:
        seed_list (numpy array): z, y, x indices of the generated points [pixel]
    """
    if len(mask.shape) == 3 and mask.shape[0] == 1:
        mask = np.squeeze(mask)

    dmin = int(dmin)
    allVoxel_indices = np.argwhere(mask > 0)
    
    # Estimate the number of points
    if len(mask.shape) == 2:
        n_points = np.max([int(allVoxel_indices.shape[0] / dmin**2), 3])
    elif len(mask.shape) == 3:
        n_points = np.max([int(allVoxel_indices.shape[0] / dmin**3), 3])
    else:
        raise ValueError("The mask must be a 2D or 3D numpy array")
    
    if verbose >= 1:
        logging.info("Generating {} points with min_distance = {} pixels".format(n_points, dmin))

    # Use grid-based sampling for initial candidate pool
    if len(mask.shape) == 2:
        # Create a grid with spacing = dmin
        h, w = mask.shape
        grid_cells = []
        
        for y in range(0, h, dmin):
            for x in range(0, w, dmin):
                y1, y2 = y, min(y + dmin, h)
                x1, x2 = x, min(x + dmin, w)
                
                cell_mask = mask[y1:y2, x1:x2]
                valid_in_cell = np.argwhere(cell_mask)
                
                if len(valid_in_cell) > 0:
                    # Take one random point from each valid cell
                    random_idx = np.random.randint(len(valid_in_cell))
                    point = valid_in_cell[random_idx] + np.array([y1, x1])
                    grid_cells.append(point)
        
        allVoxel_indices_sample = np.array(grid_cells)
    else:
        # For 3D, use stride-based sampling as fallback
        stride = max(1, int(dmin / 2))
        allVoxel_indices_sample = allVoxel_indices[0:-1:stride, :]
    
    # If we have too few candidates, use more
    if len(allVoxel_indices_sample) < n_points * 2:
        allVoxel_indices_sample = allVoxel_indices[0:-1:max(1, int(dmin/4)), :]
    
    # Use a more efficient algorithm - farthest point sampling
    n_candidates = len(allVoxel_indices_sample)
    if n_candidates <= n_points:
        if verbose >= 1:
            logging.warning("Not enough candidate points ({}) for {} points. Returning all candidates.".format(n_candidates, n_points))
        return allVoxel_indices_sample
    
    # Initialize with a random point
    seed_indices = [np.random.randint(n_candidates)]
    seed_list = allVoxel_indices_sample[seed_indices[0]:seed_indices[0]+1]
    
    # Build KD-tree for fast distance queries between selected points
    # Start with just the first seed
    seed_tree = KDTree(seed_list)
    
    # Track minimum distances to selected points for all candidates
    # Initialize with distances to the first seed
    min_distances, _ = seed_tree.query(allVoxel_indices_sample)
    
    if verbose >= 1:
        logging.info("Starting farthest point sampling to select {} points...".format(n_points))
    
    # Greedy farthest point sampling with minimum distance constraint
    for i in range(1, n_points):
        # Find the candidate point with maximum minimum distance to any selected point
        farthest_idx = np.argmax(min_distances)
        farthest_distance = min_distances[farthest_idx]
        
        # Check if this farthest point meets the minimum distance constraint
        if farthest_distance < dmin:
            if verbose >= 1:
                logging.warning("Can only generate {} points with min_distance {}".format(i, dmin))
            break
        
        # Add the farthest point to seeds
        seed_indices.append(farthest_idx)
        new_point = allVoxel_indices_sample[farthest_idx:farthest_idx+1]
        seed_list = np.vstack([seed_list, new_point])
        
        # Update seed tree with the new point
        seed_tree = KDTree(seed_list)
        
        # Recompute minimum distances for all candidates
        # This is more accurate than incremental update
        distances, _ = seed_tree.query(allVoxel_indices_sample)
        min_distances = distances
        
        if verbose >= 2 and (i+1) % 200 == 0:
            logging.info("Generated {} points...".format(i+1))
    
    if verbose >= 1:
        logging.info("Generated {} points".format(len(seed_list)))
    
    # OPTIMIZATION 5: Verify the minimum distance constraint
    if len(seed_list) > 1:
        # Check pairwise distances between selected points
        final_tree = KDTree(seed_list)
        # Query each point against others (k=2 to get nearest neighbor excluding self)
        distances, _ = final_tree.query(seed_list, k=2)
        min_pairwise_distances = distances[:, 1]  # Exclude self (distance 0)
        
        if np.min(min_pairwise_distances) < dmin - 1e-6:  # Small epsilon for floating point
            if verbose >= 1:
                logging.warning("Some points are closer than {} pixels. Minimum distance: {}".format(dmin, np.min(min_pairwise_distances)))
    
    if plot_flag and len(mask.shape) == 2:
        # plot the coordinates on the mask map       
        plt.figure(figsize=(8, 6))
        plt.imshow(mask, cmap='gray', alpha=0.5, origin = 'lower')
        plt.scatter(seed_list[:, 1], seed_list[:, 0], c='red', s=30, alpha=0.8, 
                   label= '{} points (min distance: {})'.format(len(seed_list), dmin))
        
        plt.title('Points with Minimum Distance = {} pixels'.format(dmin))
        plt.xlabel('X coordinate')
        plt.ylabel('Y coordinate')
        plt.legend()
        plt.colorbar(label='Mask value')
        plt.axis('equal')
        plt.tight_layout()
        plt.show()
    
    return seed_list


def create_completeness_mask(completeness_map, threshold=0.90, dmin=2):
    """
    Create a mask where completeness < threshold and at least dmin away from 
    any voxels with completeness > threshold.
    
    Args:
        completeness_map (3D numpy array): a completeness map, e.g. DS['completeness']
        threshold (float): completeness threshold (default: 0.85)
        dmin (float): minimum distance in voxels from high completeness regions
    Returns:
        final_mask (bool, 3D numpy array), True where conditions are satisfied
    """
    low_completeness = completeness_map < threshold
    high_completeness = completeness_map > threshold
    # get coordinates of high completeness voxels
    high_coords = np.array(np.where(high_completeness)).T
    if len(high_coords) == 0:
        print("Warning: No high completeness voxels found")
        comp = completeness_map[completeness_map>0]
        thres_comp = np.quantile(comp, 0.9)
        print("Consider top 10% voxels as high completeness region that corresponds to a critical completeness of {}".format(thres_comp))
        high_completeness = completeness_map > thres_comp
        high_coords = np.array(np.where(high_completeness)).T
    # Create distance transform map
    distance_from_high = distance_transform_edt(~high_completeness)
    # Apply distance constraint
    far_enough = distance_from_high >= dmin
    # Combine conditions
    final_mask = low_completeness & far_enough
    
    return final_mask


def test_U_B_dependence(ucell, pars, U_test, OR_local = None, Bs = None, pos_test = [0, 0, 0], ds_max=1.2, rot_start=21, rot_end=26, rot_step=0.05,
                        nr=5, gridsize=0.005, max_orientations=1000, max_strain=0.002, num_samples=100, plot_flag=False, verbose=0):
    """
    test the dependence of forward peaks on the local sampled orientations and B matrices to study peak position change (omega, dety_pixel, detz_pixel)
    Arguments:
        ucell -- ImageD11.unitcell object
        pars -- ImageD1.parameters object, e.g. ImageD11.parameters.read_par_file('pars.json')
        U_test -- rotation matrix as reference
        Bs     -- input B matrices around B0, N*3*3 array
        OR_local -- dict with orientation list
        pos_test -- position vector, [0, 0, 0] by default, follows xyz [mm]
        ds_max -- maximum ds
        rot_start -- starting omega angle [deg]
        rot_step -- step size of the omega rotation [deg]
        rot_end -- end omega angle [deg]
        nr: number of grid points in each dimension,
            8: 1024 orientations
            5: 250 orientations
            4: 128 orientations
            3: 54 orientations
        gridsize: step size for sampling grid (default 0.005)
            0.0005 for 0.06 deg,
            0.001 for 0.12 deg,
            0.005 for 0.6 deg
        max_orientations: limit for the maximum number of orientations
        max_strain: maximum relative change for one component
        num_samples: number of B matrices, set num_samples to 1, it will only return 1 matrix
        plot_flag -- bool flag for plotting
        verbose   -- verbose level for displaying print out
    Returns:
        fwd_results -- numpy array of forward peaks: [no, mis_angle, hydro_diff, dev_diff, rot, h, k, l, 2-theta, dety_pixel, detz_pixel, g_mis_angle] N*12 array
        OR_local    -- dict with orientation list
        Bs          -- B matrices around B0, N*3*3 array
        
    Example of testing only U (setting num_samples=1):
        fwd_results, OR_local, Bs = test_U_B_dependence(ucell, pars, U_test, rot_start=21, rot_end=26, rot_step=0.05, nr=5, gridsize=0.005, max_orientations=1000, max_strain=0.002, num_samples=1, plot_flag=True, verbose=0)
    Example of testing only B (set max_orientations=1):
        fwd_results, OR_local, Bs = test_U_B_dependence(ucell, pars, U_test, rot_start=21, rot_end=26, rot_step=0.05, nr=5, gridsize=0.005, max_orientations=1, max_strain=0.002, num_samples=300, plot_flag=True, verbose=0)
    example of testing both U and B (both num_samples and max_orientations are > 1):
        fwd_results, OR_local, Bs = test_U_B_dependence(ucell, pars, U_test, rot_start=21, rot_end=26, rot_step=0.05, nr=5, gridsize=0.005, max_orientations=300, max_strain=0.002, num_samples=300, plot_flag=True, verbose=0)
    """
    pos_test = np.asarray(pos_test, dtype='float')
    B0 = xfab.tools.form_b_mat(ucell.lattice_parameters)/(2*np.pi) # remove the factor of 2*pi to be consistent
    eps_dev0 = B0 - (np.trace(B0)/3) * np.eye(3)
    if Bs is None:
        Bs, _ = B_local_sampling(ucell.lattice_parameters, max_strain=max_strain, num_samples=num_samples)
    if OR_local is None:
        OR_local = ori_local_sampling(U_test, nr=nr, gridsize=gridsize, max_orientations=max_orientations)
    crystal_symmetries = grainmaps.symmetry_operators_from_spacegroup(ucell.spacegroup, ucell.lattice_parameters)
    if verbose>=0:
        logging.info('Got {} local sampled orientations'.format(OR_local['len']))
        logging.info('Got {} local sampled B matrices'.format(Bs.shape[0]))
    # first calculate the forward peaks from the U_test and B0
    fwd, Nr_simu = forward_model.forward_comp(pos_test, U_test, B0, ucell, pars, ds_max=ds_max, rot_start=rot_start, rot_end=rot_end, rot_step=rot_step)
    if fwd:
        hkl0 = fwd[0][1]
        g_vector0 = fwd[0][3]
        logging.info('Looking for peak changes for ({}, {}, {}) reflection'.format(hkl0[0], hkl0[1], hkl0[2]))
        fwd_results = []
        for i, U in enumerate(OR_local['U']):
            for j, B_test in enumerate(Bs):
                fwd, Nr_simu = forward_model.forward_comp(pos_test, U, B_test, ucell, pars, ds_max=ds_max, rot_start=rot_start-5, rot_end=rot_end+5, rot_step=rot_step, verbose=verbose)
                if fwd:
                    for fwd_element in fwd:
                        # compute U differences
                        the_angle, the_axis, the_axis_xyz = grainmaps.disorientation(OR_local['U'][0].T, U.T, crystal_structure=crystal_symmetries)
                        # compute B differences
                        hydro_diff = np.trace(B_test)/3 - np.trace(B0)/3         # Volumetric strain diff
                        eps_dev = B_test - (np.trace(B_test)/3) * np.eye(3)
                        dev_diff = np.linalg.norm(eps_dev - eps_dev0, 'fro')     # Distortional diff

                        # compute g-vector difference
                        v_dot = np.dot(g_vector0, fwd_element[3])
                        v_det = np.linalg.norm(np.cross(g_vector0, fwd_element[3]))
                        g_mis_angle = np.rad2deg(np.arctan2(v_det, v_dot))
                        if all(fwd_element[1] == hkl0):
                            # no, mis_angle, hydro_diff, dev_diff, rot, h, k, l, 2-theta, dety_pixel, detz_pixel, g_mis_angle
                            fwd_results.append(np.array([i, np.rad2deg(the_angle), hydro_diff, dev_diff, fwd_element[0], fwd_element[1][0], fwd_element[1][1], fwd_element[1][2], fwd_element[2], fwd_element[4], fwd_element[5], g_mis_angle], dtype='float'))
                            if verbose>1:
                                logging.debug('****************************** testing {}, {}, got a peak matched ******************************** '.format(i, j))
                                print(fwd_element)
        fwd_results = np.asarray(fwd_results, dtype='float')
        logging.info('Forward calculated peak has a shape of {}'.format(fwd_results.shape))
        
        label_fontsize = 22
        tick_fontsize = 18
        if plot_flag and OR_local['len']>1:
            # plot changes as a function of mis-orientation
            f, a = plt.subplots(2,2,figsize=(14, 9))
            a = a.ravel()
            a[0].plot(fwd_results[:,1], fwd_results[:,4]-fwd_results[0,4], 'r.')
            a[0].set_xlabel('Misorientation ($^{o}$)', fontsize=label_fontsize)
            a[0].set_ylabel(r'$\omega$ ($^{o}$)', fontsize=label_fontsize)
            a[0].tick_params(axis='both', which='major', labelsize=tick_fontsize)
            
            a[1].plot(fwd_results[:,1], fwd_results[:,11], 'r.')
            a[1].set_xlabel('Misorientation ($^{o}$)', fontsize=label_fontsize)
            a[1].set_ylabel('Mis-angle of G ($^{o}$)', fontsize=label_fontsize)
            a[1].tick_params(axis='both', which='major', labelsize=tick_fontsize)
            
            a[2].plot(fwd_results[:,1], fwd_results[:,9]-fwd_results[0,9], 'r.')
            a[2].set_xlabel('Misorientation ($^{o}$)', fontsize=label_fontsize)
            a[2].set_ylabel('Pixel Y (pixel)', fontsize=label_fontsize)
            a[2].tick_params(axis='both', which='major', labelsize=tick_fontsize)
            
            a[3].plot(fwd_results[:,1], fwd_results[:,10]-fwd_results[0,10], 'r.')
            a[3].set_xlabel('Misorientation ($^{o}$)', fontsize=label_fontsize)
            a[3].set_ylabel('Pixel Z (pixel)', fontsize=label_fontsize)
            a[3].tick_params(axis='both', which='major', labelsize=tick_fontsize)
            plt.tight_layout()
            
        if plot_flag and Bs.shape[0]>1:
            # plot changes as a function of strain difference
            f, a = plt.subplots(2,2,figsize=(14, 9))
            a = a.ravel()
            a[0].plot(fwd_results[:,2], fwd_results[:,4]-fwd_results[0,4], 'r.')
            a[0].set_xlabel(r'$\epsilon_{hydro}$', fontsize=label_fontsize)
            a[0].set_ylabel(r'$\omega$ ($^{o}$)', fontsize=label_fontsize)
            a[0].tick_params(axis='both', which='major', labelsize=tick_fontsize)
            a[0].ticklabel_format(axis='both', style='sci', scilimits=(-4, 4), useMathText=True)
            
            a[1].plot(fwd_results[:,2], fwd_results[:,11], 'r.')
            a[1].set_xlabel(r'$\epsilon_{hydro}$', fontsize=label_fontsize)
            a[1].set_ylabel('Mis-angle of G ($^{o}$)', fontsize=label_fontsize)
            a[1].tick_params(axis='both', which='major', labelsize=tick_fontsize)
            a[1].ticklabel_format(axis='both', style='sci', scilimits=(-4, 4), useMathText=True)
            
            a[2].plot(fwd_results[:,2], fwd_results[:,9]-fwd_results[0,9], 'r.')
            a[2].set_xlabel(r'$\epsilon_{hydro}$', fontsize=label_fontsize)
            a[2].set_ylabel('Pixel Y (pixel)', fontsize=label_fontsize)
            a[2].tick_params(axis='both', which='major', labelsize=tick_fontsize)
            a[2].ticklabel_format(axis='both', style='sci', scilimits=(-4, 4), useMathText=True)
            
            a[3].plot(fwd_results[:,2], fwd_results[:,10]-fwd_results[0,10], 'r.')
            a[3].set_xlabel(r'$\epsilon_{hydro}$', fontsize=label_fontsize)
            a[3].set_ylabel('Pixel Z (pixel)', fontsize=label_fontsize)
            a[3].tick_params(axis='both', which='major', labelsize=tick_fontsize)
            a[3].ticklabel_format(axis='both', style='sci', scilimits=(-4, 4), useMathText=True)
            plt.tight_layout()

            f, a = plt.subplots(2,2,figsize=(14, 9))
            a = a.ravel()
            a[0].plot(fwd_results[:,3], fwd_results[:,4]-fwd_results[0,4], 'r.')
            a[0].set_xlabel(r'$\epsilon_{dev}$', fontsize=label_fontsize)
            a[0].set_ylabel(r'$\omega$ ($^{o}$)', fontsize=label_fontsize)
            a[0].tick_params(axis='both', which='major', labelsize=tick_fontsize)
            a[0].ticklabel_format(axis='both', style='sci', scilimits=(-4, 4), useMathText=True)
            
            a[1].plot(fwd_results[:,3], fwd_results[:,11], 'r.')
            a[1].set_xlabel(r'$\epsilon_{dev}$', fontsize=label_fontsize)
            a[1].set_ylabel('Mis-angle of G ($^{o}$)', fontsize=label_fontsize)
            a[1].tick_params(axis='both', which='major', labelsize=tick_fontsize)
            a[1].ticklabel_format(axis='both', style='sci', scilimits=(-4, 4), useMathText=True)
            
            a[2].plot(fwd_results[:,3], fwd_results[:,9]-fwd_results[0,9], 'r.')
            a[2].set_xlabel(r'$\epsilon_{dev}$', fontsize=label_fontsize)
            a[2].set_ylabel('Pixel Y (pixel)', fontsize=label_fontsize)
            a[2].tick_params(axis='both', which='major', labelsize=tick_fontsize)
            a[2].ticklabel_format(axis='both', style='sci', scilimits=(-4, 4), useMathText=True)
            
            a[3].plot(fwd_results[:,3], fwd_results[:,10]-fwd_results[0,10], 'r.')
            a[3].set_xlabel(r'$\epsilon_{dev}$', fontsize=label_fontsize)
            a[3].set_ylabel('Pixel Z (pixel)', fontsize=label_fontsize)
            a[3].tick_params(axis='both', which='major', labelsize=tick_fontsize)
            a[3].ticklabel_format(axis='both', style='sci', scilimits=(-4, 4), useMathText=True)
            plt.tight_layout()
        return fwd_results, OR_local, Bs
    else:
        logging.info('Zero peak is found for U_test; You might want to change the rotation angle range')
        return None, OR_local, Bs


def test_position_dependence(ucell, pars, U_test, positions=None, B_test=None, half_range = 1.0, num_pos = 51, ds_max=1.2, rot_start=21, rot_end=26, rot_step=0.05, plot_flag=False, verbose=0):
    """
    test the dependence of forward peaks on the diffraction position to study peak position change (omega, dety_pixel, detz_pixel)
    There should be no change of omege rotation angle and G vector as a function of the diffraction position
    Arguments:
        ucell -- ImageD11.unitcell object
        pars -- ImageD1.parameters object, e.g. ImageD11.parameters.read_par_file('pars.json')
        positions -- position vector, [0, 0, 0] as reference, follows xyz [mm]
        U_test -- rotation matrix as reference
        B_test -- input B matrix, default is B0, 3*3 array
        half_range -- float, half range of position list [mm]
        num_pos  -- int, number of positions in X or Y dimensions
        ds_max -- maximum ds
        rot_start -- starting omega angle [deg]
        rot_step -- step size of the omega rotation [deg]
        rot_end -- end omega angle [deg]
        plot_flag -- bool flag for plotting
        verbose   -- verbose level for displaying print out
    Returns:
        fwd_results -- numpy array of forward peaks: [no, X_diff, Y_diff, Z_diff, rot, h, k, l, 2-theta, dety_pixel, detz_pixel, g_mis_angle] N*12 array
    """
    if positions is None:
        # create a 2D grid of positions centered at origin.
        x_vals = np.linspace(-half_range/2, half_range/2, num_pos)
        y_vals = np.linspace(-half_range/2, half_range/2, num_pos)
        xx, yy = np.meshgrid(x_vals, y_vals)
        positions = np.column_stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)])
    else:
        positions = np.asarray(positions, dtype='float')
    positions = np.vstack([np.array([0.0, 0.0, 0.0]), positions])
    if B_test is None:
        B_test = xfab.tools.form_b_mat(ucell.lattice_parameters)/(2*np.pi) # remove the factor of 2*pi to be consistent
    crystal_system = cuda_forward_calc.get_crystal_system_from_spacegroup(ucell.spacegroup)
    if verbose>=0:
        logging.info('Got {} positions'.format(positions.shape[0]))
    # first calculate the forward peaks from origion
    fwd, Nr_simu = forward_model.forward_comp(positions[0], U_test, B_test, ucell, pars, ds_max=ds_max, rot_start=rot_start, rot_end=rot_end, rot_step=rot_step)
    if fwd:
        hkl0 = fwd[0][1]
        g_vector0 = fwd[0][3]
        logging.info('Looking for peak changes for ({}, {}, {}) reflection'.format(hkl0[0], hkl0[1], hkl0[2]))
        fwd_results = []
        for i, pos_test in enumerate(positions):
            fwd, Nr_simu = forward_model.forward_comp(pos_test, U_test, B_test, ucell, pars, ds_max=ds_max, rot_start=rot_start-5, rot_end=rot_end+5, rot_step=rot_step, verbose=verbose)
            if fwd:
                for fwd_element in fwd:
                    if all(fwd_element[1] == hkl0):
                        # compute g-vector difference
                        v_dot = np.dot(g_vector0, fwd_element[3])
                        v_det = np.linalg.norm(np.cross(g_vector0, fwd_element[3]))
                        g_mis_angle = np.rad2deg(np.arctan2(v_det, v_dot))

                        # compute dis difference
                        X_diff = pos_test[0] - positions[0][0]
                        Y_diff = pos_test[1] - positions[0][1]
                        dis_diff = np.sqrt(np.sum((pos_test - positions[0])**2))
                        # no, X_diff, Y_diff, Z_diff, rot, h, k, l, 2-theta, dety_pixel, detz_pixel, g_mis_angle
                        fwd_results.append(np.array([i, X_diff, Y_diff, dis_diff, fwd_element[0], fwd_element[1][0], fwd_element[1][1], fwd_element[1][2], fwd_element[2], fwd_element[4], fwd_element[5], g_mis_angle], dtype='float'))
                        if verbose>1:
                            logging.debug('****************************** testing {} got a peak matched ******************************** '.format(i))
                            print(fwd_element)
        fwd_results = np.asarray(fwd_results, dtype='float')
        logging.info('Forward calculated peak has a shape of {}'.format(fwd_results.shape))
        
        label_fontsize = 22
        tick_fontsize = 18
        if plot_flag and positions.shape[0]>1:
            # plot changes as a function of diffraction position
            f, a = plt.subplots(2,2,figsize=(14, 9))
            a = a.ravel()

            sc = a[0].scatter(fwd_results[:, 1], fwd_results[:, 2], c=fwd_results[:, 4]-fwd_results[0,4], cmap='viridis', s=8)
            a[0].set_aspect('equal', 'box')
            cb = f.colorbar(sc, ax=a[0], fraction=0.046, pad=0.04)
            cb.set_label(r'$\omega$ ($^{o}$)', fontsize = tick_fontsize)
            cb.ax.tick_params(labelsize=14)
            a[0].set_xlabel(r'$\Delta$X (mm)', fontsize = label_fontsize)
            a[0].set_ylabel(r'$\Delta$Y (mm)', fontsize = label_fontsize)
            a[0].tick_params(width=1.5, length=6, labelsize=tick_fontsize)

            sc = a[1].scatter(fwd_results[:, 1], fwd_results[:, 2], c=fwd_results[:, 11], cmap='viridis', s=8)
            a[1].set_aspect('equal', 'box')
            cb = f.colorbar(sc, ax=a[1], fraction=0.046, pad=0.04)
            cb.set_label('Mis-angle of G ($^{o}$)', fontsize = tick_fontsize)
            cb.ax.tick_params(labelsize=14)
            a[1].set_xlabel(r'$\Delta$X (mm)', fontsize = label_fontsize)
            a[1].set_ylabel(r'$\Delta$Y (mm)', fontsize = label_fontsize)
            a[1].tick_params(width=1.5, length=6, labelsize=tick_fontsize)

            sc = a[2].scatter(fwd_results[:, 1], fwd_results[:, 2], c=fwd_results[:, 9]-fwd_results[0,9], cmap='viridis', s=8)
            a[2].set_aspect('equal', 'box')
            cb = f.colorbar(sc, ax=a[2], fraction=0.046, pad=0.04)
            cb.set_label('Pixel Y (pixel)', fontsize = tick_fontsize)
            cb.ax.tick_params(labelsize=14)
            a[2].set_xlabel(r'$\Delta$X (mm)', fontsize = label_fontsize)
            a[2].set_ylabel(r'$\Delta$Y (mm)', fontsize = label_fontsize)
            a[2].tick_params(width=1.5, length=6, labelsize=tick_fontsize)

            sc = a[3].scatter(fwd_results[:, 1], fwd_results[:, 2], c=fwd_results[:, 10]-fwd_results[0,10], cmap='viridis', s=8)
            a[3].set_aspect('equal', 'box')
            cb = f.colorbar(sc, ax=a[3], fraction=0.046, pad=0.04)
            cb.set_label('Pixel Z (pixel)', fontsize = tick_fontsize)
            cb.ax.tick_params(labelsize=14)
            a[3].set_xlabel(r'$\Delta$X (mm)', fontsize = label_fontsize)
            a[3].set_ylabel(r'$\Delta$Y (mm)', fontsize = label_fontsize)
            a[3].tick_params(width=1.5, length=6, labelsize=tick_fontsize)
            plt.tight_layout()
        return fwd_results
    else:
        logging.info('Zero peak is found for U_test; You might want to change the rotation angle range')
        return None


def fwd_comp_for_one_position(dset_file, phase_str, sample_mask_file = None, dsmax = None, pos0 = [0.0, 0.0, 0.0], y0 = 0, is_um_by_default = True,
                              int_factor = 100.0, tol_pixel = 0.5, hkls_sf = None, ds_tol = 0.005, OR = None, max_grid_dim = 2e9, chunk_size = 50,
                              sparse_cuda_dict = None, cuda_peakfile = 'sparse_cuda.h5', f2scan = False, prefiltered = False, twin_recon = False, plot_flag = True, verbose=1,
                              _cache=None):
    """
    compute completeness for a given list of orientations for 1 sample position p0 using gpu
    calls cuda code in cuda_forward_comp.py
    Args:
        dset_file (str): dataset file name
        phase_str (str): phase name
        sample_mask_file (str): default select sample_mask.edf
        dsmax (float): maximum d-start [angstrom^-1]
        pos0 (array): an arbitrary position inside the sample, follows xyz [mm]
        y0 (float): shift of center-of-rotation in microns
        int_factor (float): intensity pre-factor
        tol_pixel (float): tolerance for pixel position difference to be accepted as matched
        hkls_sf (numpy array): normalized structure factor for each hkl family
        ds_tol (float): ds tolerance for filtering sparse pixels
        OR (dict): orientation list
        max_grid_dim (int): maximum grid dimension 0, e.g. Maximum grid dimensions: 2147483647, 65535, 65535 for 48 GB A40 GPU
        chunk_size (int): chunk size for reading sparse pixels file
        sparse_cuda_dict (dict): sparse cuda peaks dictionary containing rows, cols, intensities, nnzs, nnzs_sum, dty_indices, dtys, rots, nr_rot_per_dty
        cuda_peakfile (str): cuda peaks filename excluding the analysis path
        f2scan (bool): data collected by f2scan macro or not
        twin_recon (bool): consider the hkls_weight or not
        plot_flag (bool): flag to plot the completeness map
        verbose (int): 0, 1 or 2, verbose level
    Returns:
        fwd_comp_sorted (numpy array): completeness array, N*4 [Nr_simu, Nr_inter, Completeness, int_corr]
        U_list_sorted (numpy array): N*3*3 array, corresponds to pre-discretized orientations by mtex saved in the txt file
        B_list_sorted (numpy array): N*3*3 array, should be the same across N dimension
        pos_list_sorted (numpy array): N*3 array, should be the same across N dimension
    """
    start = time.perf_counter()
    if _cache is None:
        ds = ImageD11.sinograms.dataset.load(dset_file)
        if verbose >= 1:
            logging.info('Loading par file:')
            logging.info(ds.parfile)
        pars = ImageD11.parameters.read_par_file(ds.parfile)
        p = pars_conversion.convert_ImageD11pars2p(pars)
        # load phases from parameter file
        ds.phases = ds.get_phases_from_disk()
        ds.phases.unitcells
        ucell = ds.phases.unitcells[phase_str]
        crystal_system = cuda_forward_comp.get_crystal_system_from_spacegroup(ucell.spacegroup)

        # estimate ds_max
        ttheta = np.arctan(np.sqrt((p['detysize']/2*p['pixelysize'])**2 + (p['detzsize']/2*p['pixelzsize'])**2) / p['Lsam2det']) # maximum two-theta [rad]
        if dsmax is None:
            dsmax = 2*np.sin(ttheta/2)/p['wavelength']
        if verbose >= 1:
            logging.info("Got crystal_system of {} for {}".format(crystal_system, phase_str))
            logging.info("Estimated maximum two-theta = {} deg, I will use dsmax = {} A^-1".format(np.degrees(ttheta), dsmax))
            logging.info('Loading hkl from {} unitcell'.format(phase_str))

        if hkls_sf is None:
            try:
                cf = ds.get_cf_2d()
                ds.update_colfile_pars(cf)
                cf_strong = select_ring_peaks_by_intensity(cf, frac=0.99, dsmax=dsmax, dstol=0.005, ucell=ucell, doplot=None)
                hkls, hkls_sf = cuda_forward_comp.get_SF_normalized_from_cf(cf_strong, ucell, dsmax = dsmax)
            except Exception as e:
                logging.error("Failed to compute hkls_sf: {}".format(e))
                logging.info("I am going to roughly estimate the structure factor")
                _, hkls = forward_model.get_hkls(ucell, dsmax = dsmax, verbose = verbose)
                hkls_sf = np.array(hkls.shape[0], dtype='float')
                for i,hkl in enumerate(hkls):
                    hkls_sf[i] = 1 / (hkl[0]**2 + hkl[1]**2 + hkl[2]**2)
                hkls_sf = hkls_sf/max(hkls_sf)*100
        else:
            _, hkls = forward_model.get_hkls(ucell, dsmax=dsmax, verbose=verbose)

        # get hkls_weight
        hkls_weight = cuda_forward_comp.get_hkls_weight(twin_recon, crystal_system, hkls)

        # load the mask
        if sample_mask_file is None:
            sample_mask_file = os.path.join(ds.analysispath, 'sample_mask.edf') # make sure it is an absolute path
        elif not os.path.isabs(sample_mask_file):
            sample_mask_file = os.path.join(ds.analysispath, sample_mask_file) # make sure it is an absolute path
        if verbose >= 1:
            logging.info("Loading sample mask from {}".format(sample_mask_file))
        # read sample mask and estimate the sample maximum radius
        mask = fabio.open(sample_mask_file).data
        mask = np.rot90(mask) # needs 90 deg rotation to match reconstructed map
        mask_ind = np.argwhere(mask==True)
        if is_um_by_default:
            Rmax = ds.ystep/1000*np.sqrt(np.sum((np.max(mask_ind, axis=0) - np.min(mask_ind, axis=0))**2))/2 # sample radius [mm]
        else:
            Rmax = ds.ystep*np.sqrt(np.sum((np.max(mask_ind, axis=0) - np.min(mask_ind, axis=0))**2))/2 # sample radius [mm]

        # generate a list of U, B and pos matrices
        B0 = xfab.tools.form_b_mat(ucell.lattice_parameters)/(2*np.pi) # remove the factor of 2*pi to be consistent
    else:
        ds = _cache.ds
        p = _cache.p
        ucell = _cache.ucell
        crystal_system = _cache.crystal_system
        dsmax = _cache.dsmax
        hkls = _cache.hkls
        hkls_sf = _cache.hkls_sf
        hkls_weight = _cache.hkls_weight
        sample_mask_file = _cache.sample_mask_file
        Rmax = _cache.Rmax_from_mask
        B0 = _cache.B0
        RotDet = _cache.RotDet
        S = _cache.S
        rot_angles = _cache.rot_angles
        nr_rot = _cache.nr_rot
        rot_start_each_dty = _cache.rot_start_each_dty
        flip_lr_flag = _cache.flip_lr_flag
        flip_ud_flag = _cache.flip_ud_flag

    if OR is None:
        OR = ori_discretize_mtex(ucell.spacegroup, plot_flag=False, verbose=verbose)

    B_list = np.full((OR['len'], 3, 3), B0)
    pos_list = np.full((OR['len'],3), np.array(pos0, dtype='float')) # follows xyz [mm]
    # Reshape to (n_voxels, 9)
    U_list = OR['U'].reshape(-1, 9)
    B_list = B_list.reshape(-1, 9)

    # read sparse file and convert to cuda-compatible peaks
    if sparse_cuda_dict is None:
        # sparse_cuda_dict = cuda_sparse_pixel.auto_load_sparse_cuda(ds, cuda_peakfile=cuda_peakfile, chunk_size=chunk_size, verbose=verbose)
        sparse_cuda_dict = cuda_sparse_pixel.auto_load_and_filter_sparse_cuda(dset_file, phase_str, dsmax=dsmax, ds_tol=ds_tol, y0=y0,
                                                     is_um_by_default=is_um_by_default, cuda_peakfile=cuda_peakfile, chunk_size=chunk_size,
                                                     f2scan=f2scan, prefiltered=prefiltered, verbose=verbose)
    
    # prepare input for cuda gpu
    if _cache is None:
        RotDet = p['RotDet']
        S = p['S']
        if p['wedge'] != 0:
            # account for tilt of rotation axis around Y axis
            print('Got non-zero wedge angle: {} deg'.format(p['wedge']))
            w = np.radians(p['wedge'])
            W = np.array([[np.cos(w),         0, np.sin(w)],
                   [0,           1,         0],
                   [-np.sin(w),         0,  np.cos(w)]], dtype='float') # note the difference between W and WI, ImageD11.transform.compute_g_from_k
            S = np.dot(W, S)
        if ds.omega.shape[0] > 1:
            rot_angles = ds.omega[0]
            rot_angles.sort()
            nr_rot = ds.omega[0].shape[0]
        else:
            # all omega angles are written to a 1D array in some cases
            rot_angles = ds.obincens
            rot_angles.sort()
            nr_rot = len(ds.obincens)
        if 'rot_start_each_dty' in sparse_cuda_dict.keys():
            rot_start_each_dty = sparse_cuda_dict['rot_start_each_dty']
        else:
            rot_start_each_dty = np.repeat(rot_angles[0], sparse_cuda_dict['dtys'].shape[0])
        if p['flip_lr_flag']:
            flip_lr_flag = 1
        else:
            flip_lr_flag = 0
        if p['flip_ud_flag']:
            flip_ud_flag = 1
        else:
            flip_ud_flag = 0
    nr_hkl = hkls.shape[0]
    nr_dty = sparse_cuda_dict['dtys'].shape[0]
    if is_um_by_default:
        y0 = y0/1000 # convert to [mm]
    if verbose >=2:
        logging.info('Start gpu calculation ...')

    dty_ranges = cuda_forward_comp._scoring_dty_ranges(sparse_cuda_dict, nr_rot, nr_hkl)
    if len(dty_ranges) > 1:
        # Process data in chunks with optional garbage collection
        # chunk_size = int(0.95*max_grid_dim/(nr_hkl*2*25)) # add a factor of 0.95 for safety
        chunk_size = int(0.95*max_grid_dim/(nr_hkl*2*4)) # updated on Jan 7th, 2026
        n_voxels = pos_list.shape[0]
        n_chunks = (n_voxels + chunk_size - 1) // chunk_size
        
        n_voxels = pos_list.shape[0]
        n_chunks = (n_voxels + chunk_size - 1) // chunk_size
        
        if verbose >= 1:
            logging.info('Processing {} voxels/orientations in {} chunks of size {}'.format(n_voxels, n_chunks, chunk_size))
    
        all_outputs_comp = []
        for i in range(n_chunks):
            start_idx = i * chunk_size
            end_idx = min((i + 1) * chunk_size, n_voxels)
            
            if verbose >= 1:
                logging.info('Processing chunk {}/{} ({} voxels)'.format(i+1, n_chunks, end_idx - start_idx))
            
            # Extract chunk
            pos_chunk = pos_list[start_idx:end_idx, :]
            U_chunk = U_list[start_idx:end_idx, :]
            B_chunk = B_list[start_idx:end_idx, :]
            
            param = [p['Energy'], nr_rot, nr_hkl, p['Lsam2det'], p['dety00'], p['detz00'], p['dety0'], p['detz0'],
                     p['pixelysize'], p['pixelzsize'], p['detysize'], p['detzsize'], p['BeamStopY'][0], p['BeamStopY'][1],
                     p['BeamStopZ'][0], p['BeamStopZ'][1], y0, int_factor, Rmax, flip_lr_flag, flip_ud_flag, nr_dty, tol_pixel, int(f2scan)]
            totals = np.zeros((len(pos_chunk), 8), dtype=np.float64)
            for chunk in cuda_forward_comp._dty_chunks(sparse_cuda_dict, rot_start_each_dty,
                                             is_um_by_default, dty_ranges):
                calculator = cuda_forward_comp._chunk_calculator(hkls, hkls_sf, hkls_weight, chunk,
                                                      rot_angles, RotDet, param)
                try:
                    totals += calculator.run(pos_chunk, U_chunk, S, B_chunk)
                finally:
                    calculator.cleanup()
            output_comp_chunk = cuda_forward_comp._finalize_chunk_scores(totals)
            all_outputs_comp.append(output_comp_chunk)
    else:
        # compute in one-shot without the need to chunk dtys
        # it is also runnable by the chunking but decide to separate the code for readability
        param = [p['Energy'], nr_rot, nr_hkl, p['Lsam2det'], p['dety00'], p['detz00'], p['dety0'], p['detz0'],
                 p['pixelysize'], p['pixelzsize'], p['detysize'], p['detzsize'], p['BeamStopY'][0], p['BeamStopY'][1],
                 p['BeamStopZ'][0], p['BeamStopZ'][1], y0, int_factor, Rmax, flip_lr_flag, flip_ud_flag, nr_dty, tol_pixel, int(f2scan)]
        param = np.asarray(param, dtype='float')
        # Initialize CUDA calculator and allocate sparse data once
        cuda_fwd_comp = cuda_forward_comp.ForwardComp()
        if is_um_by_default:
            cuda_fwd_comp.allocate_sparse_data(
                hkls, hkls_sf, hkls_weight, sparse_cuda_dict['dty_indices'], sparse_cuda_dict['nnzs_sum'], sparse_cuda_dict['cols'],
                sparse_cuda_dict['rows'], sparse_cuda_dict['intensities'], sparse_cuda_dict['dtys'], rot_angles, rot_start_each_dty, RotDet, param
            )
        else:
            cuda_fwd_comp.allocate_sparse_data(
                hkls, hkls_sf, hkls_weight, sparse_cuda_dict['dty_indices'], sparse_cuda_dict['nnzs_sum'], sparse_cuda_dict['cols'],
                sparse_cuda_dict['rows'], sparse_cuda_dict['intensities'], sparse_cuda_dict['dtys']*1000, rot_angles, rot_start_each_dty, RotDet, param
            )
        # Process data in chunks with optional garbage collection
        # chunk_size = int(0.95*max_grid_dim/(nr_hkl*2*25)) # add a factor of 0.95 for safety
        chunk_size = int(0.95*max_grid_dim/(nr_hkl*2*4)) # updated on Jan 7th, 2026
        n_voxels = pos_list.shape[0]
        n_chunks = (n_voxels + chunk_size - 1) // chunk_size
        
        n_voxels = pos_list.shape[0]
        n_chunks = (n_voxels + chunk_size - 1) // chunk_size
        
        if verbose >= 1:
            logging.info('Processing {} voxels/orientations in {} chunks of size {}'.format(n_voxels, n_chunks, chunk_size))
    
        all_outputs_comp = []
        for i in range(n_chunks):
            start_idx = i * chunk_size
            end_idx = min((i + 1) * chunk_size, n_voxels)
            
            if verbose >= 1:
                logging.info('Processing chunk {}/{} ({} voxels)'.format(i+1, n_chunks, end_idx - start_idx))
            
            # Extract chunk
            pos_chunk = pos_list[start_idx:end_idx, :]
            U_chunk = U_list[start_idx:end_idx, :]
            B_chunk = B_list[start_idx:end_idx, :]
            
            # Process chunk
            output_comp_chunk = cuda_fwd_comp.run(pos_chunk, U_chunk, S, B_chunk)
            all_outputs_comp.append(output_comp_chunk)
        # Cleanup GPU memory
        cuda_fwd_comp.cleanup()
        
    if verbose >= 2:
        logging.info('Finished GPU calculation for all chunks...')
    end = time.perf_counter()
    if verbose >= 1:
        print("Total execution time: {:.4f} seconds".format(end - start))
    
    if all_outputs_comp and isinstance(all_outputs_comp[0], np.ndarray):
        fwd_comp = np.vstack(all_outputs_comp)

        # Get indices that would sort column 2 in descending order
        sorted_indices = np.argsort(fwd_comp[:,2])[::-1]
        
        # Apply sorting to all arrays
        fwd_comp_sorted = fwd_comp[sorted_indices]
        U_list_sorted = U_list[sorted_indices].reshape(-1, 3, 3)
        B_list_sorted = B_list[sorted_indices].reshape(-1, 3, 3)
        pos_list_sorted = pos_list[sorted_indices]
        return fwd_comp_sorted, U_list_sorted, B_list_sorted, pos_list_sorted
    else:
        return None, U_list.reshape(-1,3,3), B_list.reshape(-1,3,3), pos_list


def fwd_Gt_match_for_one_position(dset_file, phase_str, cf_strong, Us, pos = None, dsmax = 1.2, y0 = 0, is_um_by_default = True, ang_threshold = 2.5,
                                  dty_middle = 0, max_grid_dim = 2e9, plot_flag = True, verbose=1):
    """
    compute forward matched G vectors for a given list of orientations by checking their matched g-vectors with cf peaks for 1 sample position in sample coordinate system
    Args:
        dset_file (str): dataset file name
        phase_str (str): phase name
        cf_strong (class): ImageD11 cf peak data, preferrably filtered strong peaks
        Us (numpy array): N*3*3 numpy array of orientation matrices
        pos (numpy array): 1*3 numpy array of a sample position follows xyz in [mm], by default set as origin np.array([0., 0., 0.])
                           this parameter might just affetc the number of peaks expected on the detector, whike it does not affect the forward calculated G-vector,
                           follows xyz [mm]
        dsmax (float): maximum d-start [angstrom^-1]
        y0 (float): shift of center-of-rotation in microns
        is_um_by_default (bool): flag of y0 unit in um
        ang_threshold (float): angle tolerance for accepting as matched or unmatched, 2.5 deg by default because the global orientation discretization is about 2.5 degrees
        dty_middle (float): middle position of the dtys, 0 by default
        max_grid_dim (int): maximum grid dimension 0, e.g. Maximum grid dimensions: 2147483647, 65535, 65535 for 48 GB A40 GPU
        verbose (int): 0, 1 or 2, verbose level
    Returns:
        fwd_Gt (numpy array): completeness array, N*14 [Nr_simu, Nr_inter, Completeness, int_corr, ang_sum, U orientations containing 9 elements]
        ind_sort (numpy array): indices for the descending sorting
    """
    start = time.perf_counter()
    ds = ImageD11.sinograms.dataset.load(dset_file)
    if verbose >= 1:
        logging.info('Loading par file:')
        logging.info(ds.parfile)
    pars = ImageD11.parameters.read_par_file(ds.parfile)
    p = pars_conversion.convert_ImageD11pars2p(pars)
    # load phases from parameter file
    ds.phases = ds.get_phases_from_disk()
    ds.phases.unitcells
    ucell = ds.phases.unitcells[phase_str]
    crystal_system = cuda_forward_calc.get_crystal_system_from_spacegroup(ucell.spacegroup)

    # estimate ds_max
    ttheta = np.arctan(np.sqrt((p['detysize']/2*p['pixelysize'])**2 + (p['detzsize']/2*p['pixelzsize'])**2) / p['Lsam2det']) # maximum two-theta [rad]
    if dsmax is None:
        dsmax = 2*np.sin(ttheta/2)/p['wavelength']
    if verbose >= 1:
        logging.info("Got crystal_system of {} for {}".format(crystal_system, phase_str))
        logging.info("Estimated maximum two-theta = {} deg, I will use dsmax = {} A^-1".format(np.degrees(ttheta), dsmax))
        logging.info('Loading hkl from {} unitcell'.format(phase_str))
    
    _, hkls = forward_model.get_hkls(ucell, dsmax = dsmax, verbose = verbose)

    if pos is None:
        pos = np.array([0.0, 0.0, 0.0], dtype='float') # follows xyz [mm]
    else:
        pos = np.asarray(pos, dtype='float')
        assert len(pos) == 3, "This function only supports the input of 1 sample position [xyz in mm]"
    B = xfab.tools.form_b_mat(ucell.lattice_parameters)/(2*np.pi) # remove the factor of 2*pi to be consistent

    # Reshape to (n_Us, 9)
    Us = Us.reshape(-1, 9)
    B = B.reshape(-1, 9)
    
    # prepare input for cuda gpu
    RotDet = p['RotDet']
    S = p['S']
    if p['wedge'] != 0:
        # account for tilt of rotation axis around Y axis
        print('Got non-zero wedge angle: {} deg'.format(p['wedge']))
        w = np.radians(p['wedge'])
        W = np.array([[np.cos(w),         0, np.sin(w)],
               [0,           1,         0],
               [-np.sin(w),         0,  np.cos(w)]], dtype='float') # note the difference between W and WI, ImageD11.transform.compute_g_from_k
        S = np.dot(W, S)
    if ds.omega.shape[0] > 1:
        rot_angles = ds.omega[0]
        rot_angles.sort()
        nr_rot = ds.omega[0].shape[0]
    else:
        # all omega angles are written to a 1D array in some cases
        rot_angles = ds.obincens
        rot_angles.sort()
        nr_rot = len(ds.obincens)
    # rot_step = rot_angles[1] - rot_angles[0]
    rot_step = (rot_angles[nr_rot-1] - rot_angles[0]) / (nr_rot-1)
    nr_hkl = hkls.shape[0]
    if is_um_by_default:
        y0 = y0/1000 # convert to [mm]
    if p['flip_lr_flag']:
        flip_lr_flag = 1
    else:
        flip_lr_flag = 0
    if p['flip_ud_flag']:
        flip_ud_flag = 1
    else:
        flip_ud_flag = 0
    
    if verbose >=2:
        logging.info('Start gpu calculation ...')

    # sort the cf peaks and get peak indices for each angular interval
    sorted_indices = np.argsort(cf_strong.omega)
    cf_omega = cf_strong.omega[sorted_indices]
    cf_dty = cf_strong.dty[sorted_indices]
    cf_gx = cf_strong.gx[sorted_indices]
    cf_gy = cf_strong.gy[sorted_indices]
    cf_gz = cf_strong.gz[sorted_indices]

    # # convert the g vector in sample-system to lab-system, only calculations for x, y components are needed
    # omega_rad = np.deg2rad(cf_omega)
    # cos_omega = np.cos(omega_rad)
    # sin_omega = np.sin(omega_rad)
    # cf_gx = cf_gxs * cos_omega - cf_gys * sin_omega
    # cf_gy = cf_gxs * sin_omega + cf_gys * cos_omega
    
    cf_sum_intensity = cf_strong.sum_intensity[sorted_indices]

    omega_edges = np.concatenate((rot_angles - rot_step/2, [rot_angles[-1] + rot_step/2]))
    omega_indices = np.searchsorted(cf_omega, omega_edges, side='left').astype(np.int64)
    """
    omega_indices = [0,]
    for rot_angle in rot_angles:
        bin_start = rot_angle-rot_step/2
        bin_end = rot_angle+rot_step/2
        start_idx = np.searchsorted(cf_omega, bin_start, side='left')
        end_idx = np.searchsorted(cf_omega, bin_end, side='right') - 1
        omega_indices.append(end_idx)
    omega_indices = np.asarray(omega_indices, dtype = 'int64')
    """
   
    # check whether the sparse pixel data can be fit to the gpu memory
    _, total_memory = cuda.mem_get_info()
    total_memory_gb = total_memory / (1024**3)
    all_data_memory_gb = 4*cf_strong.omega.nbytes/(1024**3) # memory consuming variables are cf_gx, cf_gy, cf_gz, cf_sum_intensity
    if verbose >= 1:
        logging.info("All data memory is {} GB; total GPU memory is {} GB".format(all_data_memory_gb, total_memory_gb))
    if all_data_memory_gb > total_memory_gb*0.8:
        nchunk_cfs = round(np.floor(all_data_memory_gb/(total_memory_gb*0.8))+1)
        chunk_size_cfs = cf_strong.nrows//nchunk_cfs+1
        chunk_cf_flag = True
    else:
        if verbose >= 1:
            logging.info("OK, data can fit to GPU memory. I can compute all in one-shot")
        chunk_size_cfs = cf_strong.nrows
        chunk_cf_flag = False
        
    if chunk_cf_flag:
        # Process data in chunks with optional garbage collection
        chunk_size = int(0.95*max_grid_dim/(nr_hkl*2*5)) # add a factor of 0.95 for safety
        n_Us = Us.shape[0]
        n_chunks = (n_Us + chunk_size - 1) // chunk_size

        if verbose >= 1:
            logging.info('Processing {} voxels/orientations in {} chunks of size {}'.format(n_Us, n_chunks, chunk_size))
    
        all_outputs_comp = []
        for i in range(n_chunks):
            start_idx = i * chunk_size
            end_idx = min((i + 1) * chunk_size, n_Us)
            
            if verbose >= 1:
                logging.info('Processing chunk {}/{} ({} Us)'.format(i+1, n_chunks, end_idx - start_idx))
            
            # Extract chunk
            U_chunk = Us[start_idx:end_idx, :]
            
            output_comp_chunk_temp = []
            print("i_cf, start_cf, end_cf:")
            for i_cf in range(nchunk_cfs):
                # process each chunk of cfs
                cf_start = i_cf*chunk_size_cfs
                cf_end = min((i_cf + 1) * chunk_size_cfs, cf_strong.nrows)
                # get temporary cf
                cf_omega_temp = cf_omega[cf_start:cf_end]
                cf_gx_temp = cf_gx[cf_start:cf_end]
                cf_gy_temp = cf_gy[cf_start:cf_end]
                cf_gz_temp = cf_gz[cf_start:cf_end]
                cf_sum_intensity_temp = cf_sum_intensity[cf_start:cf_end]

                # update omega_indices
                rot_angles_temp = np.arange(cf_omega_temp.min(), cf_omega_temp.max()+rot_step, rot_step)
                nr_rot_temp = rot_angles_temp.shape[0]
                omega_edges_temp = np.concatenate((rot_angles_temp - rot_step/2, [rot_angles_temp[-1] + rot_step/2]))
                omega_indices = np.searchsorted(cf_omega_temp, omega_edges_temp, side='left').astype(np.int64)
                """
                omega_indices = [0,]
                for rot_angle in rot_angles_temp:
                    bin_start = rot_angle-rot_step/2
                    bin_end = rot_angle+rot_step/2
                    start_idx = np.searchsorted(cf_omega_temp, bin_start, side='left')
                    end_idx = np.searchsorted(cf_omega_temp, bin_end, side='right') - 1
                    omega_indices.append(end_idx)
                omega_indices = np.asarray(omega_indices, dtype = 'int64')
                """

                param = [p['Energy'], nr_rot, nr_hkl, p['Lsam2det'], p['dety00'], p['detz00'], p['dety0'], p['detz0'],
                         p['pixelysize'], p['pixelzsize'], p['detysize'], p['detzsize'], p['BeamStopY'][0], p['BeamStopY'][1],
                         p['BeamStopZ'][0], p['BeamStopZ'][1], y0, flip_lr_flag, flip_ud_flag, nr_rot_temp, ang_threshold, dty_middle]
                param = np.asarray(param, dtype='float')
    
                # Initialize CUDA calculator and allocate cf data once
                cuda_fwd_Gt = ForwardGt_match()
                cuda_fwd_Gt.allocate_cf_data(
                    hkls, omega_indices, cf_gx_temp, cf_gy_temp, cf_gz_temp, cf_sum_intensity_temp, rot_angles, rot_angles_temp, RotDet, param
                )
                
                # Process chunk
                output_comp_chunk_dty = cuda_fwd_Gt.run(pos, U_chunk, S, B)
                output_comp_chunk_temp.append(output_comp_chunk_dty)
                # Cleanup GPU memory
                cuda_fwd_Gt.cleanup()
            # merge the output from different chunks of dtys
            output_comp_chunk = np.zeros_like(output_comp_chunk_dty)
            output_comp_chunk = sum(arr[:, [0, 1, 3, 4]] for arr in output_comp_chunk_temp)
            ind_eff = output_comp_chunk[:,0]>0
            output_comp_chunk[ind_eff,2] = output_comp_chunk[ind_eff,1] / output_comp_chunk[ind_eff,0]
            
            # assemble all voxels chunk
            all_outputs_comp.append(output_comp_chunk)
    else:
        # compute in one-shot without the need to chunk cfs
        # it is also runnable by the chunking but decide to separate the code for readability
        param = [p['Energy'], nr_rot, nr_hkl, p['Lsam2det'], p['dety00'], p['detz00'], p['dety0'], p['detz0'],
                     p['pixelysize'], p['pixelzsize'], p['detysize'], p['detzsize'], p['BeamStopY'][0], p['BeamStopY'][1],
                     p['BeamStopZ'][0], p['BeamStopZ'][1], y0, flip_lr_flag, flip_ud_flag, nr_rot, ang_threshold, dty_middle]
        param = np.asarray(param, dtype='float')
        
        # Initialize CUDA calculator and allocate sparse data once
        cuda_fwd_Gt = ForwardGt_match()
        cuda_fwd_Gt.allocate_cf_data(
            hkls, omega_indices, cf_gx, cf_gy, cf_gz, cf_sum_intensity, rot_angles, rot_angles, RotDet, param
        )

        # Process data in chunks with optional garbage collection
        chunk_size = int(0.95*max_grid_dim/(nr_hkl*2*5)) # add a factor of 0.95 for safety
        n_Us = Us.shape[0]
        n_chunks = (n_Us + chunk_size - 1) // chunk_size
        
        if verbose >= 1:
            logging.info('Processing {} voxels/orientations in {} chunks of size {}'.format(n_Us, n_chunks, chunk_size))
    
        all_outputs_comp = []
        for i in range(n_chunks):
            start_idx = i * chunk_size
            end_idx = min((i + 1) * chunk_size, n_Us)
            
            if verbose >= 1:
                logging.info('Processing chunk {}/{} ({} Us)'.format(i+1, n_chunks, end_idx - start_idx))
            
            # Extract chunk
            U_chunk = Us[start_idx:end_idx, :]
            
            # Process chunk
            output_comp_chunk = cuda_fwd_Gt.run(pos, U_chunk, S, B)
            all_outputs_comp.append(output_comp_chunk)
        # Cleanup GPU memory
        cuda_fwd_Gt.cleanup()

    if verbose >= 2:
        logging.info('Finished GPU calculation for all chunks...')
    end = time.perf_counter()
    if verbose >= 1:
        print("Total execution time: {:.4f} seconds".format(end - start))
    
    if all_outputs_comp and isinstance(all_outputs_comp[0], np.ndarray):
        fwd_Gt_match = np.column_stack([np.vstack(all_outputs_comp), Us])
        ind_sort = np.argsort(fwd_Gt_match[:,2])
        fwd_Gt_match = fwd_Gt_match[ind_sort[::-1], :] # descending order
        return fwd_Gt_match, ind_sort[::-1]
    else:
        return None, None


def fwd_Gt_for_Us(dset_file, phase_str, Us, dsmax = 1.2, max_grid_dim = 2e9, verbose=1):
    """
    compute forward G vectors (in sample system) for a given list of orientations
    Args:
        dset_file (str): dataset file name
        phase_str (str): phase name
        Us (numpy array): N*3*3 numpy array of orientation matrices
        dsmax (float): maximum d-start [angstrom^-1]
        max_grid_dim (int): maximum grid dimension 0, e.g. Maximum grid dimensions: 2147483647, 65535, 65535 for 48 GB A40 GPU
        verbose (int): 0, 1 or 2, verbose level
    Returns:
        fwd_Gt (numpy array):
            # 0-4: omega_angle, h, k, l, 2-theta_deg
            # 5-9: Gw_xyz, Gt_norm, 1/d_hkl
            # 10-19: idx, U orientation matrix
    """
    start = time.perf_counter()
    ds = ImageD11.sinograms.dataset.load(dset_file)
    if verbose >= 1:
        logging.info('Loading par file:')
        logging.info(ds.parfile)
    pars = ImageD11.parameters.read_par_file(ds.parfile)
    p = pars_conversion.convert_ImageD11pars2p(pars)
    # load phases from parameter file
    ds.phases = ds.get_phases_from_disk()
    ds.phases.unitcells
    ucell = ds.phases.unitcells[phase_str]
    crystal_system = cuda_forward_calc.get_crystal_system_from_spacegroup(ucell.spacegroup)

    # estimate ds_max
    ttheta = np.arctan(np.sqrt((p['detysize']/2*p['pixelysize'])**2 + (p['detzsize']/2*p['pixelzsize'])**2) / p['Lsam2det']) # maximum two-theta [rad]    
    if dsmax is None:
        dsmax = 2*np.sin(ttheta/2)/p['wavelength']
    if verbose >= 1:
        logging.info("Got crystal_system of {} for {}".format(crystal_system, phase_str))
        logging.info("Estimated maximum two-theta = {} deg, I will use dsmax = {} A^-1".format(np.degrees(ttheta), dsmax))
        logging.info('Loading hkl from {} unitcell'.format(phase_str))
    
    _, hkls = forward_model.get_hkls(ucell, dsmax = dsmax, verbose = verbose)
    B = xfab.tools.form_b_mat(ucell.lattice_parameters)/(2*np.pi) # remove the factor of 2*pi to be consistent

    # Reshape to (n_Us, 9)
    Us = Us.reshape(-1, 9)
    B = B.reshape(-1, 9)
    
    # prepare input for cuda gpu
    S = p['S']
    if p['wedge'] != 0:
        # account for tilt of rotation axis around Y axis
        print('Got non-zero wedge angle: {} deg'.format(p['wedge']))
        w = np.radians(p['wedge'])
        W = np.array([[np.cos(w),         0, np.sin(w)],
               [0,           1,         0],
               [-np.sin(w),         0,  np.cos(w)]], dtype='float') # note the difference between W and WI, ImageD11.transform.compute_g_from_k
        S = np.dot(W, S)
    if ds.omega.shape[0] > 1:
        rot_angles = ds.omega[0]
        rot_angles.sort()
        nr_rot = ds.omega[0].shape[0]
    else:
        # all omega angles are written to a 1D array in some cases
        rot_angles = ds.obincens
        rot_angles.sort()
        nr_rot = len(ds.obincens)
    # rot_step = rot_angles[1] - rot_angles[0]
    rot_step = (rot_angles[nr_rot-1] - rot_angles[0]) / (nr_rot-1)
    nr_hkl = hkls.shape[0]
    if verbose >=2:
        logging.info('Start gpu calculation ...')
    param = [p['Energy'], nr_hkl, nr_rot, np.rad2deg(ttheta)]
    param = np.asarray(param, dtype='float')

    # Process data in chunks with optional garbage collection
    chunk_size = int(0.95*max_grid_dim/(nr_hkl*2*20)) # add a factor of 0.95 for safety
    n_Us = Us.shape[0]
    n_chunks = (n_Us + chunk_size - 1) // chunk_size

    if verbose >= 1:
        logging.info('Processing {} Us in {} chunks of size {}'.format(n_Us, n_chunks, chunk_size))
    
    all_outputs = []
    cuda_fwd_Gt = ForwardGt()
    for i in range(n_chunks):
        start_idx = i * chunk_size
        end_idx = min((i + 1) * chunk_size, n_Us)
        
        if verbose >= 1:
            logging.info('Processing chunk {}/{} ({} Us)'.format(i+1, n_chunks, end_idx - start_idx))
        
        # Extract chunk
        U_chunk = Us[start_idx:end_idx, :]
        # Process chunk
        output_chunk = cuda_fwd_Gt.run(U_chunk, S, B, hkls, rot_angles, param)
        if isinstance(output_chunk, np.ndarray) and verbose >= 1:
            memory_bytes = output_chunk.nbytes
            memory_gb = memory_bytes / (1024 * 1024 * 1024)
            logging.info('output_chunk memory: {:.2f} GB'.format(memory_gb))
        output_chunk[:,10] += start_idx    # ensure the right indices for the Us
        all_outputs.append(output_chunk)
        # Cleanup GPU memory
        cuda_fwd_Gt.cleanup()
    if verbose >= 2:
        logging.info('Finished GPU calculation for all chunks...')

    if all_outputs and isinstance(all_outputs[0], np.ndarray):
        fwd_Gt = np.vstack(all_outputs) if all_outputs[0].ndim > 1 else np.concatenate(all_outputs)
    else:
        fwd_Gt = None
    end = time.perf_counter()
    if verbose >= 1:
        print("Total execution time: {:.4f} seconds".format(end - start))
    
    return fwd_Gt


def get_max_prefix_number_of_DS(directory = os.getcwd(), post_fix='DS.h5'):
    """
    Find the maximum prefix number from files named *DS.h5
    Args:
        directory (str): directory to search for "*DS.h5" files
    Returns:
        number (int): the maximum prefix number in front of "*DS.h5"
    """
    files = glob.glob(os.path.join(directory, '*'+post_fix))
    numbers = []
    for file in files:
        filename = os.path.basename(file)
        if filename.endswith(post_fix):
            try:
                num = int(filename.replace(post_fix, ''))
                numbers.append(num)
            except ValueError:
                continue  # Skip if prefix is not a number
    return max(numbers) if numbers else None


def convert_DS2tensor_map(DS, ref_ucell, phase_id=0, voxel_size = 1.0, merge_flag=False, min_vol = 5, min_misori=3.0, plot_flag=True):
    """
    Convert DS dict to tensor_map defined in ImageD11.sinograms.tensor_map.TensorMap
    Args:
        DS (dict): DS dict contains the pre-reconstructed map, normally DS contains the following keys: B, U, completeness, intensity, labels, mask
        ref_ucell: ImageD11.unitcell object using "strain-free" lattice parameter
        phase_id (int): 0, 1, 2, nothing is -1
        voxel_size (float): voxel size for the grain map, default is the same as ds.ystep [um]
        merge_flag (bool): flag for merging voxels with similar orientation to update grain labels
        min_misori (float): minimum misorientation to identify different grains [deg]
        min_vol (int): minimum number of voxels to be considered as noisy grains
        plot_flag (bool): flag for plotting
    Returns:
        tensor_map (class): TensorMap class
        DS (dict): updated DS dict
    """
    if 'mask' not in DS.keys() and 'labels' in DS.keys():
        DS['mask'] = DS['labels'] > -1
    assert "mask" in DS.keys(), "DS key must contain mask"
    assert "U" in DS.keys(), "DS key must contain U"
    assert "B" in DS.keys(), "DS key must contain B"
    
    DS = _merge_grain_labels(DS, ref_ucell, merge_flag, min_vol, min_misori)
    return _make_tensor_map(DS, ref_ucell, phase_id, voxel_size, plot_flag)


def _merge_grain_labels(DS, ref_ucell, merge_flag, min_vol, min_misori, strict=False):
    """Require successful merging before using labels to assign sparse pixels."""
    merged_done = False
    if merge_flag:
        # need to get Rodrigues vector first
        DS['Rod'] = np.empty((DS['U'].shape[0], DS['U'].shape[1], DS['U'].shape[2], 3))
        DS['Rod'].fill(np.nan)
        # assign Rodrigues vector
        try:
            for i in range(DS['U'].shape[0]):
                for j in range(DS['U'].shape[1]):
                    for k in range(DS['U'].shape[2]):
                        if not np.isnan(DS['U'][i, j, k, 0, 0]):
                            DS['Rod'][i, j, k] = ori_converter.quat2rod(ori_converter.u2quat(DS['U'][i, j, k, :, :]))
            print('Merging voxels with similar orientations to update the labels......Got Rodrigues vector for each voxel !')
            # merge voxels with similar orientations
            crystal_system = cuda_forward_calc.get_crystal_system_from_spacegroup(ref_ucell.spacegroup)
            DS = grainmaps.DS_merge_and_identify_grains(DS, FirstGrainID = 0, min_misori = min_misori, dis_tol = np.sqrt(3), crystal_system = crystal_system, count_max = 100)
            merged_done = True
            DS = grainmaps.DS_clean_small_grains(DS, min_vol = min_vol, FirstGrainID = 0, dis_tol = np.sqrt(3), min_misori = min_misori, crystal_system = crystal_system, connectivity = 2, verbose = 0)
            DS = grainmaps.DS_merge_and_identify_grains(DS, FirstGrainID = 0, min_misori = min_misori, crystal_system=crystal_system)
        except KeyError as e:
            if strict:
                raise
            print("Key error: {}".format(e))
        except Exception as e:
            if strict:
                raise
            print("An unexpected error occurred: {}".format(e))
    if not merged_done:
        # effective labels offset back to 0
        DS['labels'] = DS['labels'] - DS['labels'][DS['labels']>-1].min()
        DS['labels'][DS['labels']<0] = -1
    
    return DS


def _make_tensor_map(DS, ref_ucell, phase_id, voxel_size, plot_flag):
    """Build the TensorMap from final labels without renumbering surviving IDs."""
    DS['phase_ids'] = np.full(DS['labels'].shape, -1, dtype="int32")
    DS['phase_ids'][DS['labels'] > -1] = phase_id
    DS['UB'] = np.einsum('...ij,...jk->...ik', DS['U'], DS['B'])
    DS['UBI'] = np.linalg.inv(DS['UB'])

    # initialize tensor_map
    tensor_map = TensorMap(phases={phase_id: ref_ucell}, steps=[voxel_size, voxel_size, voxel_size])
    for key, value in DS.items():
        if key in ['recon_para', 'voxel_size', 'pxy_pixel', 'run_time_in_seconds', 'sxyz_mm', 'dsmax', 'y0', 'phase_str']:
            continue
        tensor_map.add_map(key, value)
    tensor_map.get_ipf_maps()
    other_keys = ["eps_sample", 'euler', 'mt', 'unitcell']
    for key in other_keys:
        # Get the property value dynamically
        value = getattr(tensor_map, key)
        print("Got {} with a shape of {}".format(key, value.shape))

    # update DS
    for key in ['ipf_x', 'ipf_y', 'ipf_z']:
        DS[key] = tensor_map[key]
    if plot_flag:
        try:
            f, a = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(12,8))
            a = a.ravel()
            if 'completeness' in DS.keys():
                im0 = a[0].imshow(DS['completeness'][0,:,:], origin='lower')
                a[0].set_title('(a) Completeness')
                a[0].set_xlabel('Lab X axis --->')
                a[0].set_ylabel('Lab Y axis --->')
                plt.colorbar(im0, ax=a[0], fraction=0.046, pad=0.04)

            im1 = a[1].imshow(DS['intensity'][0,:,:], origin='lower')
            a[1].set_title('(b) Intensity')
            a[1].set_xlabel('Lab X axis --->')
            a[1].set_ylabel('Lab Y axis --->')
            plt.colorbar(im1, ax=a[1], fraction=0.046, pad=0.04)

            im2 = a[2].imshow(DS['labels'][0,:,:], origin='lower')
            a[2].set_title('(c) Labels')
            a[2].set_xlabel('Lab X axis --->')
            a[2].set_ylabel('Lab Y axis --->')
            plt.colorbar(im2, ax=a[2], fraction=0.046, pad=0.04)

            im3 = a[3].imshow(DS['ipf_z'][0,...], origin='lower')
            a[3].set_title('(d) ipf_z')
            a[3].set_xlabel('Lab X axis --->')
            a[3].set_ylabel('Lab Y axis --->')
            plt.colorbar(im3, ax=a[3], fraction=0.046, pad=0.04)
            
            plt.tight_layout()
            plt.show()
        except Exception as e:
            print("Failed to plot DS: {}".format(e))
    
    return tensor_map, DS


def combine_2grainmaps(grainmap_file, grainmap_file_fwd, crystal_system, min_misori=5, plot_flag=True):
    """
    combine two grainmaps by providing two grainmap file names, usually to combine tomo and fwd_recon maps
    Args:
        grainmap_file (str): grain map filename, e.g. 'Mg4Al_s2_nscope_s3dxrd_9.6p1N_z0_grains.h5'
        grainmap_file_fwd (str): grain map filename, e.g. 'Mg4Al_s2_nscope_s3dxrd_9.6p1N_z0_fwdI_tmap_Mg.h5'
        crystal_system (str): crystal system, e.g. in ['cubic', 'hexagonal', 'trigonal', 'tetragonal', 'orthorhombic', 'monoclinic', 'triclinic']
        min_misori (float): threshold of disorientation angle, for each pair voxel across the two maps,
                            above which the voxel is taken from the original map, below which the voxel is taken from the fwd_recon map
        plot_flag (bool): plot flag
    Returns:
        DS_new (dict): combined DS grain map
            convert to tensor map, run
            tensor_map, DS = cuda_forward_recon.convert_DS2tensor_map(DS, ucell, voxel_size = ds.ystep, merge_flag=False, plot_flag=True)
    """
    gm = grainmaps.grainmap(filename = grainmap_file, crystal_system=crystal_system)
    gm_fwd = grainmaps.grainmap(filename = grainmap_file_fwd, crystal_system=crystal_system)

    assert 'U' in gm.DS.keys(), "gm.DS must contain the key U"
    assert 'U' in gm_fwd.DS.keys(), "gm_fwd.DS must contain the key U"

    # Centre-crop both maps to their common spatial dimensions.
    shapes = [gm.DS['U'].shape[:3], gm_fwd.DS['U'].shape[:3]]
    target_shape = tuple(min(s1, s2) for s1, s2 in zip(*shapes))
    # Odd differences require an explicit choice of physical alignment.
    for shape in shapes:
        if any((size - target) % 2 for size, target in zip(shape, target_shape)):
            raise ValueError('Map shapes {} cannot be centre-aligned by integer cropping.'.format(shapes))
    for grain_map, shape in zip([gm, gm_fwd], shapes):
        if shape == target_shape:
            continue
        starts = tuple((size - target) // 2 for size, target in zip(shape, target_shape))
        crop = tuple(slice(start, start + size) for start, size in zip(starts, target_shape))
        for key, value in grain_map.DS.items():
            if not isinstance(value, np.ndarray):
                continue
            if value.ndim >= 3 and value.shape[:3] == shape:
                grain_map.DS[key] = value[crop].copy()
            elif key == 'mask' and value.ndim == 2 and value.shape == shape[1:]:
                grain_map.DS[key] = value[crop[1:]].copy()
        print('********************** Centre-cropped grain map from {} to {}.'.format(shape, target_shape))
        
    # Get boolean masks for non-NaN values
    mask1 = ~np.isnan(gm.DS['U'])
    mask2 = ~np.isnan(gm_fwd.DS['U'])
    
    # Find where both are non-NaN
    common_mask = mask1 & mask2
    
    common_spatial_all = common_mask.all(axis=(-2, -1)) 
    mask_ind = np.argwhere(common_spatial_all==True)
    print("Number of common non-NaN elements in both maps: {} == {}**2".format(np.sum(common_spatial_all), np.sqrt(np.sum(common_spatial_all))))

    # compute disorientation
    print("Computing disorientation for each voxel pair......it might take some time...")
    ori1 = np.transpose(gm.DS['U'][mask_ind[:,0], mask_ind[:,1], mask_ind[:,2], :, :], axes=(0, 2, 1))
    ori2 = np.transpose(gm_fwd.DS['U'][mask_ind[:,0], mask_ind[:,1], mask_ind[:,2], :, :], axes=(0, 2, 1))
    
    angles_rad, axes, axes_xyz = grainmaps.disorientation_list(ori1, ori2, crystal_structure=grainmaps.Symmetry[crystal_system])
    angles_deg = np.rad2deg(angles_rad)

    # find the voxels that are only reconstructed by fwd_recon
    mask_ind_fwd = np.argwhere(mask2.all(axis=(-2, -1))==True)
    A = set(map(tuple, mask_ind_fwd))
    B = set(map(tuple, mask_ind))
    only_in_fwd = np.array(list(A - B))
    only_in_mask = np.array(list(B - A))
    print("Number of only_in_fwd elements: {}".format(only_in_fwd.shape[0]))
    
    # initialize DS_new
    DS_new = {}
    for key in gm.DS.keys():
        if key == 'voxel_size':
            DS_new[key] = gm.DS[key]
        else:
            arr = gm.DS[key]
            dtype = arr.dtype
            if key in ['ipf_x', 'ipf_y', 'ipf_z', 'intensity', 'nuniq']:
                DS_new[key] = np.zeros(arr.shape, dtype=dtype)
            elif key in ['labels']:
                if np.issubdtype(dtype, np.signedinteger):
                    DS_new[key] = np.full(arr.shape, -1, dtype=dtype)
                else:
                    DS_new[key] = np.zeros(arr.shape, dtype=dtype)
            else:
                # Only use NaN for float types
                if np.issubdtype(dtype, np.floating):
                    DS_new[key] = np.full(arr.shape, np.nan, dtype=dtype)
                else:
                    # For non-float, use 0
                    DS_new[key] = np.zeros(arr.shape, dtype=dtype)
    
    # find indices to keep or change for the reference map
    ind_to_change = np.argwhere(angles_deg<min_misori)
    ind_to_keep = np.argwhere(angles_deg>=min_misori)
    print("Number of elements to change: {}".format(ind_to_change.shape[0]))
    print("NUmber of elements to keep: {}".format(ind_to_keep.shape[0]))

    # assign values for each voxel
    for key in DS_new.keys():
        if len(DS_new[key].shape) == 3:
            if len(ind_to_keep)>0:
                DS_new[key][mask_ind[ind_to_keep, 0], mask_ind[ind_to_keep, 1], mask_ind[ind_to_keep, 2]] = gm.DS[key][mask_ind[ind_to_keep, 0], mask_ind[ind_to_keep, 1], mask_ind[ind_to_keep, 2]]
            if len(ind_to_change)>0:
                DS_new[key][mask_ind[ind_to_change, 0], mask_ind[ind_to_change, 1], mask_ind[ind_to_change, 2]] = gm_fwd.DS[key][mask_ind[ind_to_change, 0], mask_ind[ind_to_change, 1], mask_ind[ind_to_change, 2]]
            if len(only_in_fwd)>0:
                DS_new[key][only_in_fwd[:, 0], only_in_fwd[:, 1], only_in_fwd[:, 2]] = gm_fwd.DS[key][only_in_fwd[:, 0], only_in_fwd[:, 1], only_in_fwd[:, 2]]        
        elif len(DS_new[key].shape) == 4:
            if len(ind_to_keep)>0:
                DS_new[key][mask_ind[ind_to_keep, 0], mask_ind[ind_to_keep, 1], mask_ind[ind_to_keep, 2], :] = gm.DS[key][mask_ind[ind_to_keep, 0], mask_ind[ind_to_keep, 1], mask_ind[ind_to_keep, 2], :]
            if len(ind_to_change)>0:
                DS_new[key][mask_ind[ind_to_change, 0], mask_ind[ind_to_change, 1], mask_ind[ind_to_change, 2], :] = gm_fwd.DS[key][mask_ind[ind_to_change, 0], mask_ind[ind_to_change, 1], mask_ind[ind_to_change, 2], :]
            DS_new[key][only_in_fwd[:, 0], only_in_fwd[:, 1], only_in_fwd[:, 2], :] = gm_fwd.DS[key][only_in_fwd[:, 0], only_in_fwd[:, 1], only_in_fwd[:, 2], :] 
        elif len(DS_new[key].shape) == 5:
            if len(ind_to_keep)>0:
                DS_new[key][mask_ind[ind_to_keep, 0], mask_ind[ind_to_keep, 1], mask_ind[ind_to_keep, 2], :, :] = gm.DS[key][mask_ind[ind_to_keep, 0], mask_ind[ind_to_keep, 1], mask_ind[ind_to_keep, 2], :, :]
            if len(ind_to_change)>0:
                DS_new[key][mask_ind[ind_to_change, 0], mask_ind[ind_to_change, 1], mask_ind[ind_to_change, 2], :, :] = gm_fwd.DS[key][mask_ind[ind_to_change, 0], mask_ind[ind_to_change, 1], mask_ind[ind_to_change, 2], :, :]
            if len(only_in_fwd)>0:
                DS_new[key][only_in_fwd[:, 0], only_in_fwd[:, 1], only_in_fwd[:, 2], :, :] = gm_fwd.DS[key][only_in_fwd[:, 0], only_in_fwd[:, 1], only_in_fwd[:, 2], :, :]
    if plot_flag:
        try:
            f, a = plt.subplots(2, 3, sharex=True, sharey=True, figsize=(12, 8))
            a[0,0].imshow(gm.DS['ipf_z'][0,...], origin='lower')
            a[0,0].set_title('(a) tomo, ipf_z')
            a[1,0].imshow(gm.DS['labels'][0,...], origin='lower')
            a[1,0].set_title('(d) tomo, labels')
    
            a[0,1].imshow(gm_fwd.DS['ipf_z'][0,...], origin='lower')
            a[0,1].set_title('(b) fwd_recon, ipf_z')
            a[1,1].imshow(gm_fwd.DS['labels'][0,...], origin='lower')
            a[1,1].set_title('(e) fwd_recon, labels')
    
            a[0,2].imshow(DS_new['ipf_z'][0,...], origin='lower')
            a[0,2].set_title('(c) tomo+fwd_recon, ipf_z')
            a[1,2].imshow(DS_new['labels'][0,...], origin='lower')
            a[1,2].set_title('(f) tomo+fwd_recon, labels')
        except Exception as e:
            print("Failed to plot: {}".format(e))
    
    return DS_new


def _score_regional_batches(DS, mask, seed_yx, nr_sparse, orientation_batches, score,
                            regional_tile_size, minComp, verbose):
    """Apply the original search bounds and score the seed's orientation batches."""
    voxel_mask = None
    if nr_sparse > 2e8 and mask.shape[-1] > 500:
        target_nr_voxels = int(100000/np.sqrt(nr_sparse/2e8))
        half_size = max(20, int((np.sqrt(target_nr_voxels) - 1)/2))
        sample_mask = mask[np.newaxis, ...] if mask.ndim == 2 else mask
        voxel_mask = cuda_forward_calc.get_regional_voxel_mask(sample_mask, (0,) + seed_yx, (0, half_size, half_size))
        if verbose >= 0:
            logging.info("Use half_size of {} pixels to limit the regional indexing...".format(half_size))

    sample_shape = np.shape(DS['mask'] if DS is not None else mask)
    if regional_tile_size is None or (len(sample_shape) == 3 and sample_shape[0] > 1):
        for Us in orientation_batches:
            DS, _ = score(Us, DS=DS, voxel_mask=voxel_mask)
        return DS

    sample_mask = np.asarray(DS['mask'] if DS is not None else mask, dtype=bool)
    if sample_mask.ndim == 2:
        sample_mask = sample_mask[np.newaxis, ...]
    if voxel_mask is not None:
        if voxel_mask.shape != sample_mask.shape:
            raise ValueError('Regional bounds and the DS sample mask must have the same shape.')
        sample_mask = sample_mask & voxel_mask
    return regional_indexing.score_adaptive_region(DS, sample_mask, seed_yx, orientation_batches,
                                                   score, regional_tile_size, minComp, verbose)


def _tomo_forward_scores(cache, sparse, pos, u, b, y0, is_um, tol_pixel, int_factor, f2scan):
    """Score paired xyz (mm), U and B trials with the indexing CUDA kernel."""
    comp = cuda_forward_comp
    p = cache.p
    nr_rot, nr_hkl = cache.nr_rot, len(cache.hkls)
    if nr_rot != sparse['nr_rot_per_dty'] or nr_rot < 2 or len(sparse['dtys']) < 2:
        raise ValueError('Check rotation frames and translations for forward validation.')
    param = [p['Energy'], nr_rot, nr_hkl, p['Lsam2det'], p['dety00'], p['detz00'], p['dety0'], p['detz0'],
             p['pixelysize'], p['pixelzsize'], p['detysize'], p['detzsize'], p['BeamStopY'][0], p['BeamStopY'][1],
             p['BeamStopZ'][0], p['BeamStopZ'][1], y0/1000. if is_um else y0, int_factor, cache.Rmax_from_mask,
             cache.flip_lr_flag, cache.flip_ud_flag, len(sparse['dtys']), tol_pixel, int(f2scan)]
    ranges = comp._scoring_dty_ranges(sparse, nr_rot, nr_hkl)
    totals = np.zeros((len(pos), 8), dtype=np.float64)
    for chunk in comp._dty_chunks(sparse, cache.rot_start_each_dty, is_um, ranges):
        calc = comp._chunk_calculator(cache.hkls, cache.hkls_sf, cache.hkls_weight, chunk,
                                      cache.rot_angles, cache.RotDet, param)
        try:
            for start in range(0, len(pos), 65536):
                part = slice(start, start + 65536)
                totals[part] += calc.run(pos[part], u[part], cache.S, b[part])
        finally:
            calc.cleanup()
    return comp._finalize_chunk_scores(totals)


def _tomo_candidates(labels, grains, support, sample, threshold):
    """One layer per cycle. Try each face neighbour's U at the target site."""
    empty = (labels < 0) | ~np.isfinite(labels)
    rows = []
    nx = labels.shape[2]
    for gid, grain in grains.items():
        if grain['status'] != 'ok':
            continue
        y1, y2, x1, x2 = grain['bbox']
        region = np.s_[0, y1:y2, x1:x2]
        own = labels[region] == gid
        old = support[region]
        occ = np.asarray(grain['occupancy'], dtype=support.dtype)
        # Unknown owners (including unselected grains) cannot be displaced.
        target = sample[region] & ~own & np.isfinite(occ) & (occ >= threshold)
        target &= empty[region] | (np.isfinite(old) & (occ > old))
        y, x = np.nonzero(target)
        if not y.size:
            continue
        donor = np.pad(own & np.isfinite(old) & (old >= threshold), 1, mode='constant')
        sites = (y+y1)*nx + x+x1
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            keep = donor[y+1+dy, x+1+dx]
            if keep.any():
                rows.append((sites[keep], sites[keep] + dy*nx + dx, occ[y[keep], x[keep]]))
    if rows:
        return tuple(np.concatenate(col) for col in zip(*rows))


def _validate_tomo_candidates(DS, candidates, support, threshold, min_comp, cache, score):
    """Require forward support at each new position. Recheck competing owners together."""
    sites, sources, occupancy = candidates
    labels = DS['labels'].ravel()
    old = support.ravel()[sites]
    protected = old >= threshold
    incumbents, inverse = np.unique(sites[protected], return_inverse=True)
    targets = np.r_[sites, incumbents]
    rotations = DS['U'].reshape(-1, 3, 3)[np.r_[sources, incumbents]]
    basis = np.tile(cache.B0, (len(targets), 1, 1))
    basis[len(sites):] = DS['B'].reshape(-1, 3, 3)[incumbents]
    zyx = np.column_stack(np.unravel_index(targets, support.shape))
    pos = (zyx - np.asarray(support.shape)/2. + 0.5)*DS['voxel_size']
    if DS.get('voxel_size_unit', 'um') in ('um', b'um'):
        pos = pos/1000.
    usable = np.isfinite(rotations).all(axis=(1, 2)) & np.isfinite(basis).all(axis=(1, 2))
    if not usable.any():
        return None
    scores = np.full((len(targets), 4), np.nan)
    scores[usable] = score(pos[usable, ::-1], rotations[usable], basis[usable])
    trials = scores[:len(sites)]
    valid = (np.isfinite(trials).all(axis=1) & (trials[:, 0] > 0) & (trials[:, 1] > 0)
             & (trials[:, 2] >= min_comp))
    incumbent = scores[len(sites):][inverse]
    valid[protected] &= (incumbent[:, 0] > 0) & (trials[protected, 2] > incumbent[:, 2])
    if not valid.any():
        return None
    # Among validated proposals prefer higher occupancy, completeness, then intensity.
    # Break exact ties by smaller grain ID and source index, independent of grain order.
    ii = np.flatnonzero(valid)
    order = np.lexsort((sources[ii], labels[sources[ii]], -trials[ii, 3], -trials[ii, 2],
                        -occupancy[ii], sites[ii]))
    ii = ii[order]
    win = ii[np.r_[True, np.diff(sites[ii]) != 0]]
    return (np.unravel_index(sites[win], support.shape), np.unravel_index(sources[win], support.shape),
            occupancy[win], trials[win])


def _assign_tomo_voxels(out, current, winners, B0):
    """Transfer the winning orientation, never the donor's strain or scores."""
    dst, src, _, scores = winners
    for key in ('labels', 'phase_ids', 'U', 'Rod', 'euler', 'ipf_x', 'ipf_y', 'ipf_z'):
        if key in out:
            out[key][dst] = current[key][src]
    out['B'][dst] = B0
    ub = np.matmul(out['U'][dst], B0)
    if 'UB' in out:
        out['UB'][dst] = ub
    if 'UBI' in out:
        out['UBI'][dst] = np.linalg.inv(ub)
    for key, col in (('nuniq', 1), ('completeness', 2), ('intensity', 3)):
        if key in out:
            out[key][dst] = scores[:, col]


def _clear_tomo_voxels(DS, removed):
    """Reset rejected voxels to the empty ds_fwd_voxel state on a copy."""
    out = dict(DS)
    zero = ('ipf_x', 'ipf_y', 'ipf_z', 'strain_updated', 'orientation_updated', 'rotation_rad', 'strain_active')
    ids = ('labels', 'phase_ids')
    fields = ('U', 'B', 'UB', 'UBI', 'Rod', 'euler', 'unitcell', 'mt', 'completeness',
              'intensity', 'nuniq', 'npks', 'eps_sample', 'eps_crystal', 'eps_devia',
              'eps_hydro', 'sig_sample', 'sig_crystal', 'sig_mises', 'eps_sample_original',
              'strain_min_information', 'strain_condition', 'strain_regularization_factor')
    for key in ids + zero + fields:
        if key not in DS:
            continue
        value = np.asarray(DS[key])
        if value.shape[:3] != removed.shape:
            raise ValueError('DS field {} does not match labels.'.format(key))
        if key in ids:
            if value.dtype.kind in 'bu':
                raise ValueError('{} must be able to represent -1.'.format(key))
            fill = -1
        elif key in zero or value.dtype.kind in 'biu':
            fill = 0
        else:
            fill = np.nan
        out[key] = value.copy()
        out[key][removed] = fill
    out['mask'] = np.copy(DS['mask'])
    return out


def _log_tomo_grains(grains, before, after):
    """Summarize final changes relative to the merged map, within each grain crop."""
    for gid in sorted(grains):
        grain = grains[gid]
        if grain['status'] != 'ok':
            logging.warning('Keeping grain %s unchanged (%s, pixels=%d, reflections=%d).',
                            gid, grain['status'], grain.get('nr_pixels', 0), grain.get('nr_reflections', 0))
            continue
        y1, y2, x1, x2 = grain['bbox']
        region = np.s_[0, y1:y2, x1:x2]
        old, new = before[region], after[region]
        own, final = old == gid, new == gid
        occ = grain['occupancy']
        valid = occ[own & np.isfinite(occ)]
        logging.info('Tomography grain %s: voxels %d -> %d, removed=%d added=%d moved_in=%d moved_out=%d, '
                     'pixels=%d ambiguous=%d reflections=%d max_gap_deg=%.2f sum_intensity=%.6g '
                     'background=%.6g reference=%.6g median_occupancy=%.3f backprojection_s=%.3f',
                     gid, np.count_nonzero(own), np.count_nonzero(final),
                     np.count_nonzero(own & (new < 0)), np.count_nonzero(final & (old < 0)),
                     np.count_nonzero(final & ~own & (old >= 0)), np.count_nonzero(own & ~final & (new >= 0)),
                     grain.get('nr_pixels', 0), grain.get('nr_ambiguous', 0), grain.get('nr_reflections', 0),
                     grain.get('max_gap_deg', np.nan), grain.get('sum_intensity', 0.),
                     grain.get('background', np.nan), grain.get('reference', np.nan),
                     np.median(valid) if valid.size else np.nan, grain.get('backprojection_seconds', 0.))


def refine_grainmap_shape(dset_file, phase_str, DS, sparse_cuda_dict, y0, occupancy_threshold,
                          niter=30, method='astra', astra_method=None, ncycles=1, **options):
    """Refine merged grains using their jointly matched diffraction intensities.
    Args:
        dset_file, phase_str: Scan dataset and phase used for forward projection.
        DS: Merged single-slice map with mask, labels, U, B and voxel_size in um.
        sparse_cuda_dict: Measured sparse pixels with frame offsets and motor readings.
        y0: Rotation axis in scan units (um unless sparse_dty_unit='mm').
        occupancy_threshold: Minimum relative contrast to keep, in (0, 1].
        niter: Iterations per grain on fixed jointly matched sinograms.
        method: 'astra' (GPU by default) or explicit 'mlem' for CPU backprojection.
        astra_method: Iterative ASTRA algorithm, default EM_CUDA.
        ncycles: Maximum boundary updates using one fixed reconstruction of the
            original merged map. Trimming alone requires only one pass.
        options: grow=True also permits one layer of growth per cycle. Test the
            orientations of supported face neighbours at the target with CUDA
            and strain-free B0. Require minComp (standalone default 0.45) with
            validation_tol_pixel (default 0.5 px), f2scan and twin_recon as in
            indexing. A supported owner loses only on strictly better occupancy
            and completeness. Unknown and unselected owners are protected.
            Set protect_comp in [0, 1] to require both weak occupancy and low
            completeness for removal. Competitors must beat the protected
            voxel's completeness. Omit it to use occupancy alone for trimming.
            Other reconstruct_grainmap settings include tol_pixel, tol_dty (um),
            tol_omega (deg), assignment, projection_batch or precomputed fwd_peaks.
    Returns:
        out: DS copy with unsupported voxels cleared. tomo_occupancy records the
            winning or last evaluated contrast. NaN means no decision was possible.
    """
    from ImageD11.forward_model import cuda_tomo_refinement
    if isinstance(niter, (bool, np.bool_)) or not isinstance(niter, (int, np.integer)) or niter < 1:
        raise ValueError('niter must be a positive integer.')
    if method == 'astra':
        if astra_method is None:
            astra_method = 'EM_CUDA'
        if astra_method.upper() not in ('EM_CUDA', 'SIRT_CUDA', 'CUDA', 'SART_CUDA', 'CGLS_CUDA', 'SIRT'):
            raise ValueError('Choose an iterative ASTRA method.')
        options['astra_method'] = astra_method
        options['use_dataset_shift'] = True
    elif method != 'mlem' or astra_method is not None:
        raise ValueError("Use method='astra' or method='mlem' without astra_method.")

    labels = np.asarray(DS['labels'])
    sample = cuda_tomo_refinement._slice_mask(DS['mask'], labels.shape)
    if isinstance(ncycles, (bool, np.bool_)) or not isinstance(ncycles, (int, np.integer)) or ncycles < 1:
        raise ValueError('ncycles must be a positive integer.')
    if not np.isfinite(occupancy_threshold) or not 0 < occupancy_threshold <= 1:
        raise ValueError('occupancy_threshold must be in (0, 1].')

    protect_comp = options.pop('protect_comp', None)
    if protect_comp is not None:
        if not np.isfinite(protect_comp) or not 0 <= protect_comp <= 1:
            raise ValueError('protect_comp must be in [0, 1].')
        if np.shape(DS.get('completeness')) != labels.shape:
            raise ValueError('protect_comp needs a completeness map matching labels.')
        logging.info('Protecting voxels with completeness >= %g against trimming.', protect_comp)

    grow = options.pop('grow', False)
    if not isinstance(grow, (bool, np.bool_)):
        raise ValueError('grow must be boolean.')
    if grow:
        min_comp = options.pop('minComp', 0.45)
        pixel = options.pop('validation_tol_pixel', 0.5)
        if not 0 < min_comp <= 1 or not np.isfinite(pixel) or pixel <= 0:
            raise ValueError('Supply minComp in (0, 1] and a positive validation_tol_pixel.')
        if options.get('margin', 25) < 1:
            raise ValueError('Growth requires at least one pixel of reconstruction margin.')
        is_um = options.get('sparse_dty_unit', 'um') == 'um'
        f2scan = options.pop('f2scan', False)
        twin = options.pop('twin_recon', False)
        forward = options.get('forward_options') or {}
        hkls, hkls_sf = options.pop('_reflections', (None, None))
        updated = options.pop('_tomo_updated', None)
        cache = None
    logging.info('Fixed-reference tomography: method=%s niter=%d boundary_passes=%d occupancy_threshold=%g',
                 astra_method or method, niter, ncycles if grow else 1, occupancy_threshold)
    result = cuda_tomo_refinement.reconstruct_grainmap(
        dset_file, phase_str, DS, sparse_cuda_dict, y0, method=method, niter=niter,
        occupancy_threshold=occupancy_threshold, **options)
    start = timer()
    active = sample & result['sample_mask']
    grains = result['grains']
    del result
    support = np.full(labels.shape, np.nan, dtype=np.float32)
    for gid, grain in grains.items():
        if grain['status'] != 'ok':
            continue
        y1, y2, x1, x2 = grain['bbox']
        region = np.s_[0, y1:y2, x1:x2]
        own = (labels[region] == gid) & active[region]
        support[region][own] = grain['occupancy'][own]

    current = DS
    for cycle in range(ncycles if grow else 1):
        owners = current['labels']
        weak = (owners >= 0) & np.isfinite(support) & (support < occupancy_threshold)
        if protect_comp is not None:
            comp = current['completeness']
            protected = (owners >= 0) & (~np.isfinite(comp) | (comp >= protect_comp))
            logging.info('Tomography cycle %d: protected %d weak voxels.', cycle+1, np.count_nonzero(weak & protected))
            weak &= ~protected
        candidates = None
        if grow:
            candidates = _tomo_candidates(owners, grains, support, active, occupancy_threshold)
        winners = None
        if candidates is not None:
            if cache is None:
                pitch = np.broadcast_to(np.asarray(DS['voxel_size'], dtype=float), (3,))[-2:]
                if DS.get('voxel_size_unit', 'um') in ('um', b'um'):
                    pitch = pitch/1000.
                cache = _build_recon_cache(
                    dset_file, phase_str, None, pitch, forward.get('dsmax'), y0, is_um,
                    forward.get('SF_normalized'), twin, f2scan, sparse_cuda_dict=sparse_cuda_dict,
                    hkls=hkls, hkls_sf=hkls_sf,
                    mask_radius_mm=np.linalg.norm(np.ptp(np.argwhere(sample[0]), axis=0)*pitch)/2.)
            score = partial(_tomo_forward_scores, cache, sparse_cuda_dict, y0=y0, is_um=is_um,
                            tol_pixel=pixel, int_factor=forward.get('int_factor', 100.), f2scan=f2scan)
            required = min_comp
            if protect_comp is not None:
                # Apply the strict comparison before ranking competing grains.
                sites = candidates[0]
                old = comp.ravel()[sites].astype(np.float64)
                higher = np.nextafter(old, np.inf)
                required = np.where(protected.ravel()[sites], np.maximum(min_comp, higher), min_comp)
            winners = _validate_tomo_candidates(current, candidates, support, occupancy_threshold,
                                                required, cache, score)
        changed = weak.copy()
        proposed = 0 if candidates is None else len(np.unique(candidates[0]))
        added = moved = 0
        if winners is not None:
            dst = winners[0]
            changed[dst] = True
            if updated is not None:
                updated[dst] = True
            support[dst] = winners[2]
            moved = np.count_nonzero(owners[dst] >= 0)
            added = len(dst[0]) - moved
        logging.info('Tomography cycle %d: removed %d, added %d, reassigned %d, rejected %d candidate sites.',
                     cycle+1, np.count_nonzero(changed)-added-moved, added, moved, proposed-added-moved)
        if not changed.any():
            break
        out = _clear_tomo_voxels(current, changed)
        if winners is not None:
            _assign_tomo_voxels(out, current, winners, cache.B0)
        current = out
    if current is DS:
        current = _clear_tomo_voxels(DS, np.zeros_like(sample))
    logging.info('Tomography boundary updates: %.3f s', timer() - start)
    _log_tomo_grains(grains, labels, current['labels'])
    current['tomo_occupancy'] = support
    return current


def _prepare_indexing_sparse(sparse, tomo_options, is_um_by_default, verbose):
    """Retain measured translations for tomography but release per-pixel metadata."""
    keys = None
    if tomo_options is not None and 'dty_positions' in sparse:
        from ImageD11.forward_model import cuda_sparse_tomo
        nrot, dtys, _, counts, starts, _ = cuda_sparse_tomo._sparse_layout(sparse)
        scale = 1. if is_um_by_default else 1000.
        # Filtered pixels repeat dty in mm. Raw frames already use scan units.
        positions = cuda_sparse_tomo._frame_dty(sparse, nrot, dtys, starts, counts, scale)
        sparse = dict(sparse)
        sparse['dty_positions'] = positions
        keys = ['ds', 'gxyz', 'eta_deg', 'rot_angles']
    return cuda_sparse_pixel.sparse_cuda_dict_delete_keys(sparse, keys_to_delete=keys, verbose=verbose)


def _merge_settings(merge_flag):
    """Separate intermediate label merging from optional final shape refinement."""
    if not isinstance(merge_flag, dict):
        return merge_flag, None
    if set(merge_flag) - set(('intermediate', 'tomo_options')):
        raise ValueError('Expected intermediate and/or tomo_options in merge_flag.')
    options = merge_flag.get('tomo_options')
    if options is not None:
        if not isinstance(options, dict) or 'occupancy_threshold' not in options:
            raise ValueError('Set occupancy_threshold explicitly in tomo_options.')
        if not 0 < options['occupancy_threshold'] <= 1:
            raise ValueError('occupancy_threshold must be in (0, 1].')
    return merge_flag.get('intermediate', False), options


def _final_grainmap(DS, ucell, phase_id, voxel_size, min_misori, plot_flag, tomo_options,
                    dset_file, phase_str, sparse_cuda_dict, y0, is_um_by_default, dsmax,
                    SF_normalized, max_grid_dim, verbose, minComp=0.45, tol_pixel=0.5, f2scan=False,
                    twin_recon=False, hkls=None, hkls_sf=None, int_factor=100.):
    """Merge once after the last indexing pass and build both outputs from the same map."""
    if tomo_options is None:
        try:
            return convert_DS2tensor_map(DS, ucell, phase_id=phase_id, voxel_size=voxel_size,
                                         merge_flag=True, min_misori=min_misori, plot_flag=plot_flag)
        except Exception as e:
            print("Failed to merge labels for DS: {}, using unmerged labels instead !".format(e))
            return convert_DS2tensor_map(DS, ucell, phase_id=phase_id, voxel_size=voxel_size,
                                         merge_flag=False, min_misori=min_misori, plot_flag=plot_flag)

    options = dict(tomo_options)
    projection = dict(dsmax=dsmax, SF_normalized=SF_normalized, max_grid_dim=max_grid_dim)
    projection.update(options.pop('forward_options', {}) or {})
    options.setdefault('verbose', verbose)
    options.setdefault('sparse_dty_unit', 'um' if is_um_by_default else 'mm')
    if options.get('grow'):
        options.setdefault('minComp', minComp)
        options.setdefault('validation_tol_pixel', tol_pixel)
        options.setdefault('f2scan', f2scan)
        options.setdefault('twin_recon', twin_recon)
        projection.setdefault('int_factor', int_factor)
        if not set(tomo_options.get('forward_options') or {}).intersection(('dsmax', 'SF_normalized')):
            options['_reflections'] = (hkls, hkls_sf)
    DS = _merge_grain_labels(DS, ucell, True, 5, min_misori, strict=True)
    if options.get('grow'):
        # Remember even sites that return to the original grain in a later cycle.
        options['_tomo_updated'] = np.zeros(DS['labels'].shape, dtype=bool)
    DS = refine_grainmap_shape(dset_file, phase_str, DS, sparse_cuda_dict, y0,
                               forward_options=projection, **options)
    # Keep both established HDF5 layouts. Standalone callers retain the score map.
    DS.pop('tomo_occupancy', None)
    tensor_map, DS = _make_tensor_map(DS, ucell, phase_id, voxel_size, plot_flag)
    if options.get('grow'):
        # B0 initializes forward projection. It is not a measured zero strain.
        tensor_map.eps_sample[options['_tomo_updated']] = np.nan
    return tensor_map, DS


def fwd_recon(dset_file, phase_str, DS = None, sample_mask_file = None, phase_id = 0, voxel_size = None, dsmin = None, dsmax = None, y0 = 0, is_um_by_default = True,
              int_factor = 100.0, tol_pixel = 0.5, thres_comp_frac=0.2, SF_normalized=None, ds_tol = 0.005, thres_int = None, OR = None, dmins = None, minComp = 0.45,
              TrustComp = 0.95, chunk_size_for_recon = 512, intensity_drop_off = 0.99, Nr_to_select = 500, merge_flag = False, max_points_per_iter=200, min_misori = 3.0,
              OR_nr = 8, OR_gridsize = 0.002, max_grid_dim = 2e9, chunk_size = 50, sparse_cuda_dict = None, cuda_peakfile = 'sparse_cuda.h5', f2scan=False, prefiltered=False,
              twin_recon=False, plot_flag = False, niter_for_last_run = 2, verbose=0,
              regional_tile_size=regional_indexing.DEFAULT_REGIONAL_TILE_SIZE):
    """
    Iteratively generate a list of seeding points for indexing and reconstructing
    calls cuda code in cuda_forward_comp.py
    Main and final passes share tested seed coordinates for each orientation
    search within this invocation. A new reconstruction starts with empty history.
    DS checkpoints retain the last main batch and store all evaluated seeds in
    recon_para/seed_history in scoring order. Iterations are zero-based per stage,
    with main iterations numbered as in the numbered DS checkpoint filenames.
    As of March 23rd 2026, the speed is about 6.5 seconds per seed point, ~1.5 h to finish 1 grain map, to be further speed up
    
    Computing speed tested on March 28th, 2026s
    # For chunk_size_for_recon = 512
    # nr_voxel,     nr_hkl, nr_sparse_pixel, computing time with each thread for voxel, computing time with block for voxel
    # 367*367,      112,    0.58 billion,    2.3 s                                      1.2 s (A2050_DN_W340_nscope_full_slice)
    # 1188*1188,    78,     1.4 billion,     92 s                                             (FeAu_No1_190um_0p2um_z1)
    # 644*644,     146,     0.59 billion,    42 s                                       9.8 s (BCZT_p1_nscope_s3DXRD_z99)

    Args:
        dset_file (str): dataset file name
        phase_str (str): phase name
        DS (dict): dictionary grain map, contain 'U', 'B', 'labels', 'completeness', 'intensity'
        sample_mask_file (str): Sample mask filename excluding the analysis path, default looking for sample_mask.edf
        phase_id (int): 0, 1, 2, empty is -1
        voxel_size (float): voxel size for reconstruction, default is the same as ds.ystep [um]
        dsmin (float): minimum d-star [angstrom^-1]
        dsmax (float): maximum d-star [angstrom^-1]
        y0 (float): shift of center-of-rotation in microns
        is_um_by_default (bool): flag of defauly y0 unit
        int_factor (float): intensity pre-factor
        tol_pixel (float): tolerance for pixel position difference to be accepted as matched
        thres_comp_frac (float): fraction of completeness voxels to find the critical completeness value, 0.2 by default
        SF_normalized (numpy array): normalized structure factor for each hkl family
        ds_tol (float): ds tolerance to filter sparse pixels
        thres_int (float): intensity threshold
        OR (dict): orientation list
        dmins (list): list of dmin for generating seeding points, [50, 30, 20, 10, 5] by default
        minComp (float): minimum completeness value, 0.45 by default
        TrustComp (float): trust completeness below which the sample voxel can be considered not reconstructed yet, i.e. can be mask_to_recon for generating seeding points
        chunk_size_for_recon (int): chunk size of orientations calling cuda_forward_comp.ds_fwd_voxel, 1024 maximum
        intensity_drop_off (float): intensity drop-off value to control the indexing together with the completeness,
                                    default is 0.99 meaning this parameter does little role in indexing because two small value would result in missing reconstructing grains
        Nr_to_select (int): number of the top orientation to be selected as candidates, 500 by default
        merge_flag (bool or dict): Merge at intermediate passes if True. For final
            shape refinement use dict(tomo_options=dict(niter=30, occupancy_threshold=0.5,
            grow=True)). Omit grow for trimming only.
            Set intermediate=True in that dict to also merge at intermediate passes.
        max_points_per_iter (int): maximum number of seed points allowed for each iteration
        min_misori (float): minimum misorientation to identify different grains [deg]
        OR_nr (int): nr input for ori_local_sampling, 8 by default to give 730 orientations
        OR_gridsize (float): gridsize input for ori_local_sampling, 0.002 by default
        max_grid_dim (int): maximum grid dimension 0, e.g. Maximum grid dimensions: 2147483647, 65535, 65535 for 48 GB A40 GPU
        chunk_size (int): chunk size for reading sparse pixels file
        sparse_cuda_dict (dict): sparse cuda peaks dictionary containing rows, cols, intensities, nnzs, nnzs_sum, dty_indices, dtys, rots, nr_rot_per_dty
        cuda_peakfile (str): cuda peaks filename excluding the analysis path
        f2scan (bool): data collected by f2scan macro or not
        twin_recon (bool): consider the hkls_weight or not
        plot_flag (bool): flag to plot the DS grain map
        niter_for_last_run (int): number of iterations to try fwd_recon_last_run
        verbose (int): 0, 1 or 2, verbose level
        regional_tile_size (int or None): Adaptive tile width per slice in voxels,
            16 by default. Use None for the fixed search region.
    Returns:
        DS (dict): reconstructed grain map, contain 'U', 'B', 'labels', 'completeness', 'intensity', 'nuniq', 'ipf_x', 'ipf_y', 'ipf_z', 'phase_ids', 'UB', 'UBI', 'unitcell'
    """
    merge_flag, tomo_options = _merge_settings(merge_flag)
    regional_tile_size = regional_indexing._tile_size(regional_tile_size)
    ds = ImageD11.sinograms.dataset.load(dset_file)
    if verbose >= 2:
        logging.info('Loading par file:')
        logging.info(ds.parfile)
    pars = ImageD11.parameters.read_par_file(ds.parfile)
    p = pars_conversion.convert_ImageD11pars2p(pars)
    # load phases from parameter file
    ds.phases = ds.get_phases_from_disk()
    ucell = ds.phases.unitcells[phase_str]
    crystal_system = cuda_forward_calc.get_crystal_system_from_spacegroup(ucell.spacegroup)
    if voxel_size is None:
        voxel_size = ds.ystep     # [um/pixel]
    if verbose >= 2:
        logging.info("The voxel size of the reconstruction will be {} um".format(voxel_size))

    # load the mask
    if sample_mask_file is None:
        sample_mask_file = os.path.join(ds.analysispath, 'sample_mask.edf') # make sure it is an absolute path
    elif not os.path.isabs(sample_mask_file):
        sample_mask_file = os.path.join(ds.analysispath, sample_mask_file) # make sure it is an absolute path
    if verbose >= 0:
        logging.info("Loading sample mask from {}".format(sample_mask_file))
    # read sample mask and estimate the sample maximum radius
    mask = fabio.open(sample_mask_file).data
    mask = np.rot90(mask) # needs 90 deg rotation to match reconstructed map
    mask_ind = np.argwhere(mask)
    if is_um_by_default:
        Rmax = voxel_size/1000*np.sqrt(np.sum((np.max(mask_ind, axis=0) - np.min(mask_ind, axis=0))**2))/2 # sample radius [mm]
    else:
        Rmax = voxel_size*np.sqrt(np.sum((np.max(mask_ind, axis=0) - np.min(mask_ind, axis=0))**2))/2 # sample radius [mm]
    print('Sample mask dimension is {}'.format(mask.shape))

    # automatically to load the last *DS.h5
    if DS is None:
        max_prefix_nr = get_max_prefix_number_of_DS(directory = ds.analysispath, post_fix='DS_{}.h5'.format(phase_str))
        if max_prefix_nr is not None:
            print("Loading {} as input DS".format(os.path.join(ds.analysispath, str(max_prefix_nr) + 'DS_{}.h5'.format(phase_str))))
            DS = io.read_h5_file(os.path.join(ds.analysispath, str(max_prefix_nr) + 'DS_{}.h5'.format(phase_str)))
            istart_to_save = max_prefix_nr + 1
            print("I will count the current iteration as {}".format(istart_to_save))
        else:
            istart_to_save = 0
    else:
        print("Note: I did not check any existing *DS.h5 for autoloading because I will use the input DS to start")
        istart_to_save = 0    
    if DS is not None:
        # also update voxel_lis columns corresponding to completeness and int_corr
        assert 'completeness' in DS.keys(), "DS keys must contain completeness"
        assert 'intensity' in DS.keys(), "DS keys must contain intensity"
    if dmins is None:
        if istart_to_save == 0:
            dmins = [50, 30, 20, 10, 5] # 5 steps of dmin by default
        else:
            dmins = [10, 5]             # just continue with generation of finer seeding points
    print("I will reconstruct by generating seeding points with dmins: {}".format(dmins))

    # estimate ds_max
    ttheta = np.arctan(np.sqrt((p['detysize']/2*p['pixelysize'])**2 + (p['detzsize']/2*p['pixelzsize'])**2) / p['Lsam2det']) # maximum two-theta [rad]    
    if dsmax is None:
        dsmax = 2*np.sin(ttheta/2)/p['wavelength']
    if verbose >= 2:
        logging.info("Got crystal_system of {} for {}".format(crystal_system, phase_str))
        logging.info("Estimated maximum two-theta = {} deg, I will use dsmax = {} A^-1".format(np.degrees(ttheta), dsmax))
        logging.info('Loading hkl from {} unitcell'.format(phase_str))

    # read sparse file and convert to cuda-compatible peaks
    if sparse_cuda_dict is None:
        # sparse_cuda_dict = cuda_sparse_pixel.auto_load_sparse_cuda(ds, cuda_peakfile=cuda_peakfile, chunk_size=chunk_size, verbose=verbose)
        sparse_cuda_dict = cuda_sparse_pixel.auto_load_and_filter_sparse_cuda(dset_file, phase_str, dsmin=dsmin, dsmax=dsmax, ds_tol=ds_tol, y0=y0, is_um_by_default=is_um_by_default,
                                                                              thres_int=thres_int, cuda_peakfile=cuda_peakfile, chunk_size=chunk_size, f2scan=f2scan, prefiltered=prefiltered, verbose=verbose)
    sparse_cuda_dict = _prepare_indexing_sparse(sparse_cuda_dict, tomo_options, is_um_by_default, verbose)
    if verbose >= 2:
        size_bytes = io.deep_getsizeof(sparse_cuda_dict)
        logging.info("sparse_cuda_dict has a size of {} GB".format(size_bytes/(1024**3)))
    
    # get hkls and hkls_sf
    if SF_normalized is None:
        try:
            cf = ds.get_cf_2d()
            ds.update_colfile_pars(cf)
            cf_strong = select_ring_peaks_by_intensity(cf, frac=0.99, dsmax=dsmax, dstol=0.005, ucell=ucell, doplot=None)
            hkls, hkls_sf = cuda_forward_comp.get_SF_normalized_from_cf(cf_strong, ucell, dsmax = dsmax)
        except Exception as e:
            logging.error("Failed to compute hkls_sf: {}".format(e))
            logging.info("I am going to roughly estimate the structure factor")
            _, hkls = forward_model.get_hkls(ucell, dsmax = dsmax, verbose = verbose)
            hkls_sf = np.array(hkls.shape[0], dtype='float')
            for i,hkl in enumerate(hkls):
                hkls_sf[i] = 1 / (hkl[0]**2 + hkl[1]**2 + hkl[2]**2)
            hkls_sf = hkls_sf/max(hkls_sf)*100
    else:
        ucell.makerings(dsmax+0.1)
        hkls, hkls_sf = cuda_forward_comp.get_SF_normalized_from_cf(None, ucell=ucell, dsmax=dsmax, SF_normalized=SF_normalized, verbose=verbose)
        
    # generate global OR
    if OR is None:
        OR = ori_discretize_mtex(ucell.spacegroup, plot_flag=False, verbose=verbose)
    if verbose >= 0:
        logging.info("Number of global discretized orientations is {} for space group no. {}, crystal system of {}".format(OR['len'], ucell.spacegroup, crystal_system))

    # Loaded once; per-seed calls reuse these values.
    _cache = _build_recon_cache(
        dset_file, phase_str, sample_mask_file, voxel_size, dsmax, y0,
        is_um_by_default, SF_normalized, twin_recon, f2scan,
        ds=ds, sparse_cuda_dict=sparse_cuda_dict, ds_tol=ds_tol,
        chunk_size=chunk_size, cuda_peakfile=cuda_peakfile,
        prefiltered=prefiltered, verbose=verbose,
        hkls=hkls, hkls_sf=hkls_sf)

    # iterative reconstruction by decreasing the dmin to generate seeding points
    run_times = []
    seed_history = _SeedHistory()
    for i, dmin in enumerate(dmins):
        start = time.perf_counter()
        logging.info("***************************************** iter {} with dmin = {} pixels ******************************************".format(i+istart_to_save, dmin))
        if dmin < 3:
            logging.warning("dmin = {} may be too small !!!".format(dmin))
        # generate sample positions xyz [mm]
        if DS is None:
            proposed = generate_seeding_points(mask, dmin, plot_flag=plot_flag, verbose=verbose)
        else:
            # mask_to_recon = DS['completeness'] < TrustComp
            mask_to_recon = create_completeness_mask(DS['completeness'], threshold=TrustComp, dmin=np.max([dmin/4, 3])) # also exclude voxels close to (at least >= 3 pixels) high completeness voxels
            proposed = generate_seeding_points(mask_to_recon, dmin, plot_flag=plot_flag, verbose=verbose)
        pending = _unique_final_seeds(proposed, seed_history.tested)
        logging.info('Main seeds (dmin=%s): %d proposed, %d new, %d repeated.',
                     dmin, len(proposed), len(pending), len(proposed)-len(pending))
        if not len(pending):
            continue
        pxy = pending
        if DS is not None and plot_flag:
            f, a = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(12,6))
            a[0].imshow(DS['completeness'][0,:,:], origin = 'lower')
            a[0].scatter(pxy[:, 1], pxy[:, 0], c='red', s=30, alpha=0.8, label= '{} points'.format(len(pxy)))
            a[0].set_title('(a) Completeness')
            a[1].imshow(DS['intensity'][0,:,:], origin = 'lower')
            a[1].set_title('(b) Intensity')
        if len(mask.shape) == 2:
            sxyz = convert_pxy2sxy(pxy, pixelsize=(voxel_size, voxel_size), dim=(mask.shape[0], mask.shape[1]), is_um_by_default=is_um_by_default)
        elif len(mask.shape) == 3:
            sxyz = convert_pxy2sxy(pxy, pixelsize=(voxel_size, voxel_size), dim=(mask.shape[1], mask.shape[2]), is_um_by_default=is_um_by_default)
        else:
            raise ValueError("Mask must be 2D or 3D, got a shape of {}".format(mask.shape))
        sxyz = np.atleast_2d(sxyz)/1000.0
        if sxyz.shape[0] > max_points_per_iter:
            print("I will randomly select {} seed points from {} original points to save computing time".format(max_points_per_iter, sxyz.shape[0]))
            idx = np.random.choice(sxyz.shape[0], max_points_per_iter, replace=False)
            sxyz = sxyz[idx, :]
            pxy = pxy[idx, :]
        for (j, pos0) in enumerate(sxyz):
            # first computation of the completeness for the seeding point
            start_j = time.perf_counter()
            indices = [0] + pxy[j, :].astype(int).tolist()
            logging.info("Iteractive reconstruction {}: testing position no. {} / {}, pos0 = {} mm, indices = {} ......".format(i+istart_to_save, j, sxyz.shape[0], pos0, indices))
            fwd_comp, U_list, B_list, pos_list = fwd_comp_for_one_position(dset_file, phase_str, sample_mask_file = sample_mask_file, dsmax = dsmax, OR = OR, pos0 = pos0,
                                                                           hkls_sf = hkls_sf, y0=y0, is_um_by_default=is_um_by_default,
                                                                           int_factor=int_factor, tol_pixel=tol_pixel, max_grid_dim = max_grid_dim, chunk_size=chunk_size,
                                                                           sparse_cuda_dict=sparse_cuda_dict, cuda_peakfile=cuda_peakfile, plot_flag=plot_flag, f2scan=f2scan, twin_recon=twin_recon, verbose=verbose,
                                                                           _cache=_cache)
            if verbose >= 2 and plot_flag:
                plt.figure()
                plt.hist(fwd_comp[:,2])
                plt.xlabel('Completeness')
                plt.ylabel('Counts')
                plt.yscale('log')
                plt.show()

            # loccal sampling for the top candidates: 730 orientations for each one
            OR_all = ori_local_sampling_for_U_list(U_list, nr=OR_nr, gridsize=OR_gridsize, chunk_size=Nr_to_select)

            # second computation of the completeness for the seeding point
            fwd_comp, U_list, B_list, pos_list = fwd_comp_for_one_position(dset_file, phase_str, sample_mask_file = sample_mask_file, dsmax = dsmax, OR = OR_all, pos0 = pos0,
                                                                           hkls_sf = hkls_sf, y0=y0, is_um_by_default=is_um_by_default,
                                                                           int_factor=int_factor, tol_pixel=tol_pixel, max_grid_dim = max_grid_dim, chunk_size=chunk_size,
                                                                           sparse_cuda_dict=sparse_cuda_dict, cuda_peakfile=cuda_peakfile, plot_flag=plot_flag, f2scan=f2scan, twin_recon=twin_recon, verbose=verbose,
                                                                           _cache=_cache)
            if verbose >= 2 and plot_flag:
                plt.figure()
                plt.hist(fwd_comp[:,2])
                plt.xlabel('Completeness')
                plt.ylabel('Counts')
                plt.yscale('log')
                plt.show()

            # find the orientation candidates yielding completeness value above minComp
            ind = np.where(fwd_comp[:,2]>minComp)[0]
            if len(ind) > 0:
                U_candidates = U_list[ind,:,:]
                logging.info("Found {} orientation candidates with completeness > {}. The maximum is {:.4f}, further sampling to compute their completeness values".format(U_candidates.shape[0], minComp, fwd_comp[0,2]))
            else:
                # logging.info("The maximum completeness is {}, which is smaller than {}; Skipping ......".format(fwd_comp[0,2], minComp))
                # logging.info("The maximum completeness is {}, which is smaller than {}; Trying the top 5 candidates anyway ......".format(fwd_comp[0,2], minComp))
                logging.info("The maximum completeness is {}, which is smaller than {}; Trying double Nr_to_select ......".format(fwd_comp[0,2], minComp))
                U_candidates0 = U_list[0:5,:,:]
                fwd_comp0 = fwd_comp[0,2]
                OR_all = ori_local_sampling_for_U_list(U_list, nr=OR_nr, gridsize=OR_gridsize, chunk_size=Nr_to_select*2)
                # try one more time with a different sampling
                fwd_comp, U_list, B_list, pos_list = fwd_comp_for_one_position(dset_file, phase_str, sample_mask_file = sample_mask_file, dsmax = dsmax, OR = OR_all, pos0 = pos0,
                                                                               hkls_sf = hkls_sf, y0=y0, is_um_by_default=is_um_by_default,
                                                                               int_factor=int_factor, tol_pixel=tol_pixel, max_grid_dim = max_grid_dim, chunk_size=chunk_size,
                                                                               sparse_cuda_dict=sparse_cuda_dict, cuda_peakfile=cuda_peakfile, plot_flag=plot_flag, f2scan=f2scan, twin_recon=twin_recon, verbose=verbose,
                                                                               _cache=_cache)
                ind = np.where(fwd_comp[:,2]>minComp)[0]
                if len(ind) > 0:
                    U_candidates = U_list[ind,:,:]
                    logging.info("Found {} orientation candidates with completeness > {}. The maximum is {:.4f}, further sampling to compute their completeness values".format(U_candidates.shape[0], minComp, fwd_comp[0,2]))
                else:
                    logging.info("The maximum completeness is {}, which is still smaller than {}; Trying the top 5 candidates anyway ......".format(fwd_comp[0,2], minComp))
                    if fwd_comp[0,2] >= fwd_comp0:
                        U_candidates = U_list[0:5,:,:]
                    else:
                        U_candidates = U_candidates0

            OR_nr_fine = max([OR_nr-4, 6])
            OR_gridsize_fine = min([OR_gridsize, 0.001])
            OR_all_candidates = ori_local_sampling_for_U_list(U_candidates, nr=OR_nr_fine, gridsize=OR_gridsize_fine, chunk_size=Nr_to_select)
            if verbose >= 2:
                # for debuggging
                # third computation of the completeness for the seeding point
                fwd_comp, U_list, B_list, pos_list = fwd_comp_for_one_position(dset_file, phase_str, sample_mask_file = sample_mask_file, dsmax = dsmax, OR = OR_all_candidates,
                                                                               pos0 = pos0, is_um_by_default = is_um_by_default, hkls_sf = hkls_sf,
                                                                               y0=y0, int_factor=int_factor, tol_pixel=tol_pixel, max_grid_dim = max_grid_dim, chunk_size=chunk_size,
                                                                               sparse_cuda_dict=sparse_cuda_dict, cuda_peakfile=cuda_peakfile, plot_flag=plot_flag, f2scan=f2scan, twin_recon=twin_recon, verbose=verbose,
                                                                               _cache=_cache)
                if plot_flag:
                    plt.figure()
                    plt.hist(fwd_comp[:,2])
                    plt.xlabel('Completeness')
                    plt.ylabel('Counts')
                    plt.yscale('log')
                    plt.show()

            nr_Us = OR_all_candidates['len']
            if chunk_size_for_recon > 700:
                max_iter = max(1, min(nr_Us // chunk_size_for_recon, 2)) # limit the maximum iteration
            else:
                max_iter = max(1, min(nr_Us // chunk_size_for_recon, 3)) # limit the maximum iteration
            if verbose >= 0:
                logging.info("Got {} sampled orientations, but I will limit the optimization to {} times {} = {} orientation candidates.".format(nr_Us, max_iter, chunk_size_for_recon, max_iter*chunk_size_for_recon))
            orientation_batches = [
                OR_all_candidates['U'][k*chunk_size_for_recon:min((k + 1)*chunk_size_for_recon, nr_Us)]
                for k in range(max_iter)]
            score = partial(cuda_forward_comp.ds_fwd_voxel, dset_file, phase_str, dsmax=dsmax,
                            tol_pixel=tol_pixel, sparse_cuda_dict=sparse_cuda_dict, hkls_sf=hkls_sf, y0=y0,
                            is_um_by_default=is_um_by_default, sample_mask_file=sample_mask_file,
                            intensity_drop_off=intensity_drop_off, f2scan=f2scan, twin_recon=twin_recon, verbose=verbose, _cache=_cache)
            seed_yx = (int(pxy[j, 0]), int(pxy[j, 1]))
            DS = _score_regional_batches(DS, mask, seed_yx, sparse_cuda_dict['rows'].shape[0],
                                         orientation_batches, score, regional_tile_size, minComp, verbose)
            seed_history.record(pxy[j], pos0, 'main', i+istart_to_save)
            end_j = time.perf_counter()
            if verbose >= 0:
                ind_mask = np.where(DS['mask'])
                nr_total = np.count_nonzero(DS['mask'])
                if nr_total > 0:
                    comp_loss = 1.0 - np.nansum(DS['completeness'][ind_mask], dtype=np.float64)/nr_total
                    int_corr_mean = np.nansum(DS['intensity'][ind_mask], dtype=np.float64)/nr_total
                    logging.info("*********************************** comp_loss = {} *********************************************".format(comp_loss))
                    logging.info("*********************************** int_corr_mean = {} *********************************************".format(int_corr_mean))
                logging.info("*********************************** execution time = {:.2f} s *********************************************".format(end_j - start_j))
            
            # save temporary output
            if (j % 50 == 0 and j > 0) or j == sxyz.shape[0]-1:
                try:
                    outname = os.path.join(ds.analysispath, 'DS_temp_{}.h5'.format(phase_str))
                    io.delete_file_if_exists(outname)
                    with h5py.File(outname, 'w') as hout:
                        for key, value in DS.items():
                            if not isinstance(value, dict):
                                hout.create_dataset(key, data = value)
                        if 'pxy' in locals():
                            hout.create_dataset('recon_para/pxy_pixel', data = pxy)
                        if 'sxyz' in locals():
                            hout.create_dataset('recon_para/sxyz_mm', data = sxyz)
                        seed_history.save(hout)
                        hout.create_dataset('recon_para/minComp', data = minComp)
                        hout.create_dataset('recon_para/TrustComp', data = TrustComp)
                        hout.create_dataset('recon_para/y0', data = y0)
                        hout.create_dataset('recon_para/phase_str', data=phase_str.encode('utf-8'))
                        hout.create_dataset('recon_para/dsmax', data = dsmax)
                    print('Done with saving DS to a temporary file: {}'.format(outname))
                except Exception as e:
                    print("Failed to save temporary result: {}".format(e))

        try:
            _, DS = convert_DS2tensor_map(DS, ucell, phase_id=phase_id, voxel_size = voxel_size, merge_flag=merge_flag, min_misori=min_misori, plot_flag=plot_flag)            
        except Exception as e:
            print("Failed to save temporary result: {}".format(e))
            
        end = time.perf_counter()
        run_times.append(end-start)
        logging.info("Total execution time: {:.4f} seconds for iteration no. {}".format(end - start, i))

        # write DS to an h5 file with filename defined as 0DS.h5, 1DS.h5, 2DS.h5, ...'
        outname = os.path.join(ds.analysispath, str(i+istart_to_save) + 'DS_{}.h5'.format(phase_str))
        try:
            with h5py.File(outname, 'w') as hout:
                for key, value in DS.items():
                    if not isinstance(value, dict):
                        hout.create_dataset(key, data = value)
                hout.create_dataset('recon_para/run_time_in_seconds', data = end-start)
                if 'pxy' in locals():
                    hout.create_dataset('recon_para/pxy_pixel', data = pxy)
                if 'sxyz' in locals():
                    hout.create_dataset('recon_para/sxyz_mm', data = sxyz)
                seed_history.save(hout)
                hout.create_dataset('recon_para/minComp', data = minComp)
                hout.create_dataset('recon_para/TrustComp', data = TrustComp)
                hout.create_dataset('recon_para/y0', data = y0)
                hout.create_dataset('recon_para/phase_str', data=phase_str.encode('utf-8'))
                hout.create_dataset('recon_para/dsmax', data = dsmax)
            print('Done with saving DS to {}'.format(outname))
        except Exception as e:
            print("Failed to save DS to {}: {}".format(outname, e))

    # try the last run by putting seeding points in the region constituting of thres_comp_frac of total voxels
    try:
        logging.info("**********************************************************************")
        logging.info("**********************************************************************")
        logging.info("I am asked to run {} times with fwd_recon_last_run".format(niter_for_last_run))
        for i in range(niter_for_last_run):
            seed_history.final_iteration = i
            start = time.perf_counter()
            DS = fwd_recon_last_run(dset_file, phase_str, DS=DS, pxy=seed_history, thres_comp_frac = thres_comp_frac, sample_mask_file = sample_mask_file, phase_id = phase_id, voxel_size = voxel_size, dsmin = dsmin,
                                dsmax = dsmax, hkls_sf=hkls_sf, y0 = y0, is_um_by_default = is_um_by_default, int_factor = int_factor, tol_pixel = tol_pixel, OR = OR, dmin = dmin, minComp = minComp, TrustComp = TrustComp,
                                chunk_size_for_recon = chunk_size_for_recon, intensity_drop_off = intensity_drop_off, Nr_to_select = Nr_to_select, merge_flag = merge_flag, min_misori = min_misori,
                                OR_nr = OR_nr, OR_gridsize = OR_gridsize, max_grid_dim = max_grid_dim, chunk_size = chunk_size, sparse_cuda_dict = sparse_cuda_dict, cuda_peakfile = cuda_peakfile,
                                max_points_per_iter = max_points_per_iter, f2scan = f2scan, twin_recon = twin_recon, plot_flag = plot_flag, verbose=verbose, regional_tile_size=regional_tile_size)
            end = time.perf_counter()
            try:
                outname = os.path.join(ds.analysispath, 'DS_temp_{}.h5'.format(phase_str))
                io.delete_file_if_exists(outname)
                with h5py.File(outname, 'w') as hout:
                    for key, value in DS.items():
                        if not isinstance(value, dict):
                            hout.create_dataset(key, data = value)
                    if 'pxy' in locals():
                        hout.create_dataset('recon_para/pxy_pixel', data = pxy)
                    if 'sxyz' in locals():
                        hout.create_dataset('recon_para/sxyz_mm', data = sxyz)
                    seed_history.save(hout)
                    hout.create_dataset('recon_para/minComp', data = minComp)
                    hout.create_dataset('recon_para/TrustComp', data = TrustComp)
                    hout.create_dataset('recon_para/run_time_in_seconds', data = end-start)
                    hout.create_dataset('recon_para/y0', data = y0)
                    hout.create_dataset('recon_para/phase_str', data=phase_str.encode('utf-8'))
                    hout.create_dataset('recon_para/dsmax', data = dsmax)
                print('Done with saving DS to a temporary file: {}'.format(outname))
            except Exception as e:
                print("Failed to save temporary result: {}".format(e))
    except Exception as e:
        print("Failed to try the last run: {}".format(e))
    
    # save the final output
    try:
        tensor_map, DS = _final_grainmap(DS, ucell, phase_id, voxel_size, min_misori, plot_flag, tomo_options,
                                          dset_file, phase_str, sparse_cuda_dict, y0, is_um_by_default,
                                          dsmax, SF_normalized, max_grid_dim, verbose, minComp, tol_pixel,
                                          f2scan, twin_recon, hkls, hkls_sf, int_factor)
        
        h5name_tensor_map = os.path.join(ds.analysispath, ds.dsname + '_fwd_tmap_' + phase_str + '.h5')
        h5name_DS = os.path.join(ds.analysispath, ds.dsname + '_fwd_DS.h5')
        
        # save tensor_map
        io.delete_file_if_exists(h5name_tensor_map)
        tensor_map.to_h5(h5name_tensor_map)
        print("...now saved")
        
        # save DS
        io.delete_file_if_exists(h5name_DS)
        with h5py.File(h5name_DS, 'w') as hout:
            for key, value in DS.items():
                if not isinstance(value, dict):
                    hout.create_dataset(key, data = value)
            hout.create_dataset('recon_para/run_time_in_seconds', data = np.sum(run_times))
            if 'pxy' in locals():
                hout.create_dataset('recon_para/pxy_pixel', data = pxy)
            if 'sxyz' in locals():
                hout.create_dataset('recon_para/sxyz_mm', data = sxyz)
            seed_history.save(hout)
            hout.create_dataset('recon_para/minComp', data = minComp)
            hout.create_dataset('recon_para/TrustComp', data = TrustComp)
            hout.create_dataset('recon_para/y0', data = y0)
            hout.create_dataset('recon_para/phase_str', data=phase_str.encode('utf-8'))
        print("...now saved")
    except Exception as e:
        if tomo_options is not None:
            raise
        print("Failed to convert and save: {}".format(e))
    return DS


class _SeedHistory(object):
    """Keep tested coordinates and ordered results for one fixed orientation search."""

    def __init__(self):
        self.tested = set()
        self.records = []
        self.final_iteration = 0

    def record(self, pixel, position, stage, iteration):
        """Record a completed seed in (row, column) pixels and sample (x, y, z) mm."""
        point = tuple(pixel)
        self.tested.add(point)
        self.records.append((point, tuple(position), stage, iteration))

    def save(self, hout):
        """Write one row per evaluated seed, including correctly shaped empty arrays."""
        rows = np.asarray(self.records, dtype=[('pxy_pixel', np.int64, (2,)), ('sxyz_mm', np.float64, (3,)),
                                               ('stage', 'S5'), ('iteration', np.int64)])
        group = hout.create_group('recon_para/seed_history')
        for name in rows.dtype.names:
            group.create_dataset(name, data=rows[name])


def _tested_seed_positions(history, OR, OR_nr, OR_gridsize, Nr_to_select, minComp, chunk_size_for_recon):
    """Identify equivalent searches for external callers sharing a dict across pools."""
    # CUDA scores float32 matrices. Ignore ordering, duplicate rows and signed zero.
    rows = np.unique(np.asarray(OR['U'], dtype=np.float32).reshape(-1, 9), axis=0)
    rows[rows == 0] = 0.
    pool = hashlib.sha256(np.ascontiguousarray(rows)).digest()
    key = (pool, OR_nr, OR_gridsize, Nr_to_select, minComp, chunk_size_for_recon)
    return history.setdefault(key, set())


def _unique_final_seeds(pxy, tested):
    """Keep untested (row, column) seeds in priority order, without marking them tested."""
    pxy = np.asarray(pxy).reshape(-1, 2)
    seen = set(tested)
    keep = []
    for i, point in enumerate(pxy):
        key = tuple(point)
        if key not in seen:
            keep.append(i)
            seen.add(key)
    return pxy[keep]


def fwd_recon_last_run(dset_file, phase_str, DS, thres_comp_frac = 0.2, sample_mask_file = None, phase_id = 0, voxel_size = None, dsmin = None, dsmax = None, y0 = 0, pxy=None,
                       is_um_by_default = True, int_factor = 100.0, tol_pixel = 0.5, hkls_sf = None, ds_tol = 0.005, OR = None, dmin = 3, minComp = 0.45, TrustComp = 0.95, chunk_size_for_recon = 512, intensity_drop_off = 0.99,
                       Nr_to_select = 500, merge_flag = False, max_points_per_iter = 200, min_misori = 3.0, OR_nr = 8, OR_gridsize = 0.002, max_grid_dim = 2e9, chunk_size = 50, sparse_cuda_dict = None,
                       cuda_peakfile = 'sparse_cuda.h5', f2scan=False, prefiltered=False, twin_recon = False, plot_flag = False, verbose=0,
                       regional_tile_size=regional_indexing.DEFAULT_REGIONAL_TILE_SIZE):
    """
    final run by generating points within voxels with completeness values below thres_comp_frac (0.2 by default) of voxels
    serves as the last try for fwd_recon and fwd_recon_G
    Args:
        regional_tile_size (int or None): Adaptive tile width in voxels, as in fwd_recon.
        dset_file (str): dataset file name
        phase_str (str): phase name
        DS (dict): dictionary grain map, contain 'U', 'B', 'labels', 'completeness', 'intensity'
        sample_mask_file (str): Sample mask filename excluding the analysis path, default looking for sample_mask.edf
        phase_id (int): 0, 1, 2, empty is -1
        voxel_size (float): voxel size for reconstruction, default is the same as ds.ystep [um]
        dsmin (float): minimum d-star [angstrom^-1]
        dsmax (float): maximum d-star [angstrom^-1]
        y0 (float): shift of center-of-rotation in microns
        pxy: Explicit (row, column) seeds, or None for automatic selection.
            Pass a run-local dict for automatic passes with different orientation
            pools, or a set of tested (row, column) pairs for one fixed search.
            Built-in workflows pass _SeedHistory for a fixed pool with ordered logging.
            Only evaluated seeds are recorded. Keep geometry and data fixed.
        is_um_by_default (bool): flag of y0 default unit
        int_factor (float): intensity pre-factor
        tol_pixel (float): tolerance for pixel position difference to be accepted as matched
        hkls_sf (numpy array): normalized structure factor for each hkl reflection
        ds_tol (float): ds tolerance to filter sparse pixels
        OR (dict): orientation list
        dmin (float): dmin for generating seeding points, 3 by default
        minComp (float): minimum completeness value, 0.45 by default
        TrustComp (float): trust completeness below which the sample voxel can be considered not reconstructed yet, i.e. can be mask_to_recon for generating seeding points
        chunk_size_for_recon (int): chunk size of orientations calling cuda_forward_comp.ds_fwd_voxel, 1024 maximum
        intensity_drop_off (float): intensity drop-off value to control the indexing together with the completeness,
                                    default is 0.99 meaning this parameter does little role in indexing because two small value would result in missing reconstructing grains
        Nr_to_select (int): number of the top orientation to be selected as candidates, 500 by default
        merge_flag (bool): flag for merging voxels with similar orientation to update grain labels
        max_points_per_iter (int): maximum number of seed points allowed for each iteration
        min_misori (float): minimum misorientation to identify different grains [deg]
        OR_nr (int): nr input for ori_local_sampling, 8 by default to give 730 orientations
        OR_gridsize (float): gridsize input for ori_local_sampling, 0.001 by default
        max_grid_dim (int): maximum grid dimension 0, e.g. Maximum grid dimensions: 2147483647, 65535, 65535 for 48 GB A40 GPU
        chunk_size (int): chunk size for reading sparse pixels file
        sparse_cuda_dict (dict): sparse cuda peaks dictionary containing rows, cols, intensities, nnzs, nnzs_sum, dty_indices, dtys, rots, nr_rot_per_dty
        cuda_peakfile (str): cuda peaks filename excluding the analysis path
        f2scan (bool): data collected by f2scan macro or not
        twin_recon (bool): consider the hkls_weight or not
        plot_flag (bool): flag to plot the DS grain map
        verbose (int): 0, 1 or 2, verbose level
    Returns:
        DS (dict): reconstructed grain map, contain 'U', 'B', 'labels', 'completeness', 'intensity', 'nuniq', 'ipf_x', 'ipf_y', 'ipf_z', 'phase_ids', 'UB', 'UBI', 'unitcell'
    """  
    regional_tile_size = regional_indexing._tile_size(regional_tile_size)
    ds = ImageD11.sinograms.dataset.load(dset_file)
    if verbose >= 2:
        logging.info('Loading par file:')
        logging.info(ds.parfile)
    pars = ImageD11.parameters.read_par_file(ds.parfile)
    p = pars_conversion.convert_ImageD11pars2p(pars)
    # load phases from parameter file
    ds.phases = ds.get_phases_from_disk()
    ucell = ds.phases.unitcells[phase_str]
    crystal_system = cuda_forward_calc.get_crystal_system_from_spacegroup(ucell.spacegroup)
    if voxel_size is None:
        voxel_size = ds.ystep     # [um/pixel]
    if verbose >= 2:
        logging.info("The voxel size of the reconstruction will be {} um".format(voxel_size))

    # load the mask
    if sample_mask_file is None:
        sample_mask_file = os.path.join(ds.analysispath, 'sample_mask.edf') # make sure it is an absolute path
    elif not os.path.isabs(sample_mask_file):
        sample_mask_file = os.path.join(ds.analysispath, sample_mask_file) # make sure it is an absolute path
    if verbose >= 0:
        logging.info("Loading sample mask from {}".format(sample_mask_file))
    # read sample mask and estimate the sample maximum radius
    mask = fabio.open(sample_mask_file).data
    mask = np.rot90(mask) # needs 90 deg rotation to match reconstructed map
    mask_ind = np.argwhere(mask)
    if is_um_by_default:
        Rmax = voxel_size/1000*np.sqrt(np.sum((np.max(mask_ind, axis=0) - np.min(mask_ind, axis=0))**2))/2 # sample radius [mm]
    else:
        Rmax = voxel_size*np.sqrt(np.sum((np.max(mask_ind, axis=0) - np.min(mask_ind, axis=0))**2))/2 # sample radius [mm]

    # estimate ds_max
    ttheta = np.arctan(np.sqrt((p['detysize']/2*p['pixelysize'])**2 + (p['detzsize']/2*p['pixelzsize'])**2) / p['Lsam2det']) # maximum two-theta [rad]    
    if dsmax is None:
        dsmax = 2*np.sin(ttheta/2)/p['wavelength']
    if verbose >= 2:
        logging.info("Got crystal_system of {} for {}".format(crystal_system, phase_str))
        logging.info("Estimated maximum two-theta = {} deg, I will use dsmax = {} A^-1".format(np.degrees(ttheta), dsmax))
        logging.info('Loading hkl from {} unitcell'.format(phase_str))

    # read sparse file and convert to cuda-compatible peaks
    if sparse_cuda_dict is None:
        # sparse_cuda_dict = cuda_sparse_pixel.auto_load_sparse_cuda(ds, cuda_peakfile=cuda_peakfile, chunk_size=chunk_size, verbose=verbose)
        sparse_cuda_dict = cuda_sparse_pixel.auto_load_and_filter_sparse_cuda(dset_file, phase_str, dsmin=dsmin, dsmax=dsmax, ds_tol=ds_tol, y0=y0,
                                                     is_um_by_default=is_um_by_default, cuda_peakfile=cuda_peakfile, chunk_size=chunk_size,
                                                     f2scan=f2scan, prefiltered=prefiltered, verbose=verbose)

    if hkls_sf is None:
        try:
            cf = ds.get_cf_2d()
            ds.update_colfile_pars(cf)
            cf_strong = select_ring_peaks_by_intensity(cf, frac=0.99, dsmax=dsmax, dstol=0.005, ucell=ucell, doplot=None)
            hkls, hkls_sf = cuda_forward_comp.get_SF_normalized_from_cf(cf_strong, ucell, dsmax = dsmax)
        except Exception as e:
            logging.error("Failed to compute hkls_sf: {}".format(e))
            logging.info("I am going to roughly estimate the structure factor")
            _, hkls = forward_model.get_hkls(ucell, dsmax = dsmax, verbose = verbose)
            hkls_sf = np.array(hkls.shape[0], dtype='float')
            for i,hkl in enumerate(hkls):
                hkls_sf[i] = 1 / (hkl[0]**2 + hkl[1]**2 + hkl[2]**2)
            hkls_sf = hkls_sf/max(hkls_sf)*100
    else:
        _, hkls = forward_model.get_hkls(ucell, dsmax=dsmax, verbose=verbose)
        
    # generate global OR
    if OR is None:
        OR = ori_discretize_mtex(ucell.spacegroup, plot_flag=False, verbose=verbose)
        
    history = pxy if isinstance(pxy, _SeedHistory) else None
    if history is not None:
        pxy = history.tested
    if isinstance(pxy, dict):
        tested_seeds = _tested_seed_positions(pxy, OR, OR_nr, OR_gridsize, Nr_to_select,
                                              minComp, chunk_size_for_recon)
    else:
        tested_seeds = pxy if isinstance(pxy, set) else set()
    if pxy is None or isinstance(pxy, (set, dict)):
        comp = DS['completeness'][DS['completeness'] > 0]
        if not comp.size:
            logging.warning('No positive completeness values for automatic final seeding.')
            return DS
        thres_comp = np.quantile(comp, thres_comp_frac)
        logging.info('Final completeness quantile %g: %g', thres_comp_frac, thres_comp)
        mask_to_recon = create_completeness_mask(DS['completeness'], threshold=thres_comp, dmin=1)
        # generate seeding points biased toward the center using distance transform + FPS
        pxy1 = generate_seeding_points(mask_to_recon, dmin=dmin, plot_flag=plot_flag, verbose=verbose)
        print("Generate {} seeding points with distance transform method".format(pxy1.shape[0]))
        # generate the seeding points with local minima
        pxy2 = generate_local_minimum(DS['completeness'], footprint_size=(10, 10), plot_flag=plot_flag)
        print("Generate {} seeding points with local minima method".format(pxy2.shape[0]))
        # combine both
        pxy = np.concatenate([pxy2, pxy1], axis=0)
    nr_requested = np.asarray(pxy).size//2
    pxy = _unique_final_seeds(pxy, tested_seeds)
    logging.info('Final seeds: %d proposed, %d new, %d repeated.', nr_requested, len(pxy), nr_requested-len(pxy))
    if len(pxy) == 0:
        return DS

    sample = np.asarray(DS['mask'], dtype=bool)
    if sample.ndim == 2 and DS['completeness'].ndim == 3:
        sample = sample[None]
    if sample.shape != DS['completeness'].shape:
        raise ValueError('Sample mask must match the completeness grid.')
    nr_total = np.count_nonzero(sample)
    if not nr_total:
        return DS
    comp_loss0 = 1. - np.nansum(DS['completeness'][sample], dtype=np.float64)/nr_total

    if plot_flag:
        f, a = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(12,6))
        a[0].imshow(DS['completeness'][0,:,:], origin = 'lower')
        a[0].scatter(pxy[:, 1], pxy[:, 0], c='red', s=30, alpha=0.8, label= '{} points'.format(len(pxy)))
        a[0].set_title('(a) Completeness')
        a[1].imshow(DS['intensity'][0,:,:], origin = 'lower')
        a[1].set_title('(b) Intensity')
    if len(mask.shape) == 2:
        sxyz = convert_pxy2sxy(pxy, pixelsize=(voxel_size, voxel_size), dim=(mask.shape[0], mask.shape[1]), is_um_by_default=is_um_by_default)
    elif len(mask.shape) == 3:
        sxyz = convert_pxy2sxy(pxy, pixelsize=(voxel_size, voxel_size), dim=(mask.shape[1], mask.shape[2]), is_um_by_default=is_um_by_default)
    else:
        raise ValueError("Mask must be 2D or 3D, got a shape of {}".format(mask.shape))
    sxyz = np.atleast_2d(sxyz)/1000.0
    if sxyz.shape[0] > max_points_per_iter:
        print("I will randomly select {} seed points from {} original points to save computing time".format(max_points_per_iter, sxyz.shape[0]))
        idx = np.random.choice(sxyz.shape[0], max_points_per_iter, replace=False)
        sxyz = sxyz[idx, :]
        pxy = pxy[idx, :]

    niter_no_improvement = 0 # number of no improvement during the reconstruction
    for (j, pos0) in enumerate(sxyz):
        # first computation of the completeness for the seeding point
        start_j = timer()
        indices = [0] + pxy[j, :].astype(int).tolist()
        logging.info("Testing position no. {} / {}, pos0 = {} mm, indices = {} ......".format(j, sxyz.shape[0], pos0, indices))
        fwd_comp, U_list, B_list, pos_list = fwd_comp_for_one_position(dset_file, phase_str, sample_mask_file = sample_mask_file, dsmax = dsmax, OR = OR, pos0 = pos0, hkls_sf=hkls_sf,
                                                                       y0=y0, is_um_by_default=is_um_by_default, int_factor=int_factor, tol_pixel=tol_pixel,
                                                                       max_grid_dim = max_grid_dim, chunk_size=chunk_size,
                                                                       sparse_cuda_dict=sparse_cuda_dict, cuda_peakfile=cuda_peakfile, plot_flag=plot_flag, f2scan=f2scan, twin_recon=twin_recon, verbose=verbose)
        if verbose >= 2 and plot_flag:
            plt.figure()
            plt.hist(fwd_comp[:,2])
            plt.xlabel('Completeness')
            plt.ylabel('Counts')
            plt.yscale('log')
            plt.show()
    
        # loccal sampling for the top candidates: 730 orientations for each one
        OR_all = ori_local_sampling_for_U_list(U_list, nr=OR_nr, gridsize=OR_gridsize, chunk_size=Nr_to_select)
    
        # second computation of the completeness for the seeding point
        fwd_comp, U_list, B_list, pos_list = fwd_comp_for_one_position(dset_file, phase_str, sample_mask_file = sample_mask_file, dsmax = dsmax, OR = OR_all, pos0 = pos0,
                                                                       hkls_sf=hkls_sf, y0=y0, is_um_by_default=is_um_by_default, int_factor=int_factor,
                                                                       tol_pixel=tol_pixel, max_grid_dim = max_grid_dim, chunk_size=chunk_size,
                                                                       sparse_cuda_dict=sparse_cuda_dict, cuda_peakfile=cuda_peakfile, plot_flag=plot_flag, f2scan=f2scan, twin_recon=twin_recon, verbose=verbose)
        if verbose >= 2 and plot_flag:
            plt.figure()
            plt.hist(fwd_comp[:,2])
            plt.xlabel('Completeness')
            plt.ylabel('Counts')
            plt.yscale('log')
            plt.show()
    
        # find the orientation candidates yielding completeness value above minComp
        ind = np.where(fwd_comp[:,2]>minComp)[0]
        if len(ind) > 0:
            U_candidates = U_list[ind,:,:]
            logging.info("Found {} orientation candidates with completeness > {}. The maximum is {:.4f}, further sampling to compute their completeness values".format(U_candidates.shape[0], minComp, fwd_comp[0,2]))
        else:
            # logging.info("The maximum completeness is {}, which is smaller than {}; Skipping ......".format(fwd_comp[0,2], minComp))
            # logging.info("The maximum completeness is {}, which is smaller than {}; Trying the top 5 candidates anyway ......".format(fwd_comp[0,2], minComp))
            logging.info("The maximum completeness is {}, which is smaller than {}; Trying double Nr_to_select ......".format(fwd_comp[0,2], minComp))
            U_candidates0 = U_list[0:5,:,:]
            fwd_comp0 = fwd_comp[0,2]
            OR_all = ori_local_sampling_for_U_list(U_list, nr=OR_nr, gridsize=OR_gridsize, chunk_size=Nr_to_select*2)
            # try one more time with a different sampling
            fwd_comp, U_list, B_list, pos_list = fwd_comp_for_one_position(dset_file, phase_str, sample_mask_file = sample_mask_file, dsmax = dsmax, OR = OR_all, pos0 = pos0, hkls_sf = hkls_sf,
                                                                       y0=y0, is_um_by_default=is_um_by_default, int_factor=int_factor, tol_pixel=tol_pixel, max_grid_dim = max_grid_dim, chunk_size=chunk_size,
                                                                       sparse_cuda_dict=sparse_cuda_dict, cuda_peakfile=cuda_peakfile, plot_flag=plot_flag, f2scan=f2scan, twin_recon=twin_recon, verbose=verbose)
            ind = np.where(fwd_comp[:,2]>minComp)[0]
            if len(ind) > 0:
                U_candidates = U_list[ind,:,:]
                logging.info("Found {} orientation candidates with completeness > {}. The maximum is {:.4f}, further sampling to compute their completeness values".format(U_candidates.shape[0], minComp, fwd_comp[0,2]))
            else:
                logging.info("The maximum completeness is {}, which is still smaller than {}; Trying the top 5 candidates anyway ......".format(fwd_comp[0,2], minComp))
                if fwd_comp[0,2] >= fwd_comp0:
                    U_candidates = U_list[0:5,:,:]
                else:
                    U_candidates = U_candidates0
    
        OR_nr_fine = max([OR_nr-4, 6])
        OR_gridsize_fine = min([OR_gridsize, 0.001])
        OR_all_candidates = ori_local_sampling_for_U_list(U_candidates, nr=OR_nr_fine, gridsize=OR_gridsize_fine, chunk_size=Nr_to_select)
        if verbose >= 2:
            # for debuggging
            # third computation of the completeness for the seeding point
            fwd_comp, U_list, B_list, pos_list = fwd_comp_for_one_position(dset_file, phase_str, sample_mask_file = sample_mask_file, dsmax = dsmax, OR = OR_all_candidates, pos0 = pos0, hkls_sf=hkls_sf,
                                                                           y0=y0, is_um_by_default=is_um_by_default, int_factor=int_factor, tol_pixel=tol_pixel, max_grid_dim = max_grid_dim, chunk_size=chunk_size,
                                                                           sparse_cuda_dict=sparse_cuda_dict, cuda_peakfile=cuda_peakfile, plot_flag=plot_flag, f2scan=f2scan, twin_recon=twin_recon, verbose=verbose)
            if plot_flag:
                plt.figure()
                plt.hist(fwd_comp[:,2])
                plt.xlabel('Completeness')
                plt.ylabel('Counts')
                plt.yscale('log')
                plt.show()
    
        nr_Us = OR_all_candidates['len']
        if chunk_size_for_recon > 700:
            max_iter = max(1, min(nr_Us // chunk_size_for_recon, 2)) # limit the maximum iteration
        else:
            max_iter = max(1, min(nr_Us // chunk_size_for_recon, 3)) # limit the maximum iteration
        if verbose >= 0:
            logging.info("Got {} sampled orientations, but I will limit the optimization to {} times {} = {} orientation candidates.".format(nr_Us, max_iter, chunk_size_for_recon, max_iter*chunk_size_for_recon))
        orientation_batches = [
            OR_all_candidates['U'][k*chunk_size_for_recon:min((k + 1)*chunk_size_for_recon, nr_Us)]
            for k in range(max_iter)]
        score = partial(cuda_forward_comp.ds_fwd_voxel, dset_file, phase_str, dsmax=dsmax, voxel_size=voxel_size,
                        tol_pixel=tol_pixel, sparse_cuda_dict=sparse_cuda_dict, hkls_sf=hkls_sf, y0=y0,
                        is_um_by_default=is_um_by_default, sample_mask_file=sample_mask_file,
                        intensity_drop_off=intensity_drop_off, f2scan=f2scan, twin_recon=twin_recon, verbose=verbose)
        seed_yx = (int(pxy[j, 0]), int(pxy[j, 1]))
        DS = _score_regional_batches(DS, mask, seed_yx, sparse_cuda_dict['rows'].shape[0],
                                     orientation_batches, score, regional_tile_size, minComp, verbose)
        if history is None:
            tested_seeds.add(tuple(pxy[j]))
        else:
            history.record(pxy[j], pos0, 'final', history.final_iteration)
        comp_loss = 1. - np.nansum(DS['completeness'][sample], dtype=np.float64)/nr_total
        if abs(comp_loss0 - comp_loss) <= 1e-5:
            niter_no_improvement += 1
        else:
            niter_no_improvement = 0
            comp_loss0 = comp_loss
        if verbose >= 0:
            int_corr_mean = np.nansum(DS['intensity'][sample], dtype=np.float64)/nr_total
            logging.info('comp_loss = %g, int_corr_mean = %g, execution time = %.2f s',
                         comp_loss, int_corr_mean, timer() - start_j)
        if niter_no_improvement > 20:
            logging.info("*********************************** exit the reconstruction because niter_no_improvement > 20 *****************************************")
            break
    return DS


class run_fwd_recon:
    """
    run fwd_recon for reconstructing s3DXRD map
    Common trouble shootings:
    1) when dmins[0] is too big for a sample, you might get an error with not able to find effect mask voxel, then please consider decreasing dmins[0], e.g. to 30, see a case with ROI_small
    2) sometimes it becomes difficult to get correct indexing for increasing completeness, then please consider reducing OR_gridsize to 0.001, see a case with sam_23_nscope
    3) it may also be useful to increase Nr_to_select, e.g. from default 500 to 1000, if indexing gets difficult, see a case with sam_23_nscope
    4) when execution time gets long for large sample with many peaks (> 10 billion), please consider set a small value for max_points_per_iter (e.g. = 100) to avoid not able to save output timely
    5) Also consider to pre-filter peaks and save the sparse_cuda_dict as a different h5 name, such as sparse_cuda_filtered.h5, if there are too many peaks
    """    
    def __init__(self, wkdir, phase_str=None, dsmin=None, dsmax=None, y0=0, is_um_by_default=True, dmins=None, phase_id=0, minComp=0.45, use_cluster=True, cpu_memory=350, script_name="fwd_recon_slurm.sh", **kwargs):
        """
        Args:
            wkdir (str): working directory containing the dataset h5 file
            phase_str (str): phase name
            dsmin (float): minimum d-star [angstrom^-1]
            dsmax (float): maximum d-start [angstrom^-1]
            y0 (float): shift of center-of-rotation in microns
            is_um_by_default (bool): flag of y0 unit in um
            dmins (list): a list of dmin for controlling minimum distance between the seeding points
            phase_id (int): 0, 1, 2, empty is -1
            minComp (float): minimum completeness value, 0.45 by default
            use_cluster (bool): send the job to slurm cluster by default
            cpu_memory (int): cpu memory size in GB, 350 GB by default
            script_name (str): Name of the SLURM script file
            **kwargs (dict): other optional input arguments
        """
        # get the essential input arguments
        self.wkdir = wkdir
        files = os.listdir(wkdir)
        h5_files = [f for f in files if "_dataset.h5" in f]
        if len(h5_files) > 0:
            dset_file = os.path.join(self.wkdir, h5_files[0])
            print("Found dataset file: {}".format(dset_file))
            ds = ImageD11.sinograms.dataset.load(dset_file)
            ds.phases = ds.get_phases_from_disk()
            print("Got the following phases:")
            print(ds.phases.unitcells)
            if phase_str is None:
                print("I got None for phase_str, so I will take the first phase as the target by default ...")
                for i, key in enumerate(ds.phases.unitcells.keys()):
                    if i==0:
                        phase_str = key
            print("Selected {} for calculation".format(phase_str))
            self.dset_file = dset_file
            self.phase_str = phase_str
        else:
            raise ValueError("Cannot find any *_dataset.h5 files in {}".format(wkdir))
        self.dsmin = dsmin
        self.dsmax = dsmax
        self.y0 = y0
        self.is_um_by_default = is_um_by_default
        if dmins is None:
            self.dmins = [50, 30, 20, 10, 5] # 5 steps of dmin by default
        else:
            self.dmins = dmins
        self.phase_id = phase_id
        self.minComp = minComp
        self.use_cluster = use_cluster
        self.cpu_memory = cpu_memory
        self.script_name = script_name
        # get other optional input arguments
        self.args = {
        "DS": kwargs.get("DS", None),                                       # DS (dict): dictionary grain map, contain 'U', 'B', 'labels', 'completeness', 'intensity'
        "sample_mask_file": kwargs.get("sample_mask_file", None),           # sample_mask_file (str): Sample mask filename excluding the analysis path, default looking for sample_mask.edf
        "voxel_size": kwargs.get("voxel_size", None),                       # voxel_size (float): voxel size for reconstruction, default is the same as ds.ystep [um]
        "int_factor": kwargs.get("int_factor", 100.0),                      # int_factor (float): intensity pre-factor, does not matter for fwd_recon
        "tol_pixel": kwargs.get("tol_pixel", 0.5),                          # tol_pixel (float): tolerance for pixel position difference to be accepted as matched
        "thres_comp_frac": kwargs.get("thres_comp_frac", 0.2),              # thres_comp_frac (float): fraction of completeness voxels to find the critical completeness value, 0.2 by default
        "SF_normalized": kwargs.get("SF_normalized", None),                 # normalized structure factor for each hkl family
        "ds_tol": kwargs.get("ds_tol", 0.005),                              # ds_tol to filter sparse pixels
        "thres_int": kwargs.get("thres_int", None),                         # intensity threshold
        "OR": kwargs.get("OR", None),                                       # OR (dict): orientation list
        "TrustComp": kwargs.get("TrustComp", 0.95),                         # TrustComp (float): trust completeness below which the sample voxel can be considered not reconstructed yet, i.e. can be mask_to_recon for generating seeding points
        "chunk_size_for_recon": kwargs.get("chunk_size_for_recon", 512),    # chunk size of orientations calling cuda_forward_comp.ds_fwd_voxel, 1024 maximum
        "regional_tile_size": kwargs.get("regional_tile_size", regional_indexing.DEFAULT_REGIONAL_TILE_SIZE),
        "intensity_drop_off": kwargs.get("intensity_drop_off", 0.99),       # intensity_drop_off (float): intensity drop-off value to control the indexing together with the completeness
        "Nr_to_select": kwargs.get("Nr_to_select", 500),                    # Nr_to_select (int): number of the top orientation to be selected as candidates, 500 by default
        "merge_flag": kwargs.get("merge_flag", False),                      # merge_flag (bool): flag for merging voxels with similar orientation to update grain labels
        "max_points_per_iter": kwargs.get("max_points_per_iter", 200),      # max_points_per_iter (int): maximum number of seed points allowed for each iteration
        "min_misori": kwargs.get("min_misori", 3.0),                        # min_misori (float): minimum misorientation to identify different grains [deg]
        "OR_nr": kwargs.get("OR_nr", 8),                                    # OR_nr (int): nr input for ori_local_sampling, 8 by default to give 730 orientations
        "OR_gridsize": kwargs.get("OR_gridsize", 0.002),                    # OR_gridsize (float): gridsize input for ori_local_sampling, 0.002 by default
        "max_grid_dim": kwargs.get("max_grid_dim", 2e9),                    # max_grid_dim (int): maximum grid dimension 0, e.g. Maximum grid dimensions: 2147483647, 65535, 65535 for 48 GB A40 GPU
        "chunk_size": kwargs.get("chunk_size", 50),                         # chunk_size (int): chunk size for reading sparse pixels file
        "cuda_peakfile": kwargs.get("cuda_peakfile", "sparse_cuda.h5"),     # cuda_peakfile (str): cuda peaks filename excluding the analysis path
        "prefiltered": kwargs.get("prefiltered", False),                    # prefiltered (bool): cuda_peakfile already holds filtered pixels, skip gxyz
        "f2scan": kwargs.get("f2scan", False),                              # f2scan (bool): data collected by f2scan macro or not
        "twin_recon": kwargs.get("twin_recon", False),                      # twin_recon (bool): consider the hkls_weight or not
        "plot_flag": kwargs.get("plot_flag", False),                        # plot_flag (bool): flag to plot the DS grain map
        "niter_for_last_run": kwargs.get("niter_for_last_run", 1),          # number of iterations to try fwd_recon_last_run
        "verbose": kwargs.get("verbose", 0)                                 # verbose (int): 0, 1 or 2, verbose level
        }

    def generate_slurm_script(self):
        """
        Generate a SLURM submission script to run `cuda_forward_recon.fwd_recon`.
        Args:
            self
        Returns:
            str: Path to the generated SLURM script.
        """
        slurm_folder = os.path.join(self.wkdir, 'slurm_fwd_recon')
        if not os.path.exists(slurm_folder):
            os.makedirs(slurm_folder)
        id11_code_path = forward_projector.get_ImageD11_code_path()
    
        bash_script_path = os.path.join(slurm_folder, self.script_name)
        outfile_path = os.path.join(slurm_folder, "fwd_recon_slurm_%A_%a.out")
        errfile_path = os.path.join(slurm_folder, "fwd_recon_slurm_%A_%a.err")
        #log_path = os.path.join(slurm_folder, "fwd_recon_slurm")
        
        bash_script_string = """#!/bin/bash
#SBATCH --job-name=cuda_fwd_recon
#SBATCH --output={outfile_path}
#SBATCH --error={errfile_path}
#SBATCH --partition=low-gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1 --cpus-per-task=24 --ntasks-per-node=1
#SBATCH --mem={cpu_memory}G
#SBATCH --time=48:00:00

module load jupyter-slurm/2025.04.5
# Change to the code directory
cd {cuda_dir}
echo "===== JOB START ====="
date

echo "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH={id11_code_path}"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH={id11_code_path}
export PYTHONPATH={id11_code_path}
python3 -c "import numpy as np; \
from ImageD11.forward_model import cuda_forward_recon; \
cuda_forward_recon.fwd_recon(dset_file='{dset_file}', phase_str='{phase_str}', \
dsmin={dsmin}, dsmax={dsmax}, y0={y0}, is_um_by_default={is_um_by_default}, dmins={dmins}, phase_id={phase_id}, minComp={minComp}, **{args});"
echo "===== JOB END ====="
date""".format(
            outfile_path=outfile_path,
            errfile_path=errfile_path,
            cpu_memory=self.cpu_memory,
            cuda_dir=os.path.join(id11_code_path, 'ImageD11', 'forward_model'),
            #log_path=log_path,
            id11_code_path=id11_code_path,
            dset_file=self.dset_file,
            phase_str=self.phase_str,
            dsmin=self.dsmin,
            dsmax=self.dsmax,
            y0=self.y0,
            is_um_by_default=self.is_um_by_default,
            dmins=self.dmins,
            phase_id=self.phase_id,
            minComp=self.minComp,
            args=self.args
        )
        with open(bash_script_path, "w") as f:
            f.writelines(bash_script_string)
    
        print("Done with writing bash script in", bash_script_path)
        return bash_script_path

    def run(self):
        """
        run the job on cluster or on local gpu computer
        """
        if self.use_cluster:
            bash_script_path = self.generate_slurm_script()
            if not os.path.exists(bash_script_path):
                raise IOError("Bash script not found!")
            submit_command = "sbatch {}".format(bash_script_path)
            sbatch_submit_result = subprocess.run(
                    submit_command, capture_output=True, shell=True
                ).stdout.decode("utf-8")
            print("Submitted {} SLURM jobs for cuda_forward_recon.fwd_recon computation.".format(bash_script_path))
            print(sbatch_submit_result.replace("\n", ""))
        else:
            fwd_recon(self.dset_file, self.phase_str, dsmin = self.dsmin, dsmax = self.dsmax, y0 = self.y0, is_um_by_default=self.is_um_by_default,
                      dmins = self.dmins, phase_id = self.phase_id, minComp = self.minComp, **self.args)


def _recon_peakfile(cuda_peakfile, prefiltered):
    if cuda_peakfile is not None:
        return cuda_peakfile
    return 'sparse_cuda_filter.h5' if prefiltered else 'sparse_cuda.h5'


def fwd_recon_G(dset_file, phase_str, cf_strong = None, cf_4d_flag = False, cf_strong_frac = 0.99, cf_strong_dstol = 0.004, tol_comps = [0.9, 0.8, 0.7],
                tol_angles = [0.25, 0.5, 1.0, 1.5], DS = None, sample_mask_file = None, phase_id = 0, voxel_size = None, dsmin = None, dsmax = None,
                y0 = 0, is_um_by_default = True, tol_pixel = 0.5, SF_normalized = None,
                ds_tol = 0.005, thres_int = None, thres_comp_frac = 0.2, OR = None, chunk_size_for_recon = 512, minComp = 0.7, intensity_drop_off = 0.99, Nr_to_select = 500, merge_flag = False, min_misori = 3.0,
                OR_nr = 8, OR_gridsize = 0.002, max_grid_dim = 2e9, chunk_size = 50, sparse_cuda_dict = None, cuda_peakfile = None,
                f2scan = False, prefiltered = True, twin_recon = False, max_points_per_iter = 200, plot_flag = False, niter_for_last_run = 1, verbose=0):
    """
    Iteratively testing top G-vector matched orientations by computing completeness for their local sampled orientations
    Loop over completeness thresholds, then angular tolerances, in the supplied order
    calls cuda code in cuda_forward_comp.py
    Parent candidates are unique after rounding their matrices to six decimals.
    Selected parents are removed from the pool before local sampling.
    Args:
        dset_file (str): dataset file name
        phase_str (str): phase name
        cf_strong (class): ImageD11 column file [object], can input cf_2d, cf_4d, preferrably followed by filtering based on ds, dsmax and intensity
        cf_4d_flag (bool): True for using cf_4d; False for using cf_2d
        cf_strong_frac (float): accumulated fraction of peak intensities for filtering [-]
        cf_strong_dstol (float): ds tolerance around theoritical ds values for filtering [angstrom^-1]
        tol_comps (list): list of completeness values to say "matched" for G-vectors, [0.9, 0.8, 0.7] by default
        tol_angles (list): list of angle tolerances to say "matched" for G-vectors, [0.25, 0.5, 1.0, 1.5] degrees by default [deg]
        DS (dict): dictionary grain map, contain 'U', 'B', 'labels', 'completeness', 'intensity'
        sample_mask_file (str): Sample mask filename excluding the analysis path, default looking for sample_mask.edf
        phase_id (int): 0, 1, 2, empty is -1
        voxel_size (float): voxel size for reconstruction, default is the same as ds.ystep [um]
        dsmin (float): minimum d-star [angstrom^-1]
        dsmax (float): maximum d-start [angstrom^-1]
        y0 (float): shift of center-of-rotation in microns
        is_um_by_default (bool): flag of y0 unit in um
        tol_pixel (float): tolerance for pixel position difference to be accepted as matched
        SF_normalized (numpy array): normalized structure factor for each hkl family
        ds_tol (float): ds tolerance to filter sparse pixels
        thres_int (float): intensity threshold
        thres_comp_frac (float): fraction of completeness voxels to find the critical completeness value, 0.2 by default
        OR (dict): orientation list
        chunk_size_for_recon (int): chunk size of orientations calling cuda_forward_comp.ds_fwd_voxel, 1024 maximum
        minComp (float): minimum completeness value measured by number of matched G-vectors, 0.7 by default
        intensity_drop_off (float): intensity drop-off value to control the indexing together with the completeness,
                                    default is 0.99 meaning this parameter does little role in indexing because two small value would result in missing reconstructing grains
        Nr_to_select (int): number of the top orientation to be selected as candidates, 500 by default
        merge_flag (bool or dict): Merge at intermediate passes if True. For final
            shape refinement use dict(tomo_options=dict(niter=30, occupancy_threshold=0.5,
            grow=True)). Omit grow for trimming only.
            Set intermediate=True in that dict to also merge at intermediate passes.
        min_misori (float): minimum misorientation to identify different grains [deg]
        OR_nr (int): nr input for ori_local_sampling, 8 by default to give 730 orientations
        OR_gridsize (float): gridsize input for ori_local_sampling, 0.001 by default
        max_grid_dim (int): maximum grid dimension 0, e.g. Maximum grid dimensions: 2147483647, 65535, 65535 for 48 GB A40 GPU
        chunk_size (int): chunk size for reading sparse pixels file
        sparse_cuda_dict (dict): sparse cuda peaks dictionary containing rows, cols, intensities, nnzs, nnzs_sum, dty_indices, dtys, rots, nr_rot_per_dty
        cuda_peakfile (str): defaults to sparse_cuda_filter.h5 with prefiltered=True,
            sparse_cuda.h5 otherwise. An explicit filename takes precedence.
        prefiltered (bool): reuse matching filtered pixels or filter and cache them.
            False forces filtering. Supplying sparse_cuda_dict bypasses file loading.
        f2scan (bool): data collected by f2scan macro or not
        twin_recon (bool): consider the hkls_weight or not
        max_points_per_iter (int): maximum number of seed points allowed for each iteration
        niter_for_last_run (int): number of iterations to try fwd_recon_last_run
        plot_flag (bool): flag to plot the DS grain map
        verbose (int): 0, 1 or 2, verbose level
    Returns:
        DS (dict): reconstructed grain map, contain 'U', 'B', 'labels', 'completeness', 'intensity', 'nuniq', 'ipf_x', 'ipf_y', 'ipf_z', 'phase_ids', 'UB', 'UBI', 'unitcell'
    """
    merge_flag, tomo_options = _merge_settings(merge_flag)
    tol_comps = np.asarray(tol_comps, dtype = 'float')
    tol_angles = np.asarray(tol_angles, dtype = 'float')
    
    ds = ImageD11.sinograms.dataset.load(dset_file)
    if verbose >= 2:
        logging.info('Loading par file:')
        logging.info(ds.parfile)
    pars = ImageD11.parameters.read_par_file(ds.parfile)
    p = pars_conversion.convert_ImageD11pars2p(pars)
    # load phases from parameter file
    ds.phases = ds.get_phases_from_disk()
    ds.phases.unitcells
    ucell = ds.phases.unitcells[phase_str]
    crystal_system = cuda_forward_calc.get_crystal_system_from_spacegroup(ucell.spacegroup)
    if voxel_size is None:
        voxel_size = ds.ystep     # [um/pixel]
    if verbose >= 2:
        logging.info("The voxel size of the reconstruction will be {} um".format(voxel_size))
    
    # load the mask
    if sample_mask_file is None:
        sample_mask_file = os.path.join(ds.analysispath, 'sample_mask.edf') # make sure it is an absolute path
    elif not os.path.isabs(sample_mask_file):
        sample_mask_file = os.path.join(ds.analysispath, sample_mask_file) # make sure it is an absolute path
    if verbose >= 0:
        logging.info("Loading sample mask from {}".format(sample_mask_file))
    # read sample mask and estimate the sample maximum radius
    mask = fabio.open(sample_mask_file).data
    mask = np.rot90(mask) # needs 90 deg rotation to match reconstructed map
    mask_ind = np.argwhere(mask)
    if is_um_by_default:
        Rmax = voxel_size/1000*np.sqrt(np.sum((np.max(mask_ind, axis=0) - np.min(mask_ind, axis=0))**2))/2 # sample radius [mm]
    else:
        Rmax = voxel_size*np.sqrt(np.sum((np.max(mask_ind, axis=0) - np.min(mask_ind, axis=0))**2))/2 # sample radius [mm]
    print('Sample mask dimension is {}'.format(mask.shape))

    # automatically to load the last *DS.h5
    if DS is None:
        DS_tempG_file = os.path.join(ds.analysispath, 'DS_tempG_{}.h5'.format(phase_str))
        if os.path.exists(DS_tempG_file):
            DS = io.read_h5_file(DS_tempG_file)
            print("{} has been loaded as starting point ...".format(DS_tempG_file))
        else:
            print("{} not found; Start from scratch ...".format(DS_tempG_file))
    else:
        print("Note: I did not check any existing *DS_tempG.h5 for autoloading because I will use the input DS to start")
    
    if DS is not None:
        # also update voxel_lis columns corresponding to completeness and int_corr
        assert 'completeness' in DS.keys(), "DS keys must contain completeness"
        assert 'intensity' in DS.keys(), "DS keys must contain intensity"

    # estimate ds_max
    ttheta = np.arctan(np.sqrt((p['detysize']/2*p['pixelysize'])**2 + (p['detzsize']/2*p['pixelzsize'])**2) / p['Lsam2det']) # maximum two-theta [rad]    
    if dsmax is None:
        dsmax = 2*np.sin(ttheta/2)/p['wavelength']
    if verbose >= 2:
        logging.info("Got crystal_system of {} for {}".format(crystal_system, phase_str))
        logging.info("Estimated maximum two-theta = {} deg, I will use dsmax = {} A^-1".format(np.degrees(ttheta), dsmax))
        logging.info('Loading hkl from {} unitcell'.format(phase_str))

    # load and filter cf_2d
    if cf_strong is None:
        if cf_4d_flag:
            cf = ds.get_cf_4d()
        else:
            cf = ds.get_cf_2d()
        ds.update_colfile_pars(cf)
        cf_strong = select_ring_peaks_by_intensity(cf, frac=cf_strong_frac, dsmax=dsmax+1*cf_strong_dstol, dstol=cf_strong_dstol, ucell=ucell, doplot=None)
        
    # read sparse file and convert to cuda-compatible peaks
    if sparse_cuda_dict is None:
        cuda_peakfile = _recon_peakfile(cuda_peakfile, prefiltered)
        sparse_cuda_dict = cuda_sparse_pixel.auto_load_and_filter_sparse_cuda(dset_file, phase_str, dsmin=dsmin, dsmax=dsmax, ds_tol=ds_tol, thres_int=thres_int, y0=y0,
                                                     is_um_by_default=is_um_by_default, cuda_peakfile=cuda_peakfile, chunk_size=chunk_size,
                                                     f2scan=f2scan, prefiltered=prefiltered, verbose=verbose)
    sparse_cuda_dict = _prepare_indexing_sparse(sparse_cuda_dict, tomo_options, is_um_by_default, verbose)
    if verbose >= 2:
        size_bytes = io.deep_getsizeof(sparse_cuda_dict)
        logging.info("sparse_cuda_dict has a size of {} GB".format(size_bytes/(1024**3)))
    if is_um_by_default:
        dty_middle = sparse_cuda_dict['dtys'][sparse_cuda_dict['dtys'].shape[0]//2]
    else:
        dty_middle = sparse_cuda_dict['dtys'][sparse_cuda_dict['dtys'].shape[0]//2] * 1000
    
    # generate global OR
    if OR is None:
        OR = ori_discretize_mtex(ucell.spacegroup, plot_flag=False, verbose=verbose)
    if verbose >= 0:
        logging.info("Number of global discretized orientations is {} for space group no. {}, crystal system of {}".format(OR['len'], ucell.spacegroup, crystal_system))

    # estimate number of grains
    if SF_normalized is None:
        try:
            hkls, hkls_sf = cuda_forward_comp.get_SF_normalized_from_cf(cf_strong, ucell, dsmax = dsmax)
        except Exception as e:
            logging.error("Failed to compute hkls_sf: {}".format(e))
            logging.info("I am going to roughly estimate the structure factor")
            _, hkls = forward_model.get_hkls(ucell, dsmax = dsmax, verbose = verbose)
            hkls_sf = np.array(hkls.shape[0], dtype='float')
            for i,hkl in enumerate(hkls):
                hkls_sf[i] = 1 / (hkl[0]**2 + hkl[1]**2 + hkl[2]**2)
            hkls_sf = hkls_sf/max(hkls_sf)*100
    else:
        ucell.makerings(dsmax+0.1)
        hkls, hkls_sf = cuda_forward_comp.get_SF_normalized_from_cf(None, ucell=ucell, dsmax=dsmax, SF_normalized=SF_normalized, verbose=verbose)
    print("Estimated number of grains: {} if you input cf_2d_strong; {} if you input cf_4d_strong".format(cf_strong.nrows/(hkls.shape[0]*ds.dty.shape[0]), cf_strong.nrows/(hkls.shape[0])))
    
    # iterative reconstruction by testing local sampled orientations around top candidates ranked by their matched G vectors with cf g-vectors
    # fwd_Gt (numpy array): completeness array, N*14 [Nr_simu, Nr_inter, Completeness, int_corr, ang_sum, U orientations containing 9 elements]
    fwd_Gt_match, ind_sort = fwd_Gt_match_for_one_position(dset_file, phase_str, cf_strong, OR['U'], pos = None, dsmax = dsmax, y0 = y0, is_um_by_default = is_um_by_default,
                                                           ang_threshold = tol_angles[0], dty_middle = dty_middle, max_grid_dim = max_grid_dim, plot_flag = plot_flag, verbose=verbose)
    if verbose >= 0:
        completeness_values = [0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.90]
        Nr_above = []
        for c in completeness_values:
            Nr_above.append(np.where(fwd_Gt_match[:,2]>c)[0].shape[0])
        print("Completeness values, Number of G-vector match orientations with tol_angle = {} degrees:".format(tol_angles[0]))
        for completeness_values_i, Nr_above_i in zip(completeness_values, Nr_above):
            print("{:.4f},   {}".format(completeness_values_i, Nr_above_i))
        if Nr_above[-1] > 2000:
            logging.warning("It is suspicious to have {} matched orientation with completeness > {}, maybe filtering cf_strong with stricter criteria?".format(Nr_above[-1], completeness_values[-1]))

    print("Got tol_comps: {}".format(tol_comps))
    print("Got tol_angles: {}".format(tol_angles))
    U_match_tested = np.empty((0, 3, 3))
    U_rest = _remaining_indexer_orientations(OR['U'], U_match_tested)
    run_times = []
    for i, tol_comp in enumerate(tol_comps):
        if len(U_rest) == 0:
            break
        for j, tol_angle in enumerate(tol_angles):
            if len(U_rest) == 0:
                break
            print("******************************* iteration ({}*{})/({}*{}): tol_comp = {}, tol_angle = {} deg **************************************".format(i, j, tol_comps.shape[0], tol_angles.shape[0], tol_comp, tol_angle))
            # fwd_Gt (numpy array): completeness array, N*14 [Nr_simu, Nr_inter, Completeness, int_corr, ang_sum, U orientations containing 9 elements]
            fwd_Gt_match, ind_sort = fwd_Gt_match_for_one_position(dset_file, phase_str, cf_strong, U_rest, pos = None, dsmax = dsmax, y0 = y0, is_um_by_default = is_um_by_default,
                                                               ang_threshold = tol_angle, dty_middle = dty_middle, max_grid_dim = max_grid_dim, plot_flag = plot_flag, verbose=verbose)
            values = fwd_Gt_match[:, 2]
            values_asc = values[::-1]
            idx_asc = np.searchsorted(values_asc, tol_comp, side='left')
            # convert back to original indices
            indices = len(values) - idx_asc
            if indices > 0:
                if indices > max_points_per_iter:
                    logging.info("Found {} candidates".format(indices))
                    indices = max_points_per_iter
                    logging.info("You have reached the maximum allowed {} candidates to be tested in any iteration, therefore the number of orientations is capped".format(max_points_per_iter))
                U_sorted = U_rest[ind_sort,:,:]
                U_match = U_sorted[0:indices, :, :]
                U_match_tested = np.concatenate([U_match_tested, U_match], axis=0)
    
                # update U_rest
                U_rest = _remaining_indexer_orientations(U_rest, U_match)
                print("Found {} candidates, meaning {} will have been tested and there will be {} orientations left in the pool".format(U_match.shape[0], U_match_tested.shape[0], U_rest.shape[0]))

                # iterative reconstruction
                start = time.perf_counter()
                # generate candidates
                OR_all_candidates = ori_local_sampling_for_U_list(U_match, nr=OR_nr, gridsize=OR_gridsize, chunk_size=U_match.shape[0])
                
                nr_Us = OR_all_candidates['len']
                max_iter = int(np.ceil(nr_Us / chunk_size_for_recon))
                if verbose >= 0:
                    logging.info("Computing iteration {}*{} with {} candidates, got {} local sampled orientations in total to be computed in {} iterations.".format(i, j, U_match.shape[0], nr_Us, max_iter))
                for k in range(max_iter):
                    if verbose >= 0:
                        logging.info("***************** Iter no. {} / {} *****************".format(k, max_iter))
                    start_idx = k * chunk_size_for_recon
                    end_idx = min((k + 1) * chunk_size_for_recon, nr_Us)
                    Us_test = OR_all_candidates['U'][start_idx:end_idx,:,:]
                    if sparse_cuda_dict['rows'].shape[0] > 2e8 and mask.shape[1] > 500:
                        # hard coded parameters
                        coarse_step = min(20, int(mask.shape[1]/50))
                        min_coarse_comp = 0.3
                        min_matched_reflections = 10
                        tile_size = (mask.shape[1] + 1) // 2
                        region_half_size = 20
                        #target_nr_voxels = int(100000/np.sqrt(sparse_cuda_dict['rows'].shape[0]/2e8)) # approximate to 300*300 pixels
                        #region_half_size = max(15, int((np.sqrt(target_nr_voxels) - 1)/2))                  # half size of the bounding box around the seeding voxel
                        
                        sample_mask = np.asarray(mask, dtype=bool)
                        if sample_mask.ndim == 2:
                            sample_mask = sample_mask[np.newaxis, :, :]
                        voxel_mask_coarse = np.zeros_like(sample_mask, dtype=bool)
                        voxel_mask_coarse[:, ::coarse_step, ::coarse_step] = (sample_mask[:, ::coarse_step, ::coarse_step])
                        # find out the diffraction position
                        if np.any(voxel_mask_coarse):
                            DS, coarse_result = cuda_forward_comp.ds_fwd_voxel(dset_file, phase_str, Us_test, DS=DS, dsmax = dsmax, tol_pixel=tol_pixel, hkls_sf=hkls_sf, y0=y0,
                                                                       voxel_size=voxel_size, voxel_mask = voxel_mask_coarse, is_um_by_default=is_um_by_default,
                                                                       sparse_cuda_dict=sparse_cuda_dict, intensity_drop_off=intensity_drop_off,
                                                                       sample_mask_file = sample_mask_file, f2scan=f2scan, twin_recon=twin_recon, verbose=verbose)
                        else:
                            coarse_result = None
                        voxel_mask = np.zeros_like(sample_mask, dtype=bool)
                        seeds = []
                        if coarse_result is not None and len(coarse_result):
                            completeness = np.full(len(coarse_result), -np.inf)
                            valid = (np.isfinite(coarse_result[:, 5]) & np.isfinite(coarse_result[:, 6]) & (coarse_result[:, 5] > 0))
                            completeness[valid] = (coarse_result[valid, 6] / coarse_result[valid, 5])
                            candidates = np.flatnonzero((completeness >= min_coarse_comp) & (coarse_result[:, 6] >= min_matched_reflections))
                            order = candidates[np.argsort(-completeness[candidates])]
                            for row_index in order:
                                seed = coarse_result[row_index, [2, 1, 0]].astype(int)
                                z, y, x = seed
                                if voxel_mask[z, y, x]:
                                    continue
                                seeds.append(seed)
                                y_start = max(0, y - region_half_size)
                                y_stop = min(sample_mask.shape[1], y + region_half_size + 1)
                                x_start = max(0, x - region_half_size)
                                x_stop = min(sample_mask.shape[2], x + region_half_size + 1)
                                voxel_mask[z, y_start:y_stop, x_start:x_stop] = True      
                            voxel_mask &= sample_mask

                        if not np.any(voxel_mask):
                            logging.info("No reliable coarse region found; using the full sample mask.")
                            voxel_mask = sample_mask.copy()
                        logging.info("Selected {} coarse seeds covering {} voxels.".format(len(seeds), np.count_nonzero(voxel_mask)))

                        # reconstruction with specificied voxel mask
                        tile_mask = np.zeros_like(sample_mask, dtype=bool)
                        for z in range(sample_mask.shape[0]):
                            for y_start in range(0, sample_mask.shape[1], tile_size):
                                y_stop = min(y_start + tile_size, sample_mask.shape[1])
                                for x_start in range(0, sample_mask.shape[2], tile_size):
                                    x_stop = min(x_start + tile_size, sample_mask.shape[2])
                                    region = (slice(z, z + 1),slice(y_start, y_stop),slice(x_start, x_stop))
                                    if not np.any(voxel_mask[region]):
                                        continue
                                    tile_mask[region] = voxel_mask[region]
                                    DS, tile_result = cuda_forward_comp.ds_fwd_voxel(dset_file, phase_str, Us_test, DS=DS,
                                                                        voxel_size=voxel_size, dsmax=dsmax, tol_pixel=tol_pixel, hkls_sf=hkls_sf,
                                                                        y0=y0, is_um_by_default=is_um_by_default,
                                                                        sparse_cuda_dict=sparse_cuda_dict,
                                                                        intensity_drop_off=intensity_drop_off,
                                                                        sample_mask_file=sample_mask_file,
                                                                        voxel_mask=tile_mask,
                                                                        f2scan=f2scan, twin_recon=twin_recon, verbose=verbose)
                                    tile_mask[region] = False
                    else:
                        DS, fwd_voxel = cuda_forward_comp.ds_fwd_voxel(dset_file, phase_str, Us_test, DS=DS, dsmax = dsmax, tol_pixel=tol_pixel, hkls_sf=hkls_sf, y0=y0,
                                                                   voxel_size=voxel_size, voxel_mask = None, is_um_by_default=is_um_by_default,
                                                                   sparse_cuda_dict=sparse_cuda_dict, intensity_drop_off=intensity_drop_off,
                                                                   sample_mask_file = sample_mask_file, f2scan=f2scan, twin_recon=twin_recon, verbose=verbose)
                if verbose >= 0:
                    ind_mask = np.where(DS['mask'])
                    nr_total = np.count_nonzero(DS['mask'])                
                    if nr_total > 0:
                        comp_loss = 1.0 - np.nansum(DS['completeness'][ind_mask], dtype=np.float64)/nr_total
                        int_corr_mean = np.nansum(DS['intensity'][ind_mask], dtype=np.float64)/nr_total
                        logging.info("*********************************** comp_loss = {} *********************************************".format(comp_loss))
                        logging.info("*********************************** int_corr_mean = {} *********************************************".format(int_corr_mean))

                # save temporary output
                end = time.perf_counter()
                run_times.append(end-start)
                logging.info("Total execution time: {:.4f} seconds for iteration {}*{}".format(end - start, i, j))
                try:
                    _, DS = convert_DS2tensor_map(DS, ucell, phase_id=phase_id, voxel_size = voxel_size, merge_flag=merge_flag, min_misori=min_misori, plot_flag=plot_flag)            
                except Exception as e:
                    print("Failed to save temporary result: {}".format(e))
                try:
                    outname = os.path.join(ds.analysispath, 'DS_tempG_{}.h5'.format(phase_str))
                    io.delete_file_if_exists(outname)
                    with h5py.File(outname, 'w') as hout:
                        for key, value in DS.items():
                            if not isinstance(value, dict):
                                hout.create_dataset(key, data = value)
                        hout.create_dataset('recon_para/minComp', data = minComp)
                        hout.create_dataset('recon_para/tol_angles', data = tol_angles)
                        hout.create_dataset('recon_para/tol_comps', data = tol_comps)
                        hout.create_dataset('recon_para/run_time_in_seconds', data = end-start)
                        hout.create_dataset('recon_para/y0', data = y0)
                        hout.create_dataset('recon_para/phase_str', data=phase_str.encode('utf-8'))
                        hout.create_dataset('recon_para/dsmax', data = dsmax)
                    print('Done with saving DS to a temporary file: {}'.format(outname))
                except Exception as e:
                    print("Failed to save temporary result: {}".format(e))
            else:
                logging.info("No candidate is found for iteration {}*{}.".format(i, j))

    # try the last run by putting seeding points in the region constituting the lowest thres_comp_frac of total voxels
    seed_history = _SeedHistory()
    try:
        dmin = max(int(mask.shape[0]/20), 3)
        logging.info("**********************************************************************")
        logging.info("**********************************************************************")
        logging.info("I am asked to run {} times with fwd_recon_last_run".format(niter_for_last_run))
        OR_rest = {'U': U_rest, 'len': len(U_rest)}
        for i in range(niter_for_last_run):
            seed_history.final_iteration = i
            if OR_rest['len'] == 0:
                logging.info("No remaining orientations; skipping the final runs.")
                break
            start = time.perf_counter()
            DS = fwd_recon_last_run(dset_file, phase_str, DS=DS, pxy=seed_history, thres_comp_frac = thres_comp_frac, sample_mask_file = sample_mask_file, phase_id = phase_id, voxel_size = voxel_size, dsmin = dsmin, dsmax = dsmax,
                            y0 = y0, is_um_by_default = is_um_by_default, tol_pixel = tol_pixel, OR = OR_rest, dmin = dmin, minComp = minComp, chunk_size_for_recon = chunk_size_for_recon, max_points_per_iter = max_points_per_iter, hkls_sf = hkls_sf,
                            intensity_drop_off = intensity_drop_off, Nr_to_select = Nr_to_select, merge_flag = merge_flag, min_misori = min_misori, OR_nr = OR_nr, OR_gridsize = OR_gridsize,
                            max_grid_dim = max_grid_dim, chunk_size = chunk_size, sparse_cuda_dict = sparse_cuda_dict, cuda_peakfile = cuda_peakfile, f2scan = f2scan, twin_recon = twin_recon,
                            prefiltered=prefiltered, ds_tol=ds_tol, plot_flag = plot_flag, verbose=verbose, regional_tile_size=None)
            end = time.perf_counter()
            try:
                outname = os.path.join(ds.analysispath, 'DS_tempG_{}.h5'.format(phase_str))
                io.delete_file_if_exists(outname)
                with h5py.File(outname, 'w') as hout:
                    for key, value in DS.items():
                        if not isinstance(value, dict):
                            hout.create_dataset(key, data = value)
                    seed_history.save(hout)
                    hout.create_dataset('recon_para/minComp', data = minComp)
                    hout.create_dataset('recon_para/tol_angles', data = tol_angles)
                    hout.create_dataset('recon_para/tol_comps', data = tol_comps)
                    hout.create_dataset('recon_para/run_time_in_seconds', data = end-start)
                    hout.create_dataset('recon_para/y0', data = y0)
                    hout.create_dataset('recon_para/phase_str', data=phase_str.encode('utf-8'))
                    hout.create_dataset('recon_para/dsmax', data = dsmax)
                print('Done with saving DS to a temporary file: {}'.format(outname))
            except Exception as e:
                print("Failed to save temporary result: {}".format(e))
    except Exception as e:
        print("Failed to try the last run: {}".format(e))
        
    # save the final output
    try:
        tensor_map, DS = _final_grainmap(DS, ucell, phase_id, voxel_size, min_misori, plot_flag, tomo_options,
                                          dset_file, phase_str, sparse_cuda_dict, y0, is_um_by_default,
                                          dsmax, SF_normalized, max_grid_dim, verbose, minComp, tol_pixel,
                                          f2scan, twin_recon, hkls, hkls_sf)
        h5name_tensor_map = os.path.join(ds.analysispath, ds.dsname + '_fwdG_tmap_' + phase_str + '.h5')
        h5name_DS = os.path.join(ds.analysispath, ds.dsname + '_fwdG_DS.h5')
        
        # save tensor_map
        io.delete_file_if_exists(h5name_tensor_map)
        tensor_map.to_h5(h5name_tensor_map)
        print("...now saved")
        
        # save DS
        io.delete_file_if_exists(h5name_DS)
        with h5py.File(h5name_DS, 'w') as hout:
            for key, value in DS.items():
                if not isinstance(value, dict):
                    hout.create_dataset(key, data = value)
            seed_history.save(hout)
            hout.create_dataset('recon_para/minComp', data = minComp)
            hout.create_dataset('recon_para/tol_angles', data = tol_angles)
            hout.create_dataset('recon_para/tol_comps', data = tol_comps)
            hout.create_dataset('recon_para/run_time_in_seconds', data = np.sum(run_times))
            hout.create_dataset('recon_para/y0', data = y0)
            hout.create_dataset('recon_para/phase_str', data=phase_str.encode('utf-8'))
            hout.create_dataset('recon_para/dsmax', data = dsmax)
        print("...now saved")
    except Exception as e:
        if tomo_options is not None:
            raise
        print("Failed to convert and save: {}".format(e))
    return DS


class run_fwd_recon_G:
    """
    run fwd_recon_G for reconstructing s3DXRD map
    Common trouble shootings:
    1) generally it is faster than fwd_recon, but its performance may be (slightly) worse (depending on the sample) compared to fwd_recon
    2) sometimes it becomes difficult to get correct indexing for increasing completeness, then please consider reducing OR_gridsize to 0.001, see a case with sam_23_nscope
    3) it may also be useful to increase Nr_to_select, e.g. from default 500 to 1000, if indexing gets difficult, see a case with sam_23_nscope
    4) when execution time gets long for large sample with many peaks (> 10 billion), please consider set a small value for max_points_per_iter (e.g. = 100) to avoid not able to save output timely
    5) Also consider to pre-filter peaks and save the sparse_cuda_dict as a different h5 name, such as sparse_cuda_filtered.h5, if there are too many peaks
    """
    def __init__(self, wkdir, phase_str=None, cf_4d_flag = False, cf_strong_frac = 0.99, cf_strong_dstol = 0.004, tol_comps = [0.9, 0.8, 0.7],
                 tol_angles = [0.25, 0.5, 1.0, 1.5], dsmin=None, dsmax=None, y0=0, is_um_by_default=True, phase_id=0, minComp=0.45, use_cluster=True,
                 cpu_memory=350, script_name="fwd_recon_G_slurm.sh", **kwargs):
        """
        Args:
            wkdir (str): working directory containing the dataset h5 file
            phase_str (str): phase name
            cf_4d_flag (bool): True for using cf_4d; False for using cf_2d
            cf_strong_frac (float): accumulated fraction of peak intensities for filtering [-]
            cf_strong_dstol (float): ds tolerance around theoritical ds values for filtering [angstrom^-1]
            tol_comps (list): list of completeness values to say "matched" for G-vectors, [0.9, 0.8, 0.7] by default
            tol_angles (list): list of angle tolerances to say "matched" for G-vectors, [0.25, 0.5, 1.0, 1.5] degrees by default [deg]
            dsmin (float): minimum d-star [angstrom^-1]
            dsmax (float): maximum d-start [angstrom^-1]
            y0 (float): shift of center-of-rotation in microns
            is_um_by_default (bool): flag of y0 unit in um
            phase_id (int): 0, 1, 2, empty is -1
            minComp (float): minimum completeness value, 0.45 by default
            use_cluster (bool): send the job to slurm cluster by default
            cpu_memory (int): cpu memory size in GB, 350 GB by default
            script_name (str): Name of the SLURM script file
            **kwargs (dict): other optional input arguments
        """
        # get the essential input arguments
        self.wkdir = wkdir
        files = os.listdir(wkdir)
        h5_files = [f for f in files if "_dataset.h5" in f]
        if len(h5_files) > 0:
            dset_file = os.path.join(self.wkdir, h5_files[0])
            print("Found dataset file: {}".format(dset_file))
            ds = ImageD11.sinograms.dataset.load(dset_file)
            ds.phases = ds.get_phases_from_disk()
            print("Got the following phases:")
            print(ds.phases.unitcells)
            if phase_str is None:
                print("I got None for phase_str, so I will take the first phase as the target by default ...")
                for i, key in enumerate(ds.phases.unitcells.keys()):
                    if i==0:
                        phase_str = key
            print("Selected {} for calculation".format(phase_str))
            self.dset_file = dset_file
            self.phase_str = phase_str
        else:
            raise ValueError("Cannot find any *_dataset.h5 files in {}".format(wkdir))
        self.cf_4d_flag = cf_4d_flag
        self.cf_strong_frac = cf_strong_frac
        self.cf_strong_dstol = cf_strong_dstol
        self.tol_comps = tol_comps
        self.tol_angles = tol_angles
        self.dsmin = dsmin
        self.dsmax = dsmax
        self.y0 = y0
        self.is_um_by_default = is_um_by_default
        self.phase_id = phase_id
        self.minComp = minComp
        self.use_cluster = use_cluster
        self.cpu_memory = cpu_memory
        self.script_name = script_name
        # get other optional input arguments
        prefiltered = kwargs.get("prefiltered", True)
        self.args = {
        "cf_strong": kwargs.get("cf_strong", None),
        "DS": kwargs.get("DS", None),                                       # DS (dict): dictionary grain map, contain 'U', 'B', 'labels', 'completeness', 'intensity'
        "sample_mask_file": kwargs.get("sample_mask_file", None),           # sample_mask_file (str): Sample mask filename excluding the analysis path, default looking for sample_mask.edf
        "voxel_size": kwargs.get("voxel_size", None),                       # voxel_size (float): voxel size for reconstruction, default is the same as ds.ystep [um]
        "tol_pixel": kwargs.get("tol_pixel", 0.5),                          # tol_pixel (float): tolerance for pixel position difference to be accepted as matched
        "thres_comp_frac": kwargs.get("thres_comp_frac", 0.2),              # thres_comp_frac (float): fraction of completeness voxels to find the critical completeness value, 0.2 by default
        "SF_normalized": kwargs.get("SF_normalized", None),                 # normalized structure factor for each hkl family
        "ds_tol": kwargs.get("ds_tol", 0.005),                              # ds_tol to filter sparse pixels
        "thres_int": kwargs.get("thres_int", None),                         # intensity threshold
        "OR": kwargs.get("OR", None),                                       # OR (dict): orientation list
        "chunk_size_for_recon": kwargs.get("chunk_size_for_recon", 512),    # chunk size of orientations calling cuda_forward_comp.ds_fwd_voxel, 1024 maximum
        "intensity_drop_off": kwargs.get("intensity_drop_off", 0.99),       # intensity_drop_off (float): intensity drop-off value to control the indexing together with the completeness
        "Nr_to_select": kwargs.get("Nr_to_select", 500),                    # Nr_to_select (int): number of the top orientation to be selected as candidates, 500 by default
        "merge_flag": kwargs.get("merge_flag", False),                      # merge_flag (bool): flag for merging voxels with similar orientation to update grain labels
        "max_points_per_iter": kwargs.get("max_points_per_iter", 200),      # max_points_per_iter (int): maximum number of seed points allowed for each iteration
        "min_misori": kwargs.get("min_misori", 3.0),                        # min_misori (float): minimum misorientation to identify different grains [deg]
        "OR_nr": kwargs.get("OR_nr", 8),                                    # OR_nr (int): nr input for ori_local_sampling, 8 by default to give 730 orientations
        "OR_gridsize": kwargs.get("OR_gridsize", 0.002),                    # OR_gridsize (float): gridsize input for ori_local_sampling, 0.002 by default
        "max_grid_dim": kwargs.get("max_grid_dim", 2e9),                    # max_grid_dim (int): maximum grid dimension 0, e.g. Maximum grid dimensions: 2147483647, 65535, 65535 for 48 GB A40 GPU
        "chunk_size": kwargs.get("chunk_size", 50),                         # chunk_size (int): chunk size for reading sparse pixels file
        "cuda_peakfile": _recon_peakfile(kwargs.get("cuda_peakfile"), prefiltered),
        "prefiltered": prefiltered,
        "f2scan": kwargs.get("f2scan", False),                              # f2scan (bool): data collected by f2scan macro or not
        "twin_recon": kwargs.get("twin_recon", False),                      # twin_recon (bool): consider the hkls_weight or not  
        "plot_flag": kwargs.get("plot_flag", False),                        # plot_flag (bool): flag to plot the DS grain map
        "niter_for_last_run": kwargs.get("niter_for_last_run", 1),          # number of iterations to try fwd_recon_last_run
        "verbose": kwargs.get("verbose", 0)                                 # verbose (int): 0, 1 or 2, verbose level
        }

    def generate_slurm_script(self):
        """
        Generate a SLURM submission script to run `cuda_forward_recon.fwd_recon`.
        Args:
            self
        Returns:
            str: Path to the generated SLURM script.
        """
        slurm_folder = os.path.join(self.wkdir, 'slurm_fwd_recon')
        if not os.path.exists(slurm_folder):
            os.makedirs(slurm_folder)
        id11_code_path = forward_projector.get_ImageD11_code_path()
    
        bash_script_path = os.path.join(slurm_folder, self.script_name)
        outfile_path = os.path.join(slurm_folder, "fwd_recon_G_slurm_%A_%a.out")
        errfile_path = os.path.join(slurm_folder, "fwd_recon_G_slurm_%A_%a.err")
        #log_path = os.path.join(slurm_folder, "fwd_recon_G_slurm")
        
        bash_script_string = """#!/bin/bash
#SBATCH --job-name=cuda_fwd_recon_G
#SBATCH --output={outfile_path}
#SBATCH --error={errfile_path}
#SBATCH --partition=low-gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1 --cpus-per-task=24 --ntasks-per-node=1
#SBATCH --mem={cpu_memory}G
#SBATCH --time=48:00:00

module load jupyter-slurm/2025.04.5
# Change to the code directory
cd {cuda_dir}
echo "===== JOB START ====="
date

echo "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH={id11_code_path}"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH={id11_code_path}
export PYTHONPATH={id11_code_path}
python3 -c "import numpy as np; \
from ImageD11.forward_model import cuda_forward_recon; \
cuda_forward_recon.fwd_recon_G(dset_file='{dset_file}', phase_str='{phase_str}', \
dsmin={dsmin}, dsmax={dsmax}, y0={y0}, is_um_by_default={is_um_by_default}, cf_4d_flag={cf_4d_flag}, cf_strong_frac={cf_strong_frac}, cf_strong_dstol={cf_strong_dstol}, \
tol_comps={tol_comps}, tol_angles={tol_angles}, phase_id={phase_id}, minComp={minComp}, **{args});"
echo "===== JOB END ====="
date""".format(
            outfile_path=outfile_path,
            errfile_path=errfile_path,
            cpu_memory=self.cpu_memory,
            cuda_dir=os.path.join(id11_code_path, 'ImageD11', 'forward_model'),
            #log_path=log_path,
            id11_code_path=id11_code_path,
            dset_file=self.dset_file,
            phase_str=self.phase_str,
            dsmin=self.dsmin,
            dsmax=self.dsmax,
            cf_4d_flag=self.cf_4d_flag,
            y0=self.y0,
            is_um_by_default=self.is_um_by_default,
            cf_strong_frac=self.cf_strong_frac,
            cf_strong_dstol=self.cf_strong_dstol,
            tol_comps=self.tol_comps,
            tol_angles=self.tol_angles,
            phase_id=self.phase_id,
            minComp=self.minComp,
            args=self.args
        )
        with open(bash_script_path, "w") as f:
            f.writelines(bash_script_string)
            
        print("Done with writing bash script in", bash_script_path)
        return bash_script_path

    def run(self):
        """
        run the job on cluster or on local gpu computer
        """
        if self.use_cluster:
            bash_script_path = self.generate_slurm_script()
            if not os.path.exists(bash_script_path):
                raise IOError("Bash script not found!")
            submit_command = "sbatch {}".format(bash_script_path)
            sbatch_submit_result = subprocess.run(
                    submit_command, capture_output=True, shell=True
                ).stdout.decode("utf-8")
            print("Submitted {} SLURM jobs for cuda_forward_recon.fwd_recon computation.".format(bash_script_path))
            print(sbatch_submit_result.replace("\n", ""))
        else:
            fwd_recon_G(self.dset_file, self.phase_str, cf_4d_flag = self.cf_4d_flag, cf_strong_frac = self.cf_strong_frac, cf_strong_dstol = self.cf_strong_dstol,
                           tol_comps = self.tol_comps, tol_angles = self.tol_angles, dsmin = self.dsmin, dsmax = self.dsmax, y0 = self.y0,
                           is_um_by_default = self.is_um_by_default, phase_id = self.phase_id, minComp = self.minComp, **self.args)


def fwd_recon_indexer(dset_file, phase_str, cf_strong = None, cf_4d_flag = True, cf_strong_frac = 0.99, cf_strong_dstol = 0.004, hkl_tols = [0.01, 0.02, 0.03, 0.04], fracs = [0.9, 0.7],
                      rings_for_gen = [0, 1, 2, 3], rings_for_scoring = [0, 1, 2, 3, 4, 5], DS = None, sample_mask_file = None, phase_id = 0, voxel_size = None, dsmin = None, dsmax = None,
                      y0 = 0, is_um_by_default = True, tol_pixel = 0.5, SF_normalized = None, ds_tol = 0.005, thres_int = None, thres_comp_frac = 0.2, OR = None, chunk_size_for_recon = 512, minComp = 0.7,
                      intensity_drop_off = 0.99, Nr_to_select = 500, merge_flag = False, min_misori = 3.0, OR_nr = 8, OR_gridsize = 0.002, max_grid_dim = 2e9, chunk_size = 50,
                      sparse_cuda_dict = None, cuda_peakfile = None, f2scan = False, prefiltered = True, twin_recon = False, max_points_per_iter = 200, plot_flag = False, niter_for_last_run = 1, verbose=0):
    """
    Generate orientation candidates based on ImageD11.indexing.indexer_from_colfile
    Then computing completeness for their local sampled orientations
    calls cuda code in cuda_forward_comp.py
    Loop over hkl_tols, then fracs. Carry untested candidates between combinations.
    Exclude tested parent matrices using equality after rounding to six decimals.
    Final runs use the global OR and remaining generated candidates, excluding
    tested parents. Repeated final runs reuse this remaining pool.
    Args:
        dset_file (str): dataset file name
        phase_str (str): phase name
        cf_strong (class): ImageD11 column file [object], can input cf_2d, cf_4d, preferrably followed by filtering based on ds, dsmax and intensity
        cf_4d_flag (bool): True for using cf_4d; False for using cf_2d
        cf_strong_frac (float): accumulated fraction of peak intensities for filtering [-]
        cf_strong_dstol (float): ds tolerance around theoritical ds values for filtering [angstrom^-1]
        hkl_tols (list): list of hkl tolerances for ImageD11.indexing
        fracs (list): list of fractions of expected number of peaks for ImageD11.indexing
        rings_for_gen (list): list of rings number for generating UBI candidates
        rings_for_scoring (list): list of rings number for scoring UBI candidates
        DS (dict): dictionary grain map, contain 'U', 'B', 'labels', 'completeness', 'intensity'
        sample_mask_file (str): Sample mask filename excluding the analysis path, default looking for sample_mask.edf
        phase_id (int): 0, 1, 2, empty is -1
        voxel_size (float): voxel size for reconstruction, default is the same as ds.ystep [um]
        dsmin (float): minimum d-star [angstrom^-1]
        dsmax (float): maximum d-start [angstrom^-1]
        y0 (float): shift of center-of-rotation in microns
        is_um_by_default (bool): flag of y0 unit in um
        is_um_by_default (bool): default of y0 um unit flag
        tol_pixel (float): tolerance for pixel position difference to be accepted as matched
        SF_normalized (numpy array): normalized structure factor for each hkl family
        ds_tol (float): ds tolerance to filter sparse pixels
        thres_int (float): intensity threshold
        thres_comp_frac (float): fraction of completeness voxels to find the critical completeness value, 0.2 by default
        OR (dict): global orientation list for final runs, combined with untested indexer candidates
        chunk_size_for_recon (int): chunk size of orientations calling cuda_forward_comp.ds_fwd_voxel, 1024 maximum
        minComp (float): minimum completeness value measured by number of matched G-vectors, 0.7 by default
        intensity_drop_off (float): intensity drop-off value to control the indexing together with the completeness,
                                    default is 0.99 meaning this parameter does little role in indexing because two small value would result in missing reconstructing grains
        Nr_to_select (int): number of the top orientation to be selected as candidates, 500 by default
        merge_flag (bool or dict): Merge at intermediate passes if True. For final
            shape refinement use dict(tomo_options=dict(niter=30, occupancy_threshold=0.5,
            grow=True)). Omit grow for trimming only.
            Set intermediate=True in that dict to also merge at intermediate passes.
        min_misori (float): minimum misorientation to identify different grains [deg]
        OR_nr (int): nr input for ori_local_sampling, 8 by default to give 730 orientations
        OR_gridsize (float): gridsize input for ori_local_sampling, 0.001 by default
        max_grid_dim (int): maximum grid dimension 0, e.g. Maximum grid dimensions: 2147483647, 65535, 65535 for 48 GB A40 GPU
        chunk_size (int): chunk size for reading sparse pixels file
        sparse_cuda_dict (dict): sparse cuda peaks dictionary containing rows, cols, intensities, nnzs, nnzs_sum, dty_indices, dtys, rots, nr_rot_per_dty
        cuda_peakfile (str): defaults to sparse_cuda_filter.h5 with prefiltered=True,
            sparse_cuda.h5 otherwise. An explicit filename takes precedence.
        prefiltered (bool): reuse matching filtered pixels or filter and cache them.
            False forces filtering. Supplying sparse_cuda_dict bypasses file loading.
        f2scan (bool): data collected by f2scan macro or not
        twin_recon (bool): consider the hkls_weight or not
        max_points_per_iter (int): maximum parent candidates per tolerance combination; also limits seed points in final runs
        niter_for_last_run (int): number of iterations to try fwd_recon_last_run
        plot_flag (bool): flag to plot the DS grain map
        verbose (int): 0, 1 or 2, verbose level
    Returns:
        DS (dict): reconstructed grain map, contain 'U', 'B', 'labels', 'completeness', 'intensity', 'nuniq', 'ipf_x', 'ipf_y', 'ipf_z', 'phase_ids', 'UB', 'UBI', 'unitcell'
    """
    merge_flag, tomo_options = _merge_settings(merge_flag)
    if int(max_points_per_iter) != max_points_per_iter or max_points_per_iter < 1:
        raise ValueError("max_points_per_iter must be a positive integer")
    max_points_per_iter = int(max_points_per_iter)
    try:
        import ImageD11.grain
        import ImageD11.indexing
        import ImageD11.columnfile
        from ImageD11.peakselect import select_ring_peaks_by_intensity
        import ImageD11.nbGui.nb_utils as utils
    except Exception as e:
        print("Import error: {}".format(e))
    
    ds = ImageD11.sinograms.dataset.load(dset_file)
    if verbose >= 2:
        logging.info('Loading par file:')
        logging.info(ds.parfile)
    pars = ImageD11.parameters.read_par_file(ds.parfile)
    p = pars_conversion.convert_ImageD11pars2p(pars)
    # load phases from parameter file
    ds.phases = ds.get_phases_from_disk()
    ds.phases.unitcells
    ucell = ds.phases.unitcells[phase_str]
    crystal_system = cuda_forward_calc.get_crystal_system_from_spacegroup(ucell.spacegroup)
    if voxel_size is None:
        voxel_size = ds.ystep     # [um/pixel]
    if verbose >= 2:
        logging.info("The voxel size of the reconstruction will be {} um".format(voxel_size))
    
    # load the mask
    if sample_mask_file is None:
        sample_mask_file = os.path.join(ds.analysispath, 'sample_mask.edf') # make sure it is an absolute path
    elif not os.path.isabs(sample_mask_file):
        sample_mask_file = os.path.join(ds.analysispath, sample_mask_file) # make sure it is an absolute path
    if verbose >= 0:
        logging.info("Loading sample mask from {}".format(sample_mask_file))
    # read sample mask and estimate the sample maximum radius
    mask = fabio.open(sample_mask_file).data
    mask = np.rot90(mask) # needs 90 deg rotation to match reconstructed map
    mask_ind = np.argwhere(mask)
    if is_um_by_default:
        Rmax = voxel_size/1000*np.sqrt(np.sum((np.max(mask_ind, axis=0) - np.min(mask_ind, axis=0))**2))/2 # sample radius [mm] 
    else:
        Rmax = voxel_size*np.sqrt(np.sum((np.max(mask_ind, axis=0) - np.min(mask_ind, axis=0))**2))/2 # sample radius [mm]
    print('Sample mask dimension is {}'.format(mask.shape))

    # automatically to load the last *DS.h5
    if DS is None:
        DS_tempI_file = os.path.join(ds.analysispath, 'DS_tempI_{}.h5'.format(phase_str))
        if os.path.exists(DS_tempI_file):
            DS = io.read_h5_file(DS_tempI_file)
            print("{} has been loaded as starting point ...".format(DS_tempI_file))
        else:
            print("{} not found; Start from scratch ...".format(DS_tempI_file))
    else:
        print("Note: I did not check any existing *DS_tempI.h5 for autoloading because I will use the input DS to start")
    
    if DS is not None:
        # also update voxel_lis columns corresponding to completeness and int_corr
        assert 'completeness' in DS.keys(), "DS keys must contain completeness"
        assert 'intensity' in DS.keys(), "DS keys must contain intensity"

    # estimate ds_max
    ttheta = np.arctan(np.sqrt((p['detysize']/2*p['pixelysize'])**2 + (p['detzsize']/2*p['pixelzsize'])**2) / p['Lsam2det']) # maximum two-theta [rad]    
    if dsmax is None:
        dsmax = 2*np.sin(ttheta/2)/p['wavelength']
    if verbose >= 2:
        logging.info("Got crystal_system of {} for {}".format(crystal_system, phase_str))
        logging.info("Estimated maximum two-theta = {} deg, I will use dsmax = {} A^-1".format(np.degrees(ttheta), dsmax))
        logging.info('Loading hkl from {} unitcell'.format(phase_str))

    # load and filter cf_2d
    if cf_strong is None:
        if cf_4d_flag:
            cf = ds.get_cf_4d()
        else:
            cf = ds.get_cf_2d()
        ds.update_colfile_pars(cf)
        cf_strong = select_ring_peaks_by_intensity(cf, frac=cf_strong_frac, dsmax=dsmax+1*cf_strong_dstol, dstol=cf_strong_dstol, ucell=ucell, doplot=None)
        
    # read sparse file and convert to cuda-compatible peaks
    if sparse_cuda_dict is None:
        cuda_peakfile = _recon_peakfile(cuda_peakfile, prefiltered)
        sparse_cuda_dict = cuda_sparse_pixel.auto_load_and_filter_sparse_cuda(dset_file, phase_str, dsmin=dsmin, dsmax=dsmax, ds_tol=ds_tol, thres_int=thres_int, y0=y0,
                                                     is_um_by_default=is_um_by_default, cuda_peakfile=cuda_peakfile, chunk_size=chunk_size,
                                                     f2scan=f2scan, prefiltered=prefiltered, verbose=verbose)
    
    sparse_cuda_dict = _prepare_indexing_sparse(sparse_cuda_dict, tomo_options, is_um_by_default, verbose)
    if verbose >= 2:
        size_bytes = io.deep_getsizeof(sparse_cuda_dict)
        logging.info("sparse_cuda_dict has a size of {} GB".format(size_bytes/(1024**3)))
    
    # generate global OR
    if OR is None:
        OR = ori_discretize_mtex(ucell.spacegroup, plot_flag=False, verbose=verbose)
    if verbose >= 2:
        logging.info("Number of global discretized orientations is {} for space group no. {}, crystal system of {}".format(OR['len'], ucell.spacegroup, crystal_system))

    # estimate number of grains
    if SF_normalized is None:
        try:
            hkls, hkls_sf = cuda_forward_comp.get_SF_normalized_from_cf(cf_strong, ucell, dsmax = dsmax)
        except Exception as e:
            logging.error("Failed to compute hkls_sf: {}".format(e))
            logging.info("I am going to roughly estimate the structure factor")
            _, hkls = forward_model.get_hkls(ucell, dsmax = dsmax, verbose = verbose)
            hkls_sf = np.array(hkls.shape[0], dtype='float')
            for i,hkl in enumerate(hkls):
                hkls_sf[i] = 1 / (hkl[0]**2 + hkl[1]**2 + hkl[2]**2)
            hkls_sf = hkls_sf/max(hkls_sf)*100
    else:
        ucell.makerings(dsmax+0.1)
        hkls, hkls_sf = cuda_forward_comp.get_SF_normalized_from_cf(None, ucell=ucell, dsmax=dsmax, SF_normalized=SF_normalized, verbose=verbose)
    print("Estimated number of grains: {} if you input cf_2d_strong; {} if you input cf_4d_strong".format(cf_strong.nrows/(hkls.shape[0]*ds.dty.shape[0]), cf_strong.nrows/(hkls.shape[0])))

    # prepare inputs for ImageD11.indexing.indexer_from_colfile_and_ucell
    hkl_tols = np.asarray(hkl_tols, dtype = 'float')
    fracs = np.asarray(fracs, dtype = 'float')
    cosine_tol = np.cos(np.radians(90 - ds.ostep))
    if 'cell__a' in pars.parameters.keys():
        indexer = ImageD11.indexing.indexer_from_colfile(cf_strong)
    else:
        # new pars format
        indexer = ImageD11.indexing.indexer_from_colfile_and_ucell(cf_strong, ucell=ucell)
    # USER: set a tolerance in d-space (for assigning peaks to powder rings)
    indexer.ds_tol = ds_tol
    # change the log level so we can see what the ring assigments look like
    ImageD11.indexing.loglevel = 1
    # assign peaks to powder rings
    indexer.assigntorings()
    if plot_flag:
        fig, ax = plt.subplots(layout='constrained', figsize=(9,5))
        # indexer.ra is the ring assignments
        ax.scatter(cf_strong.ds, cf_strong.eta, c=indexer.ra, cmap='tab20', s=1)
        ax.plot( ucell.ringds, [0,]*len(ucell.ringds), '|', ms=90, c="red")
        ax.set_xlim(cf_strong.ds.min()-0.05, cf_strong.ds.max()+0.05)
        ax.set_xlabel("d-star")
        ax.set_ylabel("eta")
        plt.show()

    run_times = []
    U_rest = np.empty((0, 3, 3))
    U_tested = np.empty((0, 3, 3))
    for hkl_tol in hkl_tols:
        for frac in fracs:
            grains, indexer = utils.do_index(cf=cf_strong, unitcell=ucell, dstol=ds_tol,
                                forgen=rings_for_gen, foridx=rings_for_scoring,
                                hkl_tols=[hkl_tol], fracs=[frac], cosine_tol=cosine_tol, max_grains=1000)
            U_generated = np.asarray([g.U for g in grains]).reshape(-1, 3, 3)
            U_rest = _remaining_indexer_orientations(np.concatenate((U_rest, U_generated)), U_tested)
            logging.info("hkl_tol={}, frac={}: {} untested candidates".format(hkl_tol, frac, len(U_rest)))
            if len(U_rest) == 0:
                continue
            U_selected = U_rest[:max_points_per_iter]
            for i in range(0, len(U_selected), chunk_size_for_recon):
                U_match = U_selected[i:i + chunk_size_for_recon]
                # iterative reconstruction
                start = time.perf_counter()
                # generate candidates
                OR_all_candidates = ori_local_sampling_for_U_list(U_match, nr=OR_nr, gridsize=OR_gridsize, chunk_size=U_match.shape[0])
                
                nr_Us = OR_all_candidates['len']
                max_iter = int(np.ceil(nr_Us / chunk_size_for_recon))
                if verbose >= 0:
                    logging.info("Computing chunk {} with {} candidates, got {} local sampled orientations in total to be computed in {} iterations.".format(i, U_match.shape[0], nr_Us, max_iter))
                for k in range(max_iter):
                    if verbose >= 0:
                        logging.info("***************** Iter no. {} / {} *****************".format(k, max_iter))
                    start_idx = k * chunk_size_for_recon
                    end_idx = min((k + 1) * chunk_size_for_recon, nr_Us)
                    Us_test = OR_all_candidates['U'][start_idx:end_idx,:,:]

                    if sparse_cuda_dict['rows'].shape[0] > 2e8 and mask.shape[1] > 500:
                        # hard coded parameters
                        coarse_step = min(20, int(mask.shape[1]/50))
                        min_coarse_comp = 0.3
                        min_matched_reflections = 10
                        tile_size = (mask.shape[1] + 1) // 2
                        region_half_size = 20
                        #target_nr_voxels = int(100000/np.sqrt(sparse_cuda_dict['rows'].shape[0]/2e8)) # approximate to 300*300 pixels
                        #region_half_size = max(15, int((np.sqrt(target_nr_voxels) - 1)/2))                  # half size of the bounding box around the seeding voxel
                        
                        sample_mask = np.asarray(mask, dtype=bool)
                        if sample_mask.ndim == 2:
                            sample_mask = sample_mask[np.newaxis, :, :]
                        voxel_mask_coarse = np.zeros_like(sample_mask, dtype=bool)
                        voxel_mask_coarse[:, ::coarse_step, ::coarse_step] = (sample_mask[:, ::coarse_step, ::coarse_step])
                        # find out the diffraction position
                        if np.any(voxel_mask_coarse):
                            DS, coarse_result = cuda_forward_comp.ds_fwd_voxel(dset_file, phase_str, Us_test, DS=DS, dsmax = dsmax, tol_pixel=tol_pixel, hkls_sf=hkls_sf, y0=y0,
                                                                       voxel_size=voxel_size, voxel_mask = voxel_mask_coarse, is_um_by_default=is_um_by_default,
                                                                       sparse_cuda_dict=sparse_cuda_dict, intensity_drop_off=intensity_drop_off,
                                                                       sample_mask_file = sample_mask_file, f2scan=f2scan, twin_recon=twin_recon, verbose=verbose)
                        else:
                            coarse_result = None
                        voxel_mask = np.zeros_like(sample_mask, dtype=bool)
                        seeds = []
                        if coarse_result is not None and len(coarse_result):
                            completeness = np.full(len(coarse_result), -np.inf)
                            valid = (np.isfinite(coarse_result[:, 5]) & np.isfinite(coarse_result[:, 6]) & (coarse_result[:, 5] > 0))
                            completeness[valid] = (coarse_result[valid, 6] / coarse_result[valid, 5])
                            candidates = np.flatnonzero((completeness >= min_coarse_comp) & (coarse_result[:, 6] >= min_matched_reflections))
                            order = candidates[np.argsort(-completeness[candidates])]
                            for row_index in order:
                                seed = coarse_result[row_index, [2, 1, 0]].astype(int)
                                z, y, x = seed
                                if voxel_mask[z, y, x]:
                                    continue
                                seeds.append(seed)
                                y_start = max(0, y - region_half_size)
                                y_stop = min(sample_mask.shape[1], y + region_half_size + 1)
                                x_start = max(0, x - region_half_size)
                                x_stop = min(sample_mask.shape[2], x + region_half_size + 1)
                                voxel_mask[z, y_start:y_stop, x_start:x_stop] = True      
                            voxel_mask &= sample_mask

                        if not np.any(voxel_mask):
                            logging.info("No reliable coarse region found; using the full sample mask.")
                            voxel_mask = sample_mask.copy()
                        logging.info("Selected {} coarse seeds covering {} voxels.".format(len(seeds), np.count_nonzero(voxel_mask)))

                        # reconstruction with specificied voxel mask
                        tile_mask = np.zeros_like(sample_mask, dtype=bool)
                        for z in range(sample_mask.shape[0]):
                            for y_start in range(0, sample_mask.shape[1], tile_size):
                                y_stop = min(y_start + tile_size, sample_mask.shape[1])
                                for x_start in range(0, sample_mask.shape[2], tile_size):
                                    x_stop = min(x_start + tile_size, sample_mask.shape[2])
                                    region = (slice(z, z + 1),slice(y_start, y_stop),slice(x_start, x_stop))
                                    if not np.any(voxel_mask[region]):
                                        continue
                                    tile_mask[region] = voxel_mask[region]
                                    DS, tile_result = cuda_forward_comp.ds_fwd_voxel(dset_file, phase_str, Us_test, DS=DS,
                                                                        voxel_size=voxel_size, dsmax=dsmax, tol_pixel=tol_pixel, hkls_sf=hkls_sf,
                                                                        y0=y0, is_um_by_default=is_um_by_default,
                                                                        sparse_cuda_dict=sparse_cuda_dict,
                                                                        intensity_drop_off=intensity_drop_off,
                                                                        sample_mask_file=sample_mask_file,
                                                                        voxel_mask=tile_mask,
                                                                        f2scan=f2scan, twin_recon=twin_recon, verbose=verbose)
                                    tile_mask[region] = False
                    else:
                        DS, fwd_voxel = cuda_forward_comp.ds_fwd_voxel(dset_file, phase_str, Us_test, DS=DS, dsmax = dsmax, tol_pixel=tol_pixel, hkls_sf=hkls_sf, y0=y0,
                                                                   voxel_size=voxel_size, voxel_mask = None, is_um_by_default=is_um_by_default,
                                                                   sparse_cuda_dict=sparse_cuda_dict, intensity_drop_off=intensity_drop_off,
                                                                   sample_mask_file = sample_mask_file, f2scan=f2scan, twin_recon=twin_recon, verbose=verbose)
                U_tested = np.concatenate((U_tested, U_match))
                U_rest = _remaining_indexer_orientations(U_rest, U_match)
                if verbose >= 0:
                    ind_mask = np.where(DS['mask'])
                    nr_total = np.count_nonzero(DS['mask'])
                    if nr_total > 0:
                        comp_loss = 1.0 - np.nansum(DS['completeness'][ind_mask], dtype=np.float64)/nr_total
                        int_corr_mean = np.nansum(DS['intensity'][ind_mask], dtype=np.float64)/nr_total
                        logging.info("*********************************** comp_loss = {} *********************************************".format(comp_loss))
                        logging.info("*********************************** int_corr_mean = {} *********************************************".format(int_corr_mean))

                # save temporary output
                end = time.perf_counter()
                run_times.append(end-start)
                logging.info("Total execution time: {:.4f} seconds for iteration {}".format(end - start, i))
                try:
                    _, DS = convert_DS2tensor_map(DS, ucell, phase_id=phase_id, voxel_size = voxel_size, merge_flag=merge_flag, min_misori=min_misori, plot_flag=plot_flag)            
                except Exception as e:
                    print("Failed to save temporary result: {}".format(e))
                try:
                    outname = os.path.join(ds.analysispath, 'DS_tempI_{}.h5'.format(phase_str))
                    io.delete_file_if_exists(outname)
                    with h5py.File(outname, 'w') as hout:
                        for key, value in DS.items():
                            if not isinstance(value, dict):
                                hout.create_dataset(key, data = value)
                        hout.create_dataset('recon_para/minComp', data = minComp)
                        hout.create_dataset('recon_para/hkl_tols', data = hkl_tols)
                        hout.create_dataset('recon_para/fracs', data = fracs)
                        hout.create_dataset('recon_para/rings_for_gen', data = rings_for_gen)
                        hout.create_dataset('recon_para/rings_for_scoring', data = rings_for_scoring)
                        hout.create_dataset('recon_para/run_time_in_seconds', data = end-start)
                        hout.create_dataset('recon_para/y0', data = y0)
                        hout.create_dataset('recon_para/phase_str', data=phase_str.encode('utf-8'))
                        hout.create_dataset('recon_para/dsmax', data = dsmax)
                    print('Done with saving DS to a temporary file: {}'.format(outname))                
                except Exception as e:
                    print("Failed to save temporary result: {}".format(e))

    U_rest = _remaining_indexer_orientations(np.concatenate((np.asarray(OR['U']).reshape(-1, 3, 3), U_rest)),U_tested)
    OR_rest = {'U': U_rest, 'len': len(U_rest)}

    # try the last run by putting seeding points in the region constituting the lowest thres_comp_frac of total voxels
    seed_history = _SeedHistory()
    try:
        dmin = max(int(mask.shape[0]/20), 3)
        logging.info("**********************************************************************")
        logging.info("**********************************************************************")
        logging.info("I am asked to run {} times with fwd_recon_last_run".format(niter_for_last_run))
        for i in range(niter_for_last_run):
            seed_history.final_iteration = i
            if OR_rest['len'] == 0:
                logging.info("No remaining orientations; skipping the final runs.")
                break
            start = time.perf_counter()
            DS = fwd_recon_last_run(dset_file, phase_str, DS=DS, pxy=seed_history, thres_comp_frac = thres_comp_frac, sample_mask_file = sample_mask_file, phase_id = phase_id, voxel_size = voxel_size, dsmin = dsmin, dsmax = dsmax,
                            y0 = y0, is_um_by_default = is_um_by_default, tol_pixel = tol_pixel, OR = OR_rest, dmin = dmin, minComp = minComp, chunk_size_for_recon = chunk_size_for_recon, max_points_per_iter = max_points_per_iter, hkls_sf = hkls_sf,
                            intensity_drop_off = intensity_drop_off, Nr_to_select = Nr_to_select, merge_flag = merge_flag, min_misori = min_misori, OR_nr = OR_nr, OR_gridsize = OR_gridsize,
                            max_grid_dim = max_grid_dim, chunk_size = chunk_size, sparse_cuda_dict = sparse_cuda_dict, cuda_peakfile = cuda_peakfile, f2scan=f2scan, twin_recon = twin_recon,
                            prefiltered=prefiltered, ds_tol=ds_tol, plot_flag = plot_flag, verbose=verbose, regional_tile_size=None)
            end = time.perf_counter()
            try:
                outname = os.path.join(ds.analysispath, 'DS_tempI_{}.h5'.format(phase_str))
                io.delete_file_if_exists(outname)
                with h5py.File(outname, 'w') as hout:
                    for key, value in DS.items():
                        if not isinstance(value, dict):
                            hout.create_dataset(key, data = value)
                    seed_history.save(hout)
                    hout.create_dataset('recon_para/minComp', data = minComp)
                    hout.create_dataset('recon_para/hkl_tols', data = hkl_tols)
                    hout.create_dataset('recon_para/fracs', data = fracs)
                    hout.create_dataset('recon_para/rings_for_gen', data = rings_for_gen)
                    hout.create_dataset('recon_para/rings_for_scoring', data = rings_for_scoring)
                    hout.create_dataset('recon_para/run_time_in_seconds', data = end-start)
                    hout.create_dataset('recon_para/y0', data = y0)
                    hout.create_dataset('recon_para/phase_str', data=phase_str.encode('utf-8'))
                    hout.create_dataset('recon_para/dsmax', data = dsmax)                    
                print('Done with saving DS to a temporary file: {}'.format(outname))
            except Exception as e:
                print("Failed to save temporary result: {}".format(e))
    except Exception as e:
        print("Failed to try the last run: {}".format(e))
        
    # save the final output
    try:
        tensor_map, DS = _final_grainmap(DS, ucell, phase_id, voxel_size, min_misori, plot_flag, tomo_options,
                                          dset_file, phase_str, sparse_cuda_dict, y0, is_um_by_default,
                                          dsmax, SF_normalized, max_grid_dim, verbose, minComp, tol_pixel,
                                          f2scan, twin_recon, hkls, hkls_sf)
        h5name_tensor_map = os.path.join(ds.analysispath, ds.dsname + '_fwdI_tmap_' + phase_str + '.h5')
        h5name_DS = os.path.join(ds.analysispath, ds.dsname + '_fwdI_DS.h5')
        
        # save tensor_map
        io.delete_file_if_exists(h5name_tensor_map)
        tensor_map.to_h5(h5name_tensor_map)
        print("...now saved")
        
        # save DS
        io.delete_file_if_exists(h5name_DS)
        with h5py.File(h5name_DS, 'w') as hout:
            for key, value in DS.items():
                if not isinstance(value, dict):
                    hout.create_dataset(key, data = value)
            seed_history.save(hout)
            hout.create_dataset('recon_para/minComp', data = minComp)
            hout.create_dataset('recon_para/hkl_tols', data = hkl_tols)
            hout.create_dataset('recon_para/fracs', data = fracs)
            hout.create_dataset('recon_para/rings_for_gen', data = rings_for_gen)
            hout.create_dataset('recon_para/rings_for_scoring', data = rings_for_scoring)
            hout.create_dataset('recon_para/run_time_in_seconds', data = np.sum(run_times))
            hout.create_dataset('recon_para/y0', data = y0)
            hout.create_dataset('recon_para/phase_str', data=phase_str.encode('utf-8'))
            hout.create_dataset('recon_para/dsmax', data = dsmax)
        print("...now saved")
    except Exception as e:
        if tomo_options is not None:
            raise
        print("Failed to convert and save: {}".format(e))
    return DS


class run_fwd_recon_indexer:
    """
    run fwd_recon_indexer for reconstructing s3DXRD map
    """
    def __init__(self, wkdir, phase_str=None, cf_4d_flag = True, cf_strong_frac = 0.99, cf_strong_dstol = 0.004, hkl_tols = [0.01, 0.02, 0.03, 0.04], fracs = [0.9, 0.7],
                 rings_for_gen = [0, 1, 2, 3], rings_for_scoring = [0, 1, 2, 3, 4, 5], dsmin=None, dsmax=None, y0=0, is_um_by_default=True,
                 phase_id=0, minComp=0.45, use_cluster=True, cpu_memory=350, script_name="fwd_recon_I_slurm.sh", **kwargs):
        """
        Args:
            wkdir (str): working directory containing the dataset h5 file
            phase_str (str): phase name
            cf_4d_flag (bool): True for using cf_4d; False for using cf_2d
            cf_strong_frac (float): accumulated fraction of peak intensities for filtering [-]
            cf_strong_dstol (float): ds tolerance around theoritical ds values for filtering [angstrom^-1]
            hkl_tols (list): list of hkl tolerances for ImageD11.indexing
            fracs (list): list of fractions of expected number of peaks for ImageD11.indexing
            rings_for_gen (list): list of rings number for generating UBI candidates
            rings_for_scoring (list): list of rings number for scoring UBI candidates
            dsmin (float): minimum d-star [angstrom^-1]
            dsmax (float): maximum d-start [angstrom^-1]
            y0 (float): shift of center-of-rotation in microns
            is_um_by_default (bool): flag of y0 unit in um
            phase_id (int): 0, 1, 2, empty is -1
            minComp (float): minimum completeness value, 0.45 by default
            use_cluster (bool): send the job to slurm cluster by default
            cpu_memory (int): cpu memory size in GB, 350 GB by default
            script_name (str): Name of the SLURM script file
            **kwargs (dict): other optional input arguments
        """
        # get the essential input arguments
        self.wkdir = wkdir
        files = os.listdir(wkdir)
        h5_files = [f for f in files if "_dataset.h5" in f]
        if len(h5_files) > 0:
            dset_file = os.path.join(self.wkdir, h5_files[0])
            print("Found dataset file: {}".format(dset_file))
            ds = ImageD11.sinograms.dataset.load(dset_file)
            ds.phases = ds.get_phases_from_disk()
            print("Got the following phases:")
            print(ds.phases.unitcells)
            if phase_str is None:
                print("I got None for phase_str, so I will take the first phase as the target by default ...")
                for i, key in enumerate(ds.phases.unitcells.keys()):
                    if i==0:
                        phase_str = key
            print("Selected {} for calculation".format(phase_str))
            self.dset_file = dset_file
            self.phase_str = phase_str
        else:
            raise ValueError("Cannot find any *_dataset.h5 files in {}".format(wkdir))
        self.cf_4d_flag = cf_4d_flag
        self.cf_strong_frac = cf_strong_frac
        self.cf_strong_dstol = cf_strong_dstol                                                            
        self.hkl_tols = hkl_tols
        self.fracs = fracs
        self.rings_for_gen = rings_for_gen
        self.rings_for_scoring = rings_for_scoring
        self.dsmin = dsmin
        self.dsmax = dsmax
        self.y0 = y0
        self.is_um_by_default = is_um_by_default
        self.phase_id = phase_id
        self.minComp = minComp
        self.use_cluster = use_cluster
        self.cpu_memory = cpu_memory
        self.script_name = script_name
        # get other optional input arguments
        prefiltered = kwargs.get("prefiltered", True)
        self.args = {
        "cf_strong": kwargs.get("cf_strong", None),
        "DS": kwargs.get("DS", None),                                       # DS (dict): dictionary grain map, contain 'U', 'B', 'labels', 'completeness', 'intensity'
        "sample_mask_file": kwargs.get("sample_mask_file", None),           # sample_mask_file (str): Sample mask filename excluding the analysis path, default looking for sample_mask.edf
        "voxel_size": kwargs.get("voxel_size", None),                       # voxel_size (float): voxel size for reconstruction, default is the same as ds.ystep [um]
        "tol_pixel": kwargs.get("tol_pixel", 0.5),                          # tol_pixel (float): tolerance for pixel position difference to be accepted as matched
        "thres_comp_frac": kwargs.get("thres_comp_frac", 0.2),              # thres_comp_frac (float): fraction of completeness voxels to find the critical completeness value, 0.2 by default
        "SF_normalized": kwargs.get("SF_normalized", None),                 # normalized structure factor for each hkl family
        "ds_tol": kwargs.get("ds_tol", 0.005),                              # ds_tol to filter sparse pixels
        "thres_int": kwargs.get("thres_int", None),                         # intensity threshold
        "OR": kwargs.get("OR", None),                                       # OR (dict): orientation list
        "chunk_size_for_recon": kwargs.get("chunk_size_for_recon", 512),    # chunk size of orientations calling cuda_forward_comp.ds_fwd_voxel, 1024 maximum
        "intensity_drop_off": kwargs.get("intensity_drop_off", 0.99),       # intensity_drop_off (float): intensity drop-off value to control the indexing together with the completeness
        "Nr_to_select": kwargs.get("Nr_to_select", 500),                    # Nr_to_select (int): number of the top orientation to be selected as candidates, 500 by default
        "merge_flag": kwargs.get("merge_flag", False),                      # merge_flag (bool): flag for merging voxels with similar orientation to update grain labels
        "max_points_per_iter": kwargs.get("max_points_per_iter", 200),      # max_points_per_iter (int): maximum number of seed points allowed for each iteration
        "min_misori": kwargs.get("min_misori", 3.0),                        # min_misori (float): minimum misorientation to identify different grains [deg]
        "OR_nr": kwargs.get("OR_nr", 8),                                    # OR_nr (int): nr input for ori_local_sampling, 8 by default to give 730 orientations
        "OR_gridsize": kwargs.get("OR_gridsize", 0.002),                    # OR_gridsize (float): gridsize input for ori_local_sampling, 0.002 by default
        "max_grid_dim": kwargs.get("max_grid_dim", 2e9),                    # max_grid_dim (int): maximum grid dimension 0, e.g. Maximum grid dimensions: 2147483647, 65535, 65535 for 48 GB A40 GPU
        "chunk_size": kwargs.get("chunk_size", 50),                         # chunk_size (int): chunk size for reading sparse pixels file
        "cuda_peakfile": _recon_peakfile(kwargs.get("cuda_peakfile"), prefiltered),
        "prefiltered": prefiltered,
        "f2scan": kwargs.get("f2scan", False),                              # f2scan (bool): data collected by f2scan macro or not
        "twin_recon": kwargs.get("twin_recon", False),                      # twin_recon (bool): consider the hkls_weight or not
        "plot_flag": kwargs.get("plot_flag", False),                        # plot_flag (bool): flag to plot the DS grain map
        "niter_for_last_run": kwargs.get("niter_for_last_run", 1),          # number of iterations to try fwd_recon_last_run
        "verbose": kwargs.get("verbose", 0)                                 # verbose (int): 0, 1 or 2, verbose level
        }

    def generate_slurm_script(self):
        """
        Generate a SLURM submission script to run `cuda_forward_recon.fwd_recon`.
        Args:
            self
        Returns:
            str: Path to the generated SLURM script.
        """
        slurm_folder = os.path.join(self.wkdir, 'slurm_fwd_recon')
        if not os.path.exists(slurm_folder):
            os.makedirs(slurm_folder)
        id11_code_path = forward_projector.get_ImageD11_code_path()
    
        bash_script_path = os.path.join(slurm_folder, self.script_name)
        outfile_path = os.path.join(slurm_folder, "fwd_recon_I_slurm_%A_%a.out")
        errfile_path = os.path.join(slurm_folder, "fwd_recon_I_slurm_%A_%a.err")
        #log_path = os.path.join(slurm_folder, "fwd_recon_I_slurm")
        
        bash_script_string = """#!/bin/bash
#SBATCH --job-name=cuda_fwd_recon_I
#SBATCH --output={outfile_path}
#SBATCH --error={errfile_path}
#SBATCH --partition=low-gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1 --cpus-per-task=24 --ntasks-per-node=1
#SBATCH --mem={cpu_memory}G
#SBATCH --time=48:00:00

module load jupyter-slurm/2025.04.5
# Change to the code directory
cd {cuda_dir}
echo "===== JOB START ====="
date

echo "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH={id11_code_path}"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH={id11_code_path}
export PYTHONPATH={id11_code_path}
python3 -c "import numpy as np; \
from ImageD11.forward_model import cuda_forward_recon; \
cuda_forward_recon.fwd_recon_indexer(dset_file='{dset_file}', phase_str='{phase_str}', \
dsmin={dsmin}, dsmax={dsmax}, y0={y0}, is_um_by_default={is_um_by_default}, cf_4d_flag={cf_4d_flag}, cf_strong_frac={cf_strong_frac}, cf_strong_dstol={cf_strong_dstol}, \
hkl_tols={hkl_tols}, fracs={fracs}, rings_for_gen={rings_for_gen}, rings_for_scoring={rings_for_scoring}, phase_id={phase_id}, minComp={minComp}, **{args});"
echo "===== JOB END ====="
date""".format(
            outfile_path=outfile_path,
            errfile_path=errfile_path,
            cpu_memory=self.cpu_memory,
            cuda_dir=os.path.join(id11_code_path, 'ImageD11', 'forward_model'),
            #log_path=log_path,
            id11_code_path=id11_code_path,
            dset_file=self.dset_file,
            phase_str=self.phase_str,
            dsmin=self.dsmin,
            dsmax=self.dsmax,
            cf_4d_flag=self.cf_4d_flag,
            y0=self.y0,
            is_um_by_default=self.is_um_by_default,
            cf_strong_frac=self.cf_strong_frac,
            cf_strong_dstol=self.cf_strong_dstol,
            hkl_tols=self.hkl_tols,
            fracs=self.fracs,
            rings_for_gen=self.rings_for_gen,
            rings_for_scoring=self.rings_for_scoring,
            phase_id=self.phase_id,
            minComp=self.minComp,
            args=self.args
        )
        with open(bash_script_path, "w") as f:
            f.writelines(bash_script_string)
            
        print("Done with writing bash script in", bash_script_path)
        return bash_script_path

    def run(self):
        """
        run the job on cluster or on local gpu computer
        """
        if self.use_cluster:
            bash_script_path = self.generate_slurm_script()
            if not os.path.exists(bash_script_path):
                raise IOError("Bash script not found!")
            submit_command = "sbatch {}".format(bash_script_path)
            sbatch_submit_result = subprocess.run(
                    submit_command, capture_output=True, shell=True
                ).stdout.decode("utf-8")
            print("Submitted {} SLURM jobs for cuda_forward_recon.fwd_recon computation.".format(bash_script_path))
            print(sbatch_submit_result.replace("\n", ""))
        else:
            fwd_recon_indexer(self.dset_file, self.phase_str, cf_4d_flag = self.cf_4d_flag, cf_strong_frac = self.cf_strong_frac, cf_strong_dstol = self.cf_strong_dstol,
                                hkl_tols = self.hkl_tols, fracs = self.fracs, rings_for_gen = self.rings_for_gen, rings_for_scoring = self.rings_for_scoring,
                                dsmin = self.dsmin, dsmax = self.dsmax, y0 = self.y0, is_um_by_default = self.is_um_by_default, phase_id = self.phase_id,
                                minComp = self.minComp, **self.args)


# The notebook refers to the indexer route as I.
fwd_recon_I = fwd_recon_indexer
run_fwd_recon_I = run_fwd_recon_indexer


if __name__ == "__main__":
    # Create an ArgumentParser object
    parser = argparse.ArgumentParser()

    # Add command-line options
    # normally herewith essential inputs
    parser.add_argument('--directory', '-d', default=os.getcwd(), help='Processing directory containing dataset file ')
    parser.add_argument('--phase_str', '-p', default=None, help='Phase string defined in the grain map ')
    parser.add_argument('--ds_min', '-dmi', default=None, help='Minimum ds value to consider in the calculation')
    parser.add_argument('--ds_max','-dm', default=None, help='Maximum ds value to consider in the calculation ')
    parser.add_argument('--y0', '-y', default=0.0, help='y0 value ')
    parser.add_argument('--is_um_by_default', '-um', default=1, help='is_um_by_default flag ')
    parser.add_argument('--method', '-m', default=0, help='method options: 0 for fwd_recon_G; 1 for fwd_recon ')

    # more like optional arguments
    parser.add_argument('--voxel_size', default=None, help='Voxel size of the reconstruction in (um) ')
    parser.add_argument('--sample_mask_file', default="sample_mask.edf", help='Sample mask filename excluding the analysis path, default looking for sample_mask.edf ')
    parser.add_argument('--SF_normalized', default=None, help='Normalized structure factor for each hkl family sorted by d-star ')

    parser.add_argument('--tol_pixel', default=0.5, help='Tolerance of pixel different for completeness intersection ')
    parser.add_argument('--thres_comp_frac', default=0.2, help='fraction of completeness voxels to find the critical completeness value, 0.2 by default ')
    parser.add_argument('--dmin_max', default=50, help='Maximum dmin of the minimum acceptable distance for generating seeding points ')
    parser.add_argument('--dmin_min', default=5, help='Minimum dmin of the minimum acceptable distance for generating seeding points ')
    parser.add_argument('--dmin_nr', default=5, help='Number of dmin elements for generating seeding points ')
    parser.add_argument('--phase_id', default=0, help='Phase ID: 0, 1, 2, ..., 0 by default while empty is -1 ')
    parser.add_argument('--max_points_per_iter', default=200, help='max_points_per_iter, maximum number of allowed seeding points, 500 by default ')   

    # specifically for fwd_recon_G
    parser.add_argument('--cf_4d_flag', default=0, help='cf_4d_flag, 1 for cf_4d, 0 for cf_2d ')
    parser.add_argument('--cf_strong_frac', default=0.99, help='cf_strong_frac ')
    parser.add_argument('--cf_strong_dstol', default=0.004, help='cf_strong_dstol in angstrom^-1 ')
    parser.add_argument('--tol_comp', default=0.65, help='Minimum tolerance completeness for saying matched G-vectors ')
    parser.add_argument('--tol_angle', default=1.5, help='Maximum tolerance angle for saying matched G-vectors ')
    
    parser.add_argument('--minComp', default=0.5, help='Minimum completeness to be considered as orientation candidates ')
    parser.add_argument('--TrustComp', default=0.95, help='Below which the voxels will be considered as active mask for generating seeding points ')
    parser.add_argument('--chunk_size_for_recon', default=512, help='chunk size of orientations calling cuda_forward_comp.ds_fwd_voxel, 1024 maximum ')
    regional_options = parser.add_mutually_exclusive_group()
    regional_options.add_argument('--regional_tile_size', type=int, help='Adaptive regional tile width in voxels (default: 16)')
    regional_options.add_argument('--fixed_region', dest='regional_tile_size', action='store_const', const=None, help='Use the fixed regional search box')
    parser.set_defaults(regional_tile_size=regional_indexing.DEFAULT_REGIONAL_TILE_SIZE)

    parser.add_argument('--intensity_drop_off', default=0.99, help='intensity drop-off value to control the indexing together with the completeness, two small would result in missing reconstructing grains ')
    parser.add_argument('--Nr_to_select', default=500, help='number of the top orientation to be selected as candidates, 500 by default ')
    parser.add_argument('--OR_nr', default=8, help='nr input for ori_local_sampling, 8 by default ')
    parser.add_argument('--OR_gridsize', default=0.002, help='gridsize input for ori_local_sampling, 0.002 by default ')
    parser.add_argument('--min_misori', default=3.0, help='Minimum misorientation to distinguish grains, 3.0 deg by default ')
    
    parser.add_argument('--int_factor', default=100.0, help='Intensity factor for computing the intensity ')
    parser.add_argument('--max_grid_dim', default=2e9, help='Maximum grid dimension 0 limited by the GPU card ')
    parser.add_argument('--chunk_size', default=50, help='Chunk size for reading sparse peaks ')
    parser.add_argument('--cuda_peakfile', help='Sparse CUDA file relative to the analysis path')
    parser.add_argument('--prefiltered', type=int, choices=(0, 1), help='Reuse filtered pixels (default 1 for G, 0 for fwd_recon)')
    parser.add_argument('--plot_flag', default=0, help='Plot flag ')
    parser.add_argument('--verbose', '-v', default=0, help='Verbose level ')

    # Parse the command-line arguments
    args = parser.parse_args()
    prefiltered = int(args.method) == 0 if args.prefiltered is None else bool(args.prefiltered)
    cuda_peakfile = _recon_peakfile(args.cuda_peakfile, prefiltered)
    if args.verbose >= 0:
        print("Got input arguments: {}".format(args))
    try:
        # change working directory and find the dataset file
        os.chdir(args.directory)
        if args.verbose >= 1:
            logging.info("Changed working directory to {}".format(os.getcwd()))
        files = os.listdir(args.directory)
        h5_files = [f for f in files if "_dataset.h5" in f]
        if len(h5_files) > 0:
            dset_file = h5_files[0]
            print("Found dataset file: {}".format(dset_file))
    
            ds = ImageD11.sinograms.dataset.load(dset_file)
            ds.phases = ds.get_phases_from_disk()
            print("Got the following phases:")
            print(ds.phases.unitcells)
    
            # find phase_str
            phase_str = args.phase_str
            if phase_str is None:
                print("I got None for phase_str, so I will take the first phase as the target by default ...")
                for i, key in enumerate(ds.phases.unitcells.keys()):
                    if i==0:
                        phase_str = key
            print("Selected {} for calculation".format(phase_str))
            if args.ds_min is None:
                ds_min = args.ds_min
            else:
                ds_min = float(args.ds_min)
            if args.ds_max is None:
                ds_max = args.ds_max
            else:
                ds_max = float(args.ds_max)
            if args.voxel_size is None:
                voxel_size = None
            else:
                voxel_size = float(args.voxel_size)
            if args.SF_normalized is None:
                SF_normalized = args.SF_normalized
            else:
                SF_normalized = float(SF_normalized)
            dmins = np.linspace(float(args.dmin_max), float(args.dmin_min), int(args.dmin_nr))
            dmins = np.round(dmins)
            if int(args.chunk_size_for_recon) > 1024:
                raise ValueError("chunk_size_for_recon (currently = {}) cannot be bigger than 1024".format(int(args.chunk_size_for_recon)))
            
            tol_comps = np.linspace(max([0.9, float(args.tol_comp)+0.05]), float(args.tol_comp), 3)
            tol_angles = np.linspace(min([0.25, float(args.tol_angle)-0.05]), float(args.tol_angle), 3)  
            # perform cuda calculation
            if int(args.method) == 0:
                print("Generate a list of tol_comps: {}".format(tol_comps))
                print("Generate a list of tol_angles: {}".format(tol_angles))
                print("I will run fwd_recon_G ...")
                DS = fwd_recon_G(dset_file, phase_str, DS = None, sample_mask_file = str(args.sample_mask_file), voxel_size = voxel_size, dsmin = ds_min, dsmax = ds_max, cf_4d_flag = bool(args.cf_4d_flag),
                               cf_strong_frac = float(args.cf_strong_frac), cf_strong_dstol = float(args.cf_strong_dstol), tol_comps = tol_comps, tol_angles = tol_angles, SF_normalized = SF_normalized,
                               max_points_per_iter = int(args.max_points_per_iter), y0 = float(args.y0), is_um_by_default = bool(args.is_um_by_default), phase_id = int(args.phase_id), tol_pixel = float(args.tol_pixel),
                               thres_comp_frac = float(args.thres_comp_frac), OR = None, minComp = float(args.minComp), chunk_size_for_recon = int(args.chunk_size_for_recon),
                               intensity_drop_off = float(args.intensity_drop_off), Nr_to_select = int(args.Nr_to_select), min_misori = float(args.min_misori), OR_nr = int(args.OR_nr),
                               OR_gridsize = float(args.OR_gridsize), max_grid_dim = float(args.max_grid_dim), chunk_size = int(args.chunk_size),
                               cuda_peakfile=cuda_peakfile, prefiltered=prefiltered, plot_flag = bool(args.plot_flag), verbose=int(args.verbose))
            elif int(args.method) == 1:
                print("Generate a list of dmins: {}".format(dmins))
                print("I will run fwd_recon ...")
                DS = fwd_recon(dset_file, phase_str, DS = None, sample_mask_file = str(args.sample_mask_file), voxel_size = voxel_size, dsmin = ds_min, dsmax = ds_max, thres_comp_frac = float(args.thres_comp_frac),
                               y0 = float(args.y0), is_um_by_default = bool(args.is_um_by_default), phase_id = int(args.phase_id), int_factor = float(args.int_factor), tol_pixel = float(args.tol_pixel), OR = None, dmins = dmins, SF_normalized = SF_normalized,
                               minComp = float(args.minComp), TrustComp = float(args.TrustComp), chunk_size_for_recon = int(args.chunk_size_for_recon), max_points_per_iter = int(args.max_points_per_iter),
                               intensity_drop_off = float(args.intensity_drop_off), Nr_to_select = int(args.Nr_to_select), min_misori = float(args.min_misori),
                               OR_nr = int(args.OR_nr), OR_gridsize = float(args.OR_gridsize), max_grid_dim = float(args.max_grid_dim), chunk_size = int(args.chunk_size),
                               cuda_peakfile=cuda_peakfile, prefiltered=prefiltered, plot_flag = bool(args.plot_flag), verbose=int(args.verbose),
                               regional_tile_size=args.regional_tile_size)
            else:
                raise ValueError("--method option must be 0 for fwd_recon_G or 1 for fwd_recon")
            print("... all done")
    except Exception as e:
        print("Failed: {}".format(e))
