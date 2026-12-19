# cuda_sparse_pixel.py
# handle sparse pixel data in GPU, the main functions are:
# 1) correct detector distorion for each pixel
# 2) filter based on ds_tol, dsmax
# 3) compute gx, gy and gz in sample frame
# serves and correlate with many functions in cuda_forward_calc.py, cuda_forward_recon.py and cuda_forward_comp.py
# essetial required inputs:
#         ImageD11 dataset object
#         sparse files
#         phase_str
#         ds_max
#         ds_tol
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
import numpy as np
from scipy.spatial import KDTree
from scipy.ndimage import distance_transform_edt
import matplotlib.pyplot as plt
import h5py
import os, sys, glob
import argparse
import json
import logging
import time
import gc
import tempfile
import errno
from collections import defaultdict

import ImageD11.sinograms.dataset
import ImageD11.parameters
import ImageD11.cImageD11

from ImageD11.forward_model import pars_conversion
from ImageD11.forward_model import forward_model
from ImageD11.forward_model import io
from ImageD11.forward_model.sparse_pixel_merge import merge_sparse_pixels, get_merged_pixel_members

logging.basicConfig(
    level=logging.INFO,
    stream=sys.stdout,
    force=True
)

# CUDA kernel code to manipulate sparse pixels with cuda
# It requires:
#            - geometry parameters
#            - ds dataset class
#            - phase_str
#            - detector spatial distortion files


cuda_code = """
#define PI 3.1415926f

/* The computational routine */
__device__ void calc_G_from_peaks(float const dty_pos, float const rot, float const dety, float const detz,
                          float const *pos, float const y0, float const *S, float const *RotDet, float const Lsam2det,
                          float const dety00, float const detz00, float const dety0, float const detz0,
                          float const Klen, float const pixelysize, float const pixelzsize, int const detysize,
                          int const detzsize, int const flip_lr_flag, int const flip_ud_flag, int const cone_beam_flag,
                          float *Out)
{
    // temp parameters during computation
    float d_tr[3];
    float Lsam2det_tr;
    float omega;
    float Omega[9]= {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    // float pos1_temp;
    float tmp[3], SamposW[3], center[3];
    float dety_mm, detz_mm;
    float Kin[3], Kin_unit[3];
    float Kin_norm, Kout_norm;
    float Kout[3], Kout_unit[3];
    float dot_product, ttheta, cos_eta, ds;
    float diff[3], diff_norm, G_unit[3];
    float g_norm, eta_rad;
    
    // consider the detector tilts for calculating the diffraction vector
    for (int i = 0; i < 3; i++){
        d_tr[i] = RotDet[i]*Lsam2det + RotDet[i+3]*dety00 + RotDet[i+6]*detz00;
    }
    if (fabs(RotDet[0]) < 1e-10f)
        Lsam2det_tr = d_tr[0];
    else   
        Lsam2det_tr = d_tr[0]/RotDet[0];
    // dety00_tr = RotDet[1]*Lsam2det_tr - d_tr[1];
    // detz00_tr = RotDet[2]*Lsam2det_tr - d_tr[2];

    // get peaks input
    omega = rot*PI/180;  // [rad]

    // update Omega matrix
    Omega[0] = cos(omega);
    Omega[1] = -sin(omega);
    Omega[3] = sin(omega);
    Omega[4] = cos(omega);

    // update sample y position
    // a sparse peak may come from any point along the X-ray in the sample
    // we assum sx = 0
    // solving the following equation set, we can obtain the solution for sy:
    // dty = y0 - sx * sinomega - sy * cosomega    => sy = (y0 - sx*sinomega - dty) / cosomega
    // sxr = sx * cosomega - sy * sinomega
    // if (Omega[4] < 1e-10f)
    //    pos[1] = 0.0;
    // else
    //    pos[1] = (y0 - dty) / Omega[4];
    
    //pos1_temp = pos[1] + dty_pos - y0;                // pos is updated to be the sample position where the voxel is translated to be in the beam system

    // SamposW is laboratory position
    tmp[0]=S[0]*pos[0] + S[1]* pos[1] + S[2]* pos[2];
    tmp[1]=S[3]*pos[0] + S[4]* pos[1] + S[5]* pos[2];
    tmp[2]=S[6]*pos[0] + S[7]* pos[1] + S[8]* pos[2];
    SamposW[0]=Omega[0]*tmp[0] + Omega[1]* tmp[1] + Omega[2]* tmp[2];
    SamposW[1]=Omega[3]*tmp[0] + Omega[4]* tmp[1] + Omega[5]* tmp[2];
    SamposW[2]=Omega[6]*tmp[0] + Omega[7]* tmp[1] + Omega[8]* tmp[2];
    // SamposW[1]+=(dty_pos - y0); // comment on Nov 14, 2026
    // pos1_temp = SamposW[1];

    center[0] = Lsam2det_tr;
    center[1] = SamposW[1];
    center[2] = SamposW[2];

    // update peak coordinates
    if (flip_lr_flag==1)
        dety_mm = -((detysize-dety)-dety0)*pixelysize;   // [mm]
    else
        dety_mm = -(dety-dety0)*pixelysize;   // [mm]
    if (flip_ud_flag==1)
        detz_mm = -((detzsize-detz)-detz0)*pixelzsize;   // [mm]
    else
        detz_mm = -(detz-detz0)*pixelzsize;   // [mm]

    // compute Kin and Kout
    if (cone_beam_flag==1) {
        for (int i = 0; i < 3; i++){
            Kin[i] = center[i] - SamposW[i];
        }
        Kin_norm = sqrt((Kin[0]*Kin[0] + Kin[1]*Kin[1] + Kin[2]*Kin[2]));
        if (fabs(Kin_norm) < 1e-10f){
            Kin_unit[0] = 1.0;
            Kin_unit[1] = 0.0;
            Kin_unit[2] = 0.0;
            }
        else {
            for (int i = 0; i < 3; i++){
                Kin_unit[i] = Kin[i]/Kin_norm;
            }
        }
        }
    else {
        Kin_unit[0] = 1.0;
        Kin_unit[1] = 0.0;
        Kin_unit[2] = 0.0;
    }
    Kout[0] = Lsam2det_tr - SamposW[0];
    Kout[1] = dety_mm - SamposW[1];
    Kout[2] = detz_mm - SamposW[2];
    Kout_norm = sqrt(Kout[0]*Kout[0] + Kout[1]*Kout[1] + Kout[2]*Kout[2]);
    if (fabs(Kout_norm) < 1e-10f){
        Kout_unit[0] = 1.0;
        Kout_unit[1] = 0.0;
        Kout_unit[2] = 0.0;
        }
    else {
        for (int i = 0; i < 3; i++){
            Kout_unit[i] = Kout[i]/Kout_norm;
        }
    }

    // compute G vector
    dot_product = Kin_unit[0]*Kout_unit[0] + Kin_unit[1]*Kout_unit[1] + Kin_unit[2]*Kout_unit[2];
    // Clamp to valid range for acos
    if (dot_product > 1.0f) dot_product = 1.0f;
    if (dot_product < -1.0f) dot_product = -1.0f;

    ttheta = acos(dot_product);        // 2-theta [rad]
    for (int i = 0; i < 3; i++){
        diff[i] = Kout_unit[i] - Kin_unit[i];
    }
    diff_norm = sqrt(diff[0]*diff[0] + diff[1]*diff[1] + diff[2]*diff[2]);
    if (fabs(diff_norm) < 1e-10f){
        G_unit[0] = 0.0;
        G_unit[1] = 0.0;
        G_unit[2] = 0.0;
        }
    else {
        G_unit[0] = diff[0]/diff_norm;
        G_unit[1] = diff[1]/diff_norm;
        G_unit[2] = diff[2]/diff_norm;
    }

    // Calculate eta_rad with safety check
    g_norm = sqrt(G_unit[1]*G_unit[1] + G_unit[2]*G_unit[2]);
    if (g_norm < 1e-10f) {
        eta_rad = 0.0;
        }
    else {
        cos_eta = G_unit[2] / g_norm;
        // Clamp to valid range for acos
        if (cos_eta > 1.0f) cos_eta = 1.0f;
        if (cos_eta < -1.0f) cos_eta = -1.0f;
        
        eta_rad = acos(cos_eta);
        if (G_unit[1] > 0) {
            eta_rad = 2 * PI - eta_rad;
        }
        if (eta_rad > PI) {
            eta_rad -= 2*PI; // bring the eta_rad range from [0, 2*PI] to the range of [-PI, PI]
        }
    }
    
    ds = 2*sin(ttheta/2)*Klen;                           // d-star, i.e. 1/d_hkl [angstrom^-1]
    // get G vector in sample system: inv(Omega)*inv(S)*G_lab
    tmp[0] = Omega[0]*ds*G_unit[0] + Omega[3]*ds*G_unit[1] + Omega[6]*ds*G_unit[2];
    tmp[1] = Omega[1]*ds*G_unit[0] + Omega[4]*ds*G_unit[1] + Omega[7]*ds*G_unit[2];
    tmp[2] = Omega[2]*ds*G_unit[0] + Omega[5]*ds*G_unit[1] + Omega[8]*ds*G_unit[2];

    // Output: [gx gy gz ds eta_deg], g-vector in sample system
    Out[0] = S[0]*tmp[0] + S[3]*tmp[1] + S[6]*tmp[2];
    Out[1] = S[1]*tmp[0] + S[4]*tmp[1] + S[7]*tmp[2];
    Out[2] = S[2]*tmp[0] + S[5]*tmp[1] + S[8]*tmp[2];
    Out[3] = ds;                                        // 1/d_hkl [angstrom^-1]
    Out[4] = eta_rad*180/PI;                            // azimuthal angle [deg]
}


/*
* Device code 1: compute [gx gy gz ds eta_deg] for all sparse pixels, decide to put filtering outside of the cuda code
*/
/*
* Something similar exists in ImageD11.transform: PixelLUT class, which does conversion to tth and eta first followed by a few steps
* e.g., self.xyz = compute_xyz_lab((self.sc.ravel(), self.fc.ravel()), **self.pars)
*       self.tth, self.eta = compute_tth_eta_from_xyz(self.xyz, None, **self.pars)
*/
__global__ void compute_gxyz_kernel(
                   float const * __restrict__ pos,                // assumed diffraction origin, normally [0, 0, 0] [mm]
                   float const * __restrict__ S,
                   unsigned short const * __restrict__ pixel_exp_y,
                   unsigned short const * __restrict__ pixel_exp_z,
                   float const * __restrict__ dty_positions,
                   float const * __restrict__ rot_angles,
                   float const * __restrict__ RotDet,
                   float const * __restrict__ param,             // 14 parameters
                   float* __restrict__ Output,                   // Output for each position [nr_pixel * 5]
                   int const nr_pixel)
 {
        // get parameters from input arguments
        // const float Klen = 2*PI*param[0]/12.3984; // param[0] is X-ray energy in keV
        const float Klen = param[0]/12.3984; // param[0] is X-ray energy in keV, not adding 2*pi to be consistent with B matrix that has no 2*pi       
        const float Lsam2det = param[1];
        const float dety00 = param[2];
        const float detz00 = param[3];
        const float dety0 = param[4];
        const float detz0 = param[5];    
        const float pixelysize = param[6];
        const float pixelzsize = param[7];
        const int   detysize = (int)param[8];
        const int   detzsize = (int)param[9];
        const float y0         = param[10];
        const int flip_lr_flag = (int)param[11];
        const int flip_ud_flag = (int)param[12];
        const int cone_beam_flag = (int)param[13];

        float dety, detz, dty_pos, rot;
        
        // temp parameters during computation
        int const idx = blockDim.x * blockIdx.x + threadIdx.x;
        if (idx < nr_pixel){
            // pixel info
            dety = pixel_exp_y[idx];
            detz = pixel_exp_z[idx];
            dty_pos = dty_positions[idx];
            rot = rot_angles[idx];
            
            // Calculate output offset for this position
            const int output_offset = idx * 5;
            float* pixel_output = &Output[output_offset];
            
            // Call calc_G_from_peaks with pre-allocated output section
            calc_G_from_peaks(dty_pos, rot, dety, detz, pos, y0, S, RotDet, Lsam2det,
                          dety00, detz00, dety0, detz0, Klen, pixelysize, pixelzsize,
                          detysize, detzsize, flip_lr_flag, flip_ud_flag, cone_beam_flag, pixel_output);
        } // end loop for all the pixels
}
"""

# Compile once for the CUDA code at module import
try:
    mod = SourceModule(cuda_code)
    forward_comp_kernel = mod.get_function("compute_gxyz_kernel")
except Exception as e:
    print("CUDA compilation error: {}".format(e))
    forward_comp_kernel = None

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


class SparsePixel:
    merge_sparse_pixels = staticmethod(merge_sparse_pixels)
    get_merged_pixel_members = staticmethod(get_merged_pixel_members)

    def __init__(self):
        """Initialize the CUDA kernel once"""
        try:
            self.mod = SourceModule(cuda_code)
            self.kernel = self.mod.get_function("compute_gxyz_kernel")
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

    def run(self, pos, S, pixel_exp_y, pixel_exp_z, dty_positions, rot_angles, RotDet, param):
        """
        Python wrapper for the CUDA forward calculation kernel

        Parameters:
        -----------
        All inputs should be numpy arrays with appropriate data types:
        - pos: float32 array of shape (3,)
        - S: float32 arrays of shape (9,), wedge angle can be included here,
            e.g. S = ( cos(wedge) ,  0  ,  sin(wedge) )
                     (         0  ,  1  ,          0  )
                     (-sin(wedge) ,  0  ,  cos(wedge) ) as in ImageD11.transform.compute_grain_origins    
        - pixel_exp_y: uint16 array of shape (nr_pixel,)
        - pixel_exp_z: uint16 array of shape (nr_pixel,)
        - dty_positions: float32 array of shape (nr_pixel,)
        - rot_angles: float32 array of shape (nr_pixel,)
        - RotDet: float32 array of shape (9,)
        - param: float32 array of 14 parameters

        Returns:
        --------
        output_reshaped: float32 array nr_pixel*5, columns [gx, gy, gz, ds, eta_deg] g-vector in sample frame
        """
        if self.kernel is None:
            raise RuntimeError("CUDA kernel failed to compile")
            
        # Convert inputs for current chunk
        pos = np.ascontiguousarray(pos.astype(np.float32).flatten())
        S = np.ascontiguousarray(S.astype(np.float32).flatten())
        
        pixel_exp_y = np.ascontiguousarray(pixel_exp_y.astype(np.uint16).flatten())
        pixel_exp_z = np.ascontiguousarray(pixel_exp_z.astype(np.uint16).flatten())
        dty_positions = np.ascontiguousarray(dty_positions.astype(np.float32).flatten())
        rot_angles = np.ascontiguousarray(rot_angles.astype(np.float32))
        RotDet = np.ascontiguousarray(RotDet.astype(np.float32).flatten())
        param = np.ascontiguousarray(param.astype(np.float32))

        nr_pixel = len(pixel_exp_y)
        # Verify array sizes for current chunk
        if len(pixel_exp_z) != nr_pixel:
            raise ValueError("pixel_exp_z size mismatch: expected {}, got {}".format(nr_pixel, len(pixel_exp_z)))
        if len(dty_positions) != nr_pixel:
            raise ValueError("dty_positions size mismatch: expected {}, got {}".format(nr_pixel, len(dty_positions)))
        if len(rot_angles) != nr_pixel:
            raise ValueError("rot_angles size mismatch: expected {}, got {}".format(nr_pixel, len(rot_angles)))

        # Output array: nr_pixel * 5
        output = np.zeros((nr_pixel * 5), dtype=np.float32)
        
        # Allocate device memory for the inputs and outputs
        d_pos = cuda.mem_alloc(pos.nbytes)
        d_S = cuda.mem_alloc(S.nbytes)
        d_output = cuda.mem_alloc(output.nbytes)
        
        d_pixel_exp_y = cuda.mem_alloc(pixel_exp_y.nbytes)
        d_pixel_exp_z = cuda.mem_alloc(pixel_exp_z.nbytes)
        d_dty_positions = cuda.mem_alloc(dty_positions.nbytes)
        d_rot_angles = cuda.mem_alloc(rot_angles.nbytes)
        d_RotDet = cuda.mem_alloc(RotDet.nbytes)
        d_param = cuda.mem_alloc(param.nbytes)

        # Track allocated memory for cleanup
        self.allocated_memory.extend([d_pos, d_S, d_pixel_exp_y, d_pixel_exp_z, d_dty_positions, d_rot_angles, d_RotDet, d_param, d_output])
        
        # Copy input data to device
        cuda.memcpy_htod(d_pos, pos)
        cuda.memcpy_htod(d_S, S)       
        cuda.memcpy_htod(d_pixel_exp_y, pixel_exp_y)
        cuda.memcpy_htod(d_pixel_exp_z, pixel_exp_z)
        cuda.memcpy_htod(d_dty_positions, dty_positions)
        cuda.memcpy_htod(d_rot_angles, rot_angles)
        cuda.memcpy_htod(d_RotDet, RotDet)
        cuda.memcpy_htod(d_param, param)       
        
        # Configure kernel launch
        threads_per_block = min(512, nr_pixel)
        blocks_per_grid = (nr_pixel + threads_per_block - 1) // threads_per_block
        
        # Launch kernel
        self.kernel(
            d_pos, d_S, d_pixel_exp_y, d_pixel_exp_z, d_dty_positions, d_rot_angles,
            d_RotDet, d_param, d_output, np.int32(nr_pixel),
            block=(threads_per_block, 1, 1),
            grid=(blocks_per_grid, 1)
        )
        # Copy result back to host
        cuda.memcpy_dtoh(output, d_output)
        
        # Reshape output to (nr_pixel, 5)
        output_reshaped = output.reshape(-1, 5)
        print('Output with a shape of {}'.format(output_reshaped.shape))
        
        # clean up
        del output
        return output_reshaped


def read_sparse_from_one_scan(ds, scan='1.1', scale_factor=1):
    # read row, col, intensity, nnz (nnz_sum), dty and rot from one scan in the sparse file
    # if scale_factor is not None, intensity value will be modified to intensity*scale_factor, mainly for correcting the flux fluctuation
    with h5py.File(ds.sparsefile, 'r') as hin:
        row = hin[scan]['row'][()]
        col = hin[scan]['col'][()]
        
        # correct intensity with scale_factor
        intensity_raw = hin[scan]['intensity'][()]
        orig_dtype = intensity_raw.dtype
        intensity = intensity_raw.astype(np.float32)
        scale_factor = np.asarray(scale_factor, dtype=np.float32)
        intensity *= scale_factor
        # convert back to original dtype safely
        if np.issubdtype(orig_dtype, np.integer):
            info = np.iinfo(orig_dtype)
            intensity = np.clip(intensity, info.min, info.max)
            intensity = np.round(intensity)  # important for integers
        intensity = intensity.astype(orig_dtype)
        
        nnz = hin[scan]['nnz'][()]
        dty_group = 'measurement/{}'.format(ds.dtymotor)
        rot_group = 'measurement/{}'.format(ds.omegamotor)

        rot = hin[scan][rot_group][()]
        if dty_group in hin[scan]:
            # for fscan2d, dty is logged, which is normally the case for half1 acquisition macro
            dty = hin[scan][dty_group][()]
        else:
            # for fscan, dty is not logged, only one scale value logged in instrument, happens for s3DXRD on tdxrd
            dty_group = 'instrument/positioners/{}'.format(ds.dtymotor)
            dty = hin[scan][dty_group][()]
            dty = np.full_like(rot, dty)
        
        if rot[0] > rot[-1]:
            # needs to reverse the data
            row = row[::-1]
            col = col[::-1]
            intensity = intensity[::-1]
            nnz = nnz[::-1]
            dty = dty[::-1]
            rot = rot[::-1]
        nnz_sum = np.cumsum(nnz, dtype='int64')
    return row, col, intensity, nnz, nnz_sum, dty, rot


def read_sparse_from_all_scans(ds, chunk_size=50):
    """
    read sparse peaks from all scans in chunked manner
    the pixel intensity will be corrected if both ds.monitor and ds.monitor_ref are not None
    Args:
        ds (class): ds = ImageD11.sinograms.dataset.load(dset_file)
        chunk_size: chunk size for the number of scans
    Returns:
        sparse_cuda_dict (dict): contain the following key items
            rows (numpy array uint16): row indices = s_raw
            cols (numpy array uint16): col indices = f_raw
            intensities (numpy array uint16): pixel intensity
            nnzs (numpy array int32): number of non-zero pixels per angle
            nnzs_sum (numpy array int64): record the first indice of the non-zero pixel for each rotation angle
            dty_indices (numpy array int64): record the first indice of the non-zero pixels for each dty
            dtys (numpy array float32): dty motor positions      [um]
            rots (numpy array float32): rotation motor positions [deg]
            nr_rot_per_dty (int): number of rotation angles per dty
    Test results: it takes 56.1 seconds to read 1181 scans of FeAu_No1_190um_0p2_um_z1 with 3.17 billions of non-zero pixels
    """
    if ds.monitor is not None:
        if ds.monitor_ref is None:
            ds.monitor_ref = np.mean(ds.monitor)
        scale_factors = np.mean(ds.monitor, axis=1) / ds.monitor_ref
        # replace outliers by median value
        median_val = np.median(scale_factors)
        mask_outliers = (scale_factors < 0.5) | (scale_factors > 1.5)
        scale_factors[mask_outliers] = median_val               # scale_factors has the same length as number of scans
        print("All pixel intensities will be corrected with respect to the monitor!")
    else:
        scale_factors = np.ones(ds.dty.shape[0], dtype='float')
    
    rows_list, cols_list, intensities_list = [], [], []
    nnzs_list, nnzs_sum_list, rots_list = [], [], []
    dtys_list = []
    dty_positions_list = []
    rot_start_each_dty_list = []
    
    total_scans = len(ds.scans)
    print("Got {} scans; it might take some time (tested 56.1 s for 3.17 billions of non-zero pixels with 1181 scans) to read and convert the sparse pixels to cuda compatible peaks ...".format(total_scans))

    StartIndex_dty = np.array([0], dtype='int64')
    dty_indices = []
    proj_spot_indices = []
    for chunk_start in range(0, total_scans, chunk_size):
        chunk_end = min(chunk_start + chunk_size, total_scans)
        chunk_scans = ds.scans[chunk_start:chunk_end]
        
        chunk_data = {'rows': [], 'cols': [], 'intensities': [],
                     'nnzs': [], 'nnzs_sum': [], 'rots': [], 'dtys': [],
                      'dty_positions': [], 'rot_start_each_dty': []}
        for i, scan in enumerate(chunk_scans):
            row, col, intensity, nnz, nnz_sum, dty, rot = read_sparse_from_one_scan(ds, scan, scale_factors[chunk_start+i])
            chunk_data['rows'].append(row)
            chunk_data['cols'].append(col)
            chunk_data['intensities'].append(intensity)
            chunk_data['nnzs'].append(nnz)
            chunk_data['nnzs_sum'].append(nnz_sum)
            chunk_data['rots'].append(rot)
            chunk_data['dtys'].append(np.mean(dty))
            chunk_data['dty_positions'].append(dty)
            chunk_data['rot_start_each_dty'].append(rot[0])
            # update indices
            dty_indices.append(StartIndex_dty)
            StartIndex_dty = StartIndex_dty + nnz_sum[-1]
        
        # Concatenate chunk and add to main lists
        rows_list.append(np.concatenate(chunk_data['rows'], dtype='uint16'))
        cols_list.append(np.concatenate(chunk_data['cols'], dtype='uint16'))
        intensities_list.append(np.concatenate(chunk_data['intensities'], dtype='uint16'))
        nnzs_list.append(np.concatenate(chunk_data['nnzs'], dtype='int32'))
        nnzs_sum_list.append(np.concatenate(chunk_data['nnzs_sum'], dtype='int64'))
        rots_list.append(np.concatenate(chunk_data['rots'], dtype='float32'))
        dtys_list.append(np.array(chunk_data['dtys'], dtype='float32'))
        dty_positions_list.append(np.array(chunk_data['dty_positions'], dtype='float32'))
        rot_start_each_dty_list.append(np.array(chunk_data['rot_start_each_dty'], dtype='float32'))
        del chunk_data
        gc.collect()
    
    # Final concatenation
    rows = np.concatenate(rows_list, dtype='uint16')
    cols = np.concatenate(cols_list, dtype='uint16')
    intensities = np.concatenate(intensities_list, dtype='uint16')
    nnzs = np.concatenate(nnzs_list, dtype='int32')
    nnzs_sum = np.concatenate(nnzs_sum_list, dtype='int64')
    rots = np.concatenate(rots_list, dtype='float32')
    dtys = np.concatenate(dtys_list, dtype='float32')
    dty_positions = np.concatenate(dty_positions_list, dtype='float32')
    rot_start_each_dty = np.concatenate(rot_start_each_dty_list, dtype='float32')
    dty_indices = np.asarray(dty_indices, dtype='int64')
    print("Shapes of rows, cols, intensities, nnzs, nnzs_sum, dty_indices, dtys, dty_positions, rot_start_each_dty, rots:")
    print(rows.shape, cols.shape, intensities.shape, nnzs.shape, nnzs_sum.shape, dty_indices.shape,
          dtys.shape, dty_positions.shape, rot_start_each_dty.shape, rots.shape)
    print("Got {} billions of non-zero pixels".format(rows.shape[0]/1e9))
    nr_rot_per_dty = int(rots.shape[0]/dtys.shape[0])
    print("Number of rotations is {} per dty position.".format(nr_rot_per_dty))
    # assemble to a dict
    sparse_cuda_dict = {}
    sparse_cuda_dict['rows'] = rows
    sparse_cuda_dict['cols'] = cols
    sparse_cuda_dict['intensities'] = intensities
    sparse_cuda_dict['nnzs'] = nnzs
    sparse_cuda_dict['nnzs_sum'] = nnzs_sum
    sparse_cuda_dict['dty_indices'] = dty_indices
    sparse_cuda_dict['dtys'] = dtys
    sparse_cuda_dict['dty_positions'] = dty_positions
    sparse_cuda_dict['rot_start_each_dty'] = rot_start_each_dty
    sparse_cuda_dict['rots'] = rots
    sparse_cuda_dict['nr_rot_per_dty'] = nr_rot_per_dty
    del rows, cols, intensities, nnzs, nnzs_sum, dty_indices, dtys, dty_positions, rot_start_each_dty, rots, nr_rot_per_dty
    gc.collect()
    return sparse_cuda_dict


def read_sparse_from_f2scan(ds, scan='1.1'):
    """
    Read sparse peaks from f2scan acquisition, where only one scan contains all the data
    Equivalent to "read_sparse_from_all_scans" for fscan2d
    Args:
        ds (class): ds = ImageD11.sinograms.dataset.load(dset_file)
        scan (str): scan number
    Returns:
        sparse_cuda_dict (dict): contain the following key items
            rows (numpy array uint16): row indices = s_raw
            cols (numpy array uint16): col indices = f_raw
            intensities (numpy array uint16): pixel intensity
            nnzs (numpy array int32): number of non-zero pixels per angle
            nnzs_sum (numpy array int64): record the first indice of the non-zero pixel for each rotation angle
            dty_indices (numpy array int64): record the first indice of the non-zero pixels for each dty
            dtys (numpy array float32): dty motor positions      [um] or [mm]
            rots (numpy array float32): rotation motor positions [deg]
            nr_rot_per_dty (int): number of rotation angles per dty
    """
    scan = str(scan)
    if ds.monitor is not None:
        if ds.monitor_ref is None:
            ds.monitor_ref = np.mean(ds.monitor)
        scale_factors = np.mean(ds.monitor, axis=1) / ds.monitor_ref
        # replace outliers by median value
        median_val = np.median(scale_factors)
        mask_outliers = (scale_factors < 0.5) | (scale_factors > 1.5)
        scale_factors[mask_outliers] = median_val               # scale_factors has the same length as number of scans
        print("All pixel intensities will be corrected with respect to the monitor!")
    else:
        scale_factors = np.ones(ds.dty.shape[0], dtype='float')
    
    with h5py.File(ds.sparsefile, 'r') as hin:
        rows = hin[scan]['row'][()]
        cols = hin[scan]['col'][()]
        intensity_raw = hin[scan]['intensity'][()]
        nnzs = hin[scan]['nnz'][()]
    
        dty_group = 'measurement/{}'.format(ds.dtymotor)
        rot_group = 'measurement/{}'.format(ds.omegamotor)
    
        rots = hin[scan][rot_group][()]
        if dty_group in hin[scan]:
            # for fscan2d, dty is logged, which is normally the case for half1 acquisition macro
            dty = hin[scan][dty_group][()]
        else:
            # for fscan, dty is not logged, only one scale value logged in instrument, happens for s3DXRD on tdxrd
            dty_group = 'instrument/positioners/{}'.format(ds.dtymotor)
            dty = hin[scan][dty_group][()]
            dty = np.full_like(rots, dty)
    
    # prepare for intensity scaling
    orig_dtype = intensity_raw.dtype
    intensities = intensity_raw.astype(np.float32)
    scale_factors = np.asarray(scale_factors, dtype=np.float32)

    # number of frames per rotation
    nr_rot_per_dty = int(nnzs.shape[0]/len(ds.scans))   # when there is no offset in rotation for each dty
    nr_rot_per_dtys, chunk_indices, equal_nframes = count_nr_rot_per_dty(rots, dty, tol=90) # when there is an offset (~0.02 deg) in rotation for each dty

    StartIndex_dty = 0

    dty_indices = np.zeros(len(ds.scans), dtype=np.int64)
    dtys = np.zeros(len(ds.scans), dtype=float)
    rot_start_each_dty = np.zeros(len(ds.scans), dtype=float) # the starting rotation angle at each dty position, possibly varies for f2scan
    nnzs_sum = np.zeros_like(nnzs)
    
    for i in range(len(ds.scans)):
        # if equal_nframes:
        #     nnz_sum = np.cumsum(nnzs[i*nr_rot_per_dty:(i+1)*nr_rot_per_dty], dtype=np.int64)
        #     dty_indices[i] = StartIndex_dty
        
        #     # get nnzs_sum
        #     nnzs_sum[i*nr_rot_per_dty:(i+1)*nr_rot_per_dty] = nnz_sum
        #     end_idx = StartIndex_dty + nnz_sum[-1]
        
        #     # normalize intensity
        #     intensities[StartIndex_dty:end_idx] *= scale_factors[i]
        
        #     # average dty position
        #     dtys[i] = np.mean(dty[i*nr_rot_per_dty:(i+1)*nr_rot_per_dty])

        #     rot_start_each_dty[i] = rots[i*nr_rot_per_dty]
        
        #     StartIndex_dty = end_idx
        # else:
        #     nnz_sum = np.cumsum(nnzs[chunk_indices[i][0]:chunk_indices[i][1]], dtype=np.int64)
        #     dty_indices[i] = StartIndex_dty
        
        #     # get nnzs_sum
        #     nnzs_sum[chunk_indices[i][0]:chunk_indices[i][1]] = nnz_sum
        #     end_idx = StartIndex_dty + nnz_sum[-1]
        
        #     # normalize intensity
        #     intensities[StartIndex_dty:end_idx] *= scale_factors[i]
        
        #     # average dty position
        #     dtys[i] = np.mean(dty[chunk_indices[i][0]:chunk_indices[i][1]])

        #     rot_start_each_dty[i] = rots[chunk_indices[i][0]]
            
        #     StartIndex_dty = end_idx
        
        # new approach, I still follow the uniform grid, but rather shift rot_start_each_dty by 360 deg if it is overshooting
        nnz_sum = np.cumsum(nnzs[i*nr_rot_per_dty:(i+1)*nr_rot_per_dty], dtype=np.int64)
        dty_indices[i] = StartIndex_dty
    
        # get nnzs_sum
        nnzs_sum[i*nr_rot_per_dty:(i+1)*nr_rot_per_dty] = nnz_sum
        end_idx = StartIndex_dty + nnz_sum[-1]
    
        # normalize intensity
        intensities[StartIndex_dty:end_idx] *= scale_factors[i]
    
        # average dty position
        dtys[i] = np.mean(dty[i*nr_rot_per_dty:(i+1)*nr_rot_per_dty])
        # shift rot_start_each_dty by 360 deg if it is overshooting
        if equal_nframes:
            rot_start_each_dty[i] = rots[i*nr_rot_per_dty]
        else:
            if np.abs(rots[0]-rots[i*nr_rot_per_dty]) <= 90:
                rot_start_each_dty[i] = rots[i*nr_rot_per_dty]
            elif rots[i*nr_rot_per_dty]-rots[0] > 90:
                rot_start_each_dty[i] = rots[i*nr_rot_per_dty]-360
            else:
                rot_start_each_dty[i] = rots[i*nr_rot_per_dty]+360
    
        StartIndex_dty = end_idx

    print("Number of rotations is {} per dty position.".format(nr_rot_per_dty))
    # assemble to a dict
    sparse_cuda_dict = {}
    sparse_cuda_dict['rows'] = rows
    sparse_cuda_dict['cols'] = cols
    sparse_cuda_dict['intensities'] = intensities
    sparse_cuda_dict['nnzs'] = nnzs
    sparse_cuda_dict['nnzs_sum'] = nnzs_sum
    sparse_cuda_dict['dty_indices'] = dty_indices
    sparse_cuda_dict['dtys'] = dtys
    sparse_cuda_dict['dty_positions'] = dty
    sparse_cuda_dict['rots'] = rots
    sparse_cuda_dict['nr_rot_per_dty'] = nr_rot_per_dty
    sparse_cuda_dict['rot_start_each_dty'] = rot_start_each_dty
    del rows, cols, intensities, nnzs, nnzs_sum, dty_indices, dtys, rots, nr_rot_per_dty, rot_start_each_dty
    gc.collect()
    return sparse_cuda_dict


def count_nr_rot_per_dty(diffrz_pos, diffty_pos, tol=90):
    """
    Count the number of frames in each 0-360° rotation chunk.
    f2scan often results in non-homogeneous number of frames per rotation, builds up 0.02 deg offset in every rotation
    Args:
        diffrz_pos (numpy array): Rotation angles, e.g. 0→360, 0→360, ...
        diffty_pos (numpy array): Translation positions corresponding to each rotation.
        tol (float): Threshold for detecting the wrap-around (default 90°).
    Returns:
        nr_rot_per_dtys: Number of frames per rotation
        chunk_indices : list of tuples, (start_idx, end_idx) for each chunk.
        equal_nframes (bool): flag of equal number of frames
    """
    diffrz_pos = np.asarray(diffrz_pos).ravel()
    diffty_pos = np.asarray(diffty_pos).ravel()
    # Find where rotation jumps from ~360 back to ~0
    wrap_idx = np.where(np.diff(diffrz_pos) < -tol)[0]
    # Chunk boundaries
    starts = np.r_[0, wrap_idx + 1]
    ends = np.r_[wrap_idx + 1, len(diffrz_pos)]
    chunk_indices = []
    nr_rot_per_dtys = []
    for s, e in zip(starts, ends):
        chunk_indices.append((s, e))
        nr_rot_per_dtys.append(e-s)
    if all(x == nr_rot_per_dtys[0] for x in nr_rot_per_dtys):
        equal_nframes = True
        print("All nr_rot_per_dty are equal")
    else:
        equal_nframes = False
        print("nr_rot_per_dty are not all equal")
    return nr_rot_per_dtys, chunk_indices, equal_nframes


def write_sparse_cuda(h5name, sparse_cuda_dict, filter_parameters=None):
    """
    Write the output of read_sparse_from_all_scans or read_sparse_from_f2scan to an h5 file.
    Args:
        h5name (str): full path of the h5 name, usually h5name = os.path.join(ds.analysispath, 'sparse_cuda.h5')
        sparse_cuda_dict (dict): containing the following key items
            rows (numpy array uint16): row indicess = s_raw
            cols (numpy array uint16): col indices = f_raw
            intensities (numpy array uint16): pixel intensity
            nnzs (numpy array int32): number of non-zero pixels per angle
            nnzs_sum (numpy array int64): record the first indice of the non-zero pixel for each rotation angle
            dty_indices (numpy array int64): record the first indice of the non-zero pixels for each dty
            dtys (numpy array float32): dty motor positions      [um]
            rots (numpy array float32): rotation motor positions [deg]
            nr_rot_per_dty (int): number of rotation angles per dty
            rot_start_each_dty (numpy array float32): starting rotation angle at each dty position [deg]
        filter_parameters (dict): settings used to prefilter the pixels, stored as an
            hdf5 attribute so that a later prefiltered=True load can verify them
    """
    key_list = ['rows', 'cols', 'intensities', 'nnzs', 'nnzs_sum', 'dty_indices', 'dtys', 'rots', 'nr_rot_per_dty', 'gxyz', 'ds', 'eta_deg', 'dty_positions', 'rot_start_each_dty', 'rot_angles']
    data_types = ['uint16', 'uint16', 'uint16', 'int32', 'int64', 'int64', 'float32', 'float32', 'int32', 'float32', 'float32', 'float32', 'float32', 'float32', 'float32']
    with h5py.File(h5name, 'w') as hout:
        if filter_parameters is None:
            filter_parameters = sparse_cuda_dict.get('filter_parameters')
        if filter_parameters is not None:
            hout.attrs['filter_parameters'] = json.dumps(filter_parameters)
        for (key, data_type) in zip(key_list, data_types):
            if key in sparse_cuda_dict and sparse_cuda_dict[key] is not None:
                hout.create_dataset(key, data = sparse_cuda_dict[key], dtype=data_type)
    print("Data has been written to {}".format(h5name))


def estimate_sparse_cuda_memory(h5name):
    """Base and derived bytes that read_sparse_cuda will hold in memory."""
    with h5py.File(h5name, 'r') as hin:
        nr_pixel = hin['rows'].shape[0]
        base = 6 * nr_pixel
        derived = 0
        for key, width in (('gxyz', 12), ('ds', 4), ('eta_deg', 4),
                           ('dty_positions', 4), ('rot_angles', 4)):
            if key in hin:
                derived += width * nr_pixel
    return base, derived


def available_memory_gb():
    """Best effort free memory in GB; None when it cannot be determined."""
    try:
        import psutil
        return psutil.virtual_memory().available / 1024.0 ** 3
    except Exception:
        pass
    try:
        with open('/proc/meminfo') as fh:
            for line in fh:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) * 1024 / 1024.0 ** 3
    except (IOError, OSError):
        pass
    return None


def read_sparse_cuda(h5name, verbose=1, max_memory_gb=None):
    """
    Read the data from sparse_cuda h5 file.
    Args:
        h5name (str): full path of the h5 name, usually h5name = os.path.join(ds.analysispath, 'sparse_cuda.h5')
        verbose (int): verbose level, 0, 1, 2
        max_memory_gb (float): refuse to load more than this; by default 80% of the
            available memory, and no check when that cannot be determined
    Returns:
        sparse_cuda_dict (dict): contains the following items
            rows (numpy array uint16): row indices = s_raw
            cols (numpy array uint16): col indices = f_raw
            intensities (numpy array uint16): pixel intensity
            nnzs (numpy array int32): number of non-zero pixels per angle
            nnzs_sum (numpy array int64): record the first indice of the non-zero pixel for each rotation angle
            dty_indices (numpy array int64): record the first indice of the non-zero pixels for each dty
            dtys (numpy array float32): dty motor positions      [um]
            rots (numpy array float32): rotation motor positions [deg]
            nr_rot_per_dty (int): number of rotation angles per dty
            rot_start_each_dty (numpy array float32): starting rotation angle at each dty position [deg]
    """
    base_bytes, derived_bytes = estimate_sparse_cuda_memory(h5name)
    need_gb = (base_bytes + derived_bytes) / 1024.0 ** 3
    limit_gb = max_memory_gb
    if limit_gb is None:
        available_gb = available_memory_gb()
        if available_gb is not None:
            limit_gb = 0.8 * available_gb
    if verbose >= 1:
        logging.info("{}: {:.1f} GB to load ({:.1f} base + {:.1f} derived)".format(
            h5name, need_gb, base_bytes / 1024.0 ** 3, derived_bytes / 1024.0 ** 3))
    if limit_gb is not None and need_gb > limit_gb:
        raise MemoryError(
            "Refusing to load {}: {:.1f} GB of sparse pixels is above the {:.1f} GB "
            "limit. Load a prefiltered file with prefiltered=True, or keep only the "
            "base columns with keep_derived=False, or process the file in chunks.".format(
                h5name, need_gb, limit_gb))
    sparse_cuda_dict = {}
    with h5py.File(h5name, 'r') as hin:
        sparse_cuda_dict['rows'] = hin['rows'][()]
        sparse_cuda_dict['cols'] = hin['cols'][()]
        sparse_cuda_dict['intensities'] = hin['intensities'][()]
        sparse_cuda_dict['nnzs'] = hin['nnzs'][()]
        sparse_cuda_dict['nnzs_sum'] = hin['nnzs_sum'][()]
        sparse_cuda_dict['dty_indices'] = hin['dty_indices'][()]
        sparse_cuda_dict['dtys'] = hin['dtys'][()]
        sparse_cuda_dict['rots'] = hin['rots'][()]
        sparse_cuda_dict['nr_rot_per_dty'] = hin['nr_rot_per_dty'][()]
        for key in ['gxyz', 'ds', 'eta_deg', 'dty_positions', 'rot_angles', 'rot_start_each_dty']:
            if key in hin:
                sparse_cuda_dict[key] = hin[key][()]
        if hin.attrs.get('filter_parameters'):
            sparse_cuda_dict['filter_parameters'] = json.loads(hin.attrs['filter_parameters'])
    if verbose >= 2:
        print("Finished reading data from {}".format(h5name))
    return sparse_cuda_dict


def _read_sparse_scans(ds, f2scan, chunk_size, verbose):
    """Convert sparse scans without writing an HDF5 cache."""
    if verbose >= 1:
        logging.info("Converting sparse scans to CUDA-compatible peaks ...")
    if f2scan:
        return read_sparse_from_f2scan(ds)
    return read_sparse_from_all_scans(ds, chunk_size=chunk_size)


def auto_load_sparse_cuda(ds, cuda_peakfile='sparse_cuda.h5', f2scan=False, chunk_size=50, verbose=1, max_memory_gb=None):
    """
    automatic reading and writing sparse_cuda peaks from sparse files
    function to call read_sparse_cuda and write_sparse_cuda
    """
    # read sparse file and convert to cuda-compatible peaks
    h5name = os.path.join(ds.analysispath, cuda_peakfile)
    if not os.path.exists(h5name):
        sparse_cuda_dict = _read_sparse_scans(ds, f2scan, chunk_size, verbose)
        try:
            write_sparse_cuda(h5name, sparse_cuda_dict)
        except Exception as e:
            logging.error('Not able to write the output because of {}'.format(e))
    else:
        if verbose >= 2:
            logging.info("Found {}; Read data directly from this file ...".format(h5name))
        sparse_cuda_dict = read_sparse_cuda(h5name, verbose, max_memory_gb=max_memory_gb)
    return sparse_cuda_dict


REQUIRED_SPARSE_CUDA_KEYS = ('rows', 'cols', 'intensities', 'nnzs', 'nnzs_sum',
                             'dty_indices', 'dtys', 'rots', 'nr_rot_per_dty')


def _filter_mismatch(stored, requested):
    for key, value in requested.items():
        old = stored.get(key)
        if isinstance(value, float) and isinstance(old, (int, float)):
            if abs(value - old) <= 1e-12 * max(1.0, abs(value)):
                continue
        if value != old:
            return "filter_parameters[{}] is {} in the file but {} was requested".format(
                key, old, value)
    return None


def check_prefiltered_sparse_cuda(sparse_cuda_dict, phase_str, dsmin=None, dsmax=None,
                                  ds_tol=None, thres_int=None, verbose=1):
    """Validate a prefiltered file and warn when its recorded settings differ."""
    missing = [key for key in REQUIRED_SPARSE_CUDA_KEYS if key not in sparse_cuda_dict]
    if missing:
        raise ValueError("prefiltered sparse_cuda file lacks {}".format(missing))
    stored = sparse_cuda_dict.get('filter_parameters')
    if not stored:
        if verbose >= 1:
            logging.warning("prefiltered=True but the file records no filter_parameters; "
                            "cannot verify which pixels were kept")
        return
    requested = {'phase_str': phase_str, 'dsmin': dsmin, 'dsmax': dsmax,
                 'ds_tol': ds_tol, 'thres_int': thres_int}
    reason = _filter_mismatch(stored, requested)
    if reason and verbose >= 1:
        logging.warning(reason)


def _sparse_filter_parameters(path):
    """Inspect the header before allocating any detector arrays."""
    with h5py.File(path, 'r') as h5:
        missing = [key for key in REQUIRED_SPARSE_CUDA_KEYS if key not in h5]
        if missing:
            raise ValueError("Missing sparse columns {}".format(missing))
        stored = json.loads(h5.attrs.get('filter_parameters') or '{}')
        if stored is None:
            return {}
        if not isinstance(stored, dict):
            raise ValueError("Invalid filter_parameters")
        return stored


def _sparse_cache_paths(path):
    """Include the numbered siblings published by _save_prefiltered_cache."""
    stem, ext = os.path.splitext(path)
    sibling = stem + '_prefiltered' + ext
    yield path
    yield sibling
    directory, prefix = os.path.split(stem + '_prefiltered_')
    for name in sorted(os.listdir(directory)):
        base, suffix = os.path.splitext(name)
        if suffix == ext and base.startswith(prefix) and base[len(prefix):].isdigit():
            yield os.path.join(directory, name)


def _find_sparse_cache(path, settings):
    """Return a matching cache or an unfiltered source and a safe output path."""
    raw = None
    stem, ext = os.path.splitext(path)
    output = stem + '_prefiltered' + ext if os.path.exists(path) else path
    for candidate in _sparse_cache_paths(path):
        if not os.path.isfile(candidate):
            continue
        try:
            stored = _sparse_filter_parameters(candidate)
        except (ValueError, TypeError, IOError) as exc:
            logging.warning("Cannot verify sparse cache %s: %s", candidate, exc)
            continue
        if not stored:
            if candidate == path:
                raw = path
            continue
        origin = stored.get('source')
        if raw and origin != raw:
            continue
        if (origin in (path, os.path.join(os.path.dirname(path), 'sparse_cuda.h5'))
                and os.path.isfile(origin) and os.path.getmtime(candidate) < os.path.getmtime(origin)):
            logging.warning("Skipping %s because %s is newer", candidate, origin)
            continue
        reason = _filter_mismatch(stored, settings)
        if reason:
            if candidate == path:
                logging.warning("Skipping %s: %s", candidate, reason)
            continue
        return candidate, None
    return raw, output


def _save_prefiltered_cache(path, sparse, settings):
    """Publish a complete filtered file without replacing an existing cache."""
    fd, pending = tempfile.mkstemp(prefix=".sparse-prefilter-", suffix=".h5",
                                   dir=os.path.dirname(path))
    os.close(fd)
    try:
        write_sparse_cuda(pending, sparse, filter_parameters=settings)
        stem, ext = os.path.splitext(path)
        version = 0
        while True:
            output = path if version == 0 else "{}_{}{}".format(stem, version, ext)
            try:
                if os.name == 'nt':
                    os.rename(pending, output)
                else:
                    os.link(pending, output)
                return output
            except OSError as exc:
                if exc.errno != errno.EEXIST:
                    raise
                version += 1
    finally:
        if os.path.exists(pending):
            os.remove(pending)


def auto_load_and_filter_sparse_cuda(dset_file, phase_str, dsmin=None, dsmax=None, ds_tol=None, y0=0, is_um_by_default=True, thres_int=None, cf_template=None, gv_tol=0.1,
                                     cone_beam_flag=False, cuda_peakfile='sparse_cuda.h5', max_grid_dim=2e9, f2scan=False, chunk_size=50, verbose=1,
                                     prefiltered=False, keep_derived=False, max_memory_gb=None):
    """
    automatic reading, writing and filtering sparse_cuda peaks from sparse files
    function to call auto_load_sparse_cuda and compute_gxyz_gpu
    Filtering will be automatically applied to the sparse pixels, if anyone of the following arguments is not None:
    1) dsmin, minimum ds
    2) dsmax, maximum ds
    3) ds_tol, ds_tol around each ucell.ringds
    4) thres_int, threshold intensity
    5) cf_template combined with gv_tol, cf peaks with g-vectors to filter within gv_tol, the intention is to find sparse pixels for indexed reflections
    Args:
        dset_file (str): dataset file name
        phase_str (str): phase name
        dsmin (float): minimum d-star [angstrom^-1]
        dsmax (float): maximum d-star [angstrom^-1]
        ds_tol (float): ds tolerance
        y0 (float): shift of center-of-rotation in microns
        is_um_by_default (bool): flag of y0 default unit
        cone_beam_flag (bool): False by default
        max_grid_dim (int): maximum grid dimension 0, e.g. Maximum grid dimensions: 2147483647, 65535, 65535 for 48 GB A40 GPU
        chunk_size (int): chunk size for reading sparse pixels file
        cuda_peakfile (str): cuda peaks filename excluding the analysis path
        verbose (int): 0, 1 or 2, verbose level
        prefiltered (bool): reuse the file or a filtered sibling with matching
            filter_parameters. Filter an unmarked file once. Rebuild incompatible
            caches from source scans without overwriting existing files.
        keep_derived (bool): keep gxyz, ds, eta_deg, dty_positions and rot_angles in
            the filtered result; the reconstruction path does not need them
        max_memory_gb (float): refuse to load a sparse file larger than this
    Returns:
        sparse_cuda_dict_filtered (dict): with gx, gy, gz, ds, eta_deg added and may be filtered by dis_tol and/or dsmax, cf_template
    """
    ds = ImageD11.sinograms.dataset.load(dset_file)

    source = os.path.abspath(os.path.join(ds.analysispath, cuda_peakfile))
    cache_path = None
    if prefiltered:
        settings = dict(phase_str=phase_str, dsmin=dsmin, dsmax=dsmax, ds_tol=ds_tol,
                        thres_int=thres_int, y0=y0, is_um_by_default=is_um_by_default,
                        f2scan=f2scan, used_cf_template=cf_template is not None)
        if cf_template is not None:
            settings['gv_tol'] = gv_tol
        settings = {key: value.tolist() if isinstance(value, (np.ndarray, np.generic)) else value
                    for key, value in settings.items()}
        selected, cache_path = _find_sparse_cache(source, settings)
        if selected is None and source == os.path.abspath(os.path.join(ds.analysispath, 'sparse_cuda_filter.h5')):
            raw = os.path.abspath(os.path.join(ds.analysispath, 'sparse_cuda.h5'))
            if os.path.isfile(raw):
                selected, raw_output = _find_sparse_cache(raw, settings)
                if raw_output is None:
                    cache_path = None
        if cache_path is None:
            logging.info("Reusing prefiltered sparse pixels from %s", selected)
            sparse_cuda_dict = read_sparse_cuda(selected, verbose, max_memory_gb=max_memory_gb)
            sparse_cuda_dict['_sparse_source'] = selected + " (prefiltered file)"
            return sparse_cuda_dict
        if selected is not None:
            source = selected
            logging.warning("Sparse file %s has no filter_parameters metadata. Filtering its pixels in memory.",
                            source)
            sparse_cuda_dict = read_sparse_cuda(source, verbose, max_memory_gb=max_memory_gb)
        else:
            logging.warning("No matching prefiltered sparse file for %s. Filtering source scans in memory.", source)
            sparse_cuda_dict = _read_sparse_scans(ds, f2scan, chunk_size, verbose)
            source = os.path.abspath(dset_file) + " (dataset scan links)"
    else:
        sparse_cuda_dict = auto_load_sparse_cuda(
            ds, cuda_peakfile=cuda_peakfile, chunk_size=chunk_size, f2scan=f2scan,
            verbose=verbose, max_memory_gb=max_memory_gb)

    # filter sparse pixels
    sparse_cuda_dict_filtered = compute_gxyz_gpu(dset_file, phase_str, dsmin = dsmin, dsmax = dsmax, ds_tol = ds_tol, thres_int = thres_int,
                                                 cf_template = cf_template, gv_tol = gv_tol, y0 = y0, is_um_by_default = is_um_by_default,
                                                 sparse_cuda_dict = sparse_cuda_dict, cuda_peakfile = cuda_peakfile, f2scan = f2scan, verbose=verbose,
                                                 keep_derived=keep_derived)
    del sparse_cuda_dict
    gc.collect()
    if cache_path is not None:
        settings.update(source=source, gv_tol=gv_tol.tolist() if isinstance(gv_tol, np.generic) else gv_tol)
        saved = _save_prefiltered_cache(cache_path, sparse_cuda_dict_filtered, settings)
        sparse_cuda_dict_filtered['filter_parameters'] = settings
        logging.info("Saved filtered sparse pixels to %s. Use this file with prefiltered=True.", saved)
    sparse_cuda_dict_filtered['_sparse_source'] = source + " (filtered in memory)"
    return sparse_cuda_dict_filtered


def compute_gxyz_cpu(pos, S, pixel_exp_y, pixel_exp_z, dty_positions, rot_angles, RotDet, param):
    """
    cpu version for computing [gx, gy, gz, ds, eta_deg] from peak positions on the detector, more suitable for cf peaks
    equivalent to the cuda gpu code
    Args:
        pos (numpy array): 1*3 array, normally [0, 0, 0]
        S (numpy array): 3*3 shape
        pixel_exp_y: 1D numpy array [pixel]
        pixel_exp_z: 1D numpy array [pixel]
        dty_positions: Scan translations [mm], retained for API compatibility.
            As in the CUDA kernel, pos alone sets the scattering origin.
        rot_angles: 1D numpy array [deg]
        RotDet: 3*3 numpy array
        param: list of 14 parameters
    Returns:
        out: N*5 numpy array containing [gx, gy, gz, ds, eta_deg]
    Example to use for cf peaks:
        pos = [0, 0, 0]
        pars = ImageD11.parameters.read_par_file(ds.parfile)
        p = pars_conversion.convert_ImageD11pars2p(pars)
        if p['flip_lr_flag']:
            flip_lr_flag = 1
        else:
            flip_lr_flag = 0
        if p['flip_ud_flag']:
            flip_ud_flag = 1
        else:
            flip_ud_flag = 0
        param = [p['Energy'], p['Lsam2det'], p['dety00'], p['detz00'], p['dety0'], p['detz0'],
                 p['pixelysize'], p['pixelzsize'], p['detysize'], p['detzsize'], y0/1000,
                 flip_lr_flag, flip_ud_flag, 0]
        param = np.asarray(param, dtype='float')
        out = compute_gxyz_cpu(pos, p['S'], cf_strong.fc, cf_strong.sc, cf_strong.dty/1000, cf_strong.omega, p['RotDet'], param)
    """
    
    RotDet = np.asarray(RotDet, dtype='float').flatten()
    
    # --- unpack parameters ---
    Klen = param[0] / 12.3984
    Lsam2det = param[1]
    dety00, detz00 = param[2], param[3]
    dety0, detz0 = param[4], param[5]
    pixelysize, pixelzsize = param[6], param[7]
    detysize, detzsize = int(param[8]), int(param[9])
    flip_lr_flag, flip_ud_flag = int(param[11]), int(param[12])
    cone_beam_flag = int(param[13])

    nr = len(pixel_exp_y)
    out = np.zeros((nr, 5), dtype=np.float32)

    # --- precompute detector tilt ---
    d_tr = np.array([
        RotDet[0]*Lsam2det + RotDet[3]*dety00 + RotDet[6]*detz00,
        RotDet[1]*Lsam2det + RotDet[4]*dety00 + RotDet[7]*detz00,
        RotDet[2]*Lsam2det + RotDet[5]*dety00 + RotDet[8]*detz00
    ])
    Lsam2det_tr = d_tr[0] if abs(RotDet[0]) < 1e-10 else d_tr[0]/RotDet[0]

    for i in range(nr):
        dety = pixel_exp_y[i]
        detz = pixel_exp_z[i]
        rot = rot_angles[i]

        # --- rotation matrix ---
        omega = np.deg2rad(rot)
        c, s = np.cos(omega), np.sin(omega)
        Omega = np.array([[c, -s, 0],
                          [s,  c, 0],
                          [0,  0, 1]])

        # --- sample position ---
        SamposW = np.dot(Omega, np.dot(S, pos))

        center = np.array([Lsam2det_tr, SamposW[1], SamposW[2]])

        # --- detector coordinates ---
        dety_mm = -(((detysize - dety) - dety0) if flip_lr_flag else (dety - dety0)) * pixelysize
        detz_mm = -(((detzsize - detz) - detz0) if flip_ud_flag else (detz - detz0)) * pixelzsize

        # --- Kin ---
        if cone_beam_flag:
            Kin = center - SamposW
            Kin_norm = np.linalg.norm(Kin)
            Kin_unit = Kin / Kin_norm if Kin_norm > 1e-10 else np.array([1.0, 0.0, 0.0])
        else:
            Kin_unit = np.array([1.0, 0.0, 0.0])

        # --- Kout ---
        Kout = np.array([
            Lsam2det_tr - SamposW[0],
            dety_mm - SamposW[1],
            detz_mm - SamposW[2]
        ])
        Kout_norm = np.linalg.norm(Kout)
        Kout_unit = Kout / Kout_norm if Kout_norm > 1e-10 else np.array([1.0, 0.0, 0.0])

        # --- scattering geometry ---
        dot = np.clip(np.dot(Kin_unit, Kout_unit), -1.0, 1.0)
        ttheta = np.arccos(dot)

        diff = Kout_unit - Kin_unit
        diff_norm = np.linalg.norm(diff)
        G_unit = diff / diff_norm if diff_norm > 1e-10 else np.zeros(3)

        # --- eta ---
        g_norm = np.linalg.norm(G_unit[1:])
        if g_norm < 1e-10:
            eta = 0.0
        else:
            cos_eta = np.clip(G_unit[2] / g_norm, -1.0, 1.0)
            eta = np.arccos(cos_eta)
            if G_unit[1] > 0:
                eta = 2*np.pi - eta

        # --- d-star ---
        ds = 2 * np.sin(ttheta / 2.0) * Klen

        # --- back transform ---
        tmp = np.dot(Omega.T, ds * G_unit)
        Gs = np.dot(S, tmp)

        out[i] = [Gs[0], Gs[1], Gs[2], ds, np.rad2deg(eta)]

    return out


def compute_gxyz_gpu(dset_file, phase_str, pos = None, dsmin = None, dsmax = None, ds_tol = None, thres_int = None, cf_template = None, gv_tol = 0.01,
                     y0 = 0, is_um_by_default = True, cone_beam_flag = False, max_grid_dim = 2e9, chunk_size = 50, sparse_cuda_dict = None, cuda_peakfile = 'sparse_cuda.h5', f2scan = False, verbose=1,
                     keep_derived=False):
    """
    gpu version for computing [gx, gy, gz, ds, eta_deg] from peak positions on the detector, more suitable for all sparse pixels
    chunk dtys to compute approximate constant number of pixels if there are too many sparse pixels
    if filtering will be automatically applied to the sparse pixels, if anyone of the following arguments is not None:
    1) dsmin, minimum ds
    2) dsmax, maximum ds
    3) ds_tol, ds_tol around each value ds_all list
    4) thres_int, threshold intensity
    5) cf_template combined with gv_tol, cf peaks with g-vectors to filter within gv_tol, the intention is to find sparse pixels for indexed reflections
    Args:
        dset_file (str): dataset file name
        phase_str (str): phase name
        pos (array): diffraction origin position [mm]
        dsmin (float): minimum d-star [angstrom^-1]
        dsmax (float): maximum d-star [angstrom^-1]
        ds_tol (float): ds tolerance
        thres_int (float): threshold intensity
        y0 (float): shift of center-of-rotation in microns
        is_um_by_default (bool): flag for y0 default unit
        cone_beam_flag (bool): False by default
        max_grid_dim (int): maximum grid dimension 0, e.g. Maximum grid dimensions: 2147483647, 65535, 65535 for 48 GB A40 GPU
        chunk_size (int): chunk size for reading sparse pixels file
        sparse_cuda_dict (dict): sparse cuda peaks dictionary
        cuda_peakfile (str): cuda peaks filename excluding the analysis path
        verbose (int): 0, 1 or 2, verbose level
        keep_derived (bool): keep gxyz, ds, eta_deg, dty_positions and rot_angles in
            the result; False keeps only the columns the reconstruction uses
    Returns:
        sparse_cuda_dict (dict): with gx, gy, gz, ds, eta_deg added and may be filtered by dis_tol and/or dsmax, cf_template
    """
    start_time = time.perf_counter()
    ds = ImageD11.sinograms.dataset.load(dset_file)
    if verbose >= 1:
        logging.info('Loading par file:')
        logging.info(ds.parfile)
    pars = ImageD11.parameters.read_par_file(ds.parfile)
    p = pars_conversion.convert_ImageD11pars2p(pars)
    # load phases from parameter file
    ds.phases = ds.get_phases_from_disk()
    ucell = ds.phases.unitcells[phase_str]

    if pos is None:
        pos = [0, 0, 0]
    pos = np.asarray(pos, dtype = 'float')
    # estimate ds_max
    ttheta = np.arctan(np.sqrt((p['detysize']/2*p['pixelysize'])**2 + (p['detzsize']/2*p['pixelzsize'])**2) / p['Lsam2det']) # maximum two-theta [rad]    
    if dsmax is None:
        dsmax = 2*np.sin(ttheta/2)/p['wavelength']
    if verbose >= 1:
        logging.info("Estimated maximum two-theta = {} deg, I will use dsmax = {} A^-1".format(np.degrees(ttheta), dsmax))
        logging.info('Loading hkl from {} unitcell'.format(phase_str))
    
    ucell.makerings(dsmax+0.1)
    ds_all, _ = forward_model.get_hkls(ucell, dsmax=dsmax)
    # read sparse file and convert to cuda-compatible peaks
    if sparse_cuda_dict is None:
        sparse_cuda_dict = auto_load_sparse_cuda(ds, cuda_peakfile=cuda_peakfile, chunk_size=chunk_size, f2scan=f2scan, verbose=verbose)
    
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
    if is_um_by_default:
        y0 = y0 / 1000.0 # convert to [mm]
    if p['flip_lr_flag']:
        flip_lr_flag = 1
    else:
        flip_lr_flag = 0
    if p['flip_ud_flag']:
        flip_ud_flag = 1
    else:
        flip_ud_flag = 0
    if cone_beam_flag:
        cone_beam_flag = 1
    else:
        cone_beam_flag = 0
    param = [p['Energy'], p['Lsam2det'], p['dety00'], p['detz00'], p['dety0'], p['detz0'],
         p['pixelysize'], p['pixelzsize'], p['detysize'], p['detzsize'], y0,
         flip_lr_flag, flip_ud_flag, cone_beam_flag]
    param = np.asarray(param, dtype='float')
    if verbose >=2:
        logging.info('Start gpu calculation ...')

    nr_pixel = sparse_cuda_dict['rows'].shape[0]
    nr_rot_per_dty = sparse_cuda_dict['nr_rot_per_dty']
    # Process data in chunks with optional garbage collection
    chunk_pixels = int(0.95*max_grid_dim/10) # memory consuming variables are rows, cols, intensities, will add dty_positions, rot_angles and output*5
    n_chunks = (nr_pixel + chunk_pixels - 1) // chunk_pixels
    
    # Split dty into chunks such that each chunk has ~chunk_size pixels
    n_dty = len(sparse_cuda_dict['dty_indices'])
    counts_per_dty = np.zeros((len(sparse_cuda_dict['dty_indices'])), dtype='int32')
    counts_per_dty[0:-1] = (sparse_cuda_dict['dty_indices'][1:] - sparse_cuda_dict['dty_indices'][:-1]).ravel()
    counts_per_dty[-1] = nr_pixel - sparse_cuda_dict['dty_indices'][-1]

    # find start_dty and end_dty for each chunk
    chunks_dty = []
    start = 0
    acc_pixels = 0
    for i in range(n_dty):
        acc_pixels += counts_per_dty[i]
        # if exceed threshold → cut chunk
        if acc_pixels >= chunk_pixels:
            chunks_dty.append((start, i+1))
            start = i + 1
            acc_pixels = 0
    # leftover
    if start < n_dty-1:
        chunks_dty.append((start, n_dty))

    sp = SparsePixel()
    start_idxs = []
    all_outputs = []
    if len(chunks_dty) > 1:
        nr_pixel_removed = np.zeros((len(chunks_dty)+1,1), dtype='int32')
    else:
        nr_pixel_removed = np.array([0, 0], dtype='int32')
    nnzs_global_cumsum = np.cumsum(sparse_cuda_dict['nnzs'])
    for i, (start_dty, end_dty) in enumerate(chunks_dty):
        # pixel indices
        start_idx = sparse_cuda_dict['dty_indices'][start_dty].item()
        if end_dty < n_dty-1:
            end_idx = sparse_cuda_dict['dty_indices'][end_dty].item()
        else:
            end_idx = nr_pixel
        if verbose >= 0:
            logging.info('**************************Processing chunk {}/{}: dty from {} to {} containing {}/{} pixels'.format(i+1, len(chunks_dty), start_dty, end_dty, end_idx - start_idx, nr_pixel))

        # Extract chunk
        pixel_exp_y_chunk = sparse_cuda_dict['cols'][start_idx:end_idx]
        pixel_exp_z_chunk = sparse_cuda_dict['rows'][start_idx:end_idx]

        # find rotation angles and dty positions
        idxs = np.arange(start_idx, end_idx)
        frame_idx = np.searchsorted(nnzs_global_cumsum, idxs, side='right') # find the frame indices
        dty_idx = frame_idx // nr_rot_per_dty
        rot_idx = frame_idx
        if 'dty_positions' in sparse_cuda_dict.keys() and sparse_cuda_dict['dty_positions'].shape == sparse_cuda_dict['rots'].shape:
            # take the real dty values, which are different from the mean value for f2scan. But the difference should be smaller than 0.5*dty step
            if is_um_by_default:
                dty_positions_chunk = sparse_cuda_dict['dty_positions'][frame_idx]/1000  # [mm]
            else:
                dty_positions_chunk = sparse_cuda_dict['dty_positions'][frame_idx]       # [mm]
        else:
            if is_um_by_default:
                dty_positions_chunk = sparse_cuda_dict['dtys'][dty_idx]/1000.0   # [mm]
            else:
                dty_positions_chunk = sparse_cuda_dict['dtys'][dty_idx]          # [mm]
        rot_angles_chunk = sparse_cuda_dict['rots'][rot_idx]
        
        output_chunk = sp.run(pos, S, pixel_exp_y_chunk, pixel_exp_z_chunk, dty_positions_chunk, rot_angles_chunk, RotDet, param)
        output_chunk = np.concatenate([output_chunk, dty_positions_chunk[:, None], rot_angles_chunk[:, None]], axis=1).astype(np.float32)
        if isinstance(output_chunk, np.ndarray) and verbose >= 1:
            memory_bytes = output_chunk.nbytes
            memory_gb = memory_bytes / (1024 * 1024 * 1024)
            logging.info('output_chunk memory: {:.2f} GB'.format(memory_gb))
        # Cleanup GPU memory
        sp.__del__()

        if output_chunk.size and isinstance(output_chunk, np.ndarray):
            sparse_cuda_dict_temp = {}
            for key in ['rows','cols','intensities']:
                sparse_cuda_dict_temp[key] = sparse_cuda_dict[key][start_idx:end_idx]
                
            sparse_cuda_dict_temp['nnzs'] = sparse_cuda_dict['nnzs'][start_dty*nr_rot_per_dty:end_dty*nr_rot_per_dty]
            sparse_cuda_dict_temp['nnzs_sum'] = sparse_cuda_dict['nnzs_sum'][start_dty*nr_rot_per_dty:end_dty*nr_rot_per_dty]
            sparse_cuda_dict_temp['dty_indices'] = sparse_cuda_dict['dty_indices'][dty_idx[0]: dty_idx[-1]+1] - start_idx # minus the starting pixel
            sparse_cuda_dict_temp['dtys'] = sparse_cuda_dict['dtys'][start_dty:end_dty]
            sparse_cuda_dict_temp['rots'] = sparse_cuda_dict['rots'][start_dty*nr_rot_per_dty:end_dty*nr_rot_per_dty]
            sparse_cuda_dict_temp['nr_rot_per_dty'] = sparse_cuda_dict['nr_rot_per_dty']
        
            # from the output
            sparse_cuda_dict_temp['gxyz'] = output_chunk[:,0:3]
            sparse_cuda_dict_temp['ds'] = output_chunk[:,3]
            sparse_cuda_dict_temp['eta_deg'] = output_chunk[:,4]
            sparse_cuda_dict_temp['dty_positions'] = output_chunk[:,5]
            sparse_cuda_dict_temp['rot_angles'] = output_chunk[:,6]

            sparse_cuda_dict_temp_filtered = filter_sparse_cuda_dict(sparse_cuda_dict_temp, dsmin = dsmin, dsmax = dsmax, ds_tol = ds_tol, thres_int = thres_int, cf_template = cf_template,
                                                                gv_tol = gv_tol, ds_all = ds_all, verbose=verbose)
            # number of pixels filtered
            nr_pixel_removed[i+1] = sparse_cuda_dict_temp['rows'].shape[0] - sparse_cuda_dict_temp_filtered['rows'].shape[0]
            if verbose >= 0:
                print("start_idx = {} and {} pixels have been removed.".format(start_idx, nr_pixel_removed[i+1]))
            if not keep_derived:
                for key in ('gxyz', 'ds', 'eta_deg', 'dty_positions', 'rot_angles'):
                    sparse_cuda_dict_temp_filtered.pop(key, None)
            start_idxs.append(start_idx - np.sum(nr_pixel_removed[0:i+1]))
            all_outputs.append(sparse_cuda_dict_temp_filtered)

    # assemble outputs
    tmp = defaultdict(list)
    for output, start_idx in zip(all_outputs, start_idxs):
        for key, val in output.items():
            if key in ['rows', 'cols', 'intensities', 'nnzs', 'nnzs_sum', 'gxyz', 'ds', 'eta_deg', 'dty_positions', 'rot_angles', 'dtys', 'rots']:
                tmp[key].append(val)
            elif key in ['dty_indices']:
                tmp[key].append(val + start_idx)
    # concatenate once (much faster)
    sparse_cuda_dict_filtered = {key: np.concatenate(vals) for key, vals in tmp.items()}
    sparse_cuda_dict_filtered['nr_rot_per_dty'] = nr_rot_per_dty
    if 'rot_start_each_dty' in sparse_cuda_dict.keys():
        sparse_cuda_dict_filtered['rot_start_each_dty'] = sparse_cuda_dict['rot_start_each_dty']
        print('I got the key of rot_start_each_dty back.')
    print("********************************* {} pixels are reduced to {} pixels now.".format(sparse_cuda_dict['rows'].shape[0], sparse_cuda_dict_filtered['rows'].shape[0]))
    if verbose >= 2:
        logging.info('Finished GPU calculation for all chunks...')
    end_time = time.perf_counter()
    del sparse_cuda_dict
    gc.collect()
    print("Total execution time: {:.4f} seconds".format(end_time - start_time))
    
    return sparse_cuda_dict_filtered


def filter_sparse_cuda_dict(sparse_cuda_dict, dsmin = None, dsmax = None, ds_tol = None, thres_int = None, cf_template = None, gv_tol = 0.01,
                            ds_all = None, verbose=1):
    """
    filtering sparse_cuda_dict, if anyone of the following arguments is not None:
    1) dsmin, minimum ds
    2) dsmax, maximum ds
    3) ds_tol, ds_tol around each value ds_all list
    4) thres_int, intensity threshold
    5) cf_template combined with gv_tol, cf peaks with g-vectors to filter within gv_tol, the intention is to find sparse pixels for indexed reflections
    Args:
        sparse_cuda_dict (dict): sparse cuda peaks dictionary, with gx, gy, gz, ds, eta_deg
        dsmin (float): minimum d-star [angstrom^-1]
        dsmax (float): maximum d-star [angstrom^-1]
        ds_tol (float): ds tolerance
        thres_int (float): intensity threshold
        cf_stemplate (class): ImageD11 column file object, which is normally matched peaks with a certain grain
        gv_tol (float): tolerance of g-vector
        ds_all (list): list of ds, usually ds_all, _ = forward_model.get_hkls(ucell, dsmax=dsmax)
        verbose (int): 0, 1 or 2, verbose level
    Returns:
        sparse_cuda_dict_filtered (dict): filtered by dis_tol and/or dsmax, cf_template
    """
    if any(x is not None for x in (dsmin, dsmax, ds_tol, thres_int, cf_template)):
        # ############################ filter sparse_pixel
        mask = np.ones_like(sparse_cuda_dict['ds'], dtype=bool)
        if dsmin is not None:
            mask &= (sparse_cuda_dict['ds'] >= dsmin)
            logging.info("I will apply ds >= {} to filter sparse pixels".format(dsmin))
        if dsmax is not None:
            mask &= (sparse_cuda_dict['ds'] <= dsmax)
            logging.info("I will apply ds <= {} to filter sparse pixels".format(dsmax))
        if ds_tol is not None:
            close_mask = np.zeros_like(sparse_cuda_dict['ds'], dtype=bool)
            for val in ds_all:
                close_mask |= (np.abs(sparse_cuda_dict['ds'] - val) <= ds_tol)
            mask &= close_mask
            del close_mask
            gc.collect()
            logging.info("I will apply ds around {} with ds_tol <= {} to filter sparse pixels".format(ds_all, ds_tol))
        if thres_int is not None:
            mask &= (sparse_cuda_dict['intensities'] >= thres_int)
            logging.info("I will apply intensities >= {} to filter sparse pixels".format(thres_int))
        if cf_template is not None:
            try:
                from scipy.spatial import cKDTree
                close_mask = np.zeros_like(sparse_cuda_dict['ds'], dtype=bool)
                cf_gxyz = np.vstack([cf_template.gx, cf_template.gy, cf_template.gz]).T
                cf_gxyz_tree = cKDTree(cf_gxyz)
                # Process in batches to reduce memory and allow early stopping
                n_points = sparse_cuda_dict['gxyz'].shape[0]
                batch_size = min(int(1e8), sparse_cuda_dict['gxyz'].shape[0])
                for start in range(0, n_points, batch_size):
                    end = min(start + batch_size, n_points)
                    batch_gxyz = sparse_cuda_dict['gxyz'][start:end]
                    # Query batch
                    distances, _ = cf_gxyz_tree.query(batch_gxyz, k=1)
                    batch_mask = distances <= gv_tol
                    close_mask[start:end] = batch_mask
                    if verbose >= 1 and (start // batch_size) % 10 == 0:
                        logging.info("Processed {}/{} points".format(end, n_points))
                
                print("Found {} matching points".format(np.sum(close_mask)))
                mask &= close_mask
                del close_mask
                gc.collect()
                logging.info("I will apply cf_template with {} peaks filter sparse pixels".format(cf_template.nrows))
            except Exception as e:
                logging.error("Failed with cf_template filter: {}".format(e))

        # get the old mapping
        old_cumsum = np.cumsum(sparse_cuda_dict['nnzs'])
        # idxs = np.arange(len(mask))
        # frame_idx = np.searchsorted(old_cumsum, idxs, side='right')
        # apply mask
        # frame_idx = frame_idx[mask]

        valid_idx = np.nonzero(mask)[0]
        frame_idx = np.searchsorted(old_cumsum, valid_idx, side='right')
    
        # recompute nnzs
        num_frames = len(sparse_cuda_dict['nnzs'])
        new_nnzs = np.bincount(frame_idx, minlength=num_frames)
    
        # recompute nnzs_sum
        if len(new_nnzs) == len(sparse_cuda_dict['dtys'])*sparse_cuda_dict['nr_rot_per_dty'] + 1:
            new_nnzs = new_nnzs[:-1]
        elif len(new_nnzs) == len(sparse_cuda_dict['dtys'])*sparse_cuda_dict['nr_rot_per_dty'] - 1:
            print("Warning: padding one missing frame with zero.")
            new_nnzs = np.append(new_nnzs, 0)
    
        nnzs_2d = new_nnzs.reshape(len(sparse_cuda_dict['dtys']), sparse_cuda_dict['nr_rot_per_dty'])
        # nnzs_sum_new = np.cumsum(nnzs_2d, axis=1).reshape(-1)
        # corrected to start-offset convention on Sep 24th, 2026
        ends = np.cumsum(nnzs_2d, axis=1)
        starts = ends - nnzs_2d
        nnzs_sum_new = starts.reshape(-1).astype(nnzs_2d.dtype)
        
        # update dty_indices
        nnz_per_dty = nnzs_2d.sum(axis=1)
        dty_indices_new = np.zeros(len(sparse_cuda_dict['dtys']), dtype=int)
        dty_indices_new[1:] = np.cumsum(nnz_per_dty[:-1])
        
        # get the new sparse pixels
        sparse_cuda_dict_filtered = {}
        sparse_cuda_dict_filtered['rows'] = sparse_cuda_dict['rows'][mask]
        sparse_cuda_dict_filtered['cols'] = sparse_cuda_dict['cols'][mask]
        sparse_cuda_dict_filtered['intensities'] = sparse_cuda_dict['intensities'][mask]
        sparse_cuda_dict_filtered['nnzs'] = new_nnzs
        sparse_cuda_dict_filtered['nnzs_sum'] = nnzs_sum_new
        sparse_cuda_dict_filtered['dty_indices'] = dty_indices_new
        sparse_cuda_dict_filtered['gxyz'] = sparse_cuda_dict['gxyz'][mask]
        sparse_cuda_dict_filtered['ds'] = sparse_cuda_dict['ds'][mask]
        sparse_cuda_dict_filtered['eta_deg'] = sparse_cuda_dict['eta_deg'][mask]
        sparse_cuda_dict_filtered['dty_positions'] = sparse_cuda_dict['dty_positions'][mask]
        sparse_cuda_dict_filtered['rot_angles'] = sparse_cuda_dict['rot_angles'][mask]
        for key in ['dtys', 'rots', 'nr_rot_per_dty', 'rot_start_each_dty']:
            if key in sparse_cuda_dict.keys():
                sparse_cuda_dict_filtered[key] = sparse_cuda_dict[key]
            else:
                print("{} does not exist in sparse_cuda_dict.keys()".format(key))
        if verbose >= 0:
            logging.info("Kept {} fraction of the original {} million sparse pixels.".format(sparse_cuda_dict_filtered['rows'].shape[0]/sparse_cuda_dict['rows'].shape[0],
                                                                         sparse_cuda_dict['rows'].shape[0]/1e6))
        del sparse_cuda_dict
        gc.collect()
        return sparse_cuda_dict_filtered
    else:
        logging.info("No filtering has been applied")
        return sparse_cuda_dict


def sparse_cuda_dict_delete_keys(sparse_cuda_dict, keys_to_delete=None, verbose=1):
    """
    delete certain keys in sparse_cuda_dict to release memory burden
    normally delete the new keys generated by compute_gxyz_gpu
    Args:
        sparse_cuda_dict (dict): sparse cuda peaks dictionary, with gx, gy, gz, ds, eta_deg
        keys_to_delete (list): list of keys to delete, by default ["ds", "gxyz", "eta_deg", "dty_positions", "rot_angles"]
        verbose (int): 0, 1 or 2, verbose level
    Returns:
        sparse_cuda_dict (dict): sparse cuda peaks dictionary with keys deleted
    """
    if keys_to_delete is None:
        keys_to_delete = ["ds", "gxyz", "eta_deg", "dty_positions", "rot_angles"]
    for k in keys_to_delete:
        sparse_cuda_dict.pop(k, None)
        if verbose >= 1:
            logging.info("{} has been deleted from sparse_cuda_dict".format(k))
    gc.collect()
    return sparse_cuda_dict


def plot_gxyz_3D(points, values, skip = 1, do_log = True, label_name = 'Intensity (log)', title_name = 'g-vector',
                 axes_label = ['gx', 'gy', 'gz'], cmap = 'RdBu_r', xlim = None, ylim = None, zlim = None, s=5):
    """
    plot gxyz in 3D colored by intensity
    """
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    # Color points by their values
    if do_log:
        scatter = ax.scatter(points[::skip, 0], points[::skip, 1], points[::skip, 2],
                     c=np.log10(values[::skip]), cmap=cmap, s=s, alpha=0.8)
    else:
        scatter = ax.scatter(points[::skip, 0], points[::skip, 1], points[::skip, 2],
                     c=values[::skip], cmap=cmap, s=s, alpha=0.8)
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax, shrink=0.5, aspect=10)
    cbar.set_label(label_name)
    ax.set_xlabel(axes_label[0])
    ax.set_ylabel(axes_label[1])
    ax.set_zlabel(axes_label[2])
    if xlim is not None:
        ax.set_xlim([xlim[0], xlim[1]])
    if ylim is not None:
        ax.set_ylim([ylim[0], ylim[1]])
    if zlim is not None:
        ax.set_zlim([zlim[0], zlim[1]])
    ax.set_box_aspect([1, 1, 1])
    ax.set_title(title_name)
    plt.tight_layout()
    plt.show()


def plot_gxyz_compare(cf_matched, sp_filtered, skip1=1, skip2=5, s=3):
    """
    comparative plots of g-vectors projected on to XY plane for matched cf and sparse_pixel
    example:
        plot_gxyz_compare(cf_matched, sp_filtered, skip1=1, skip2=5)
    """
    f, a = plt.subplots(1,2,sharex=True, sharey=True, figsize=(12,5))
    im1 = a[0].scatter(cf_matched.gx[::skip1], cf_matched.gy[::skip1], c=cf_matched.gz[::skip1], s=s)
    a[0].set_title('(a) g-vector for cf_matched')
    a[0].set_xlabel('gx', fontsize=14)
    a[0].set_ylabel('gy', fontsize=14)
    cbar = plt.colorbar(im1, ax=a[0], fraction=0.046, pad=0.04)
    cbar.ax.set_title('gz', fontsize=12, fontweight='medium', pad=8)
    cbar.ax.tick_params(labelsize=10)

    im2 = a[1].scatter(sp_filtered['gxyz'][::skip2,0], sp_filtered['gxyz'][::skip2,1], c=sp_filtered['gxyz'][::skip2,2], s=s)
    a[1].set_xlabel('gx', fontsize=14)
    a[1].set_ylabel('gy', fontsize=14)
    a[1].set_title('(b) g-vector for sparse_pixel')
    cbar = plt.colorbar(im2, ax=a[1], fraction=0.046, pad=0.04)
    cbar.ax.set_title('gz', fontsize=12, fontweight='medium', pad=8)
    cbar.ax.tick_params(labelsize=10)
    plt.tight_layout()
    plt.show()
