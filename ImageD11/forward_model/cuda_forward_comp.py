# cuda_forward_comp.py
# forward compute completeness and int_corr for each voxel inside the grain map
# int_corr is normalized intensity correlation considers the peak position and intensity:
# int_corr = sum(I_exp_intersected * I_pred)/( sqrt(sum(Iexp_intersected^2)) * sqrt(sum(Ipred^2)) )
# int_corr_eff = sum(I_exp_intersected * I_pred)/sqrt(sum(Ipred^2))
# completeness is computed by weighted distance to the theoretical position on both the detector frame and across rotation angles, accounting for intensity spread
# also contains a list of functions for cuda_forward_recon.py
# essetial required inputs:
#         ImageD11 dataset object
#         sparse files
#         phase_str
#         ds_maxd
#         y0
# since November 2025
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
import h5py
import os, sys
import argparse
import logging
import time
import matplotlib.pyplot as plt

import ImageD11.sinograms.dataset
import ImageD11.parameters
import ImageD11.cImageD11
from ImageD11.peakselect import select_ring_peaks_by_intensity

from ImageD11.forward_model import pars_conversion
from ImageD11.forward_model import forward_model
from ImageD11.forward_model import io
from ImageD11.forward_model import grainmaps
from ImageD11.forward_model.cuda_recon_engine import _prepare_regional_reflections

try:
    from ImageD11.forward_model.cuda_forward_calc import get_crystal_system_from_spacegroup
    from ImageD11.forward_model.cuda_forward_calc import get_grainmap_file_from_ds
    from ImageD11.forward_model.cuda_forward_calc import get_voxel_list_from_DS
    from ImageD11.forward_model.cuda_forward_calc import get_voxel_list_from_sample_mask
    from ImageD11.forward_model import cuda_sparse_pixel
except Exception as e:
    print("Failed to import: {}".format(e))
    print("Try again with the import")
    from cuda_forward_calc import get_crystal_system_from_spacegroup
    from cuda_forward_calc import get_grainmap_file_from_ds
    from cuda_forward_calc import get_voxel_list_from_DS
    from cuda_forward_calc import get_voxel_list_from_sample_mask
    import cuda_sparse_pixel

logging.basicConfig(
    level=logging.INFO,
    stream=sys.stdout,
    force=True
)

# Two CUDA kernels:
# (1)
# CUDA kernel code to compute forward completeness for a given reconstructed grain map
# It requires:
#            - a grain map containing UBI or UB for each voxel
#            - geometry parameters
#            - ds dataset class
#            - phase_str
#            - experimental sparse peaks file
#            - y0 in [um], which is not recorded with ds yet; it should be saved within ds in the future
# Example to run in command line
# si_gpu_short
# module load jupyter-slurm/2025.04.4
# python cuda_forward_comp -d processing_directory_containing_ds -p phase_str -y0 0
## write cuda peaks to "sparse_cuda.h5" and the fwd_comp output to "fwd_comp_{phase_str}.h5"
#
# (2)
# CUDA kernel to index orientation for a list of voxels defined by sample mask



cuda_code = """
#include <stddef.h>
#include <math.h>
#include <float.h>
#define PI 3.1415926f
// #define BLOCK_SIZE 64     // testing results: 72.0 s for BCZT_p1 and 1.70 s for A2050_DN340
//#define BLOCK_SIZE 128    // testing results: 70.8 s for BCZT_p1 and 1.63 s for A2050_DN340
#define BLOCK_SIZE 256    // testing results: 68.3 s for BCZT_p1 and 1.58 s for A2050_DN340
// #define BLOCK_SIZE 512       // testing results: 68.3 s for BCZT_p1 and 1.58 s for A2050_DN340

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


__device__ void beam_attenuation(const float pos_lab[3], float Lsam2det, float dety22, float detz22, float Rmax,
                                 float rou, float mass_abs, float *trans_factor)
{
    float L_NM = 0.0f;
    float L_MQ1 = 0.0f;
    // Incoming beam path for parallel beam
    if (pos_lab[0] + Rmax/2.0f > 0.0f)
        L_NM = pos_lab[0] + Rmax/2.0f;
    else
        L_NM = 0.0f;
        
    // Diffracted beam path
    float dx = Lsam2det - pos_lab[0];
    float dy = dety22 - pos_lab[1];
    float discriminant =
        2.0f*pos_lab[0]*pos_lab[1]*dx*dy +
        Rmax*Rmax * (dx*dx + dy*dy) -
        pos_lab[0]*pos_lab[0]*dy*dy -
        pos_lab[1]*pos_lab[1]*dx*dx;

    float t2;
    
    if (discriminant >= 0.0f) {
        t2 = (-pos_lab[0]*dx - pos_lab[1]*dy + sqrtf(discriminant)) / (dx*dx + dy*dy);
    }
    else if (Rmax >= fabsf(pos_lab[1])) {
        t2 = (-pos_lab[0] + sqrtf(Rmax*Rmax - pos_lab[1]*pos_lab[1])) / Lsam2det;
    }
    else {
        t2 = -pos_lab[0] / Lsam2det;
    }

    float xq1 = pos_lab[0] + t2*dx;
    float yq1 = pos_lab[1] + t2*dy;
    float zq1 = pos_lab[2] + t2*(detz22 - pos_lab[2]);

    L_MQ1 = sqrtf((xq1 - pos_lab[0])*(xq1 - pos_lab[0]) +
                  (yq1 - pos_lab[1])*(yq1 - pos_lab[1]) +
                  (zq1 - pos_lab[2])*(zq1 - pos_lab[2]));
    // Total path
    // L_total = L_NM + L_MQ1;

    // Transmission factor
    *trans_factor = expf(-mass_abs * (L_NM + L_MQ1) * 0.1f * rou);
}


#ifndef IMAGED11_DTY_CHUNK
#define IMAGED11_DTY_CHUNK 0
#endif

#ifndef IMAGED11_SORTED_SPARSE_PIXELS
#define IMAGED11_SORTED_SPARSE_PIXELS 0
#endif

struct DetectorPixelSearch {
    long long cursor, finish;
#if IMAGED11_SORTED_SPARSE_PIXELS
    unsigned short const *pixel_y, *pixel_z;
    int lower_y, upper_y, upper_z, row_z;
    bool bounded, indexed, seek_row;
#endif

    __device__ DetectorPixelSearch(long long begin,long long end,float dety,float detz,float radius_sq,
            unsigned short const *y,unsigned short const *z)
    {
        cursor = begin;
        finish = end;
#if IMAGED11_SORTED_SPARSE_PIXELS
        pixel_y = y;
        pixel_z = z;
        bounded = false;
        indexed = false;
        seek_row = true;
        const long long linear_scan_limit = 16;
        if (finish-cursor <= linear_scan_limit || !isfinite(dety) ||
                !isfinite(detz) || !isfinite(radius_sq) || radius_sq < 0.0f) return;
        float radius = sqrtf(radius_sq);
        // Round outward; the original circular test decides boundary hits.
        int lower_z = (int)floorf(detz-radius);
        upper_z = (int)ceilf(detz+radius);
        long long left = cursor, right = finish;
        while (left < right) {
            long long mid = left + (right-left)/2;
            if ((int)pixel_z[mid] < lower_z) left = mid + 1;
            else right = mid;
        }
        cursor = left;
        bounded = true;
        if (finish-cursor <= linear_scan_limit ||
                (int)pixel_z[cursor+linear_scan_limit] > upper_z) return;
        lower_y = (int)floorf(dety-radius);
        upper_y = (int)ceilf(dety+radius);
        row_z = (int)pixel_z[cursor];
        indexed = true;
#endif
    }

    __device__ __forceinline__ long long next()
    {
#if IMAGED11_SORTED_SPARSE_PIXELS
        if (!bounded) return cursor < finish ? cursor++ : finish;
        if (!indexed) {
            if (cursor < finish && (int)pixel_z[cursor] <= upper_z) return cursor++;
            return finish;
        }
        while (cursor < finish && row_z <= upper_z) {
            if (seek_row) {
                long long left = cursor, right = finish;
                while (left < right) {
                    long long mid = left + (right-left)/2;
                    int z = (int)pixel_z[mid], y = (int)pixel_y[mid];
                    if (z < row_z || (z == row_z && y < lower_y)) left = mid + 1;
                    else right = mid;
                }
                cursor = left;
                if (cursor == finish) return finish;
                int found_z = (int)pixel_z[cursor];
                if (found_z > row_z) {
                    row_z = found_z;
                    continue;
                }
                seek_row = false;
            }
            if ((int)pixel_z[cursor] == row_z && (int)pixel_y[cursor] <= upper_y)
                return cursor++;
            row_z++;
            seek_row = true;
        }
        return finish;
#else
        return cursor < finish ? cursor++ : finish;
#endif
    }
};

/* The computational routine */
// Field-major storage within each reflection/omega pair keeps adjacent orientations coalesced.
#define REGIONAL_REFLECTION_FIELDS 8

struct ReflectionTerms {
    float rot, sin_omega, cos_omega, tan_2theta, gy, gz, g_norm, lp;
};

__device__ __forceinline__ bool reflection_omega(float const *U, float const *S, float const *B,
    float const *h, float Klen, float *Gw, float *theta, float *solutions)
{
    float tmp[3], tmp1[3];
    tmp[0] = B[0]*h[0] + B[1]*h[1] + B[2]*h[2];
    tmp[1] = B[3]*h[0] + B[4]*h[1] + B[5]*h[2];
    tmp[2] = B[6]*h[0] + B[7]*h[1] + B[8]*h[2];
    tmp1[0] = U[0]*tmp[0] + U[1]*tmp[1] + U[2]*tmp[2];
    tmp1[1] = U[3]*tmp[0] + U[4]*tmp[1] + U[5]*tmp[2];
    tmp1[2] = U[6]*tmp[0] + U[7]*tmp[1] + U[8]*tmp[2];
    Gw[0] = S[0]*tmp1[0] + S[1]*tmp1[1] + S[2]*tmp1[2];
    Gw[1] = S[3]*tmp1[0] + S[4]*tmp1[1] + S[5]*tmp1[2];
    Gw[2] = S[6]*tmp1[0] + S[7]*tmp1[1] + S[8]*tmp1[2];

    float Glen = sqrt(Gw[0]*Gw[0] + Gw[1]*Gw[1] + Gw[2]*Gw[2]);
    if (Glen/(2*Klen) >= 1.0f || Glen/(2*Klen) <= -1.0f) return false;
    *theta = asin(Glen/(2*Klen));
    find_omega_solution(Gw, Glen, *theta, solutions);
    return true;
}

__device__ __forceinline__ ReflectionTerms reflection_terms(float const *Gw, float theta, float omega, float rot_start)
{
    ReflectionTerms terms = {NAN};
    if (isnan(omega)) return terms;
    if (rot_start < 0 && omega > (2*PI + rot_start*PI/180)) omega -= 2*PI;
    terms.rot = omega*180/PI;
    terms.sin_omega = sin(omega);
    terms.cos_omega = cos(omega);
    terms.tan_2theta = tan(2*theta);
    terms.gy = terms.sin_omega*Gw[0] + terms.cos_omega*Gw[1] + 0.0f*Gw[2];
    terms.gz = 0.0f*Gw[0] + 0.0f*Gw[1] + Gw[2];
    terms.g_norm = sqrt(terms.gy*terms.gy + terms.gz*terms.gz);
    if (terms.g_norm < 1e-10f) {
        terms.rot = NAN;
        return terms;
    }
    float cos_eta = terms.gz / terms.g_norm;
    if (cos_eta > 1.0f) cos_eta = 1.0f;
    if (cos_eta < -1.0f) cos_eta = -1.0f;
    float eta_rad = acos(cos_eta);
    if (terms.gy > 0) eta_rad = 2*PI - eta_rad;
    if (eta_rad > PI) eta_rad -= 2*PI;
    float rho_rad = eta_rad + PI/2.0f;
    float Lorentz = 1 / sin(2*theta);
    float Polarization = (1 + cos(2*theta)*cos(2*theta) - 0.95f*cos(2*rho_rad)*sin(2*theta)*sin(2*theta)) / 2;
    terms.lp = Lorentz * Polarization;
    return terms;
}

__global__ void prepare_regional_reflections(float const *Us, float const *S, float const *Bs,
                                             float const *hkl, float const *rot_angles, float const *param,
                                             float *table, int nr_Us)
{
    const size_t index = (size_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (index >= (size_t)(int)param[2]*nr_Us) return;
    const int j = index / nr_Us;
    const int u = index % nr_Us;
    float Gw[3], theta, solutions[2];
    bool valid = reflection_omega(Us + (size_t)u*9, S, Bs + (size_t)u*9, hkl + j*3,
                                  param[0]/12.3984f, Gw, &theta, solutions);
    for (int i = 0; i < 2; i++) {
        float *out = table + ((size_t)j*2 + i)*REGIONAL_REFLECTION_FIELDS*nr_Us + u;
        if (!valid) {
            out[0] = NAN;
            continue;
        }
        const ReflectionTerms terms = reflection_terms(Gw, theta, solutions[i], rot_angles[0]);
        out[0] = terms.rot;
        if (isnan(terms.rot)) continue;
        out[(size_t)1*nr_Us] = terms.sin_omega;
        out[(size_t)2*nr_Us] = terms.cos_omega;
        out[(size_t)3*nr_Us] = terms.tan_2theta;
        out[(size_t)4*nr_Us] = terms.gy;
        out[(size_t)5*nr_Us] = terms.gz;
        out[(size_t)6*nr_Us] = terms.g_norm;
        out[(size_t)7*nr_Us] = terms.lp;
    }
}

// PyCUDA wraps the source in extern "C"; the device template needs C++ linkage.
extern "C++" {
template <bool Regional>
__device__ void ForwardComp(float const *pos, float const *U, float const *S, float const *B,
                          float const *hkl, float const *hkls_sf, float const *hkls_weight, long long const *dty_indices, long long const *nnzs_sum,
                          unsigned short const *pixel_exp_y, unsigned short const *pixel_exp_z, unsigned short const *pixel_exp_int,
                          float const *dty_positions, float const *rot_angles, float const *rot_start_each_dty, float const *RotDet, int const nr_hkl,
                          int const nr_rot, int const nr_dty, float const y0, float const Lsam2det,
                          float const dety00, float const detz00, float const dety0, float const detz0,
                          float const Klen, float const pixelysize, float const pixelzsize,
                          int const detysize, int const detzsize, float const BeamStopY0,
                          float const BeamStopY1, float const BeamStopZ0, float const BeamStopZ1,
                          int const flip_lr_flag, int const flip_ud_flag, float const int_factor, float const Rmax, float tol_pixel,
                          int f2scan, const float *chunk, const float *reflections, size_t reflection_stride, float *Out)
{
    // temp parameters during computation
    float pos1_temp;
    float Omega[9]= {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    float tmp[3], rot;
    float diffvec, dety22, detz22, t;
    float SamposW[3], center[3];
    float K_out_unit[3], dg[3];
    float dety, detz;
    int pixel_det[2];
    // const float rot_step = rot_angles[1]-rot_angles[0];
    // const float dty_step = dty_positions[1]-dty_positions[0];
    const float rot_step = (rot_angles[nr_rot-1] - rot_angles[0]) / (nr_rot-1);
    const float dty_step = (dty_positions[nr_dty-1] - dty_positions[0]) / (nr_dty-1);
    
#if IMAGED11_DTY_CHUNK
    const int owned_start = (int)chunk[0];
    const int owned_stop = (int)chunk[1];
    const int global_count = (int)chunk[2];
    const float global_origin = chunk[3];
    const float global_step = (chunk[4] - global_origin) / (global_count - 1);
#else
    const float global_origin = dty_positions[0];
    const float global_step = dty_step;
#endif

    float dty, denom1, denom2;
    int dty_ind;
    float dty_proj;
    int dty_left, dty_right;
    int dty_bins[2];
    float w_dty_right, w_dty_left, current_dty_weight;
    float dty_weights[2];
    // int proj_ind;
    
    // needed for computing intensity
    float int_pred;
    float int_sum[3] = {0.0, 0.0, 0.0};            // they are int_exp_pred_sum, int_exp_squared_sum, int_pred_squared_sum, respectively
    float int_penalty_sum[3] = {0.0, 0.0, 0.0};    // intensity penalty term: sum of min <int_exp, int_pred>, sum of int_exp, sum of int_pred, respectively
    float int_poisson = 0.0;
    float l2norm = 0.0;

    // to calculate transmission
    float trans_factor;
    float rou = 2.7;          // Al density [g/cm^3]
    float mass_abs = 0.56685; // mass absorption for Al at 43 keV [cm^2/g]
    float pos_lab[3];

    float inv_2sigma2 = 1.0f / (2 * tol_pixel * tol_pixel);
    float R2 = 4 * tol_pixel * tol_pixel;

    // initialize
    for (int k = 0; k < 4; k++){
        Out[k] = 0.0f;
    }
    // printf("dty_step, dty_positions0 = [%f %f]", dty_step, dty_positions[0]);
    const bool cached = Regional && reflections != NULL;
    for (int j = 0; j < nr_hkl; j++){
        float Gw[3], theta, solutions[2];
        if (!cached && !reflection_omega(U, S, B, hkl + j*3, Klen, Gw, &theta, solutions)) continue;
        for (int i = 0; i < 2; i++){
            ReflectionTerms terms;
            if (cached) {
                const float *in = reflections + ((size_t)j*2 + i)*REGIONAL_REFLECTION_FIELDS*reflection_stride;
                terms.rot = in[0];
                if (isnan(terms.rot)) continue;
                terms.sin_omega = in[reflection_stride];
                terms.cos_omega = in[2*reflection_stride];
                terms.tan_2theta = in[3*reflection_stride];
                terms.gy = in[4*reflection_stride];
                terms.gz = in[5*reflection_stride];
                terms.g_norm = in[6*reflection_stride];
                terms.lp = in[7*reflection_stride];
            } else {
                terms = reflection_terms(Gw, theta, solutions[i], rot_angles[0]);
            }
            if (!isnan(terms.rot)) {
                rot = terms.rot;
                Omega[0] = terms.cos_omega;
                Omega[1] = -terms.sin_omega;
                Omega[3] = terms.sin_omega;
                Omega[4] = terms.cos_omega;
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
                pos1_temp = SamposW[1];
                
                center[0] = Lsam2det-SamposW[0];
                center[1] = SamposW[1];
                center[2] = SamposW[2];

                diffvec = (Lsam2det-SamposW[0])*terms.tan_2theta; // [mm]
                dety22 = center[1] + diffvec*terms.gy/terms.g_norm; // [mm]
                detz22 = center[2] + diffvec*terms.gz/terms.g_norm; // [mm]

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

                pos_lab[0] = pos[0];
                pos_lab[1] = pos1_temp;
                pos_lab[2] = pos[2];
                beam_attenuation(pos_lab, Lsam2det, dety22, detz22, Rmax, rou, mass_abs, &trans_factor);
                
                // structure factor is estimated from experimental peak intensities or input from pre-calculation
                int_pred = terms.lp * trans_factor * hkls_sf[j] * int_factor; // int_pred [a.u.]
                
                // hit onto the detector
                float int_exp = 0;
                if (rot>rot_angles[0]-rot_step/2 && rot<rot_angles[nr_rot-1]+rot_step/2 &&
                    pixel_det[0]>=1 && pixel_det[0]<=detysize && pixel_det[1]>=1 && pixel_det[1]<=detzsize &&
                    !(pixel_det[0]>=BeamStopY0 && pixel_det[0]<=BeamStopY1 && 
                        pixel_det[1]>=BeamStopZ0 && pixel_det[1]<=BeamStopZ1)){                   
                    
#if !IMAGED11_DTY_CHUNK
                    Out[0] += hkls_weight[j];
#endif

                    // find dty indices
                    if (f2scan == 1)
                        // f2scan is continuously moving dty, so each dty is in the middle of a dty bin, it must shift half step
                        if (global_step < 0.0f) {
                            dty_proj = (dty*1000 - global_origin) / global_step - 0.5f;
                            }
                        else {
                            dty_proj = (dty*1000 - global_origin) / global_step + 0.5f;
                        }
                    else
                        dty_proj = (dty*1000 - global_origin) / global_step;
                    
#if IMAGED11_DTY_CHUNK
                    if (!isfinite(dty_proj) || dty_proj < 0.0f ||
                        dty_proj > (float)(global_count - 1)) {
                        // Preserve the full-grid denominator for unmeasured translations.
                        if (owned_start == 0) Out[0] += hkls_weight[j];
                        continue;
                    }
                    const int owner_row = (int)floorf(dty_proj);
                    if (owner_row < owned_start || owner_row >= owned_stop) continue;
                    Out[0] += hkls_weight[j];
                    dty_proj -= owned_start;
#endif

                    // No experimental support outside the measured translation range
                    if (!isfinite(dty_proj) || dty_proj < 0.0f || dty_proj > (float)(nr_dty - 1)) {
                        continue;
                    }
                    // clamp the indices
                    dty_left = (int)floorf(dty_proj);
                    dty_right = dty_left + 1;
                    
                    // weights
                    w_dty_right = dty_proj - dty_left;
                    w_dty_left = 1.0f - w_dty_right;

                    // Exactly on the last measured translation.
                    if (dty_right >= nr_dty) {
                        dty_right = dty_left;
                        w_dty_left = 1.0f;
                        w_dty_right = 0.0f;
                    }
        
                    // Now process both dty bins similar to rotation bins
                    dty_bins[0] = dty_left;
                    dty_bins[1] = dty_right;
                    dty_weights[0] = w_dty_left;
                    dty_weights[1] = w_dty_right;
                    float total_weight = 0;
                    for (int dty_bin_idx = 0; dty_bin_idx < 2; dty_bin_idx++) {
                        dty_ind = dty_bins[dty_bin_idx];
                        current_dty_weight = dty_weights[dty_bin_idx];
                        
                        // Skip if weight is too small (optimization)
                        if (current_dty_weight < 1e-6f) continue;
                    
                        // find rotation angle (i.e. projection) indices
                        // float proj = (rot - rot_angles[0]) / rot_step;
                        // float proj = (rot - rot_angles[0] - rot_step/2) / rot_step; // the recorded angles are the middle position of the sweeped angular range, July 29th, 2026
                        float proj = (rot - rot_start_each_dty[dty_ind] - rot_step/2) / rot_step; // the recorded angles are the middle position of the sweeped angular range, July 29th, 2026
                        int proj_left  = (int)floorf(proj);
                        int proj_right = proj_left + 1;
                        
                        // --- clamp indices ---
                        if (proj_left < 0) proj_left = 0;
                        if (proj_left > nr_rot-1) proj_left = nr_rot-1;
                        
                        if (proj_right < 0) proj_right = 0;
                        if (proj_right > nr_rot-1) proj_right = nr_rot-1;
                        
                        // --- weights (linear interpolation) ---
                        float w_right = proj - proj_left;
                        float w_left  = 1.0f - w_right;
                        
                        // handle boundary case
                        if (proj_left == proj_right) {
                            w_left = 1.0f;
                            w_right = 0.0f;
                        }

                        // left bin
                        long StartInd_left = dty_indices[dty_ind] + nnzs_sum[dty_ind*nr_rot + proj_left];
                        long EndInd_left;
                        if (proj_left < nr_rot-1){
                            EndInd_left = dty_indices[dty_ind] + nnzs_sum[dty_ind*nr_rot + proj_left + 1];
                        }
                        else {
                            if (dty_ind < nr_dty-1){
                                EndInd_left = dty_indices[dty_ind+1];
                            }
                            else {
#if IMAGED11_DTY_CHUNK
                                EndInd_left = owned_start + dty_ind < global_count - 1
                                    ? dty_indices[dty_ind+1] : StartInd_left;
#else
                                EndInd_left = StartInd_left;
#endif
                            }
                        }

                        // right bin
                        long StartInd_right = dty_indices[dty_ind] + nnzs_sum[dty_ind*nr_rot + proj_right];
                        long EndInd_right;
                        if (proj_right < nr_rot-1){
                            EndInd_right = dty_indices[dty_ind] + nnzs_sum[dty_ind*nr_rot + proj_right + 1];
                        }
                        else {
                            if (dty_ind < nr_dty-1){
                                EndInd_right = dty_indices[dty_ind+1];
                            }
                            else {
#if IMAGED11_DTY_CHUNK
                                EndInd_right = owned_start + dty_ind < global_count - 1
                                    ? dty_indices[dty_ind+1] : StartInd_right;
#else
                                EndInd_right = StartInd_right;
#endif
                            }
                        }
                        // Matching in BOTH rotation space and detector space
                        // Now calculate weighted contribution by distance to the calculated position for both left and right projection
                        // signal(rot)=wleft*signal(rotleft) + wright*signal(rotright)
                        // for each left and right bin, we use distance to the computed position as weight
                        // w(d)=exp(−d2/2σ^2), where d is the distance to the computed peak position and σ is the tol_pixel
                        // kernel size = 2*σ
                        // d = 0 => weight = 1
                        // d = 0.5 => weight = 0.607
                        // d = 1.0 => weight = 0.135

                        float dety_f = (float)dety;
                        float detz_f = (float)detz;
                        if (proj_left == proj_right) {
                            // w_left = 1.0, w_right = 0.0
                            DetectorPixelSearch search_single(StartInd_left,EndInd_left,dety_f,detz_f,R2,pixel_exp_y,pixel_exp_z);
                            for (long long k = search_single.next(); k < EndInd_left; k = search_single.next()) {
                                float exp_y = static_cast<float>(pixel_exp_y[k]);
                                float exp_z = static_cast<float>(pixel_exp_z[k]);
                                float diff_y = exp_y - dety_f;
                                float diff_z = exp_z - detz_f;
                                float dist2 = diff_y*diff_y + diff_z*diff_z;
                                if (dist2 <= R2) {
                                    float weight = __expf(-dist2 * inv_2sigma2) * current_dty_weight;
                                    total_weight += weight;
                                    int_sum[0] += (float)pixel_exp_int[k] * int_pred * weight;                 // int_exp_pred_sum, i.e. sum(int_exp*int_pred)
                                    int_sum[1] += (float)pixel_exp_int[k] * pixel_exp_int[k] * weight;         // int_exp_squared_sum, i.e. sum(int_exp**2)
                                    int_sum[2] += int_pred*int_pred * weight;                                  // int_pred_squared_sum, i.e. sum(int_pred**2)
                                    int_poisson += (float)pixel_exp_int[k] * weight * log(int_pred*weight) - int_pred*weight; // Poisson log-likelihood
                                    int_exp += (float)pixel_exp_int[k]*weight;
                                    // intensity penalty
                                    if (pixel_exp_int[k] < int_pred)
                                        int_penalty_sum[0] += pixel_exp_int[k] * weight;
                                    else
                                        int_penalty_sum[0] += int_pred * weight;
                                    int_penalty_sum[1] += pixel_exp_int[k] * weight;
                                    int_penalty_sum[2] += int_pred * weight;                                
                                }
                            }
                        }
                        else {
                            DetectorPixelSearch search_left(StartInd_left,EndInd_left,dety_f,detz_f,R2,pixel_exp_y,pixel_exp_z);
                            for (long long k = search_left.next(); k < EndInd_left; k = search_left.next()) {
                                float exp_y = static_cast<float>(pixel_exp_y[k]);
                                float exp_z = static_cast<float>(pixel_exp_z[k]);
                                float diff_y = exp_y - dety_f;
                                float diff_z = exp_z - detz_f;
                                float dist2 = diff_y*diff_y + diff_z*diff_z;
                                if (dist2 <= R2) {
                                    float weight = __expf(-dist2 * inv_2sigma2) * w_left * current_dty_weight;
                                    total_weight += weight;
                                    int_sum[0] += (float)pixel_exp_int[k] * int_pred * weight;                 // int_exp_pred_sum, i.e. sum(int_exp*int_pred)
                                    int_sum[1] += (float)pixel_exp_int[k] * pixel_exp_int[k] * weight;         // int_exp_squared_sum, i.e. sum(int_exp**2)
                                    int_sum[2] += int_pred*int_pred * weight;                                  // int_pred_squared_sum, i.e. sum(int_pred**2)
                                    int_poisson += (float)pixel_exp_int[k] * weight * log(int_pred*weight) - int_pred*weight; // Poisson log-likelihood
                                    int_exp += (float)pixel_exp_int[k]*weight;
                                    // intensity penalty
                                    if (pixel_exp_int[k] < int_pred)
                                        int_penalty_sum[0] += pixel_exp_int[k] * weight;
                                    else
                                        int_penalty_sum[0] += int_pred * weight;
                                    int_penalty_sum[1] += pixel_exp_int[k] * weight;
                                    int_penalty_sum[2] += int_pred * weight;
                                }
                            }
                            DetectorPixelSearch search_right(StartInd_right,EndInd_right,dety_f,detz_f,R2,pixel_exp_y,pixel_exp_z);
                            for (long long k = search_right.next(); k < EndInd_right; k = search_right.next()) {
                                float exp_y = static_cast<float>(pixel_exp_y[k]);
                                float exp_z = static_cast<float>(pixel_exp_z[k]);
                                float diff_y = exp_y - dety_f;
                                float diff_z = exp_z - detz_f;
                                float dist2 = diff_y*diff_y + diff_z*diff_z;
                                if (dist2 <= R2) {
                                    float weight = __expf(-dist2 * inv_2sigma2) * w_right * current_dty_weight;
                                    total_weight += weight;
                                    int_sum[0] += (float)pixel_exp_int[k] * int_pred * weight;                 // int_exp_pred_sum, i.e. sum(int_exp*int_pred)
                                    int_sum[1] += (float)pixel_exp_int[k] * pixel_exp_int[k] * weight;         // int_exp_squared_sum, i.e. sum(int_exp**2)
                                    int_sum[2] += int_pred*int_pred * weight;                                  // int_pred_squared_sum, i.e. sum(int_pred**2)
                                    int_poisson += (float)pixel_exp_int[k] * weight * log(int_pred*weight) - int_pred*weight; // Poisson log-likelihood
                                    int_exp += (float)pixel_exp_int[k]*weight;
                                    // intensity penalty
                                    if (pixel_exp_int[k] < int_pred)
                                        int_penalty_sum[0] += pixel_exp_int[k] * weight;
                                    else
                                        int_penalty_sum[0] += int_pred * weight;
                                    int_penalty_sum[1] += pixel_exp_int[k] * weight;
                                    int_penalty_sum[2] += int_pred * weight;
                                }
                            }
                        }
                    } // end dty bins loop
                    if (total_weight > 1)
                        Out[1] += 1*hkls_weight[j];              // equavalent to Nr_intersect
                    else
                        Out[1] += total_weight*hkls_weight[j];   // similar to Nr_intersect
                } // end for expected pixels on the detector
                else {
                  // add the intensity penalty term
#if IMAGED11_DTY_CHUNK
                  if (owned_start == 0)
#endif
                      int_penalty_sum[2] += int_pred;
                } // end for expected pixels on the detector
            l2norm += (int_pred - int_exp) * (int_pred - int_exp);
            } // end valid omega solution
        } // end loop for all omega solutions
    } // end loop for all the hkl families
    
#if IMAGED11_DTY_CHUNK
    for (int i = 0; i < 3; ++i) {
        Out[2 + i] = int_sum[i];
        Out[5 + i] = int_penalty_sum[i];
    }
#else
    // calculate completeness
    if (Out[0] > 0)
        Out[2] = Out[1]/Out[0];
    else
        Out[2] = 0.0;
    
    // calculate int_corr, which is full normalized intensity correlation, scaled to [0, 1]
    if (int_sum[1] > 0 && int_sum[2] > 0) {
        Out[3] = int_sum[0]/(sqrt(int_sum[1]) * sqrt(int_sum[2])) * (2*int_penalty_sum[0]/(int_penalty_sum[1] + int_penalty_sum[2])); // seems the best so far ?
        // Out[3] = int_sum[0]/(sqrt(int_sum[1]) * sqrt(int_sum[2])) * Out[2]; // like completeness
        // Out[3] = int_sum[0]/(sqrt(int_sum[1]) * sqrt(int_sum[2]));  // does not account for missing intensities
        // Out[3] = int_poisson; // Poisson log-likelihood
        // Out[3] = l2norm*0.5;     // l2norm
        }
    else
        Out[3] = 0.0;
#endif
}
} // extern "C++"

/*
* Device code 1: each position has its unique U matrix and B matrix
*/
 __global__ void forward_comp_kernel(
                   float const * __restrict__ pos_list,           // centroid position of each cell [mm]
                   float const * __restrict__ Us,                 // list of U matrices
                   float const * __restrict__ S,
                   float const * __restrict__ Bs,                 // list of B matrices
                   float const * __restrict__ hkl,
                   float const * __restrict__ hkls_sf,            // normalized structure factor for each hkl reflection
                   float const * __restrict__ hkls_weight,        // 1 - overlap probability of shared twin reflections for each hkl family
                   long long const * __restrict__ dty_indices,
                   long long const * __restrict__ nnzs_sum,
                   unsigned short const * __restrict__ pixel_exp_y,
                   unsigned short const * __restrict__ pixel_exp_z,
                   unsigned short const * __restrict__ pixel_exp_int,
                   float const * __restrict__ dty_positions,
                   float const * __restrict__ rot_angles,
                   float const * __restrict__ rot_start_each_dty,
                   float const * __restrict__ RotDet,
                   float const * __restrict__ param,             // 24 parameters
                   float* __restrict__ Output,                   // Output for each position [nr_pos * 4]
                   int const nr_pos)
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
        const float int_factor = param[17];
        const float Rmax       = param[18];
        const int flip_lr_flag = (int)param[19];
        const int flip_ud_flag = (int)param[20];
        const int nr_dty = (int)param[21];
        const float tol_pixel = param[22];
        const int f2scan = param[23];

        // temp parameters during computation
        float pos[3];
        float U[9], B[9];
        int const idx = blockDim.x * blockIdx.x + threadIdx.x;
        if (idx < nr_pos){            
            pos[0] = pos_list[idx*3+0];
            pos[1] = pos_list[idx*3+1];
            pos[2] = pos_list[idx*3+2];

            // U and B matrix
            for(int i=0; i<9; i++) {
                U[i] = Us[idx*9+i];
                B[i] = Bs[idx*9+i];
            }

            // Calculate output offset for this position
            
            const int output_offset = idx * (IMAGED11_DTY_CHUNK ? 8 : 4);
            float* position_output = &Output[output_offset];

            // Call ForwardComp with pre-allocated output section
            ForwardComp<false>(pos, U, S, B, hkl, hkls_sf, hkls_weight, dty_indices, nnzs_sum, pixel_exp_y, pixel_exp_z, pixel_exp_int,
                        dty_positions, rot_angles, rot_start_each_dty, RotDet, nr_hkl, nr_rot, nr_dty, y0, Lsam2det,
                        dety00, detz00, dety0, detz0, Klen, pixelysize, pixelzsize, detysize, detzsize,
                        BeamStopY0, BeamStopY1, BeamStopZ0, BeamStopZ1, flip_lr_flag, flip_ud_flag, int_factor,
                        Rmax, tol_pixel, f2scan, IMAGED11_DTY_CHUNK ? param + 24 : NULL, NULL, 0, position_output);
        } // end loop for all the UB associated with all the positions
}


__inline__ __device__
void warpReduceMax(float &comp, float &a, float &b, float &c, int &idx)
{
    unsigned mask = __activemask();

    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        float comp_other = __shfl_down_sync(mask, comp, offset);
        float a_other    = __shfl_down_sync(mask, a, offset);
        float b_other    = __shfl_down_sync(mask, b, offset);
        float c_other    = __shfl_down_sync(mask, c, offset);
        int idx_other    = __shfl_down_sync(mask, idx, offset);

        if (comp_other > comp) {
            comp = comp_other;
            a = a_other;
            b = b_other;
            c = c_other;
            idx = idx_other;
        }
    }
}


/*
* Device code 2: each position has a list of U matrices and B matrices
*/
__global__ void forward_voxel_kernel(
    const float* __restrict__ voxel_list,
    const float* __restrict__ Us,
    const float* __restrict__ S,
    const float* __restrict__ Bs,
    const float* __restrict__ hkl,
    const float* __restrict__ hkls_sf,
    const float* __restrict__ hkls_weight,
    const long long* __restrict__ dty_indices,
    const long long* __restrict__ nnzs_sum,
    const unsigned short* __restrict__ pixel_exp_y,
    const unsigned short* __restrict__ pixel_exp_z,
    const unsigned short* __restrict__ pixel_exp_int,
    const float* __restrict__ dty_positions,
    const float* __restrict__ rot_angles,
    const float* __restrict__ rot_start_each_dty,
    const float* __restrict__ RotDet,
    const float* __restrict__ param,
    float* __restrict__ Output,
    int nr_voxel,
    int nr_Us,
    const float* __restrict__ reflection_table)
{
    int voxel_id = blockIdx.x;
    int tid = threadIdx.x;

    if (voxel_id >= nr_voxel) return;

    // --- voxel position ---
    float xn = voxel_list[voxel_id*5 + 0];
    float yn = voxel_list[voxel_id*5 + 1];
    float zn = voxel_list[voxel_id*5 + 2];

#if !IMAGED11_DTY_CHUNK
    Output[voxel_id*10+0] = xn;
    Output[voxel_id*10+1] = yn;
    Output[voxel_id*10+2] = zn;
    Output[voxel_id*10+3] = voxel_list[voxel_id*5+3]; // old completeness value
    Output[voxel_id*10+4] = voxel_list[voxel_id*5+4]; // old int_corr
            
#endif
    float pos[3];
    const int dim_x = (int)param[23];
    const int dim_y = (int)param[24];
    const int dim_z = (int)param[25];
    const float voxel_size = param[26];

    // Centre voxel indices on (N-1)/2, including z=0 for a single slice.
    pos[0] = (xn - (dim_x - 1)*0.5f) * voxel_size / 1000.0f;
    pos[1] = (yn - (dim_y - 1)*0.5f) * voxel_size / 1000.0f;
    pos[2] = (zn - (dim_z - 1)*0.5f) * voxel_size / 1000.0f;

    // --- per-thread local best ---
    float best_comp = -FLT_MAX;
    float best_a = 0.0f, best_b = 0.0f, best_c = 0.0f;
    int best_idx = -1;

    // --- loop over all U (STRIDED, IMPORTANT) ---
    for (int u = tid; u < nr_Us; u += blockDim.x)
    {
        float U[9], B[9];

        if (!reflection_table) {
            #pragma unroll
            for (int j = 0; j < 9; j++) {
                U[j] = Us[u*9 + j];
                B[j] = Bs[u*9 + j];
            }
        }

#if IMAGED11_DTY_CHUNK
        float *Out = &Output[((size_t)voxel_id * nr_Us + u) * 8];
#else
        float Out[4];
#endif

        ForwardComp<true>(
            pos, U, S, B, hkl, hkls_sf, hkls_weight,
            dty_indices, nnzs_sum,
            pixel_exp_y, pixel_exp_z, pixel_exp_int,
            dty_positions, rot_angles, rot_start_each_dty, RotDet,
            (int)param[2], (int)param[1], (int)param[21],
            param[16], param[3],
            param[4], param[5], param[6], param[7],
            param[0]/12.3984f,
            param[8], param[9],
            (int)param[10], (int)param[11],
            param[12], param[13], param[14], param[15],
            (int)param[19], (int)param[20],
            param[17], param[18], param[22], param[28],
            IMAGED11_DTY_CHUNK ? param + 29 : NULL,
            reflection_table ? reflection_table + u : NULL, nr_Us, Out);

#if !IMAGED11_DTY_CHUNK
        if (Out[2] > best_comp) {
            best_comp = Out[2];
            best_a = Out[0];
            best_b = Out[1];
            best_c = Out[3];
            best_idx = u;
        }
#endif
    }
#if !IMAGED11_DTY_CHUNK

    // --- warp reduction ---
    warpReduceMax(best_comp, best_a, best_b, best_c, best_idx);

    // --- shared memory for warp leaders ---
    const int num_warps = blockDim.x / warpSize;

    __shared__ float s_comp[32];
    __shared__ float s_a[32], s_b[32], s_c[32];
    __shared__ int s_idx[32];

    int lane = tid % warpSize;
    int warp_id = tid / warpSize;

    if (lane == 0) {
        s_comp[warp_id] = best_comp;
        s_a[warp_id] = best_a;
        s_b[warp_id] = best_b;
        s_c[warp_id] = best_c;
        s_idx[warp_id] = best_idx;
    }

    __syncthreads();

    // --- final reduction by first warp ---
    if (warp_id == 0)
    {
        if (tid < num_warps) {
            best_comp = s_comp[lane];
            best_a = s_a[lane];
            best_b = s_b[lane];
            best_c = s_c[lane];
            best_idx = s_idx[lane];
        } else {
            best_comp = -FLT_MAX;
            best_a = 0.0f;
            best_b = 0.0f;
            best_c = 0.0f;
            best_idx = -1;
        }

        warpReduceMax(best_comp, best_a, best_b, best_c, best_idx);

        if (tid == 0)
        {
            float old_comp = voxel_list[voxel_id*5 + 3];
            float old_int  = voxel_list[voxel_id*5 + 4];
            float intensity_drop_off = param[27];

            Output[voxel_id*10 + 5] = best_a;
            Output[voxel_id*10 + 6] = best_b;
            Output[voxel_id*10 + 7] = best_c;

            Output[voxel_id*10 + 8] =
                (best_comp > old_comp &&
                 best_c > old_int * (1.0f - intensity_drop_off)) ? 1.0f : 0.0f;

            Output[voxel_id*10 + 9] = (float)best_idx;
        }
    }
#endif
}

"""

# Compile once for the CUDA code at module import
try:
    mod = SourceModule(cuda_code)
    forward_comp_kernel = mod.get_function("forward_comp_kernel")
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


class ForwardComp:
    def __init__(self, _use_dty_chunk=False):
        """Initialize the CUDA scoring kernels."""
        self._use_dty_chunk = _use_dty_chunk
        self._sorted_pixel_search = False
        self._dty_chunk = _use_dty_chunk
        self.allocated_memory = []
        self.sparse_data_allocated = False
        try:
            source = "#define IMAGED11_DTY_CHUNK 1\n" + cuda_code if _use_dty_chunk else cuda_code
            self.mod = SourceModule(source)
            self.kernel = self.mod.get_function("forward_comp_kernel")
            self.kernel_voxel = self.mod.get_function("forward_voxel_kernel")
            self.kernel_reflections = self.mod.get_function("prepare_regional_reflections")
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
        self.sparse_data_allocated = False
    
    def allocate_sparse_data(self, hkl, hkls_sf, hkls_weight, dty_indices, nnzs_sum, pixel_exp_y, pixel_exp_z, pixel_exp_int,
                            dty_positions, rot_angles, rot_start_each_dty, RotDet, param):
        """
        Allocate sparse data on GPU once - this data is reused for all chunks
        It is required as pixel_exp_y, pixel_exp_z, pixel_exp_int is memory consuming !
        Detector ordering is checked once per allocation. Sorted (z, y) frames
        use an indexed search; unsorted input keeps the legacy linear scan.
        Pixel arrays and frame offsets are never reordered.
        """
        if self.sparse_data_allocated:
            return
            
        # Convert inputs
        self.hkl = np.ascontiguousarray(hkl.astype(np.float32).flatten())
        self.hkls_sf = np.ascontiguousarray(hkls_sf.astype(np.float32).flatten())
        self.hkls_weight = np.ascontiguousarray(hkls_weight.astype(np.float32).flatten())
        self.dty_indices = np.ascontiguousarray(dty_indices.astype(np.int64).flatten())
        self.nnzs_sum = np.ascontiguousarray(nnzs_sum.astype(np.int64).flatten())
        self.pixel_exp_y = np.ascontiguousarray(pixel_exp_y.astype(np.uint16).flatten())
        self.pixel_exp_z = np.ascontiguousarray(pixel_exp_z.astype(np.uint16).flatten())
        self.pixel_exp_int = np.ascontiguousarray(pixel_exp_int.astype(np.uint16).flatten())
        self.dty_positions = np.ascontiguousarray(dty_positions.astype(np.float32).flatten())
        self.rot_angles = np.ascontiguousarray(rot_angles.astype(np.float32))
        self.rot_start_each_dty = np.ascontiguousarray(rot_start_each_dty.astype(np.float32).reshape(-1))
        self.RotDet = np.ascontiguousarray(RotDet.astype(np.float32).flatten())
        self.param = np.ascontiguousarray(param.astype(np.float32))
        sorted_pixels = _sparse_pixels_are_sorted(
            self.pixel_exp_y, self.pixel_exp_z, self.dty_indices[:int(self.param[21])], self.nnzs_sum,
            int(self.param[1]), int(self.param[21]))
        if self.rot_start_each_dty.shape != self.dty_positions.shape:
            raise ValueError("Expected one omega origin per loaded dty row")
        dty_chunk = self._use_dty_chunk
        if sorted_pixels != self._sorted_pixel_search or dty_chunk != self._dty_chunk:
            source = cuda_code
            if dty_chunk:
                source = "#define IMAGED11_DTY_CHUNK 1\n" + source
            if sorted_pixels:
                source = "#define IMAGED11_SORTED_SPARSE_PIXELS 1\n" + source
            module = SourceModule(source)
            kernel = module.get_function("forward_comp_kernel")
            kernel_voxel = module.get_function("forward_voxel_kernel")
            self.kernel_reflections = module.get_function("prepare_regional_reflections")
            self.mod = module
            self.kernel = kernel
            self.kernel_voxel = kernel_voxel
            self._sorted_pixel_search = sorted_pixels
            self._dty_chunk = dty_chunk
        
        # Allocate device memory for the inputs
        self.d_hkl = cuda.mem_alloc(self.hkl.nbytes)
        self.d_hkls_sf = cuda.mem_alloc(self.hkls_sf.nbytes)
        self.d_hkls_weight = cuda.mem_alloc(self.hkls_weight.nbytes)
        self.d_dty_indices = cuda.mem_alloc(self.dty_indices.nbytes)
        self.d_nnzs_sum = cuda.mem_alloc(self.nnzs_sum.nbytes)
        self.d_pixel_exp_y = cuda.mem_alloc(self.pixel_exp_y.nbytes)
        self.d_pixel_exp_z = cuda.mem_alloc(self.pixel_exp_z.nbytes)
        self.d_pixel_exp_int = cuda.mem_alloc(self.pixel_exp_int.nbytes)
        self.d_dty_positions = cuda.mem_alloc(self.dty_positions.nbytes)
        self.d_rot_angles = cuda.mem_alloc(self.rot_angles.nbytes)
        self.d_rot_start_each_dty = cuda.mem_alloc(self.rot_start_each_dty.nbytes)
        self.d_RotDet = cuda.mem_alloc(self.RotDet.nbytes)
        self.d_param = cuda.mem_alloc(self.param.nbytes)
        
        # Copy sparse data to device
        cuda.memcpy_htod(self.d_hkl, self.hkl)
        cuda.memcpy_htod(self.d_hkls_sf, self.hkls_sf)
        cuda.memcpy_htod(self.d_hkls_weight, self.hkls_weight)
        cuda.memcpy_htod(self.d_dty_indices, self.dty_indices)
        cuda.memcpy_htod(self.d_nnzs_sum, self.nnzs_sum)
        cuda.memcpy_htod(self.d_pixel_exp_y, self.pixel_exp_y)
        cuda.memcpy_htod(self.d_pixel_exp_z, self.pixel_exp_z)
        cuda.memcpy_htod(self.d_pixel_exp_int, self.pixel_exp_int)
        cuda.memcpy_htod(self.d_dty_positions, self.dty_positions)
        cuda.memcpy_htod(self.d_rot_angles, self.rot_angles)
        cuda.memcpy_htod(self.d_rot_start_each_dty, self.rot_start_each_dty)
        cuda.memcpy_htod(self.d_RotDet, self.RotDet)
        cuda.memcpy_htod(self.d_param, self.param)
        
        # Track allocated memory
        self.allocated_memory.extend([
            self.d_hkl, self.d_hkls_sf, self.d_hkls_weight, self.d_dty_indices, self.d_nnzs_sum,
            self.d_pixel_exp_y, self.d_pixel_exp_z, self.d_pixel_exp_int,
            self.d_dty_positions, self.d_rot_angles, self.d_rot_start_each_dty, self.d_RotDet, self.d_param
        ])
        
        self.sparse_data_allocated = True
    
    def run(self, pos, Us, S, Bs):
        """
        Python wrapper for the CUDA forward calculation kernel for a chunk
        
        Parameters:
        -----------
        - pos: float32 array of shape (nr_pos*3,) for current chunk
        - Us: float32 array of shape (nr_pos * 9,) for current chunk
        - S: float32 arrays of shape (9,)
        - Bs: float32 array of shape (nr_pos * 9,) for current chunk
        
        Returns:
        --------
        fwd_comp: float32 array N*4 for current chunk
        """
        if self.kernel is None:
            raise RuntimeError("CUDA kernel failed to compile")
            
        if not self.sparse_data_allocated:
            raise RuntimeError("Sparse data not allocated. Call allocate_sparse_data() first")

        # Convert inputs for current chunk
        pos = np.ascontiguousarray(pos.astype(np.float32).flatten())
        Us = np.ascontiguousarray(Us.astype(np.float32).flatten())
        S = np.ascontiguousarray(S.astype(np.float32).flatten())
        Bs = np.ascontiguousarray(Bs.astype(np.float32).flatten())
        
        nr_pos = len(pos) // 3
        
        # Verify array sizes for current chunk
        if len(pos) != nr_pos * 3:
            raise ValueError("pos size mismatch: expected {}, got {}".format(nr_pos*3, len(pos)))
        if len(Us) != nr_pos * 9:
            raise ValueError("Us size mismatch: expected {}, got {}".format(nr_pos*9, len(Us)))
        if len(Bs) != nr_pos * 9:
            raise ValueError("Bs size mismatch: expected {}, got {}".format(nr_pos*9, len(Bs)))
        
        # Output array for current chunk
        columns = 8 if self._dty_chunk else 4
        output = np.zeros((nr_pos * columns), dtype='float32')
        
        # Allocate device memory for chunk-specific data
        d_pos = cuda.mem_alloc(pos.nbytes)
        d_Us = cuda.mem_alloc(Us.nbytes)
        d_S = cuda.mem_alloc(S.nbytes)
        d_Bs = cuda.mem_alloc(Bs.nbytes)
        d_output = cuda.mem_alloc(output.nbytes)
        
        # Track allocated memory for cleanup
        chunk_memory = [d_pos, d_Us, d_S, d_Bs, d_output]
        self.allocated_memory.extend(chunk_memory)
        
        # Copy chunk data to device
        cuda.memcpy_htod(d_pos, pos)
        cuda.memcpy_htod(d_Us, Us)
        cuda.memcpy_htod(d_S, S)
        cuda.memcpy_htod(d_Bs, Bs)
        
        # Configure kernel launch
        # threads_per_block = min(512, nr_pos)
        threads_per_block = min(256, nr_pos)
        blocks_per_grid = (nr_pos + threads_per_block - 1) // threads_per_block
        
        # Launch kernel with pre-allocated sparse data
        self.kernel(
            d_pos, d_Us, d_S, d_Bs, self.d_hkl, self.d_hkls_sf, self.d_hkls_weight,
            self.d_dty_indices, self.d_nnzs_sum, self.d_pixel_exp_y, self.d_pixel_exp_z, self.d_pixel_exp_int,
            self.d_dty_positions, self.d_rot_angles, self.d_rot_start_each_dty, self.d_RotDet, self.d_param,
            d_output, np.int32(nr_pos),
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
        
        # Reshape output to (nr_pos * 4)
        fwd_comp = output.reshape(-1, columns)
        
        return fwd_comp


    def run_fwd_voxel(self, voxel_list, Us, S, Bs):
        """
        Python wrapper for the CUDA forward calculation kernel for a chunkforward_voxel_kernel
        
        Parameters:
        -----------
        - voxel_list: float32 array of shape (nr_voxel*5,) for current chunk, voel indices [x, y, z, comp, int_corr]
        - Us: float32 array of shape (nr_Us * 9,) for current chunk
        - S: float32 arrays of shape (9,)
        - Bs: float32 array of shape (nr_Us * 9,) for current chunk
        
        Returns:
        --------
        fwd_voxel: float32 array N*10 for current chunk
        """
        if self.kernel_voxel is None:
            raise RuntimeError("CUDA kernel failed to compile")
            
        if not self.sparse_data_allocated:
            raise RuntimeError("Sparse data not allocated. Call allocate_sparse_data() first")

        # Convert inputs for current chunk
        voxel_list = np.ascontiguousarray(voxel_list.astype(np.float32).flatten())
        Us = np.ascontiguousarray(Us.astype(np.float32).flatten())
        S = np.ascontiguousarray(S.astype(np.float32).flatten())
        Bs = np.ascontiguousarray(Bs.astype(np.float32).flatten())
        
        nr_voxel = len(voxel_list) // 5
        nr_Us = len(Us) // 9
        
        # Verify array sizes for current chunk
        if len(voxel_list) != nr_voxel * 5:
            raise ValueError("pos size mismatch: expected {}, got {}".format(nr_voxel*5, len(voxel_list)))
        if len(Us) != nr_Us * 9:
            raise ValueError("Us size mismatch: expected {}, got {}".format(nr_Us*9, len(Us)))
        if len(Bs) != nr_Us * 9:
            raise ValueError("Bs size mismatch: expected {}, got {}".format(nr_Us*9, len(Bs)))
        
        # Output array for current chunk
        output_shape = (nr_voxel, nr_Us, 8) if self._dty_chunk else (nr_voxel, 10)
        output = np.zeros(output_shape, dtype='float32')
        
        # Allocate device memory for chunk-specific data
        d_voxel_list = cuda.mem_alloc(voxel_list.nbytes)
        d_Us = cuda.mem_alloc(Us.nbytes)
        d_S = cuda.mem_alloc(S.nbytes)
        d_Bs = cuda.mem_alloc(Bs.nbytes)
        d_output = cuda.mem_alloc(output.nbytes)
        
        # Track allocated memory for cleanup
        chunk_memory = [d_voxel_list, d_Us, d_S, d_Bs, d_output]
        self.allocated_memory.extend(chunk_memory)
        
        # Copy chunk data to device
        cuda.memcpy_htod(d_voxel_list, voxel_list)
        cuda.memcpy_htod(d_Us, Us)
        cuda.memcpy_htod(d_S, S)
        cuda.memcpy_htod(d_Bs, Bs)
        
        table = None
        try:
            table = _prepare_regional_reflections(
                cuda, self.kernel_reflections, d_Us, d_S, d_Bs, self.d_hkl,
                self.d_rot_angles, self.d_param, nr_Us, int(self.param[2]), nr_voxel)
            self.kernel_voxel(
                d_voxel_list, d_Us, d_S, d_Bs, self.d_hkl, self.d_hkls_sf, self.d_hkls_weight,
                self.d_dty_indices, self.d_nnzs_sum,
                self.d_pixel_exp_y, self.d_pixel_exp_z, self.d_pixel_exp_int,
                self.d_dty_positions, self.d_rot_angles, self.d_rot_start_each_dty, self.d_RotDet, self.d_param,
                d_output, np.int32(nr_voxel), np.int32(nr_Us), table if table is not None else np.uintp(0),
                block=(64, 1, 1), grid=(nr_voxel, 1)
            )
            cuda.memcpy_dtoh(output, d_output)
        finally:
            if table is not None:
                chunk_memory.append(table)
            for mem in chunk_memory:
                try:
                    mem.free()
                except Exception:
                    pass
            self.allocated_memory = [m for m in self.allocated_memory if m not in chunk_memory]

        return output


def plot_comp_map(DS, fwd_comp_map, fwd_int_corr_map=None):
    """
    plot grain map IPF-Z, labels, completeness and matched number of peaks (Nr_matched)
    Args:
        DS (dict): grain map dict
        fwd_comp_map (numpy array): 3D completeness map
        fwd_int_corr_map (numpy array): intensity correlation, used to be the map of matched number of peaks, i.e. fwd_Nr_map
    """
    if fwd_int_corr_map is None:
        f, a = plt.subplots(1, 3, figsize=(15, 6))
        img0 = a[0].imshow(DS['ipf_z'][0,...], origin='lower')
        a[0].set_title('(a) ipf_z')
        plt.colorbar(img0, ax=a[0], fraction=0.046, pad=0.04)
        img1 = a[1].imshow(DS['labels'][0,...], origin='lower')
        a[1].set_title('(b) labels')
        cbar1 = plt.colorbar(img1, ax=a[1], fraction=0.046, pad=0.04)
        cbar1.set_label('Label ID', fontsize=12)
        img2 = a[2].imshow(fwd_comp_map[0,...], origin='lower')
        a[2].set_title('(c) completeness')
        cbar2 = plt.colorbar(img2, ax=a[2], fraction=0.046, pad=0.04)
        cbar2.set_label('Completeness', fontsize=12)
        plt.tight_layout()
        plt.show()
    else:
        f, a = plt.subplots(2, 2, figsize=(12, 10))
        img0 = a[0,0].imshow(DS['ipf_z'][0,...], origin='lower')
        a[0,0].set_title('(a) ipf_z')
        plt.colorbar(img0, ax=a[0,0], fraction=0.046, pad=0.04)
        img1 = a[0,1].imshow(DS['labels'][0,...], origin='lower')
        a[0,1].set_title('(b) labels')
        cbar1 = plt.colorbar(img1, ax=a[0,1], fraction=0.046, pad=0.04)
        cbar1.set_label('Label ID', fontsize=12)
        img2 = a[1,0].imshow(fwd_comp_map[0,...], origin='lower')
        a[1,0].set_title('(c) completeness')
        cbar2 = plt.colorbar(img2, ax=a[1,0], fraction=0.046, pad=0.04)
        cbar2.set_label('Completeness', fontsize=12)
        img3 = a[1,1].imshow(fwd_int_corr_map[0,...], origin='lower')
        a[1,1].set_title('(d) intensity correlation')
        cbar3 = plt.colorbar(img3, ax=a[1,1], fraction=0.046, pad=0.04)
        cbar3.set_label('Intensity correlation', fontsize=12)
        plt.tight_layout()
        plt.show()


def get_SF_normalized_from_cf(cf_strong, ucell, dsmax = 1.2, ds_tol = 0.005, SF_normalized = None, plot_flag = False, verbose = 0):
    """
    get normalized structure factor (SF_normalized) from cf peak intensities
    Args:
        cf_strong (class): ImageD11 column file object
        ucell (class): ImageD11 unitcell object
        dsmax (float): cut-off of ds value
        ds_tol (float): ds tolerance to assign peaks to hkl families
        plot_flag (bool): plot flag
        verbose (int): verbose level, 0, 1, 2
    Returns:
        hkls (numpy array): N*3 array of hkl indices
        hkls_sf (numpy array): N*1 array of normalized structure factor corresponding to each hkl reflection
    """
    ds_all, hkls = forward_model.get_hkls(ucell, dsmax = dsmax, verbose = verbose)

    if SF_normalized is None:
        min_diff = np.min(np.diff(ds_all.T))
        ds_tol = min([ds_tol, min_diff/2.0]) # make sure it is small enough to distinguish neighboring families
        int_hkl = np.zeros(ds_all.shape, dtype='float')
        for i, ds0 in enumerate(ds_all):
            # median is better than mean
            int_hkl[i] = np.median(cf_strong.sum_intensity[np.abs(cf_strong.ds - ds0) < ds_tol])
            if int_hkl[i] < 1:
                print("Suspicious peak data for hkl family no. {}, ds = {}".format(i, ds0))
        SF_normalized = int_hkl/max(int_hkl)*100
        if verbose >= 0:
            logging.info("Estime normalized structure factors from cf peaks:")
            print("ds,       SF_normalized")
            for sf_hkl, ds0 in zip(SF_normalized.flatten(), ds_all.flatten()):
                print("{:.6f},   {:.6f}".format(ds0, sf_hkl))
    else:
        if verbose >= 0:
            logging.info("Got input SF_normalized: {}".format(SF_normalized))
        SF_normalized = np.asarray(SF_normalized, dtype='float')
        assert len(SF_normalized) >= len(ds_all), "The input SF_normalized must be longer than ds_all"
        SF_normalized = SF_normalized[0:len(ds_all)]
        if verbose >= 0:
            logging.info("Updated SF_normalized: {}".format(SF_normalized))

    # mapping SF_normalized to each hkl
    hkls_sf = np.zeros(hkls.shape[0], dtype='float')
    ds_vals = ds_all.flatten()
    for key in ucell.ringhkls.keys():
        if key < dsmax:
            diff = np.abs(ds_vals - key)
            idx = np.argmin(diff)
            if diff[idx] > 1e-6:
                raise ValueError("No matching ds for key={}, closest diff={}".format(key, diff[idx]))      
            for i, hkl in enumerate(hkls):
                if np.any(np.all(ucell.ringhkls[key] == hkl, axis=1)):
                    hkls_sf[i] = float(SF_normalized[idx])
    if np.all(hkls_sf == 0):
        raise ValueError("hkls_sf are all zeros")
    if verbose >= 1:
        logging.info("Got hkls_sf: {}".format(hkls_sf))
    if plot_flag:
        plt.figure()
        plt.plot(ds_all, SF_normalized, 'ro-')
        plt.xlabel('1/d$_{hkl}$ ($\AA^{-1}$)')
        plt.ylabel('Normalized structure factor (a.u.)')
        plt.show()
    return hkls, hkls_sf


def get_SF_normalized_for_materials(material_name):
    """
    get normalized structure factor from a collection of pre-calculated values for common metals
    Args:
        material_name (str): one of those in ['Al', 'Fe', 'Ti', 'Mg', 'Ni', 'Cu', 'Zr', 'Quartz'], "SF for ['Al', 'Fe', 'Ti', 'Mg', 'Ni', 'Cu', 'Zr', 'Quartz']
    Returns:
        SF_normalized (list): could be further used for generating hkls_sf,
                              e.g. hkls, hkls_sf = get_SF_normalized_from_cf(None, ucell, dsmax, SF_normalized = SF_normalized)
    """
    assert material_name in ['Al', 'Fe', 'Ti', 'Mg', 'Ni', 'Cu', 'Zr', 'Quartz'], "SF for ['Al', 'Fe', 'Ti', 'Mg', 'Ni', 'Cu', 'Zr', 'Quartz'] only"
    if material_name == 'Al':
        SF_normalized = [100, 89.7536, 64.7709, 52.6686, 49.3071, 38.2624, 31.9305, 30.1125, 24.0169, 20.4462, 15.8923, 13.7942, 13.1789, 11.0639, 9.779, 9.3981, 8.0722, 7.2516, 7.0058, 6.1394] # for Al_fcc
    elif material_name == 'Fe':
        SF_normalized = [100, 66.6364, 48.2363, 36.9558, 29.5465, 24.4313, 20.7599, 18.0370, 15.9570, 14.3240, 13.0086, 11.9235, 11.0083, 9.5323, 8.9203] # for Fe_bcc
    elif material_name == 'Ti':
        # SF_normalized = [51.7594, 100.0, 85.0928, 43.0902, 78.1510, 63.0198, 35.2847, 69.3538, 59.5010, 66.0269, 31.9578, 30.6782, 50.2239, 28.4709, 48.5605, 43.7985, 26.8714, 46.0333, 26.2316, 51.9834, 43.8899, 49.8401, 48.9763, 41.5547, 23.8004, 47.2809]
        SF_normalized = [100, 93.5415, 68.1219, 55.0369, 44.1783, 42.6498, 38.6107, 35.6347, 32.7575, 27.4705, 25.2868, 24.0557, 23.8721] # for Ti_hcp done by setup_hkl.m
    elif material_name == 'Mg':
        # SF_normalized = [51.2222, 100.0, 85.2757, 44.8550, 83.0017, 67.9363, 38.03297, 74.92894, 64.24105, 71.80216, 34.50824, 33.14383, 53.43945, 30.01706, 50.93803, 57.24844, 27.68619, 47.47015, 26.71973]
        SF_normalized = [100, 96.1998, 76.3143, 64.2260, 53.2580, 51.989, 48.4093, 43.5893, 40.7357, 32.1141, 29.5935, 27.0490, 25.5224, 23.8721, 23.8721, 23.8721, 23.8721, 23.8721] # for Mg_hcp
    elif material_name == 'Ni':
        SF_normalized = [100, 87.4167, 55.7506, 42.3556, 39.0017, 29.0863, 24.0994, 22.7510, 18.4729, 16.1212, 13.2523, 11.9639, 11.5878, 10.2932, 9.4971, 9.2581, 8.4092, 7.8641, 7.6967, 7.0864] # for Ni_fcc
    elif material_name == 'Cu':
        SF_normalized = [100, 87.4290, 55.5880, 42.1401, 38.7768, 28.8355, 23.8277, 22.4713, 18.1577, 15.7783, 12.8689, 11.5619, 11.1808, 9.8718, 9.0707, 8.8311, 7.9843, 7.4452, 7.2804, 6.6839] # for Cu_fcc
    elif material_name == 'Zr':
        SF_normalized = [51.13079, 100.0, 85.48158, 45.20006, 84.59592, 69.95097, 39.52238, 78.1591, 67.23074, 75.73936, 36.97612, 35.99557, 59.84501, 66.29764, 32.6111, 56.08097, 32.01012, 63.41926, 53.77194, 61.09442, 60.27202, 51.06753] # for Zr_hcp
    elif material_name == 'Quartz':
        SF_normalized = [58.35, 33.38, 53.24, 30.86, 52.82, 41.35, 26.41, 72.51, 29.42, 33.47, 60.60, 44.20, 6.73, 12.62, 53.46, 59.34, 39.00, 23.89, 34.44, 64.27, 100.0, 47.48, 7.78, 93.12, 33.74, 65.78, 69.35, 43.48, 57.90, 57.99, 25.27, 34.95, 56.55, 63.76, 20.82, 41.86, 27.97, 5.32, 5.59, 27.52, 9.62, 35.42, 59.13, 37.38, 61.06, 34.52, 59.44, 18.30, 49.79, 10.91, 47.81, 43.30, 8.95, 33.35] # for trigonal quartz
    else:
        SF_normalized = None
    return SF_normalized


def get_hkls_weight_for_fcc(hkls, default=1.0):
    """
    Assign weight (= 1 - overlap probabilities) to hkls based on their shared {111}<112> twin reflection for fcc materials such as Al, Ni, Cu.
    Args:
        hkls (numpy array): (N, 3) ndarray of int array of Miller indices, e.g. using forward_model.get_hkls(ucell, dsmax, verbose)
        default (float): optional, value assigned if an hkl family is not found.
                         Default is 1.
    Returns:
        hkls_weight: (N,) ndarray, weight assigned to each hkl
    """
    #sum(hkl^2)  {h k l}    1 - overlaps percent(%)
    shared_reflection_table = {
    (3,  (1,1,1)): 1 - 0.25,
    (4,  (0,0,2)): 1 - 0.00,
    (8,  (0,2,2)): 1 - 0.50,
    (11, (1,1,3)): 1 - 0.50,
    (12, (2,2,2)): 1 - 0.25,
    (16, (0,0,4)): 1 - 0.00,
    (19, (1,3,3)): 1 - 0.00,
    (20, (0,2,4)): 1 - 0.50,
    (24, (2,2,4)): 1 - 0.25,
    (27, (1,1,5)): 1 - 0.43,
    (32, (0,4,4)): 1 - 0.50,
    (35, (1,3,5)): 1 - 0.50,
    (36, (2,4,4)): 1 - 0.40,
    (40, (0,2,6)): 1 - 0.00,
    (43, (3,3,5)): 1 - 0.00,
    (44, (2,2,6)): 1 - 0.50,
    (48, (4,4,4)): 1 - 0.25,
    }
    hkls = np.asarray(hkls)
    if hkls.ndim != 2 or hkls.shape[1] != 3:
        raise ValueError("hkls must have shape (N, 3)")
    abs_sorted = np.sort(np.abs(hkls), axis=1)
    sumsq = np.sum(hkls**2, axis=1)
    hkls_weight = np.empty(len(hkls), dtype=float)
    for i, (s, hkl) in enumerate(zip(sumsq, abs_sorted)):
        hkls_weight[i] = shared_reflection_table.get((int(s), tuple(hkl)), default)

    return hkls_weight


def get_hkls_weight_for_hcp(hkls, default=1.0):
    """
    Assign weight (= 1 - overlap probabilities) to hkls based on their shared {10-12}<-1011> (T1) twin reflection for hcp materials such as Ti, Zr, Mg.
    Args:
        hkls (numpy array): (N, 3) ndarray of int array of Miller indices, e.g. using forward_model.get_hkls(ucell, dsmax, verbose)
        default (float): optional, value assigned if an hkl family is not found.
                         Default is 1.
    Returns:
        hkls_weight: (N,) ndarray, weight assigned to each hkl
    """
    # {h k l}    1 - overlaps percent(%)
    shared_reflection_table = {
    ( 0, -1,  0): 1 - 0.33,
    ( 0,  0, -2): 1 - 1.00,
    ( 0,  1,  1): 1 - 0.66,
    ( 1,  0,  2): 1 - 0.16,
    ( 1,  1,  0): 1 - 0.33,
    ( 0,  1,  3): 1 - 0.33,
    ( 2,  0,  0): 1 - 0.66,
    ( 1,  1,  2): 1 - 0.33,
    ( 2,  0, -1): 1 - 0.00,
    ( 0,  0, -4): 1 - 0.00,
    ( 2,  0,  2): 1 - 0.50,
    ( 1,  0,  4): 1 - 0.16,
    ( 0, -2,  3): 1 - 0.00,
    ( 3, -1,  0): 1 - 0.00,
    (-2, -1,  1): 1 - 0.33,
    (-1,  2,  4): 1 - 0.00,
    (-2,  3,  2): 1 - 0.16,
    ( 1, -1,  5): 1 - 0.00,
    ( 0, -2,  4): 1 - 0.50,
    ( 0, -3,  0): 1 - 0.00,
    ( 0,  3,  1): 1 - 0.33,
    ( 2,  1, -3): 1 - 0.33,
    ( 3,  0, -2): 1 - 0.00,
    ( 0,  0,  6): 1 - 0.00,
    ( 2,  0,  5): 1 - 0.00,
    (-1,  1,  6): 1 - 0.00,
    ( 0,  3, -3): 1 - 0.33,
    ( 1,  2,  4): 1 - 0.16,
    (-2,  4,  0): 1 - 0.33,
    (-1,  4,  0): 1 - 0.33,
    ( 2, -4,  2): 1 - 0.33,
    ( 1,  3, -1): 1 - 0.00,
    (-1,  2,  6): 1 - 0.00,
    ( 0,  3,  4): 1 - 0.16,
    ( 3,  1,  2): 1 - 0.16,
    ( 2, -3,  5): 1 - 0.16,
    (-2,  0,  6): 1 - 0.16,
    ( 1,  0,  7): 1 - 0.00,
    ( 1, -4,  3): 1 - 0.16,
    ( 4,  0,  0): 1 - 0.00,
    ( 4,  0,  1): 1 - 0.00,
    ( 0,  3,  5): 1 - 0.50,
    ( 2, -4,  4): 1 - 0.33,
    ( 0,  4,  2): 1 - 0.33,
    (-1, -2,  6): 1 - 0.33,
    (-4,  1,  4): 1 - 0.33,
    (-2,  0,  7): 1 - 0.16,
    ( 0,  4,  3): 1 - 0.16,
    ( 0,  0, -8): 1 - 0.00,
    ( 5, -2,  0): 1 - 0.00,
    ( 2,  3,  1): 1 - 0.33,
    (-3,  0,  6): 1 - 0.16,
    ( 0,  1,  8): 1 - 0.00,
    ( 2, -5,  2): 1 - 0.00,
    ( 1, -4,  5): 1 - 0.33,
    ( 4, -4, -4): 1 - 0.33,
    ( 4,  1,  0): 1 - 0.00,
    (-4,  5,  1): 1 - 0.16,
    (-3,  1,  7): 1 - 0.33,
    ( 3,  2, -3): 1 - 0.33,
    (-1, -1,  8): 1 - 0.33,
    (-5,  4,  2): 1 - 0.16,
    (-2, -2,  6): 1 - 0.33,
    ( 2,  0, -8): 1 - 0.00,
    ( 4,  0,  5): 1 - 0.16,
    ( 3, -3,  7): 1 - 0.16,
    (-1, -3,  6): 1 - 0.33,
    (-4, -1,  3): 1 - 0.16,
    (-3,  5,  4): 1 - 0.16,
    ( 1, -1,  9): 1 - 0.16,
    (-5,  0,  0): 1 - 0.00,
    ( 5,  0,  1): 1 - 0.16,
    ( 4,  1,  4): 1 - 0.33,
    (-1,  3, -8): 1 - 0.16,
    }
    hkls = np.asarray(hkls)
    if hkls.ndim != 2 or hkls.shape[1] != 3:
        raise ValueError("hkls must have shape (N, 3)")

    def hcp_dspacing(h, k, l, a = 2.9515, c = 4.6974):
        return 1.0 / np.sqrt(
            (4.0/3.0) * (h*h + h*k + k*k) / (a*a)
            + (l*l) / (c*c))
    
    ref_hkls = np.array(list(shared_reflection_table.keys()))
    ref_ds = np.array([hcp_dspacing(h, k, l) for h, k, l in ref_hkls])
    ref_weight = np.array(list(shared_reflection_table.values()))

    ds = np.array([hcp_dspacing(h, k, l) for h, k, l in hkls])

    hkls_weight = np.empty(len(hkls), dtype=float)
    for i, d in enumerate(ds):
        j = np.argmin(np.abs(ref_ds - d))
        if abs(ref_ds[j] - d) < 1e-5:
            hkls_weight[i] = ref_weight[j]
        else:
            hkls_weight[i] = default
            
    return hkls_weight


def get_hkls_weight(twin_recon, crystal_system, hkls):
    """
    get hkls_weight for the case where twin_recon == True and crystal_system is in ['cubic', 'hexagonal']
    """
    hkls = np.asarray(hkls)
    if twin_recon:
        try:
            if crystal_system == 'cubic':
                hkls_weight = get_hkls_weight_for_fcc(hkls, default=1.0)
                print("I will consider hkls_weight for {}".format(crystal_system))
            elif crystal_system == 'hexagonal':
                hkls_weight = get_hkls_weight_for_hcp(hkls, default=1.0)
                print("I will consider hkls_weight for {}".format(crystal_system))
            else:
                hkls_weight = np.ones(hkls.shape[0], dtype='float')
        except Exception as e:
            logging.info("Failed to get hkls_weight: {}".format(e))
            hkls_weight = np.ones(hkls.shape[0], dtype='float')
    else:
        hkls_weight = np.ones(hkls.shape[0], dtype='float')
    return hkls_weight


def _dty_chunk_ranges(sparse, nr_rot, nr_hkl, free_bytes):
    """Plan owned row intervals within 80 percent of currently free GPU memory."""
    count = len(sparse['dtys'])
    if count == 0:
        raise ValueError("Sparse scoring requires at least one dty row")
    offsets = np.append(np.asarray(sparse['dty_indices'], dtype=np.int64).reshape(-1),
                        len(sparse['rows']))
    # Match ForwardComp's device dtypes, including both per-row coordinates.
    pixel_bytes = 3 * np.dtype(np.uint16).itemsize
    row_bytes = (nr_rot + 1) * np.dtype(np.int64).itemsize + 2 * np.dtype(np.float32).itemsize
    prefix = offsets * pixel_bytes + np.arange(count + 1, dtype=np.int64) * row_bytes
    fixed_bytes = (5 * nr_hkl + nr_rot + 9) * np.dtype(np.float32).itemsize
    full_bytes = int(prefix[-1] - prefix[0]) + fixed_bytes + 29 * 4
    budget = int(free_bytes * 0.8)
    if full_bytes <= budget:
        return [(0, count)], full_bytes, full_bytes, budget

    # Chunk metadata adds five floats and one end offset.
    fixed_bytes += 34 * 4 + 8
    ranges = []
    largest = 0
    start = 0
    while start < count:
        last_loaded = np.searchsorted(prefix, prefix[start] + budget - fixed_bytes,
                                      side='right') - 1
        stop = count if last_loaded == count else last_loaded - 1
        if stop <= start:
            raise MemoryError("Insufficient free GPU memory for dty row {} and its overlap row "
                              "({:.3f} GiB budget)".format(start, budget / 1024.0**3))
        ranges.append((start, stop))
        largest = max(largest, int(prefix[last_loaded] - prefix[start]) + fixed_bytes)
        start = stop
    return ranges, full_bytes, largest, budget


def _scoring_dty_ranges(sparse, nr_rot, nr_hkl):
    """Log sparse provenance and the current device-memory decision."""
    free_bytes, total_bytes = cuda.mem_get_info()
    ranges, full_bytes, largest, budget = _dty_chunk_ranges(sparse, nr_rot, nr_hkl, free_bytes)
    source = sparse.get('_sparse_source', 'caller-provided in-memory arrays')
    gib = 1024.0**3
    logging.info("Sparse scoring source: %s; upload %.3f GiB; GPU free %.3f / %.3f GiB total; "
                 "budget %.3f GiB; largest upload %.3f GiB; dty chunks: %d",
                 source, full_bytes / gib, free_bytes / gib, total_bytes / gib,
                 budget / gib, largest / gib, len(ranges))
    return ranges


def _dty_chunks(sparse, omega_origins, is_um, ranges):
    """Yield sparse slices with an upper halo and the global translation grid."""
    dtys = sparse['dtys'] if is_um else sparse['dtys'] * 1000
    count = len(dtys)
    offsets = sparse['dty_indices']
    nr_rot = sparse['nr_rot_per_dty']
    for start, stop in ranges:
        load_stop = min(stop + 1, count)
        first_pixel = int(offsets[start].item())
        last_pixel = (int(offsets[load_stop].item()) if load_stop < count
                      else len(sparse['rows']))
        pixels = slice(first_pixel, last_pixel)
        chunk = [start, stop, count, dtys[0], dtys[-1]]
        # Keep the last omega frame in the halo row addressable.
        chunk_offsets = np.append(offsets[start:load_stop] - first_pixel,
                                  last_pixel - first_pixel)
        yield (chunk_offsets,
               sparse['nnzs_sum'][start * nr_rot:load_stop * nr_rot],
               sparse['cols'][pixels], sparse['rows'][pixels],
               sparse['intensities'][pixels], dtys[start:load_stop],
               omega_origins[start:load_stop], chunk)


def _chunk_calculator(hkls, hkls_sf, hkls_weight, chunk, rot_angles, RotDet, param):
    """Allocate one translation chunk using the additive CUDA output layout."""
    offsets, nnzs, cols, rows, intensities, dtys, origins, geometry = chunk
    param = np.append(param, geometry)
    param[21] = len(dtys)
    calculator = ForwardComp(_use_dty_chunk=True)
    try:
        calculator.allocate_sparse_data(hkls, hkls_sf, hkls_weight, offsets, nnzs,
                                        cols, rows, intensities, dtys, rot_angles,
                                        origins, RotDet, param)
    except Exception:
        calculator.cleanup()
        raise
    return calculator


def _finalize_chunk_scores(totals):
    """Normalize reflection counts and intensity statistics after summing chunks."""
    scores = np.zeros(totals.shape[:-1] + (4,), dtype=np.float32)
    scores[..., :2] = totals[..., :2]
    predicted, matched, cross, observed_sq, predicted_sq, overlap, observed, expected = np.moveaxis(totals, -1, 0)
    np.divide(matched, predicted, out=scores[..., 2], where=predicted > 0)
    valid = (observed_sq > 0) & (predicted_sq > 0)
    scores[..., 3][valid] = (cross[valid] / (np.sqrt(observed_sq[valid]) *
                                            np.sqrt(predicted_sq[valid])) *
                             (2 * overlap[valid] / (observed[valid] + expected[valid])))
    return scores


def _select_chunk_voxels(voxels, scores, intensity_drop_off):
    """Select a single orientation per voxel from the combined scores."""
    best = np.argmax(scores[..., 2], axis=1)
    selected = scores[np.arange(len(voxels)), best]
    output = np.empty((len(voxels), 10), dtype=np.float32)
    output[:, :5] = voxels
    output[:, 5:8] = selected[:, [0, 1, 3]]
    output[:, 8] = ((selected[:, 2] > voxels[:, 3]) &
                    (selected[:, 3] > voxels[:, 4] * (1 - intensity_drop_off)))
    output[:, 9] = best
    return output


def ds_fwd_comp(dset_file, phase_str, grainmap_file = None, dsmax = None, ds_tol = 0.005, y0 = 0, is_um_by_default = True, int_factor = 100.0, tol_pixel = 0.5, SF_normalized = None,
                max_grid_dim = 2e9, chunk_size = 50, sparse_cuda_dict = None, cuda_peakfile = 'sparse_cuda.h5', f2scan = False, twin_recon = False, plot_flag = True, verbose=1):
    """
    compute forward calculated peaks on the detector and the corresponding completeness for a given grain map using gpu
    Args:
        dset_file (str): dataset file name
        phase_str (str): phase name
        grainmap_file (str): default select the tensor map after strain refinement
        dsmax (float): maximum d-start [angstrom^-1]
        ds_tol (float): ds tolerance to filter sparse pixels
        y0 (float): shift of center-of-rotation in microns
        is_um_by_default (bool): flag of y0 default unit
        int_factor (float): intensity pre-factor
        tol_pixel (float): tolerance in pixel position [pixel]
        SF_normalized (numpy array): normalized structure factor for each hkl family
        max_grid_dim (int): maximum grid dimension 0, e.g. Maximum grid dimensions: 2147483647, 65535, 65535 for 48 GB A40 GPU
        chunk_size (int): chunk size for reading sparse pixels file
        sparse_cuda_dict (dict): sparse cuda peaks dictionary
        cuda_peakfile (str): cuda peaks filename excluding the analysis path
        f2scan (bool): data collected by f2scan macro or not
        twin_recon (bool): consider the hkls_weight or not
        plot_flag (bool): flag to plot the completeness map
        verbose (int): 0, 1 or 2, verbose level
    Returns:
        fwd_comp (numpy array): completeness array, N*4 [Nr_simu, Nr_inter, Completeness, int_corr]
        fwd_comp_map (numpy array): 3D completeness map
        fwd_int_corr_map (numpy array): 3D intensity correlation map
        gm (class): grain map instance from ImageD11.forward_model.grainmaps.grainmap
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
    ucell = ds.phases.unitcells[phase_str]
    crystal_system = get_crystal_system_from_spacegroup(ucell.spacegroup)
    
    # estimate ds_max
    ttheta = np.arctan(np.sqrt((p['detysize']/2*p['pixelysize'])**2 + (p['detzsize']/2*p['pixelzsize'])**2) / p['Lsam2det']) # maximum two-theta [rad]    
    if dsmax is None:
        dsmax = 2*np.sin(ttheta/2)/p['wavelength']
    if verbose >= 1:
        logging.info("Got crystal_system of {} for {}".format(crystal_system, phase_str))
        logging.info("Estimated maximum two-theta = {} deg, I will use dsmax = {} A^-1".format(np.degrees(ttheta), dsmax))
        logging.info('Loading hkl from {} unitcell'.format(phase_str))
    
    # get hkl and their normalized structure factor
    if SF_normalized is None:
        try:
            cf = ds.get_cf_2d()
            ds.update_colfile_pars(cf)
            cf_strong = select_ring_peaks_by_intensity(cf, frac=0.99, dsmax=dsmax, dstol=0.005, ucell=ucell, doplot=None)
            hkls, hkls_sf = get_SF_normalized_from_cf(cf_strong, ucell, dsmax = dsmax)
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
        hkls, hkls_sf = get_SF_normalized_from_cf(None, ucell, dsmax=dsmax, SF_normalized=SF_normalized, verbose=verbose)

    # get hkls_weight
    hkls_weight = get_hkls_weight(twin_recon, crystal_system, hkls)

    # load the grain map
    if grainmap_file is None:
        grainmap_file = get_grainmap_file_from_ds(ds, phase_str, combined_map=False)
    elif not os.path.isabs(grainmap_file):
        grainmap_file = os.path.join(ds.analysispath, grainmap_file) # make sure it is an absolute path
    if verbose >= 1:
        logging.info("Loading grain map from {}".format(grainmap_file))
    gm = grainmaps.grainmap(filename = grainmap_file, crystal_system=crystal_system)
    label_list, pos_list, U_list, B_list, Rmax, mask = get_voxel_list_from_DS(gm.DS, is_um_by_default=is_um_by_default)
    
    # read sparse file and convert to cuda-compatible peaks
    if sparse_cuda_dict is None:
        # sparse_cuda_dict = cuda_sparse_pixel.auto_load_sparse_cuda(ds, cuda_peakfile=cuda_peakfile, chunk_size=chunk_size, verbose=verbose)
        # dtys will keep the same unit, whereas dty_positions will be in mm unit regardless of the initial unit
        sparse_cuda_dict = cuda_sparse_pixel.auto_load_and_filter_sparse_cuda(dset_file, phase_str, dsmax=dsmax, ds_tol=ds_tol, y0=y0, is_um_by_default=is_um_by_default,
                                                     cuda_peakfile=cuda_peakfile, chunk_size=chunk_size, f2scan=f2scan, verbose=verbose)
        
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
    if 'rot_start_each_dty' in sparse_cuda_dict.keys():
        rot_start_each_dty = sparse_cuda_dict['rot_start_each_dty']
    else:
        rot_start_each_dty = np.repeat(rot_angles[0], sparse_cuda_dict['dtys'].shape[0])
    nr_hkl = hkls.shape[0]
    nr_dty = sparse_cuda_dict['dtys'].shape[0]
    if is_um_by_default:
        y0 = y0/1000   # convert to [mm]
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

    dty_ranges = _scoring_dty_ranges(sparse_cuda_dict, nr_rot, nr_hkl)
    if len(dty_ranges) > 1:
        # Process data in chunks with optional garbage collection
        # chunk_size = int(0.95*max_grid_dim/(nr_hkl*2*25)) # add a factor of 0.95 for safety
        chunk_size = int(0.95*max_grid_dim/(nr_hkl*2*4)) # updated on Jan 7th, 2026
        n_voxels = pos_list.shape[0]
        n_chunks = (n_voxels + chunk_size - 1) // chunk_size
        
        if verbose >= 1:
            logging.info('Processing {} voxels in {} chunks of size {}'.format(n_voxels, n_chunks, chunk_size))
    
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
            for chunk in _dty_chunks(sparse_cuda_dict, rot_start_each_dty,
                                             is_um_by_default, dty_ranges):
                calculator = _chunk_calculator(hkls, hkls_sf, hkls_weight, chunk,
                                                      rot_angles, RotDet, param)
                try:
                    totals += calculator.run(pos_chunk, U_chunk, S, B_chunk)
                finally:
                    calculator.cleanup()
            output_comp_chunk = _finalize_chunk_scores(totals)
            all_outputs_comp.append(output_comp_chunk)
    else:
        # compute in one-shot without the need to chunk dtys
        # it is also runnable by the chunking but decide to separate the code for readability
        param = [p['Energy'], nr_rot, nr_hkl, p['Lsam2det'], p['dety00'], p['detz00'], p['dety0'], p['detz0'],
                 p['pixelysize'], p['pixelzsize'], p['detysize'], p['detzsize'], p['BeamStopY'][0], p['BeamStopY'][1],
                 p['BeamStopZ'][0], p['BeamStopZ'][1], y0, int_factor, Rmax, flip_lr_flag, flip_ud_flag, nr_dty, tol_pixel, int(f2scan)]
        param = np.asarray(param, dtype='float')
        # Initialize CUDA calculator and allocate sparse data once
        cuda_fwd_comp = ForwardComp()
        if is_um_by_default:
            cuda_fwd_comp.allocate_sparse_data(
                hkls, hkls_sf, hkls_weight, sparse_cuda_dict['dty_indices'], sparse_cuda_dict['nnzs_sum'], sparse_cuda_dict['cols'],
                sparse_cuda_dict['rows'], sparse_cuda_dict['intensities'], sparse_cuda_dict['dtys'], rot_angles, rot_start_each_dty, RotDet, param
            )
        else:
            print("run this with dtys as mm")
            cuda_fwd_comp.allocate_sparse_data(
                hkls, hkls_sf, hkls_weight, sparse_cuda_dict['dty_indices'], sparse_cuda_dict['nnzs_sum'], sparse_cuda_dict['cols'],
                sparse_cuda_dict['rows'], sparse_cuda_dict['intensities'], sparse_cuda_dict['dtys']*1000, rot_angles, rot_start_each_dty, RotDet, param
            )

        # Process data in chunks with optional garbage collection
        # chunk_size = int(0.95*max_grid_dim/(nr_hkl*2*25)) # add a factor of 0.95 for safety
        chunk_size = int(0.95*max_grid_dim/(nr_hkl*2*4)) # updated on Jan 7th, 2026
        n_voxels = pos_list.shape[0]
        n_chunks = (n_voxels + chunk_size - 1) // chunk_size
        
        if verbose >= 1:
            logging.info('Processing {} voxels in {} chunks of size {}'.format(n_voxels, n_chunks, chunk_size))
    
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
    
    if all_outputs_comp and isinstance(all_outputs_comp[0], np.ndarray):
        fwd_comp = np.vstack(all_outputs_comp)
        mask_ind = np.argwhere(mask==True)
        fwd_comp_map = np.zeros(mask.shape, dtype='float')
        assert mask_ind.shape[0] == fwd_comp.shape[0], "The length of masked voxels must be equal to the length of fwd_comp"
        fwd_comp_map[mask_ind[:, 0], mask_ind[:, 1], mask_ind[:, 2]] = fwd_comp[:, 2]

        fwd_int_corr_map = np.zeros(mask.shape, dtype='float')
        fwd_int_corr_map[mask_ind[:, 0], mask_ind[:, 1], mask_ind[:, 2]] = fwd_comp[:, 3]

        fwd_Nr_map = np.zeros(mask.shape, dtype='float')
        fwd_Nr_map[mask_ind[:, 0], mask_ind[:, 1], mask_ind[:, 2]] = fwd_comp[:, 1]
        if plot_flag:
            try:
                plot_comp_map(gm.DS, fwd_comp_map, fwd_int_corr_map)
            except Exception as e:
                logging.error('Not able to plot because of {}'.format(e))
        # write output
        try:
            fwd_outname = os.path.join(ds.analysispath, 'fwd_comp_' + phase_str + '.h5')
            io.delete_file_if_exists(fwd_outname)
            with h5py.File(fwd_outname, 'w') as hout:
                hout.create_dataset('fwd_comp', data = fwd_comp, dtype='float32')
                hout.create_dataset('fwd_comp_map', data = fwd_comp_map, dtype='float32')
                hout.create_dataset('fwd_int_corr_map', data = fwd_int_corr_map, dtype='float32')
                hout.create_dataset('fwd_Nr_map', data = fwd_Nr_map, dtype='int32')
            print("Data has been written to {}".format(fwd_outname))
        except Exception as e:
            logging.error('Not able to write the output because of {}'.format(e))
    else:
        fwd_comp = None
        fwd_comp_map = None
        fwd_int_corr_map = None
    end = time.perf_counter()
    print("Total execution time: {:.4f} seconds".format(end - start))
    
    return fwd_comp, fwd_comp_map, fwd_int_corr_map, gm


def ds_fwd_voxel(dset_file, phase_str, Us, DS = None, sample_mask_file = 'sample_mask.edf', voxel_mask = None, voxel_size = None, dsmax = None, y0 = 0, is_um_by_default = True,
                 int_factor = 100.0, tol_pixel = 0.5, hkls_sf = None, ds_tol = 0.005, intensity_drop_off = 0.05, max_grid_dim = 2e9, chunk_size = 50,
                 sparse_cuda_dict = None, cuda_peakfile = 'sparse_cuda.h5', f2scan = False, twin_recon = False, plot_flag = True, verbose=1, _cache=None):
    """
    compute forward completeness for calculated peaks on the detector and the corresponding completeness for a given grain map using gpu
    Args:
        dset_file (str): dataset file name
        phase_str (str): phase name
        Us (numpy array): N*3*3 orientation matrices
        DS (dict): dictionary grain map, contain 'U', 'B', 'labels', 'completeness', 'intensity'
        sample_mask_file (str): default filename for the sample mask sample_mask.edf
        voxel_mask (numpy array): voxel mask for regional indexing
        voxel_size (float): voxel size for reconstruction, default is the same as ds.ystep [um]
        dsmax (float): maximum d-start [angstrom^-1]
        y0 (float): shift of center-of-rotation in microns
        is_um_by_default (bool): flag of y0 default unit
        int_factor (float): intensity pre-factor
        tol_pixel (float): tolerance in pixel position [pixel]
        hkls_sf (numpy array): normalized structure factor for each hkl relection
        ds_tol (float): ds tolerance to filter sparse pixels
        intensity_drop_off (float): intensity drop-off value to control the indexing together with the completeness
        max_grid_dim (int): maximum grid dimension 0, e.g. Maximum grid dimensions: 2147483647, 65535, 65535 for 48 GB A40 GPU
        chunk_size (int): chunk size for reading sparse pixels file
        sparse_cuda_dict (dict): sparse cuda peaks dictionary
        cuda_peakfile (str): cuda peaks filename excluding the analysis path
        f2scan (bool): data collected by f2scan macro or not
        twin_recon (bool): consider the hkls_weight or not
        plot_flag (bool): flag to plot the completeness map
        verbose (int): 0, 1 or 2, verbose level
    Returns:
        DS (dict): dictionary grain map, contain 'U', 'B', 'labels', 'completeness', 'intensity'
        fwd_voxel (numpy array): N*10 array with columns of [x y z old_comp old_int_corr Nr_simu Nr_inter int_corr flag_to_accpect_index indice_of_U]
    """
    import xfab
    
    start = time.perf_counter()
    if _cache is None:
        ds = ImageD11.sinograms.dataset.load(dset_file)
        if verbose >= 2:
            logging.info('Loading par file:')
            logging.info(ds.parfile)
        pars = ImageD11.parameters.read_par_file(ds.parfile)
        p = pars_conversion.convert_ImageD11pars2p(pars)
        # load phases from parameter file
        ds.phases = ds.get_phases_from_disk()
        ucell = ds.phases.unitcells[phase_str]
        crystal_system = get_crystal_system_from_spacegroup(ucell.spacegroup)

        # estimate ds_max
        ttheta = np.arctan(np.sqrt((p['detysize']/2*p['pixelysize'])**2 + (p['detzsize']/2*p['pixelzsize'])**2) / p['Lsam2det']) # maximum two-theta [rad]
        if dsmax is None:
            dsmax = 2*np.sin(ttheta/2)/p['wavelength']
        if verbose >= 2:
            logging.info("Got crystal_system of {} for {}".format(crystal_system, phase_str))
            logging.info("Estimated maximum two-theta = {} deg, I will use dsmax = {} A^-1".format(np.degrees(ttheta), dsmax))
            logging.info('Loading hkl from {} unitcell'.format(phase_str))
        if voxel_size is None:
            voxel_size = ds.ystep     # [um/pixel]
        if not is_um_by_default:
            voxel_size = voxel_size*1000
        if verbose >= 2:
            logging.info("The voxel size of the reconstruction will be {} um".format(voxel_size))

        # get hkl and their normalized structure factor
        if hkls_sf is None:
            try:
                cf = ds.get_cf_2d()
                ds.update_colfile_pars(cf)
                cf_strong = select_ring_peaks_by_intensity(cf, frac=0.99, dsmax=dsmax, dstol=0.005, ucell=ucell, doplot=None)
                hkls, hkls_sf = get_SF_normalized_from_cf(cf_strong, ucell, dsmax = dsmax)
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
        hkls_weight = get_hkls_weight(twin_recon, crystal_system, hkls)
    else:
        ds = _cache.ds
        p = _cache.p
        ucell = _cache.ucell
        crystal_system = _cache.crystal_system
        dsmax = _cache.dsmax
        hkls = _cache.hkls
        hkls_sf = _cache.hkls_sf
        hkls_weight = _cache.hkls_weight
        if voxel_size is None:
            voxel_size = _cache.voxel_size
        if not is_um_by_default:
            voxel_size = voxel_size*1000
    
    # load the mask and generate the voxel list [x y z comp int_corr]
    if not os.path.isabs(sample_mask_file):
        sample_mask_file = os.path.join(ds.analysispath, sample_mask_file)
    if DS is None:
        # read sample mask from file
        import fabio
        try:
            sample_mask = fabio.open(sample_mask_file).data
            sample_mask = np.rot90(sample_mask) # needs 90 deg rotation to match reconstructed map
        except Exception as e:
            logging.error('Not able to find the sample mask file: {}'.format(sample_mask_file))
    else:
        # get voxel list from DS
        assert 'mask' in DS.keys(), "DS keys must contain mask"
        sample_mask = DS['mask']
    if len(sample_mask.shape)==2:
        # add an empty Z dimension
        sample_mask = sample_mask[np.newaxis, :, :]

    global_sample_mask = sample_mask
    if voxel_mask is None:
        voxel_mask = global_sample_mask
    else:
        voxel_mask = np.asarray(voxel_mask, dtype=bool)
        if voxel_mask.shape != global_sample_mask.shape:
            raise ValueError("voxel_mask shape {} does not match DS['mask'] shape {}.".format(voxel_mask.shape, global_sample_mask.shape))    
        voxel_mask = voxel_mask & global_sample_mask
    if len(voxel_mask.shape) == 2:
        # add an empty Z dimension
        voxel_mask = voxel_mask[np.newaxis, :, :]
    voxel_list, dims = get_voxel_list_from_sample_mask(sample_mask=voxel_mask, verbose=verbose)
    if voxel_list.shape[0] == 0:
        raise ValueError('voxel_mask does not contain any candidate voxels.')
    if verbose >= 0:
        logging.info('ds_fwd_voxel received {} voxels.'.format(voxel_list.shape[0]))

    if DS is not None:
        # also update voxel_lis columns corresponding to completeness and int_corr
        assert 'completeness' in DS.keys(), "DS keys must contain completeness"
        assert 'intensity' in DS.keys(), "DS keys must contain intensity"
        assert 'mask' in DS.keys(), "DS keys must contain mask"
        idx = (voxel_list[:, 2].astype(int),
               voxel_list[:, 1].astype(int), 
               voxel_list[:, 0].astype(int))
        # voxel_list[:, 3] = np.where(DS['mask'][idx] & np.isnan(DS['completeness'][idx]), 0, DS['completeness'][idx])
        # voxel_list[:, 4] = np.where(DS['mask'][idx] & np.isnan(DS['intensity'][idx]), 0, DS['intensity'][idx])
        voxel_list[:, 3] = np.where(voxel_mask[idx] & np.isnan(DS['completeness'][idx]), 0, DS['completeness'][idx])
        voxel_list[:, 4] = np.where(voxel_mask[idx] & np.isnan(DS['intensity'][idx]), 0, DS['intensity'][idx])        
        if verbose >= 1:
            logging.info("Updated voxel_list info")
    
    global_voxel_list, global_dims = get_voxel_list_from_sample_mask(sample_mask=sample_mask, verbose=0)
    
    spatial_range = (np.max(global_voxel_list[:, 0:3], axis=0) - np.min(global_voxel_list[:, 0:3], axis=0))
    if is_um_by_default:
        Rmax = ds.ystep/1000*np.sqrt(np.sum(spatial_range**2))/2 # sample radius [mm]
    else:
        Rmax = ds.ystep*np.sqrt(np.sum(spatial_range**2))/2      # sample radius [mm]

    # generate a list of B matrices
    if _cache is None:
        B0 = xfab.tools.form_b_mat(ucell.lattice_parameters)/(2*np.pi) # remove the factor of 2*pi to be consistent
    else:
        B0 = _cache.B0
    Bs = np.full((Us.shape[0], 3, 3), B0)

    # read sparse file and convert to cuda-compatible peaks
    if sparse_cuda_dict is None:
        # sparse_cuda_dict = cuda_sparse_pixel.auto_load_sparse_cuda(ds, cuda_peakfile=cuda_peakfile, chunk_size=chunk_size, verbose=verbose)
        sparse_cuda_dict = cuda_sparse_pixel.auto_load_and_filter_sparse_cuda(dset_file, phase_str, dsmax=dsmax, ds_tol=ds_tol, y0=y0,
                                                     is_um_by_default=is_um_by_default, cuda_peakfile=cuda_peakfile, chunk_size=chunk_size,
                                                     f2scan=f2scan, verbose=verbose)
    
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
    else:
        RotDet = _cache.RotDet
        S = _cache.S
        rot_angles = _cache.rot_angles
        nr_rot = _cache.nr_rot
        rot_start_each_dty = _cache.rot_start_each_dty
        flip_lr_flag = _cache.flip_lr_flag
        flip_ud_flag = _cache.flip_ud_flag
    nr_hkl = hkls.shape[0]
    nr_dty = sparse_cuda_dict['dtys'].shape[0]
    if is_um_by_default:
        y0 = y0/1000   # convert to [mm]
    if verbose >=2:
        logging.info('Start gpu calculation ...')

    dty_ranges = _scoring_dty_ranges(sparse_cuda_dict, nr_rot, nr_hkl)
    if len(dty_ranges) > 1:
        # Process data in chunks with optional garbage collection
        chunk_size = int(0.95*max_grid_dim/(nr_hkl*2*5)) # was 10
        bytes_per_voxel = (np.asarray(Us).size // 9) * 8 * np.dtype(np.float32).itemsize
        chunk_size = max(1, min(chunk_size, (32 * 1024**2) // max(1, bytes_per_voxel)))
        n_voxels = voxel_list.shape[0]
        n_chunks = (n_voxels + chunk_size - 1) // chunk_size
        
        if verbose >= 2:
            logging.info('Processing {} voxels in {} chunks of size {}'.format(n_voxels, n_chunks, chunk_size))
    
        all_outputs_comp = []
        for i in range(n_chunks):
            start_idx = i * chunk_size
            end_idx = min((i + 1) * chunk_size, n_voxels)
            
            if verbose >= 2:
                logging.info('Processing chunk {}/{} ({} voxels)'.format(i+1, n_chunks, end_idx - start_idx))
            
            # Extract chunk
            voxel_list_chunk = voxel_list[start_idx:end_idx, :]
            
            param = [p['Energy'], nr_rot, nr_hkl, p['Lsam2det'], p['dety00'], p['detz00'], p['dety0'], p['detz0'],
                     p['pixelysize'], p['pixelzsize'], p['detysize'], p['detzsize'], p['BeamStopY'][0], p['BeamStopY'][1],
                     p['BeamStopZ'][0], p['BeamStopZ'][1], y0, int_factor, Rmax, flip_lr_flag, flip_ud_flag, nr_dty, tol_pixel,
                     dims[0], dims[1], dims[2], voxel_size, intensity_drop_off, int(f2scan)]
            totals = np.zeros((len(voxel_list_chunk), np.asarray(Us).size // 9, 8), dtype=np.float64)
            for chunk in _dty_chunks(sparse_cuda_dict, rot_start_each_dty,
                                             is_um_by_default, dty_ranges):
                calculator = _chunk_calculator(hkls, hkls_sf, hkls_weight, chunk,
                                                      rot_angles, RotDet, param)
                try:
                    totals += calculator.run_fwd_voxel(voxel_list_chunk, Us, S, Bs)
                finally:
                    calculator.cleanup()
            output_comp_chunk = _finalize_chunk_scores(totals)
            output_comp_chunk = _select_chunk_voxels(voxel_list_chunk, output_comp_chunk, intensity_drop_off)
            all_outputs_comp.append(output_comp_chunk)
    else:
        # compute in one-shot without the need to chunk dtys
        # it is also runnable by the chunking but decide to separate the code for readability
        param = [p['Energy'], nr_rot, nr_hkl, p['Lsam2det'], p['dety00'], p['detz00'], p['dety0'], p['detz0'],
                 p['pixelysize'], p['pixelzsize'], p['detysize'], p['detzsize'], p['BeamStopY'][0], p['BeamStopY'][1],
                 p['BeamStopZ'][0], p['BeamStopZ'][1], y0, int_factor, Rmax, flip_lr_flag, flip_ud_flag, nr_dty, tol_pixel,
                 dims[0], dims[1], dims[2], voxel_size, intensity_drop_off, int(f2scan)]
        param = np.asarray(param, dtype='float')
        # Initialize CUDA calculator and allocate sparse data once
        cuda_fwd_comp = ForwardComp()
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
        chunk_size = int(0.95*max_grid_dim/(nr_hkl*2*5)) # was 10
        n_voxels = voxel_list.shape[0]
        n_chunks = (n_voxels + chunk_size - 1) // chunk_size
        
        if verbose >= 2:
            logging.info('Processing {} voxels in {} chunks of size {}'.format(n_voxels, n_chunks, chunk_size))
    
        all_outputs_comp = []
        for i in range(n_chunks):
            start_idx = i * chunk_size
            end_idx = min((i + 1) * chunk_size, n_voxels)
            
            if verbose >= 2:
                logging.info('Processing chunk {}/{} ({} voxels)'.format(i+1, n_chunks, end_idx - start_idx))
            
            # Extract chunk
            voxel_list_chunk = voxel_list[start_idx:end_idx, :]
            
            # Process chunk
            output_comp_chunk = cuda_fwd_comp.run_fwd_voxel(voxel_list_chunk, Us, S, Bs)
            all_outputs_comp.append(output_comp_chunk)
        # Cleanup GPU memory
        cuda_fwd_comp.cleanup()
        
    if verbose >= 2:
        logging.info('Finished GPU calculation for all chunks...')
    
    if all_outputs_comp and isinstance(all_outputs_comp[0], np.ndarray):
        # N*10 array:
        # [x y z old_comp old_int_corr Nr_simu Nr_inter int_corr flag_to_accpect_index indice_of_U]
        fwd_voxel = np.vstack(all_outputs_comp)
        # update DS
        if DS is None:
            DS = {}
            DS['mask'] = sample_mask
            DS['labels'] = np.full((dims[2], dims[1], dims[0]), -1)
            DS['completeness'] = np.full((dims[2], dims[1], dims[0]), np.nan)
            DS['intensity'] = np.full((dims[2], dims[1], dims[0]), np.nan)
            DS['nuniq'] = np.full((dims[2], dims[1], dims[0]), np.nan)          # number of intersected peaks, i.e. Nr_inter
            DS['U'] = np.full((dims[2], dims[1], dims[0], 3, 3), np.nan)
            DS['B'] = np.full((dims[2], dims[1], dims[0], 3, 3), np.nan)
            DS['voxel_size'] = [voxel_size, voxel_size, voxel_size] # [um]
        label_id = np.max(DS['labels'])
        for fwd_voxel_i in fwd_voxel:
            indices = [int(fwd_voxel_i[2]), int(fwd_voxel_i[1]), int(fwd_voxel_i[0])]
            if fwd_voxel_i[8] == 1 and fwd_voxel_i[5] > 0 and fwd_voxel_i[6]/fwd_voxel_i[5] > 0:
                # successfully indexed
                label_id += 1
                DS['labels'][indices[0], indices[1], indices[2]] = label_id
                DS['completeness'][indices[0], indices[1], indices[2]] = fwd_voxel_i[6] / fwd_voxel_i[5]
                DS['intensity'][indices[0], indices[1], indices[2]] = fwd_voxel_i[7]
                DS['nuniq'][indices[0], indices[1], indices[2]] = fwd_voxel_i[6]
                DS['U'][indices[0], indices[1], indices[2], :, :] = Us[int(fwd_voxel_i[9]), :, :]
                DS['B'][indices[0], indices[1], indices[2], :, :] = Bs[int(fwd_voxel_i[9]), :, :]
            elif fwd_voxel_i[8] == 0 and fwd_voxel_i[3] > 0:
                # get the previous completeness and intensity values
                DS['completeness'][indices[0], indices[1], indices[2]] = fwd_voxel_i[3]
                DS['intensity'][indices[0], indices[1], indices[2]] = fwd_voxel_i[4]

        nr_indexed = [np.where(DS['completeness']>=0.45)[0].shape[0], np.where(DS['completeness']>=0.65)[0].shape[0], np.where(DS['completeness']>=0.85)[0].shape[0]]  # number of voxels with completeness >= 0.45, 0.65, 0.85
        nr_indexed = np.array(nr_indexed)
        nr_total = np.count_nonzero(DS['mask'])
        print("Indexed {}/{} = {} voxels with completeness >=0.45, 0.65, 0.85, respectively, ...".format(nr_indexed, nr_total, nr_indexed/nr_total))
        # TO DO, save the DS output
    else:
        fwd_voxel = None
        DS = None
    end = time.perf_counter()
    if verbose >= 1:
        print("Total execution time: {:.4f} seconds".format(end - start))
    
    return DS, fwd_voxel


if __name__ == "__main__":
    # Create an ArgumentParser object
    parser = argparse.ArgumentParser()

    # Add command-line options
    parser.add_argument('--directory', '-d', default=os.getcwd(), help='Processing directory containing dataset file ')
    parser.add_argument('--phase_str', '-p', default=None, help='Phase string defined in the grain map ')
    parser.add_argument('--grainmap_file', '-f', default=None, help='Grain map file name in full path')
    parser.add_argument('--ds_max','-dm', default=None, help='Maximum ds range to consider in the calculation ')
    parser.add_argument('--ds_tol','-dt', default=None, help='ds tolerance to filter sparse pixels ')
    parser.add_argument('--y0', '-y', default=0.0, help='y0 value ')
    parser.add_argument('--is_um_by_default', '-um', default=1, help='Default y0 unit ')
    parser.add_argument('--int_factor', '-if', default=100.0, help='Intensity factor for computing the intensity ')
    parser.add_argument('--max_grid_dim','-mgd', default=2e9, help='Maximum grid dimension 0 limited by the GPU card ')
    parser.add_argument('--chunk_size', '-cs', default=50, help='Chunk size for reading sparse peaks ')
    parser.add_argument('--cuda_peakfile', '-cp', default='sparse_cuda.h5', help='cuda peaks filename excluding the analysis path ')
    parser.add_argument('--twin_recon', '-tr', default=0, help='twin_recon flag to consider hkls_weight ')
    parser.add_argument('--plot_flag', '-pl', default=1, help='Plot flag ')
    parser.add_argument('--verbose', '-v', default=1, help='Verbose level ')

    # Parse the command-line arguments
    args = parser.parse_args()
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
            if args.ds_max is None:
                ds_max = args.ds_max
            else:
                ds_max = float(args.ds_max)
            # perform cuda calculation
            fwd_comp, fwd_comp_map, fwd_int_corr_map, gm = ds_fwd_comp(dset_file, phase_str, grainmap_file = args.grainmap_file, dsmax = ds_max, y0 = float(args.y0),
                                                     is_um_by_default = bool(args.is_um_by_default), int_factor = float(args.int_factor), ds_tol = float(args.ds_tol),
                                                     max_grid_dim = float(args.max_grid_dim), chunk_size = int(args.chunk_size), cuda_peakfile = str(args.cuda_peakfile),
                                                     twin_recon = bool(args.twin_recon), plot_flag = bool(args.plot_flag), verbose=int(args.verbose))
            print("... all done")
    except Exception as e:
        print("Failed: {}".format(e))
