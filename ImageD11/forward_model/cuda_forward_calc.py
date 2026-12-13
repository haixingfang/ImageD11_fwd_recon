# cuda_forward_calc.py
# forward compute peaks and generate cf type peak dictionary so it can build sinograme and reconstruct grains from the sinograms
# also contains a list of functions for cuda_forward_comp.py and cuda_forward_recon.py
# essetial required inputs:
#         ImageD11 dataset object
#         sparse files
#         phase_str
#         grainmap_file
#         ds_max
#         y0
# since November 2025
# Haixing Fang, haixing.fang@esrf.fr

try:
    import pycuda.autoinit
    import pycuda.driver as cuda
    from pycuda.compiler import SourceModule
except Exception as e:
    print("no CUDA-capable device")
    print(e)
import atexit
import numpy as np
import matplotlib.pyplot as plt
import os, sys
import argparse
import logging
import time

import ImageD11.sinograms.dataset
import ImageD11.parameters
import ImageD11.cImageD11
import ImageD11.sinograms

from ImageD11.forward_model import pars_conversion
from ImageD11.forward_model import forward_model
from ImageD11.forward_model import io
from ImageD11.forward_model import grainmaps
from ImageD11.forward_model import forward_projector

logging.basicConfig(
    level=logging.INFO,
    stream=sys.stdout,
    force=True
)

# CUDA kernel code to compute forward expected peaks on the detector
# It requires:
#            - a grain map containing UBI or UB for each voxel
#            - geometry parameters
#            - ds dataset class
#            - phase_str
#            - y0 in [um], which is not recorded with ds yet; it should be saved within ds in the future
# Example to run in command line
# si_gpu_short
# module load jupyter-slurm/2025.04.4
# python cuda_forward_calc -d processing_directory_containing_ds -p phase_str -y0 0
## write the fwd_peaks to "fpks_cuda.h5"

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


/* The computational routine */
__device__ void ForwardCalc(float const *label_id, float const *pos, float const *U, float const *S, float const *B,
                          float const *hkl, float const *hkls_sf, float const *rot_angles, float const *RotDet, int const nr_hkl,
                          int const nr_rot, float const y0, float const Lsam2det,
                          float const dety00, float const detz00, float const dety0, float const detz0,
                          float const Klen, float const pixelysize, float const pixelzsize,
                          int const detysize, int const detzsize, float const BeamStopY0,
                          float const BeamStopY1, float const BeamStopZ0, float const BeamStopZ1,
                          int const flip_lr_flag, int const flip_ud_flag, float const int_factor, float const Rmax,
                          float *Out)
{
    // temp parameters during computation
    float omega, Glen;
    float Omega_sol[2];
    float pos1_temp;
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
    
    float polarization = 0.95f;
    float dty, eta_rad, eta, rho_rad, Lorentz, Polarization, sum_intensity;
    float denom1, denom2, g_norm, cos_eta;

    // to calculate transmission
    float trans_factor;
    float rou = 2.7;          // Al density [g/cm^3]
    float mass_abs = 0.56685; // mass absorption for Al at 43 keV [cm^2/g]
    float pos_lab[3];
    
    int count = 0;

    // initialize
    for (int k = 0; k < nr_hkl*2*25; k++){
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
                // pos1_temp = pos[1] + dty;                            // pos is updated to be the sample position where the voxel is translated to be in the beam system
                
                // SamposW is laboratory position
                tmp[0]=S[0]*pos[0] + S[1]* pos[1] + S[2]* pos[2];
                tmp[1]=S[3]*pos[0] + S[4]* pos[1] + S[5]* pos[2];
                tmp[2]=S[6]*pos[0] + S[7]* pos[1] + S[8]* pos[2];
                SamposW[0]=Omega[0]*tmp[0] + Omega[1]* tmp[1] + Omega[2]* tmp[2];
                SamposW[1]=Omega[3]*tmp[0] + Omega[4]* tmp[1] + Omega[5]* tmp[2];
                SamposW[2]=Omega[6]*tmp[0] + Omega[7]* tmp[1] + Omega[8]* tmp[2];
                SamposW[1]+=(dty - y0);
                pos1_temp = SamposW[1];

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
                //printf("pixel_det = [%d %d]", pixel_det[0], pixel_det[1]);
                // hit onto the detector
                if (rot>rot_angles[0]-rot_step/2 && rot<rot_angles[nr_rot-1]+rot_step/2 &&
                    pixel_det[0]>=1 && pixel_det[0]<=detysize && pixel_det[1]>=1 && pixel_det[1]<=detzsize &&
                    !(pixel_det[0]>=BeamStopY0 && pixel_det[0]<=BeamStopY1 && 
                        pixel_det[1]>=BeamStopZ0 && pixel_det[1]<=BeamStopZ1)){

                    // Calculate eta_rad with safety check
                    g_norm = sqrt(Gt[1]*Gt[1] + Gt[2]*Gt[2]);
                    if (g_norm < 1e-10f) continue;
                    cos_eta = Gt[2] / g_norm;
                    // Clamp to valid range for acos
                    if (cos_eta > 1.0f) cos_eta = 1.0f;
                    if (cos_eta < -1.0f) cos_eta = -1.0f;
                    
                    eta_rad = acos(cos_eta);
                    if (Gt[1] > 0) {
                        eta_rad = 2 * PI - eta_rad;
                    }
                    if (eta_rad > PI) {
                        eta_rad -= 2*PI; // bring the eta_rad range from [0, 2*PI] to the range of [-PI, PI]
                    }
                    eta = eta_rad*180/PI;              // [deg]
                    rho_rad = eta_rad + PI / 2.0f;
                    Lorentz = 1 / sin(2*theta);
                    Polarization = (1 + cos(2*theta)*cos(2*theta) - polarization * cos(2 * rho_rad) * sin(2*theta)*sin(2*theta)) / 2;

                    pos_lab[0] = pos[0];
                    pos_lab[1] = pos1_temp;
                    pos_lab[2] = pos[2];
                    beam_attenuation(pos_lab, Lsam2det, dety22, detz22, Rmax, rou, mass_abs, &trans_factor);
                    
                    // structure factor is an input parameter, either estimated from experimental peak intensities or theoritically computed in advance
                    sum_intensity = Lorentz * Polarization * trans_factor * hkls_sf[j] * int_factor; // [a.u.]

                    if (count < nr_hkl*2) {
                        int output_index = count * 25;
                        Out[output_index+0] = label_id[0];         // label ID
                        Out[output_index+1] = label_id[1];         // z indice
                        Out[output_index+2] = label_id[2];         // y indice
                        Out[output_index+3] = label_id[3];         // x indice
                        Out[output_index+4] = label_id[4];         // weight, as 1
                        Out[output_index+5] = pos[0]*1000;         // [um]
                        Out[output_index+6] = pos[1]*1000;         // [um]
                        Out[output_index+7] = pos[2]*1000;         // [um]
                        Out[output_index+8] = dty*1000;            // [um]
                        Out[output_index+9] = rot;                 // [deg]
                        Out[output_index+10] = 2*theta*180.0f/PI;   // [deg]
                        Out[output_index+11] = eta;                 // [deg]
                        Out[output_index+12] = hkl[0+j*3];
                        Out[output_index+13] = hkl[1+j*3];
                        Out[output_index+14] = hkl[2+j*3];
                        Out[output_index+15] = Gw[0];
                        Out[output_index+16] = Gw[1];
                        Out[output_index+17] = Gw[2];
                        Out[output_index+18] = dety;               // fc [pixel]
                        Out[output_index+19] = detz;               // sc [pixel]
                        Out[output_index+20] = Lorentz;
                        Out[output_index+21] = Polarization;
                        Out[output_index+22] = trans_factor;
                        Out[output_index+23] = sum_intensity;
                        Out[output_index+24] = Glen;               // 1/d_hkl because B does not contain 2*pi, so no need to divided by 2*pi here [angstrom^-1]
                        count++;
                    }
                }
            }
        }
    }
}

/*
* Device code
*/
 __global__ void forward_calc_kernel(
                   float const * __restrict__ labels,             // label, zyx, weight
                   float const * __restrict__ pos_list,           // centroid position of each cell [um]
                   float const * __restrict__ Us,                 // list of U matrices
                   float const * __restrict__ S,
                   float const * __restrict__ Bs,                 // list of B matrices
                   float const * __restrict__ hkl,
                   float const * __restrict__ hkls_sf,            // structure factor for each hkl reflection
                   float const * __restrict__ rot_angles,
                   float const * __restrict__ RotDet,
                   float const * __restrict__ param,             // 21 parameters
                   float* __restrict__ Output,                   // Output for each position [nr_pos * nr_hkl * 2 * 16]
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

        // temp parameters during computation
        float label_id[5];
        float pos[3];
        float U[9], B[9];
        int const idx = blockDim.x * blockIdx.x + threadIdx.x;
        if (idx < nr_pos){
            // label ID, indicides, weight and cell centroid position from the list
            label_id[0] = labels[idx*5+0];
            label_id[1] = labels[idx*5+1];
            label_id[2] = labels[idx*5+2];
            label_id[3] = labels[idx*5+3];
            label_id[4] = labels[idx*5+4];
            
            pos[0] = pos_list[idx*3+0];
            pos[1] = pos_list[idx*3+1];
            pos[2] = pos_list[idx*3+2];

            // U and B matrix
            for(int i=0; i<9; i++) {
                U[i] = Us[idx*9+i];
                B[i] = Bs[idx*9+i];
            }

            // Calculate output offset for this position
            const int output_offset = idx * nr_hkl * 2 * 25;
            float* position_output = &Output[output_offset];

            // Call ForwardCalc with pre-allocated output section
            ForwardCalc(label_id, pos, U, S, B, hkl, hkls_sf, rot_angles, RotDet, nr_hkl, nr_rot, y0, Lsam2det,
                        dety00, detz00, dety0, detz0, Klen, pixelysize, pixelzsize, detysize, detzsize,
                        BeamStopY0, BeamStopY1, BeamStopZ0, BeamStopZ1, flip_lr_flag, flip_ud_flag, int_factor, Rmax, position_output);           
        } // end loop for all the UB associated with all the positions
}
"""

# Compile once for the CUDA code at module import
try:
    mod = SourceModule(cuda_code)
    forward_calc_kernel = mod.get_function("forward_calc_kernel")
except Exception as e:
    print("CUDA compilation error: {}".format(e))
    forward_calc_kernel = None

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

class ForwardCalculator:
    def __init__(self):

        """Initialize the CUDA kernel once"""
        try:
            self.mod = SourceModule(cuda_code)
            self.kernel = self.mod.get_function("forward_calc_kernel")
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
    
    def run(self, labels, pos, Us, S, Bs, hkl, hkls_sf, rot_angles, RotDet, param):
        """
        Python wrapper for the CUDA forward calculation kernel

        Parameters:
        -----------
        All inputs should be numpy arrays with appropriate data types:
        - labels: float32 array of shape (nr_pos*5,)
        - pos: float32 array of shape (nr_pos*3,)
        - Us: float32 array of shape (nr_pos * 9,)
        - S: float32 arrays of shape (9,), wedge angle can be included here,
            e.g. S = ( cos(wedge) ,  0  ,  sin(wedge) )
                     (         0  ,  1  ,          0  )
                     (-sin(wedge) ,  0  ,  cos(wedge) ) as in ImageD11.transform.compute_grain_origins    
        - Bs: float32 array of shape (nr_pos * 9,)
        - hkl: float32 array of shape (nr_hkl * 3,)
        - hkls_sf: float32 array of shape (nr_hkl,)
        - rot_angles: float32 array
        - RotDet: float32 array of shape (9,)
        - param: float32 array of 21 parameters

        Returns:
        --------
        fwd_peaks: float32 array N*25, compatible with ImageD11.forward_model.forward_projector
        """
        if self.kernel is None:
            raise RuntimeError("CUDA kernel failed to compile")

        # Convert inputs and verify shapes
        labels = np.ascontiguousarray(labels.astype(np.float32).flatten())
        pos = np.ascontiguousarray(pos.astype(np.float32).flatten())
        Us = np.ascontiguousarray(Us.astype(np.float32).flatten())
        S = np.ascontiguousarray(S.astype(np.float32).flatten())
        Bs = np.ascontiguousarray(Bs.astype(np.float32).flatten())
        hkl = np.ascontiguousarray(hkl.astype(np.float32).flatten())
        hkls_sf = np.ascontiguousarray(hkls_sf.astype(np.float32).flatten())
        rot_angles = np.ascontiguousarray(rot_angles.astype(np.float32))
        RotDet = np.ascontiguousarray(RotDet.astype(np.float32).flatten())
        param = np.ascontiguousarray(param.astype(np.float32))

        nr_pos = len(pos) // 3
        nr_hkl = int(param[2])
        print('Number of positions: {}; number of hkl: {}'.format(nr_pos, nr_hkl))

        # Verify array sizes
        if len(labels) != nr_pos * 5:
            raise ValueError("labels size mismatch: expected {}, got {}".format(nr_pos*5, len(labels)))
        if len(pos) != nr_pos * 3:
            raise ValueError("pos size mismatch: expected {}, got {}".format(nr_pos*3, len(pos)))
        if len(Us) != nr_pos * 9:
            raise ValueError("Us size mismatch: expected {}, got {}".format(nr_pos*9, len(Us)))
        if len(Bs) != nr_pos * 9:
            raise ValueError("Bs size mismatch: expected {}, got {}".format(nr_pos*9, len(Bs)))
        if len(hkl) != nr_hkl * 3:
            raise ValueError("hkl size mismatch: expected {}, got {}".format(nr_hkl*3, len(hkl)))
        if len(hkls_sf) != nr_hkl:
            raise ValueError("hkls_sf size mismatch: expected {}, got {}".format(nr_hkl, len(hkls_sf)))
        if len(param) != 21:
            raise ValueError("param size mismatch: expected {}, got {}".format(21, len(param)))
        
        # Output array: nr_pos * max_records_per_pos * 25
        output = np.zeros((nr_pos * nr_hkl * 2 * 25), dtype=np.float32)
    
        # Allocate device memory
        d_labels = cuda.mem_alloc(labels.nbytes)
        d_pos = cuda.mem_alloc(pos.nbytes)
        d_Us = cuda.mem_alloc(Us.nbytes)
        d_S = cuda.mem_alloc(S.nbytes)
        d_Bs = cuda.mem_alloc(Bs.nbytes)
        d_hkl = cuda.mem_alloc(hkl.nbytes)
        d_hkls_sf = cuda.mem_alloc(hkls_sf.nbytes)
        d_rot_angles = cuda.mem_alloc(rot_angles.nbytes)
        d_RotDet = cuda.mem_alloc(RotDet.nbytes)
        d_param = cuda.mem_alloc(param.nbytes)
        d_output = cuda.mem_alloc(output.nbytes)

        # Track allocated memory for cleanup
        self.allocated_memory.extend([d_labels, d_pos, d_Us, d_S, d_Bs, d_hkl, d_hkls_sf, d_rot_angles, d_RotDet, d_param, d_output])
        
        # Copy input data to device
        cuda.memcpy_htod(d_labels, labels)
        cuda.memcpy_htod(d_pos, pos)
        cuda.memcpy_htod(d_Us, Us)
        cuda.memcpy_htod(d_S, S)
        cuda.memcpy_htod(d_Bs, Bs)
        cuda.memcpy_htod(d_hkl, hkl)
        cuda.memcpy_htod(d_hkls_sf, hkls_sf)
        cuda.memcpy_htod(d_rot_angles, rot_angles)
        cuda.memcpy_htod(d_RotDet, RotDet)
        cuda.memcpy_htod(d_param, param)
    
        # Configure kernel launch
        # threads_per_block = 512
        # threads_per_block = min(512, nr_pos)
        threads_per_block = min(256, nr_pos)
        blocks_per_grid = (nr_pos + threads_per_block - 1) // threads_per_block
    
        # Launch kernel
        self.kernel(
            d_labels, d_pos, d_Us, d_S, d_Bs, d_hkl, d_hkls_sf,
            d_rot_angles, d_RotDet, d_param,
            d_output, np.int32(nr_pos),
            block=(threads_per_block, 1, 1),
            grid=(blocks_per_grid, 1)
        )
    
        # Copy result back to host
        cuda.memcpy_dtoh(output, d_output)

        # Reshape output to (nr_pos * max_records_per_pos, 25)
        output_reshaped = output.reshape(-1, 25)
        print('Output with a shape of {}'.format(output_reshaped.shape))

        # Calculate total non-zero records and create final output with only valid records
        final_output = output_reshaped[output_reshaped[:,23]>0, :] # intensity must be > 0
        print('Effective output with a shape of {}'.format(final_output.shape))

        # clean up
        del output, output_reshaped
        return final_output


def get_crystal_system_from_spacegroup(spacegroup):
    """
    get the name of crystal system from space group number
    Args:
        spacegroup (int): space group number
    Returns:
        crystal_system (str): crystal system name
    """
    if (spacegroup>=1) and (spacegroup<=2):
        crystal_system = 'triclinic'
    elif (spacegroup>=3) and (spacegroup<=15):
        crystal_system = 'monoclinic'
    elif (spacegroup>=16) and (spacegroup<=74):
        crystal_system = 'orthorhombic'
    elif (spacegroup>=75) and (spacegroup<=142):
        crystal_system = 'tetragonal'
    elif (spacegroup>=143) and (spacegroup<=167):
        crystal_system = 'trigonal'
    elif (spacegroup>=168) and (spacegroup<=194):
        crystal_system = 'hexagonal'
    elif (spacegroup>=195) and (spacegroup<=230):
        crystal_system = 'cubic'
    else:
        print('{} is not in between 1 and 230!'.format(spacegroup))
        crystal_system = None
    return crystal_system


def get_grainmap_file_from_ds(ds, phase_str, combined_map=False):
    """
    get grainmap_file from ds object
    Args:
        ds (class): ds = ImageD11.sinograms.dataset.load(dset_file)
    Returns:
        grainmap_file (str): grain map file name
    """
    if combined_map:
        combined_h5 = os.path.join(ds.analysispath, ds.sample + '_' + ds.dset + '_refined_tmap_combined.h5')
        if os.path.exists(combined_h5):
            combined_h5_exist = True
            grainmap_file = combined_h5
        else:
            combined_h5_exist = False
            grainmap_file = None
            error_msg = ('{} does not exist; Exit ...'.format(combined_h5))
            # raise FileNotFoundError(error_msg)
            raise ValueError(error_msg)
            
    else:
        tmap_h5 = os.path.join(ds.analysispath, ds.sample + '_' + ds.dset + '_refined_tmap_' + phase_str + '.h5')
        if os.path.exists(tmap_h5):
            tmap_h5_exist = True
            grainmap_file = tmap_h5
        else:
            tmap_h5_exist = False
            grainmap_file = None
            error_msg = ('{} does not exist; Exit ...'.format(tmap_h5))
            # raise FileNotFoundError(error_msg)
            raise ValueError(error_msg)
    return grainmap_file


def get_voxel_list_from_DS(DS, is_um_by_default=True, grain_ids=None):
    """
    get pos, U, B, Rmax list from DS grain map
    Args:
        DS (dict): grain map dictionary, normally obtained by grainmaps.grainmap(filename), containing U, B, UBI, eps_sample etc.
        is_um_by_default (bool): flag of default voxel size unit
        grain_ids (array-like or None): keep only voxels whose labels are in this list; None keeps every valid voxel
    Returns:
        label_list (numpy array): N*5 array of label, ind_zyx and weight [mm]
        pos_list (numpy array): N*3 array of sample position in sample coordinate system, follows xyz [mm]
        U_list (numpy array): N*9 array of U matrices
        B_list (numpy array): N*9 array of B matrices
        Rmax (numpy scalar value): diagonal radius of the sample [mm]
        mask (numpy boolen array): True for valid voxel, False for non-valid voxel
    """
    assert 'U' in DS.keys(), "DS keys must contain U"
    assert 'B' in DS.keys(), "DS keys must contain B"
    assert 'labels' in DS.keys(), "DS keys must contain labels"
    assert 'voxel_size' in DS.keys(), "DS keys must contain voxel_size"
    assert len(DS['U'].shape)==5, "DS shape must follow z, y, x etc."
    dim = np.asarray(DS['U'].shape[:3])
    mask = (DS['labels'] > -1) & (~np.isnan(DS['U'][:, :, :, 0, 0])) & (~np.isnan(DS['B'][:, :, :, 0, 0]))
    if grain_ids is not None:
        grain_ids = np.asarray(grain_ids).ravel()
        if not grain_ids.size or grain_ids.dtype.kind not in 'iu' or np.any(grain_ids < 0):
            raise ValueError('grain_ids must contain nonnegative integer labels.')
        # Attenuation uses the full sample radius even when projecting one grain.
        sample_y = np.flatnonzero(mask.any(axis=(0, 2)))
        sample_x = np.flatnonzero(mask.any(axis=(0, 1)))
        mask &= np.isin(DS['labels'], grain_ids)
        missing = np.setdiff1d(grain_ids, DS['labels'][mask])
        if missing.size:
            raise ValueError('No valid voxels for grain IDs {}.'.format(missing.tolist()))
    mask_ind = np.argwhere(mask==True)
    print('Found {} valid voxels from grain map with a shape of {}'.format(mask_ind.shape[0], dim))
    if is_um_by_default:
        pos = (mask_ind - dim/2. + 0.5)*DS['voxel_size']/1000 # follows zyx
    else:
        pos = (mask_ind - dim/2. + 0.5)*DS['voxel_size']      # follows zyx
        if np.any(np.asarray(DS['voxel_size']) < 0.02):
            print('OK: voxel size should be in unit of mm, which is consistent with is_um_by_default as False !')
        else:
            print('Warning: voxel size seems to be in unit of um; but I got is_um_by_default as False, you might want to double check !')
    pos_list = pos[:, ::-1]                         # follows xyz [mm]   
    if grain_ids is None:
        Rmax = np.sqrt(np.ptp(pos_list[:, 0])**2 + np.ptp(pos_list[:, 1])**2)/2
    else:
        bounds = np.array([[0, sample_y[0], sample_x[0]], [0, sample_y[-1], sample_x[-1]]])
        sample_pos = (bounds - dim/2. + 0.5)*DS['voxel_size']
        if is_um_by_default:
            sample_pos = sample_pos/1000.
        Rmax = np.sqrt(np.ptp(sample_pos[:, 2])**2 + np.ptp(sample_pos[:, 1])**2)/2
    U_list = DS['U'][mask_ind[:, 0], mask_ind[:, 1], mask_ind[:, 2], :, :]
    B_list = DS['B'][mask_ind[:, 0], mask_ind[:, 1], mask_ind[:, 2], :, :]
    # Reshape to (n_voxels, 9)
    U_list = U_list.reshape(-1, 9)
    B_list = B_list.reshape(-1, 9)

    # get an array with labelID, zyx indices and weight (consider as 1 for now)
    labels = DS['labels'][mask_ind[:, 0], mask_ind[:, 1], mask_ind[:, 2]]
    weights = np.ones(mask_ind.shape[0])
    # Stack along columns: labelID, z, y, x, weight
    label_list = np.column_stack([labels, mask_ind, weights])
    
    return label_list, pos_list, U_list, B_list, Rmax, mask


def get_voxel_list_from_sample_mask(sample_mask = None, sample_mask_file = None, verbose = 1):
    """
    get voxel list indices from sample mask
    Args:
        sample_mask (numpy array): with a shape of 1*M*N, representing z, y, x dimensions
        sample_mask_file (str): full path name of the sample mask, normally it is os.path.join(ds.analysispath, "sample_mask.edf")
        verbose (int): 0, 1 or 2, verbose level
    Returns:
        voxel_list (numpy array): list of effective voxel indices, N*5 array [x y z completeness int_hit]
        dims (tuple): 1*3 tuple with dimensions of x, y and z
    """
    if sample_mask is None:
        import fabio
        if sample_mask_file is None:
            sample_mask_file = 'sample_mask.edf' # assume this is the mask filename
        try:
            sample_mask = fabio.open(sample_mask_file).data
            sample_mask = np.rot90(sample_mask) # needs 90 deg rotation to match reconstructed map
        except Exception as e:
            logging.error('Not able to find the sample mask file: {}'.format(sample_mask_file))
    if len(sample_mask.shape)==2:
        # add an empty Z dimension
        sample_mask = sample_mask[np.newaxis, :, :]
    sample_mask = sample_mask.astype(dtype=bool)
    mask_ind = np.argwhere(sample_mask==True)       # follows zyx
    mask_ind = mask_ind[:, ::-1]                    # follows xyz
    dims = (sample_mask.shape[2], sample_mask.shape[1], sample_mask.shape[0])

    voxel_list = np.zeros((mask_ind.shape[0], 5), dtype='float')
    voxel_list[:,0:3] = mask_ind
    if verbose >= 1:
        print("Got {} effective voxels from {} shaped mask".format(voxel_list.shape[0], dims))

    return voxel_list, dims


def get_regional_voxel_mask(sample_mask, seed_index, half_size):
    """
    Create a seed-centred regional voxel mask.
    Args:
        sample_mask:
            Two- or three-dimensional global sample mask.
        seed_index:
            Seed position in array-index order. Use ``(y, x)`` for a 2D mask
            and ``(z, y, x)`` for a 3D mask.
        half_size:
            Bounding-box half size. It can be one integer or one value per
            mask dimension.
    Returns:
        regional_mask:
            Boolean mask containing valid sample voxels inside the bounding
            box.
    """
    sample_mask = np.asarray(sample_mask, dtype=bool)
    if len(seed_index) != sample_mask.ndim:
        raise ValueError('seed_index must match the dimensions of sample_mask.')
    if np.isscalar(half_size):
        half_size = [int(half_size)]*sample_mask.ndim
    else:
        half_size = [int(value) for value in half_size]
    if len(half_size) != sample_mask.ndim:
        raise ValueError('half_size must contain one value per mask dimension.')

    regional_mask = np.zeros(sample_mask.shape, dtype=bool)
    region_slices = []
    for axis in range(sample_mask.ndim):
        index_min = max(0, int(seed_index[axis]) - half_size[axis])
        index_max = min(sample_mask.shape[axis], int(seed_index[axis]) + half_size[axis] + 1)
        region_slices.append(slice(index_min, index_max))
    region_slices = tuple(region_slices)
    regional_mask[region_slices] = sample_mask[region_slices]

    return regional_mask


def find_diff_array(A, B, decimals = 6):
    """
    Find the set difference between two arrays of matrices
    Handles tiny different by using decimals
    example:
        A: shape (N, 3, 3)
        B: shape (M, 3, 3) (subset of A)
    Output: elements in A but not in B → shape (N-M, 3, 3)
    """
    # round to reduce precision issues
    A_round = np.round(A.reshape(A.shape[0], -1), decimals)
    B_round = np.round(B.reshape(B.shape[0], -1), decimals)
    
    dtype = np.dtype((np.void, A_round.dtype.itemsize * A_round.shape[1]))
    
    A_view = np.ascontiguousarray(A_round).view(dtype)
    B_view = np.ascontiguousarray(B_round).view(dtype)

    mask = ~np.isin(A_view, B_view).ravel()
    A_diff = A[mask]
    return A_diff


def ds_fwd_peaks2projs_for_one_dty(fwd_peaks, ds, scan_no, image_size=(2162, 2068), detector='eiger', int_factors=(0.1065, 0.7807, 0.1065), sum_flag=True):
    """
    Make projections for one specified dty position that is supplied by 'scan_no' parameter
    Args:
        fwd_peaks (numpy array): fwd_peaks N*25, compatible with ImageD11.forward_model.io.write_fwd_peaks and ImageD11.forward_model.io.read_fwd_peaks
                          0-4 grainID, voxel_zyx, weight
                          5-7 pos_xyz (um)
                          8-14 dty rot 2-theta-deg eta-deg hkl
                          15-19 g_xyz, dety(pixel), detz(pixel)
                          20-24 lorentz, polarization, transmission, sum_intensity, ds
        ds (class):          dataset class
        scan_no (int):    scan no to select dty position, starts with 1
        image_size (tuple): image size corresponding to detector size, height * width
        detector (str):   detector name, eiger or frelon3
        int_factors (tuple): factors to distribute fraction of intensities in omega-, omega and omega+ projections
        sum_flag (bool):   flag to sum up projections along omega rotation
    Returns:
        projs (numpy array): 3D projections, [omega_angle height width]
        projs_sum (numpy array): summed projection in 2D if sum_flag is True, otherwise it is None
    """
    dty = np.mean(ds.dty[scan_no-1])
    print("Got dty position = {} um".format(dty))
    fwd_peaks_dty = fwd_peaks[np.abs(fwd_peaks[:,8]-dty) <= ds.ystep/2, :]
    print(fwd_peaks.shape, fwd_peaks_dty.shape)

    t0 = time.perf_counter()
    projs, projs_sum = forward_projector.make_projections_with_psf(
        fwd_peaks_dty,
        omega_angles = ds.omega[0],
        image_size=image_size,
        detector=detector,
        int_factors=int_factors,
        sum_flag = sum_flag
    )
    t1 = time.perf_counter()
    print('It takes {:.4f} seconds'.format(t1 - t0))
    return projs, projs_sum


def build_sinogram(cf_for_sino, ds, columns=('omega',)):
    """
    Computes sinogram for this grain using all peaks in cf_for_sino
    
    columns = list of columns to produce sinograms of intensity*value
            for example: "ds", "eta", "omega", etc
    Adapted from ImageD11.sinograms.sinogram.GrainSinogram
    Args:
        cf_for_sino (class): column file of ImageD11
        ds (class):          dataset class
        columns (tuple of str): column names
    Returns:
        SinoGram (dic): sinogram for the input cf_for_sino peaks, containing keys 'proj_scale', 'sino', 'sinoangles', 'ssino', 'proj_scale', 'angle_wt_sinos', 'hits', 'hkle'
    Example to use:
        SinoGram = build_sinogram(cf_fwd_sub, ds, columns=('omega',))
        ## plot the sinogram
        fig, a = plt.subplots(1,1,figsize=(8,6), constrained_layout=True)
        a.pcolormesh(SinoGram['sinoangles'], ds.ybincens, SinoGram['ssino'])
        a.set(xlabel=r'Projection angle (deg)', ylabel='dty', title='Grain sinogram')
    """
    for a in columns:
        assert a in cf_for_sino.titles
    assert 'omega' in columns
    
    NY = len(ds.ybincens)  # number of y translations
    iy = np.round(
        (cf_for_sino.dty - ds.ybincens[0]) / (ds.ybincens[1] - ds.ybincens[0])).astype(int)  # flt column for y translation index
    
    # hkl = np.round(np.dot(self.grain.ubi, (self.cf_for_sino.gx, self.cf_for_sino.gy, self.cf_for_sino.gz))).astype(
        # int)
    hkl = np.column_stack([cf_for_sino.h, cf_for_sino.k, cf_for_sino.l]).astype('int').T
    etasigns = np.sign(cf_for_sino.eta)
    
    # The problem is to assign each spot to a place in the sinogram
    hklmin = hkl.min(axis=1)  # Get minimum integer hkl (e.g -10, -9, -10)
    dh = hkl - hklmin[:, np.newaxis]  # subtract minimum hkl from all integer hkls
    de = (etasigns.astype(int) + 1) // 2  # something signs related
    #   4D array of h,k,l,+/-
    # pkmsk is whether a peak has been observed with this HKL or not
    pkmsk = np.zeros(list(dh.max(axis=1) + 1) + [2, ], int)  # make zeros-array the size of (max dh +1) and add another axis of length 2
    pkmsk[dh[0], dh[1], dh[2], de] = 1  # we found these HKLs for this grain
    #   sinogram row to hit
    pkrow = np.cumsum(pkmsk.ravel()).reshape(pkmsk.shape) - 1  #
    # counting where we hit an HKL position with a found peak
    # e.g (-10, -9, -10) didn't get hit, but the next one did, so increment
    #
    # found peak indexes into the pkmsk array
    pkhkle = np.arange( np.prod( pkmsk.shape ), dtype=int )[ pkmsk.flat == 1 ]
    # hkl indices (transpose for 3,N versus N,3)
    pkindices = np.array( np.unravel_index(pkhkle, pkmsk.shape) )
    pkindices[:3] += hklmin[:,np.newaxis]
    npks = pkmsk.sum()
    destRow = pkrow[dh[0], dh[1], dh[2], de]
    sino = np.zeros((npks, NY), 'f')
    hits = np.zeros((npks, NY), 'f')
    adr = destRow * NY + iy
    # Just accumulate
    sig = cf_for_sino.sum_intensity
    ImageD11.cImageD11.put_incr64(sino, adr, sig)
    ImageD11.cImageD11.put_incr64(hits, adr, np.ones(len(de), dtype='f'))
    # intensity weighted sums
    angs = {}
    for name in columns:
        if name == 'sum_intensity':
            continue
        angs[name] = np.zeros((npks, NY), 'f')
        ImageD11.cImageD11.put_incr64(angs[name], adr, cf_for_sino[name] * sig )
    sinoangles = angs['omega'] .sum(axis=1) / sino.sum(axis=1)
    # Normalise:
    SinoGram = {}
    SinoGram['proj_scale'] = sino.max(axis=1)
    SinoGram['sino'] = sino / SinoGram['proj_scale'][:, np.newaxis]
    # Sort (cosmetic):
    order = np.lexsort((np.arange(npks), sinoangles))
    SinoGram['sinoangles'] = sinoangles[order]
    SinoGram['ssino'] = SinoGram['sino'][order].T
    SinoGram['proj_scale'] = SinoGram['proj_scale'][order]
    if len(columns)>1:
        SinoGram['angle_wt_sinos'] = { name : angs[name][order].T
                                for name in columns
                                if name != 'sum_intensity'
                               }
        if 'sum_intensity' in columns:
            SinoGram['angle_wt_sinos']['sum_intensity'] = sino[order].T
    SinoGram['hits'] = hits
    SinoGram['hkle'] = pkindices[:, order]  # dims are [ (h,k,l,sign(eta)) , nprojections ]
    
    return SinoGram


def recon_sinogram(SinoGram, method = 'astra', plot_flag = True, **kwargs):
    """
    run reconstruction from a sinogram, which can be obtained from Computes sinogram for this grain using all peaks in cf_for_sino
    Args:
        SinoGram (dict), sinogram dictionary contains proj_scale, sino, sinoangles, ssion, hits, hkle
        method (str), method for reconstruction, supports iradon, mlem and astra
        plot_flag (bool), plot flag for the reconstructed slice
    Returns:
        rec (numpy array), 2D slice
    Example to use:
        SinoGram = build_sinogram(cf_fwd_sub, ds, columns=('omega',))
        rec = recon_sinogram(SinoGram, method = 'astra', pad=30, shift=0)
    """
    # get optional input arguments
    # padding dimension [pixel], shift of the rotation axis [pixel], number of workers [-]
    args = {"pad": kwargs.get("pad", 30), "shift": kwargs.get("shift", 0), "workers": kwargs.get("workers", 12)}
    args_iradon = {"filter_name": kwargs.get("filter_name", "hamming"),
                   "mask_central_zingers": kwargs.get("mask_central_zingers", False),
                   "apply_halfmask": kwargs.get("apply_halfmask", False)}             # for iradon
    args_mlem = {"central_mask_radius": kwargs.get("central_mask_radius", 25),
                 "mask_central_zingers": kwargs.get("mask_central_zingers", False),
                 "apply_halfmask": kwargs.get("apply_halfmask", False),
                 "niter": kwargs.get("niter", 20)}                               # for mlem
    args_astra = {"niter": kwargs.get("niter", 20),
                  "astra_method": kwargs.get("astra_method", "SIRT_CUDA")}       # for astra, allowed_methods: "BP", "SIRT", "BP_CUDA", "FBP_CUDA", "SIRT_CUDA", "SART_CUDA", "CGLS_CUDA", "EM_CUDA"
    
    if method == 'iradon':
        combined_args = args.copy()
        combined_args.update(args_iradon)
        rec = ImageD11.sinograms.roi_iradon.run_iradon(SinoGram['ssino'], SinoGram['sinoangles'], **combined_args)
    elif method == 'mlem':
        combined_args = args.copy()
        combined_args.update(args_mlem)
        rec = ImageD11.sinograms.roi_iradon.run_mlem(SinoGram['ssino'], SinoGram['sinoangles'], **combined_args)
    elif method == 'astra':
        args['workers'] = None
        try:
            combined_args = args.copy()
            combined_args.update(args_astra)
            rec = ImageD11.sinograms.sinogram.run_astra(SinoGram['ssino'], SinoGram['sinoangles'], **combined_args)
        except Exception as e:
            print("Failed with astra because {}".format(e))
            print("Try SIRT with CPU only ...it will take longer")
            args_astra['astra_method'] = 'SIRT'
            combined_args = args.copy()
            combined_args.update(args_astra)
            rec = ImageD11.sinograms.sinogram.run_astra(SinoGram['ssino'], SinoGram['sinoangles'], **combined_args)
    else:
        raise ValueError("Only support iradon, mlem and astra method")
    if plot_flag:
        plt.figure()
        plt.imshow(rec, origin="lower", aspect="equal")
        plt.show()
    return rec


def recon_from_cf_sino(cf, ds, method = 'astra', shift = 0, pad = 30, niter = 20, plot_flag = True):
    """
    run reconstruction directly from cf
    not recommended as it is better to use "rec = recon_sinogram(SinoGram, method = 'astra', plot_flag = True, **kwargs)"
    Args:
        cf (class), ImageD11 column file class
        ds (class), ImageD11 dataset class
        method (str), method for reconstruction, supports iradon, mlem and astra
        shift (float), shift of rotation axis (pixel)
        pad (int), padded dimension (pixel)
        niter (int), number of iterations for mlem or astra
        plot_flag (bool), plot flag for the reconstructed slice
    Returns:
        rec (numpy array), 2D slice
    Example to use:
        rec = recon_from_cf_sino(cf, ds, method = 'astra', shift = 0, pad = 30, niter = 20, plot_flag = True)
    """
    import fast_histogram
    bins = len(ds.obincens), len(ds.ybincens)
    rng = (
        (ds.obinedges[0], ds.obinedges[-1]),
        (ds.ybinedges[0], ds.ybinedges[-1]),
    )
    print(bins, rng)
    sino = fast_histogram.histogram2d(cf.omega.ravel(), cf.dty.ravel(), weights=np.log(cf.sum_intensity.ravel()), bins=bins, range=rng)
    print(sino.shape)
    if method == 'iradon':
        rec = ImageD11.sinograms.roi_iradon.run_iradon( sino.T, ds.obincens,
                                       pad=pad, shift=shift,
                                       workers=12,
                                       apply_halfmask=False,
                                       mask_central_zingers=False,
                                       central_mask_radius=25,
                                       filter_name='hamming',
                                      )
    elif method == 'mlem':
        rec = ImageD11.sinograms.roi_iradon.run_mlem( sino.T, ds.obincens,
                                       mask=None, pad=pad, shift=shift,
                                       workers=12,
                                       niter=niter,
                                       apply_halfmask=False,
                                       mask_central_zingers=False,
                                       central_mask_radius=25
                                      )
    elif method == 'astra':
        try:
            rec = ImageD11.sinograms.sinogram.run_astra( sino.T, ds.obincens,
                                       mask=None, pad=pad, shift=shift,
                                       niter=niter,
                                       workers=None,
                                       astra_method='SIRT_CUDA')
        except Exception as e:
            print("Failed with SIRT_CUDA due to {}".format(e))
            print("Try SIRT with CPU only ...it will take longer")
            rec = ImageD11.sinograms.sinogram.run_astra(sino.T, ds.obincens,
                           mask=None, pad=pad, shift = shift,
                           niter=niter,
                           workers=None,
                           astra_method='SIRT_CUDA')
    else:
        raise ValueError("Only support iradon, mlem and astra method")
    if plot_flag:
        plt.figure()
        plt.imshow(rec, origin="lower", aspect="equal")
        plt.show()
    return rec


def plot_pf(eta, rot, I, eta_bins=1800, rot_bins=3600, downsampling=False):
    """
    Plot peaks data in an intensity map of azimuthal angle (eta) as a function of omega angle and colored by intensity value
    Recommend to filter by ds to select a specific hkl peaks, in this case it is often considered as pole figure directly from peak data
    Args:
        eta (numpy array): azimuthal angle in degrees
        rot (numpy array): rotation angle in degrees
        I (numpy array): intensity of each peak (pixel)
        eta_bins (int): number of bins for eta, 1800 corresponds to 0.2 degrees
        rot_bins (int): number of bins for omega, 3600 corresponds to 0.05 degrees
        downsampling (bool): flag for downsampling
    Returns:
        pole figure intensity eta as a function of omega
    """
    if downsampling:
        print("Downsampling the data by a factor of 10...")
        sample_size = int(len(eta)/10)
        idx = np.random.choice(len(I), size=sample_size, replace=False)
        eta, rot, I = eta[idx], rot[idx], I[idx]

    H, xedges, yedges = np.histogram2d(rot, eta, bins=[rot_bins, eta_bins], weights=I)
    f, a = plt.subplots(figsize=(8,6))
    im = a.imshow(np.log1p(H.T), origin="lower", aspect="auto", extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]])
    plt.xlabel("$\omega$ (deg)", fontsize=18)
    plt.ylabel("$\eta$ (deg)", fontsize=18)
    a.tick_params(axis='both', labelsize=14)
    cbar = plt.colorbar(im, ax=a)
    cbar.set_label("Intensity", fontsize=18)
    cbar.ax.tick_params(labelsize=14)
    plt.tight_layout()
    plt.show()
    return H.T


def ds_fwd_calc(dset_file, phase_str, grainmap_file = None, dsmax = None, SF_normalized = None, y0 = 0, is_um_by_default = True, int_factor = 100.0, max_grid_dim = 2e9, verbose=1, grain_ids=None, write_output=True, DS=None):
    """
    compute forward calculated peaks on the detector for a given grain map using gpu
    Args:
        dset_file (str): dataset file name
        phase_str (str): phase name
        grainmap_file (str): TensorMap path. Defaults to the refined map when DS is omitted.
        dsmax (float): maximum d-start [angstrom^-1]
        SF_normalized (numpy array): normalized structure factor for each hkl family
        y0 (float): shift of center-of-rotation in microns
        is_um_by_default (bool): flag of y0 default unit
        int_factor (float): intensity pre-factor
        max_grid_dim (int): maximum grid dimension 0, e.g. Maximum grid dimensions: 2147483647, 65535, 65535 for 48 GB A40 GPU
        verbose (int): 0, 1 or 2, verbose level
        grain_ids (array-like or None): keep only these grain IDs from the grain map; None keeps all voxels
        write_output (bool): write the fpks_cuda.h5 file; False avoids overwriting an existing file
        DS (dict): In-memory map with labels (z, y, x), U and B (z, y, x, 3, 3)
            and voxel_size (scalar or z, y, x). Supply either DS or grainmap_file.
    Returns:
        output (numpy array): fwd_peaks N*25, compatible with ImageD11.forward_model.io.write_fwd_peaks and ImageD11.forward_model.io.read_fwd_peaks
                              0-4 grainID, voxel_zyx, weight
                              5-7 pos_xyz (um)
                              8-14 dty rot 2-theta-deg eta-deg hkl
                              15-19 g_xyz, dety(pixel), detz(pixel)
                              20-24 lorentz, polarization, transmission, sum_intensity, ds
        cf_fwd (columnfile): forward peaks in ImageD11 column format, or None if conversion fails
        gm (class): grain map instance. An input DS is referenced directly without copying.
    """
    if DS is not None:
        if grainmap_file is not None:
            raise ValueError('Supply either DS or grainmap_file, not both.')
        if not isinstance(DS, dict):
            raise TypeError('DS must be a grain map dictionary, e.g. gm.DS.')
        missing = [key for key in ('labels', 'U', 'B', 'voxel_size') if key not in DS]
        if missing:
            raise ValueError('Missing DS keys: {}'.format(', '.join(missing)))
        shape = np.shape(DS['labels'])
        if len(shape) != 3 or any(np.shape(DS[key]) != shape + (3, 3) for key in ('U', 'B')):
            raise ValueError('DS labels, U and B must share the same (z, y, x) grid with 3 x 3 matrices.')
        size = np.asarray(DS['voxel_size'])
        if size.shape not in ((), (1,), (3,)) or not np.isfinite(size).all() or np.any(size <= 0):
            raise ValueError('DS voxel_size must be a positive scalar or three positive (z, y, x) spacings.')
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
            from ImageD11.peakselect import select_ring_peaks_by_intensity
            from ImageD11.forward_model.cuda_forward_comp import get_SF_normalized_from_cf
            cf = ds.get_cf_2d()
            ds.update_colfile_pars(cf)
            cf_strong = select_ring_peaks_by_intensity(cf, frac=0.99, dsmax=dsmax, dstol=0.005, ucell=ucell, doplot=None)
            hkls, hkls_sf = get_SF_normalized_from_cf(cf_strong, ucell, dsmax = dsmax)
        except Exception as e:
            logging.error("Failed to compute hkls_sf: {}".format(e))
            logging.info("I am going to roughly estimate the structure factor")
            _, hkls = forward_model.get_hkls(ucell, dsmax = dsmax, verbose = verbose)
            hkls_sf = np.empty(hkls.shape[0], dtype='float')
            for i,hkl in enumerate(hkls):
                hkls_sf[i] = 1.0 / (hkl[0]**2 + hkl[1]**2 + hkl[2]**2)
            hkls_sf = hkls_sf/max(hkls_sf)*100
    else:
        ucell.makerings(dsmax+0.1)
        from ImageD11.forward_model.cuda_forward_comp import get_SF_normalized_from_cf
        hkls, hkls_sf = get_SF_normalized_from_cf([], ucell, dsmax=dsmax, SF_normalized=SF_normalized)

    if DS is not None:
        gm = grainmaps.grainmap(crystal_system=crystal_system)
        gm.DS = DS
    else:
        if grainmap_file is None:
            grainmap_file = get_grainmap_file_from_ds(ds, phase_str, combined_map=False)
        if verbose >= 1:
            logging.info("Loading grain map from {}".format(grainmap_file))
        gm = grainmaps.grainmap(filename=grainmap_file, crystal_system=crystal_system)
    label_list, pos_list, U_list, B_list, Rmax, _ = get_voxel_list_from_DS(gm.DS, is_um_by_default=is_um_by_default, grain_ids=grain_ids)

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
    rot_angles = np.sort(ds.omega[0])
    nr_rot = ds.omega[0].shape[0]
    nr_hkl = hkls.shape[0]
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
    param = [p['Energy'], nr_rot, nr_hkl, p['Lsam2det'], p['dety00'], p['detz00'], p['dety0'], p['detz0'],
             p['pixelysize'], p['pixelzsize'], p['detysize'], p['detzsize'], p['BeamStopY'][0], p['BeamStopY'][1],
             p['BeamStopZ'][0], p['BeamStopZ'][1], y0, int_factor, Rmax, flip_lr_flag, flip_ud_flag]
    param = np.asarray(param, dtype='float')
    if verbose >=2:
        logging.info('Start gpu calculation ...')

    # Process data in chunks with optional garbage collection
    chunk_size = int(0.95*max_grid_dim/(nr_hkl*2*25)) # add a factor of 0.95 for safety
    if chunk_size < 1:
        raise ValueError('max_grid_dim is too small for one voxel and {} reflections.'.format(nr_hkl))
    n_voxels = pos_list.shape[0]
    n_chunks = (n_voxels + chunk_size - 1) // chunk_size
    
    if verbose >= 1:
        logging.info('Processing {} voxels in {} chunks of size {}'.format(n_voxels, n_chunks, chunk_size))
    
    all_outputs = []
    cuda_fwd_calc = ForwardCalculator()
    for i in range(n_chunks):
        start_idx = i * chunk_size
        end_idx = min((i + 1) * chunk_size, n_voxels)
        
        if verbose >= 1:
            logging.info('Processing chunk {}/{} ({} voxels)'.format(i+1, n_chunks, end_idx - start_idx))
        
        # Extract chunk
        label_chunk = label_list[start_idx:end_idx, :]
        pos_chunk = pos_list[start_idx:end_idx, :]
        U_chunk = U_list[start_idx:end_idx, :]
        B_chunk = B_list[start_idx:end_idx, :]
        # Process chunk
        output_chunk = cuda_fwd_calc.run(label_chunk, pos_chunk, U_chunk, S, B_chunk, hkls, hkls_sf, rot_angles, RotDet, param)
        if isinstance(output_chunk, np.ndarray) and verbose >= 1:
            memory_bytes = output_chunk.nbytes
            memory_gb = memory_bytes / (1024 * 1024 * 1024)
            logging.info('output_chunk memory: {:.2f} GB'.format(memory_gb))
        all_outputs.append(output_chunk)
        # Cleanup GPU memory
        cuda_fwd_calc.__del__()
    if verbose >= 2:
        logging.info('Finished GPU calculation for all chunks...')
    if all_outputs and isinstance(all_outputs[0], np.ndarray):
        fwd_peaks = np.vstack(all_outputs) if all_outputs[0].ndim > 1 else np.concatenate(all_outputs)
        fwd_peaks[:, 5:7] = fwd_peaks[:, 5:7]/1000.0 # convert back to mm
        # convert to cf format
        try:
            cf_fwd = io.convert_fwd_peaks_to_cf(fwd_peaks)
            if verbose >= 1:
                logging.info('Successfully converted forward peaks to cf format')
                logging.info('Got {} *1e6 peaks in total'.format(cf_fwd.nrows/1e6))
        except Exception as e:
            cf_fwd = None
            if verbose >= 1:
                logging.warning('Failed to convert forward peaks to CF format: {}'.format(str(e)))
        # Write forward peaks to file
        if write_output:
            try:
                io.write_fwd_peaks(fwd_peaks, output_folder=ds.analysispath, fname_prefix='fpks_cuda', fname_with_dty = False, verbose=verbose)
            except TypeError as e:
                if "unexpected keyword argument" in str(e) and "fname_with_dty" in str(e):
                    # Specific error: wrong keyword argument name
                    if verbose >= 1:
                        logging.warning("Parameter name issue in write_fwd_peaks: {}".format(e))
                        logging.info("Trying without using fname_with_dty...")
                    io.write_fwd_peaks(fwd_peaks, output_folder=ds.analysispath, fname_prefix='fpks_cuda', verbose=verbose)
            except Exception as e:
                logging.error("Failed to write forward peaks to file: {}".format(e))
    else:
        fwd_peaks = None
        cf_fwd = None
    end = time.perf_counter()
    print("Total execution time: {:.4f} seconds".format(end - start))
    
    return fwd_peaks, cf_fwd, gm


def test_minimal():
    """
    Test with minimal data
    """
    calculator = ForwardCalculator()
    
    # Minimal test case
    nr_pos = 1
    nr_hkl = 1
    nr_rot = 100
    
    # Simple test data
    labels = np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)  # label, ind_zyx, weight
    pos = np.array([0.0, 0.0, 0.0], dtype=np.float32)  # Single position at origin
    Us = np.eye(3, dtype=np.float32).flatten()  # Identity matrix
    S = np.eye(3, dtype=np.float32).flatten()
    Bs = np.eye(3, dtype=np.float32).flatten()
    hkl = np.array([1.0, 1.0, 2.0], dtype=np.float32)  # Simple hkl
    hkls_sf = np.array([100.0], dtype=np.float32)      # simple hkls_sf
    rot_angles = np.linspace(0, 180, nr_rot, dtype=np.float32)
    RotDet = np.eye(3, dtype=np.float32).flatten()
    # Parameter array (21 elements as expected by kernel)
    # all the length unit is mm
    param = np.array([
        43.56,     # energy [keV] - param[0]
        nr_rot,    # nr_rot - param[1]  
        nr_hkl,    # nr_hkl - param[2]
        150.0,     # Lsam2det - param[3]
        0.0,       # dety00 - param[4]
        0.0,       # detz00 - param[5]
        1052.9,    # dety0 - param[6]
        1113.1,    # detz0 - param[7]
        0.075,     # pixelysize - param[8]
        0.075,     # pixelzsize - param[9]
        2068,      # detysize - param[10]
        2162,      # detzsize - param[11]
        1052.9-34, # BeamStopY0 - param[12]
        1052.9+34, # BeamStopY1 - param[13]
        1113.1-34, # BeamStopZ0 - param[14]
        1113.1+34, # BeamStopZ1 - param[15]
        0.0,       # y0 - param[16]
        1.0,       # int_factor - param[17]
        300.0,     # Rmax - param[18]
        0,         # flip_lr_flag - param[19]
        0,         # flip_ud_flag - param[20]
    ], dtype=np.float32)
    
    try:
        result = calculator.run(labels, pos, Us, S, Bs, hkl, hkls_sf, rot_angles, RotDet, param)
        print("Minimal test successful!")
        return True
    except Exception as e:
        print("Minimal test failed: {}".format(e))
        return False


if __name__ == "__main__":
    # Create an ArgumentParser object
    parser = argparse.ArgumentParser()

    # Add command-line optionss
    parser.add_argument('--directory', '-d', default=os.getcwd(), help='Processing directory containing dataset file ')
    parser.add_argument('--phase_str', '-p', default=None, help='Phase string defined in the grain map ')
    parser.add_argument('--grainmap_file', '-f', default=None, help='Grain map file name in full path ')
    parser.add_argument('--ds_max','-dm', default=None, help='Maximum ds range to consider in the calculation ')
    parser.add_argument('--SF_normalized', '-sf', default=None, help='Normalized structure factors for each hkl family ')
    parser.add_argument('--y0', '-y', default=0.0, help='y0 value ')
    parser.add_argument('--int_factor', '-if', default=100.0, help='Intensity factor for computing the intensity ')
    parser.add_argument('--max_grid_dim','-mgd', default=2e9, help='Maximum grid dimension 0 limited by the GPU card ')
    parser.add_argument('--verbose', '-v', default=1, help='Verbose level ')
    
    # Parse the command-line arguments
    args = parser.parse_args()
    if args.verbose >= 1:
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
            if args.SF_normalized is None:
                SF_normalized = args.SF_normalized
            else:
                SF_normalized = np.asarray(float(args.SF_normalized), dtype='float')
            # perform cuda calculation
            fwd_peaks, cf_fwd, gm = ds_fwd_calc(dset_file, phase_str=phase_str, grainmap_file=args.grainmap_file, dsmax = ds_max, SF_normalized = SF_normalized,
                                                                  y0=float(args.y0), int_factor=float(args.int_factor), max_grid_dim=float(args.max_grid_dim),
                                                                  verbose=int(args.verbose))
            print("... all done")
    except Exception as e:
        # Run the test
        print("Failed: {}".format(e))
        print("Instead, running a test now ...")
        test_minimal()
