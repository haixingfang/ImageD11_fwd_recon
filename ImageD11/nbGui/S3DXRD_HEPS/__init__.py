"""
Jupyter notebook examples to process data acquired on the beamline ID07 at HEPS. It contains the following (order by running):
1) detector spatial distortion files: e2dx, e2dy and Eiger_16M_HEPS_spatial_zero.h5, which actually has no spatial (no need to do anything on these files)
2) convert_and_split_large_h5file_fast.ipynb, split the huge h5 file to master + scan per rotation h5 files
3) 0_segment_and_label.ipynb, import data and make dataset class, then segment and label peaks
4) sino_check_heps.ipynb, quick plotting sinograms and sample shape reconstruction
5) fit_y0.ipynb, fit y0, i.e. the rotation axis offset with respect to the middle center of the 2D slice
6) tomo approach: tomo_1_index_heps.ipynb and tomo_2_map_heps.ipynb
7) cuda_fwd_recon approach:
8) strain refinement:
9) visualization:
For example notebooks to realize other capabilities e.g. staking 2D slices and run papermill, see ImageD11.nbGUI.S3DXRD
"""
__version__ = "1.0.0"
__author__ = 'Haixing Fang',
__author_email__ = 'haixingfang868@gmail.com'