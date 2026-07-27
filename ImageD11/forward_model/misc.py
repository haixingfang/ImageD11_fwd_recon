# misc.py provides miscelline tools
# April 22, 2025
import numba
import numpy as np
import scipy.ndimage as ndi
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize, LinearSegmentedColormap
import matplotlib.colors as colors

from matplotlib.colors import ListedColormap
from matplotlib.colors import to_rgb
from skimage import img_as_float  # For safe image conversion
from scipy.ndimage import gaussian_filter

import os, sys
import logging

from ImageD11.forward_model import ori_converter
econst = 12.3984

def convert_cf2xrd(cf, bin_start = 0.5, bin_step = 0.005, bin_end = None, plot_flag = True, file_name = 'tth_int.dat'):
    """
    Convert cf (peaks) data to XRD pattern and optionally save as text file.
    
    Args:
        cf: Input data with `ds` (d-spacing) and `sum_intensity` attributes.
        bin_start: minimum two-theta angle for making the histogram (default: 0.5°)
        bin_step: Bin size for 2θ histogram (default: 0.005°)
        bin_end: maximum two-theta angle for making the histogram (default: cf.tth.max())
        plot_flag: If True, plot the XRD pattern (default: True)
        filename: Output text file name (default: 'tth_int.dat')
    Returns:
        xy: Stacked array of 2θ (degrees) and intensity values.
    """
    if bin_end is None:
        bin_end = cf.tth.max()
    bins = np.arange(bin_start, bin_end + bin_step, bin_step)  # Create bins
    
    # create xy data
    data = np.vstack([cf.tth, cf.sum_intensity]).T
    data = np.sort(data, axis = 0)
    hist, bin_edges = np.histogram(data[:,0], bins=bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    
    xy = np.vstack([bin_centers, hist]).T # Shape: (N, 2)
    np.savetxt(file_name, xy, fmt='%.5f', delimiter='\t')
    print('Exported xy data with a dimension of {} to {}'.format(xy.shape, file_name))
    ## Plot the histogram
    if plot_flag:
        plt.figure(figsize=(10, 6))
        plt.bar(bin_edges[:-1], hist, width=bin_step, align='edge',
            edgecolor='black', alpha=0.7)
        plt.xlim([bin_start, bin_end + 2*bin_step])
        plt.xlabel('2-theta (deg)', fontsize=12)
        plt.ylabel('Intensity (a.u.)', fontsize=12)
        plt.title('XRD profile (2-theta step = {} deg)'.format(bin_step), fontsize=14)
        plt.grid(axis='y', alpha=0.5)
        plt.show()
    return xy



def plot_strain(eps, title_name = None, norm_values = [-2e-3, 2e-3]):
    # plot strain component for a 2D s3DXRD slice
    # Args:
    #      eps, full strain tensor N*M*3*3 array
    fig, axs = plt.subplots(3,3, sharex=True, sharey=True, layout='constrained', figsize=(10,10))
    cmap = cm.get_cmap('RdBu_r')
    print('eps value range: {} and {}'.format(np.nanmin(eps), np.nanmax(eps)))
    if title_name is not None:
        print('Plot for {}'.format(title_name))
    normalizer = Normalize(norm_values[0], norm_values[1])
    im = cm.ScalarMappable(norm=normalizer, cmap=cmap)
    
    for i in range(3):
        for j in range(3):
            axs[i,j].imshow(eps[:, :, i, j], origin="lower", cmap=cmap, norm=normalizer)
            #axs[i,j].imshow(eps[:, :, i, j], origin="lower", cmap=cmap)
            axs[i,j].set_title('eps_{}{}'.format(i+1, j+1))
    fig.supxlabel('< Lab Y axis')
    fig.supylabel('Lab X axis')
    fig.colorbar(im, ax=axs.ravel().tolist())
    plt.show()   


def plot_hydrostatic_strain(eps, slice_no=None, axis=0, title_name=None, vmin=None, vmax=None):
    """
    plot hydrostatic strain for a 3D s3DXRD slice
    hydrostatic strain = (eps_xx + eps_yy + eps_zz) / 3
    Args:
        eps, full strain tensor Z*Y*X*3*3 array
    Returns:
        eps_hydro: hyrostatic strain
    """
    eps_hydro = (eps[..., 0, 0] + eps[..., 1, 1] + eps[..., 2, 2])/3
    print('eps value range: {} and {}'.format(np.nanmin(eps_hydro), np.nanmax(eps_hydro)))

    # Default slice = middle slice
    if slice_no is None:
        slice_no = eps_hydro.shape[axis] // 2
    if axis == 0:
        eps_slice = eps_hydro[slice_no, :, :]
        xlabel = 'Lab X axis --->'
        ylabel = 'Lab Y axis --->'
    elif axis == 1:
        eps_slice = eps_hydro[:, slice_no, :]
        xlabel = 'X'
        ylabel = 'Z'
    elif axis == 2:
        eps_slice = eps_hydro[:, :, slice_no]
        xlabel = 'Y'
        ylabel = 'Z'
    else:
        raise ValueError("axis must be 0, 1, or 2")
    plt.figure(figsize=(8, 6))
    im = plt.imshow(eps_slice, origin="lower", cmap=cm.get_cmap('RdBu_r'), vmin=-1.1e-3 if vmin is None else vmin, vmax=1.1e-3 if vmax is None else vmax)
    if title_name is None:
        plt.title('Hydrostatic strain (axis={}, slice={})'.format(axis, slice_no))
    else:
        plt.title(title_name)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.colorbar(im, label='$\epsilon_{hydro}$')
    plt.show()
    return eps_hydro


def plot_deviatoric_strain(eps, slice_no=None, axis=0, norm_values = [-2e-3, 2e-3]):
    """
    plot deviatoric strain for a 3D s3DXRD slice
    deviatoric strain = eps_ij - (eps_xx + eps_yy + eps_zz) / 3
    Args:
        eps, full strain tensor Z*Y*X*3*3 array
    Returns:
        eps_dev: deviatopric strain
    """
    eps_hydro = (eps[..., 0, 0] + eps[..., 1, 1] + eps[..., 2, 2])/3
    eps_dev = eps - eps_hydro[:,:,:,None, None]
    print('eps_dev value range: {} and {}'.format(np.nanmin(eps_dev), np.nanmax(eps_dev)))
    # Default slice = middle slice
    if slice_no is None:
        slice_no = eps_dev.shape[axis] // 2
    if axis == 0:
        eps_slice = eps_dev[slice_no, :, :, :, :]
        xlabel = 'Lab X axis --->'
        ylabel = 'Lab Y axis --->'
    elif axis == 1:
        eps_slice = eps_dev[:, slice_no, :, :, :]
        xlabel = 'X'
        ylabel = 'Z'
    elif axis == 2:
        eps_slice = eps_dev[:, :, slice_no, :, :]
        xlabel = 'Y'
        ylabel = 'Z'
    else:
        raise ValueError("axis must be 0, 1, or 2")    
    print(eps_slice.shape)
    fig, axs = plt.subplots(3,3, sharex=True, sharey=True, layout='constrained', figsize=(10,8))
    cmap = cm.get_cmap('RdBu_r')        
    normalizer = Normalize(norm_values[0], norm_values[1])
    im = cm.ScalarMappable(norm=normalizer, cmap=cmap)
    for i in range(3):
        for j in range(3):
            print('eps_dev_{i}{j} value range: {} to {}'.format(np.nanmin(eps_slice[:,:,i,j]), np.nanmax(eps_slice[:,:,i,j])))
            # axs[i,j].imshow(eps_dev[:, :, i, j], origin="lower", cmap=cmap, norm=normalizer, interpolation='nearest')
            axs[i,j].imshow(eps_slice[:, :, i, j], origin="lower", cmap=cmap, norm=normalizer, interpolation='nearest')
            axs[i,j].set_title('eps_dev_{}{}'.format(i+1, j+1))
    fig.supxlabel(xlabel)
    fig.supylabel(ylabel)
    fig.colorbar(im, ax=axs.ravel().tolist(), label='$\epsilon_{dev}$')    
    plt.show()
    return eps_dev


def plot_equivalent_strain(eps, slice_no=None, axis=0, title_name=None, vmin=None, vmax=None):
    """
    plot average strain, utilizing the von Mises relationship, for a 3D s3DXRD slice
    see calc_equivalent_strain in DCT code
    average strain = eps_ij - (eps_xx + eps_yy + eps_zz) / 3
    Args:
        eps, full strain tensor N*M*3*3 array
    Returns:
        equivalent_strain
    """
    eps_xx = eps[...,0,0]
    eps_yy = eps[...,1,1]
    eps_zz = eps[...,2,2]
    eps_xy = eps[...,0,1]
    eps_xz = eps[...,0,2]
    eps_xy = eps[...,0,1]
    eps_yz = eps[...,1,2]
    eps_zx = eps[...,2,1]
    diff1 = eps_xx - eps_yy
    diff2 = eps_yy - eps_zz
    diff3 = eps_xx - eps_zz
    shear = eps_yz**2 + eps_zx**2 + eps_xy**2
    equivalent_strain = (1/3) * np.sqrt(2*(diff1**2 + diff2**2 + diff3**2) + (3/2)*shear)
    print('eps value range: {} and {}'.format(np.nanmin(equivalent_strain), np.nanmax(equivalent_strain)))

    # Default slice = middle slice
    if slice_no is None:
        slice_no = equivalent_strain.shape[axis] // 2
    if axis == 0:
        eps_slice = equivalent_strain[slice_no, :, :]
        xlabel = 'Lab X axis --->'
        ylabel = 'Lab Y axis --->'
    elif axis == 1:
        eps_slice = equivalent_strain[:, slice_no, :]
        xlabel = 'X'
        ylabel = 'Z'
    elif axis == 2:
        eps_slice = equivalent_strain[:, :, slice_no]
        xlabel = 'Y'
        ylabel = 'Z'
    else:
        raise ValueError("axis must be 0, 1, or 2")   
    
    plt.figure(figsize=(8, 6))
    im = plt.imshow(eps_slice, origin="lower", cmap=cm.get_cmap('RdBu_r'), vmin=4e-5 if vmin is None else vmin, vmax=2e-3 if vmax is None else vmax)
    if title_name is None:
        plt.title('Equivalent strain (axis={}, slice={})'.format(axis, slice_no))
    else:
        plt.title(title_name)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.colorbar(im, label='$\epsilon_{eqv}$')
    plt.show()
    return equivalent_strain
    
    
def plot_von_mises_stress(sig, slice_no=None, axis=0, title_name=None, vmin = None, vmax = None):
    sig_xx = sig[...,0,0]
    sig_yy = sig[...,1,1]
    sig_zz = sig[...,2,2]
    sig_xy = sig[...,0,1]
    sig_xz = sig[...,0,2]
    sig_xy = sig[...,0,1]
    sig_yz = sig[...,1,2]
    sig_zx = sig[...,2,1]
    diff1 = sig_xx - sig_yy
    diff2 = sig_yy - sig_zz
    diff3 = sig_xx - sig_zz
    shear = sig_yz**2 + sig_zx**2 + sig_xy**2
    von_mises_stress = np.sqrt((1/2)*(diff1**2 + diff2**2 + diff3**2 + 6*shear)) * 1000 # [MPa]
    sig_min = np.nanmin(von_mises_stress)
    sig_max = np.nanmax(von_mises_stress)
    print('sig value range: {} and {}'.format(sig_min, sig_max))
    
    # Default slice = middle slice
    if slice_no is None:
        slice_no = von_mises_stress.shape[axis] // 2
    if axis == 0:
        sigma_slice = von_mises_stress[slice_no, :, :]
        xlabel = 'Lab X axis --->'
        ylabel = 'Lab Y axis --->'
    elif axis == 1:
        sigma_slice = von_mises_stress[:, slice_no, :]
        xlabel = 'X'
        ylabel = 'Z'
    elif axis == 2:
        sigma_slice = von_mises_stress[:, :, slice_no]
        xlabel = 'Y'
        ylabel = 'Z'
    else:
        raise ValueError("axis must be 0, 1, or 2")  
    
    plt.figure(figsize=(8, 6))
    im = plt.imshow(sigma_slice, origin="lower", cmap=cm.get_cmap('RdBu_r'), vmin=sig_min if vmin is None else vmin, vmax=sig_max if vmax is None else vmax)
    if title_name is None:
        plt.title('von Mises stress (axis={}, slice={})'.format(axis, slice_no))
    else:
        plt.title(title_name)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.colorbar(im, label='$\sigma_{vM}$ (MPa)')
    plt.show()
    return von_mises_stress


def calc_stress(grains, eps_grain, C):
    """
    Calculate stress tensor in sample coordinate system given strain tensor in crystal system and stiffness compliance matrix
    Example:
    stiffness_Fe = formStiffnessMV('cubic',c11=233.5,c12=135.5,c44=118)
    sigma_sample = calc_stress(grains, eps_grain, C=stiffness_Fe)
    """
    sigma_grain = np.zeros_like(eps_grain)
    for i, e in enumerate(eps_grain):
        # print(e)
        sigma_grain[i,:,:] = strain2stress(e, C) # [GPa]
    # stress in sample coordinate system
    sigma_sample = np.zeros_like(sigma_grain)
    for i, (g,s) in enumerate(zip(grains, sigma_grain)):
        sigma_sample[i,:,:] = grain2sample(s, g.U)*1000 # [MPa]
    return sigma_sample


def calc_stress_map(eps_crystal, U, stiffness_tensor, dzero_unitcell, phase_mask=None, eps_sample_flag=False):
    """
    calculate stress tensor from strain tensor in crystal frame
    Args:
        eps_crystal (numpy array): strain tensor in crystal frame
        U (numpy array): orientation matrix
        dzero_unitcell (numpy array): lattice parameter with no strain [a, b, c, alpha, beta, gamma]
        phase_mask (bool): mask
        eps_sample_flag (bool): whether it is needed to convert eps_sample to eps_crystal first
    Returns:
        stress_sample_map (numpy array): stress tensor map
    """
    assert eps_crystal.shape == U.shape, "eps_crystal and U must have the same shape"
    dzero_unitcell = np.asarray(dzero_unitcell, dtype='float')
    from ImageD11.sinograms.tensor_map import unitcell_to_b, strain_crystal_to_stress_crystal, tensor_crystal_to_sample, tensor_sample_to_crystal
    if eps_sample_flag:
        # needs conversion
        eps_crystal = tensor_sample_to_crystal(eps_crystal, U)
    if phase_mask is None:
        phase_mask = ~np.isnan(eps_crystal[:,:,:,0,0])
    dummy_var = np.eye(3)
    dzero_unitcell_map = np.full((phase_mask.shape[0], phase_mask.shape[1], phase_mask.shape[2], 6), np.nan, dtype='float')
    dzero_unitcell_map[phase_mask] = dzero_unitcell
    B0_map = unitcell_to_b(dzero_unitcell, dummy_var)

    stress_crystal_map = strain_crystal_to_stress_crystal(eps_crystal, stiffness_tensor, B0_map, phase_mask)
    stress_sample_map = tensor_crystal_to_sample(stress_crystal_map, U)
    return stress_sample_map

    
def calc_RSS(stress_tensor, slip_direction, slip_plane_normal, rotation_matrix=None, verbose=False):
    """
    Calculating the Resolved Shear Stress (RSS) from a full stress tensor
    resolved shear stress acting on a slip system is a function of the applied stress tensor and the orientation of the slip system. The formula is:
    t_RSS = (σ⋅n)⋅m
    σ is the Cauchy stress tensor (a 3x3 matrix).
    n is the slip plane normal vector (a unit vector).
    m is the slip direction vector (a unit vector).
    Args:
        stress_tensor: The Cauchy stress tensor, numpy.ndarray, shape (3, 3) in sample frame
        slip_direction : numpy.ndarray, shape (3,) or list of arrays
        slip_plane_normal : numpy.ndarray, shape (3,) or list of arrays
        rotation_matrix : numpy.ndarray, shape (3, 3), optional, rotate crystal frame to sample frame
    Returns:
        results: RSS value(s) for the slip system(s)
    """
    if slip_direction.ndim == 1:
        slip_directions = [slip_direction]
        slip_plane_normals = [slip_plane_normal]
    else:
        slip_directions = slip_direction
        slip_plane_normals = slip_plane_normal
    results = []
    for k, (m_cryst, n_cryst) in enumerate(zip(slip_directions, slip_plane_normals)):
        # Transform vectors to sample coordinates if rotation matrix is provided
        if rotation_matrix is not None:
            m = np.dot(rotation_matrix, m_cryst)
            n = np.dot(rotation_matrix, n_cryst)
        else:
            m = m_cryst
            n = n_cryst
        # Normalize vectors
        m = m / np.linalg.norm(m)
        n = n / np.linalg.norm(n)
        # Calculate RSS using component formula (works for symmetric and non-symmetric tensors)
        tau_rss = 0.0
        for i in range(3):
            for j in range(3):
                tau_rss += stress_tensor[i, j] * m[i] * n[j] # alternatively, tau_rss = np.tensordot(stress_tensor, np.outer(m, n), axes=2)
        if verbose:
            print("Slip system {}:".format(k+1))
            print("  Slip direction m: {}".format(m))
            print("  Plane normal n: {}".format(n))
            print("  RSS: {:.4f}".format(tau_rss))
            # Verify orthogonality
            dot_product = np.dot(m, n)
            print("  m·n (should be ~0): {:.2e}".format(dot_product))
            print()
        results.append(tau_rss)
    return results[0] if len(results) == 1 else results
    
# # example to use:
# ucell_Au = ImageD11.unitcell.unitcell([4.08, 4.08, 4.08, 90, 90, 90], 225)
# ucell_W = ImageD11.unitcell.unitcell([3.165, 3.165, 3.165, 90, 90, 90], 229)
# ucell_Au.makerings(2)
# ucell_W.makerings(2)
# combined_image = plot_combined_debye_rings(
#     [ucell_Au.ringds, ucell_W.ringds],  # List of ring sets
#     ['orange', 'cyan'],             # Colors for each set
#     wavelength=0.2875324675324676,
#     detector_distance=165.167,
#     pixel_size=0.075,
#     detector_shape=(2162, 2068),   # (height, width)
#     beam_center=(1053.13,1113.8))  # (dety, detz)
# im_overlay = overlay_rings_on_image(im[20,:,:], combined_image, alpha=0.05, sigma=1)

def plot_combined_debye_rings(ringds_list, colors, wavelength, detector_distance, 
                             pixel_size, detector_shape, beam_center=None, nr=500, 
                             count_from_edge=True, plot_flag = True):
    """
    Plot multiple sets of Debye-Scherrer rings in different colors on one detector image.
    
    Parameters:
    -----------
    ringds_list : list of numpy arrays
        List of reciprocal d-spacings arrays (1/dₕₖₗ in Å⁻¹)
    colors : list of str
        Colors for each ring set (e.g., ['red', 'blue'])
    wavelength : float
        X-ray wavelength in Å
    detector_distance : float
        Sample-to-detector distance in mm
    pixel_size : float
        Pixel size in mm
    detector_shape : tuple
        (height, width) of detector in pixels
    beam_center : tuple, optional
        (x, y) coordinates of beam center in pixels
    nr : int
        Number of points to sample around each ring
    count_from_edge : bool
        Whether to count pixels from edge
    """
    # Create a blank RGB image
    combined_im = np.zeros((*detector_shape, 3), dtype='float32')

    # Process each set of rings
    for ringds, color in zip(ringds_list, colors):
        # Calculate scattering angles
        theta = np.arcsin(wavelength * np.asarray(ringds) / 2)
        two_theta = 2 * theta
        
        # Calculate ring radii
        radii = detector_distance * np.tan(two_theta)  # [mm]
        radii_px = radii / pixel_size  # [pixel]
        if not count_from_edge:
            radii_px += 0.5
            
        if beam_center is None:
            beam_center = (detector_shape[1]/2, detector_shape[0]/2)
        
        # Create azimuthal angles
        angle_azimuthal = np.linspace(0, 2*np.pi, nr)
        
        # Calculate coordinates for all rings
        for r in radii_px:
            x_r = r * np.cos(angle_azimuthal)
            y_r = r * np.sin(angle_azimuthal)
            x_coord = np.round(beam_center[1] + x_r - 1).astype(int)
            y_coord = np.round(beam_center[0] - y_r - 1).astype(int)
            
            # Filter valid coordinates
            valid = (x_coord >= 0) & (x_coord < detector_shape[0]) & \
                    (y_coord >= 0) & (y_coord < detector_shape[1])

            # Convert color name to RGB
            rgb = matplotlib.colors.to_rgb(color)
            
            # Set pixels (preserving existing colors)
            combined_im[x_coord[valid], y_coord[valid]] = rgb

    # Display the combined image
    if plot_flag:
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(combined_im, origin='upper',vmin=combined_im.min(),vmax=combined_im.max())
        ax.set_title('Combined Debye-Scherrer Rings')
        ax.set_xlabel('Detector X (pixels)')
        ax.set_ylabel('Detector Y (pixels)')
        ax.set_aspect('equal')
        
        # Create legend
        legend_patches = [plt.Line2D([0], [0], marker='o', color='w', 
                          markerfacecolor=color, markersize=10, 
                          label='Ring set {}'.format(i+1)) 
                         for i, color in enumerate(colors)]
        ax.legend(handles=legend_patches)
        
        plt.tight_layout()
        plt.show()
    
    return combined_im

from matplotlib.colors import to_rgb
from skimage import img_as_float  # For safe image conversion
from scipy.ndimage import gaussian_filter

def overlay_rings_on_image(background_image, combined_image, alpha=0.7, figsize=(10, 8),sigma=1):
    """
    Overlay colored Debye-Scherrer rings onto a grayscale background image.
    
    Parameters:
    -----------
    background_image : numpy.ndarray
        2D grayscale image (same shape as combined_image without color channels)
    combined_image : numpy.ndarray
        3D RGB image of colored rings (shape: height × width × 3)
    alpha : float (0-1)
        Transparency of the overlay (1 = fully opaque)
    figsize : tuple
        Figure size in inches
    sigma : float
        Standard deviation for Gaussian kernel (in pixels)
    """
    # Convert images to float for proper blending
    ring_img = (combined_image - combined_image.min())/(combined_image.max() - combined_image.min())*255
    print(ring_img.max(), ring_img.min())
    # bg_img = img_as_float(background_image)
    # ring_img = img_as_float(combined_image)
    # Apply Gaussian filter to each color channel separately
    broadened_rings = np.zeros_like(ring_img)
    for channel in range(3):  # R, G, B channels
        broadened_rings[..., channel] = gaussian_filter(ring_img[..., channel], sigma=sigma)
    
    # Create RGB version of background image
    bg_img = np.clip(background_image, 0, 50)
    bg_img = (bg_img - bg_img.min())/(bg_img.max() - bg_img.min())*255
    bg_rgb = np.stack([bg_img]*3, axis=-1)
    
    # Blend images
    blended = alpha * broadened_rings + (1 - alpha) * bg_rgb
    
    # Create plot
    fig, ax = plt.subplots(figsize=figsize)
    # ax.imshow(blended, origin='upper',vmin = 0, vmax=5)
    ax.imshow(blended, origin='upper', cmap='viridis')
    # ax.set_title('Debye-Scherrer Rings Overlay')
    # ax.set_xlabel('Detector X (pixels)')
    # ax.set_ylabel('Detector Y (pixels)')
    plt.tick_params(axis='both', which='both', labelsize=16)
    ax.set_aspect('equal')
    plt.tight_layout()
    plt.show()
    return blended


# the following function borrowed from FitAllB/conversion.py
def symmToMVvec(A):
    """
    convert from symmetric matrix to Mandel-Voigt vector
    representation (JVB)
    """
    sqr2  = np.sqrt(2.)
    mvvec = np.zeros(6, dtype='float64')
    mvvec[0] = A[0,0]
    mvvec[1] = A[1,1]
    mvvec[2] = A[2,2]
    mvvec[3] = sqr2 * A[1,2]
    mvvec[4] = sqr2 * A[0,2]
    mvvec[5] = sqr2 * A[0,1] 
    return mvvec

def MVvecToSymm(A):
    """
    convert from Mandel-Voigt vector to symmetric matrix 
    representation (JVB) 
    """
    sqr2i = 1./np.sqrt(2.)
    symm = np.zeros((3, 3), dtype='float64')
    symm[0, 0] = A[0]
    symm[1, 1] = A[1]
    symm[2, 2] = A[2]
    symm[1, 2] = A[3]*sqr2i
    symm[0, 2] = A[4]*sqr2i
    symm[0, 1] = A[5]*sqr2i 
    symm[2, 1] = A[3]*sqr2i
    symm[2, 0] = A[4]*sqr2i
    symm[1, 0] = A[5]*sqr2i 
    return symm

def grain2sample(grain,U):
    """
    Conversion of symmetric tensor in cartesian grain system to sample system
    via the use of the grain orientation matrix U
    grain = 3x3 symmetric tensor in grain system
    U = 3x3 unitary orientation matrix
    sample = 3x3 symmetric tensor in sample system
    
    Jette Oddershede September 16 2008
    """
    
    grainMV = symmToMVvec(grain)
    UMV = MVCOBMatrix(U)
    sampleMV = np.dot(UMV,grainMV)
    sample = MVvecToSymm(sampleMV)
    return sample
    
def sample2grain(sample,U):
    """
    Conversion of symmetric tensor in cartesian sample system to grain system
    via the use of the grain orientation matrix U
    sample = 3x3 symmetric tensor in sample system
    U = 3x3 unitary orientation matrix
    grain = 3x3 symmetric tensor in grain system
    
    Jette Oddershede, September 16 2008
    """
    
    sampleMV = symmToMVvec(sample)
    UinvMV = MVCOBMatrix(transpose(U))
    grainMV = np.dot(UinvMV,sampleMV)
    grain = MVvecToSymm(grainMV)
    return grain

def strain2stress(epsilon,C):
    """
    Conversion from strain to stress tensor using the 6x6 stiffness tensor C
    which can be formed by formStiffnessMV
    epsilon = 3x3 symmetric strain tensor
    sigma = 3x3 symmetric stress tensor
    
    Jette Oddershede, September 16 2008
    """
    epsilonMV = symmToMVvec(epsilon)
    sigmaMV = np.dot(C,epsilonMV)
    sigma = MVvecToSymm(sigmaMV)
    return sigma
    
def stress2strain(sigma,S):
    """
    Conversion from stress to strain tensor using the 6x6 compliance tensor S
    which can be formed by formComplianceMV
    sigma = 3x3 symmetric stress tensor
    epsilon = 3x3 symmetric strain tensor
    
    Jette Oddershede, September 16 2008
    """
    sigmaMV = symmToMVvec(sigma)
    epsilonMV = np.dot(S,sigmaMV)
    epsilon = MVvecToSymm(epsilonMV)
    return epsilon

def formStiffnessMV(crystal_system,c11=None,c12=None,c13=None,c14=None,c15=None,c16=None,
                                   c22=None,c23=None,c24=None,c25=None,c26=None,
                                   c33=None,c34=None,c35=None,c36=None,
                                   c44=None,c45=None,c46=None,
                                   c55=None,c56=None,
                                   c66=None):
    """
    Form the stiffness matrix to convert from strain to stress in the Mandel-Voigt notation
    for a given crystal system using the unique input stiffness constants (Voigt convention)
    
    Jette Oddershede, September 16 2008 after MATLAB routine by Joel Bernier
    """
    
    if crystal_system == 'isotropic':
        unique_list = 'c11,c12'
        unique = [c11,c12]
        full = [c11,c12,c12,0,0,0,c11,c12,0,0,0,c11,0,0,0,(c11-c12)/2,0,0,(c11-c12)/2,0,(c11-c12)/2]
    elif crystal_system == 'cubic':
        unique_list = 'c11,c12,c44'
        unique = [c11,c12,c44]
        full = [c11,c12,c12,0,0,0,c11,c12,0,0,0,c11,0,0,0,c44,0,0,c44,0,c44]
    elif crystal_system == 'hexagonal':
        unique_list = 'c11,c12,c13,c33,c44'
        unique = [c11,c12,c13,c33,c44]
        full = [c11,c12,c13,0,0,0,c11,c13,0,0,0,c33,0,0,0,c44,0,0,c44,0,(c11-c12)/2]
    elif crystal_system == 'trigonal_high':
        unique_list = 'c11,c12,c13,c14,c33,c44'
        unique = [c11,c12,c13,c14,c33,c44]
        full = [c11,c12,c13,c14,0,0,c11,c13,-c14,0,0,c33,0,0,0,c44,0,0,c44,c14/2,(c11-c12)/2]
    elif crystal_system == 'trigonal_low':
        unique_list = 'c11,c12,c13,c14,c25,c33,c44'
        unique = [c11,c12,c13,c14,c25,c33,c44]
        full = [c11,c12,c13,c14,-c25,0,c11,c13,-c14,c25,0,c33,0,0,0,c44,0,c25/2,c44,c14/2,(c11-c12)/2]
    elif crystal_system == 'tetragonal_high':
        unique_list = 'c11,c12,c13,c33,c44,c66'
        unique = [c11,c12,c13,c33,c44,c66]
        full = [c11,c12,c13,0,0,0,c11,c13,0,0,0,c33,0,0,0,c44,0,0,c44,0,c66]
    elif crystal_system == 'tetragonal_low':
        unique_list = 'c11,c12,c13,c16c33,c44,c66'
        unique = [c11,c12,c13,c16c33,c44,c66]
        full = [c11,c12,c13,0,0,c16,c11,c13,0,0,-c16,c33,0,0,0,c44,0,0,c44,0,c66]
    elif crystal_system == 'orthorhombic':
        unique_list = 'c11,c12,c13,c22,c23,c33,c44,c55,c66'
        unique = [c11,c12,c13,c22,c23,c33,c44,c55,c66]
        full = [c11,c12,c13,0,0,0,c22,c23,0,0,0,c33,0,0,0,c44,0,0,c55,0,c66]
    elif crystal_system == 'monoclinic':
        unique_list = 'c11,c12,c13,c15,c22,c23,c25,c33,c35,c44,c46,c55,c66'
        unique = [c11,c12,c13,c15,c22,c23,c25,c33,c35,c44,c46,c55,c66]
        full = [c11,c12,c13,0,c15,0,c22,c23,0,c25,0,c33,0,c35,0,c44,0,c46,c55,0,c66]
    elif crystal_system == 'triclinic':
        unique_list = 'c11,c12,c13,c14,c15,c16,c22,c23,c24,c25,c26,c33,c34,c35,c36,c44,c45,c46,c55,c56,c66'
        unique = [c11,c12,c13,c14,c15,c16,c22,c23,c24,c25,c26,c33,c34,c35,c36,c44,c45,c46,c55,c56,c66]
        full = unique
    else:
        print('crystal system: {} not supported'.format(crystal_system))
        return
 
    assert None not in unique, 'For crytal_system %s, the following must be given:\n %s' %(crystal_system,unique_list)
    
    full = np.array(full)
    stiffness = np.zeros((6,6))
    stiffness[0][0:3] = full[0:3]
    stiffness[0][3:6] = full[3:6]*np.sqrt(2.)
    stiffness[1][1:3] = full[6:8]
    stiffness[1][3:6] = full[8:11]*np.sqrt(2.)
    stiffness[2][2] = full[11]
    stiffness[2][3:6] = full[12:15]*np.sqrt(2.)
    stiffness[3][3:6] = full[15:18]*2.
    stiffness[4][4:6] = full[18:20]*2.
    stiffness[5][5] = full[20]*2.
    for i in range(1,6):
        for j in range(0,i):
            stiffness[i][j] = stiffness[j][i]
            
    return stiffness


def formComplianceMV(crystal_system,s11=None,s12=None,s13=None,s14=None,s15=None,s16=None,
                                    s22=None,s23=None,s24=None,s25=None,s26=None,
                                    s33=None,s34=None,s35=None,s36=None,
                                    s44=None,s45=None,s46=None,
                                    s55=None,s56=None,
                                    s66=None):
    """
    Form the compliance matrix to convert from stress to strain in the Mandel-Voigt notation
    for a given crystal system using the unique input compliance constants (Voigt convention)
    
    Jette Oddershede, September 16 2008 after MATLAB routine by Joel Bernier
    """
    
    if crystal_system == 'isotropic':
        unique = [s11,s12]
        full = [s11,s12,s12,0,0,0,s11,s12,0,0,0,s11,0,0,0,(s11-s12)*2,0,0,(s11-s12)*2,0,(s11-s12)*2]
    elif crystal_system == 'cubic':
        unique = [s11,s12,s44]
        full = [s11,s12,s12,0,0,0,s11,s12,0,0,0,s11,0,0,0,s44,0,0,s44,0,s44]
    elif crystal_system == 'hexagonal':
        unique = [s11,s12,s13,s33,s44]
        full = [s11,s12,s13,0,0,0,s11,s13,0,0,0,s33,0,0,0,s44,0,0,s44,0,(s11-s12)*2]
    elif crystal_system == 'orthorhombic':
        unique = [s11,s12,s13,s22,s23,s33,s44,s55,s66]
        full = [s11,s12,s13,0,0,0,s22,s23,0,0,0,s33,0,0,0,s44,0,0,s55,0,s66]
    elif crystal_system == 'monoclinic':
        unique = [s11,s12,s13,s15,s22,s23,s25,s33,s35,s44,s46,s55,s66]
        full = [s11,s12,s13,0,s15,0,s22,s23,0,s25,0,s33,0,s35,0,s44,0,s46,s55,0,s66]
    elif crystal_system == 'triclinic':
        unique = [s11,s12,s13,s14,s15,s16,s22,s23,s24,s25,s26,s33,s34,s35,s36,s44,s45,s46,s55,s56,s66]
        full = unique
    else:
        print 'crystal system', crystal_system, 'not supported'
        return
 
    assert None not in unique, 'Missing constant for %s' %crystal_system
    sqr2i = 1./np.sqrt(2.)
    full = np.array(full)
    compliance = np.zeros((6,6))
    compliance[0][0:3] = full[0:3]
    compliance[0][3:6] = full[3:6]*sqr2i
    compliance[1][1:3] = full[6:8]
    compliance[1][3:6] = full[8:11]*sqr2i
    compliance[2][2] = full[11]
    compliance[2][3:6] = full[12:15]*sqr2i
    compliance[3][3:6] = full[15:18]*.5
    compliance[4][4:6] = full[18:20]*.5
    compliance[5][5] = full[20]*.5
    for i in range(1,6):
        for j in range(0,i):
            compliance[i][j] = compliance[j][i]
            
    return compliance

def MVCOBMatrix(R):
    """
    GenerateS array of 6 x 6 basis transformation matrices for the
    Mandel-Voigt tensor representation in 3-D given by: 
    
    [A] = [[A_11, A_12, A_13],
           [A_12, A_22, A_23],
           [A_13, A_23, A_33]]
        |
        |
        V
    {A} = [A_11, A_22, A_33, sqrt(2)*A_23, sqrt(2)*A_13, sqrt(2)*A_12]
              
    where the operation R * A *R.T (in tensor notation) is obtained by
    the matrix-vector product [T]*{A}.
    
    USAGE
    
        T = MVCOBMatrix(R)
    
    INPUTS
    
        1) R is (3, 3) an ndarray representing a change of basis matrix
    
    OUTPUTS
    
        1) T is (6, 6), an ndarray of transformation matrices as
           described above
    
    NOTES
    
        1) Compoments of symmetric 4th-rank tensors transform in a
           manner analogous to symmetric 2nd-rank tensors in full
           matrix notation. 


    SEE ALSO


    symmToMVvec, quatToMat
    """
    sqr2  = np.sqrt(2.)
    T = np.zeros((6, 6), dtype='float64')
    
    T[0, 0] = R[0, 0]**2
    T[0, 1] = R[0, 1]**2
    T[0, 2] = R[0, 2]**2
    T[0, 3] = sqr2 * R[0, 1] * R[0, 2]
    T[0, 4] = sqr2 * R[0, 0] * R[0, 2]
    T[0, 5] = sqr2 * R[0, 0] * R[0, 1]
    T[1, 0] = R[1, 0]**2
    T[1, 1] = R[1, 1]**2
    T[1, 2] = R[1, 2]**2
    T[1, 3] = sqr2 * R[1, 1] * R[1, 2]
    T[1, 4] = sqr2 * R[1, 0] * R[1, 2]
    T[1, 5] = sqr2 * R[1, 0] * R[1, 1]
    T[2, 0] = R[2, 0]**2
    T[2, 1] = R[2, 1]**2
    T[2, 2] = R[2, 2]**2
    T[2, 3] = sqr2 * R[2, 1] * R[2, 2]
    T[2, 4] = sqr2 * R[2, 0] * R[2, 2]
    T[2, 5] = sqr2 * R[2, 0] * R[2, 1]
    T[3, 0] = sqr2 * R[1, 0] * R[2, 0]
    T[3, 1] = sqr2 * R[1, 1] * R[2, 1]
    T[3, 2] = sqr2 * R[1, 2] * R[2, 2]
    T[3, 3] = R[1, 2] * R[2, 1] + R[1, 1] * R[2, 2]
    T[3, 4] = R[1, 2] * R[2, 0] + R[1, 0] * R[2, 2]
    T[3, 5] = R[1, 1] * R[2, 0] + R[1, 0] * R[2, 1]
    T[4, 0] = sqr2 * R[0, 0] * R[2, 0]
    T[4, 1] = sqr2 * R[0, 1] * R[2, 1]
    T[4, 2] = sqr2 * R[0, 2] * R[2, 2]
    T[4, 3] = R[0, 2] * R[2, 1] + R[0, 1] * R[2, 2]
    T[4, 4] = R[0, 2] * R[2, 0] + R[0, 0] * R[2, 2]
    T[4, 5] = R[0, 1] * R[2, 0] + R[0, 0] * R[2, 1]
    T[5, 0] = sqr2 * R[0, 0] * R[1, 0]
    T[5, 1] = sqr2 * R[0, 1] * R[1, 1]
    T[5, 2] = sqr2 * R[0, 2] * R[1, 2]
    T[5, 3] = R[0, 2] * R[1, 1] + R[0, 1] * R[1, 2]
    T[5, 4] = R[0, 0] * R[1, 2] + R[0, 2] * R[1, 0]
    T[5, 5] = R[0, 1] * R[1, 0] + R[0, 0] * R[1, 1]
    return T


def get_object_memory(obj, max_depth=3, unit='GB'):
    """
    Get memory consumption of any Python object.
    
    Parameters:
    -----------
    obj : any
        The object to measure memory for
    max_depth : int
        Maximum recursion depth for nested structures
    unit : str
        Output unit: 'B' (bytes), 'KB', 'MB', or 'GB'
        
    Returns:
    --------
    dict : Dictionary with memory consumption details
    """
    unit_factors = {
        'B': 1,
        'KB': 1024,
        'MB': 1024**2,
        'GB': 1024**3
    }
    
    if unit not in unit_factors:
        raise ValueError("unit must be one of {0}".format(list(unit_factors.keys())))
    
    results = {
        'total_bytes': 0,
        'breakdown': {},
        'type_counts': {},
        'unit': unit,
        'total_formatted': 0
    }
    
    seen_objects = set()
    
    def _get_size(obj, depth=0, path=""):
        """Recursive helper function to calculate memory size"""
        if depth > max_depth:
            return 0
        
        obj_id = id(obj)
        if obj_id in seen_objects:
            return 0
        seen_objects.add(obj_id)
        size = 0
        # Handle NumPy arrays
        if isinstance(obj, np.ndarray):
            size = obj.nbytes
            key = "{0}np.ndarray{1}{2}".format(path, obj.shape, obj.dtype)
            results['breakdown'][key] = size
            results['type_counts']['np.ndarray'] = results['type_counts'].get('np.ndarray', 0) + size
            return size
        
        # Handle pandas DataFrames/Series
        try:
            import pandas as pd
            if isinstance(obj, (pd.DataFrame, pd.Series)):
                size = obj.memory_usage(deep=True).sum() if hasattr(obj, 'memory_usage') else sys.getsizeof(obj)
                key = "{0}{1}".format(path, type(obj).__name__)
                results['breakdown'][key] = size
                results['type_counts'][type(obj).__name__] = results['type_counts'].get(type(obj).__name__, 0) + size
                return size
        except ImportError:
            pass
        
        # Handle strings and bytes
        if isinstance(obj, (str, bytes, bytearray)):
            size = sys.getsizeof(obj)
            key = "{0}{1}[len={2}]".format(path, type(obj).__name__, len(obj))
            results['breakdown'][key] = size
            results['type_counts'][type(obj).__name__] = results['type_counts'].get(type(obj).__name__, 0) + size
            return size
        
        # Handle basic numeric types
        if isinstance(obj, (int, float, complex, bool, type(None))):
            size = sys.getsizeof(obj)
            key = "{0}{1}".format(path, type(obj).__name__)
            results['breakdown'][key] = size
            results['type_counts'][type(obj).__name__] = results['type_counts'].get(type(obj).__name__, 0) + size
            return size
        
        # Handle dictionaries
        if isinstance(obj, dict):
            size = sys.getsizeof(obj)
            key = "{0}dict[len={1}]".format(path, len(obj))
            results['breakdown'][key] = size
            results['type_counts']['dict'] = results['type_counts'].get('dict', 0) + size
            
            for k, v in obj.items():
                size += _get_size(k, depth + 1, "{0}key:".format(path))
                size += _get_size(v, depth + 1, "{0}[{1}]".format(path, repr(k)[:30]))
            return size
        
        # Handle lists, tuples, sets
        if isinstance(obj, (list, tuple, set, frozenset)):
            size = sys.getsizeof(obj)
            type_name = type(obj).__name__
            key = "{0}{1}[len={2}]".format(path, type_name, len(obj))
            results['breakdown'][key] = size
            results['type_counts'][type_name] = results['type_counts'].get(type_name, 0) + size
            
            for i, item in enumerate(obj):
                if depth < max_depth:
                    size += _get_size(item, depth + 1, "{0}[{1}]".format(path, i))
                else:
                    # Estimate size for deeper items
                    size += sys.getsizeof(item)
            return size
        
        # Handle custom objects with __dict__
        if hasattr(obj, '__dict__'):
            size = sys.getsizeof(obj)
            class_name = obj.__class__.__name__
            key = "{0}{1}".format(path, class_name)
            results['breakdown'][key] = size
            results['type_counts'][class_name] = results['type_counts'].get(class_name, 0) + size
            
            # Recursively check attributes
            for attr_name, attr_value in obj.__dict__.items():
                if not attr_name.startswith('__'):  # Skip private attributes
                    size += _get_size(attr_value, depth + 1, "{0}.{1}".format(path, attr_name))
            return size
        
        # Default case for other objects
        size = sys.getsizeof(obj)
        type_name = type(obj).__name__
        key = "{0}{1}".format(path, type_name)
        results['breakdown'][key] = size
        results['type_counts'][type_name] = results['type_counts'].get(type_name, 0) + size
        return size
    
    # Calculate total size
    results['total_bytes'] = _get_size(obj)
    results['total_formatted'] = results['total_bytes'] / unit_factors[unit]
    
    # Sort breakdown by size (largest first)
    results['breakdown'] = dict(sorted(
        results['breakdown'].items(),
        key=lambda x: x[1],
        reverse=True
    ))
    
    # Sort type counts by size
    results['type_counts'] = dict(sorted(
        results['type_counts'].items(),
        key=lambda x: x[1],
        reverse=True
    ))    
    return results

def ori_discretize_rod(crystal_system, nDiv=100, plot_flag=False, verbose=1):
    """
    Generate discretized orientation in Rodrigues space.
    Similar to ori_discretize_rod.m in the DCT code
    
    Reference: Y. He and J.J. Jonas, J. Appl. Cryst. 2007, 40, 559-569
    
    Args:
        crystal_system or space group number (str or int): 'orthorhombic', 'tetragonal', 'trigonal', 'hexagonal', 'cubic_m3', 'cubic', 'g', 'h', 'i', 'j', 'k', 'l'
                                                        or if it is int,
                                                        take it as space group number, in the range of 1-230
        nDiv (int): number of divisions (default: 100 for orientation distance between 2.5 and 3 degrees)
        plot_flag (bool): whether to plot the Rodrigues points (default: False)
        verbose (int): 0, 1 or 2, verbose level
    Returns:
        OR (dict): dictionary containing euler_angle, rod, quat, U orientation matrix, crystal_system and sgno
    """
    # Precompute constants
    SQRT2 = np.sqrt(2)
    SQRT3 = np.sqrt(3)
    SQRT6 = np.sqrt(6)
    
    # Precomputed constants from the paper
    a = (2*SQRT2 - SQRT3 - 1) / (SQRT3 - 1)
    b = 2 - SQRT3
    c = 2 * SQRT2 / (SQRT3 + 1)
    d = (3 - SQRT3) / (SQRT3 + 1)
    e = (SQRT2 - SQRT3 + 1) / (SQRT3 - 1)
    f = (SQRT3 - SQRT6 + 1) / (SQRT3 - 1)
    g = (2 - SQRT2) / (SQRT3 - 1)
    h_val = (SQRT6 - 2) / (SQRT3 - 1)
    i_val = (SQRT2 - SQRT3 - SQRT6 + 3) / (SQRT3 - 1)
    
    # Step size information
    step_size = 2 * SQRT2 / (nDiv - 1) if nDiv > 1 else 0
    if verbose >= 1:
        logging.info("Rodrigues step size for each component = {:.4f}".format(step_size))
    
    # Generate 3D grid - optimized with meshgrid and vectorization
    x = np.linspace(-SQRT2, SQRT2, nDiv)
    y = np.linspace(-SQRT2, SQRT2, nDiv)
    z = np.linspace(-SQRT2, SQRT2, nDiv)
    
    # Create meshgrid - optimized memory layout
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    R0 = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
    total_points = len(R0)
    
    # Apply crystal system specific filters
    if isinstance(crystal_system, str):
        crystal_system_lower = crystal_system.lower()
        sgno = 0
    else:
        crystal_system_lower = ''
        sgno = int(crystal_system)
    
    if crystal_system_lower == 'orthorhombic' or (sgno>=16 and sgno<=74):  # A
        mask = (np.abs(R0[:, 0]) <= 1) & (np.abs(R0[:, 1]) <= 1) & (np.abs(R0[:, 2]) <= 1)
        R = R0[mask]
    elif crystal_system_lower == 'tetragonal' or (sgno>=75 and sgno<=142):  # B
        mask = (np.abs(R0[:, 0]) <= 1) & (np.abs(R0[:, 1]) <= 1) & (np.abs(R0[:, 2]) <= SQRT2 - 1)
        R_temp = R0[mask]
        x_temp, y_temp = R_temp[:, 0], R_temp[:, 1]
        cond = (x_temp + y_temp <= SQRT2) | (-x_temp - y_temp <= SQRT2) | (x_temp - y_temp <= SQRT2) | (-x_temp + y_temp <= SQRT2)
        R = R_temp[cond]
    elif crystal_system_lower == 'trigonal' or (sgno>=143 and sgno<=167):  # C
        mask = (np.abs(R0[:, 0]) <= 1) & (np.abs(R0[:, 2]) <= 1/SQRT3)
        R_temp = R0[mask]
        x_temp, y_temp = R_temp[:, 0], R_temp[:, 1]
        cond = (x_temp + SQRT3*y_temp <= 2) | (-x_temp - SQRT3*y_temp <= 2) | (x_temp - SQRT3*y_temp <= 2) | (-x_temp + SQRT3*y_temp <= 2)
        R = R_temp[cond]
    elif crystal_system_lower == 'hexagonal' or (sgno>=168 and sgno<=194):  # D
        mask = (np.abs(R0[:, 0]) <= 1) & (np.abs(R0[:, 1]) <= 1) & (np.abs(R0[:, 2]) <= 2 - SQRT3)
        R_temp = R0[mask]
        x_temp, y_temp = R_temp[:, 0], R_temp[:, 1]
        cond1 = (x_temp + SQRT3*y_temp <= 2) | (-x_temp - SQRT3*y_temp <= 2) | (x_temp - SQRT3*y_temp <= 2) | (-x_temp + SQRT3*y_temp <= 2)
        cond2 = (SQRT3*x_temp + y_temp <= 2) | (-SQRT3*x_temp - y_temp <= 2) | (SQRT3*x_temp - y_temp <= 2) | (-SQRT3*x_temp + y_temp <= 2)
        R = R_temp[cond1 & cond2]
    elif crystal_system_lower == 'cubic_m3' or (sgno>=195 and sgno<=206):  # E, primitive cubic
        mask = (np.abs(R0[:, 0]) <= 1) & (np.abs(R0[:, 1]) <= 1) & (np.abs(R0[:, 2]) <= 1)
        R_temp = R0[mask]
        x_temp, y_temp, z_temp = R_temp[:, 0], R_temp[:, 1], R_temp[:, 2]
        cond = (x_temp + y_temp + z_temp <= 1) | (-x_temp - y_temp - z_temp <= 1) | (x_temp - y_temp + z_temp <= 1) | (-x_temp + y_temp + z_temp <= 1) | (x_temp - y_temp - z_temp <= 1) | (-x_temp + y_temp - z_temp <= 1) | (-x_temp - y_temp + z_temp <= 1) | (x_temp + y_temp - z_temp <= 1)
        R = R_temp[cond]
    elif crystal_system_lower == 'cubic' or (sgno>=207 and sgno<=230):  # F
        mask = (np.abs(R0[:, 0]) <= SQRT2 - 1) & (np.abs(R0[:, 1]) <= SQRT2 - 1) & (np.abs(R0[:, 2]) <= SQRT2 - 1)
        R_temp = R0[mask]
        x_temp, y_temp, z_temp = R_temp[:, 0], R_temp[:, 1], R_temp[:, 2]
        cond = (x_temp + y_temp + z_temp <= 1) | (-x_temp - y_temp - z_temp <= 1) | (x_temp - y_temp + z_temp <= 1) | (-x_temp + y_temp + z_temp <= 1) | (x_temp - y_temp - z_temp <= 1) | (-x_temp + y_temp - z_temp <= 1) | (-x_temp - y_temp + z_temp <= 1) | (x_temp + y_temp - z_temp <= 1)
        R = R_temp[cond]
    elif crystal_system_lower == 'g':  # G
        mask = (np.abs(R0[:, 1]) <= 1) & (np.abs(R0[:, 2]) <= 1/SQRT3)
        R_temp = R0[mask]
        x_temp, y_temp = R_temp[:, 0], R_temp[:, 1]
        cond = (x_temp + SQRT3*y_temp <= 2) | (-x_temp - SQRT3*y_temp <= 2) | \
               (x_temp - SQRT3*y_temp <= 2) | (-x_temp + SQRT3*y_temp <= 2)
        R = R_temp[cond]
    elif crystal_system_lower == 'h':  # H
        mask = (np.abs(R0[:, 0]) <= 1) & (np.abs(R0[:, 1]) <= 1) & (np.abs(R0[:, 2]) <= a)
        R_temp = R0[mask]
        x_temp, y_temp, z_temp = R_temp[:, 0], R_temp[:, 1], R_temp[:, 2]
        cond1 = (x_temp + y_temp <= SQRT2) | (-x_temp - y_temp <= SQRT2) | (x_temp - y_temp <= SQRT2) | (-x_temp + y_temp <= SQRT2)
        cond2 = (x_temp + SQRT3*y_temp <= 2) | (-x_temp - SQRT3*y_temp <= 2) | (x_temp - SQRT3*y_temp <= 2) | (-x_temp + SQRT3*y_temp <= 2)
        cond3 = (SQRT3*x_temp + y_temp <= 2) | (-SQRT3*x_temp - y_temp <= 2) | (SQRT3*x_temp - y_temp <= 2) | (-SQRT3*x_temp + y_temp <= 2)
        cond4 = (x_temp + b*y_temp <= c) | (-x_temp - b*y_temp <= c) | (x_temp - b*y_temp <= c) | (-x_temp + b*y_temp <= c)
        cond5 = (b*x_temp + y_temp <= c) | (-b*x_temp - y_temp <= c) | (b*x_temp - y_temp <= c) | (-b*x_temp + y_temp <= c)
        R = R_temp[cond1 & cond2 & cond3 & cond4 & cond5]
    elif crystal_system_lower == 'i':  # I
        mask = np.abs(R0[:, 2]) <= b
        R_temp = R0[mask]
        x_temp, y_temp, z_temp = R_temp[:, 0], R_temp[:, 1], R_temp[:, 2]
        cond1 = np.abs(x_temp + b*y_temp) <= d + b*z_temp
        cond2 = np.abs(x_temp - b*y_temp) <= d - b*z_temp
        cond3 = np.abs(b*x_temp - y_temp) <= d + b*z_temp
        cond4 = np.abs(b*x_temp + y_temp) <= d - b*z_temp
        R = R_temp[cond1 & cond2 & cond3 & cond4]
    elif crystal_system_lower == 'j':  # J
        mask = (np.abs(R0[:, 0]) <= SQRT2 - 1) & (np.abs(R0[:, 1]) <= SQRT2 - 1) & (np.abs(R0[:, 2]) <= a)
        R_temp = R0[mask]
        x_temp, y_temp, z_temp = R_temp[:, 0], R_temp[:, 1], R_temp[:, 2]
        cond1 = np.abs(x_temp + b*y_temp) <= d + b*z_temp
        cond2 = np.abs(x_temp - b*y_temp) <= d - b*z_temp
        cond3 = np.abs(b*x_temp - y_temp) <= d + b*z_temp
        cond4 = np.abs(b*x_temp + y_temp) <= d - b*z_temp
        R = R_temp[cond1 & cond2 & cond3 & cond4]
    elif crystal_system_lower == 'k':  # K
        mask = np.abs(R0[:, 2]) <= b
        R_temp = R0[mask]
        x_temp, y_temp, z_temp = R_temp[:, 0], R_temp[:, 1], R_temp[:, 2]
        cond1 = np.abs(x_temp + b*y_temp) <= d - b*z_temp
        cond2 = np.abs(x_temp - b*y_temp) <= d + b*z_temp
        cond3 = np.abs(b*x_temp - y_temp) <= d - b*z_temp
        cond4 = np.abs(b*x_temp + y_temp) <= d + b*z_temp
        R = R_temp[cond1 & cond2 & cond3 & cond4]
    elif crystal_system_lower == 'l':  # L
        mask = (np.abs(R0[:, 0]) <= SQRT2 - 1) & (np.abs(R0[:, 1]) <= SQRT2 - 1) & (np.abs(R0[:, 2]) <= a)
        R_temp = R0[mask]
        x_temp, y_temp, z_temp = R_temp[:, 0], R_temp[:, 1], R_temp[:, 2]
        cond1 = np.abs(x_temp + b*y_temp) <= d - b*z_temp
        cond2 = np.abs(x_temp - b*y_temp) <= d + b*z_temp
        cond3 = np.abs(b*x_temp - y_temp) <= d - b*z_temp
        cond4 = np.abs(b*x_temp + y_temp) <= d + b*z_temp
        R = R_temp[cond1 & cond2 & cond3 & cond4]
    elif crystal_system_lower == 'monoclinic' or (sgno>=3 and sgno<=15):  # added with an approximation because it has no bound
        mask = (np.abs(R0[:, 2]) <= 1)
        R = R0[mask]
    elif crystal_system_lower == 'triclinic' or (sgno>=1 and sgno<=2):  # added with an approximation because it has no bound
        R = R0
    else:
        raise ValueError("{} or {} is not identified!".format(crystal_system, sgno))
    
    # Remove points with zero coordinates
    nonzero_mask = (np.abs(R[:, 0]) > 0) & (np.abs(R[:, 1]) > 0) & (np.abs(R[:, 2]) > 0)
    R = R[nonzero_mask]
    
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
        logging.info("{0} R0 has been reduced to {1} R.".format(total_points, len(R)))
        logging.info("Rodrigues value range for {0}:".format(crystal_system))
        logging.info("Min: [{0:.4f} {1:.4f} {2:.4f}]".format(R[:, 0].min(), R[:, 1].min(), R[:, 2].min()))
        logging.info("Max: [{0:.4f} {1:.4f} {2:.4f}]".format(R[:, 0].max(), R[:, 1].max(), R[:, 2].max()))
    
    # Optional plotting
    if plot_flag:
        from mpl_toolkits.mplot3d import Axes3D
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(R[:, 0], R[:, 1], R[:, 2], c='r', marker='o', alpha=0.6, s=1)
        ax.set_xlabel('R1')
        ax.set_ylabel('R2')
        ax.set_zlabel('R3')
        ax.set_title('Rodrigues Space: {}'.format(crystal_system))
        plt.show()
    
    return OR


def forward_det_pos_with_dty(pos, omega, Gw, theta, p, y0):
    """
    Given omega, Gw, pos, U, and other parameters, outputs the expected intersection position on the detector.

    Arguments:
    pos -- position vector
    S -- rotation matrix or similar
    omega -- rotation angle in radians
    Gw -- G vector
    p  -- parameter containing the following:
    Lsam2det -- distance from the sample to the detector
    theta -- diffraction angle
    RotDet -- rotation matrix for the detector
    dety0, detz0 -- detector center positions in pixels
    dety00, detz00 -- detector offset position
    pixelysize, pixelzsize -- pixel sizes in mm
    detysize, detzsize -- detector sizes in pixels
    BeamStopY, BeamStopZ -- beamstop positions
    flip_lr_flag, flip_ud_flag -- flags for flipping left-right or up-down
    y0 -- offset of the rotation axis with respect to the beam position when dty = 0 or equal to the nominal zero [um]

    Returns:
    dety, detz -- detector positions in pixels
    dety_mm, detz_mm -- detector positions in mm
    Gt.T -- diffraction vector in lab frame, 1*3 numpy array
    HitDetFlag -- flag if the position hits the effective area of the detector
    """
    from ImageD11.forward_model.forward_model import get_omega_matrix
    
    omega_matrix = get_omega_matrix(omega)
    Gt = np.dot(omega_matrix, Gw)
    SamposW = np.dot(omega_matrix, np.dot(p['S'], pos.T))
    
    dty = y0 - pos[0] * omega_matrix[1,0] - pos[1] * omega_matrix[1,1]
    SamposW[1] += (dty - y0)

    # dty_middle = 10.993
    # pos_temp = np.array([pos[0], pos[1] + dty - dty_middle/1000, pos[2]])
    # SamposW = np.dot(omega_matrix, np.dot(p['S'], pos_temp.T))
    
    # Sample center projected to the position of the detector
    center = np.array([p['Lsam2det'] - SamposW[0], SamposW[1], SamposW[2]]).T

    # Difference vector in mm
    diffvec = (p['Lsam2det'] - SamposW[0]) * np.tan(2 * theta)
    konst = np.sqrt(Gt[1]**2 + Gt[2]**2)

    dety22 = center[1] + (diffvec * Gt[1] / konst)  # dety in mm
    detz22 = center[2] + (diffvec * Gt[2] / konst)  # detz in mm

    K_out_unit = (np.array([p['Lsam2det'], dety22, detz22]) - SamposW) / np.sqrt((p['Lsam2det'] - SamposW[0])**2 + (dety22 - SamposW[1])**2 + (detz22 - SamposW[2])**2)

    t = (p['RotDet'][0, 0] * (p['Lsam2det'] - SamposW[0]) + p['RotDet'][1, 0] * (p['dety00'] - SamposW[1]) + p['RotDet'][2, 0] * (p['detz00'] - SamposW[2])) / \
        (p['RotDet'][0, 0] * K_out_unit[0] + p['RotDet'][1, 0] * K_out_unit[1] + p['RotDet'][2, 0] * K_out_unit[2])

    dety_mm = np.dot(p['RotDet'][:, 1], t * K_out_unit + np.array([SamposW[0] - p['Lsam2det'], SamposW[1] - p['dety00'], SamposW[2] - p['detz00']]).T)  # dety in mm
    detz_mm = np.dot(p['RotDet'][:, 2], t * K_out_unit + np.array([SamposW[0] - p['Lsam2det'], SamposW[1] - p['dety00'], SamposW[2] - p['detz00']]).T)  # detz in mm

    dety = -dety_mm / p['pixelysize'] + p['dety0']  # dety in pixels
    detz = -detz_mm / p['pixelzsize'] + p['detz0']  # detz in pixels

    if p['flip_lr_flag'] == True:
        dety = p['detysize'] - dety + 2 * (p['dety0'] - p['detysize'] / 2)
        dety_mm = p['detysize'] * p['pixelysize'] - dety_mm

    if p['flip_ud_flag'] == True:
        detz = p['detzsize'] - detz + 2 * (p['detz0'] - p['detzsize'] / 2)
        detz_mm = p['detzsize'] * p['pixelzsize'] - detz_mm

    if (1 <= dety <= p['detysize']) and (1 <= detz <= p['detzsize']) and not \
       (p['BeamStopY'][0] <= dety <= p['BeamStopY'][1] and p['BeamStopZ'][0] <= detz <= p['BeamStopZ'][1]):
        HitDetFlag = True
    else:
        HitDetFlag = False

    return dety, detz, dety_mm, detz_mm, Gt.T, dty, HitDetFlag


def forward_comp_with_dty(pos, U, B, ucell, pars, y0, ds_max = 1.2, rot_start = -91, rot_end = 91, rot_step = 0.05, verbose = 1):
    import logging
    from ImageD11.forward_model.forward_model import get_hkls, find_omega
    
    Nr_simu = 0
    fwd = []
    p = pars_conversion.convert_ImageD11pars2p(pars)
    
    wavelength = econst/p['Energy'] # [Angstrom]
    
    Ki = np.array([p['Energy']/econst, 0, 0]) # note that there is no 2*pi here
    Klen = np.linalg.norm(Ki) # [A^-1]

    ds_all, hkls = get_hkls(ucell, dsmax = ds_max, verbose = verbose)
    
    Gw = np.dot(p['S'], np.dot(U, np.dot(B, hkls.T)))
    # Glen = np.sqrt(Gw[0, :]**2 + Gw[1, :]**2 + Gw[2, :]**2)
    Glen = np.linalg.norm(Gw, axis=0)
    
    # theta = np.arcsin(Glen / (2*Klen))
    arg = Glen / (2*Klen)
    arg = np.clip(arg, -1.0, 1.0)
    theta = np.arcsin(arg)
    
    a = Gw[0,:]/Glen
    b = -Gw[1,:]/Glen
    c = (np.cos(2*theta)-1)/np.sqrt(2*(1-np.cos(2*theta)))
    d = a**2 + b**2
    sqD = d - c**2
    omega_all = np.zeros((Gw.shape[1],2))
    for i in range(omega_all.shape[0]):
        omega_all[i,:] = find_omega(a[i], b[i], c[i], d[i], sqD[i])
    if rot_start < 0:
        omega_all[omega_all > (2*np.pi + np.deg2rad(rot_start))] -= 2*np.pi # bring the omega solution from [0, 2*pi] to [rot_start, 2*pi+rot_start]
    
    if verbose >= 2:
        logging.debug('Investigating {} possible omega angle solutions ...'.format(omega_all.shape))
        logging.debug('Omega angle range: [{}, {}]'.format(np.rad2deg(np.nanmin(omega_all)), np.rad2deg(np.nanmax(omega_all))))

    i = 0
    for ii in range(omega_all.shape[0]):
        for jj in range(2):
            i += 1
            omega = omega_all[ii,jj]
            rot = np.rad2deg(omega)
            if rot >= rot_start and rot < rot_end - rot_step / 2:
                dety, detz, dety_mm, detz_mm, Gt, dty, HitDetFlag = forward_det_pos_with_dty(pos, omega, Gw[:, ii], theta[ii], p, y0)
                if HitDetFlag == True:
                    Nr_simu += 1
                fwd.append([rot, hkls[ii,:], np.rad2deg(theta[ii])*2, Gt, dety, detz, dety_mm, detz_mm, dty, HitDetFlag])

    if verbose >= 1:
        logging.info('Done! {} peaks expected on the detector by investigating {}*2 hkl reflections for rotation angle range between {} and {} degrees'.format(Nr_simu, hkls.shape[0], rot_start, rot_end))
    if verbose >= 2:
        logging.debug('fwd list contains: [rot in degrees, hkl, 2-theta in degrees, Gt, dety, detz, dety_mm, detz_mm, HitDetFlag]')
    return fwd, Nr_simu
    
# def fwd_recon_G(dset_file, phase_str, cf_strong = None, cf_4d_flag = False, cf_strong_frac = 0.99, cf_strong_dstol = 0.004, tol_angle = 2.5, DS = None, sample_mask_file = None, phase_id = 0,
#                 voxel_size = None, dsmax = None, y0 = 0, tol_pixel = 0.5, thres_comp_frac = 0.2, OR = None, chunk_size_for_recon = 512, minComp = 0.7, maxComp = 1.0, intensity_drop_off = 0.99,
#                 bunch_size = 50, merge_flag = False, min_misori = 3.0, OR_nr = 8, OR_gridsize = 0.002, max_grid_dim = 2e9, chunk_size = 50, sparse_cuda_dict = None, cuda_peakfile = 'sparse_cuda.h5',
#                 max_points_per_iter = 500, plot_flag = False, verbose=0):
#     """
#     Iteratively testing top G-vector matched orientations by computing completeness for their local sampled orientations
#     The number of iterations should be np.ceil(Nr_to_select / bunch_size)+1, where Nr_to_select is the number of candidates with completeness value in between minComp and maxComp
#     calls cuda code in cuda_forward_comp.py
#     Args:
#         dset_file (str): dataset file name
#         phase_str (str): phase name
#         cf_strong (class): ImageD11 column file [object], can input cf_2d, cf_4d, preferrably followed by filtering based on ds, dsmax and intensity
#         cf_4d_flag (bool): True for using cf_4d; False for using cf_2d
#         cf_strong_frac (float): accumulated fraction of peak intensities for filtering [-]
#         cf_strong_dstol (float): ds tolerance around theoritical ds values for filtering [angstrom^-1]
#         tol_angle (float): angle tolerance to say "matched" for G-vectors, 2.5 degrees by default [deg]
#         DS (dict): dictionary grain map, contain 'U', 'B', 'labels', 'completeness', 'intensity'
#         sample_mask_file (str): Sample mask filename excluding the analysis path, default looking for sample_mask.edf
#         phase_id (int): 0, 1, 2, empty is -1
#         voxel_size (float): voxel size for reconstruction, default is the same as ds.ystep [um]
#         dsmax (float): maximum d-start [angstrom^-1]
#         y0 (float): shift of center-of-rotation in microns
#         tol_pixel (float): tolerance for pixel position difference to be accepted as matched
#         thres_comp_frac (float): fraction of completeness voxels to find the critical completeness value, 0.2 by default
#         OR (dict): orientation list
#         chunk_size_for_recon (int): chunk size of orientations calling cuda_forward_comp.ds_fwd_voxel, 1024 maximum
#         minComp (float): minimum completeness value measured by number of matched G-vectors, 0.7 by default
#         maxComp (float): maximum completeness value where you would like to skip testing, note that it has different meaning compared to fwd_recon, 1.0 by default
#         intensity_drop_off (float): intensity drop-off value to control the indexing together with the completeness,
#                                     default is 0.99 meaning this parameter does little role in indexing because two small value would result in missing reconstructing grains
#         bunch_size (int): number of orientation candidates as 1 bunch
#         merge_flag (bool): flag for merging voxels with similar orientation to update grain labels
#         min_misori (float): minimum misorientation to identify different grains [deg]
#         OR_nr (int): nr input for ori_local_sampling, 8 by default to give 730 orientations
#         OR_gridsize (float): gridsize input for ori_local_sampling, 0.001 by default
#         max_grid_dim (int): maximum grid dimension 0, e.g. Maximum grid dimensions: 2147483647, 65535, 65535 for 48 GB A40 GPU
#         chunk_size (int): chunk size for reading sparse pixels file
#         sparse_cuda_dict (dict): sparse cuda peaks dictionary containing rows, cols, intensities, nnzs, nnzs_sum, dty_indices, dtys, rots, nr_rot_per_dty
#         cuda_peakfile (str): cuda peaks filename excluding the analysis path
#         max_points_per_iter (int): maximum number of seed points allowed for each iteration
#         plot_flag (bool): flag to plot the DS grain map
#         verbose (int): 0, 1 or 2, verbose level
#     Returns:
#         DS (dict): reconstructed grain map, contain 'U', 'B', 'labels', 'completeness', 'intensity', 'nuniq', 'ipf_x', 'ipf_y', 'ipf_z', 'phase_ids', 'UB', 'UBI', 'unitcell'
#     """
#     assert maxComp > minComp, "The input must fulfill: maxComp > minComp"
#     ds = ImageD11.sinograms.dataset.load(dset_file)
#     if verbose >= 2:
#         logging.info('Loading par file:')
#         logging.info(ds.parfile)
#     pars = ImageD11.parameters.read_par_file(ds.parfile)
#     p = pars_conversion.convert_ImageD11pars2p(pars)
#     # load phases from parameter file
#     ds.phases = ds.get_phases_from_disk()
#     ds.phases.unitcells
#     ucell = ds.phases.unitcells[phase_str]
#     crystal_system = cuda_forward_calc.get_crystal_system_from_spacegroup(ucell.spacegroup)
#     if voxel_size is None:
#         voxel_size = ds.ystep     # [um/pixel]
#     if verbose >= 2:
#         logging.info("The voxel size of the reconstruction will be {} um".format(voxel_size))
    
#     # load the mask
#     if sample_mask_file is None:
#         sample_mask_file = os.path.join(ds.analysispath, 'sample_mask.edf') # make sure it is an absolute path
#     elif not os.path.isabs(sample_mask_file):
#         sample_mask_file = os.path.join(ds.analysispath, sample_mask_file) # make sure it is an absolute path
#     if verbose >= 0:
#         logging.info("Loading sample mask from {}".format(sample_mask_file))
#     # read sample mask and estimate the sample maximum radius
#     mask = fabio.open(sample_mask_file).data
#     mask_ind = np.argwhere(mask)
#     Rmax = voxel_size/1000*np.sqrt(np.sum((np.max(mask_ind, axis=0) - np.min(mask_ind, axis=0))**2))/2 # sample radius [mm] 

#     # automatically to load the last *DS.h5
#     if DS is None:
#         DS_tempG_file = os.path.join(ds.analysispath, 'DS_tempG_{}.h5'.format(phase_str))
#         if os.path.exists(DS_tempG_file):
#             DS = io.read_h5_file(DS_tempG_file)
#             print("{} has been loaded as starting point ...".format(DS_tempG_file))
#         else:
#             print("{} not found; Start from scratch ...".format(DS_tempG_file))
#     else:
#         print("Note: I did not check any existing *DS_tempG.h5 for autoloading because I will use the input DS to start")
    
#     if DS is not None:
#         # also update voxel_lis columns corresponding to completeness and int_hit
#         assert 'completeness' in DS.keys(), "DS keys must contain completeness"
#         assert 'intensity' in DS.keys(), "DS keys must contain intensity"

#     # estimate ds_max
#     ttheta = np.arctan(np.sqrt((p['detysize']/2*p['pixelysize'])**2 + (p['detzsize']/2*p['pixelzsize'])**2) / p['Lsam2det']) # maximum two-theta [rad]    
#     if dsmax is None:
#         dsmax = 2*np.sin(ttheta/2)/p['wavelength']
#     if verbose >= 2:
#         logging.info("Got crystal_system of {} for {}".format(crystal_system, phase_str))
#         logging.info("Estimated maximum two-theta = {} deg, I will use dsmax = {} A^-1".format(np.degrees(ttheta), dsmax))
#         logging.info('Loading hkl from {} unitcell'.format(phase_str))

#     # load and filter cf_2d
#     if cf_strong is None:
#         if cf_4d_flag:
#             cf = ds.get_cf_4d()
#         else:
#             cf = ds.get_cf_2d()
#         ds.update_colfile_pars(cf)
#         cf_strong = select_ring_peaks_by_intensity(cf, frac=cf_strong_frac, dsmax=dsmax+1*cf_strong_dstol, dstol=cf_strong_dstol, ucell=ucell, doplot=None)
        
#     # read sparse file and convert to cuda-compatible peaks
#     if sparse_cuda_dict is None:
#         sparse_cuda_dict = cuda_forward_comp.auto_load_sparse_cuda(ds, cuda_peakfile=cuda_peakfile, chunk_size=chunk_size, verbose=verbose)
    
#     # generate global OR
#     if OR is None:
#         OR = ori_discretize_mtex(ucell.spacegroup, plot_flag=False, verbose=verbose)
#     if verbose >= 2:
#         logging.info("Number of global discretized orientations is {} for space group no. {}, crystal system of {}".format(OR['len'], ucell.spacegroup, crystal_system))

#     # estimate number of grains
#     _, hkls = forward_model.get_hkls(ucell, dsmax = dsmax, verbose = verbose)
#     print("Estimated number of grains: {} if you input cf_2d_strong; {} if you input cf_4d_strong".format(cf_strong.nrows/(hkls.shape[0]*ds.dty.shape[0]), cf_strong.nrows/(hkls.shape[0])))
    
#     # iterative reconstruction by testing local sampled orientations around top candidates ranked by their matched G vectors with cf g-vectors
#     # fwd_Gt (numpy array): completeness array, N*14 [Nr_simu, Nr_inter, Completeness, int_hit, ang_sum, U orientations containing 9 elements]
#     fwd_Gt_match, ind_sort = fwd_Gt_match_for_one_position(dset_file, phase_str, cf_strong, OR['U'], pos = None, dsmax = dsmax, y0 = y0, ang_threshold = tol_angle,
#                                                            max_grid_dim = max_grid_dim, plot_flag = plot_flag, verbose=verbose)
#     if verbose >= 0:
#         completeness_values = [0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85]
#         Nr_above = []
#         for c in completeness_values:
#             Nr_above.append(np.where(fwd_Gt_match[:,2]>c)[0].shape[0])
#         print("Number of G-vector match orientations with completeness values > {} are {}, respectively.".format(completeness_values, Nr_above))
#         if Nr_above[-1] > 2000:
#             logging.warning("It is suspicious to have {} matched orientation with completeness > {}, maybe filtering cf_strong with stricter criteria?".format(Nr_above[-1], completeness_values[-1]))

#     Nr_to_select = np.where(fwd_Gt_match[:,2]>minComp)[0].shape[0]
#     print("Found {} candidates initially with minComp > {}".format(Nr_to_select, minComp))
#     if Nr_to_select == 0:
#         raise RuntimeError("No candidate is found with minComp > {}; Maybe decrease minComp to retry?".format(minComp))

#     U_sorted = OR['U'][ind_sort,:,:]
#     if maxComp < 1:
#         # find the first indice of the candidate, if you want to continue from the last time indexing
#         indices = np.where(fwd_Gt_match[:,2] <= maxComp)[0]
#         first_index = indices[0] if len(indices) > 0 else 0
#         # select the U_match candidates
#         U_match = U_sorted[first_index:Nr_to_select, :, :]
#         print("Found {} candidates available now with completeness in between [{}, {}]".format(U_match.shape[0], minComp, maxComp))
#     else:
#         U_match = U_sorted[0:Nr_to_select, :, :]

#     # iterative reconstruction
#     run_times = []
#     Nr_bunch = int(np.ceil(U_match.shape[0] / bunch_size))
#     print("I am going to test {} bunches of top orientations with each bunch containing {} orientations".format(Nr_bunch, bunch_size))
#     if Nr_bunch > 10:
#         print("{} bunches are too much".format(Nr_bunch))
#         Nr_bunch = 10
#         print("I will only test {} bunches to save computation time".format(Nr_bunch))
#     for j in range(Nr_bunch):
#         start = time.perf_counter()
#         # generate candidates
#         start_idx = j * bunch_size
#         end_idx = min((j + 1) * bunch_size, U_match.shape[0])
#         U_candidates = U_match[start_idx:end_idx,:,:]
#         OR_all_candidates = ori_local_sampling_for_U_list(U_candidates, nr=OR_nr, gridsize=OR_gridsize)
    
#         nr_Us = OR_all_candidates['len']
#         max_iter = int(np.ceil(nr_Us / chunk_size_for_recon))
#         if verbose >= 0:
#             logging.info("Computing bunch no. {} / {} with a bunch size of {}, with {} local sampled orientations in total.".format(j, Nr_bunch, bunch_size, nr_Us))
#         for k in range(max_iter):
#             start_idx = k * chunk_size_for_recon
#             end_idx = min((k + 1) * chunk_size_for_recon, nr_Us)
#             Us_test = OR_all_candidates['U'][start_idx:end_idx,:,:]
#             DS, fwd_voxel = cuda_forward_comp.ds_fwd_voxel(dset_file, phase_str, Us_test, DS=DS, dsmax = dsmax, tol_pixel=tol_pixel,
#                                                            intensity_drop_off=intensity_drop_off, sample_mask_file = sample_mask_file,verbose=verbose)
#         if verbose >= 0:
#             ind_mask = np.where(DS['mask'])
#             comp_values = DS['completeness'][ind_mask]
#             if comp_values.size > 0:
#                 comp_loss = (comp_values.size - np.sum(comp_values)) / comp_values.size
#                 logging.info("*********************************** comp_loss = {} *********************************************".format(comp_loss))
        
#         # save temporary output
#         end = time.perf_counter()
#         run_times.append(end-start)
#         logging.info("Total execution time: {:.4f} seconds for bunch no. {}".format(end - start, j))
#         try:
#             _, DS = convert_DS2tensor_map(DS, ucell, phase_id=phase_id, voxel_size = voxel_size, merge_flag=merge_flag, min_misori=min_misori, plot_flag=plot_flag)            
#         except Exception as e:
#             print("Failed to save temporary result: {}".format(e))
#         try:
#             outname = os.path.join(ds.analysispath, 'DS_tempG_{}.h5'.format(phase_str))
#             io.delete_file_if_exists(outname)
#             with h5py.File(outname, 'w') as hout:
#                 for key, value in DS.items():
#                     if not isinstance(value, dict):
#                         hout.create_dataset(key, data = value)
#                 hout.create_dataset('recon_para/minComp', data = minComp)
#                 hout.create_dataset('recon_para/maxComp', data = maxComp)
#                 hout.create_dataset('recon_para/run_time_in_seconds', data = end-start)
#                 hout.create_dataset('recon_para/y0', data = y0)
#                 hout.create_dataset('recon_para/phase_str', data=phase_str.encode('utf-8'))
#                 hout.create_dataset('recon_para/dsmax', data = dsmax)
#             print('Done with saving DS to a temporary file: {}'.format(outname))
#         except Exception as e:
#             print("Failed to save temporary result: {}".format(e))

#     # try the last run by putting seeding points in the region constituting the lowest thres_comp_frac of total voxels
#     try:
#         DS = fwd_recon_last_run(dset_file, phase_str, DS=DS, thres_comp_frac = thres_comp_frac, sample_mask_file = sample_mask_file, phase_id = phase_id, voxel_size = voxel_size, dsmax = dsmax,
#                             y0 = y0, tol_pixel = tol_pixel, OR = OR, dmin = 5, minComp = minComp, chunk_size_for_recon = chunk_size_for_recon, max_points_per_iter = max_points_per_iter,
#                             intensity_drop_off = intensity_drop_off, Nr_to_select = Nr_to_select, merge_flag = merge_flag, min_misori = min_misori, OR_nr = OR_nr, OR_gridsize = OR_gridsize,
#                             max_grid_dim = max_grid_dim, chunk_size = chunk_size, sparse_cuda_dict = sparse_cuda_dict, cuda_peakfile = cuda_peakfile, plot_flag = plot_flag, verbose=verbose)
#     except Exception as e:
#         print("Failed to try the last run: {}".format(e))
        
#     # save the final output
#     try:
#         tensor_map, DS = convert_DS2tensor_map(DS, ucell, phase_id=phase_id, voxel_size = voxel_size, merge_flag=merge_flag, min_misori=min_misori, plot_flag=plot_flag)
#         h5name_tensor_map = os.path.join(ds.analysispath, ds.dsname + '_fwdG_tmap_' + phase_str + '.h5')
#         h5name_DS = os.path.join(ds.analysispath, ds.dsname + '_fwdG_DS.h5')
        
#         # save tensor_map
#         io.delete_file_if_exists(h5name_tensor_map)
#         tensor_map.to_h5(h5name_tensor_map)
#         print("...now saved")
        
#         # save DS
#         io.delete_file_if_exists(h5name_DS)
#         with h5py.File(h5name_DS, 'w') as hout:
#             for key, value in DS.items():
#                 if not isinstance(value, dict):
#                     hout.create_dataset(key, data = value)
#             hout.create_dataset('recon_para/minComp', data = minComp)
#             hout.create_dataset('recon_para/maxComp', data = maxComp)
#             hout.create_dataset('recon_para/run_time_in_seconds', data = np.sum(run_times))
#             hout.create_dataset('recon_para/y0', data = y0)
#             hout.create_dataset('recon_para/phase_str', data=phase_str.encode('utf-8'))
#             hout.create_dataset('recon_para/dsmax', data = dsmax)
#         print("...now saved")
#     except Exception as e:
#         print("Failed to convert and save: {}".format(e))
#     return DS