import jax
import numpy as np
import yaml
from cosmic_toolbox import logger

import os
import re
import time

LOGGER = logger.get_logger(__name__)


def rel2realpath(rel_path):
    """
    Simple helper function to change the relative path to a real path
    on user's computer.

    :param rel_path: the relative path to a file in a directory

    :return: a real full-path to the file to be read in
    """
    path2script = os.path.dirname(os.path.abspath(__file__))

    # Change the relative path to a real path and resolve the symbolic links
    real_path = os.path.realpath(os.path.join(path2script, rel_path))

    return real_path


def load_config(config_path):
    """
    Load the configuration file from the given path.

    :param config_path: the path to the configuration file

    :return: the configuration file loaded as a dictionary
    """
    # Change the relative path to a real path
    config_path = rel2realpath(config_path)

    # Load the configuration file
    with open(config_path) as f:
        config_loaded = yaml.safe_load(f)

    return config_loaded


# def get_specinds(spec):
#     """
#     Get the indices of the spectra from the given string.

#     :param spec: the string containing the spectra indices

#     :return: the indices of the individual spectra
#     """
#     numb = re.findall(r"\d+", spec)

#     if not numb:  # i.e. no shear bins
#         specind_1, specind_2 = spec[0], spec[1]
#     elif len(numb[0]) == 1:  # i.e. only one shear bin
#         specind_1, specind_2 = spec[0], spec[1] + numb[0][0]
#     else:  # i.e. two shear bins
#         specind_1, specind_2 = spec[0] + numb[0][0], spec[1] + numb[0][1]

#     return specind_1, specind_2


def get_specinds(spec):
    """
    Get indices from the given string, treating 'ka' as a single chunk
    and applying standard digit handling:
        - No digits: return chunk[0], chunk[1].
        - One digit: append it to the second chunk.
        - Multiple digits: attach the first digit to chunk[0], the second to chunk[1].
    """
    # Collect only letters from the input
    letters_only = re.sub(r"\d+", "", spec)
    # Group 'ka' as a chunk, or else take a single character
    chunks = re.findall(r"(?:ka|.)", letters_only)
    # Extract any digits (e.g., ["12", "34", ...])
    numb = re.findall(r"\d+", spec)

    # Safely grab up to two chunks
    chunk_1 = chunks[0] if len(chunks) > 0 else ""
    chunk_2 = chunks[1] if len(chunks) > 1 else ""

    # Apply digit logic
    if not numb:
        # No digits found
        return chunk_1, chunk_2
    elif len(numb[0]) == 1:
        # One digit (append to second chunk)
        return chunk_1, chunk_2 + numb[0]
    else:
        # Multiple digits: attach first to chunk_1, second to chunk_2
        return chunk_1 + numb[0][0], chunk_2 + numb[0][1]


def update_npz_file(file_path, update_dict):
    """
    Update an existing npz file with new data.

    Parameters:
    file_path (str): Path to the npz file to be updated.
    update_dict (dict): Dictionary with data to update. Keys are the names of
                        the arrays.
    """
    # Load the existing data
    data = np.load(file_path)
    data_dict = {key: data[key] for key in data}

    # Update with new data
    data_dict.update(update_dict)

    return data_dict


# output related functions
def check_and_load_npz_file(scratch_directory, index, prefix="cls"):
    """
    Wait for an NPZ file to exist and then load it.

    :param scratch_directory: the directory where the NPZ file is stored
    :param index: the index of the NPZ file

    :return: the loaded NPZ file
    """

    npz_file_path = f"{scratch_directory}/{prefix}_{index}.npz"

    # see if the file exists, if not wait 30s and check again if still not then

    if not os.path.isfile(npz_file_path):
        LOGGER.info(f"Waiting for file: {npz_file_path}")
        time.sleep(15)
        if not os.path.isfile(npz_file_path):
            LOGGER.error(f"File: {npz_file_path} does not exist")
            raise FileNotFoundError(f"File: {npz_file_path} does not exist")
        else:
            LOGGER.info(f"File: {npz_file_path} exists now")

    return np.load(npz_file_path)


def ensure_dataset_exists(
    f, spec, num_reals, n_bin=None, dtype=np.float64, compression="lzf"
):
    """
    Ensure that the HDF5 dataset exists, creating it if necessary.

    :param f: the HDF5 file object
    :param spec: the name of the dataset
    :param num_reals: the number of realizations
    :param n_bin: the number of bins
    :param dtype: the datatype of the dataset
    :param compression: the compression algorithm to use

    :return: None
    """
    if spec not in f:
        if num_reals is not None:
            shape = (num_reals, n_bin)
            maxshape = (None, None)  # Allow dataset to grow indefinitely
        else:
            shape = (n_bin,)
            maxshape = (None,)
        f.create_dataset(
            name=spec,
            shape=shape,
            maxshape=maxshape,
            dtype=dtype,
            compression=compression,
        )
    else:
        LOGGER.info(f"Dataset {spec} already exists.")


def save_data_to_hdf5(f, spec, data, index):
    """Save the data to the specified index of the dataset."""
    try:
        if index is not None:
            f[spec][index] = data
        else:
            f[spec][:] = data
    except Exception as e:
        LOGGER.error(f"Error saving data for {spec} at index {index}: {e}")


def get_spin(maps):
    """
    Simply use the number of maps in the list passed to determine the spin of
    the fields.

    :param maps: a list of maps

    :return: spin value of maps
    """
    print("length of maps", len(maps))

    if len(maps) == 1:
        spin = 0

    elif len(maps) == 2:
        spin = 2

    else:
        raise ValueError("Pass either spin 0 or spin 2 maps.")

    return spin


def check_specind_exists(specind):
    """
    Check if the given specind exists in the pipeline.
    """
    specind_list = [
        "t",
        "k",
        "e",
        "g1",
        "g2",
        "g3",
        "g4",
        "g5",
        "c",
        "l",
        "d1",
        "d2",
        "d3",
        "d4",
        "ka",
    ]
    if specind not in specind_list:
        raise ValueError(
            f"Invalid specind: {specind}, the available specinds currently "
            f"implemented are: {specind_list}"
        )


def get_compression_vecs_moped(derivative_dict, params, inv_cov, ad=False):
    """
    This function computes the MOPED compression vectors given some inputs.

    :param derivative_dict: dictionary of derivative values of Cl with respect
                            to each parameter
    :param params: parameters that are input to the theory code calculation
    :inv_cov: best estimate of the inverse covariance matrix of the

    :return: dictionary of compression vectors for each of the input parameters
    """

    compression_vecs = {}

    for i, param in enumerate(params):
        dCl = derivative_dict[param]
        dCl = np.array(dCl)  # convert to numpy array
        num = inv_cov.dot(dCl)
        denom_sq = dCl.dot(inv_cov.dot(dCl))

        if i == 0:
            compression_vecs[param] = num / np.sqrt(denom_sq)

        else:
            num_sum = 0
            denom_sum = 0
            for q in range(i):
                p_q = params[q]
                num_sum += dCl.dot(compression_vecs[p_q]) * compression_vecs[p_q]
                denom_sum += (dCl.dot(compression_vecs[p_q])) ** 2

            compression_vecs[param] = (num - num_sum) / np.sqrt(denom_sq - denom_sum)

    return compression_vecs


def create_derivative_dict(func, params, paramnames):
    """
    Given an input JAX function, create a dictionary of derivates at the input
    fiducial parameters.

    :param func: JAX function
    :param params: input parameters
    """

    derivative_func = jax.jacfwd(func)
    derivative_dict = {}

    jacobian = derivative_func(params)

    for param in paramnames:
        derivative_dict[param] = jacobian[:, 0, 0, paramnames.index(param)]

    return derivative_dict


# =============================================================================
# Galaxy Bias Rescaling Configuration
# =============================================================================

def build_galaxy_bias_config(spectra_list, pipeline_config):
    """Build galaxy bias rescaling configuration from spectra list and pipeline config.
    
    This function parses the spectra list to identify which spectra require bias
    rescaling and determines their positions in the output vector using the number
    of bins from the pipeline config.
    
    Bias rescaling types:
    - Auto-correlations (dd_ii, gg_ii): scale as b_i^2 (quadratic)
    - Galaxy cross-correlations (kad_i, td_i, kag_i, tg_i, etc.): scale as b_i (linear)
    - Lensing auto/cross (kaka, kk, etc.): no bias rescaling needed
    
    Args:
        spectra_list: List of spectrum names in order (e.g., ['dd_11', 'kad_1', 'kaka'])
        pipeline_config: Dictionary with analysis_setup containing per-spectrum n_bin values
    
    Returns:
        Dictionary with keys:
        - 'enabled': bool, whether bias rescaling is active
        - 'spectra': list of spectrum names used to build this config
        - 'linear': list of (start_idx, end_idx, bias_param_name) for linear scaling
        - 'quadratic': list of (start_idx, end_idx, bias_param_name) for quadratic scaling
        Returns None if no bias spectra are found.
    
    Example:
        >>> config = load_config('config_fiducial.yaml')
        >>> spectra = ['dd_11', 'dd_22', 'kad_1', 'kad_2', 'kaka']
        >>> bias_config = build_galaxy_bias_config(spectra, config)
        >>> # bias_config['quadratic'] = [(0, 5, 'bias_d1'), (5, 10, 'bias_d2')]
        >>> # bias_config['linear'] = [(10, 15, 'bias_d1'), (15, 20, 'bias_d2')]
    """
    if spectra_list is None or len(spectra_list) == 0:
        return None
    
    setup = pipeline_config.get('analysis_setup', {})
    
    quadratic_ranges = []  # Auto-spectra: scale as b_i^2
    linear_ranges = []     # Cross-spectra: scale as b_i
    
    current_idx = 0
    
    for spec in spectra_list:
        spec_lower = spec.lower()
        
        # Get number of bins for this spectrum from config
        n_bin_key = f"{spec_lower}_n_bin"
        n_bin = setup.get(n_bin_key)
        
        if n_bin is None:
            LOGGER.warning(f"No n_bin found for spectrum '{spec}' (key: {n_bin_key}), skipping")
            continue
        
        start_idx = current_idx
        end_idx = current_idx + n_bin
        
        # Determine bias scaling type based on spectrum name
        bias_param = _get_bias_param_for_spectrum(spec_lower)
        
        if bias_param is not None:
            scaling_type = _get_scaling_type(spec_lower)
            
            if scaling_type == 'quadratic':
                quadratic_ranges.append((start_idx, end_idx, bias_param))
            elif scaling_type == 'linear':
                linear_ranges.append((start_idx, end_idx, bias_param))
        
        current_idx = end_idx
    
    if not quadratic_ranges and not linear_ranges:
        return None
    
    return {
        'enabled': True,
        'spectra': list(spectra_list),
        'linear': linear_ranges,
        'quadratic': quadratic_ranges,
    }


def _get_bias_param_for_spectrum(spec):
    """Extract the bias parameter name for a given spectrum.
    
    Args:
        spec: Spectrum name (lowercase), e.g., 'dd_11', 'kad_1', 'gg_12'
    
    Returns:
        Bias parameter name (e.g., 'bias_d1') or None if no bias needed.
    """
    # DESI LRG auto-correlations: dd_11, dd_22, dd_33, dd_44
    if spec.startswith('dd_'):
        try:
            bin_num = int(spec.split('_')[1][0])
            return f"bias_d{bin_num}"
        except (ValueError, IndexError):
            return None
    
    # ACT lensing x DESI cross-correlations: kad_1, kad_2, ...
    if spec.startswith('kad_'):
        try:
            bin_num = int(spec.split('_')[1])
            return f"bias_d{bin_num}"
        except (ValueError, IndexError):
            return None
    
    # CMB temperature x DESI cross-correlations: td_1, td_2, ...
    if spec.startswith('td_'):
        try:
            bin_num = int(spec.split('_')[1])
            return f"bias_d{bin_num}"
        except (ValueError, IndexError):
            return None
    
    # KiDS weak lensing auto-correlations: gg_11, gg_22, ...
    if spec.startswith('gg_'):
        try:
            bins = spec.split('_')[1]
            if len(bins) >= 2 and bins[0] == bins[1]:  # Auto-correlation
                bin_num = int(bins[0])
                return f"bias_g{bin_num}"
        except (ValueError, IndexError):
            return None
    
    # CMB lensing x galaxy cross-correlations: kg_1, kg_2, ...
    if spec.startswith('kg_') or spec.startswith('kag_'):
        try:
            bin_num = int(spec.split('_')[1])
            return f"bias_g{bin_num}"
        except (ValueError, IndexError):
            return None
    
    # CMB temperature x galaxy cross-correlations: tg_1, tg_2, ...
    if spec.startswith('tg_'):
        try:
            bin_num = int(spec.split('_')[1])
            return f"bias_g{bin_num}"
        except (ValueError, IndexError):
            return None
    
    # Clustering auto-correlations: ll, cc
    if spec in ('ll', 'cc'):
        return f"bias_{spec[0]}"
    
    # Clustering cross with lensing: lg_i, cg_i
    if spec.startswith('lg_') or spec.startswith('cg_'):
        try:
            bin_num = int(spec.split('_')[1])
            return f"bias_g{bin_num}"
        except (ValueError, IndexError):
            return None
    
    # No bias for lensing-only spectra: kaka, kk, lk, ck, etc.
    return None


def _get_scaling_type(spec):
    """Determine the bias scaling type for a spectrum.
    
    Args:
        spec: Spectrum name (lowercase)
    
    Returns:
        'quadratic' for auto-correlations, 'linear' for cross-correlations, None otherwise.
    """
    # Auto-correlations scale as b^2
    if spec.startswith('dd_'):
        return 'quadratic'
    if spec.startswith('gg_'):
        bins = spec.split('_')[1]
        if len(bins) >= 2 and bins[0] == bins[1]:
            return 'quadratic'
        # Cross-bins in gg would need both biases, skip for now
        return None
    if spec in ('ll', 'cc'):
        return 'quadratic'
    
    # Cross-correlations scale as b
    if spec.startswith(('kad_', 'td_', 'kg_', 'kag_', 'tg_', 'lg_', 'cg_')):
        return 'linear'
    
    return None


def _spectrum_sort_key(spec):
    """Custom sort key for spectra to maintain consistent ordering.
    
    Ordering priority:
    1. Auto-correlations (dd_ii, gg_ii, kaka, kk, etc.) sorted by bin number
    2. Cross-correlations (kad_i, td_i, etc.) sorted by type then bin number
    3. Other spectra alphabetically
    """
    spec_lower = spec.lower()
    
    # Group 1: Galaxy auto-correlations (dd_ii, gg_ii)
    if spec_lower.startswith('dd_'):
        try:
            bin_num = int(spec_lower.split('_')[1])
            return (0, 0, bin_num, spec)
        except (ValueError, IndexError):
            return (0, 0, 99, spec)
    
    if spec_lower.startswith('gg_'):
        try:
            bins = spec_lower.split('_')[1]
            # Auto vs cross within gg
            if len(bins) >= 2 and bins[0] == bins[1]:
                return (0, 1, int(bins[0]), spec)
            return (0, 2, int(bins), spec)  # gg cross
        except (ValueError, IndexError):
            return (0, 1, 99, spec)
    
    # Group 2: Lensing auto-correlations
    if spec_lower in ('kaka', 'kk', 'll', 'cc'):
        order = {'kaka': 0, 'kk': 1, 'll': 2, 'cc': 3}
        return (1, order.get(spec_lower, 99), 0, spec)
    
    # Group 3: Galaxy-lensing cross-correlations (kad_i, kag_i, kg_i)
    if spec_lower.startswith('kad_'):
        try:
            bin_num = int(spec_lower.split('_')[1])
            return (2, 0, bin_num, spec)
        except (ValueError, IndexError):
            return (2, 0, 99, spec)
    
    if spec_lower.startswith(('kag_', 'kg_')):
        try:
            bin_num = int(spec_lower.split('_')[1])
            return (2, 1, bin_num, spec)
        except (ValueError, IndexError):
            return (2, 1, 99, spec)
    
    # Group 4: Temperature cross-correlations (td_i, tg_i, kat)
    if spec_lower.startswith('td_'):
        try:
            bin_num = int(spec_lower.split('_')[1])
            return (3, 0, bin_num, spec)
        except (ValueError, IndexError):
            return (3, 0, 99, spec)
    
    if spec_lower.startswith('tg_'):
        try:
            bin_num = int(spec_lower.split('_')[1])
            return (3, 1, bin_num, spec)
        except (ValueError, IndexError):
            return (3, 1, 99, spec)
    
    if spec_lower == 'kat':
        return (3, 2, 0, spec)
    
    # Group 5: Other spectra
    return (99, 0, 0, spec)


def get_spectra_from_config(pipeline_config, spectra_key):
    """Get ordered list of spectra from a pipeline config.
    
    Spectra are sorted in a meaningful order: autos first (by bin),
    then lensing autos, then crosses (by type and bin).
    
    Args:
        pipeline_config: Dictionary with analysis_setup
        spectra_key: Key in analysis_setup (e.g., 'cmb_lensing_act_cross_desi_with_auto')
    
    Returns:
        List of spectrum names in consistent, meaningful order.
    """
    setup = pipeline_config.get('analysis_setup', {})
    spectra_set = setup.get(spectra_key, set())
    
    if isinstance(spectra_set, set):
        return sorted(list(spectra_set), key=_spectrum_sort_key)
    return sorted(list(spectra_set), key=_spectrum_sort_key)
