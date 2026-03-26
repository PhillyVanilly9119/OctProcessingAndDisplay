"""
philipp.matten@gmail.com

"""

import os
import h5py
import glob
import numpy as np
from tqdm import tqdm
from natsort import natsorted
import matplotlib.pyplot as plt


def compress_and_save_to_hdf5(volume: np.array, file_path_saving: str) -> None:
    """
    Compresses the given volume data and saves it to an HDF5 file.

    Args:
        volume: The volume data to be compressed and saved.
        file_path_saving: The file path where the compressed data will be saved.

    Returns:
        None
    """
    # Create an HDF5 file for writing
    file_path_hdf5_saving = file_path_saving[:-4] + ".hdf5"
    with h5py.File(file_path_hdf5_saving, 'w') as hf:
        # Create dataset name
        dataset_name = "oct_volume_" + os.path.basename(file_path_saving).split("_")[1]
        # Compress the data using gzip compression and save it to the dataset
        hf.create_dataset(dataset_name, data=volume, compression='gzip', compression_opts=4)
        print(f"[INFO:] Done saving {dataset_name} in {file_path_hdf5_saving}")
    if os.path.isfile(file_path_hdf5_saving):
        os.remove(file_path_saving)
        

def load_entire_volume_from_binary(path: str, dims: tuple, dtype: np.dtype=np.uint8) -> np.array:
    """
    Load an entire volume from a binary file.

    Args:
        path (str): The path to the binary file.
        dims (tuple): The dimensions of the volume.
        dtype (np.dtype, optional): The data type of the volume. Defaults to np.uint8.

    Returns:
        np.array: The loaded volume as a NumPy array.
    """
    with open(path, 'rb') as f:
        vol = np.fromfile(f, dtype=dtype).reshape(dims)
    return vol


def stack_n_numpy_arrays(file_list: str, dims: tuple) -> np.array:
    """
    Stack multiple numpy arrays from a list of files into a single list.

    Args:
        file_list (str): A list of file paths.
        dims (tuple): The dimensions of the numpy arrays.

    Returns:
        list: A list containing the stacked numpy arrays.

    """
    # Initialize an empty list to hold the arrays
    stacked_arrays = []
    # Iterate through the arrays and add them to the list
    for file in file_list:
        with open(file, 'r') as f:
            volume = np.fromfile(f, dtype=np.uint8)
            volume = volume.reshape(dims)
            stacked_arrays.append(volume)
    return stacked_arrays


def run() -> None:
    """
    Compresses and saves OCT volumes to HDF5 format.
    
    This function takes a list of directories containing OCT volumes in binary format (*.bin),
    compresses each volume, and saves it in HDF5 format. The compressed volumes replace the original
    binary files.
    """
    
    main_file_dirs = [
        r"D:\Frankeneye\0\NaCl_10Perc",
        r"D:\Frankeneye\0\PBSt",
        r"D:\Frankeneye\0\Water"
    ]
    
    # create list of all *.bin volumes that are to be compressed and replaced
    for b_file in main_file_dirs:
        files = glob.glob(b_file + "/*.bin")
        files = natsorted(files)
        for file in tqdm(files):
            volume = load_entire_volume_from_binary(file, (2700,700,700))
            compress_and_save_to_hdf5(volume, file)


if __name__ == "__main__":
    run()
