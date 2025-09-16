""" This module compares the walltime of NumPy (on CPU) and CuPy (on GPU) for calculating the 
logarithmic determinant of a random array (size 2GB). The speedup factor NumPy/CuPy is calculated 
as well. No input required. """

import time
import numpy as np
import cupy as cp


def calculate_logdet(array, use_gpu=False):
    """ Calculates the logarithmic determinant of a given array. It distinguishes 
    between CPU and GPU. Returns the walltime of the calculation (float)."""
    if use_gpu:
        start_time = time.time()
        array_gpu = cp.array(array)
        _, logdet = cp.linalg.slogdet(array_gpu)
        end_time = time.time()
        del array_gpu, logdet
    else:
        start_time = time.time()
        _, logdet = np.linalg.slogdet(array)
        end_time = time.time()
        del logdet
    return end_time - start_time


def main():
    """ Creates the array and orchestrates the calculation of the logarithmic determinant and
    the printing the walltimes and the speedup factor."""
    # Dimensionierung des Arrays für ca. 2GB Speicherplatz
    # 2 GB / 4 Bytes pro 32-Bit Float = Anzahl der Floats
    # Wegen 2D Quadratwurzel ziehen, um die Dimension zu erhalten
    dimension = int(np.sqrt(2 * 1024**3 / 4))
    numpy_array = np.random.rand(dimension, dimension).astype('float32')

    numpy_time = calculate_logdet(numpy_array, use_gpu=False)
    cupy_time = calculate_logdet(numpy_array, use_gpu=True)
    speedup_factor = numpy_time / cupy_time

    print(f"Random array: 2.000 GB; ({dimension}, {dimension}) elements")
    print(f"Walltime using NumPy: {numpy_time:.3f} s;")
    print(f"Walltime using CuPy: {cupy_time:.3f} s;")
    print(f"Speedup factor for NumPy/CuPy: {speedup_factor:.3f}")


if __name__ == "__main__":
    main()
