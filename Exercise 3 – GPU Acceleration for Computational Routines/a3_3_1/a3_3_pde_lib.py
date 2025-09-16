"""
Dieses Modul enthält Funktionen zum Lösen von PDEs mit dem Jacobi und Gauss-Seidel Verfahren.
"""

import numpy as np
import numba
from numba import cuda, float32
import cupy as cp


@numba.stencil
def _pde_stencil(x_coord):
    """ Stencil function for Numba"""
    return (x_coord[-1, 0] + x_coord[0, -1] + x_coord[0, 1] + x_coord[1, 0]) / 4


@numba.njit
def iterate(matrices: np.ndarray,
            matrix_in: int,
            matrix_out: int,
            calculate_maxres: bool) -> float:
    """Hier findet die eigentliche Berechnung statt. Die Matrix wird dabei einmal iteriert.

    Für das Jacobiverfahren werden matrix_in und matrix_out auf
    unterschiedliche Werte gesetzt, da es ein Gesamtschrittverfahren ist.

    Args:
        matrices (np.ndarray): Die Berechnungsmatrizen
        matrix_in (int): Die Matrix die zur letzten Iteration gehört (lesen)
        matrix_out (int): Die Matrix die zur neuen Iteration gehört (schreiben)
        calculate_maxres (bool): True wenn das Maxresiduum berechnet werden soll

    Returns:
        float: Das maxresiduum für die Berechnungsmatrix nach der Iteration,
               wenn eine Abbruchbedingung erreicht wurde, sonst 0.
    """
    maxresiduum = 0.0

    matrices[matrix_out, 1:-1, 1:-1] = _pde_stencil(matrices[matrix_in, :, :])[1:-1, 1:-1]

    if calculate_maxres:
        maxresiduum = np.max(np.abs(matrices[matrix_in, :, :] - matrices[matrix_out, :, :]))

    return maxresiduum


@cuda.jit
def pde_stencil_numba(input_matrix, output_matrix):
    """
        Using the GPU to calculate a stencil

        Args:
            input_matrix(cuda array): the input matrix
            output_matrix(cuda array): the output matrix
        Returns:
             None
    """
    height, width = input_matrix.shape
    idx = cuda.threadIdx.x + cuda.blockDim.x * cuda.blockIdx.x
    idy = cuda.threadIdx.y + cuda.blockDim.y * cuda.blockIdx.y

    if 0 < idx < width - 1 and 0 < idy < height - 1:
        output_matrix[idy, idx] = (input_matrix[idy - 1, idx] + input_matrix[idy, idx - 1] +
                                   input_matrix[idy, idx + 1] + input_matrix[idy + 1, idx]) / 4.0


@cuda.jit
def subtract_abs_max_kernel(previous, current, max_val):
    """
        calculates the max residuum between the previous and current iteration steps
        Args:
            previous(cuda array): matrix of the previous iteration step
            current(cuda array): matrix of the current iteration step
            max_val(cuda array): array to hold the max residuum
        Returns:
            None
    """
    x_coord, y_coord = cuda.grid(2)
    if x_coord < previous.shape[0] and y_coord < previous.shape[1]:
        # Perform subtraction and absolute value
        abs_diff = float32(abs(previous[x_coord, y_coord] - current[x_coord, y_coord]))

        # Atomic maximum
        cuda.atomic.max(max_val, 0, abs_diff)


def iterate_gpu(matrices: np.ndarray,
                matrix_in: int,
                matrix_out: int,
                calculate_maxres: bool) -> float:
    """Hier findet die eigentliche Berechnung MIT GPU statt.
       Die Matrix wird dabei einmal iteriert.

    Für das Jacobiverfahren werden matrix_in und matrix_out auf
    unterschiedliche Werte gesetzt, da es ein Gesamtschrittverfahren ist.

    Args:
        matrices (np.ndarray): Die Berechnungsmatrizen
        matrix_in (int): Die Matrix die zur letzten Iteration gehört (lesen)
        matrix_out (int): Die Matrix die zur neuen Iteration gehört (schreiben)
        calculate_maxres (bool): True wenn das Maxresiduum berechnet werden soll

    Returns:
        float: Das maxresiduum für die Berechnungsmatrix nach der Iteration,
               wenn eine Abbruchbedingung erreicht wurde, sonst 0.
    """
    maxresiduum = 0.0
    matrix_input = matrices[matrix_in]
    matrix_output = matrices[matrix_out]
    # moves matrices to gpu
    matrix_input_gpu = cuda.to_device(matrix_input)
    matrix_output_gpu = cuda.to_device(matrix_output)
    threads_per_block = (32, 32)
    # calculates the number of blocks in x and y dimension
    blocks_per_grid_x = (matrix_input_gpu.shape[1] + (threads_per_block[0] - 1)) // \
        threads_per_block[0]
    blocks_per_grid_y = (matrix_input_gpu.shape[0] + (threads_per_block[1] - 1)) // \
        threads_per_block[1]
    blocks_per_grid = (blocks_per_grid_x, blocks_per_grid_y)
    pde_stencil_numba[blocks_per_grid, threads_per_block](matrix_input_gpu, matrix_output_gpu)
    # copies output matrix back into the gpu
    matrices[matrix_out] = matrix_output_gpu.copy_to_host()
    if calculate_maxres:
        # Allocate memory for final max residual on the device
        max_res_device = cuda.to_device(cp.array([0.0], dtype=np.float32))
        subtract_abs_max_kernel[blocks_per_grid, threads_per_block](matrix_input_gpu,
                                                                    matrix_output_gpu,
                                                                    max_res_device)
        cuda.synchronize()

        # Copy final max residual to host
        maxresiduum = max_res_device.copy_to_host()[0]

    return maxresiduum


if __name__ == "__main__":
    print('This is a library. It is meant to be imported, not executed.')
