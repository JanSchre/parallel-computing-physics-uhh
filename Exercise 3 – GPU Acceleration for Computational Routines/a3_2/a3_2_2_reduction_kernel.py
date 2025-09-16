"""
This is a module to compare the native kernel of CuPy and a custom kernel to calculate the
column-wise l1 norm.
"""

import time
import cupy as cp


def create_l1_norm_kernel():
    """
    Create a CuPy reduction kernel for computing the L1 norm column-wise.
    """
    return cp.ReductionKernel(
        'float32 x',  # Input type
        'float32 y',  # Output type
        'abs(x)',  # Mapping expression
        'a + b',  # Reduction expression
        'y = a',  # Post-reduction expression
        '0',  # Identity value
        'l1_norm'  # Kernel name
    )


def main():
    """
    This is the main function which orchestrates the comparison of the two kernels.
    """
    array_elements = int(2e9 // 4)
    array_side = int(cp.sqrt(array_elements))
    arr = cp.random.random((array_side, array_side), dtype=cp.float32)
    result = cp.ones(array_side, dtype=cp.float32)
    iterations = 28000
    # Custom column-wise L1 norm using reduction kernel
    custom_l1_kernel = create_l1_norm_kernel()
    start_time = time.time()
    for _ in range(iterations):
        result = custom_l1_kernel(arr, axis=0)
    cp.cuda.runtime.deviceSynchronize()
    custom_kernel_time = time.time() - start_time
    first_value_custom = result[0].get()
    # Wait time for cooling down the GPU
    cooldown_time = 69
    time.sleep(cooldown_time)

    # CuPy's built-in L1 Norm per column
    start_time = time.time()
    for _ in range(iterations):
        result = cp.linalg.norm(arr, 1, axis=0)
    cp.cuda.runtime.deviceSynchronize()
    cupy_time = time.time() - start_time
    first_value_cupy = result[0].get()
    # Output results
    array_size_gb = arr.nbytes / 1e9
    print(f"Input array: {array_size_gb:.3f} GB ({array_side}, {array_side}) elements")
    print(f"Running {iterations} iterations")
    print(f"Custom kernel: Wall time {custom_kernel_time:.3f}s, "
          f"First value: {first_value_custom:.3f}")
    print(f"CuPy kernel: Wall time {cupy_time:.3f}s, First value: {first_value_cupy:.3f}")


if __name__ == "__main__":
    main()
