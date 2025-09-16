"""
This is a module to compare the native kernel of CuPy and a custom kernel to calculate the Hadamard
product.
"""

import time
import cupy as cp


def create_hadamard_elementwise_kernel():
    """
    Create a CuPy elementwise kernel for the Hadamard product.
    """
    return cp.ElementwiseKernel(
        'float32 x, float32 y', 'float32 z', 'z = x * y', 'hadamard_product'
    )


def main():
    """
    This is the main function which orchestrates the comparison of the two kernels.
    """
    # Number of float32 elements for ~2GB array
    array_elements = int(2e9 // 4)
    array_side = int(cp.sqrt(array_elements))
    iterations = 28000

    # Initialize arrays
    arr1 = cp.random.random((array_side, array_side), dtype=cp.float32)
    arr2 = cp.random.random((array_side, array_side), dtype=cp.float32)
    result_cupy = cp.ones((array_side, array_side), dtype=cp.float32)

    # Timing Cupy's multiply
    start_time = time.time()
    for _ in range(iterations):
        result_cupy = cp.multiply(arr1, arr2)
    cp.cuda.runtime.deviceSynchronize()
    cupy_multiply_time = time.time() - start_time
    first_element_cupy = result_cupy[0, 0]

    # Wait time for cooling down the GPU
    cooldown_time = 69  # Cooldown time in seconds
    time.sleep(cooldown_time)

    # Create custom elementwise kernel
    hadamard_kernel = create_hadamard_elementwise_kernel()
    result_custom = cp.ones((array_side, array_side), dtype=cp.float32)
    # Timing the custom elementwise kernel
    start_time = time.time()
    for _ in range(iterations):
        result_custom = hadamard_kernel(arr1, arr2)
    cp.cuda.runtime.deviceSynchronize()
    custom_kernel_time = time.time() - start_time
    first_element_custom = result_custom[0, 0]

    # Output results
    print(f"First input array: {arr1.nbytes / 1e9:.3f} GB ({array_side}, {array_side}) elements")
    print(f"Second input array: {arr2.nbytes / 1e9:.3f} GB ({array_side}, {array_side}) elements")
    print(f"Running {iterations} iterations")
    print(f"Custom kernel: Wall time {custom_kernel_time:.3f}s,"
          f" First value: {first_element_custom:.3f}")
    print(f"CuPy kernel: Wall time {cupy_multiply_time:.3f}s,"
          f" First value: {first_element_cupy:.3f}")


if __name__ == "__main__":
    main()
