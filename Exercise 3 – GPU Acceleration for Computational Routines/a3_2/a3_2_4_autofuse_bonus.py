"""
This is a module to compare the native kernel of CuPy and a custom kernel to calculate the
absolute value per .
"""
import time
import cupy as cp


@cp.fuse()
def custom_absolute_value1(matrix):
    """
    Calculates the absolute value of each element of a matrix by create a fuse kernel
    """
    return (matrix ** 2) ** 0.5


def main():
    """
    This is the main function which orchestrates the comparison of the two kernels.
    """
    array_elements = int(2e9 // 4)
    array_side = int(cp.sqrt(array_elements))
    arr = cp.random.random((array_side, array_side), dtype=cp.float32)
    iterations = 28000
    start_time = time.time()
    for _ in range(iterations):
        custom_absolute_value1(arr)
    cp.cuda.runtime.deviceSynchronize()
    custom_time = time.time() - start_time
    time.sleep(69)
    start_time = time.time()
    for _ in range(iterations):
        cp.abs(arr)
    cp.cuda.runtime.deviceSynchronize()
    cupy_time = time.time() - start_time
    # Output results
    array_size_gb = arr.nbytes / 1e9
    print(f"Input array: {array_size_gb:.3f} GB ({array_side}, {array_side}) elements")
    print(f"Running {iterations} iterations")
    print(
        f"autofuse kernel: Wall time {custom_time:.3f}s")
    print(f"CuPy kernel: Wall time {cupy_time:.3f}s")


if __name__ == "__main__":
    main()
