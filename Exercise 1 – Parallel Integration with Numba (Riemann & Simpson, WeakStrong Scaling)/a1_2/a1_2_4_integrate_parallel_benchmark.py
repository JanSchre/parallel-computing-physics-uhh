"""
This script, a1_2_4_integrate_parallel_benchmark.py, is used to benchmark the performance of 
two different parallelization methods - unchuncked and chuncked. 
Using the numerical integration method: Trapezoid

It measures the walltime for each parallelization method over a range of parallel thread counts,
and stores the results in numpy arrays. The parallel thread counts and timings 
are then formatted as strings for output.

Functions:
- walltime_integrate: Measures the walltime for integration with a specified parallelization method.
- main: Main function for benchmarking the parallelized integration methods.

Usage:
Run this script from the command line on an empty node to benchmark 
the performance of the parallelized integration methods.
"""

# Declare all imports here:
import os
import time

import matplotlib.pyplot as plt
import numpy as np

import a1_2_2_integrate_parallel_multiproc as unchunked
import a1_2_3_integrate_parallel_multiproc_chunked as chunked


def pi_integrand(val):
    """Integrand for calculating pi."""
    return 4 / (1 + val ** 2)


def walltime_integrate(walltime_parameters, parallelization_method):
    """
    Measure the walltime for integration using different parallelization methods.

    Args:
        walltime_parameters (dict): Parameters for the integration including number of threads,
                                    integration method, function, range, and number of slices.
        parallelization_method (str): The method of parallelization, can be 'unchunked', 
                                      'chunked', or 'numba'.

    Returns:
        np.ndarray: Array of measured walltimes for each thread count.

    Raises:
        ValueError: If an invalid parallelization method is provided.
    """
    # Map the parallelization_method to the respective function
    method_function_map = {
        "unchunked": unchunked.integrate,
        "chunked": chunked.integrate,
    }

    if parallelization_method not in method_function_map:
        raise ValueError(f"Unknown parallelization method: {parallelization_method}")

    integrate_function = method_function_map[parallelization_method]
    time_array = np.zeros(len(walltime_parameters["n_threads_vec"]))
    for i, n_threads in enumerate(walltime_parameters["n_threads_vec"]):
        start_time = time.time()
        try:
            integrate_function(
                walltime_parameters["method"],
                walltime_parameters["function"],
                walltime_parameters["range"],
                walltime_parameters["n_slices"],
                n_threads
            )
        except Exception as e:
            print(f"Error during integration: {e}")
            time_array[i] = np.nan
            continue
        end_time = time.time()
        time_array[i] = end_time - start_time
    return time_array


def main():
    """
    Measure walltime of integration with different parallelization methods - unchunked and chunked.
    Plot results and save figure to current working directory.
    """
    n_thread_max = 4
    n_threads_vec = np.linspace(1, n_thread_max, n_thread_max, dtype=int)
    n_slices = int(5e6)
    walltime_methods_array = np.empty((2, n_thread_max))
    method = "trapezoid"
    parallelization_methods = ["unchunked", "chunked"]
    walltime_parameters = {
        "method": method,
        "function": pi_integrand,
        "range": [0, 1],
        "n_slices": n_slices,
        "n_threads_vec": n_threads_vec,
        "n_thread_max": n_thread_max,
    }
    # Output results to console:
    for i, parallelization_meth in enumerate(parallelization_methods):
        walltime_methods_array[i] = walltime_integrate(
            walltime_parameters, parallelization_meth
        )
    formatted_n_threads_vec = np.array2string(n_threads_vec, separator=", ")
    formatted_unchuncked_times = np.array2string(
        np.round(walltime_methods_array[0], 5), separator=", "
    )
    formatted_chuncked_times = np.array2string(
        np.round(walltime_methods_array[1], 5), separator=", "
    )
    print("Static amount of integral slices:")
    print(f"  {n_slices}")
    print("Using integration method:")
    print(f"  {method}")
    print("Amount of parallel threads:")
    print(f"  {formatted_n_threads_vec}")
    print("Walltimes for Multiprocessing (non-chunked) [s]:")
    print(f"  {formatted_unchuncked_times}")
    print("Walltimes for Multiprocessing (chunked) [s]:")
    print(f"  {formatted_chuncked_times}")

    # Plot results and save figure to current working directory:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    image_name = "a1_2_4_integrate_parallel_benchmark_bonus.png"
    image_path = os.path.join(script_dir, image_name)

    plt.figure(figsize=(10, 5))
    plt.plot(n_threads_vec, walltime_methods_array[0], "o-", label="unchuncked")
    plt.plot(n_threads_vec, walltime_methods_array[1], "s-", label="chuncked")
    plt.xlabel("Anzahl der parallelen Threads N")
    plt.ylabel("Rechenzeit T (in Sekunden)")
    plt.title("Rechenzeit T in Abhängigkeit von der Anzahl der parallelen Threads N")
    plt.legend()
    plt.xticks(np.arange(1, len(n_threads_vec) + 1, 1))
    plt.grid(True)
    plt.savefig(image_path)
    plt.close()


if __name__ == "__main__":
    main()
