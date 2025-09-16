"""
This script, a1_1_2_integrate_serial_benchmark.py, is used to benchmark the performance of 
three numerical integration methods: Riemann, Trapezoid, and Simpson. 

It measures the walltime for each method over a range of slice counts, 
and stores the results in numpy arrays. The slice counts and timings 
are then formatted as strings for output.

Functions:
- walltime_integrate: Measures the walltime for integration with a specified method.
- main: Main function for benchmarking the serial integration methods.

Usage:
Run this script from the command line on an empty node to benchmark 
the performance of the integration methods.
"""


# Declare all imports here:
import os
import time
import numpy as np
import matplotlib.pyplot as plt
from a1_1_1_integrate_serial import integrate, format_and_print_output


def pi_integrand(val):
    """Integrand for calculating pi."""
    return 4 / (1 + val**2)


def walltime_integrate(meth, my_function, my_range, n_slices_vec):
    """Measure the walltime for integration with method meth."""
    time_array = np.zeros(10)
    for i, n_slice in enumerate(n_slices_vec):
        start_time = time.time()
        integral_result = integrate(meth, my_function, my_range, n_slice)
        end_time = time.time()
        time_array[i] = end_time - start_time
        integration_error = abs(np.pi - integral_result)
        format_and_print_output("Pi", meth, n_slice, integral_result, integration_error)
        print("")
    return time_array


def main():
    """
    Measure walltime of integration with different methods.
    Plot results and save figure to current working directory.
    """
    n_slices_vec = np.linspace(1, int(5e7), 10, dtype=int)
    walltime_methods_array = np.empty((3, 10))
    methods = ["riemann", "trapezoid", "simpson"]

    # Output results to console:
    for i, meth in enumerate(methods):
        walltime_methods_array[i] = walltime_integrate(
            meth, pi_integrand, [0, 1], n_slices_vec
        )
    formatted_n_slices_vec = np.array2string(n_slices_vec, separator=", ")
    formatted_riemann_times = np.array2string(
        np.round(walltime_methods_array[0], 1), separator=", "
    )
    formatted_trapezoid_times = np.array2string(
        np.round(walltime_methods_array[1], 1), separator=", "
    )
    formatted_simpson_times = np.array2string(
        np.round(walltime_methods_array[2], 1), separator=", "
    )
    print("Amounts of integral slices:")
    print(f"    {formatted_n_slices_vec}")
    print("Walltimes for Riemann [s]:")
    print(f"    {formatted_riemann_times}")
    print("Walltimes for Trapezoid [s]:")
    print(f"    {formatted_trapezoid_times}")
    print("Walltimes for Simpson [s]:")
    print(f"    {formatted_simpson_times}")

    # Plot results and save figure to current working directory:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    image_name = "a1_1_2_integrate_serial_benschmark_bonus.png"
    image_path = os.path.join(script_dir, image_name)

    plt.figure(figsize=(10, 5))
    plt.plot(n_slices_vec, walltime_methods_array[0], "o-", label="Rechteckmethode")
    plt.plot(n_slices_vec, walltime_methods_array[1], "s-", label="Trapezmethode")
    plt.plot(n_slices_vec, walltime_methods_array[2], "^-", label="Simpson-Methode")
    plt.xlabel("Anzahl der Teilflächen N")
    plt.ylabel("Rechenzeit T (in Sekunden)")
    plt.title("Rechenzeit T in Abhängigkeit von der Anzahl der Teilflächen N")
    plt.legend()
    plt.grid(True)
    plt.savefig(image_path)
    plt.close()


if __name__ == "__main__":
    main()
