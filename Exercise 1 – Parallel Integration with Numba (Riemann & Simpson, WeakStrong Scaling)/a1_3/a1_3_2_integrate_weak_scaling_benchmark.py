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
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, OptimizeWarning

import a1_2_2_integrate_parallel_multiproc as unchunked
import a1_2_3_integrate_parallel_multiproc_chunked as chunked
import a1_2_5_integrate_parallel_numba as num


def pi_integrand(val):
    """Integrand for calculating pi."""
    return 4 / (1 + val ** 2)


def walltime_integrate(walltime_parameters, parallelization_method, thread_count):
    """
    Measure the walltime for integration using a specified parallelization method for a single
    thread count.

    Args:
        walltime_parameters (dict): Parameters for the integration including integration method,
        function, range, and number of slices.
        parallelization_method (str): The method of parallelization, can be 'unchunked', 'chunked',
         or 'numba'.
        thread_count (int): The number of threads to use for the integration.

    Returns:
        float: Measured walltime for the given thread count.

    Raises:
        ValueError: If an invalid parallelization method is provided.
    """
    method_function_map = {
        "unchunked": unchunked.integrate,
        "chunked": chunked.integrate,
        "numba": num.integrate,
    }

    if parallelization_method not in method_function_map:
        raise ValueError(f"Unknown parallelization method: {parallelization_method}")

    integrate_function = method_function_map[parallelization_method]

    # Perform the integration using the specified number of threads
    start_time = time.time()
    try:
        integrate_function(
            walltime_parameters["method"],
            walltime_parameters["function"],
            walltime_parameters["range"],
            walltime_parameters["n_slices"],
            thread_count,
        )
    except Exception as err:  # pylint: disable=broad-except
        print(f"Error during integration: {err}")
        return None

    return time.time() - start_time


def gustafson_fit_function(n_threads, serial):
    """
    Gustafson's law fitting function.
    n_threads - number of processors
    serial - serial fraction of the program
    """
    return serial + (1 - serial) * n_threads


def fit_gustafson_law(thread_counts, speedup):
    """
    Fit the weak scaling data to Gustafson's law to find the serial fraction of the program.
    """
    initial_guesses = [0.5, 0.25, 0.75, 0.1, 0.9]
    for guess in initial_guesses:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", OptimizeWarning)
                # pylint does not recognize '_' as an empty parameter
                params, _ = curve_fit(  # pylint: disable=unbalanced-tuple-unpacking
                    gustafson_fit_function,
                    thread_counts,
                    speedup,
                    p0=[guess],
                    bounds=(0, 1),
                )
                return params[0]  # Successful fit, return the serial fraction
        except (RuntimeError, OptimizeWarning):
            continue  # Unsuccessful fit, try the next guess

    # If all guesses fail, handle it appropriately (e.g., return None or raise an error)
    print("Warning: Fit unsuccessful.")
    return None


def save_to_csv(data, filename):
    """
    Save the processed data to a CSV file.
    """
    dataframe = pd.DataFrame(data)
    dataframe.to_csv(filename, index=False)


def plot_speedup_and_gustafson_fit(all_results, fitted_results):
    """
    Plot the speedup over the number of threads and the gustafson's Law fit for all methods.

     Args:
        all_results: DataFrame with columns ['Method', 'Threads', 'Timing', ]
        fitted_results: DataFrame with columns ['method', 'serial_fraction','Weak Scaling']
    """
    plt.figure(figsize=(10, 6))

    for _, row in fitted_results.iterrows():
        method = row["method"]
        serial_fraction = row["serial_fraction"]
        speedup = row["speedup"]

        # Filter data for the current method
        method_data = all_results[all_results["Method"] == method]

        # Plot the actual speedup
        plt.plot(
            method_data["Threads"],
            speedup,
            "o-",
            label=f"{method} Speedup",
        )

        # Plot the gustafson's Law fit
        threads = method_data["Threads"]
        gustafson_speedup = gustafson_fit_function(threads, serial_fraction)
        plt.plot(
            threads,
            gustafson_speedup,
            "o--",
            label=f"{method} gustafson's Fit (s={serial_fraction:.2f})",
        )
    plt.xticks(range(1, all_results["Threads"].max() + 1))
    plt.xlabel("Number of Threads")
    plt.ylabel("Speedup")
    plt.title("Speedup and gustafson's Law Fit for All Methods")
    plt.legend()
    plt.grid(True)
    plt.savefig("a1_3_2_integrate_weak_scaling_benchmark.png")
    plt.close()


def main():
    """
    This functions does the integration data consolidation and calls the fitting and plotting
    functions
    """
    # Definitions as per your script's structure
    n_slices = int(5e5)
    n_thread_max = 5
    walltime_parameters = {
        "method": "trapezoid",
        "function": pi_integrand,
        "range": np.array([0, 1]),
        "n_slices": n_slices,
    }

    # Initialize an empty DataFrame to accumulate results and prepare for plotting
    all_results = pd.DataFrame(columns=["Method", "Threads", "Walltime"])
    try:
        # Iterate over each parallelization method to gather walltimes
        for p_method in ["unchunked", "chunked", "numba"]:
            walltime_parameters["n_slices"] = n_slices
            if p_method == "numba":
                # ensures that the compiled pi integrand function is used
                walltime_parameters["function"] = num.pi_integrand
                # pre-compiles the functions once to reduce overhead later
                num.integrate(
                    walltime_parameters["method"],
                    walltime_parameters["function"],
                    walltime_parameters["range"],
                    100,
                    1,
                )
            for thread_count in range(1, n_thread_max + 1):
                walltime_parameters["n_slices"] = n_slices * thread_count
                walltime = walltime_integrate(
                    walltime_parameters, p_method, thread_count
                )
                if walltime is not None:
                    # Append the results to the DataFrame
                    new_results = pd.DataFrame(
                        [
                            {
                                "Method": p_method,
                                "Threads": thread_count,
                                "Walltime": walltime,
                            },
                        ]
                    )
                    all_results = pd.concat(
                        [all_results.dropna(axis=1, how="all"), new_results],
                        ignore_index=True,
                    )
                    # Write the DataFrame to a CSV file after each successful integration
                    save_to_csv(all_results, "a1_3_2_integrate_weak_scaling_benchmark.csv")

    except Exception as error:  # pylint: disable=broad-except
        print(f"An error occurred: {error}")

    try:
        fitted_results = pd.DataFrame(columns=["Method", "Serial Fraction", "Speedup"])
        for method in ["unchunked", "chunked", "numba"]:
            method_data = all_results[all_results["Method"] == method].copy()
            baseline_walltime = method_data[method_data["Threads"] == 1][
                "Walltime"
            ].iloc[0]

            # Calculate weak scaling
            method_data["Speedup"] = np.where(
                method_data["Walltime"] == 0,
                0,
                (baseline_walltime / method_data["Walltime"]) * method_data["Threads"]
            )

            # Store fitted results
            tmp = pd.DataFrame(
                [
                    {
                        "method": method,
                        "serial_fraction": fit_gustafson_law(method_data["Threads"].values,
                                                             method_data["Speedup"].values),
                        "speedup": method_data["Speedup"].values
                    }
                ]
            )
            fitted_results = pd.concat(
                [fitted_results, tmp],
                ignore_index=True,
            )
        plot_speedup_and_gustafson_fit(all_results, fitted_results)
    except Exception as error:  # pylint: disable=broad-except
        print(f"An error occurred: {error}")


if __name__ == "__main__":
    main()
