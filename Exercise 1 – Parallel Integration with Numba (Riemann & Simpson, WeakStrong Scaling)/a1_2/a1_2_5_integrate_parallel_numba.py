"""
This script implements the numba optimization for 1.2.1
"""

import argparse

import numpy as np
from numba import jit, njit, prange, set_num_threads


@njit
def pi_integrand(val):
    """Integrand for calculating pi."""
    return 4 / (1 + val ** 2)


@njit
def validate_input(method, function, integration_range, n_slices, n_threads):
    """Validate the input arguments.

    Args:
        method (str): The integration method to use.
        function (callable): The function to integrate.
        integration_range (list): The integration limits [x_start, x_stop].
        n_slices (int): The number of slices to use.
        n_threads (int): Number of threads

    Raises:
        ValueError: If any parameter is invalid.

    Raises:
        ValueError: If any of the validation checks fail.
    """
    if method not in ["riemann", "trapezoid", "simpson"]:
        raise ValueError("Method should be 'riemann', 'trapezoid', or 'simpson'.")
    if not callable(function):
        raise ValueError("Function should be callable.")
    if not isinstance(integration_range, (list, tuple)) or len(integration_range) != 2:
        raise ValueError("Integration range should be a list or tuple of two values.")
    if not isinstance(n_slices, (int, np.integer)) or n_slices <= 0:
        raise ValueError("Number of slices should be a positive integer.")
    # New: Check for a positive number of threads.
    if not isinstance(n_threads, (int, np.integer)) or n_threads <= 0:
        raise ValueError("Number of threads should be a positive integer.")


@njit
def riemann_area(function, x_i, delta_x):
    """
    Calculates the area of a slice using the Riemann sum approach.

    This method approximates the area under 'function' by a rectangle with height equal to
    the function's value at the left endpoint ('x_i') and width 'delta_x'. The formula used is
    area = function(x_i) * delta_x. Includes overflow check.

    Parameters:
    - function (callable): The mathematical function to integrate.
    - x_i (float): The left endpoint of the slice.
    - delta_x (float): The width of the slice.

    Returns:
    - float: Estimated area of the slice.

    Raises:
    - OverflowError: if integral value exceeds float limit
    """
    area = function(x_i) * delta_x
    if abs(area) > np.finfo(np.float64).max:
        raise OverflowError("Riemann sum calculation causes overflow.")
    return area


@njit
def trapezoid_area(function, x_i, delta_x):
    """
    Computes the area of a slice using the trapezoidal rule.
    The trapezoidal rule approximates the area under 'function' by forming a trapezoid between
    each pair of points. The parallel sides of each trapezoid are determined by the function
    values at the start ('x_i') and end ('x_i + delta_x') of the slice, while the distance
    between these points forms the height ('delta_x') of the trapezoid. This approach provides
    a more accurate approximation than a simple rectangle by accounting for the curve of the
    function between the points.
    Parameters:
    - function (callable): The mathematical function to integrate.
    - x_i (float): The left endpoint of the slice.
    - delta_x (float): The width of the slice.
    Returns:
    - float: Estimated area of the trapezoid.
    """
    f_xi = function(x_i)
    f_xi_plus_delta_x = function(x_i + delta_x)
    area = (f_xi + f_xi_plus_delta_x) * delta_x / 2
    return area


@njit
def simpson_area(function, x_i, delta_x):
    """
    Calculates the area of a slice using Simpson's rule.

    Simpson's rule estimates the area under 'function' by fitting a quadratic polynomial through
    three points: the start, midpoint, and end of the slice. This method divides the slice into
    two equal sub-intervals, at 'x_i', 'x_i + delta_x/2', and 'x_i + delta_x'. It then
    approximates the area under the curve with the area under the fitted quadratic curve over
    these intervals. This provides a more accurate estimate than linear methods, especially for
    functions with varying curvature. Includes overflow check.

    Parameters:
    - function (callable): The mathematical function to integrate.
    - x_i (float): The left endpoint of the slice.
    - delta_x (float): The width of the slice.

    Returns:
    - float: Estimated area of the slice.

    Raises:
    - OverflowError: if integral value exceeds float limit
    """
    mid_point = x_i + delta_x / 2
    area = (
            (function(x_i) + 4 * function(mid_point) + function(x_i + delta_x))
            * delta_x
            / 6
    )
    if abs(area) > np.finfo(np.float64).max:
        raise OverflowError("Simpson's rule calculation causes overflow.")
    return area


@jit(nopython=True)
def integrate(method, function, integration_range, n_slices, n_threads):
    """
    Integrates a function over a specified range using a specified method in parallel.

    This function divides the integration range into chunks and utilizes multiprocessing
    to compute the integral of each chunk in parallel, enhancing performance for large-scale
    integration tasks. It supports Riemann sums, the trapezoidal rule, and Simpson's rule methods.

    Args:
    - method (str): The integration method ('riemann', 'trapezoidal', 'simpson').
    - function (callable): The function to integrate.
    - integration_range (list or tuple): The range [start, stop] over which to integrate.
    - n_slices (int): The total number of intervals to divide the integration range into.
    - n_threads (int): The number of parallel threads to use for computation.

    Returns:
    - float: The computed integral over the specified range.

    Raises:
    - ValueError: If the input validation fails.
    """
    x_start = integration_range[0]
    x_stop = integration_range[1]
    delta_x = (x_stop - x_start) / n_slices
    integral_area = 0.0
    set_num_threads(n_threads)
    # it seems that pylint does not accept 'prange' as an iterable thus we supress the error
    for i in prange(n_slices):  # pylint: disable=not-an-iterable
        x_i = x_start + i * delta_x
        if method == "riemann":
            integral_area += riemann_area(function, x_i, delta_x)
        elif method == "trapezoid":
            integral_area += trapezoid_area(function, x_i, delta_x)
        elif method == "simpson":
            integral_area += simpson_area(function, x_i, delta_x)
        else:
            raise ValueError("Unhandled condition")

    return integral_area


def format_and_print_output(result):
    """Prints the integration results and the number of parallel threads in a specific format.

    Args:
        result (dict): A dictionary containing all necessary information for printing.

    Returns:
        None
    """
    print("Using this many parallel threads:")
    print(f"    {result['n_threads']}")
    print("Using integration method:")
    print(f'    {result["method"]}')
    print("Number of slices for integration:")
    print(f'    {result["slices"]}')
    print(f'{result["name"]} is approximated as:')
    print(f'    {result["integral"]:.15f}')
    if result["integration_error"] is not None:
        print("The absolute error is:")
        print(f'    {result["integration_error"]:.15e}')


def main():
    """Handle command line arguments and perform integration."""
    parser = argparse.ArgumentParser(
        description="Perform numerical integration with support for functions."
    )
    parser.add_argument(
        "-m",
        "--method",
        choices=["riemann", "trapezoid", "simpson"],
        default="riemann",
        help="Integration method: 'riemann' (default), 'trapezoid', or 'simpson'.",
    )
    parser.add_argument(
        "-r",
        "--range",
        nargs=2,
        type=float,
        default=[0, 1],
        help="Integration range as two floats (start and stop). Default: [0, 1].",
    )
    parser.add_argument(
        "-s",
        "--slices",
        type=int,
        default=10 ** 6,
        help="Number of slices for integration. Default: 10^6.",
    )
    parser.add_argument(
        "-t",
        "--n_threads",
        type=int,
        default=4,
        help="Number of parallel threads to use for the integration",
    )
    args = parser.parse_args()

    try:
        # Perform the integration using the selected number of threads
        integral_result = integrate(
            args.method, pi_integrand, np.array(args.range), args.slices, args.n_threads
        )

        # Create a dictionary to hold all necessary information
        result_info = {
            "name": 'Pi',
            "method": args.method,
            "slices": args.slices,
            "integral": integral_result,
            "integration_error": abs(np.pi - integral_result),
            "n_threads": args.n_threads,
        }
        # Print the formatted output
        format_and_print_output(result_info)

    except ValueError as error:
        print(f"Error: {error}")
    except OverflowError as error:
        print(f"Overflow error during integration: {error}")
    except BaseException as error:  # pylint:disable=broad-except
        print(f"An unexpected error has occurred {error}")


if __name__ == "__main__":
    main()
