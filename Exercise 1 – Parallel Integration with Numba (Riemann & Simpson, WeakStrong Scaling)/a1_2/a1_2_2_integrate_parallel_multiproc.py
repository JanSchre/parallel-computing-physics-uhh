"""
This script extends the script from a1_1_1 to accept a parameter called 'n-threads' which allows to
set the number of cpus. It is the starting point for an investigation into the multiprocessing
module of python.
"""

import argparse
import functools
import multiprocessing as mp
import sys

import numpy as np


def pi_integrand(val):
    """Integrand for calculating pi."""
    return 4 / (1 + val ** 2)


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
    if abs(area) > sys.float_info.max:
        raise OverflowError("Riemann sum calculation causes overflow.")
    return area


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
    if abs(area) > sys.float_info.max:
        raise OverflowError("Simpson's rule calculation causes overflow.")
    return area


def integrate(method, function, integration_range, n_slices, n_threads):
    """
    Compute integral of a given function over a specified range using a numerical integration
    method, with support for parallel execution using multiple processes.

    The function divides the integration range into `n_slices` and computes the area of each
    slice according to the specified numerical integration method. The total integral is obtained
    by summing the areas of all slices. This function employs multiprocessing to distribute the
    computation of slice areas across multiple processes, with the number of processes determined
    by `n_threads`.

    Parameters:
        method (str): The numerical integration method to use. Options are 'riemann', 'trapezoid',
                      and 'simpson'.
        function (callable): A Python callable that takes a single float argument and returns a
                             float. This is the mathematical function to be integrated.
        integration_range (list or tuple): A list or tuple containing two floats that specify the
                                           start and end points of the range over which to
                                           integrate.
        n_slices (int): The number of slices to divide the integration range into. More slices
                        will generally result in a more accurate approximation of the integral.
        n_threads (int): The number of parallel threads (processes) to use for the integration.
                         This should be set to a value that does not exceed the number of CPU cores
                         available for optimal performance.

    Returns:
        float: The approximate value of the integral computed using the specified method.

    Raises:
        ValueError: If any of the input validation checks fail (handled by `validate_input`).
        OverflowError: If the computation of a slice's area results in an overflow.
        OverflowError: If the sum over the slices exceeds float limits

    Notes:
        The function `validate_input` is called before any computation to ensure that all inputs
        are valid. Additionally, the integration methods make use of error handling to catch
        and report overflow errors during computation.

    """
    x_start, x_stop = integration_range
    delta_x = (x_stop - x_start) / n_slices
    slice_starts = np.arange(x_start, x_stop, delta_x)
    # Conditional creation of partial functions based on the chosen method.
    if method == "riemann":
        area_partial = functools.partial(riemann_area, function, delta_x=delta_x)
    elif method == "trapezoid":
        area_partial = functools.partial(trapezoid_area, function, delta_x=delta_x)
    elif method == "simpson":
        area_partial = functools.partial(simpson_area, function, delta_x=delta_x)
    else:
        raise ValueError("Unhandled condition")

    with mp.Pool(processes=n_threads) as pool:
        # Map the area function across the slices in the pool
        areas = np.array(pool.map(area_partial, slice_starts))

    # Sum up all calculated areas to raise an overflow error we have to use numpy error handling.
    try:
        with np.errstate(over="raise"):
            integral_area = np.sum(areas)
    except FloatingPointError as err:
        raise OverflowError("Overflow encountered during summation.") from err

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
        default=1,
        help="Number of parallel threads to use for the integration",
    )
    args = parser.parse_args()

    try:
        # Perform the integration using the selected number of threads
        integral_result = integrate(
            args.method, pi_integrand, args.range, args.slices, args.n_threads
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
