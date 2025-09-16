"""
Numerical Integration Script

This script offers functionalities for numerically integrating mathematical functions using 
different methods. It allows users to specify the integration method, function, range, and 
number of slices, and then computes the numerical integral of the function over the given 
range. The script supports the Riemann sums, trapezoidal rule, and Simpson's rule methods.
In this script, the process is speeded up by mapping the integration slices on a numpy array.

Main Function:
- `integrate`: Integrates a function over a specified range using a selected numerical 
  integration method. It calculates areas of slices using `riemann_area`, `trapezoid_area`, 
  or `simpson_area`, depending on the chosen method.

Supporting Functions:
- `evaluate_expression`: Transforms a string expression into a callable function, ensuring 
  it is safe and valid for integration.
- `validate_input`: Checks the validity of the integration method, function, range, and 
  number of slices.
- `riemann_area`, `trapezoid_area`, `simpson_area`: Compute the area of a slice using the 
  respective integration method.
- `format_and_print_output`: Formats and displays the integration results.

Command-Line Arguments (argparse):
- `-m`, `--method`: Specifies the integration method ('riemann', 'trapezoid', or 'simpson').
- `-f`, `--function`: Mathematical function as a string to be integrated.
- `-r`, `--range`: Two numbers defining the start and end points of the integration range.
- `-s`, `--slices`: Number of slices to use in the integration.

The script's primary function, `main`, orchestrates the process by parsing command-line 
arguments, validating inputs, performing integration with `integrate`, and outputting results.
"""

import argparse
import sys
import numexpr as ne
import numpy as np


def validate_input(method, function, integration_range, n_slices):
    """
    Validates the input parameters for numerical integration.

    Parameters:
    - method (str): Integration method.
    - function (callable): Function to integrate.
    - integration_range (list): Two-element list defining the integration range.
    - n_slices (int): Positive integer specifying the number of slices.

    Raises:
    - ValueError: If parameters are invalid.
    """
    if method not in ['riemann', 'trapezoid', 'simpson']:
        raise ValueError(
            'Uups, you made a whoopsy! Invalid integration method specified.')
    if not callable(function):
        raise ValueError(
            'Uups, you made a whoopsy! The provided function is not callable.')
    if not isinstance(integration_range, list) or len(integration_range) != 2:
        raise ValueError('Uups, you made a whoopsy! Integration range must be a list with 2 '
                         'elements.')
    if not isinstance(n_slices, (int, np.integer)) or n_slices <= 0:
        raise ValueError(
            'Uups, you made a whoopsy! Number of slices must be a positive integer.')


def riemann_area(function, x_i, delta_x):
    """
    Calculates the area of a slice using the Riemann sum approach.

    This method approximates the area under 'function' by a rectangle with height equal to 
    the function's value at the left endpoint ('x_i') and width 'delta_x'. The formula used is 
    area = function(x_i) * delta_x. Includes overflow check.

    Parameters:
    - function (callable): The mathematical function to integrate.
    - x_i (np.array): Vector containing the left endpoints of all slices.
    - delta_x (float): The width of the slice.

    Returns:
    - np.array: Estimated rectangular area of each slice in a vector.

    Raises:
    - OverflowError: if integral value exceeds float limit
    """
    area = function(x_i) * delta_x
    if np.any(np.abs(area) > sys.float_info.max):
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
    function between the points. Includes overflow check.

    Parameters:
    - function (callable): The mathematical function to integrate.
    - x_i (np.array): Vector containing the left endpoints of all slices.
    - delta_x (float): The width of the slice.

    Returns:
    - np.array: Estimated trapezoidal area of each slice in a vector.

    Raises:
    - OverflowError: if integral value exceeds float limit
    """
    area = (function(x_i) + function(x_i + delta_x)) * delta_x / 2
    if np.any(np.abs(area) > sys.float_info.max):
        raise OverflowError("Trapezoid calculation causes overflow.")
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
    - x_i (np.array): Vector containing the left endpoints of all slices.
    - delta_x (float): The width of the slice.

    Returns:
    - np.array: Estimated area of each slice in a vector using the Simpson method.

    Raises:
    - OverflowError: if integral value exceeds float limit
    """
    mid_point = x_i + delta_x / 2
    area = (function(x_i) + 4 * function(mid_point) +
            function(x_i + delta_x)) * delta_x / 6
    if np.any(np.abs(area) > sys.float_info.max):
        raise OverflowError("Simpson's rule calculation causes overflow.")
    return area


def integrate(method, function, integration_range, n_slices):
    """
    Performs numerical integration of a given function over a specified range.

    This function integrates a mathematical function within a specified range using a chosen
    numerical integration method. It supports Riemann sums, trapezoidal rule, and Simpson's
    rule. The range is divided into slices, and the specified method is applied to each slice
    to approximate the total area under the curve. The results from all slices are summed to
    provide the final integral value.

    Parameters:
    - method (str): The integration method ('riemann', 'trapezoid', or 'simpson').
    - function (callable): The function to be integrated.
    - integration_range (list): A two-element list defining the start and end points of
      the integration range.
    - n_slices (int): The number of slices to divide the range into.

    Returns:
    - float: The estimated integral of the function over the given range using mapping 
      with numpy.

    Raises:
    - OverflowError: if the integral exceeds float limit
    - ValueError: should never happen
    """
    # Validate inputs
    validate_input(method, function, integration_range, n_slices)

    x_start, x_stop = integration_range
    delta_x = (x_stop - x_start) / n_slices
    integral_area_arr = np.zeros(n_slices)

    x_i = np.linspace(x_start, x_stop, n_slices+1)

    if method == 'riemann':
        integral_area_arr = riemann_area(function, x_i, delta_x)
    elif method == 'trapezoid':
        integral_area_arr = trapezoid_area(function, x_i, delta_x)
    elif method == 'simpson':
        integral_area_arr = simpson_area(function, x_i, delta_x)
    else:
        raise ValueError("Invalid integration method specified.")
    integral_area = np.sum(integral_area_arr)

    if abs(integral_area) > sys.float_info.max:
        raise OverflowError('integration causes overflow.')

    return integral_area


def evaluate_expression(expr, x_start):
    """
    Safely evaluates a mathematical expression as a callable function at a specific point.

    This function is crucial for processing user-supplied expressions in numerical integration.
    It converts a mathematical expression, provided as a string, into a callable function and
    evaluates it at a single point (x_start). This evaluation serves two purposes: it checks if
    the function is defined at that point, and it validates the expression's correctness, as
    errors in the expression only surface upon its evaluation. This method thereby ensures the
    safety and validity of the expression, guarding against arbitrary code execution.

    Parameters:
    - expr (str): The mathematical expression to be evaluated, in string format.
    - x_start (float): The point at which to evaluate the expression, ensuring its validity.

    Returns:
    - callable: A function that evaluates 'expr' at a given input.

    Error Handling:
    - Raises a ValueError if the expression is not a valid mathematical function or if it leads
      to undefined behavior at 'x_start'.
    """

    # Pre-validate the expression at the start of the integration range
    def callable_func(value):
        # Using numexpr to evaluate the expression at the given point x
        return ne.evaluate(expr, local_dict={'x': value})

    try:
        # Evaluating the expression at the start point to check for potential errors
        callable_func(x_start)
    except Exception as error:
        raise ValueError(f'Invalid mathematical expression or not defined at the lower point of '
                         f'the integration range: {error}') from error

    # Return a callable function that will evaluate the expression with the given input

    return callable_func


def format_and_print_output(name_of_function, method, slices, integral, integration_error):
    """Prints the integration results in a specific format.

    Args:
        name_of_function (str): Name of the function
        method (str): The integration method used.
        slices (int): The number of slices used for the integration.
        integral (float): The computed integral value.
        integration_error (float): The computed absolute error.

    Returns:
        None
    """
    print('Using integration method:')
    print(f'    {method}')
    print('Number of slices for integration:')
    print(f'    {slices}')
    print(f'{name_of_function} is approximated as:')
    print(f'    {integral}')
    if integration_error is not None:
        print('The absolute error is:')
        print(f'    {integration_error}')


def main():
    """
    Orchestrates the script's execution process.

    The `main` function serves as the entry point for the script. It parses command-line
    arguments using argparse, handles input validation, and executes the numerical integration
    process. It calls `evaluate_expression` to convert the input function from a string to a
    callable and then `integrate` to perform the actual numerical integration. Finally,
    it formats and outputs the integration results using `format_and_print_output`. This function
    effectively ties together all the components of the script to enable the numerical
    integration of a specified function over a given range.

    Command-Line Arguments:
    - `-m`, `--method`: Integration method (Riemann, trapezoid, or Simpson).
    - `-f`, `--function`: Mathematical function to integrate, as a string.
    - `-r`, `--range`: Start and end points of the integration range.
    - `-s`, `--slices`: Number of slices for the integration.

    No return value; the function's primary purpose is to control the script's workflow.
    """
    parser = argparse.ArgumentParser(
        description='Perform numerical integration with support for functions.'
    )
    parser.add_argument(
        '-m', '--method',
        choices=['riemann', 'trapezoid', 'simpson'],
        default='riemann',
        help="Integration method: 'riemann' (default), 'trapezoid', or 'simpson'."
    )
    parser.add_argument(
        '-r', '--range',
        nargs=2, type=float, default=[0, 1],
        help='Integration range as two floats (start and stop). Default: [0, 1].'
    )
    parser.add_argument(
        '-s', '--slices',
        type=int, default=10 ** 6,
        help='Number of slices for integration. Default: 10^6.'
    )
    parser.add_argument(
        '-f', '--function',
        default='4/(1+x**2)',
        help='Mathematical function to integrate, as a string. Default: "4/(1+x**2)".'
    )
    parser.add_argument(
        '-n', '--name',
        default='Pi',
        help="Name of the function for output. Default: 'Pi'."
    )
    parser.add_argument(
        '-k', '--known-value',
        type=float,
        default=None,
        help='Known value for the integral, required if benchmarking.'
    )

    args = parser.parse_args()
    try:
        # Validate and create the function to integrate using the lower end of the integration range
        func_to_integrate = evaluate_expression(args.function, args.range[0])
        # Perform the integration
        integral_result = integrate(
            args.method, func_to_integrate, args.range, args.slices)
        # Rename the function if a new function has been provided and the name is still 'Pi'
        if args.function != '4/(1+x**2)' and args.name == 'Pi':
            args.name = args.function

        # Calculate and set integration error if applicable
        if args.name == 'Pi':
            integration_error = abs(np.pi - integral_result)
        elif args.known_value:
            integration_error = abs(args.known_value - integral_result)
        # this should never happen and is only provided to avoid linting errors
        else:
            raise ValueError("Unhandled condition")
        # Format and print the output
        format_and_print_output(
            args.name,
            args.method,
            args.slices,
            integral_result,
            integration_error
        )
    except ValueError as error:
        print(f'Error: {error}')


if __name__ == "__main__":
    main()
