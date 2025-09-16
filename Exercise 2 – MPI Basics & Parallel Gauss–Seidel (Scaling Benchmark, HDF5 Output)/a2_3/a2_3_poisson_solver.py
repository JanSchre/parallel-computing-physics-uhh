"""
Modul zum Lösen der Poissongleichung.
"""
from ast import iter_child_nodes
import time
import numpy as np
# pylint: disable=E0611
from mpi4py import MPI
from a2_3_cli_helper import PDEParameter
from a2_3_pde_helper import init_matrices, get_display_matrix
from a2_3_pde_lib import iterate


def main(cli_params: PDEParameter):
    """Die Hauptfunktion

    Args:
        cli_params (PDEParameter): Die Parameter aus der Kommandozeile
    """
    # MPI Vorbereiten
    comm = MPI.COMM_WORLD
    world_size = comm.Get_size()
    rank = comm.Get_rank()

    # Initialisieren der Matrizen zur Berechnung
    matrices = init_matrices(cli_params)

    # Hier beginnt die Berechnung
    start_time = time.time()
    if cli_params.is_method_jacobi():
        # Jacobi Verfahren seriell und parallel unterscheiden
        if world_size == 1:
            iterations, maxresiduum = jacobi_solver(matrices, cli_params)
        else:
            iterations, maxresiduum = jacobi_solver_mpi(matrices, cli_params)
    elif cli_params.is_method_gauss():
        # Gauss Verfahren seriell und parallel unterscheiden
        if world_size == 1:
            iterations, maxresiduum = gauss_solver(matrices, cli_params)
        else:
            iterations, maxresiduum = gauss_solver_mpi(matrices, cli_params)
    end_time = time.time()

    # Ausgabe von Statistiken und der Lösung durch Rang 0
    if rank == 0:
        duration = end_time - start_time
        print(f"Number of iterations: {iterations}")
        print(f"Precision: {maxresiduum}")
        print(f"Duration: {duration}")

    # Zusammenstellen der Displaymatrix
    display_matrix = get_display_matrix(matrices[0], cli_params)

    # Rang 0 zeigt die Displaymatrix an
    if rank == 0:
        np.set_printoptions(precision=2, suppress=True)
        print(display_matrix)


def update_send_buffer(send_buffer, ghost_layer, max_residual, stop_iteration, calculate_maxres):
    """
    Update the send buffer for MPI communication in place.

    Args:
        ghost_layer: the ghost layer we want to pass to the process below
        send_buffer (np.ndarray): The pre-initialized send buffer.
        max_residual (float): The maximum residual calculated.
        stop_iteration (bool): Flag indicating whether to stop iteration.
        calculate_maxres (bool): Flag indicating whether to calculate max residual.
    """
    send_buffer[:-3] = ghost_layer
    send_buffer[-3] = max_residual
    send_buffer[-2] = 1 if stop_iteration else 0
    send_buffer[-1] = 1 if calculate_maxres else 0


def termination_and_race_condition(iterations, cli_params, stop_signal,
                                   req_recv_ref):
    """
    Handle the logic for stopping the iteration and calculating the maximum residual 
    based on the iteration count, parameters, and the stop signal.

    Args:
        iterations (int): The current iteration number.
        cli_params (PDEParameter): Parameters including method, precision, and iteration settings.
        stop_signal (np.ndarray): The array containing the stop signal.
        req_recv_ref (list of MPI.Request): Reference to store the receive request object.

    Returns:
        tuple: A tuple containing two booleans: stop_iteration and calculate_maxres.
    """
    termination_iter = cli_params.is_termination_iter()
    termination_value = cli_params.get_termination_value()
    comm = MPI.COMM_WORLD
    world_size = comm.Get_size()
    # Initialize Irecv only once
    if req_recv_ref[0] is None:
        req_recv_ref[0] = comm.Irecv(stop_signal, source=world_size - 1)

    # Wait for the signal if we get too far ahead
    if iterations >= stop_signal[1] + world_size - 1 and req_recv_ref[0] is not None:
        req_recv_ref[0].Wait()
        req_recv_ref[0] = None  # Reset the request after processing

    # Determine if the iteration should stop based on stop signal or termination conditions
    stop_iteration = stop_signal[0] < termination_value
    if not stop_iteration and termination_iter:
        stop_iteration = iterations >= termination_value - 1

    if termination_iter:
        calculate_maxres = iterations == termination_value - 1
    else:
        calculate_maxres = True

    return stop_iteration, calculate_maxres


def iterate_and_calculate_max_residual(matrices, calculate_maxres, prev_max_residual):
    """
    Perform iteration on matrices and calculate the maximum residual if required.

    Args:
        matrices: The matrices being processed.
        calculate_maxres (bool): Flag indicating whether to calculate max residual.
        prev_max_residual (float): The previous maximum residual.

    Returns:
        float: The updated maximum residual.
    """
    # Always perform iteration to update matrices in place
    current_max_residual = iterate(matrices, 0, 0, calculate_maxres)

    # Update the max residual if needed
    if calculate_maxres:
        return max(prev_max_residual, current_max_residual)
    return prev_max_residual


def receive_ghost_layer_from_above(comm, rank, matrices, recv_buffer):
    """
    Handles the receiving of the ghost layer, setting of flags, and updating the matrix.

    Args:
        comm (MPI.Comm): The MPI communicator.
        rank (int): The rank of the current MPI process.
        matrices: The matrices being processed.
        recv_buffer (np.ndarray): Buffer for receiving data.

    Returns: tuple: A tuple containing the maximum residual from above, stop_iteration flag,
    and calculate_maxres flag.
    """
    # Receive the ghost layer and flags from the process above
    comm.Recv(recv_buffer, source=rank - 1)

    # Update the first row of the local matrix with the received ghost layer
    matrices[0, 0, :] = recv_buffer[:-3]

    # Extract the maximum residual, stop iteration flag, and calculate maxres flag from the buffer
    max_res_from_above = recv_buffer[-3]
    stop_iteration = recv_buffer[-2] > 0.5
    calculate_maxres = recv_buffer[-1] > 0.5

    return max_res_from_above, stop_iteration, calculate_maxres


def gauss_solver_mpi(matrices, cli_params):
    """
    Parallel PDE Solver using the Gauss-Seidel method with MPI. This function handles
    two separate ghost layers and ensures in-place modifications of the matrix.

    Args:
        matrices: a 3d array containing the matrix we want to iterate
        cli_params (PDEParameter): Parameters including method, precision,
                                   and iteration settings.

    Returns:
        tuple: A tuple containing the number of iterations performed and the
               maximum residual achieved.
    """
    comm = MPI.COMM_WORLD
    world_size = comm.Get_size()
    rank = comm.Get_rank()
    iterations = 0
    send_buffer = np.empty(matrices[0].shape[1] + 3, dtype=np.float64)
    recv_buffer = np.empty(matrices[0].shape[1] + 3, dtype=np.float64)
    stop_signal = np.array([np.infty, 0], dtype=np.float64)
    req_recv_ref = [None]
    stop_iteration = False
    while True:
        max_residual = None
        if rank == 0:

            stop_iteration, calculate_maxres = termination_and_race_condition(iterations,
                                                                              cli_params,
                                                                              stop_signal,
                                                                              req_recv_ref)

            if iterations == 0:
                max_residual = iterate_and_calculate_max_residual(matrices, calculate_maxres, 0)

            else:
                # start a receive request from the process below
                req_recv = comm.Irecv(matrices[0, -1, :], source=rank + 1)
                # calculate the main part of the matrix
                max_residual = iterate_and_calculate_max_residual(matrices[0:1, :-1, :],
                                                                  calculate_maxres, 0)
                # wait for the ghost layer below to process the last row
                req_recv.Wait()
                # calculate first row and update max residual
                max_residual = iterate_and_calculate_max_residual(matrices[0:1, -3:, :],
                                                                  calculate_maxres, max_residual)
            # write ghost layer max res and flags to buffer
            update_send_buffer(send_buffer, matrices[0, -2, :], max_residual, stop_iteration,
                               calculate_maxres)
            # send ghost layer and max res and flags to next process
            comm.Isend(send_buffer, dest=rank + 1)

        # Actions for all ranks which are not the first or last
        if rank not in (0, world_size - 1):
            max_residual, stop_iteration, calculate_maxres = receive_ghost_layer_from_above(
                comm, rank, matrices, recv_buffer)
            max_residual = iterate_and_calculate_max_residual(matrices[0:1, :3, :],
                                                              calculate_maxres, max_residual)
            comm.Isend(matrices[0, 1, :], dest=rank - 1)
            if iterations == 0:
                # For the first iteration, process the entire matrix except the first row
                max_residual = iterate_and_calculate_max_residual(matrices[0:1, 1:, :],
                                                                  calculate_maxres, max_residual)

            else:
                # For all other iterations we split not only the first line but the last line too to
                # process the matrix asynchronous
                req_recv = comm.Irecv(matrices[0, -1, :], source=rank + 1)

                max_residual = iterate_and_calculate_max_residual(matrices[0:1, 1:-1, :],
                                                                  calculate_maxres, max_residual)

                req_recv.Wait()

                max_residual = iterate_and_calculate_max_residual(matrices[0:1, -3:, :],
                                                                  calculate_maxres,
                                                                  max_residual)

            update_send_buffer(send_buffer, matrices[0, -2, :], max_residual, stop_iteration,
                               calculate_maxres)

            comm.Isend(send_buffer, dest=rank + 1)

        if rank == world_size - 1:
            max_residual, stop_iteration, calculate_maxres = receive_ghost_layer_from_above(
                comm, rank, matrices, recv_buffer)

            max_residual = iterate_and_calculate_max_residual(matrices[0:1, :3, :],
                                                              calculate_maxres, max_residual)

            comm.Isend(matrices[0, 1, :], dest=rank - 1)

            # Process the entire local matrix (no ghost layer to receive from below)
            max_residual = iterate_and_calculate_max_residual(matrices[0:1, 1:, :],
                                                              calculate_maxres, max_residual)

            if not stop_iteration:  # Only send a signal if not already terminating
                if calculate_maxres:
                    stop_signal[0] = max_residual
                else:
                    stop_signal[0] = np.infty

                stop_signal[1] = iterations
                comm.Isend(stop_signal, dest=0)
        iterations += 1

        if stop_iteration:
            break

    return iterations, max_residual


def jacobi_solver(matrices, cli_params):
    """Serieller PDE Solver mit dem Jacobi Verfahren

    Args:
        matrices (np.ndarray): Die Berechnungsmatrizen
        cli_params (PDEParams): Die Parameter aus der CLI

    Returns:
        iterations, maxresiduum: Die Anzahl der benutzen Iterationen
        und die erreichte Genauigkeit
    """
    matrix_a = 0
    matrix_b = 1
    stop = False
    iterations = 0

    if cli_params.is_termination_iter():
        # Für eine bessere Performance berechnen wir das maximale Residuum hier nur,
        # wenn die Vorletzte Iteration erreicht ist
        calculate_maxres_iteration = cli_params.get_termination_value() - 1
        calculate_maxres = False
    else:
        # Iterations wird für Precision auf 1 gesetzt. Wir nutzen das Setzen auf 0 zum Abbruch
        calculate_maxres = True

    while not stop:
        maxresiduum = iterate(matrices, matrix_a, matrix_b, calculate_maxres)
        matrix_a, matrix_b = matrix_b, matrix_a

        # Erhöhe die Anzahl der durchgeführten Iterationen
        iterations += 1

        # Prüfe, ob die Genauigkeit oder maximale Anzahl an Iterationen erreicht ist
        if cli_params.is_termination_prec():
            stop = maxresiduum < cli_params.get_termination_value()
        else:
            stop = iterations >= cli_params.get_termination_value()
            calculate_maxres = iterations == calculate_maxres_iteration
    return iterations, maxresiduum


def gauss_solver(matrices, cli_params):
    """Serieller PDE Solver mit dem Gauss-Seidel Verfahren

    Args:
        matrices (np.ndarray): Die Berechnungsmatrizen
        cli_params (PDEParams): Die Parameter aus der CLI

    Returns:
        iterations, maxresiduum: Die Anzahl der benutzen Iterationen
        und die erreichte Genauigkeit
    """
    stop = False
    iterations = 0

    if cli_params.is_termination_iter():
        # Für eine bessere Performance berechnen wir das maximale Residuum hier nur,
        # wenn die Vorletzte Iteration erreicht ist
        calculate_maxres_iteration = cli_params.get_termination_value() - 1
        calculate_maxres = False
    else:
        # Iterations wird für Precision auf 1 gesetzt. Wir nutzen das Setzen auf 0 zum Abbruch
        calculate_maxres = True

    while not stop:
        maxresiduum = iterate(matrices, 0, 0, calculate_maxres)

        # Erhöhe die Anzahl der durchgeführten Iterationen
        iterations += 1

        # Prüfe ob die Genauigkeit oder maximale Anzahl an Iterationen erreicht ist
        if cli_params.is_termination_prec():
            stop = maxresiduum < cli_params.get_termination_value()
        else:
            stop = iterations >= cli_params.get_termination_value()
            calculate_maxres = iterations == calculate_maxres_iteration
    return iterations, maxresiduum


if __name__ == "__main__":
    params = PDEParameter()
    main(params)
