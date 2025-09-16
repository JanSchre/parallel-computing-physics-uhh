"""
Modul zum Lösen der Poissongleichung.
"""
from ast import iter_child_nodes
import os
import time
import numpy as np
import h5py
# pylint: disable=E0611
from mpi4py import MPI
from a2_3_cli_helper import PDEParameter
from a2_3_pde_helper import init_matrices, get_display_matrix, _get_end_row, _get_start_row
from a2_3_pde_lib import iterate


def write_to_hdf5(cli_params, matrices, atomic_mode=False):
    """
    Writes data to an HDF5 file and adds attributes based on CLI parameters.

    Args:
        cli_params: The command-line arguments object containing parameters.
        matrices: The data matrices.
        atomic_mode: If True, writes to the file will be atomic. Default is False.
    """
    comm = MPI.COMM_WORLD
    world_size = comm.Get_size()
    rank = comm.Get_rank()

    # Determine local data extraction based on rank
    if rank == 0:
        local_data = matrices[0, :-1, :]
    elif rank == world_size - 1:
        local_data = matrices[0, 1:, :]
    else:
        local_data = matrices[0, 1:-1, :]

    # Global matrix shape
    global_matrix_shape = (cli_params.matrix_size, cli_params.matrix_size)
    chunk_size = (1, local_data.shape[1])
    # Write data to HDF5 file
    with h5py.File(cli_params.savefile, 'w', driver='mpio', comm=comm) as file:
        dset = file.create_dataset("/resultmatrix",
                                   data=np.zeros(global_matrix_shape, dtype=local_data.dtype),
                                   shape=global_matrix_shape,
                                   dtype=local_data.dtype, chunks=chunk_size)
        if atomic_mode:
            dset.atomic = True
        # Write local data to file
        start_row, _ = _get_start_row(rank, world_size, cli_params.matrix_size)
        end_row, _ = _get_end_row(rank, world_size, cli_params.matrix_size)
        dset[start_row:end_row, :] = local_data


def set_hdf5_attributes(file_path, dataset_name, cli_params, results):
    """
    Sets attributes in the specified HDF5 dataset within the given file.

    Args:
        file_path: Path to the HDF5 file.
        dataset_name: Name of the dataset within the HDF5 file.
        cli_params: Command-line parameters object.
        results: Dictionary containing computation results.
    """

    termination_iter = cli_params.is_termination_iter()
    termination_value = cli_params.get_termination_value()
    with h5py.File(file_path, 'a') as file:  # 'a' mode to append data
        dset = file[dataset_name]

        # Set basic attributes
        dset.attrs.create('user_parameter_system_size', cli_params.matrix_size)
        method = 'gauss' if cli_params.method == 1 else 'jacobi'
        dset.attrs.create('user_parameter_method', method)

        # Check for optional parameters and set them
        if termination_iter:
            dset.attrs.create('user_parameter_mode', 'iteration')
            dset.attrs.create('user_parameter_expected_iterations', termination_value)
        else:
            dset.attrs.create('user_parameter_mode', 'precision')
            dset.attrs.create('user_parameter_expected_precision', termination_value)

        # Setting additional results from the 'results' dictionary
        dset.attrs.create('result_iterations', results['iterations'])
        dset.attrs.create('result_precision', results['maxresiduum'])
        dset.attrs.create('result_duration', results['duration'])

        # Optionally, print all set attributes for verification
        print('Setting parameters')
        for attr_name in dset.attrs:
            print(f"{attr_name}: {dset.attrs[attr_name]}")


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
        results = {'iterations': iterations, 'maxresiduum': maxresiduum, 'duration': duration}
        print(f"Number of iterations: {iterations}")
        print(f"Precision: {maxresiduum}")
        print(f"Duration: {duration}")

    # Prüfen, ob savefile gesetzt ist
    if cli_params.savefile:

        # Check for file format
        if not cli_params.savefile.endswith('.h5') and not cli_params.savefile.endswith('.hdf5'):
            cli_params.savefile += '.h5'

        # Default to local path if only a filename is provided
        if not os.path.dirname(cli_params.savefile):
            cli_params.savefile = os.path.join('.', cli_params.savefile)
        write_to_hdf5(cli_params, matrices)
        if rank == 0:
            set_hdf5_attributes(cli_params.savefile, 'resultmatrix', cli_params, results)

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

        # Prüfe ob die Genauigkeit oder maximale Anzahl an Iterationen erreicht ist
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
