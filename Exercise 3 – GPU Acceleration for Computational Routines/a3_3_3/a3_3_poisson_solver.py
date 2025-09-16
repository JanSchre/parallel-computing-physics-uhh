"""
Modul zum Lösen der Poissongleichung.
"""
from ast import iter_child_nodes
import time
import numpy as np
# pylint: disable=E0611
from mpi4py import MPI
from a3_3_cli_helper import PDEParameter
from a3_3_pde_helper import init_matrices, get_display_matrix
from a3_3_pde_lib import iterate, iterate_gpu
from numba import cuda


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

    if cli_params.use_gpu():
        rows, cols = matrices[0].shape
        new_shape = (2, rows, cols)
        d_matrices = cuda.device_array(new_shape, dtype=matrices[0].dtype)
        d_matrices[0] = cuda.to_device(matrices[0])
        d_matrices[1] = cuda.to_device(matrices[1])
        matrices = d_matrices

    # Hier beginnt die Berechnung
    start_time = time.time()
    # Jacobi Verfahren seriell und parallel unterscheiden
    if world_size == 1:
        iterations, maxresiduum = jacobi_solver(matrices, cli_params)
    else:
        iterations, maxresiduum = jacobi_solver_mpi(matrices, cli_params)

    end_time = time.time()

    # Ausgabe von Statistiken und der Lösung durch Rang 0
    if rank == 0:
        duration = end_time - start_time
        print(f"Number of iterations: {iterations}")
        print(f"Precision: {maxresiduum}")
        print(f"Duration: {duration}")

    # Zusammenstellen der Displaymatrix
    if cli_params.use_gpu():
        display_matrix = get_display_matrix(matrices[0].copy_to_host(), cli_params)
    else:
        display_matrix = get_display_matrix(matrices[0], cli_params)

    # Rang 0 zeigt die Displaymatrix an
    if rank == 0:
        np.set_printoptions(precision=2, suppress=True)
        print(display_matrix)


def jacobi_mpi_comm(cli_params, matrices, matrix_b,
                    receivebuffer_above, receivebuffer_below):
    """
    Handles MPI communication for different ranks in a parallel Jacobi solver.

    Args:
    rank (int): The rank of the current process.
    world_size (int): The total number of processes.
    matrices (array): The array of matrices being processed.
    comm (MPI.Comm): The MPI communicator.
    next_rank (int): The rank of the next process.
    previous_rank (int): The rank of the previous process.
    receivebuffer_above (array): Buffer to receive data from the above process.
    receivebuffer_below (array): Buffer to receive data from the below process.
    cli_params (object): Object to check if GPU is used.
    matrix_b (int): Index of the matrix being processed.

    Returns:
    None
    """
    comm = MPI.COMM_WORLD
    world_size = comm.Get_size()
    rank = comm.Get_rank()

    # Bestimmen der Nachbarn
    next_rank = rank + 1
    previous_rank = rank - 1

    if rank == 0:
        if cli_params.use_gpu():
            sendbuffer_below = matrices[matrix_b, -2, :].copy_to_host()
            comm.Sendrecv(sendbuf=sendbuffer_below, dest=next_rank, sendtag=1,
                          recvbuf=receivebuffer_below, source=next_rank, recvtag=2)
            matrices[matrix_b, -1, :] = cuda.to_device(receivebuffer_below)
        else:
            comm.Sendrecv(sendbuf=matrices[matrix_b, -2, :], dest=next_rank, sendtag=1,
                          recvbuf=matrices[matrix_b, -1, :], source=next_rank, recvtag=2)

    elif rank == world_size - 1:
        if cli_params.use_gpu():
            sendbuffer_above = matrices[matrix_b, 1, :].copy_to_host()
            comm.Sendrecv(sendbuf=sendbuffer_above, dest=previous_rank, sendtag=2,
                          recvbuf=receivebuffer_above, source=previous_rank, recvtag=1)
            matrices[matrix_b, 0, :] = cuda.to_device(receivebuffer_above)
        else:
            comm.Sendrecv(sendbuf=matrices[matrix_b, 1, :], dest=previous_rank, sendtag=2,
                          recvbuf=matrices[matrix_b, 0, :], source=previous_rank, recvtag=1)

    elif rank % 2 == 0:
        if cli_params.use_gpu():
            sendbuffer_below = matrices[matrix_b, -2, :].copy_to_host()
            sendbuffer_above = matrices[matrix_b, 1, :].copy_to_host()
            comm.Sendrecv(sendbuf=sendbuffer_below, dest=next_rank, sendtag=1,
                          recvbuf=receivebuffer_below, source=next_rank, recvtag=2)
            comm.Sendrecv(sendbuf=sendbuffer_above, dest=previous_rank, sendtag=2,
                          recvbuf=receivebuffer_above, source=previous_rank, recvtag=1)
            matrices[matrix_b, -1, :] = cuda.to_device(receivebuffer_below)
            matrices[matrix_b, 0, :] = cuda.to_device(receivebuffer_above)
        else:
            comm.Sendrecv(sendbuf=matrices[matrix_b, -2, :], dest=next_rank, sendtag=1,
                          recvbuf=matrices[matrix_b, -1, :], source=next_rank, recvtag=2)
            comm.Sendrecv(sendbuf=matrices[matrix_b, 1, :], dest=previous_rank, sendtag=2,
                          recvbuf=matrices[matrix_b, 0, :], source=previous_rank, recvtag=1)

    else:
        if cli_params.use_gpu():
            sendbuffer_above = matrices[matrix_b, 1, :].copy_to_host()
            sendbuffer_below = matrices[matrix_b, -2, :].copy_to_host()
            comm.Sendrecv(sendbuf=sendbuffer_above, dest=previous_rank, sendtag=2,
                          recvbuf=receivebuffer_above, source=previous_rank, recvtag=1)
            comm.Sendrecv(sendbuf=sendbuffer_below, dest=next_rank, sendtag=1,
                          recvbuf=receivebuffer_below, source=next_rank, recvtag=2)
            matrices[matrix_b, 0, :] = cuda.to_device(receivebuffer_above)
            matrices[matrix_b, -1, :] = cuda.to_device(receivebuffer_below)
        else:
            comm.Sendrecv(sendbuf=matrices[matrix_b, 1, :], dest=previous_rank, sendtag=2,
                          recvbuf=matrices[matrix_b, 0, :], source=previous_rank, recvtag=1)
            comm.Sendrecv(sendbuf=matrices[matrix_b, -2, :], dest=next_rank, sendtag=1,
                          recvbuf=matrices[matrix_b, -1, :], source=next_rank, recvtag=2)


def jacobi_solver_mpi(matrices, cli_params):
    """Paralleler PDE Solver mit dem Jacobi Verfahren

    Args:
        matrices (np.ndarray): Berechnungsmatrizen
        cli_params (PDEParameter): CLI Parameter

    Returns:
        dict: Ein dict mit statistischen Informationen
    """

    comm = MPI.COMM_WORLD

    matrix_a = 0
    matrix_b = 1
    receivebuffer_above = np.empty(cli_params.matrix_size)
    receivebuffer_below = np.empty(cli_params.matrix_size)
    stop = False
    iterations = 0
    maxresiduum = np.array([0.0])

    if cli_params.is_termination_iter():
        # Für eine bessere Performance berechnen wir das maximale Residuum hier nur,
        # wenn die Vorletzte Iteration erreicht ist
        calculate_maxres_iteration = cli_params.get_termination_value() - 1
        calculate_maxres = False
    else:
        # Iterations wird für Precision auf 1 gesetzt. Wir nutzen das Setzen auf 0 zum Abbruch
        calculate_maxres = True

    while not stop:
        if cli_params.use_gpu():
            maxresiduum[0] = iterate_gpu(matrices, matrix_a, matrix_b, calculate_maxres)
        else:
            maxresiduum[0] = iterate(matrices, matrix_a, matrix_b, calculate_maxres)

        # Austauschen der Ghostlayer mit Sendrecv. Dadruch erhält man effektiv einen Ringshift
        # Als Alternative kann auch nicht blockierende Kommunikation verwendet werden.
        # Hinweis: Bei leichter Lastungleich kann hier eine Barriere entstehen, weil die Prozesse
        # auf die Nachbarn warten.
        jacobi_mpi_comm(cli_params, matrices, matrix_b,
                        receivebuffer_above, receivebuffer_below)
        matrix_a, matrix_b = matrix_b, matrix_a

        # Erhöhe die Anzahl der durchgeführten Iterationen
        iterations += 1

        # Prüfe ob die Genauigkeit oder maximale Anzahl an Iterationen erreicht ist
        if cli_params.is_termination_prec():
            comm.Allreduce(maxresiduum, maxresiduum, MPI.MAX)
            stop = maxresiduum < cli_params.get_termination_value()
        else:
            stop = iterations >= cli_params.get_termination_value()
            calculate_maxres = iterations == calculate_maxres_iteration

    comm.Allreduce(maxresiduum, maxresiduum, MPI.MAX)
    return iterations, maxresiduum[0]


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
    maxresiduum = np.array([0.0])

    if cli_params.is_termination_iter():
        # Für eine bessere Performance berechnen wir das maximale Residuum hier nur,
        # wenn die Vorletzte Iteration erreicht ist
        calculate_maxres_iteration = cli_params.get_termination_value() - 1
        calculate_maxres = False
    else:
        # Iterations wird für Precision auf 1 gesetzt. Wir nutzen das Setzen auf 0 zum Abbruch
        calculate_maxres = True

    while not stop:
        if cli_params.use_gpu():
            maxresiduum[0] = iterate_gpu(matrices, matrix_a, matrix_b, calculate_maxres)
        else:
            maxresiduum[0] = iterate(matrices, matrix_a, matrix_b, calculate_maxres)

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


if __name__ == "__main__":
    params = PDEParameter()
    main(params)
