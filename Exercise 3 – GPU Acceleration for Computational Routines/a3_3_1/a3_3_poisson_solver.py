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
    display_matrix = get_display_matrix(matrices[0], cli_params)

    # Rang 0 zeigt die Displaymatrix an
    if rank == 0:
        np.set_printoptions(precision=2, suppress=True)
        print(display_matrix)


def jacobi_solver_mpi(matrices, cli_params):
    """Paralleler PDE Solver mit dem Jacobi Verfahren

    Args:
        matrices (np.ndarray): Berechnungsmatrizen
        cli_params (PDEParameter): CLI Parameter

    Returns:
        dict: Ein dict mit statistischen Informationen
    """
    comm = MPI.COMM_WORLD
    world_size = comm.Get_size()
    rank = comm.Get_rank()

    # Bestimmen der Nachbarn
    next_rank = rank + 1
    previous_rank = rank - 1

    matrix_a = 0
    matrix_b = 1
    stop = False
    iterations = 0
    maxresiduum = np.array([0.0])

    if cli_params.is_termination_iter():
        # Für eine bessere Performance berechnen wir das maximale Residuum hier nur,
        # wenn die vorletzte Iteration erreicht ist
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
        if rank == 0:
            comm.Sendrecv(sendbuf=matrices[matrix_b, -2, :], dest=next_rank, sendtag=1,
                          recvbuf=matrices[matrix_b, -1, :], source=next_rank, recvtag=2)
        elif rank == world_size - 1:
            comm.Sendrecv(sendbuf=matrices[matrix_b, 1, :], dest=previous_rank, sendtag=2,
                          recvbuf=matrices[matrix_b, 0, :], source=previous_rank, recvtag=1)
        # Gerade und ungerade Prozesse werden unterschieden, damit ein zweiseitiger Ringshift
        # möglichst effizient passiert.
        elif rank % 2:
            comm.Sendrecv(sendbuf=matrices[matrix_b, -2, :], dest=next_rank, sendtag=1,
                          recvbuf=matrices[matrix_b, -1, :], source=next_rank, recvtag=2)
            comm.Sendrecv(sendbuf=matrices[matrix_b, 1, :], dest=previous_rank, sendtag=2,
                          recvbuf=matrices[matrix_b, 0, :], source=previous_rank, recvtag=1)
        else:
            comm.Sendrecv(sendbuf=matrices[matrix_b, 1, :], dest=previous_rank, sendtag=2,
                          recvbuf=matrices[matrix_b, 0, :], source=previous_rank, recvtag=1)
            comm.Sendrecv(sendbuf=matrices[matrix_b, -2, :], dest=next_rank, sendtag=1,
                          recvbuf=matrices[matrix_b, -1, :], source=next_rank, recvtag=2)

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
