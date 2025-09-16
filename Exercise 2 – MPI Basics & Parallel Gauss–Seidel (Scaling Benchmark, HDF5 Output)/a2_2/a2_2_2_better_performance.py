""" Improved version of a2_2_poor_performance.py. Even distribution of the computing load to the
processes and improved communication with ring shift """

import numpy as np
from mpi4py import MPI
from a2_2_awesome_lib import initialize_matrix, calculate_stuff

def main(problem_size: int, iterations: int):
    """
    Perform parallel matrix computations using MPI.

    This program divides a matrix problem into smaller sections and distributes them 
    across MPI processes. Each process initializes its section of the matrix and 
    performs calculations for a specified number of iterations. During each iteration, 
    processes exchange border row information with their neighboring processes using 
    non-blocking Sendrecv calls.

    Parameters:
    problem_size (int): The size of the matrix to be processed.
    iterations (int): The number of iterations for which calculations will be performed.

    Each MPI process handles a block of the matrix, and communication occurs between 
    neighboring processes. The 'initialize_matrix' function is used to set up the initial 
    matrix block, and 'calculate_stuff' function is called in each iteration to perform 
    the necessary calculations.

    Note:
    - The last MPI process handles any leftover rows if the matrix size is not perfectly 
      divisible by the number of processes.
    """

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    world_size = comm.Get_size()

    # Calculate local matrix section
    block_size = int(np.floor(problem_size / world_size))

    if rank == world_size - 1:
        start_row = (world_size - 1) * block_size
        end_row = problem_size
    else:
        start_row = rank * block_size
        end_row = (rank + 1) * block_size

    matrix = initialize_matrix(start_row, end_row, problem_size)

    # Process neighbors
    upper_neighbour = (rank + 1) % world_size
    lower_neighbour = (rank - 1 + world_size) % world_size

    # Calculation
    for _ in range(iterations):

        # Ghost/Halo Layer Communication
        if rank % 2 == 0:
            recv_buffer = np.empty_like(matrix[1])
            print(
                f"rank: {rank} sends to {upper_neighbour} and receives from {lower_neighbour}")
            comm.Sendrecv(sendbuf=matrix[1], dest=upper_neighbour, recvbuf=recv_buffer,
                          source=lower_neighbour)
            matrix[-1] = recv_buffer
        else:
            recv_buffer = np.empty_like(matrix[-2])
            print(
                f"rank: {rank} sends to {lower_neighbour} and receives from {upper_neighbour}")
            comm.Sendrecv(sendbuf=matrix[-2], dest=upper_neighbour, recvbuf=recv_buffer,
                          source=lower_neighbour)
            matrix[0] = recv_buffer

        matrix = calculate_stuff(matrix)


if __name__ == "__main__":
    main(5689, 20)
    print("finished")
