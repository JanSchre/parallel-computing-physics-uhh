"""Dieses Programm erstellt eine MPI-World. Jeder Worker sendet eine Nachricht an den 
Master (Rang 0). Der Master erstellt für sich selbst eine Nachricht, sammelt alle Nachrichten
und gibt sie mit aufsteigender Prozessnummer aus."""

from mpi4py import MPI
import a2_1_messages as msg


def main():
    """ Hauptprogramm, das alles enthält."""
    # Initialisierung von MPI
    # Pylint kann mpi4py nicht richtig auflösen, da es viel C-Code verwendet.
    # Daher wird hier die Fehlermeldung unterdrückt.
    # pylint: disable=no-member
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    message = msg.generate_simple_message(rank, size)

    # Ausgabe der Nachrichten
    if rank != 0:
        comm.send(message, dest=0)
    if rank == 0:  # stellt im Gegensatz zu if-else auf jeden Fall sicher, dass zuerst
        # alle rank != 0 ausgeführt werden
        message_list = [0] * size
        message_list[0] = (1, message)
        for i in range(2, size+1):
            received_message = comm.recv(source=i-1)
            message_list[i-1] = (i, received_message)
        # Sortieren nach Rang-ID
        message_list.sort(key=lambda x: x[0])
        for _, single_message in message_list:
            msg.print_communicated_message(rank, single_message)


if __name__ == "__main__":
    main()
