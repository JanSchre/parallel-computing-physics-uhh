'''Dieses Programm initialisiert MPI und gibt mit dem Modul a2_1_messages generierte 
Dummy-Nachrichten mit Prozessornummer, Prozessoranzahl und Erstellungszeitpunkt aus.'''

from mpi4py import MPI
from a2_1_messages import print_simple_message


def main():
    ''' Hauptprogramm, macht alles.'''
    # Pylint kann mpi4py nicht richtig auflösen, da es viel C-Code verwendet.
    # Daher wird hier die Fehlermeldung unterdrückt.
    # pylint: disable=no-member
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # Ausgabe der Nachrichten
    print_simple_message(rank, size)


if __name__ == "__main__":
    main()
