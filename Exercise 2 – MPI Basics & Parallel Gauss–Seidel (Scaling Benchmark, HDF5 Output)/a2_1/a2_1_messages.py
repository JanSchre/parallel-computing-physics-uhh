"""Modul zur Erzeugung und Ausgabe von Nachrichten.
"""
from datetime import datetime
from socket import gethostname
import numpy as np


class DummyMessage():
    # Pylint: Da es sich um eine Dummyklasse handelt, ignorieren wir hier pylint R0903
    """Eine Dummynachricht mit bestimmter Größe.
    """

    def __init__(self, rank: int, world_size: int):
        """Inititalisiert eine neue DummyMessage

        Beim Versenden von Objekten dieser Klasse wird ein Text übertragen,
        der den Erstellungszeitpunkt und Host beinhaltet.
        Außerdem werden 100MB Testdaten mit übertragen.

        Args:
            rank (int): Der Rang des Senders
            world_size (int): Die Weltgröße
            hostname (str): Der Hostname
            timestring (str): Der Zeitpunkt
        """
        self.rank = rank
        self.world_size = world_size
        self.timestamp = datetime.now()
        self.timestring = self.timestamp.strftime('%H:%M:%S.%f')
        self.hostname = gethostname()
        # Allokiere 100MB an Testdaten die mit versendet werden sollen.
        self.data = np.empty(12500000, dtype=np.int64)

    def get_text(self) -> str:
        """Gibt einen Text zu Repräsentation der Nachricht aus.

        Returns:
            str: Der Text zur Ausgabe
        """
        return "Ich bin Prozess {:>02d} von {:>02d} auf {}. Ich wurde um {} erzeugt.".format(
            self.rank, self.world_size, self.hostname, self.timestring)


def generate_simple_message(rank: int, world_size: int) -> DummyMessage:
    """Erzeugt eine Nachricht.

    Args:
        rank (int): Der Rang des Prozess
        world_size (int): Die Weltgröße des Communicators.

    Retruns:
        DummyMessage: Die Zeichenkette.
    """
    message = DummyMessage(rank, world_size)
    return message


def print_simple_message(rank: int, world_size: int):
    """Gibt die geforderte Zeichenfolge für Aufgabe 7_1_1 auf der Kommandozeile aus.

    Args:
        rank (int): Der Rang des Prozess.
        world_size (int): Die Weltgröße des Communicators.
    """
    print(generate_simple_message(rank, world_size).get_text())


def print_communicated_message(sender: int, message: DummyMessage):
    """Gibt die kommunizierte Nachricht zu Aufgabe 7_1_2 auf der Kommandozeile aus.

    Args:
        sender (int): Der Sender der Nachricht
        message (str): Der Empfänger der Nachricht
    """
    print("Nachricht von {:>02d}: {}".format(sender, message.get_text()))


def print_time_delta(message_a: DummyMessage, message_b: DummyMessage):
    """Berechnet den Zeitunterschied zwischen zwei Nachrichten des gleichen Senders

    Args:
        message_a (DummyMessage): Nachricht 1
        message_b (DummyMessage): Nachricht 2
    """
    assert message_a.rank == message_b.rank
    time_delta = (message_b.timestamp - message_a.timestamp).total_seconds()
    print("Die DummyMessages von Rang {:>02d} auf {} haben eine Zeitdifferenz von {:.2f} Sekunden".format(
        message_a.rank, message_a.hostname, time_delta))
