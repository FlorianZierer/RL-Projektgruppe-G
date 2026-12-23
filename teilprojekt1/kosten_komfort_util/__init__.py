"""Hilfsfunktionen für Kosten_gegen_Komfort.ipynb. Zuerst `einrichten(...)` aufrufen.

    einstellungen.py   Konstanten, Zeiträume, Ergebnisordner
    umgebung.py        BOPTEST-Umgebung mit austauschbarer Belohnung
    training.py        DQN-Training mit Zwischenständen
    auswertung.py      Regler B0 und B1, Agenten bewerten, Jobs parallel ausführen
    ergebnisse.py      Tabellen und Urteile
    plots.py           Diagramme

Was die Belohnungen R0 bis R4 bedeuten, steht im Notebook.
"""
from .auswertung import baselines, bewerte, kalibrierung, parallel
from .einstellungen import VAL, einrichten, lauf_ordner
from .ergebnisse import antworten, tabelle, urteile
from .plots import lambda_plot, pareto_plot
from .training import trainiere

__all__ = ['VAL', 'antworten', 'baselines', 'bewerte', 'einrichten', 'kalibrierung', 'lambda_plot', 'lauf_ordner',
           'parallel', 'pareto_plot', 'tabelle', 'trainiere', 'urteile']
