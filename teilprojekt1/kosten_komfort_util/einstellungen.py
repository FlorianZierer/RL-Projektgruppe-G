"""Konstanten, Zeiträume und Ergebnisordner. Die Werte stammen aus Kilians Notebook und müssen dazu passen."""
from pathlib import Path
from types import SimpleNamespace

PROJEKT = Path(__file__).resolve().parents[2]

URL = 'http://127.0.0.1:8000'
HOUR, DAY = 3600, 86400       # in Sekunden
AREA = 192.0                  # m², BOPTEST rechnet Kosten in €/m²
W_REF = 10.0                  # Bewertungsgewicht in € pro K·h
SICHERN_ALLE = 1000           # Trainingsschritte zwischen zwei Zwischenständen

# Zeiträume als (Start, Ende) im Jahr. Trainiert wird nur außerhalb davon.
TEST = {'peak_heat_day': (16 * DAY, 30 * DAY), 'typical_heat_day': (108 * DAY, 122 * DAY)}
VAL = {'val_kalt': (316 * DAY, 330 * DAY), 'val_mild': (65 * DAY, 79 * DAY)}
SOMMER = (159 * DAY, 253 * DAY)
PERIODEN = {**TEST, **VAL}

# Was der Agent sieht (mit Wertebereich) und steuert
REF = {
    'actions': ['oveHeaPumY_u'],
    'observations': {
        'time': (0, 7 * DAY),
        'reaTZon_y': (288.15, 298.15),
        'TDryBul': (263.15, 293.15),
        'PriceElectricPowerHighlyDynamic': (0.20, 0.28),
        'LowerSetp[1]': (288.15, 298.15),
    },
    'predictive_period': 12 * HOUR,
}
B1_CFG = {
    'actions': ['oveTSet_u'],
    'observations': {
        'reaTZon_y': (288.15, 298.15),
        'LowerSetp[1]': (288.15, 298.15),
        'PriceElectricPowerHighlyDynamic': (0.20, 0.28),
    },
    'predictive_period': 24 * HOUR,
}
DQN_REF = {
    'learning_rate': 5e-4, 'buffer_size': 100_000, 'learning_starts': 1_000, 'batch_size': 64, 'gamma': 0.99,
    'train_freq': 1, 'gradient_steps': 1, 'target_update_interval': 1_000,
    'exploration_fraction': 0.2, 'exploration_final_eps': 0.05, 'policy_kwargs': {'net_arch': [64, 64]},
}

LAUF = SimpleNamespace()      # ausgabe, workers, schritte: werden in einrichten() gesetzt


def einrichten(probelauf, workers, schritte):
    """Übernimmt die Einstellungen aus dem Notebook und legt den Ergebnisordner an."""
    LAUF.ausgabe = PROJEKT / 'ergebnisse' / ('kostenfunktion_probelauf' if probelauf else 'kostenfunktion')
    LAUF.ausgabe.mkdir(parents=True, exist_ok=True)
    LAUF.workers = workers
    LAUF.schritte = schritte
    return LAUF.ausgabe


def lauf_ordner(name, seed):
    return LAUF.ausgabe / 'runs' / f'{name}_seed{seed}'
