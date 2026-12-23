"""Diagramme."""
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3.common.monitor import load_results

from .einstellungen import AREA, LAUF, W_REF, lauf_ordner
from .ergebnisse import mittelwerte


def pareto_plot(ergebnis, base, sweep):
    """Kosten gegen Diskomfort, ein Diagramm je Periode. Die R0-Varianten aus `sweep` werden verbunden."""
    mittel = mittelwerte(ergebnis, base)
    perioden = ergebnis['periode'].unique()
    fig, achsen = plt.subplots(1, len(perioden), figsize=(7 * len(perioden), 5.5), squeeze=False)
    for ax, periode in zip(achsen[0], perioden):
        zeichne_periode(ax, mittel.loc[periode], sweep)
        ax.set_title(periode)
    fig.suptitle('Validierung: Kosten gegen Diskomfort, unten links ist besser')
    fig.tight_layout()
    fig.savefig(LAUF.ausgabe / 'pareto.png', dpi=150)
    plt.show()


def zeichne_periode(ax, punkte, sweep):
    for name, p in punkte.iterrows():
        stil = {'color': 'black', 'marker': 's' if name == 'B0' else 'D'} if name in ['B0', 'B1'] else {}
        ax.scatter(p['kosten_eur_m2'], p['diskomfort_Kh'], s=70, zorder=3, label=name, **stil)
    linie = punkte.reindex(sweep).dropna()
    ax.plot(linie['kosten_eur_m2'], linie['diskomfort_Kh'], color='gray', lw=1, label='R0: w-Sweep')

    kosten = np.linspace(*ax.get_xlim(), 100)
    diskomfort = (punkte.loc['B1', 'J_ref'] - AREA * kosten) / W_REF
    ax.plot(kosten, diskomfort.clip(0), ':', color='black', lw=1, label='gleicher Score wie B1')

    ax.set_yscale('symlog', linthresh=1)
    ax.set(xlabel='Kosten [€/m²]', ylabel='Diskomfort [K·h]')
    ax.legend(fontsize=8)


def lambda_plot():
    """R3: Verlauf von λ und Diskomfort über das Training (Seed 1)."""
    ordner = lauf_ordner('R3_lagrange', 1)
    if not (ordner / 'final_model.zip').exists():
        print('R3 ist noch nicht trainiert.')
        return
    # Nach einem Abbruch stehen manche Wochen doppelt in der Datei, es zählt der letzte Eintrag.
    verlauf = load_results(str(ordner)).drop_duplicates('woche', keep='last')
    verlauf.plot(x='woche', y=['lambda', 'diskomfort_Kh'], subplots=True, figsize=(8, 5), xlabel='Trainingswoche',
                 title=['Gewicht λ [€/K·h]', 'Diskomfort je Woche [K·h]'], legend=False)
    plt.tight_layout()
    plt.savefig(LAUF.ausgabe / 'r3_lambda.png', dpi=150)
    plt.show()
