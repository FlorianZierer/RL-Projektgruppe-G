"""Tabellen und Urteile."""
import pandas as pd

from .einstellungen import AREA, W_REF

pd.set_option('display.max_colwidth', 120)
KENNZAHLEN = ['kosten_eur_m2', 'diskomfort_Kh', 'J_ref', 'starts']


def tabelle(base):
    """Kennzahlen von B0 und B1, mit Kosten fürs ganze Haus."""
    t = base[['periode', 'regler', *KENNZAHLEN]].sort_values(['periode', 'regler'], ignore_index=True)
    return t.assign(kosten_eur_haus=AREA * t['kosten_eur_m2']).round(3)


def mittelwerte(ergebnis, base):
    """Kennzahlen je Periode und Variante, gemittelt über die Seeds. B0 und B1 stehen mit drin."""
    alle = pd.concat([ergebnis, base.rename(columns={'regler': 'variante'})])
    return alle.groupby(['periode', 'variante'])[KENNZAHLEN].mean()


def urteil(x, y, name_y):
    """Ein Satz über Regler x im Vergleich zu y. Unter 1 % Unterschied gelten sie als gleich."""
    dc = x['kosten_eur_m2'] - y['kosten_eur_m2']
    dd = x['diskomfort_Kh'] - y['diskomfort_Kh']
    if abs(dc) < 0.01 * y['kosten_eur_m2']:
        dc = 0
    if abs(dd) < max(0.01 * y['diskomfort_Kh'], 0.05):
        dd = 0

    if dc == 0 and dd == 0:
        return f'etwa gleich wie {name_y}'
    if dc <= 0 and dd <= 0:
        return f'besser als {name_y} in beiden Zielen'
    if dc >= 0 and dd >= 0:
        return f'schlechter als {name_y} in beiden Zielen'
    w = -AREA * dc / dd                                 # bei diesem Gewicht haben beide denselben Score
    if dc < 0:
        return f'günstiger, aber unbequemer als {name_y}: besser, solange 1 K·h weniger als {w:.1f} € wert ist'
    return f'bequemer, aber teurer als {name_y}: besser, sobald 1 K·h mehr als {w:.1f} € wert ist'


def urteile(ergebnis, base, referenz='R0_w10'):
    """Je Variante und Periode: Kennzahlen, Urteil gegen B1 und gegen die Referenz."""
    mittel = mittelwerte(ergebnis, base)
    zeilen = []
    for (periode, variante), agent in mittel.drop(index=['B0', 'B1'], level='variante').iterrows():
        zeile = {'variante': variante, 'periode': periode, 'kosten_eur_haus': AREA * agent['kosten_eur_m2'],
                 **agent[['diskomfort_Kh', 'J_ref', 'starts']]}
        for gegner in ['B1', referenz]:
            if gegner != variante and (periode, gegner) in mittel.index:
                zeile[f'gegen {gegner}'] = urteil(agent, mittel.loc[(periode, gegner)], gegner)
        zeilen.append(zeile)
    return pd.DataFrame(zeilen).round(2)


def antworten(u, sweep, referenz='R0_w10'):
    """Beantwortet die drei Fragen des Notebooks in Sätzen. u: Ergebnis von urteile()."""
    for periode, t in u.set_index('variante').groupby('periode'):
        print(f'\n=== {periode} ===')
        if referenz not in t.index:
            print(f'{referenz} ist noch nicht trainiert.')
            continue
        print(f'Frage 1: Die heutige Kostenfunktion ({referenz}) ist {t.loc[referenz, "gegen B1"]}.')

        if set(sweep) <= set(t.index):
            sinkt = t.loc[sweep, 'diskomfort_Kh'].is_monotonic_decreasing
            print(f'Frage 2: Mit steigendem w sinkt der Diskomfort {"" if sinkt else "nicht "}durchgehend. '
                  f'Bester Score: {t.loc[sweep, "J_ref"].idxmin()}.')
        else:
            print('Frage 2: w-Sweep noch unvollständig.')

        for name, neu in t.drop(index=sweep, errors='ignore').iterrows():
            prozent = 100 * (neu['J_ref'] / t.loc[referenz, 'J_ref'] - 1)
            print(f'Frage 3: {name}: Score {prozent:+.0f} % gegenüber {referenz}, {neu[f"gegen {referenz}"]}.')
