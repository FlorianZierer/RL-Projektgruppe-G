"""Regler B0 und B1, fertige Agenten bewerten, Jobs parallel ausführen."""
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from stable_baselines3 import DQN

from .einstellungen import AREA, B1_CFG, DAY, LAUF, PERIODEN, REF, W_REF, lauf_ordner
from .umgebung import fuer_dqn, make_env


def parallel(jobs, funktion, datei, schluessel):
    """Führt Jobs parallel aus und speichert jedes Ergebnis sofort als CSV. Was dort schon steht, wird übersprungen."""
    datei = LAUF.ausgabe / datei
    zeilen = pd.read_csv(datei).to_dict('records') if datei.exists() else []
    erledigt = [[z[k] for k in schluessel] for z in zeilen]
    offen = [job for job in jobs if [job[k] for k in schluessel] not in erledigt]
    print(f'{len(jobs)} Jobs, davon {len(offen)} offen')

    with ThreadPoolExecutor(LAUF.workers) as pool:
        laufend = {pool.submit(funktion, **job): [job[k] for k in schluessel] for job in offen}
        for future in as_completed(laufend):
            try:
                zeilen.append(future.result())
                pd.DataFrame(zeilen).to_csv(datei, index=False)
                print('  fertig:', *laufend[future])
            except Exception as fehler:                 # ein kaputter Lauf soll die anderen nicht stoppen
                print('  FEHLER:', *laufend[future], repr(fehler))
    return pd.DataFrame(zeilen)


def auswerten(env, politik, periode):
    """Fährt einen Regler über eine Periode. Bewertet wird immer gleich, egal wie trainiert wurde."""
    boptest = env.unwrapped
    try:
        obs, _ = env.reset()
        fertig = False
        while not fertig:
            obs, _, terminated, truncated, _ = env.step(politik(obs))
            fertig = terminated or truncated
        kpis = boptest.get_kpis()
        leistung = np.array(boptest.messwerte('reaPHeaPum_y', *PERIODEN[periode])['reaPHeaPum_y'])
    finally:
        boptest.stop()
    an = leistung > 50                                  # unter 50 W gilt die Wärmepumpe als aus
    return {'periode': periode, 'kosten_eur_m2': kpis['cost_tot'], 'diskomfort_Kh': kpis['tdis_tot'],
            'J_ref': AREA * kpis['cost_tot'] + W_REF * kpis['tdis_tot'], 'starts': int(np.sum(an[1:] & ~an[:-1]))}


def regler_b1(obs, vorlauf_h=5, puffer_K=0.25, boost_K=2.0, anteil=0.2):
    """B1: vor Belegungsbeginn vorheizen und bei günstigem Strom den Sollwert anheben (Werte aus Kilians Tuning)."""
    n = 25                                              # Prognose: jetzt + 24 Stunden
    untergrenze, preis = obs[1:1 + n], obs[1 + n:1 + 2 * n]
    sollwert = untergrenze[:vorlauf_h + 1].max()
    if sollwert >= 294.05:                              # Belegung: Untergrenze liegt bei 21 °C
        sollwert += puffer_K
        if preis[0] <= np.quantile(preis, anteil):
            sollwert += boost_K
    return np.array([sollwert], dtype=np.float32)


def fahre_baseline(regler, periode):
    start, ende = PERIODEN[periode]
    env = make_env(B1_CFG if regler == 'B1' else REF, start, ende - start, warmup=7 * DAY)
    if regler == 'B0':
        env.actions = []                                # nichts überschreiben: der eingebaute Regler läuft
        return {'regler': regler, **auswerten(env, lambda obs: [0.0], periode)}
    return {'regler': regler, **auswerten(env, regler_b1, periode)}


def baselines(perioden, datei):
    """B0 und B1 über die gegebenen Perioden fahren."""
    jobs = [{'regler': r, 'periode': p} for r in ['B0', 'B1'] for p in perioden]
    return parallel(jobs, fahre_baseline, datei, ['regler', 'periode'])


def kalibrierung(base):
    """Mittlere Kosten (€) und Diskomfort (K·h) von B0, für die Skalierung s(w)."""
    b0 = base[base['regler'] == 'B0']
    return {'A_c0': float(AREA * b0['kosten_eur_m2'].mean()), 'd0': float(b0['diskomfort_Kh'].mean())}


def bewerte(variante, seed, periode):
    """Fährt den fertigen Agenten über eine Validierungsperiode."""
    modell = DQN.load(lauf_ordner(variante, seed) / 'final_model.zip', device='cpu')
    start, ende = PERIODEN[periode]
    env = fuer_dqn(make_env(REF, start, ende - start, warmup=7 * DAY))
    ergebnis = auswerten(env, lambda obs: modell.predict(obs, deterministic=True)[0], periode)
    return {'variante': variante, 'seed': seed, **ergebnis}
