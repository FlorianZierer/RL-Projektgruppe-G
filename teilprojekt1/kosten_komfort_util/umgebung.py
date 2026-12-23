"""BOPTEST-Umgebung, deren Belohnung aus dem Notebook kommt."""
import random
import sys
from functools import partial

import numpy as np

from .einstellungen import AREA, DAY, DQN_REF, HOUR, LAUF, PERIODEN, PROJEKT, SOMMER, URL, W_REF

sys.path.insert(0, str(PROJEKT / 'boptestGymService'))
from boptestGymEnv import BoptestGymEnv, DiscretizedActionWrapper, NormalizedObservationWrapper  # noqa: E402


class BoptestEnvTP1(BoptestGymEnv):
    """BOPTEST-Umgebung, deren Belohnung aus dem Notebook kommt. Ohne `belohnung` gilt R0 mit w = 10."""

    def __init__(self, *args, kal=None, belohnung=None, nach_episode=None, seed=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.http.request = partial(self.http.request, timeout=1200)     # sonst wartet eine Anfrage evtl. ewig
        self.kal = kal
        self.belohnung = belohnung
        self.nach_episode = nach_episode    # nur R3: passt λ nach jeder Episode an
        self.seed = seed
        self.lam = W_REF
        self.episode = 0

    # ---- Bausteine für die Formeln im Notebook ----

    def skala(self, gewicht):
        """s(w): B0 bekommt bei jedem Gewicht dieselbe Belohnungssumme wie bei w = 10."""
        kosten, diskomfort = self.kal['A_c0'], self.kal['d0']
        return (kosten + W_REF * diskomfort) / (kosten + gewicht * diskomfort)

    def verdichter_startet(self):
        """1, wenn der Verdichter in diesem Schritt angeht, sonst 0. Unter 1 % gilt er als aus."""
        return int(self.stellsignal_vorher <= 0.01 < self.stellsignal)

    def komfort_integral(self, potenz=1, puffer_K=0.0):
        """Abweichung vom Komfortbereich im letzten Schritt, hoch `potenz`, über die Zeit integriert (K^p·h)."""
        grenzen_zeit, untere, obere = self.grenzen
        beginn = float(grenzen_zeit[0])
        verlauf = self.messwerte('reaTZon_y', beginn, beginn + self.step_period)
        zeit, temperatur = np.array(verlauf['time']), np.array(verlauf['reaTZon_y'])

        # Die Grenzen sind Stufen: Es gilt immer der letzte Wert davor.
        i = np.clip(np.searchsorted(grenzen_zeit, zeit, side='right') - 1, 0, len(grenzen_zeit) - 1)
        zu_kalt = np.maximum(0, untere[i] + puffer_K - temperatur)
        zu_warm = np.maximum(0, temperatur - obere[i])
        return float(np.trapezoid(zu_kalt ** potenz + zu_warm ** potenz, zeit)) / HOUR

    def erkundung_laeuft(self):
        """True, solange der Agent noch viel zufällig ausprobiert."""
        schritte_bisher = self.episode * self.max_episode_length / self.step_period
        return schritte_bisher < DQN_REF['exploration_fraction'] * LAUF.schritte

    # ---- Abfragen an BOPTEST ----

    def messwerte(self, name, start, ende):
        anfrage = {'point_names': [name], 'start_time': start, 'final_time': ende}
        return self.http.put(f'{self.url}/results/{self.testid}', json=anfrage).json()['payload']

    def hole_grenzen(self):
        """Komfortgrenzen für den nächsten Schritt: Zeiten, untere, obere Grenze."""
        namen = ['LowerSetp[1]', 'UpperSetp[1]']
        anfrage = {'point_names': namen, 'horizon': self.step_period, 'interval': 300}
        prognose = self.http.put(f'{self.url}/forecast/{self.testid}', json=anfrage).json()['payload']
        return [np.array(prognose[name]) for name in ['time', *namen]]

    # ---- Ablauf einer Episode ----

    def trainingswoche(self):
        """Zufälliger Start außerhalb der gesperrten Zeiträume. Gleicher Seed -> gleiche Wochen je Variante."""
        zufall = random.Random(1_000_003 * self.seed + self.episode)
        while True:
            start = zufall.randint(0, 365 * DAY - self.max_episode_length)
            ende = start + self.max_episode_length
            if all(ende <= a or start >= b for a, b in self.excluding_periods):
                return start

    def reset(self, seed=None, options=None):
        self.episode += 1
        self.diskomfort_episode = 0.0
        self.stellsignal = 0.0
        self.kpis_vorher = {'cost_tot': 0.0, 'tdis_tot': 0.0}
        if self.seed is not None:
            self.start_time = self.trainingswoche()
        ergebnis = super().reset(seed=seed, options=options)
        if self.belohnung:
            self.grenzen = self.hole_grenzen()
        return ergebnis

    def step(self, action):
        self.stellsignal_vorher = self.stellsignal
        self.stellsignal = float(action[0])
        obs, belohnung, terminated, truncated, _ = super().step(action)
        if self.nach_episode and (terminated or truncated):
            self.lam = float(self.nach_episode(self, self.diskomfort_episode))
        info = {'woche': self.episode, 'diskomfort_Kh': self.diskomfort_episode, 'lambda': self.lam}   # für Monitor
        return obs, belohnung, terminated, truncated, info

    def get_reward(self):
        kpis = self.get_kpis()
        dc = AREA * (kpis['cost_tot'] - self.kpis_vorher['cost_tot'])     # Stromkosten in diesem Schritt, €
        dd = kpis['tdis_tot'] - self.kpis_vorher['tdis_tot']              # Diskomfort in diesem Schritt, K·h
        self.kpis_vorher = kpis
        self.diskomfort_episode += dd
        if not self.belohnung:
            return -(dc + W_REF * dd)
        belohnung = self.belohnung(self, dc, dd)
        self.grenzen = self.hole_grenzen()
        return belohnung


def make_env(cfg, start=0, laenge=7 * DAY, warmup=DAY, **extras):
    """Umgebung ohne Wrapper. `extras` gehen an BoptestEnvTP1 (belohnung, seed, ...)."""
    return BoptestEnvTP1(
        url=URL, testcase='bestest_hydronic_heat_pump', scenario={'electricity_price': 'highly_dynamic'},
        step_period=HOUR, start_time=start, max_episode_length=laenge, warmup_period=warmup,
        excluding_periods=[*PERIODEN.values(), SOMMER], **cfg, **extras)


def fuer_dqn(env):
    """Normiert die Beobachtungen und teilt die Verdichterleistung in 11 Stufen von 0 bis 1."""
    return DiscretizedActionWrapper(NormalizedObservationWrapper(env), n_bins_act=10)
