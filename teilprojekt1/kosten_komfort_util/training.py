"""DQN-Training mit Zwischenständen."""
import inspect
import json
import shutil
from functools import partial

import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback, EveryNTimesteps
from stable_baselines3.common.monitor import Monitor

from .einstellungen import DQN_REF, LAUF, REF, SICHERN_ALLE, lauf_ordner
from .umgebung import fuer_dqn, make_env

torch.set_num_threads(1)      # sonst bremsen sich parallele Trainings gegenseitig aus


def trainiere(name, seed, kal, belohnung, nach_episode=None):
    """Trainiert einen DQN-Agenten. Nach einem Abbruch geht es beim letzten Zwischenstand weiter."""
    ordner = lauf_ordner(name, seed)
    if (ordner / 'final_model.zip').exists():
        return {'name': name, 'seed': seed}

    fortsetzen = bereite_ordner_vor(ordner, seed, kal, belohnung, nach_episode)
    boptest = make_env(REF, kal=kal, belohnung=belohnung, nach_episode=nach_episode, seed=seed)
    try:
        env = Monitor(fuer_dqn(boptest), str(ordner / 'monitor'), override_existing=not fortsetzen,
                      info_keywords=('woche', 'diskomfort_Kh', 'lambda'))
        if fortsetzen:
            modell = lade_zwischenstand(ordner / 'stand', env, seed)
        else:
            modell = DQN('MlpPolicy', env, seed=seed, device='cpu', **DQN_REF)

        print(f'  gestartet: {name}, Seed {seed}, Schritt {modell.num_timesteps}/{LAUF.schritte}')
        modell.learn(LAUF.schritte - modell.num_timesteps, reset_num_timesteps=not fortsetzen,
                     callback=EveryNTimesteps(SICHERN_ALLE, Zwischenstand(ordner, boptest)))
        modell.save(ordner / 'final_model')
    finally:
        boptest.stop()
    shutil.rmtree(ordner / 'stand', ignore_errors=True)
    return {'name': name, 'seed': seed}


def bereite_ordner_vor(ordner, seed, kal, belohnung, nach_episode):
    """True, wenn es einen Zwischenstand mit genau denselben Einstellungen gibt. Sonst beginnt der Lauf neu."""
    config = json.dumps({'belohnung': quelltext(belohnung), 'nach_episode': quelltext(nach_episode), 'seed': seed,
                         'schritte': LAUF.schritte, 'dqn': DQN_REF, 'env': REF, 'kal': kal}, indent=2)
    datei = ordner / 'config.json'
    if (ordner / 'stand').exists() and datei.read_text() == config:
        return True
    shutil.rmtree(ordner / 'stand', ignore_errors=True)
    ordner.mkdir(parents=True, exist_ok=True)
    datei.write_text(config)
    return False


def quelltext(funktion):
    """Formel als Text, damit in config.json steht, womit trainiert wurde."""
    if funktion is None:
        return None
    if isinstance(funktion, partial):                   # R0 mit festem Gewicht
        return f'# {funktion.keywords}\n{inspect.getsource(funktion.func)}'
    return inspect.getsource(funktion)


class Zwischenstand(BaseCallback):
    """Speichert Modell, Replay Buffer und λ. Wie oft, bestimmt EveryNTimesteps."""

    def __init__(self, ordner, boptest):
        super().__init__()
        self.ordner = ordner
        self.boptest = boptest

    def _on_step(self):
        neu, stand = self.ordner / 'stand_neu', self.ordner / 'stand'
        shutil.rmtree(neu, ignore_errors=True)
        self.model.save(neu / 'modell')
        self.model.save_replay_buffer(neu / 'buffer')
        (neu / 'info.json').write_text(json.dumps({'lam': self.boptest.lam, 'episode': self.boptest.episode}))
        shutil.rmtree(stand, ignore_errors=True)        # erst ersetzen, wenn der neue Stand vollständig ist
        neu.rename(stand)
        return True


def lade_zwischenstand(stand, env, seed):
    info = json.loads((stand / 'info.json').read_text())
    env.unwrapped.lam = info['lam']
    env.unwrapped.episode = info['episode'] - 1         # die angebrochene Episode beginnt neu
    modell = DQN.load(stand / 'modell', env=env, device='cpu')
    modell.load_replay_buffer(stand / 'buffer')
    modell.set_random_seed(seed + modell.num_timesteps)     # sonst wiederholen sich die Zufallsaktionen
    return modell
