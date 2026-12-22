"""SAC environment variants, saved-result plots and training diagnostics."""
from collections import deque
import json
from pathlib import Path
import re

import gymnasium as gym
from gymnasium import spaces
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

class TemperatureActionHistory(gym.Wrapper):
    """Append past normalized temperatures/actions and validity flags.

    History contains only past agent transitions, newest first. At reset it is
    empty (zero padding, validity 0); no hidden warm-up actions are invented.
    Current observations, rewards and applied actions are passed through.
    """

    def __init__(self, env, steps=6, temperature_index=1):
        super().__init__(env)
        if steps < 1:
            raise ValueError("History must contain at least one transition")
        if env.action_space.shape != (1,):
            raise ValueError("History expects the single continuous SAC action")
        self.steps = steps
        self.temperature_index = temperature_index
        self.history = deque(maxlen=steps)
        self.previous_temperature = None
        self.base_size = int(np.prod(env.observation_space.shape))
        # Normalized BOPTEST observations can exceed nominal bounds; don't clip
        # them or repeat the base wrapper's physical-unit Box declaration.
        low = np.concatenate([np.full(self.base_size + steps, -np.inf),
                              np.full(steps, -1.0), np.zeros(steps)]).astype(np.float32)
        high = np.concatenate([np.full(self.base_size + steps, np.inf),
                               np.ones(steps), np.ones(steps)]).astype(np.float32)
        self.observation_space = spaces.Box(low, high, dtype=np.float32)

    def observation(self, obs):
        temperatures = np.zeros(self.steps, dtype=np.float32)
        actions = np.zeros(self.steps, dtype=np.float32)
        valid = np.zeros(self.steps, dtype=np.float32)
        for i, (temperature, action) in enumerate(reversed(self.history)):
            temperatures[i], actions[i], valid[i] = temperature, action, 1.0
        return np.concatenate([np.asarray(obs, dtype=np.float32).reshape(-1), temperatures, actions, valid])

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.history.clear()
        self.previous_temperature = float(obs[self.temperature_index])
        return self.observation(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        applied = float(np.clip(np.asarray(action).reshape(-1)[0], -1, 1))
        self.history.append((self.previous_temperature, applied))
        self.previous_temperature = float(obs[self.temperature_index])
        return self.observation(obs), reward, terminated, truncated, info

def install_env_factory(namespace):
    """Use exactly the same history wrapper during training and evaluation."""
    original = namespace["make_env"]

    def make_env(cfg, *args, **kwargs):
        env = original(cfg, *args, **kwargs)
        if cfg.get("history_steps", 0):
            index = env.unwrapped.observations.index("reaTZon_y")
            env = TemperatureActionHistory(env, steps=cfg["history_steps"], temperature_index=index)
        return env

    namespace["make_env"] = make_env

def results_table(steps=30_000, per_seed=False):
    """Use completed, comparable runs; don't mix training budgets or duplicate seeds."""
    from sac_sweep import ROOT, NOTEBOOK, definition_digest

    digest = definition_digest(NOTEBOOK)
    selected = {}
    for batch in sorted((ROOT / "ergebnisse").glob("SAC_sweep_*")):
        snapshot = batch / "notebook_snapshot.ipynb"
        if not snapshot.exists() or definition_digest(snapshot) != digest:
            continue
        for folder in sorted(batch.glob("lr_*")):
            if not (folder / "validation.json").exists():
                continue
            spec = json.loads((folder / "config.json").read_text())
            state = json.loads((folder / "status.json").read_text())
            settings = json.loads((folder / "effective_config.json").read_text())
            if spec["steps"] != steps or state.get("phase") != "done":
                continue
            key = json.dumps(settings, sort_keys=True)
            selected[key] = (folder, spec, settings)
    rows = []
    for folder, spec, settings in selected.values():
        hyper = settings["hyperparameters"]
        for result in json.loads((folder / "validation.json").read_text()):
            kpi = result["kpis"]
            rows.append({"variant": spec.get("variant", "direct"),
                         "learning_rate": hyper["learning_rate"], "gamma": hyper["gamma"],
                         "batch_size": hyper["batch_size"], "seed": spec["seed"],
                         "Periode": result["period"], "Kosten [€/m²]": kpi["cost_tot"],
                         "Diskomfort [K·h]": kpi["tdis_tot"], "Score J [€]": result["J"]})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    if not per_seed:
        df = df.groupby(["variant", "learning_rate", "gamma", "batch_size", "Periode"], as_index=False).agg(
            **{"Kosten [€/m²]": ("Kosten [€/m²]", "mean"),
               "Diskomfort [K·h]": ("Diskomfort [K·h]", "mean"),
               "Score J [€]": ("Score J [€]", "mean"), "n_seeds": ("seed", "nunique")})
    def label(row):
        suffix = f's={int(row["seed"])}' if per_seed else f'n={int(row["n_seeds"])}'
        variant_name = {"direct": "SAC direkt", "setpoint": "SAC Sollwert", "direct_history": "SAC direkt + 6h Historie"}[row["variant"]]
        name = f'{variant_name}, lr={row["learning_rate"]:g}'
        if df["gamma"].nunique() > 1:
            name += f', γ={row["gamma"]:g}'
        if df["batch_size"].nunique() > 1:
            name += f', B={int(row["batch_size"])}'
        return f'{name} ({suffix})'
    df["Regler"] = df.apply(label, axis=1)
    return df

def baseline_table(periods=("val_kalt", "val_mild")):
    """Existing B0/B1 measurements, without starting new evaluations."""
    from sac_sweep import ROOT

    path = ROOT / "ergebnisse" / "vergleich_start.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    return df[df["Regler"].isin(["B0 Baseline", "B1 Regel"]) & df["Periode"].isin(periods)].copy()

def pareto_plot(df, titel=""):
    """Original notebook style: label each point directly; no separate legend."""
    if df.empty:
        raise ValueError("Noch keine passenden, vollständig validierten SAC-Läufe vorhanden.")
    periods = list(dict.fromkeys(df["Periode"]))
    names = list(dict.fromkeys(df["Regler"]))
    colors = {name: plt.get_cmap("tab10")(i % 10) for i, name in enumerate(names)}
    fig, axes = plt.subplots(1, len(periods), figsize=(6 * len(periods), 4.3), squeeze=False)
    for ax, period in zip(axes.ravel(), periods):
        part = df[df["Periode"] == period]
        for _, row in part.iterrows():
            name = row["Regler"]
            x, y = row["Kosten [€/m²]"], row["Diskomfort [K·h]"]
            ax.scatter(x, y, s=50, color=colors[name])
            midpoint = (part["Kosten [€/m²]"].min() + part["Kosten [€/m²]"].max()) / 2
            on_right = x > midpoint
            ax.annotate(name, (x, y), textcoords="offset points", fontsize=8,
                        xytext=(-5 if on_right else 5, 5), ha="right" if on_right else "left")
        ax.set_yscale("symlog", linthresh=1)
        ax.set_title(period)
        ax.set_xlabel("Kosten [€/m²]")
        ax.set_ylabel("Diskomfort [K·h] (symlog)")
        ax.grid(True, alpha=0.25)
        ax.set_axisbelow(True)
        ax.margins(x=0.06, y=0.13)
    fig.suptitle(titel)
    fig.tight_layout()
    plt.show()
    return fig

def training_history(folder):
    folder = Path(folder)
    csv = folder / "progress.csv"
    if csv.exists() and csv.stat().st_size:
        try:
            data = pd.read_csv(csv)
            if "time/total_timesteps" in data:
                return data.dropna(subset=["time/total_timesteps"]).sort_values("time/total_timesteps")
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            pass  # A live writer may not have finished its current line yet.
    log = folder / "train.log"
    if not log.exists():
        return pd.DataFrame()
    rows, block, section = [], {}, ""

    def finish():
        if "time/total_timesteps" in block:
            rows.append(block.copy())
        block.clear()

    for line in log.read_text(errors="replace").splitlines():
        if re.fullmatch(r"\s*-{4,}\s*", line):
            finish()
            section = ""
            continue
        if not line.startswith("|"):
            continue
        fields = line.split("|")
        if len(fields) < 4:
            continue
        key, value = fields[1].strip(), fields[2].strip()
        if key.endswith("/") and not value:
            section = key
            continue
        try:
            block[section + key] = float(value)
        except ValueError:
            continue
    finish()
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).drop_duplicates("time/total_timesteps", keep="last").sort_values("time/total_timesteps")

def latest_logged_batch(root=Path("ergebnisse")):
    for batch in sorted(Path(root).glob("SAC_sweep_*"), reverse=True):
        if any("train/critic_loss" in training_history(folder) for folder in batch.glob("lr_*")):
            return batch
    raise ValueError("Noch keine SAC-Loss-Werte in den Trainingslogs gefunden.")

def loss_plot(batch, window=5):
    if window < 1:
        raise ValueError("window must be at least 1")
    panels = [("train/critic_loss", "Critic-Loss (Q-Wert-Fehler)", "Loss (logarithmisch)"),
              ("train/actor_loss", "Actor-Loss", "Loss"),
              ("train/ent_coef", "Entropiekoeffizient α", "α"),
              ("rollout/ep_rew_mean", "Mittlere Episodenbelohnung (SB3)", "Reward (höher ist besser)")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    histories, handles = {}, {}
    folders = sorted(Path(batch).glob("lr_*"))
    for i, folder in enumerate(folders):
        data = training_history(folder)
        if data.empty or "train/critic_loss" not in data:
            continue
        histories[folder.name] = data
        color = plt.get_cmap("tab10")(i % 10)
        label = folder.name.replace("lr_", "lr=").replace("_s", ", Seed ").replace("_g", ", γ=").replace("_b", ", B=")
        for ax, (metric, _, _) in zip(axes.ravel(), panels):
            if metric not in data:
                continue
            valid = data[["time/total_timesteps", metric]].dropna()
            if valid.empty:
                continue
            x, y = valid["time/total_timesteps"], valid[metric]
            ax.plot(x, y, color=color, alpha=0.25, linewidth=0.8)
            line, = ax.plot(x, y.rolling(window, min_periods=1).mean(), color=color, linewidth=1.5, label=label)
            handles.setdefault(label, line)
    if not histories:
        plt.close(fig)
        raise ValueError("Dieser Batch enthält noch keine geloggten SAC-Loss-Werte.")
    for ax, (metric, title, ylabel) in zip(axes.ravel(), panels):
        ax.set_title(title)
        ax.set_xlabel("Trainingsschritte")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
        ax.set_axisbelow(True)
    axes[0, 0].set_yscale("log")
    fig.suptitle(f"SAC-Trainingsverlauf · {Path(batch).name}\nBlass: geloggte Werte; kräftig: Mittel über {window} Logpunkte", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.legend(list(handles.values()), list(handles), loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=8)
    plt.show()
    return fig, histories
