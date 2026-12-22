"""Offline regression tests: python -m unittest test_sac -v"""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import DQN, SAC
from stable_baselines3.common import save_util

from model_io import load_model
import sac_sweep
from sac_sweep import effective_settings, summary, write_json
from sac_tools import TemperatureActionHistory, install_env_factory, training_history

class ModelLoadingTest(unittest.TestCase):
    def test_round_trip(self):
        for algorithm, env_name in [(DQN, "CartPole-v1"), (SAC, "Pendulum-v1")]:
            with self.subTest(algorithm=algorithm.__name__), tempfile.TemporaryDirectory() as tmp:
                env = gym.make(env_name)
                try:
                    model = algorithm(
                        "MlpPolicy", env, device="cpu", seed=7,
                        learning_starts=0, batch_size=2, buffer_size=16,
                        train_freq=1, policy_kwargs={"net_arch": [8, 8]},
                    )
                    model.learn(total_timesteps=4)
                    obs, _ = env.reset(seed=7)
                    path = Path(tmp) / "checkpoint"
                    model.save(path)
                    original_th = save_util.th
                    loaded = load_model(algorithm, path, device="cpu")
                    self.assertIs(save_util.th, original_th)
                    np.testing.assert_array_equal(
                        model.predict(obs, deterministic=True)[0],
                        loaded.predict(obs, deterministic=True)[0],
                    )
                    for name, value in model.policy.state_dict().items():
                        torch.testing.assert_close(value, loaded.policy.state_dict()[name], rtol=0, atol=0)
                finally:
                    env.close()

    def test_failed_load_restores_sb3(self):
        original_th = save_util.th
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                load_model(DQN, Path(tmp) / "missing", device="cpu")
        self.assertIs(save_util.th, original_th)

class SweepTest(unittest.TestCase):
    def test_windows_process_check_never_sends_signals(self):
        class Result:
            stdout = '"python.exe","123","Console","1","12,000 K"\n'

        with patch.object(sac_sweep.os, "name", "nt"), \
             patch.object(sac_sweep.subprocess, "run", return_value=Result()) as run, \
             patch.object(sac_sweep.os, "kill", side_effect=AssertionError("No signals on Windows")):
            self.assertTrue(sac_sweep.process_exists(123))
            self.assertFalse(sac_sweep.process_exists(456))
            self.assertEqual(run.call_args.args[0][0], "tasklist")

    def test_scheduler_waits_and_limits_concurrency(self):
        with tempfile.TemporaryDirectory() as tmp:
            batch, previous = Path(tmp) / "batch", Path(tmp) / "previous"
            batch.mkdir()
            source = previous / "lr_old"
            source.mkdir(parents=True)
            sac_sweep.write_json(source / "status.json", {"phase": "training"})
            sac_sweep.write_json(batch / "plan.json", {"after_batch": str(previous)})
            for seed in range(6):
                folder = batch / f'lr_test_s{seed}'
                folder.mkdir()
                sac_sweep.write_json(folder / "config.json", dict(
                    seed=seed, steps=4, learning_rate=1e-4, gamma=0.99, batch_size=128))
            active, peak, launches = 0, 0, 0

            class Process:
                def __init__(inner, *args, **kwargs):
                    nonlocal active, peak, launches
                    self.assertEqual(json.loads((source / "status.json").read_text())["phase"], "done")
                    active += 1
                    launches += 1
                    peak = max(peak, active)
                    inner.pid = launches
                    inner.polls = 0

                def poll(inner):
                    nonlocal active
                    inner.polls += 1
                    if inner.polls == 1:
                        return None
                    active -= 1
                    return 0

            def tick(seconds):
                sac_sweep.write_json(source / "status.json", {"phase": "done"})

            with patch("subprocess.Popen", Process), patch("time.sleep", side_effect=tick):
                sac_sweep.supervise(batch, 4)
            self.assertEqual(launches, 6)
            self.assertEqual(peak, 4)
            self.assertEqual(active, 0)
            self.assertEqual(json.loads((batch / "queue_status.json").read_text())["phase"], "finished")

    def test_grid_parameters_reach_sac_and_keep_seed_separate(self):
        ns = sac_sweep.definitions(sac_sweep.NOTEBOOK)
        spec = dict(learning_rate=1e-4, gamma=0.98, batch_size=128, seed=2)
        settings = sac_sweep.effective_settings(ns, spec)
        self.assertEqual(settings["hyperparameters"]["gamma"], 0.98)
        self.assertEqual(settings["hyperparameters"]["batch_size"], 128)
        self.assertEqual(settings["seed"], 2)
        self.assertEqual(settings["environment"]["action_wrapper"], "stetig")
        self.assertNotEqual(sac_sweep.signature(settings), sac_sweep.signature(dict(settings, seed=1)))

    def test_ranking_combines_seeds_and_excludes_failed_trials(self):
        with tempfile.TemporaryDirectory() as tmp:
            batch = Path(tmp)
            for seed, phase, score in [(1, "done", 100.0), (2, "done", 200.0), (3, "failed", 0.0)]:
                folder = batch / f'lr_test_s{seed}'
                folder.mkdir()
                sac_sweep.write_json(folder / "config.json", dict(
                    seed=seed, steps=30000, learning_rate=1e-4, gamma=0.99, batch_size=128))
                sac_sweep.write_json(folder / "status.json", dict(phase=phase, steps=30000, mean_validation_J=score))
            sac_sweep.summary(batch)
            with (batch / "ranking.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["n_seeds"], "2")
            self.assertEqual(float(rows[0]["mean_J"]), 150.0)

    def test_stop_prevents_queued_trials_from_starting(self):
        with tempfile.TemporaryDirectory() as tmp:
            batch = Path(tmp)
            (batch / "STOP").touch()
            with patch("subprocess.Popen", side_effect=AssertionError("Must not launch")):
                sac_sweep.supervise(batch, 4)
            self.assertEqual(json.loads((batch / "queue_status.json").read_text())["phase"], "stopped")

    def test_definitions_do_not_start_simulations(self):
        with patch("requests.get", side_effect=AssertionError("Unexpected HTTP")), \
             patch("requests.post", side_effect=AssertionError("Unexpected HTTP")):
            ns = sac_sweep.definitions(sac_sweep.NOTEBOOK)
        self.assertIn("SAC_REF", ns)
        self.assertNotIn("model", ns)
        self.assertNotIn("VARIANTEN_TP3", ns)

    def test_training_saving_loading_validation_and_cleanup(self):
        ns = sac_sweep.definitions(sac_sweep.NOTEBOOK)
        env = gym.make("Pendulum-v1")
        stopped = []
        env.unwrapped.testid = "offline-test"
        env.unwrapped.stop = lambda: (stopped.append(True), env.close())
        ns.update(REF={}, make_env=lambda cfg: env,
                  SAC_REF=dict(learning_starts=0, batch_size=2, buffer_size=16,
                               policy_kwargs=dict(net_arch=[8, 8])),
                  VAL={"validation_only": (0, 1)}, pd=pd)

        def evaluate(policy, cfg, period, name):
            action = policy(env.observation_space.sample())
            self.assertEqual(action.shape, (1,))
            return dict(periode=period, J=12.0, kpis={"cost_tot": 1.0})

        ns["evaluate"] = evaluate
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "lr_test"
            folder.mkdir()
            sac_sweep.write_json(folder / "config.json", dict(seed=1, steps=4, learning_rate=3e-4))
            with patch.object(sac_sweep, "definitions", return_value=ns):
                sac_sweep.run_trial(folder)
            state = json.loads((folder / "status.json").read_text())
            self.assertEqual(state["phase"], "done")
            self.assertEqual(state["mean_validation_J"], 12.0)
            self.assertTrue((folder / "modell.zip").exists())
            self.assertTrue((folder / "validation.pkl").exists())
            self.assertEqual(len(stopped), 1)
            recovery = Path(tmp) / "recovery"
            recovery.mkdir()
            sac_sweep.write_json(recovery / "config.json", dict(
                seed=1, steps=4, learning_rate=3e-4,
                evaluation_model=str(folder / "modell.zip"), original_training_s=12.0))
            ns["make_env"] = lambda cfg: self.fail("Evaluation recovery must not create a training environment")
            with patch.object(sac_sweep, "definitions", return_value=ns):
                sac_sweep.run_trial(recovery)
            state = json.loads((recovery / "status.json").read_text())
            self.assertEqual(state["phase"], "done")
            self.assertTrue(state["evaluation_only"])
            self.assertEqual(state["steps"], 4)
            self.assertEqual(state["training_s"], 12.0)
            self.assertEqual(len(stopped), 1)

class ToyEnv(gym.Env):
    observation_space = spaces.Box(-100, 100, shape=(2,), dtype=np.float32)
    action_space = spaces.Box(-1, 1, shape=(1,), dtype=np.float32)
    observations = ["time", "reaTZon_y"]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.temperature = 10.0
        return np.array([0, self.temperature], dtype=np.float32), {"reset": True}

    def step(self, action):
        self.temperature += 1
        return np.array([1, self.temperature], dtype=np.float32), -2.0, False, False, {"step": True}

class VariantsTest(unittest.TestCase):
    def test_ranking_does_not_merge_actuator_or_history_variants(self):
        with tempfile.TemporaryDirectory() as tmp:
            batch = Path(tmp)
            for variant in ["direct", "setpoint", "direct_history"]:
                for seed in [1, 2]:
                    folder = batch / f'lr_{variant}_s{seed}'
                    folder.mkdir()
                    write_json(folder / "config.json", dict(variant=variant, seed=seed, steps=30000,
                               learning_rate=1e-4, gamma=0.98, batch_size=256))
                    write_json(folder / "status.json", dict(phase="done", steps=30000, mean_validation_J=100.0))
            summary(batch)
            with (batch / "ranking.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 3)
            self.assertEqual({row["variant"] for row in rows}, {"direct", "setpoint", "direct_history"})
            self.assertTrue(all(row["n_seeds"] == "2" for row in rows))

    def test_only_intended_environment_fields_change(self):
        ns = {"REF": {"observations": {"reaTZon_y": (288.15, 298.15)}, "w": 10.0},
              "SAC_REF": {"gamma": 0.98, "batch_size": 256}}
        spec = dict(learning_rate=1e-4, seed=1)
        direct = effective_settings(ns, spec)
        setpoint = effective_settings(ns, dict(spec, variant="setpoint"))
        history = effective_settings(ns, dict(spec, variant="direct_history"))
        self.assertEqual(direct["hyperparameters"], setpoint["hyperparameters"])
        self.assertEqual(direct["hyperparameters"], history["hyperparameters"])
        changes = {k for k in set(direct["environment"]) | set(setpoint["environment"])
                   if direct["environment"].get(k) != setpoint["environment"].get(k)}
        self.assertEqual(changes, {"actions", "bereich"})
        expected = dict(direct["environment"], history_steps=6)
        self.assertEqual(history["environment"], expected)

    def test_history_is_past_only_and_resets(self):
        env = TemperatureActionHistory(ToyEnv(), steps=2)
        obs, info = env.reset()
        np.testing.assert_array_equal(obs, [0, 10, 0, 0, 0, 0, 0, 0])
        obs, reward, terminated, truncated, info = env.step(np.array([0.25]))
        np.testing.assert_array_equal(obs, [1, 11, 10, 0, 0.25, 0, 1, 0])
        self.assertEqual(reward, -2)
        self.assertFalse(terminated or truncated)
        self.assertEqual(info, {"step": True})
        obs, *_ = env.step(np.array([-0.5]))
        np.testing.assert_array_equal(obs, [1, 12, 11, 10, -0.5, 0.25, 1, 1])
        self.assertTrue(env.observation_space.contains(obs))
        env.step(np.array([0.75]))
        obs, _ = env.reset()
        np.testing.assert_array_equal(obs[2:], np.zeros(6))

    def test_factory_and_sac_save_load_use_augmented_space(self):
        ns = {"make_env": lambda cfg, **kwargs: ToyEnv()}
        install_env_factory(ns)
        env = ns["make_env"]({"history_steps": 6})
        self.assertEqual(env.observation_space.shape, (20,))
        model = SAC("MlpPolicy", env, seed=1, device="cpu", learning_starts=0,
                    batch_size=2, buffer_size=16, policy_kwargs={"net_arch": [8, 8]})
        model.learn(total_timesteps=4)
        obs, _ = env.reset()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history"
            model.save(path)
            loaded = load_model(SAC, path, device="cpu")
            np.testing.assert_array_equal(model.predict(obs, deterministic=True)[0],
                                          loaded.predict(obs, deterministic=True)[0])
        env.close()

class LogParsingTest(unittest.TestCase):
    def test_tables_keep_step_alignment_and_missing_metrics(self):
        log = """1000/30000 steps, 2.7 min
---------------------
| time/ | |
| total_timesteps | 672 |
---------------------
| rollout/ | |
| ep_rew_mean | -8.95e+03 |
| time/ | |
| total_timesteps | 1344 |
| train/ | |
| actor_loss | 6.7 |
| critic_loss | 5.69e+03 |
---------------------
1500/30000 steps, 4.0 min
---------------------
| time/ | |
| total_timesteps | 2016 |
| train/ | |
| critic_loss | 1.63e+03 |
"""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "train.log").write_text(log)
            data = training_history(p).set_index("time/total_timesteps")
            self.assertEqual(list(data.index), [672, 1344, 2016])
            self.assertEqual(data.loc[1344, "train/critic_loss"], 5690)
            self.assertEqual(data.loc[2016, "train/critic_loss"], 1630)
            self.assertTrue(data.loc[2016, "train/actor_loss"] != data.loc[2016, "train/actor_loss"])
            self.assertEqual(data.loc[1344, "rollout/ep_rew_mean"], -8950)

    def test_csv_retains_precision(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "progress.csv").write_text("time/total_timesteps,train/critic_loss\n1344,12.3456789\n")
            data = training_history(p)
            self.assertEqual(data["train/critic_loss"].iloc[0], 12.3456789)


if __name__ == "__main__":
    unittest.main()
