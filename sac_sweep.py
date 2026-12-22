"""Independent SAC learning-rate trials, one BOPTEST worker per process.

Run with the project .venv. Only definition cells from a frozen notebook copy
are executed: no DQN training, B0/B1 tuning, TP loops or test-period evaluation.
"""
import argparse
import ast
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import signal
import statistics
import subprocess
import sys
import time
import traceback
from datetime import datetime

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "Projektarbeit_Definition_und_Setup_SAC.ipynb"
MARKERS = (
    "# Imports", "# Konstanten", "SZENARIO_E_PRICE =", "TEST   =",
    "def score(", "PLOT_PUNKTE =", "# Hyperparameter",
)


def definitions(notebook):
    """Import existing project definitions, omitting top-level call statements."""
    sys.path.insert(0, str(ROOT / "boptestGymService"))
    cells = json.loads(Path(notebook).read_text())["cells"]
    namespace = {"__name__": "sac_notebook_definitions"}
    for marker in MARKERS:
        matches = ["".join(c["source"]) for c in cells
                   if c["cell_type"] == "code" and "".join(c["source"]).startswith(marker)]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one definition cell: {marker}")
        tree = ast.parse(matches[0])
        tree.body = [node for node in tree.body if isinstance(node, (
            ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign,
            ast.FunctionDef, ast.ClassDef,
        ))]
        exec(compile(tree, str(notebook), "exec"), namespace)
    return namespace


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    temp.replace(path)


def definition_digest(notebook):
    """Compare executable definitions, ignoring saved outputs and kernel metadata."""
    cells = json.loads(Path(notebook).read_text())["cells"]
    sources = []
    for marker in MARKERS:
        matches = ["".join(c["source"]) for c in cells
                   if c["cell_type"] == "code" and "".join(c["source"]).startswith(marker)]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one definition cell: {marker}")
        tree = ast.parse(matches[0])
        tree.body = [node for node in tree.body if isinstance(node, (
            ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign,
            ast.FunctionDef, ast.ClassDef,
        ))]
        sources.append(ast.dump(tree))
    return hashlib.sha256("\n".join(sources).encode()).hexdigest()


def effective_settings(ns, spec):
    hyper = dict(ns["SAC_REF"], learning_rate=spec["learning_rate"])
    for key in ("gamma", "batch_size"):
        if key in spec:
            hyper[key] = spec[key]
    cfg = dict(ns["REF"], action_wrapper="stetig", bereich=(0.0, 1.0))
    variant = spec.get("variant", "direct")
    if variant == "setpoint":
        cfg.update(actions=["oveTSet_u"], bereich=(288.15, 297.15))  # 15–24 °C, as in TP3
    elif variant == "direct_history":
        cfg["history_steps"] = 6
    elif variant != "direct":
        raise ValueError(f"Unknown SAC variant: {variant}")
    return {"environment": cfg,
            "hyperparameters": hyper, "seed": spec["seed"], "device": "cpu", "torch_threads": 1}


def signature(settings):
    return json.dumps(settings, sort_keys=True)


def trial_name(spec):
    name = f'lr_{spec["learning_rate"]:g}'
    if spec.get("variant", "direct") != "direct":
        name += f'_v{spec["variant"]}'
    if "gamma" in spec:
        name += f'_g{spec["gamma"]:g}'
    if "batch_size" in spec:
        name += f'_b{spec["batch_size"]}'
    return name + f'_s{spec["seed"]}'


def process_exists(pid):
    if pid <= 0:
        return False
    if os.name == "nt":
        # Windows os.kill(pid, 0) terminates the process; query tasklist instead.
        result = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            check=True, capture_output=True, text=True, timeout=10,
        )
        return any(len(row) > 1 and row[1] == str(pid) for row in csv.reader(result.stdout.splitlines()))
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def existing_trials(ns, steps):
    found = {}
    digest = definition_digest(NOTEBOOK)
    for batch in sorted((ROOT / "ergebnisse").glob("SAC_sweep_*")):
        snapshot = batch / "notebook_snapshot.ipynb"
        if not snapshot.exists() or definition_digest(snapshot) != digest:
            continue
        if (batch / "STOP").exists():
            continue
        for folder in batch.glob("lr_*"):
            try:
                spec = json.loads((folder / "config.json").read_text())
                state = json.loads((folder / "status.json").read_text()) if (folder / "status.json").exists() else {"phase": "queued"}
                settings = json.loads((folder / "effective_config.json").read_text()) if (folder / "effective_config.json").exists() else effective_settings(ns, spec)
            except (FileNotFoundError, json.JSONDecodeError):
                continue
            if state["phase"] == "queued":
                try:
                    pid = json.loads((batch / "process.json").read_text())["pid"]
                    if not process_exists(pid):
                        continue
                except (FileNotFoundError, json.JSONDecodeError):
                    continue
            if spec["steps"] == steps and state["phase"] in ("queued", "starting", "initializing", "training", "validation", "done"):
                found[signature(settings)] = str(folder)
    return found


def run_trial(folder):
    import numpy as np
    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, CallbackList
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.logger import configure
    from model_io import load_model
    from sac_tools import install_env_factory

    folder = Path(folder)
    spec = json.loads((folder / "config.json").read_text())
    status = {"phase": "starting", "steps": 0, "target_steps": spec["steps"]}
    env = None
    model = None
    training_logger = None

    def update(**values):
        status.update(values)
        status["updated_at"] = datetime.now().astimezone().isoformat()
        write_json(folder / "status.json", status)

    def interrupted(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    torch.set_num_threads(1)
    random.seed(spec["seed"])
    np.random.seed(spec["seed"])
    started = time.monotonic()
    batch = folder.parent

    class Progress(BaseCallback):
        def _on_step(self):
            if self.num_timesteps == 1 or self.num_timesteps % 100 == 0:
                elapsed = time.monotonic() - started
                update(phase="training", steps=self.num_timesteps, elapsed_s=elapsed)
                print(f'{self.num_timesteps}/{spec["steps"]} steps, {elapsed / 60:.1f} min', flush=True)
            return not (batch / "STOP").exists()

    try:
        update()
        ns = definitions(batch / "notebook_snapshot.ipynb")
        install_env_factory(ns)
        settings = effective_settings(ns, spec)
        cfg = settings["environment"]
        hyper = settings["hyperparameters"]
        # Record all effective project settings, not just the changed parameter.
        write_json(folder / "effective_config.json", settings)
        if spec.get("evaluation_model"):
            model = load_model(SAC, spec["evaluation_model"], device="cpu")
            if model.num_timesteps != spec["steps"]:
                raise ValueError("Recovery model does not match the requested training budget")
            model.save(folder / "modell")
            training_s = spec.get("original_training_s", 0.0)
            update(steps=model.num_timesteps, training_s=training_s, evaluation_only=True)
        else:
            env = Monitor(ns["make_env"](cfg), filename=str(folder / "monitor"))
            update(phase="initializing", testid=env.unwrapped.testid)
            print(f'BOPTEST testid: {env.unwrapped.testid}', flush=True)
            model = SAC("MlpPolicy", env, seed=spec["seed"], device="cpu", verbose=1, **hyper)
            training_logger = configure(str(folder), ["stdout", "csv"])
            model.set_logger(training_logger)
            callbacks = CallbackList([
                Progress(), CheckpointCallback(save_freq=1_000, save_path=str(folder), name_prefix="ckpt"),
            ])
            model.learn(total_timesteps=spec["steps"], callback=callbacks, log_interval=1)
            model.save(folder / "modell")
            training_s = time.monotonic() - started
            env.unwrapped.stop()
            env.close()
            env = None
            if model.num_timesteps < spec["steps"] or (batch / "STOP").exists():
                update(phase="stopped", steps=model.num_timesteps, training_s=training_s)
                return
        # Evaluate the saved checkpoint to exercise the real loading path too.
        model = load_model(SAC, folder / "modell", device="cpu")
        results = []
        for period in ns["VAL"]:
            if (batch / "STOP").exists():
                update(phase="stopped")
                return
            update(phase="validation", period=period, training_s=training_s)
            print(f'Validating {period}', flush=True)
            result = ns["evaluate"](
                lambda obs: model.predict(obs, deterministic=True)[0], cfg, period, folder.name,
            )
            results.append(result)
            ns["pd"].to_pickle(results, folder / "validation.pkl")
            write_json(folder / "validation.json", [
                {"period": r["periode"], "J": r["J"], "kpis": r["kpis"]} for r in results
            ])
        update(phase="done", steps=model.num_timesteps, training_s=training_s,
               mean_validation_J=float(np.mean([r["J"] for r in results])))
    except KeyboardInterrupt:
        if model is not None:
            model.save(folder / "interrupted")
        update(phase="stopped", steps=getattr(model, "num_timesteps", 0))
    except Exception:
        update(phase="failed", error=traceback.format_exc())
        raise
    finally:
        try:
            if env is not None:
                try:
                    env.unwrapped.stop()
                finally:
                    env.close()
        finally:
            if training_logger is not None:
                training_logger.close()


def summary(batch):
    rows = []
    references = json.loads((batch / "reused_trials.json").read_text()) if (batch / "reused_trials.json").exists() else []
    folders = sorted(batch.glob("lr_*")) + [Path(ref["source"]) for ref in references]
    for folder in folders:
        row = json.loads((folder / "config.json").read_text())
        row.setdefault("variant", "direct")
        row.update(phase="queued", target_steps=row["steps"], steps=0, source_folder=str(folder))
        if (folder / "effective_config.json").exists():
            effective = json.loads((folder / "effective_config.json").read_text())["hyperparameters"]
            row.update(gamma=effective["gamma"], batch_size=effective["batch_size"])
        if (folder / "status.json").exists():
            row.update(json.loads((folder / "status.json").read_text()))
        if (folder / "exit.json").exists() and row["phase"] not in ("done", "failed", "stopped"):
            row.update(phase="failed", error="Process exited before finishing; see exit.json and train.log")
        rows.append(row)
    if rows:
        keys = sorted(set().union(*(row.keys() for row in rows)))
        temp = batch / "summary.tmp"
        with temp.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(batch / "summary.csv")
    groups = {}
    for row in rows:
        if row.get("phase") == "done" and "mean_validation_J" in row:
            key = (row["variant"], row["learning_rate"], row["gamma"], row["batch_size"], row["target_steps"])
            groups.setdefault(key, []).append(row)
    ranking = []
    for (variant, lr, gamma, size, steps), group in groups.items():
        values = [r["mean_validation_J"] for r in group]
        ranking.append(dict(variant=variant, learning_rate=lr, gamma=gamma, batch_size=size, training_steps=steps,
                            n_seeds=len(group), mean_J=statistics.mean(values),
                            std_J=statistics.stdev(values) if len(values) > 1 else None,
                            seeds=" ".join(str(r["seed"]) for r in group)))
    ranking.sort(key=lambda r: r["mean_J"])
    if ranking:
        temp = batch / "ranking.tmp"
        with temp.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(ranking[0]))
            writer.writeheader()
            writer.writerows(ranking)
        temp.replace(batch / "ranking.csv")


def supervise(batch, workers):
    plan = json.loads((batch / "plan.json").read_text()) if (batch / "plan.json").exists() else {}
    previous = Path(plan["after_batch"]) if plan.get("after_batch") else None
    dependencies = {previous} if previous is not None else set()
    refs_path = batch / "reused_trials.json"
    if refs_path.exists():
        dependencies.update(Path(ref["source"]).parent for ref in json.loads(refs_path.read_text()))
    dependencies.discard(batch)
    while dependencies and not (batch / "STOP").exists():
        unfinished = []
        for previous in dependencies:
            for folder in previous.glob("lr_*"):
                state = json.loads((folder / "status.json").read_text()) if (folder / "status.json").exists() else {}
                if state.get("phase") not in ("done", "failed", "stopped") and not (folder / "exit.json").exists():
                    unfinished.append(str(folder))
        if not unfinished:
            break
        write_json(batch / "queue_status.json", {"phase": "waiting_previous_batch", "unfinished": unfinished})
        summary(batch)
        time.sleep(10)
    if (batch / "STOP").exists():
        write_json(batch / "queue_status.json", {"phase": "stopped"})
        return
    # A reused trial that failed in the preceding batch gets one fresh attempt.
    refs_path = batch / "reused_trials.json"
    if refs_path.exists():
        retained = []
        for ref in json.loads(refs_path.read_text()):
            source = Path(ref["source"])
            state = json.loads((source / "status.json").read_text()) if (source / "status.json").exists() else {}
            if state.get("phase") == "done":
                retained.append(ref)
            else:
                folder = batch / trial_name(ref["spec"])
                folder.mkdir()
                write_json(folder / "config.json", ref["spec"])
        write_json(refs_path, retained)
    pending = list(sorted(batch.glob("lr_*")))
    running = []
    write_json(batch / "queue_status.json", {"phase": "running"})
    try:
        while pending or running:
            while pending and len(running) < workers and not (batch / "STOP").exists():
                folder = pending.pop(0)
                with (folder / "train.log").open("a") as log:
                    process = subprocess.Popen(
                        [sys.executable, "-u", str(Path(__file__)), "--trial", str(folder)],
                        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                    )
                write_json(folder / "process.json", {"pid": process.pid})
                running.append((process, folder))
            if (batch / "STOP").exists():
                pending.clear()
            active = []
            for process, folder in running:
                code = process.poll()
                if code is None:
                    active.append((process, folder))
                else:
                    write_json(folder / "exit.json", {"returncode": code})
            running = active
            summary(batch)
            if pending or running:
                time.sleep(5)
    finally:
        for process, _ in running:
            process.terminate()
        for process, _ in running:
            process.wait()
        summary(batch)
        phase = "failed" if sys.exc_info()[0] is not None else "finished"
        write_json(batch / "queue_status.json", {"phase": "stopped" if (batch / "STOP").exists() else phase})


def launch_batch(batch, workers):
    with (batch / "supervisor.log").open("a") as log:
        process = subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__)), "--batch", str(batch), "--workers", str(workers)],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
    details = {"pid": process.pid}
    if sys.platform == "darwin":
        keeper = subprocess.Popen(
            ["/usr/bin/caffeinate", "-i", "-w", str(process.pid)],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, start_new_session=True,
        )
        details["caffeinate_pid"] = keeper.pid
    write_json(batch / "process.json", details)


def check_variants():
    """One short real-BOPTEST step per new variant; no training."""
    import numpy as np
    from sac_tools import install_env_factory

    ns = definitions(NOTEBOOK)
    install_env_factory(ns)
    for variant, size in [("setpoint", 41), ("direct_history", 59)]:
        cfg = effective_settings(ns, dict(variant=variant, learning_rate=1e-4, seed=1))["environment"]
        env = ns["make_env"](cfg, start_time=2 * ns["DAY"], episode_length=2 * ns["HOUR"], warmup=ns["DAY"])
        try:
            obs, _ = env.reset()
            assert obs.shape == (size,), (variant, obs.shape)
            if variant == "direct_history":
                np.testing.assert_array_equal(obs[-6:], np.zeros(6))
                past_temperature = obs[1]
            obs, reward, terminated, truncated, _ = env.step(np.array([0], dtype=np.float32))
            assert np.isfinite(obs).all() and np.isfinite(reward)
            if variant == "direct_history":
                assert obs[41] == past_temperature
                np.testing.assert_array_equal(obs[-6:], [1, 0, 0, 0, 0, 0])
                assert env.observation_space.contains(obs)
            print(f'{variant}: {size} observations, step OK, reward={reward:.3f}', flush=True)
        finally:
            env.unwrapped.stop()
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=10_000)
    seed_options = parser.add_mutually_exclusive_group()
    seed_options.add_argument("--seed", type=int, default=1)
    seed_options.add_argument("--seeds", type=int, nargs="+", help="Run each learning rate with each seed")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--learning-rates", type=float, nargs="+", default=[1e-4, 3e-4, 5e-4, 1e-3])
    parser.add_argument("--gammas", type=float, nargs="+")
    parser.add_argument("--batch-sizes", type=int, nargs="+")
    parser.add_argument("--variants", nargs="+", choices=["direct", "setpoint", "direct_history"], default=["direct"])
    parser.add_argument("--skip-existing", action="store_true", help="Reuse matching completed or active trials")
    parser.add_argument("--after-batch", type=Path, help="Wait for this preceding batch before using workers")
    parser.add_argument("--launch", action="store_true", help="Continue in background, log to batch directory")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check", action="store_true", help="Short BOPTEST variant check without training")
    parser.add_argument("--trial", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--batch", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ.setdefault("MPLBACKEND", "Agg")
    if args.check:
        check_variants()
        return
    if args.trial:
        run_trial(args.trial)
        return
    if args.batch:
        if args.launch:
            launch_batch(args.batch.resolve(), args.workers)
            print(f'Batch: {args.batch.resolve()}')
        else:
            supervise(args.batch, args.workers)
        return
    if args.steps < 1 or not 1 <= args.workers <= 4 or any(lr <= 0 for lr in args.learning_rates):
        parser.error("steps and learning rates must be positive; workers must be 1..4")
    if len(set(args.learning_rates)) != len(args.learning_rates):
        parser.error("learning rates must be distinct")
    seeds = args.seeds if args.seeds is not None else [args.seed]
    if len(set(seeds)) != len(seeds) or any(seed < 0 or seed >= 2**32 for seed in seeds):
        parser.error("seeds must be distinct integers in 0..2**32-1")
    ns = definitions(NOTEBOOK)
    if args.gammas and (len(set(args.gammas)) != len(args.gammas) or any(not 0 < g < 1 for g in args.gammas)):
        parser.error("gammas must be distinct and between 0 and 1")
    if args.batch_sizes and (len(set(args.batch_sizes)) != len(args.batch_sizes) or any(b < 1 for b in args.batch_sizes)):
        parser.error("batch sizes must be distinct positive integers")
    if args.after_batch and not (args.after_batch / "notebook_snapshot.ipynb").exists():
        parser.error("after-batch must name an existing SAC batch directory")
    specs = []
    for lr, seed, gamma, size, variant in itertools.product(args.learning_rates, seeds, args.gammas or [None], args.batch_sizes or [None], args.variants):
        spec = dict(algorithm="SAC", learning_rate=lr, seed=seed, steps=args.steps)
        if variant != "direct":
            spec["variant"] = variant
        if gamma is not None:
            spec["gamma"] = gamma
        if size is not None:
            spec["batch_size"] = size
        specs.append(spec)
    existing = existing_trials(ns, args.steps) if args.skip_existing else {}
    new, reused = [], []
    for spec in specs:
        source = existing.get(signature(effective_settings(ns, spec)))
        if source:
            reused.append({"source": source, "spec": spec})
        else:
            new.append(spec)
    print(f'SAC only: {args.learning_rates}, seeds={seeds}, {args.steps} steps each, {args.workers} processes')
    print(f'Total: {len(specs)} trials; {len(new)} new, {len(reused)} reused')
    print(f'Gamma: {args.gammas or [ns["SAC_REF"]["gamma"]]}; batch sizes: {args.batch_sizes or [ns["SAC_REF"]["batch_size"]]}')
    print(f'Variants: {args.variants}')
    print(f'Validation only: {list(ns["VAL"])}. No test-period evaluation.')
    if args.dry_run:
        return
    import requests
    response = requests.get(f'{ns["URL"]}/version', timeout=10)
    response.raise_for_status()
    batch = ROOT / "ergebnisse" / ("SAC_sweep_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    batch.mkdir(parents=True)
    (batch / "notebook_snapshot.ipynb").write_bytes(NOTEBOOK.read_bytes())
    write_json(batch / "plan.json", {"after_batch": str(args.after_batch.resolve()) if args.after_batch else None,
               "new_trials": len(new), "reused_trials": len(reused), "workers": args.workers})
    write_json(batch / "reused_trials.json", reused)
    for spec in new:
        folder = batch / trial_name(spec)
        folder.mkdir()
        write_json(folder / "config.json", spec)
    if args.launch:
        launch_batch(batch, args.workers)
    else:
        supervise(batch, args.workers)
    print(f'Batch: {batch}', flush=True)


if __name__ == "__main__":
    main()
