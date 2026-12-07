# Setup und Anpassungen – BOPTEST / BOPTEST-Gym Tutorial

Diese Datei beschreibt, wie das Notebook `Building_Control_with_RL_using_BOPTEST.ipynb`
lokal unter Windows lauffähig gemacht wurde und welche Änderungen dafür nötig waren.
Ziel: Alle in der Gruppe können denselben Stand nachbauen.

Stand: 23.11.2026

---

## 1. Verwendete Versionen

| Komponente | Version |
|---|---|
| Betriebssystem | Windows 11 |
| Docker | 29.9.3 (Docker Desktop, WSL 2) |
| BOPTEST (Server, lokal) | `master`, Commit `cd83b213` (`version.txt`: 1.0.0-dev) |
| BOPTEST-Gym | Tag `v0.8.0` (Commit `eaedc85`) |
| Python | 3.12.10 |
| requests | 2.34.2 |
| numpy | 2.5.5 |
| pandas | 3.1.1 |
| scipy | 1.18.1 |
| matplotlib | 3.11.2 |
| gymnasium | 1.4.0 |
| stable-baselines3 | 2.9.2 |
| torch | 2.15.0 |
| ipykernel | 7.4.0 |

> **Hinweis:** Das Original-Tutorial ist für Python 3.10, gymnasium 0.28.1,
> stable-baselines3 2.0.0, pandas 2.0.3, numpy 1.25.0 und BOPTEST v0.8.0 geschrieben
> (siehe `environment.yml` im Original-Repo von BOPTEST-Gym). Mit den neueren Versionen oben sind die
> Anpassungen aus Abschnitt 3 und 4 nötig.

---

## 2. Einrichtung (einmalig)

### 2.1 Warum lokal?
Der öffentliche Server `https://api.boptest.net` ist nicht nutzbar: Sein HTTPS-Zertifikat
ist seit 26.10.2026 abgelaufen (Stand 21.11.2026). BOPTEST läuft daher lokal in Docker.

### 2.2 BOPTEST-Server
Alles Nötige liegt im Repo: `docker-compose.yml` und der Ordner `boptest/` (BOPTEST, Commit
`cd83b213`, reduziert auf den Server und den Testfall `bestest_hydronic_heat_pump`).
Es muss nichts geklont werden.

1. Docker Desktop (Windows: Option „Use WSL 2“) oder Rancher Desktop installieren und starten.
2. Im Projektordner starten (der erste Start lädt die fertigen Images herunter, Terminal offen lassen):
   ```
   docker compose up
   ```
   Bereit, sobald `provision-1 exited with code 0` erscheint.
3. Prüfen im Browser: http://127.0.0.1:8000/version

> Docker braucht etwa 4 GB RAM (Docker Desktop: Settings → Resources, Rancher Desktop:
> Preferences → Virtual Machine). Baut Docker die Images selbst, statt sie herunterzuladen,
> fehlt der Zugriff auf die Images bei GitHub.
> Mac mit Apple-Chip: Der Worker läuft emuliert und rechnet langsamer. Startet er in Rancher
> mit `rosetta error` nicht, dort Rosetta ausschalten.

Es laufen 2 Worker, also 2 Tests gleichzeitig. Andere Anzahl: `docker compose up --scale worker=1`.

> Wer BOPTEST noch aus einem eigenen Ordner `project1-boptest` laufen hat: dort zuerst
> `docker compose down`, sonst ist Port 8000 belegt.

### 2.3 BOPTEST-Gym
Liegt fertig angepasst im Repo (`boptestGymService/`, Tag `v0.8.0` plus die Änderungen aus
**Abschnitt 3**), reduziert auf die Dateien, die unsere Notebooks brauchen: Umgebung,
Plot-Hilfen, KPIs der zwei DQN-Vergleichsagenten und Lizenz. Beispiele, Tests und
vortrainierte Modelle stehen im
[Original-Repo](https://github.com/ibpsa/project1-boptest-gym/tree/v0.8.0).
Es muss nichts mehr geklont oder geändert werden. Den Ordnernamen beibehalten.

> **Wer dort noch einen eigenen Klon hat:** den Ordner vor dem nächsten `git pull` aus dem
> Projekt herausschieben, sonst kann es Konflikte geben.

### 2.4 Python-Umgebung
Im Projektordner:
```
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install ipykernel requests pandas matplotlib scipy gymnasium stable-baselines3
```
macOS/Linux:
```
python3.12 -m venv .venv
.venv/bin/python -m pip install ipykernel requests pandas matplotlib scipy gymnasium stable-baselines3
```
Für exakt dieselben Versionen die Versionsnummern aus Abschnitt 1 anhängen, z. B.
`pandas==3.1.1`.

In VS Code: **Select Kernel → Python Environments → .venv**.

> Falls `.venv\Scripts\activate` mit „Ausführung von Skripts deaktiviert“ scheitert:
> Aktivieren ist nicht nötig, `.venv\Scripts\python.exe` direkt aufrufen.

---

## 3. Anpassungen an BOPTEST-Gym (`boptestGymService`)

Diese Änderungen sind im Repo bereits enthalten und hier nur dokumentiert.

### 3.1 `boptestGymEnv.py`, Zeile 468–469: `random.randint` mit ganzen Zahlen
**Grund:** Ab Python 3.12 akzeptiert `random.randint` keine Kommazahlen mehr.
`3.1536e+7` ist ein float → `TypeError: 'float' object cannot be interpreted as an integer`
beim `reset()` mit `random_start_time=True`.

```python
# vorher
start_time = random.randint(0+self.bgn_year_margin,
                            3.1536e+7-self.end_year_margin)
# nachher
start_time = random.randint(int(0+self.bgn_year_margin),
                            int(3.1536e+7-self.end_year_margin))
```

### 3.2 `examples/test_and_plot.py`, Zeile 99, 170, 172: `.iloc` statt `[0]`
**Grund:** Ab pandas 3.0 sucht `df['time'][0]` bei einem Datums-Index den Index-*Wert* 0
statt des ersten Elements → `KeyError: 0` am Ende jeder Episode (Plot bei
`render_episodes=True`).

```python
# vorher                              # nachher
df['time'][0]                         df['time'].iloc[0]
df['time'][-1]                        df['time'].iloc[-1]
```

---

## 4. Anpassungen im Notebook

| Stelle | Änderung | Grund |
|---|---|---|
| Erste Code-Zelle und DQN-Zelle (Exercise 4) | `url = 'http://127.0.0.1:8000'` | Lokaler Server statt `api.boptest.net` |
| Zelle `!pip install stable-baselines3==2.0.0 numpy==1.24.4` | **nicht ausführen** | Pakete kommen aus der `.venv` (Abschnitt 2.4); numpy 1.24.4 gibt es nicht für Python 3.12 |
| Klon-Zelle (`!rm -rf … git clone -b boptest-gym-service …`) | entfernt | BOPTEST-Gym liegt im Repo (Abschnitt 2.3); der Branch `boptest-gym-service` ist veraltet |
| Alle `env.stop()` auf einer gewrappten Umgebung | `env.unwrapped.stop()` | Ab gymnasium 1.0 reichen Wrapper unbekannte Methoden nicht mehr an die innere Umgebung weiter |
| Alle `env.get_kpis()` auf einer gewrappten Umgebung | `env.unwrapped.get_kpis()` | wie oben |

`env.unwrapped` entfernt keine Wrapper, es greift nur auf die innere BOPTEST-Umgebung zu.
`reset()`, `step()` und das Training laufen weiter über `env`.

---

## 5. Betrieb und typische Probleme

**Arbeitsablauf**
1. Docker Desktop öffnen.
2. Im Projektordner: `docker compose up`
3. Notebook von oben ausführen.
4. Ende: Test stoppen, dann im BOPTEST-Terminal Strg+C und `docker compose down`.

**Zelle hängt bei `select` bzw. beim Erstellen einer Umgebung**
Jeder Worker kann nur einen Test gleichzeitig ausführen. Ein nicht gestoppter Test (z. B.
nach einem Kernel-Neustart) blockiert seinen Worker bis zum Timeout (15 min). Neue Anfragen
warten so lange in der Warteschlange.
- **Vor jedem Kernel-Neustart** den Test stoppen:
  `requests.put(f'{url}/stop/{testid}')` bzw. `env.unwrapped.stop()`
- Hängende Zelle **nicht** abbrechen und Docker **nicht** neu starten – sonst entstehen
  weitere verwaiste Tests.
- Kompletter Neuanfang: `docker compose down`, dann wieder `up`.
  (Strg+C + `up` reicht nicht, die Warteschlange bleibt erhalten.)

**`KeyError: 'payload'`**
Die `testid` ist nicht mehr gültig (Test gestoppt oder nach 15 min ohne Anfrage
abgelaufen). Erste Code-Zelle erneut ausführen. Zur Diagnose die ganze Antwort ausgeben:
`print(requests.put(...).json())`.

**Änderungen an `boptestGymService` greifen nicht**
Python lädt Module nur einmal pro Kernel → Kernel neu starten.
