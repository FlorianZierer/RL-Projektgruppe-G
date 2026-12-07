# RL-Projektgruppe G: Gebäuderegelung mit BOPTEST

Ein RL-Agent regelt die Wärmepumpe eines simulierten Wohnhauses (BOPTEST-Testfall
`bestest_hydronic_heat_pump`).

## Einrichtung (einmalig)

Voraussetzungen: Git, Python 3.12 und Docker Desktop oder Rancher Desktop (mindestens 4 GB RAM
für Docker).

```
git clone https://github.com/FlorianZierer/RL-Projektgruppe-G.git
cd RL-Projektgruppe-G
```

Windows:
```
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

macOS/Linux:
```
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Starten

1. Docker starten.
2. Im Projektordner den BOPTEST-Server starten und das Terminal offen lassen:
   ```
   docker compose up
   ```
   Bereit, sobald `provision-1 exited with code 0` erscheint.
   Test im Browser: http://127.0.0.1:8000/version
3. Notebook öffnen, `.venv` als Kernel wählen und von oben ausführen.

Beenden: im Notebook `env.unwrapped.stop()`, dann im Terminal Strg+C und `docker compose down`.

## Wenn etwas hängt

- **Umgebung wird nicht erstellt:** Es laufen höchstens 2 Tests gleichzeitig. Nicht gestoppte Tests
  blockieren bis zu 15 Minuten. Neuanfang: `docker compose down`, dann `docker compose up`.
- **`KeyError: 'payload'`:** Der Test ist abgelaufen. Umgebung neu erstellen.
- **`rosetta error` (Mac mit Rancher Desktop):** Rosetta in den Einstellungen ausschalten.

## Quellen

- `Building_Control_with_RL_using_BOPTEST.ipynb`: Tutorial von Javier Arroyo, David Blum, Kyle Benne
  und Iago Figueroa, CCAI Summer School 2022
  ([Vortrag](https://drive.google.com/file/d/1lvCVQef_kctwCagA5QOVj7QljHQ1xKUQ/view))
- `boptest/`: [BOPTEST](https://github.com/ibpsa/project1-boptest), Commit `cd83b213`, gekürzt
- `boptestGymService/`: [BOPTEST-Gym](https://github.com/ibpsa/project1-boptest-gym) v0.8.0, gekürzt
  und für Python 3.12 und pandas 3 angepasst
