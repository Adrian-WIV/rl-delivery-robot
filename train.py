import pickle
from pathlib import Path

import numpy as np


GRID_SIZE = 8
START = (0, 0)
PACKAGE = (3, 6)
GOAL = (7, 7)
OBSTACLES = {
    (0, 3),
    (0, 5),
    (2, 6),
    (4, 6),
    (5, 7),
    (6, 6),
}

ACTION_TO_DELTA = {
    0: (-1, 0),  # hoch
    1: (1, 0),   # runter
    2: (0, -1),  # links
    3: (0, 1),   # rechts
}


def initialisiere_q_tabelle() -> dict[tuple[int, int, int], np.ndarray]:
    q_tabelle: dict[tuple[int, int, int], np.ndarray] = {}
    for zeile in range(GRID_SIZE):
        for spalte in range(GRID_SIZE):
            for hat_paket in (0, 1):
                q_tabelle[(zeile, spalte, hat_paket)] = np.zeros(4, dtype=float)
    return q_tabelle


def ist_gueltige_position(zeile: int, spalte: int) -> bool:
    return 0 <= zeile < GRID_SIZE and 0 <= spalte < GRID_SIZE and (zeile, spalte) not in OBSTACLES


def fuehre_aktion_aus(
    zustand: tuple[int, int, int], aktion: int
) -> tuple[tuple[int, int, int], float, bool]:
    zeile, spalte, hat_paket = zustand
    delta_zeile, delta_spalte = ACTION_TO_DELTA[aktion]
    neue_zeile = zeile + delta_zeile
    neue_spalte = spalte + delta_spalte

    belohnung = -1.0
    erreicht_ziel = False

    if not ist_gueltige_position(neue_zeile, neue_spalte):
        belohnung -= 10.0
        neue_zeile, neue_spalte = zeile, spalte

    neuer_hat_paket = hat_paket
    if (neue_zeile, neue_spalte) == PACKAGE and hat_paket == 0:
        neuer_hat_paket = 1
        belohnung += 20.0

    if (neue_zeile, neue_spalte) == GOAL and neuer_hat_paket == 1:
        belohnung += 100.0
        erreicht_ziel = True

    neuer_zustand = (neue_zeile, neue_spalte, neuer_hat_paket)
    return neuer_zustand, belohnung, erreicht_ziel


def waehle_aktion(
    q_tabelle: dict[tuple[int, int, int], np.ndarray],
    zustand: tuple[int, int, int],
    epsilon: float,
    rng: np.random.Generator,
) -> int:
    if rng.random() < epsilon:
        return int(rng.integers(0, 4))
    return int(np.argmax(q_tabelle[zustand]))


def epsilon_fuer_episode(episode_index_1basiert: int, anzahl_episoden: int) -> float:
    epsilon_start = 1.0
    epsilon_ende = 0.05
    if anzahl_episoden <= 1:
        return epsilon_ende
    fortschritt = (episode_index_1basiert - 1) / (anzahl_episoden - 1)
    return epsilon_start + fortschritt * (epsilon_ende - epsilon_start)


def trainiere() -> None:
    anzahl_episoden = 100
    max_schritte = 200
    alpha = 0.1
    gamma = 0.95

    rng = np.random.default_rng(seed=42)
    q_tabelle = initialisiere_q_tabelle()

    episoden_liste: list[dict] = []
    q_snapshots: dict[int, dict[tuple[int, int, int], np.ndarray]] = {}

    for episode_nummer in range(1, anzahl_episoden + 1):
        epsilon = epsilon_fuer_episode(episode_nummer, anzahl_episoden)
        zustand = (START[0], START[1], 0)

        verlauf: list[tuple[int, int, int]] = [zustand]
        zustand_aktion_trace: list[tuple[tuple[int, int, int], int]] = []

        gesamt_belohnung = 0.0
        erreicht_ziel = False

        for _ in range(max_schritte):
            aktion = waehle_aktion(q_tabelle, zustand, epsilon, rng)
            zustand_aktion_trace.append((zustand, aktion))

            naechster_zustand, belohnung, done = fuehre_aktion_aus(zustand, aktion)
            gesamt_belohnung += belohnung

            bestes_q_naechster = float(np.max(q_tabelle[naechster_zustand]))
            aktuelles_q = q_tabelle[zustand][aktion]
            q_tabelle[zustand][aktion] = aktuelles_q + alpha * (
                belohnung + gamma * bestes_q_naechster - aktuelles_q
            )

            zustand = naechster_zustand
            verlauf.append(zustand)

            if done:
                erreicht_ziel = True
                break

        episode_daten = {
            "trajectory": verlauf,
            "total_reward": float(gesamt_belohnung),
            "epsilon": float(epsilon),
            "steps": int(len(zustand_aktion_trace)),
            "reached_goal": bool(erreicht_ziel),
        }
        episoden_liste.append(episode_daten)

        if episode_nummer in (1, 50, 100):
            q_snapshots[episode_nummer] = {
                key: werte.copy() for key, werte in q_tabelle.items()
            }

    daten = {
        "episodes": episoden_liste,
        "q_snapshots": q_snapshots,
        "grid_config": {
            "size": GRID_SIZE,
            "start": START,
            "package": PACKAGE,
            "goal": GOAL,
            "obstacles": sorted(list(OBSTACLES)),
        },
    }

    ausgabe_datei = Path(__file__).with_name("episodes.pkl")
    with ausgabe_datei.open("wb") as f:
        pickle.dump(daten, f)

    letzte_10 = episoden_liste[-10:]
    ziel_in_letzte_10 = sum(1 for ep in letzte_10 if ep["reached_goal"])
    avg_reward_letzte_10 = float(np.mean([ep["total_reward"] for ep in letzte_10]))
    avg_steps_letzte_10 = float(np.mean([ep["steps"] for ep in letzte_10]))

    print("Training abgeschlossen")
    print(f"Gesamtanzahl Episoden: {anzahl_episoden}")
    print(f"Ziel erreicht in den letzten 10 Episoden: {ziel_in_letzte_10}/10")
    print(f"Durchschnittliche Belohnung (letzte 10): {avg_reward_letzte_10:.2f}")
    print(f"Durchschnittliche Schritte (letzte 10): {avg_steps_letzte_10:.2f}")
    print(f"Datei gespeichert: {ausgabe_datei.name}")


if __name__ == "__main__":
    trainiere()