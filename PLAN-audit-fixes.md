# Plan: Die neun offenen Punkte des Audits vom 7.12. beheben, bevor im Paper-Labor ein Experiment läuft

**Stand:** 2026-12-07 · Schritt 6 von 9 · arbeitet nicht; nächster Schritt ist 6 (unten unter „Nächster Schritt“), nichts wartet auf Max

**Ziel.** Ein CASA-Ergebnis kann nicht mehr still falsch sein, Fehlermeldungen führen in diesem Repo nicht mehr ins Leere, und Text und Code beschreiben dasselbe. Befunde mit Stelle und Beleg: `dev/AUDIT-2026-12-07.md` (Nummern A1–D5 dort; der Abschnitt „Stand der Behebung“ nennt je Befund den Stand).

**Fertig, wenn:** jeder Schritt unten ✓ trägt, `pytest tests/` außer dem bekannten `torch`-Test grün ist, fallacy-detection dieselben fünf roten Tests wie am 7.12. hat und das Register den Stand je Befund nennt.

## Schritte

Ein Commit je Schritt; jeder neue Test war vorher rot, wo nicht anders vermerkt.

1. ✓ CASA-Ergebnis absichern (A1–A3), `ff0801f`: ein Argument mit einer Prämisse ohne Kontext bekommt kein Urteil und steht in `casa_score.skipped` (Schalter `missing_premise`, Vorgabe `skip_item`); NLI-Ergebnisse ohne die Labels `entailment` und `contradiction` brechen ab; die unveränderte Verneinung der Behauptung wird je Einheit vermerkt und gezählt.
2. ✓ Fehler des Antwortlesers von Modellausfällen trennen (A4), `12cd5ae`: ein Leser, dem ein Feld fehlt, wirft `ParserContractError`; der Aufrufweg wiederholt das nicht und bricht den Stapel ab. Jede andere Ausnahme eines Lesers bleibt eine unlesbare Antwort. CASAs Ausfallzeilen tragen `error_type` und `error`.
3. ✓ Pin-Kommando (A5, A9), `53d5fe8`, in fallacy-detection `dba96b55`: `python -m stagekit.run.pin` liegt in stagekit, `scripts.pin` dort leitet weiter; das Pin-Modul lädt die Themen des Projekts selbst; die Ablehnung nennt die geladenen Themen.
4. ✓ Korrekturen im Ausführer (A6, A7, A8, A10), `0f884cb` und `dacd827`: unbekannter Prompt oder Antwortleser wird mit der Stufe benannt; `artifact_config_keys` und Prüfung des ganzen Artefaktschlüssels vor dem Lauf; `labkit>=0.108.0`; ein Modell wird nur für Stufen geladen und vermerkt, die `requires_model` anmelden.
5. ✓ Namen und Zähler bei CASA (B1–B5), `e6b5cb8`: Zähler `n_items_unlabelled`; `resolve_upstream_artifact` verlangt genau eine Abhängigkeit; die zwei Bedeutungen von `ps_mean`, das Wort „stage“ in den Kennzahlen und die zwei Bedingungen für „Antwort fehlt“ stehen in den Docstrings.
6. ○ Architektur-Referenz (C2): `.claude/commands/experiment.md` durch eine Seite ersetzen, die dieses Repo beschreibt.
7. ○ Veraltete Verweise (C1, C3–C5) nachziehen; `docs/coding-style.md` vom Master holen.
8. ○ Doppelungen (D1–D5) zusammenlegen, zuerst die mit abweichendem Verhalten.
9. ○ Eigene Prüfung des Repos: Pre-Commit-Hook mit `pytest`, `pyright`, `ruff`; automatisch behebbare Stilbefunde als eigener Commit.

## Nächster Schritt

Schritt 6. Ausgangslage: `.claude/commands/experiment.md` (rund 560 Zeilen) beschreibt Verzeichnisbaum, Kommandos und Stufenlisten von fallacy-detection; die 22 Einzelbefunde stehen in `dev/audit-2026-12-07-drift.md` ab Zeile 78. fallacy-detection hat eine eigene Kopie derselben Datei (`/Users/max/projects/fallacy-detection/.claude/commands/experiment.md`), die dort richtig ist. Zu tun: hier eine kurze Architekturseite schreiben (Pakete `stagekit/` und `stagekit_casa/`, Weg eines Laufs durch Konfiguration → Ausführer → Stufe → Modellaufruf → Artefakt, Themen und was sie anmelden, Pins), jede Aussage am Code geprüft; `README.md` verweist dann auf sie. Danach Schritt 7 nach derselben Liste (`dev/audit-2026-12-07-drift.md`, Gruppen a und b), Schritt 8 nach `dev/audit-2026-12-07-homes.md`.

Nach jedem Schritt: `.venv/bin/python -m pytest tests/ -q` hier und `python -m pytest tests/ -q` in `/Users/max/projects/fallacy-detection` (pyenv-Umgebung `argument-fallacies`, stagekit dort editierbar eingebunden); erwartet sind hier 1 roter Test (`torch`), dort die fünf unten.

## Entscheidungen

- Max, 2026-12-07: alle neun Punkte angehen; im Paper-Labor ist noch kein Experiment gestartet.
- Claude, 2026-12-07: `missing_premise` ist ein benannter Schalter mit `skip_item` als Vorgabe. In den zwei vollständigen gespeicherten CASA-Läufen von fallacy-detection (198 und 104 Argumente) hat kein Argument eine Prämisse ohne Kontext; die Vorgabe hätte dort kein Urteil geändert.
- Claude, 2026-12-07 (B2): Die Kennzahlen `premise_stages`, `stages_short`, `stages_duplicate_context`, `stages_negation_unchanged` und das Feld `ps_mean` behalten ihre Namen. Sie stehen als Kriterium und Ausbeute im registrierten Protokoll `/Users/max/projects/fallacy-detection/config/experiments/casa/PROTOCOL-casa-repro.md` und in den gespeicherten Läufen dort.
- A6, nach Prüfung am Bestand (Max' Vorgabe: erst prüfen, wie fallacy-detection den Modellnamen verwendet), 2026-12-07: Der Eintrag je Stufe beschrieb die für den Lauf konfigurierte Modellangabe, nicht ein benutztes Modell. Laden und Vermerken wurden zusammen auf Stufen mit `requires_model` beschränkt. Belege: in keinem der 157 gespeicherten Läufe kommt der Modellname des Laufs von einer Stufe ohne Modell (73 von einer Stufe mit Modell, 13 von einem Stufentyp alter Läufe, den die Registry nicht mehr kennt, 71 tragen keinen); Tabellenzeilen nehmen das Modell aus der Laufkonfiguration; keine der 55 Stufen in fallacy-detection liest ein Modell, ohne es anzumelden.

## Geprüft und nicht geprüft

- Geprüft, Stand `dacd827`: `pytest tests/` hier 650 bestanden, 1 rot (`tests/test_architecture.py::test_every_module_imports_alone`, `torch` fehlt im `.venv`). fallacy-detection: 1228 bestanden, 5 rot wie vor allen Änderungen (`tests/test_baseline.py` dreimal `test_pilot_cache_*`, `tests/test_config_validation.py` zweimal `test_a_field_without_framework_default_must_be_set`).
- Geprüft am Bestand von fallacy-detection: alle 44 festgehaltenen Läufe bieten ohne vorheriges Laden der Themen genau das an, was ihr Eintrag hält (Schritt 3); die zwei CASA-Läufe und die 157 Läufe wie unter „Entscheidungen“.
- Nicht geprüft: ein Lauf mit einem echten Modell, weder für CASA noch für die Änderung am Ausführer. Eine Themen-Stufe, die ein Modell benutzt, ohne `requires_model` anzumelden, bekäme jetzt keines und scheiterte beim ersten Zugriff.
- Nicht nachgezogen: `/Users/max/projects/fallacy-detection/src/parsers/tournament.py:48` wirft bei fehlendem Feld weiter `ValueError` und wird deshalb weiter wiederholt (Schritt 2 gilt dort erst mit `ParserContractError`).
- Nicht geprüft: Schritte 6–9.
