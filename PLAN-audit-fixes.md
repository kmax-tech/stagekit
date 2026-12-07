# Plan: Die neun offenen Punkte des Audits vom 7.12. beheben, bevor im Paper-Labor ein Experiment läuft

**Stand:** 2026-12-07 · Schritt 9 von 9 · arbeitet nicht; nächster Schritt ist 9 (unten unter „Nächster Schritt“), nichts wartet auf Max

**Ziel.** Ein CASA-Ergebnis kann nicht mehr still falsch sein, Fehlermeldungen führen in diesem Repo nicht mehr ins Leere, und Text und Code beschreiben dasselbe. Befunde mit Stelle und Beleg: `dev/AUDIT-2026-12-07.md` (Nummern A1–D5 dort; der Abschnitt „Stand der Behebung“ nennt je Befund den Stand).

**Fertig, wenn:** jeder Schritt unten ✓ trägt, `pytest tests/` außer dem bekannten `torch`-Test grün ist, fallacy-detection dieselben fünf roten Tests wie am 7.12. hat und das Register den Stand je Befund nennt.

## Schritte

Ein Commit je Schritt; jeder neue Test war vorher rot, wo nicht anders vermerkt.

1. ✓ CASA-Ergebnis absichern (A1–A3), `ff0801f`: ein Argument mit einer Prämisse ohne Kontext bekommt kein Urteil und steht in `casa_score.skipped` (Schalter `missing_premise`, Vorgabe `skip_item`); NLI-Ergebnisse ohne die Labels `entailment` und `contradiction` brechen ab; die unveränderte Verneinung der Behauptung wird je Einheit vermerkt und gezählt.
2. ✓ Fehler des Antwortlesers von Modellausfällen trennen (A4), `12cd5ae`: ein Leser, dem ein Feld fehlt, wirft `ParserContractError`; der Aufrufweg wiederholt das nicht und bricht den Stapel ab. Jede andere Ausnahme eines Lesers bleibt eine unlesbare Antwort. CASAs Ausfallzeilen tragen `error_type` und `error`.
3. ✓ Pin-Kommando (A5, A9), `53d5fe8`, in fallacy-detection `dba96b55`: `python -m stagekit.run.pin` liegt in stagekit, `scripts.pin` dort leitet weiter; das Pin-Modul lädt die Themen des Projekts selbst; die Ablehnung nennt die geladenen Themen.
4. ✓ Korrekturen im Ausführer (A6, A7, A8, A10), `0f884cb` und `dacd827`: unbekannter Prompt oder Antwortleser wird mit der Stufe benannt; `artifact_config_keys` und Prüfung des ganzen Artefaktschlüssels vor dem Lauf; `labkit>=0.108.0`; ein Modell wird nur für Stufen geladen und vermerkt, die `requires_model` anmelden.
5. ✓ Namen und Zähler bei CASA (B1–B5), `e6b5cb8`: Zähler `n_items_unlabelled`; `resolve_upstream_artifact` verlangt genau eine Abhängigkeit; die zwei Bedeutungen von `ps_mean`, das Wort „stage“ in den Kennzahlen und die zwei Bedingungen für „Antwort fehlt“ stehen in den Docstrings.
6. ✓ Architektur-Referenz (C2): `docs/architecture.md` beschreibt dieses Repo (Pakete, Weg eines Laufs, Stufen, Themen, Modelle und Cache, Laufkennung und Pins); `.claude/commands/experiment.md` ist per `git rm` entfernt, `README.md:9` verweist auf die neue Seite. Geprüft: alle 202 dort in Backticks genannten Pfade und Namen gegen das Repo, vier ohne Treffer sind Dateien des Projekts oder des Laufs (`config/config.yaml`, `published/pins.yaml`, `config_used.yaml`, `run_inputs.yaml`).
7. ✓ Veraltete Verweise (C1, C3–C5): 44 Stellen in Docstrings, Kommentaren und einer Fehlermeldung zeigen jetzt auf das, was hier liegt, oder nennen fallacy-detection als Ort. Neu: `tests/test_topics.py` hält, dass jede Registry des Kerns in `REGISTRY_HOMES` steht (war mit einem entfernten Eintrag rot). `docs/coding-style.md` ist der Master-Stand `7276b9df0647`. Nicht angefasst: datierte Einträge in `NOTES.md` (Geschichte) und `TODO.md:35`.
8. ✓ Doppelungen (D1–D5), die sich unterschiedlich verhielten, zusammengelegt: `PipelineStage.artifact` nennt bei einem fehlenden Artefakt die Stufe und die vorhandenen Schlüssel (vorher im Kern ein nackter `KeyError`, bei CASA zweimal ausgeschrieben); `write_text_atomic` trägt `save_json`, `save_yaml` und `write_pins`, damit wird auch `config_used.yaml` ganz oder gar nicht geschrieben; gespeicherte Zeilen-Artefakte und Parse-Diagnosen gehen über `load_jsonl` und `save_jsonl`; CASA meldet Skips über `skip_metrics`; Tests halten `REGISTRATIONS` und `PUBLISHER_STAGE_TYPES` in beiden Richtungen; `build_llm_tasks` (kein Aufrufer hier, in fallacy-detection und im Paper-Labor) entfernt. Entschieden und im Code vermerkt: der Laufindex rechnet eine fehlende Laufkennung weiter neu, das Pinnen lehnt ab. Liegen gelassen, in `TODO.md` unter „Audit 2026-12-07“: die Doppelungen ohne abweichendes Verhalten.
9. ○ Eigene Prüfung des Repos: Pre-Commit-Hook mit `pytest`, `pyright`, `ruff`; automatisch behebbare Stilbefunde als eigener Commit.

## Nächster Schritt

Schritt 9. Das Repo hat keinen Hook und keine CI. Zu tun: `.pre-commit-config.yaml` oder `.git/hooks/pre-commit` über ein versioniertes Skript, das `pytest tests/ -q`, `pyright` und `ruff check` laufen lässt. Vorher klären, was heute rot wäre: `ruff check` meldet 370 Befunde (283 automatisch behebbar; die behebbaren als eigener Commit ohne Verhaltensänderung), `pyright` ist noch nicht gelaufen, und `tests/test_architecture.py::test_every_module_imports_alone` ist rot, solange `torch` im `.venv` fehlt (entweder das Extra `bert` installieren oder den Test die zwei torch-Module überspringen lassen, wenn `torch` fehlt). Danach Plan auflösen: Offenes in `TODO.md`, dann `git rm PLAN-audit-fixes.md`.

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
- Schritt 6 ändert nur Text; `pytest tests/` hier danach 650 bestanden, 1 rot wie zuvor, fallacy-detection nicht erneut gelaufen.
- Schritt 7, geprüft: `pytest tests/` hier 650 bestanden, 1 rot wie zuvor; fallacy-detection ohne die zwei Dateien mit den bekannten roten Tests 1175 bestanden, Exit 0.
- Schritt 8, geprüft: `pytest tests/` hier 658 bestanden, 1 rot wie zuvor; fallacy-detection ohne die zwei Dateien mit den bekannten roten Tests 1175 bestanden, Exit 0. Fünf neue Tests waren vor der Änderung rot, die zwei Listen-Tests je mit einem entfernten Eintrag.
- Nicht geprüft: Schritt 9.
