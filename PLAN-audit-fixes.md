# Plan: Die neun offenen Punkte des Audits vom 7.12. beheben, bevor im Paper-Labor ein Experiment läuft

**Stand:** 2026-12-07 · Schritt 4 von 9 · arbeitet

**Ziel.** Ein CASA-Ergebnis kann nicht mehr still falsch sein, Fehlermeldungen führen in diesem Repo nicht mehr ins Leere, und Text und Code beschreiben dasselbe. Befunde mit Stelle und Beleg: `dev/AUDIT-2026-12-07.md` (Nummern A1–D5 dort).

**Fertig, wenn:** jeder Schritt unten ✓ trägt, `pytest tests/` außer dem bekannten `torch`-Test grün ist, fallacy-detection dieselben fünf roten Tests wie am 7.12. hat und das Register den Stand je Befund nennt.

## Schritte

Ein Commit je Schritt; jeder neue Test war vorher rot.

1. ✓ CASA-Ergebnis absichern (A1–A3): ein Argument mit einer Prämisse ohne Kontext bekommt kein Urteil und steht in `casa_score.skipped` (Schalter `missing_premise`, Vorgabe `skip_item`); NLI-Ergebnisse ohne die Labels `entailment` und `contradiction` brechen ab; die unveränderte Verneinung der Behauptung wird je Einheit vermerkt und gezählt.
2. ✓ Fehler des Antwortlesers von Modellausfällen trennen (A4): ein Leser, dem ein Feld fehlt, wirft `ParserContractError`; der Aufrufweg wiederholt das nicht und bricht den Stapel ab. Jede andere Ausnahme eines Lesers bleibt eine unlesbare Antwort, weil Leser so auch Formatfehler des Modells melden. CASAs Ausfallzeilen tragen `error_type` und `error`.
3. ✓ Pin-Kommando (A5, A9 erster Teil): `python -m stagekit.run.pin` liegt in stagekit (aus fallacy-detection verschoben, dort bleibt `scripts.pin` als Weiterleitung); das Pin-Modul lädt die Themen des Projekts selbst; die Ablehnung nennt die geladenen Themen. Dabei behoben: Seit dem 7.12. (Themen nennen ihre Stufen) fand das Kommando in fallacy-detection beim Festhalten eines neuen Laufs nichts mehr.
4. → Drei kleine Korrekturen (A6–A8): Modell nur für Stufen mit `requires_model`; toter `except KeyError`; `labkit>=0.108.0`. Dazu A9, A10 (Meldung beim Festhalten, ganzer Artefaktschlüssel).
5. ○ Namen und Zähler bei CASA (B1–B5): `ps_mean` je Ebene, `premise_*` statt `stage*`, Zähler für Argumente ohne Label.
6. ○ Architektur-Referenz (C2): `.claude/commands/experiment.md` durch eine Seite ersetzen, die dieses Repo beschreibt.
7. ○ Veraltete Verweise (C1, C3–C5) nachziehen; `docs/coding-style.md` vom Master holen.
8. ○ Doppelungen (D1–D5) zusammenlegen, zuerst die mit abweichendem Verhalten.
9. ○ Eigene Prüfung des Repos: Pre-Commit-Hook mit `pytest`, `pyright`, `ruff`; automatisch behebbare Stilbefunde als eigener Commit.

## Entscheidungen

- Max, 2026-12-07: alle neun Punkte angehen; im Paper-Labor ist noch kein Experiment gestartet, Kennzahlen dürfen also umbenannt werden.
- Claude, 2026-12-07: `missing_premise` ist ein benannter Schalter mit `skip_item` als Vorgabe. In den zwei vollständigen gespeicherten CASA-Läufen von fallacy-detection (198 und 104 Argumente) hat kein Argument eine Prämisse ohne Kontext; die Vorgabe hätte dort kein Urteil geändert.

## Geprüft und nicht geprüft

- Geprüft (Schritt 1): `pytest tests/` 630 bestanden, 1 rot (`torch`); sieben der acht neuen Tests waren vorher rot, der achte (Konfigurationsregel) war schon grün, weil ein unbekannter Schlüssel ohnehin abgelehnt wird. fallacy-detection: dieselben fünf roten Tests, 1228 bestanden.
- Geprüft (Schritt 2): `pytest tests/` 635 bestanden, 1 rot (`torch`); die Tests der neuen Fehlerklasse waren vorher rot, die der Ausfallzeilen fallen bei entfernter Begründung um (Gegenprobe). fallacy-detection: dieselben fünf roten Tests.
- Nicht nachgezogen: Antwortleser in fallacy-detection, die bei fehlendem Feld weiter `ValueError` werfen, werden dort weiter wiederholt.
- Geprüft (Schritt 3): `pytest tests/` 638 bestanden, 1 rot (`torch`); die drei Tests des Kommandos waren vorher rot. fallacy-detection: für alle 44 festgehaltenen Läufe bietet der Lauf ohne vorheriges Laden der Themen genau das an, was der Eintrag hält; dieselben fünf roten Tests.
- Nicht geprüft: Schritte 4–9.
