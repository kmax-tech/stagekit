# Plan: Die neun offenen Punkte des Audits vom 7.12. beheben, bevor im Paper-Labor ein Experiment läuft

**Stand:** 2026-12-07 · Schritt 1 von 9 · arbeitet

**Ziel.** Ein CASA-Ergebnis kann nicht mehr still falsch sein, Fehlermeldungen führen in diesem Repo nicht mehr ins Leere, und Text und Code beschreiben dasselbe. Befunde mit Stelle und Beleg: `dev/AUDIT-2026-12-07.md` (Nummern A1–D5 dort).

**Fertig, wenn:** jeder Schritt unten ✓ trägt, `pytest tests/` außer dem bekannten `torch`-Test grün ist, fallacy-detection dieselben fünf roten Tests wie am 7.12. hat und das Register den Stand je Befund nennt.

## Schritte

Ein Commit je Schritt; jeder neue Test war vorher rot.

1. → CASA-Ergebnis absichern (A1–A3): Prämisse ohne Kontext zählt und macht das Argument zum Ausfall; unbekannte NLI-Labels brechen ab; unveränderte Verneinung der Behauptung wird gezählt.
2. ○ Fehler des Antwortlesers von Modellausfällen trennen (A4); Meldung in die Ausfalldaten.
3. ○ Pin-Kommando (A5): als `python -m stagekit.run.pin` ausliefern oder Meldungen neutral fassen.
4. ○ Drei kleine Korrekturen (A6–A8): Modell nur für Stufen mit `requires_model`; toter `except KeyError`; `labkit>=0.108.0`. Dazu A9, A10 (Meldung beim Festhalten, ganzer Artefaktschlüssel).
5. ○ Namen und Zähler bei CASA (B1–B5): `ps_mean` je Ebene, `premise_*` statt `stage*`, Zähler für Argumente ohne Label.
6. ○ Architektur-Referenz (C2): `.claude/commands/experiment.md` durch eine Seite ersetzen, die dieses Repo beschreibt.
7. ○ Veraltete Verweise (C1, C3–C5) nachziehen; `docs/coding-style.md` vom Master holen.
8. ○ Doppelungen (D1–D5) zusammenlegen, zuerst die mit abweichendem Verhalten.
9. ○ Eigene Prüfung des Repos: Pre-Commit-Hook mit `pytest`, `pyright`, `ruff`; automatisch behebbare Stilbefunde als eigener Commit.

## Entscheidungen

- Max, 2026-12-07: alle neun Punkte angehen; im Paper-Labor ist noch kein Experiment gestartet, Kennzahlen dürfen also umbenannt werden.
- Offen, bei Max: Schritt 1 ändert in fallacy-detection, welche Argumente ein CASA-Urteil bekommen (ein Argument mit einer Prämisse ohne Kontext wird Ausfall statt bewertet). Die gespeicherten Läufe dort bleiben, wie sie sind; ein neuer Lauf wäre nicht mehr Zeile für Zeile mit dem Labor-Lauf vergleichbar. Vorschlag: als benannter Schalter mit dem neuen Verhalten als Vorgabe.

## Geprüft und nicht geprüft

- Nicht geprüft: alles; Schritt 1 läuft.
