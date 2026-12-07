"""Pin a run as the input of downstream pipelines, or list the pins.

A pin maps a coordinate (the address consumer YAMLs interpolate) to one
run under output/ with run_id, repro_hash and per-artifact hashes; see
stagekit/run/pins.py. Pinning is the operator's decision after a run —
never a side effect of running. Which artifacts a run offers depends on
the topics the project's config names; ``stagekit.run.pins`` loads them.

Usage:
    python -m stagekit.run.pin <run_dir> <coordinate> [--note "why this run"]
    python -m stagekit.run.pin --list

Examples:
    python -m stagekit.run.pin output/pipeline/hong-counterfactual-llama__…/hong-counterfactual-llama_2026-05-24_10-03-21 \\
        counterfactual/hong/llama3.2/neutral/p1
    python -m stagekit.run.pin --list        # one line per pin, OK / BROKEN with the reason

Exit status: 0 when the pin was written (or every listed pin is intact),
1 on a refused pin or any broken pin.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from stagekit.run import pins


def _list() -> int:
    statuses = pins.list_pins()
    if not statuses:
        print(f"No pins in {pins.pins_file(None)}")
        return 0
    broken = 0
    width = max(len(s.pin.coordinate) for s in statuses)
    for s in statuses:
        state = "OK    " if s.ok else "BROKEN"
        broken += not s.ok
        run_name = Path(s.pin.run_dir).name
        print(
            f"{state}  {s.pin.coordinate:<{width}}  {run_name}  "
            f"{s.pin.repro_hash[:8]}  {s.pin.pinned_at}"
            + (f"  # {s.pin.note}" if s.pin.note else "")
        )
        for problem in s.problems:
            print(f"        - {problem}")
    print(f"\n{len(statuses)} pin(s), {broken} broken")
    return 1 if broken else 0


def _pin(args) -> int:
    try:
        new, old = pins.pin(Path(args.run_dir), args.coordinate, note=args.note)
    except pins.PinError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    print(f"pinned '{new.coordinate}' -> {new.run_dir}")
    print(f"  run_id {new.run_id}, repro_hash {new.repro_hash[:12]}…")
    print(f"  artifacts: {', '.join(sorted(new.artifacts))}")
    if old is not None:
        print(f"  replaced: {old.run_dir} (pinned {old.pinned_at}; see git history of the pins file)")
    print(f"  written to {pins.pins_file(None)} — commit it.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", nargs="?", help="run directory under output/")
    ap.add_argument("coordinate", nargs="?", help="e.g. counterfactual/hong/llama3.2/neutral/p1")
    ap.add_argument("--note", default="", help="why this run and not the newest")
    ap.add_argument("--list", action="store_true", help="list every pin with its live state")
    args = ap.parse_args(argv)

    if args.list:
        if args.run_dir or args.coordinate:
            ap.error("--list takes no positional arguments")
        return _list()
    if not (args.run_dir and args.coordinate):
        ap.error("give <run_dir> <coordinate>, or --list")
    return _pin(args)


if __name__ == "__main__":
    sys.exit(main())
