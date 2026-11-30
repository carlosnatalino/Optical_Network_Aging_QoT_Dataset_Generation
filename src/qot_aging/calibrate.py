"""``calibrate``: blocking versus aging for a load, to choose the loads of a study.

Phases: BoL saturation (random-path heuristic), BoL measurement (row cycle 0),
then ``aging_cycles`` measurements of ``aging_saturation_episodes`` episodes each
during which the network ages every ``aging_interval`` arrivals (rows 1..N) and,
with ``maintenance_interval`` > 0, worn amplifiers are replaced.
The table is printed and written as CSV.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

from .bootstrap import prepare_run
from .config import CalibrationConfig
from .runner import PhaseStats

log = logging.getLogger(__name__)

COLUMNS = (
    "phase",
    "cycle",
    "av_blocking_rate",
    "blocking_ratio",
    "blocked",
    "blocked_resources",
    "blocked_qot",
    "aging_events",
    "aging_events_cumulative",
    "amplifier_replacements",
)


def run_calibrate(
    cfg: CalibrationConfig, *, force: bool = False
) -> tuple[Path, list[dict[str, object]]]:
    path = Path(cfg.output_dir) / f"{cfg.file_stem}.csv"
    if path.exists() and not force:
        raise FileExistsError(f"refusing to overwrite {path} (pass --force)")
    path.parent.mkdir(parents=True, exist_ok=True)
    prepared = prepare_run(cfg)
    runner = prepared.runner
    runner.run_phase(
        name="bol_saturation",
        kind="bol_saturation",
        cycle=0,
        episodes=cfg.bol_saturation_episodes,
        policy=prepared.random_policy,
        policy_name="random",
    )
    measured: list[tuple[str, PhaseStats]] = [
        (
            "BoL",
            runner.run_phase(
                name="bol",
                kind="bol",
                cycle=0,
                episodes=cfg.bol_capture_episodes,
                policy=prepared.shortest_policy,
                policy_name="shortest",
            ),
        )
    ]
    for cycle in range(1, cfg.aging_cycles + 1):
        stats = runner.run_phase(
            name=f"aging_{cycle}",
            kind="aging",
            cycle=cycle,
            episodes=cfg.aging_saturation_episodes,
            policy=prepared.shortest_policy,
            policy_name="shortest",
            aging=prepared.aging,
            aging_interval=cfg.aging_interval,
            maintenance=prepared.maintenance,
            maintenance_interval=cfg.maintenance_interval,
        )
        measured.append(("Aged", stats))

    rows: list[dict[str, object]] = []
    cumulative = 0
    for phase, stats in measured:
        cumulative += stats.aging_events
        rows.append(
            {
                "phase": phase,
                "cycle": stats.cycle,
                "av_blocking_rate": stats.mean_episode_blocking_rate,
                "blocking_ratio": stats.blocking_ratio,
                "blocked": stats.blocked,
                "blocked_resources": stats.blocked_resources,
                "blocked_qot": stats.blocked_qot,
                "aging_events": stats.aging_events,
                "aging_events_cumulative": cumulative,
                "amplifier_replacements": stats.amplifier_replacements,
            }
        )

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    header = (
        f"Topology: {cfg.topology_name}, load: {cfg.load:g}\n"
        f"aging interval: {cfg.aging_interval}, episode length: {cfg.episode_length}, "
        f"maintenance interval: {cfg.maintenance_interval or 'off'}"
    )
    print("\n=== Summary ===")
    print(header)
    print(format_table(rows))
    print("================================================")
    print("Every 10th cycle")
    print(header)
    print(format_table([row for row in rows if int(str(row["cycle"])) % 10 == 0]))
    log.info("Calibration table saved to %s", path)
    return path, rows


def format_table(rows: list[dict[str, object]]) -> str:
    """Right-aligned text table (as ``pandas.DataFrame.to_string(index=False)``)."""
    cells = [list(COLUMNS)] + [
        [f"{row[c]:.6f}" if isinstance(row[c], float) else str(row[c]) for c in COLUMNS]
        for row in rows
    ]
    widths = [max(len(line[i]) for line in cells) for i in range(len(COLUMNS))]
    return "\n".join(
        " ".join(cell.rjust(width) for cell, width in zip(line, widths, strict=True))
        for line in cells
    )
