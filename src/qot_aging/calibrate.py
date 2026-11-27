"""``calibrate``: blocking versus aging for a load, to choose the loads of a study.

Phases: BoL saturation (random-path heuristic), BoL measurement (row cycle 0),
then ``num_aging_cycles`` measurements of ``num_episodes_aging`` episodes each
during which the network ages every ``aging_interval`` arrivals (rows 1..N).
The table is printed and written as CSV.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

import numpy as np

from .aging import AgingModel
from .config import CalibrationConfig
from .network import build_env
from .policies import random_available_path, shortest_available_path
from .runner import PhaseStats, StreamRunner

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
)


def run_calibrate(cfg: CalibrationConfig) -> tuple[Path, list[dict[str, object]]]:
    total_arrivals = cfg.total_episodes * cfg.episode_length
    env = build_env(cfg, total_arrivals)
    env.reset(seed=cfg.seed)
    aging_seed, policy_seed = np.random.SeedSequence(cfg.seed).spawn(2)
    aging = AgingModel(
        attenuation_increase_db=cfg.aging_attenuation_increase_db,
        noise_figure_increase_db=cfg.aging_noise_figure_increase_db,
        max_noise_figure_db=cfg.aging_max_noise_figure_db,
        rng=np.random.default_rng(aging_seed),
    )
    runner = StreamRunner(env, cfg.episode_length, total_arrivals)
    shortest = shortest_available_path(cfg.qot_extra_slots)
    runner.run_phase(
        name="bol_saturation",
        kind="bol_saturation",
        cycle=0,
        episodes=cfg.num_episodes_saturation_bol,
        policy=random_available_path(np.random.default_rng(policy_seed), cfg.qot_extra_slots),
        policy_name="random",
    )
    measured: list[tuple[str, PhaseStats]] = [
        (
            "BoL",
            runner.run_phase(
                name="bol",
                kind="bol",
                cycle=0,
                episodes=cfg.num_episodes_bol,
                policy=shortest,
                policy_name="shortest",
            ),
        )
    ]
    for cycle in range(1, cfg.num_aging_cycles + 1):
        stats = runner.run_phase(
            name=f"aging_{cycle}",
            kind="aging",
            cycle=cycle,
            episodes=cfg.num_episodes_aging,
            policy=shortest,
            policy_name="shortest",
            aging=aging,
            aging_interval=cfg.aging_interval,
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
            }
        )

    path = Path(cfg.output_dir) / f"{cfg.file_stem}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    header = (
        f"Topology: {cfg.topology_name}, load: {cfg.load:g}\n"
        f"aging interval: {cfg.aging_interval}, episode length: {cfg.episode_length}"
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
