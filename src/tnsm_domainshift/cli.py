"""Command line: ``tnsm-domainshift generate`` and ``tnsm-domainshift calibrate``.

Values from ``--config`` files are overridden by the options given on the
command line.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .config import CalibrationConfig, DatasetConfig, load_config

# Option destinations are the configuration keys.
_COMMON = (
    (("--seed",), {"type": int, "help": "seed of the traffic, aging and random-path RNGs"}),
    (
        ("-t", "--topology-name"),
        {"dest": "topology_name", "help": "topology (nobel-eu, germany50, ...)"},
    ),
    (("-l", "--load"), {"type": float, "help": "offered load (Erlang)"}),
    (
        ("-s", "--episode-length"),
        {"dest": "episode_length", "type": int, "help": "arrivals per episode"},
    ),
    (
        ("-ai", "--aging-interval"),
        {"dest": "aging_interval", "type": int, "help": "arrivals between aging events"},
    ),
    (("--output-dir",), {"dest": "output_dir", "type": Path, "help": "output directory"}),
)
_GENERATE = (
    (
        ("-esb", "--num-episodes-bol-saturation"),
        {"dest": "num_episodes_bol_saturation", "type": int},
    ),
    (("-eb", "--num-episodes-bol-capture"), {"dest": "num_episodes_bol_capture", "type": int}),
    (
        ("-esa", "--num-episodes-aging-saturation"),
        {"dest": "num_episodes_aging_saturation", "type": int},
    ),
    (("-ea", "--num-episodes-aging-capture"), {"dest": "num_episodes_aging_capture", "type": int}),
    (("-ac", "--aging-cycles"), {"dest": "aging_cycles", "type": int}),
    (("--capture-warmup-episodes",), {"dest": "capture_warmup_episodes", "type": int}),
)
_CALIBRATE = (
    (
        ("-esb", "--num-episodes-saturation-bol"),
        {"dest": "num_episodes_saturation_bol", "type": int},
    ),
    (("-eb", "--num-episodes-bol"), {"dest": "num_episodes_bol", "type": int}),
    (("-ea", "--num-episodes-aging"), {"dest": "num_episodes_aging", "type": int}),
    (("-na", "--num-aging-cycles"), {"dest": "num_aging_cycles", "type": int}),
)
_RUN_OPTIONS = {"command", "config", "workers", "log_level"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tnsm-domainshift", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate", help="generate aged-network QoT datasets")
    generate.add_argument("--config", nargs="+", type=Path, help="YAML/JSON configuration file(s)")
    generate.add_argument("--workers", type=int, default=1, help="configurations run in parallel")
    calibrate = subparsers.add_parser("calibrate", help="blocking versus aging for a load")
    calibrate.add_argument("--config", type=Path, help="YAML/JSON configuration file")
    for subparser, options in ((generate, _GENERATE), (calibrate, _CALIBRATE)):
        for flags, kwargs in (*_COMMON, *options):
            subparser.add_argument(*flags, **kwargs)  # type: ignore[arg-type]
        subparser.add_argument("--log-level", default="INFO", help="logging level (default INFO)")
    return parser


def _overrides(args: argparse.Namespace) -> dict[str, Any]:
    return {
        key: value
        for key, value in vars(args).items()
        if key not in _RUN_OPTIONS and value is not None
    }


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=level.upper(),
        format="%(asctime)s | %(levelname)-7s | %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def _generate_one(config_path: Path | None, overrides: dict[str, Any], log_level: str) -> Path:
    from .generate import run_generate

    _configure_logging(log_level)
    cfg = load_config(DatasetConfig, config_path, overrides)
    logging.getLogger(__name__).info("Running with %s", cfg.model_dump_json())
    return run_generate(cfg)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _configure_logging(args.log_level)
    overrides = _overrides(args)
    try:
        if args.command == "generate":
            configs: list[Path | None] = list(args.config or [None])
            # Validate everything before starting long runs.
            for config_path in configs:
                load_config(DatasetConfig, config_path, overrides)
            if args.workers > 1 and len(configs) > 1:
                with ProcessPoolExecutor(max_workers=args.workers) as pool:
                    futures = [
                        pool.submit(_generate_one, c, overrides, args.log_level) for c in configs
                    ]
                    paths = [future.result() for future in futures]
            else:
                paths = [_generate_one(c, overrides, args.log_level) for c in configs]
            for path in paths:
                print(path)
        else:
            from .calibrate import run_calibrate

            cfg = load_config(CalibrationConfig, args.config, overrides)
            logging.getLogger(__name__).info("Running with %s", cfg.model_dump_json())
            path, _ = run_calibrate(cfg)
            print(path)
    except ValidationError as error:
        print(f"invalid configuration:\n{error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
