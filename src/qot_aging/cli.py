"""Command line: ``qot-aging generate`` and ``qot-aging calibrate``.

Values from ``--config`` files are overridden by the options given on the
command line.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import yaml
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
    (
        ("-mi", "--maintenance-interval"),
        {
            "dest": "maintenance_interval",
            "type": int,
            "help": "arrivals between amplifier maintenance (0: off)",
        },
    ),
    (("--output-dir",), {"dest": "output_dir", "type": Path, "help": "output directory"}),
)
_GENERATE = (
    (
        ("-bsat", "--bol-saturation-episodes"),
        {"dest": "bol_saturation_episodes", "type": int, "help": "BoL saturation episodes"},
    ),
    (
        ("-bcap", "--bol-capture-episodes"),
        {"dest": "bol_capture_episodes", "type": int, "help": "BoL capture episodes"},
    ),
    (
        ("-asat", "--aging-saturation-episodes"),
        {
            "dest": "aging_saturation_episodes",
            "type": int,
            "help": "aging-on saturation episodes per cycle",
        },
    ),
    (
        ("-acap", "--aging-capture-episodes"),
        {"dest": "aging_capture_episodes", "type": int, "help": "aged capture episodes per cycle"},
    ),
    (("-acyc", "--aging-cycles"), {"dest": "aging_cycles", "type": int, "help": "aging cycles"}),
    (
        ("--capture-burn-in-episodes",),
        {
            "dest": "capture_burn_in_episodes",
            "type": int,
            "help": "capture episodes kept with captured=0 before steady state",
        },
    ),
)
_CALIBRATE = (
    (
        ("-bsat", "--bol-saturation-episodes"),
        {"dest": "bol_saturation_episodes", "type": int, "help": "BoL saturation episodes"},
    ),
    (
        ("-bcap", "--bol-capture-episodes"),
        {"dest": "bol_capture_episodes", "type": int, "help": "BoL measured episodes"},
    ),
    (
        ("-asat", "--aging-saturation-episodes"),
        {
            "dest": "aging_saturation_episodes",
            "type": int,
            "help": "aging-on saturation episodes per cycle",
        },
    ),
    (("-acyc", "--aging-cycles"), {"dest": "aging_cycles", "type": int, "help": "aging cycles"}),
)
# CLI keys that determines the runner behaviour.
_RUN_OPTIONS = {"command", "config", "workers", "force", "log_level"}


def _positive_int(value: str) -> int:
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError(f"must be >= 1: {value}")
    return n


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="qot-aging", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate", help="generate aged-network QoT datasets")
    generate.add_argument("--config", nargs="+", type=Path, help="YAML/JSON configuration file(s)")
    generate.add_argument(
        "--workers",
        type=_positive_int,
        default=1,
        help="configurations run in parallel (must be >= 1)",
    )
    generate.add_argument("--force", action="store_true", help="overwrite existing output files")
    calibrate = subparsers.add_parser("calibrate", help="blocking versus aging for a load")
    calibrate.add_argument("--config", type=Path, help="YAML/JSON configuration file")
    calibrate.add_argument("--force", action="store_true", help="overwrite existing output files")
    for subparser, options in ((generate, _GENERATE), (calibrate, _CALIBRATE)):
        for flags, kwargs in (*_COMMON, *options):
            subparser.add_argument(*flags, **kwargs)  # type: ignore[arg-type]
        subparser.add_argument("--log-level", default="INFO", help="logging level (default INFO)")
    return parser


def _config_overrides(args: argparse.Namespace) -> dict[str, Any]:
    """Config-field CLI values only; excludes run options in ``_RUN_OPTIONS``."""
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


def _generate_one(
    config_path: Path | None, overrides: dict[str, Any], log_level: str, force: bool
) -> Path:
    from .generate import run_generate

    _configure_logging(log_level)
    cfg = load_config(DatasetConfig, config_path, overrides)
    logging.getLogger(__name__).info("Running with %s", cfg.model_dump_json())
    return run_generate(cfg, force=force)


def main(argv: Sequence[str] | None = None) -> int:
    """Run a subcommand. Returns 0 on success, 2 on user/config errors."""
    args = build_parser().parse_args(argv)
    _configure_logging(args.log_level)
    overrides = _config_overrides(args)
    try:
        if args.command == "generate":
            config_paths: list[Path | None] = list(args.config or [None])
            # Validate everything before starting long runs.
            for config_path in config_paths:
                load_config(DatasetConfig, config_path, overrides)
            if args.workers > 1 and len(config_paths) > 1:
                with ProcessPoolExecutor(max_workers=args.workers) as pool:
                    futures = [
                        pool.submit(
                            _generate_one, config_path, overrides, args.log_level, args.force
                        )
                        for config_path in config_paths
                    ]
                    paths = [future.result() for future in futures]
            else:
                paths = [
                    _generate_one(config_path, overrides, args.log_level, args.force)
                    for config_path in config_paths
                ]
            for path in paths:
                print(path)
        elif args.command == "calibrate":
            from .calibrate import run_calibrate

            cfg = load_config(CalibrationConfig, args.config, overrides)
            logging.getLogger(__name__).info("Running with %s", cfg.model_dump_json())
            path, _ = run_calibrate(cfg, force=args.force)
            print(path)
        else:
            raise AssertionError(f"unexpected command: {args.command}")
    except ValidationError as error:
        print(f"invalid configuration:\n{error}", file=sys.stderr)
        return 2
    except (OSError, ValueError, json.JSONDecodeError, yaml.YAMLError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
