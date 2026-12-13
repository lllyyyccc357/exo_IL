"""Headless collection, validation and offline export command line."""
from __future__ import annotations

import argparse
import json
from typing import Sequence

from ..adapters.log_io import _to_jsonable
from .collector import TrialDataCollector
from .export import (discover_trials, export_training_manifest,
                     load_recorded_trial)
from .schema import SCENARIO_TYPES, TrialCollectionMeta
from .sources import (MockSensorSource, RokidGlassesCollectorSource,
                      Ros2JazzySource)


def main(argv: Sequence[str] | None = None) -> int:
    """Run a subcommand; report failures with a nonzero exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    record = commands.add_parser('record')
    record.add_argument('--source', choices=('mock', 'ros2'), default='mock')
    record.add_argument('--with-rokid', action='store_true')
    record.add_argument('--rokid-ble')
    for key in ('subject', 'stair', 'trial-id', 'out-dir'):
        record.add_argument(f'--{key}', required=True)
    record.add_argument('--scenario', choices=SCENARIO_TYPES, required=True)
    record.add_argument('--duration-s', type=float, default=3.0)
    topic_keys = {'imu-left': 'left', 'imu-right': 'right',
                  'joints': 'joints', 'joy': 'joy', 'image': 'image'}
    for name in topic_keys:
        record.add_argument(f'--topic-{name}')
    validate = commands.add_parser('validate')
    validate.add_argument('--dataset-root', '--out-dir', required=True)
    export = commands.add_parser('export')
    export.add_argument('--dataset-root', required=True)
    export.add_argument('--out-manifest-path', '--out-manifest', required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'record':
            if args.rokid_ble and not args.with_rokid:
                raise ValueError('--rokid-ble requires --with-rokid')
            lead = {'left_lead_stair': 'left',
                    'right_lead_stair': 'right'}.get(args.scenario, 'none')
            meta = TrialCollectionMeta(args.subject, args.stair, args.trial_id,
                                       args.scenario, lead,
                                       with_rokid=args.with_rokid)
            glasses = None
            if args.with_rokid and (args.source == 'ros2' or args.rokid_ble):
                glasses = RokidGlassesCollectorSource(ble_mac=args.rokid_ble)
            source = (MockSensorSource(args.with_rokid and glasses is None)
                      if args.source == 'mock' else Ros2JazzySource(topics={
                          key: getattr(args, 'topic_' + name.replace('-', '_'))
                          for name, key in topic_keys.items()
                          if getattr(args, 'topic_' + name.replace('-', '_'))
                      }))
            collector = TrialDataCollector(
                args.out_dir, meta, source, glasses,
            )
            path = collector.record(args.duration_s)
            print(path)
        elif args.command == 'validate':
            results = {
                str(path): _to_jsonable(load_recorded_trial(path).statistics)
                for path in discover_trials(args.dataset_root)
            }
            print(json.dumps(results, indent=2))
        else:
            manifest = export_training_manifest(args.dataset_root,
                                                args.out_manifest_path)
            print(json.dumps(manifest, indent=2))
        return 0
    except KeyboardInterrupt:
        return 130
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
        print(f'collection error: {exc}', file=__import__('sys').stderr)
        return 1
