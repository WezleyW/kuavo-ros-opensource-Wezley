#!/usr/bin/env python3
"""Verify the aligned runtime sources against the recorded source snapshot."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument('--models', action='store_true', help='Also verify the retained competition model/scene snapshot')
    args = parser.parse_args()
    manifest = args.workspace/'src/kuavo_sim_scenarios/STRICT_ALIGNMENT.json'
    data = json.loads(manifest.read_text())
    failures = []
    records = list(data['records'])
    overrides = {item['file']: item for item in data.get('authorized_source_overrides', [])}
    canonical = {item['file']: item['sha256'] for item in records}
    additions = data.get('authorized_source_additions', [])
    added_names = {item['file'] for item in additions}
    records.extend(additions)
    for name, item in overrides.items():
        if canonical.get(name) != item['upstream_sha256']:
            failures.append('override has no matching upstream snapshot: ' + name)
    if args.models:
        model_manifest = manifest.with_name('PRESERVED_MODELS.json')
        records.extend(json.loads(model_manifest.read_text())['records'])
    for item in records:
        path = args.workspace/item['file']
        expected = overrides.get(item['file'], item)['sha256']
        if expected.startswith('symlink:'):
            actual = 'symlink:' + os.readlink(path) if path.is_symlink() else None
        else:
            actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        if actual != expected:
            failures.append(item['file'])
    generated = {item['file'] for item in data.get('generated_build_files', [])}
    for item in data['archived_target_only']:
        if item['file'] in generated or item['file'] in added_names:
            # Generated headers and explicitly restored, hash-checked additions.
            continue
        path = args.workspace/item['file']
        if path.exists() or path.is_symlink():
            failures.append('retired file reappeared: '+item['file'])
    if failures:
        print('\n'.join(failures), file=sys.stderr)
        return 1
    print('PASS: %d source files match the kuavo-ros-control snapshot; %d documented user-requested overrides verified; %d obsolete files remain archived.' %
          (len(data['records']) - len(overrides), len(overrides),
           sum(item['file'] not in generated | added_names
               for item in data['archived_target_only'])))
    if additions:
        print('PASS: %d documented source additions verified.' % len(additions))
    if args.models:
        print('PASS: robot models and table/box scenes match the recorded alignment snapshot.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
