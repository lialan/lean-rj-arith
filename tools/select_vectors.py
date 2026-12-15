# SPDX-License-Identifier: MIT
"""Select one replay shard from JSONL and count its records independently of rjtest."""
import collections
import json
import sys

def unique_fields(pairs):
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError('duplicate JSON key')
    return record


selection, replay, k, n, counts = sys.argv[1:]
k, n = int(k), int(n)
with open(selection) as f:
    selected = json.load(f)
seen = collections.defaultdict(list)
for line_no, line in enumerate(sys.stdin.buffer, 1):
    if line_no % n != k:
        continue
    try:
        record = json.loads(line, object_pairs_hook=unique_fields)
        entry = record['entry']
        if not isinstance(entry, str):
            raise ValueError('invalid entry')
        if entry not in selected:
            continue
        if replay == 'gap' and (record['out']['rc'] != 0 or
                                (int(record['flags'], 16) >> 16 & 7) not in selected[entry]):
            continue
    except (KeyError, TypeError, ValueError) as exc:
        sys.exit(f'line {line_no}: invalid vector: {exc}')
    seen[entry].append(line_no)
    sys.stdout.buffer.write(line)
with open(counts, 'w') as f:
    json.dump(seen, f)
