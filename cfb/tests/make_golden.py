"""Rewrite the stored expected output. Run this ONLY when a model change is intended.

    cd cfb && python3 tests/make_golden.py

A changed golden file in a pull request means the projections changed. The pull
request should say why, with the evidence for the change.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import conftest  # noqa: F401,E402  sets paths and working folder

from run_fixture import run  # noqa: E402

d, meta = run()
d.to_csv(os.path.join(HERE, 'golden', 'project_v2.csv'), index=False, float_format='%.10g')
with open(os.path.join(HERE, 'golden', 'project_v2_meta.json'), 'w') as f:
    json.dump(meta, f, indent=1, sort_keys=True)
print('wrote golden output for %d players' % len(d))
