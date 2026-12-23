"""Verify saved S5-S6 materials without raw data, PyTorch or result mutation."""
from pathlib import Path
import ast
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUPPORT = ROOT / 'additional_analyses'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    provenance = json.loads((ROOT / 'provenance/integration_sources.json').read_text())
    source = provenance['additional_analysis_archive']
    archive = ROOT / source['repository_path']
    assert sha(archive) == source['sha256']
    with zipfile.ZipFile(archive) as package:
        assert package.testzip() is None
        for path in (SUPPORT / 'resolution_audit').rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts:
                name = 'resolution_audit/' + path.relative_to(SUPPORT / 'resolution_audit').as_posix()
                assert package.read(name) == path.read_bytes(), name

    pilot = SUPPORT / 'action_group_pilot'
    manifest = json.loads((pilot / 'MANIFEST.json').read_text())
    for record in manifest:
        path = pilot / record['path']
        assert path.stat().st_size == record['bytes'], path
        assert sha(path) == record['sha256'], path
    for path in SUPPORT.rglob('*.py'):
        ast.parse(path.read_text(), filename=str(path))
    notebook = json.loads((pilot / 'GraphEV_Action_Group_Pilot.ipynb').read_text())
    code_cells = 0
    for index, cell in enumerate(notebook['cells']):
        if cell['cell_type'] == 'code':
            source_text = cell['source']
            if isinstance(source_text, list):
                source_text = ''.join(source_text)
            ast.parse(source_text, filename=f'pilot notebook cell {index}')
            code_cells += 1

    audit = SUPPORT / 'resolution_audit/results'
    states = pd.read_csv(audit / 'ambiguity_states.csv')
    products = pd.read_csv(audit / 'ambiguity_products.csv')
    assert len(states) == 2271 and len(products) == 10
    assert not states.duplicated(['battery_id', 'position']).any()
    for label in ['recorded_action', 'initial_scalar', 'state_scalar']:
        count = states[label + '_multiplicity'].to_numpy()
        assert np.isfinite(count).all() and np.equal(count, np.floor(count)).all()
        assert ((count >= 1) & (count <= states.candidate_size)).all()
        np.testing.assert_allclose(states[label + '_bound'], 1 / count, rtol=0, atol=1e-12)
    computed = states.groupby(['battery_id', 'battery']).agg(
        states=('position', 'size'),
        recorded_action_bound=('recorded_action_bound', 'mean'),
        initial_scalar_bound=('initial_scalar_bound', 'mean'),
        state_scalar_bound=('state_scalar_bound', 'mean'),
        recorded_action_ambiguous_fraction=('recorded_action_multiplicity', lambda x: (x > 1).mean()),
        state_scalar_ambiguous_fraction=('state_scalar_multiplicity', lambda x: (x > 1).mean()),
    ).sort_index()
    expected = products.set_index(['battery_id', 'battery']).sort_index()
    assert computed.index.equals(expected.index)
    np.testing.assert_allclose(computed.to_numpy(), expected[computed.columns].to_numpy(), rtol=0, atol=1e-12)
    for name in ['ambiguity_states.csv', 'ambiguity_products.csv']:
        pd.testing.assert_frame_equal(pd.read_csv(audit / name),
                                      pd.read_csv(pilot / 'diagnostics' / name),
                                      check_exact=False, rtol=0, atol=1e-12)

    # The supplied verifier writes verification.json. Use a temporary copy of
    # results so its fresh report cannot overwrite the original checkpoint audit.
    with tempfile.TemporaryDirectory(prefix='graphev-s6-verify-') as directory:
        target = Path(directory) / 'results'
        shutil.copytree(pilot / 'results', target)
        subprocess.run([sys.executable, str(pilot / 'verify_pilot.py'),
                        '--results', str(target)], check=True, capture_output=True, text=True)
        pilot_report = json.loads((target / 'verification.json').read_text())
    assert pilot_report['status'] == 'PASS'
    assert pilot_report['fresh_checkpoints'] == 72
    assert pilot_report['evaluation_records'] == 180
    assert pilot_report['unique_score_exports'] == 90
    print(json.dumps({
        'status': 'PASS',
        'distributed_additional_archive_sha256': source['sha256'],
        's5': {'states': len(states), 'products': len(products),
               'equal_product_bounds': products[[
                   'initial_scalar_bound', 'state_scalar_bound', 'recorded_action_bound'
               ]].mean().to_dict()},
        's6_manifest_files': len(manifest),
        's6_notebook_code_cells_syntax_checked': code_cells,
        's6': pilot_report,
        'scope': 'Saved-table and score reconstruction, checkpoint hashes and syntax only; '
                 'no fresh raw-data reconstruction, checkpoint inference or training; '
                 'saved numerical arrays and checkpoints unchanged.'
    }, indent=2))


if __name__ == '__main__':
    main()
