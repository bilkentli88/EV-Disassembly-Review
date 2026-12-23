"""Refresh current file inventory after intentional, reviewed packaging changes."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]
TARGET=ROOT/'provenance/file_manifest.json'
excluded={'.git','__pycache__','.ipynb_checkpoints','.venv','generated_figures','local_runs','raw_exports'}
records=[]
for p in sorted(ROOT.rglob('*')):
    rel=p.relative_to(ROOT)
    if not p.is_file() or p==TARGET or excluded.intersection(rel.parts) or p.suffix in {'.pyc','.pyo'}: continue
    records.append({'path':rel.as_posix(),'size_bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
TARGET.write_text(json.dumps(records,indent=2)+'\n')
print(f'Current manifest: {len(records)} files')
