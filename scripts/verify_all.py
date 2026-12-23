"""Read-only integrated verification of the supplied saved results."""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import subprocess, sys, hashlib
ROOT=Path(__file__).resolve().parents[1]
EXT=ROOT/'supplementary/observability'
for path in ['scripts/verify_repository.py','scripts/verify_saved_statistics.py','scripts/verify_state_records.py','scripts/verify_additional_analyses.py','supplementary/observability/verify_extended.py','scripts/verify_s5_alignment.py']:
    print('\n=== '+path+' ===',flush=True)
    subprocess.run([sys.executable,str(ROOT/path)],cwd=ROOT,check=True)
count=0
with ZipFile(EXT/'ESM_2.zip') as z:
    for n in z.namelist():
        if n.endswith('.zip'):
            with ZipFile(BytesIO(z.read(n))) as sub:
                for f in sub.namelist():
                    if not f.endswith('/'):
                        assert (EXT/'experiments'/Path(n).stem/f).read_bytes()==sub.read(f), (n,f)
                        count+=1
        elif n.startswith(('figure_sources/','table_sources/')) and not n.endswith('/'):
            assert (EXT/n).read_bytes()==z.read(n), n
            count+=1
print(f'PASS: {count} extracted files match their archived copies byte for byte.')
print('ALL CHECKS PASSED. No fresh feature construction or training performed.')
