"""Create a local Colab upload ZIP of the provisional candidate, no training."""
import json
import sys
from pathlib import Path
import zipfile
from stage_v4_dataset import BASE,file_sha256,dump

if __name__=='__main__':
 root=BASE/'candidate';destination=BASE/'v4-candidate-20261213.zip'
 previous=None
 if destination.exists():
  assert '--refresh' in sys.argv,'Pass --refresh to rebuild this generated archive.'
  previous=json.loads((BASE/'bundle-manifest.json').read_text())
  assert file_sha256(destination)==previous['sha256']
 assert json.loads((root/'release-checklist.json').read_text())['status']=='not_ready'
 files=sorted(p for p in root.rglob('*') if p.is_file())
 assert all(not p.is_symlink() and p.resolve().is_relative_to(root.resolve()) for p in files)
 partial=destination.with_suffix('.zip.partial')
 assert not partial.exists()
 with zipfile.ZipFile(partial,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
  for p in files:
   name=p.relative_to(root).as_posix()
   z.write(p,name,compress_type=zipfile.ZIP_STORED if p.suffix.lower() in ('.jpg','.png') else zipfile.ZIP_DEFLATED)
 with zipfile.ZipFile(partial) as z:
  assert z.testzip() is None
 assert partial.resolve().is_relative_to(BASE.resolve()) and destination.resolve().is_relative_to(BASE.resolve())
 partial.replace(destination)
 dump(BASE/'bundle-manifest.json',{'file':destination.name,'bytes':destination.stat().st_size,
    'sha256':file_sha256(destination),'archive_files':len(files),'images':999,
    'status':'provisional_not_ready_for_training','crc_passed':True,'training_performed':False})
 print((BASE/'bundle-manifest.json').read_text())
