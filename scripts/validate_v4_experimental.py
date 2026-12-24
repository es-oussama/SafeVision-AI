"""Experimental eligibility gate, separate from the unchanged strict human gate."""
import argparse
import json
from pathlib import Path
from v4_experiment_support import audit

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--manifest-sha256')
    a=p.parse_args()
    try:print(json.dumps(audit(a.data_root,a.manifest_sha256),ensure_ascii=False,indent=2))
    except (ValueError,KeyError,OSError) as error:
        print(json.dumps({'mode':'experimental_provisional','experimental_data_usable':False,
            'strict_training_ready':False,'error':str(error)},ensure_ascii=False,indent=2));raise SystemExit(2)
