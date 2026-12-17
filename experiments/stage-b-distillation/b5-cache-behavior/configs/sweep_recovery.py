"""Durable stage identity and request journals. The controller holds an exclusive lock."""
import hashlib
import json
from pathlib import Path
import time

from measure.durable import atomic_binary, recover_jsonl, sync_dir, sync_file
from measure.manifest import write_manifest
from measure.resctrl import CounterUnavailable


def write(path,record):
    with atomic_binary(path) as f:
        f.write((json.dumps(record,indent=2)+'\n').encode())


def stage_manifest(out,files,extra):
    """Reuse an interrupted stage only with the original inputs and settings."""
    manifest=out/'manifest.json'
    if not manifest.exists():
        out.mkdir(exist_ok=True)
        sync_dir(out.parent)
        return write_manifest(out,run_id=out.name,files=files,extra=extra)
    old=json.loads(manifest.read_text())
    for key,value in extra.items():
        if key not in ('start','swap_start') and old['extra'].get(key)!=json.loads(json.dumps(value)):
            raise ValueError(f'{out}: changed {key}')
    for path,entry in zip(files,old['files'],strict=True):
        with Path(path).open('rb') as f:
            if str(path)!=entry['path'] or hashlib.file_digest(f,'sha256').hexdigest()!=entry['sha256']:
                raise ValueError(f'{out}: changed input {path}')
    return old


def record_arm(out,name,inputs,run):
    """Replace a worker after a missing boundary sample, outside timed work."""
    path=out/(name+'.jsonl')
    last_failure=None
    retries=0
    while True:
        try:
            return _record_once(path,inputs,run)
        except CounterUnavailable as error:
            # The failed worker has exited. Only synced rows count as progress.
            committed=path.stat().st_size
            if committed!=last_failure:
                last_failure=committed
                retries=0
            if retries>=3:
                raise
            retries+=1
            print(f'{path}: {error}, retry {retries}/3 at byte {committed}',flush=True)


def _record_once(path,inputs,run):
    """Journal each measured request. After restart prime with the preceding input."""
    out,name=path.parent,path.stem
    rows=recover_jsonl(path)
    expected=[('first',inputs[0]['id'])]+[('warm',item['id']) for item in inputs]
    if [(r['state'],r['id']) for r in rows]!=expected[:len(rows)]:
        raise ValueError(f'{path}: unexpected request order')
    if len(rows)==len(expected):
        return rows

    # Each fresh process runs first + warm rows. Recreate the last routing state
    # without counting the recovery warmup as another measured observation.
    start=max(0,len(rows)-2)
    skip=len(rows)-start
    resumed=bool(rows)
    with path.open('a') as stream:
        sync_dir(out)
        def commit(row):
            print(json.dumps(row,allow_nan=False),file=stream)
            sync_file(stream)

        def emit(row):
            nonlocal skip,resumed
            if skip:
                skip-=1
                return
            if (row['state'],row['id'])!=expected[len(rows)]:
                raise ValueError(f'{path}: unexpected request')
            if resumed:
                row['after_restart']=True
                resumed=False
            rows.append(row)
            if len(rows)<len(expected):
                commit(row)
        run(inputs[start:],emit,out/f'{name}-{time.time_ns()}.log')
        if len(rows)!=len(expected):
            raise ValueError(f'{path}: incomplete measurements')
        # A full journal also certifies the worker exited and host checks passed.
        commit(rows[-1])
    return rows
