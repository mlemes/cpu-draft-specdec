"""Generate independent hard-label and evaluation traces with the frozen GPU target."""
import json
from pathlib import Path
import subprocess as sp
import sys
from urllib.request import Request, urlopen

from data.fresh12 import WINDOW, validate_splits
from measure.emc2_run import TARGET, GREEDY, PORT, driver, machine, model_layout, observation
from measure.manifest import write_manifest
from run_depth import LLAMA, GROUP_NAME, Resctrl, check_host, sample, swap


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


def host(rc):
    try:
        counters = sample(rc)
    except ValueError as error:
        if 'Unavailable' not in str(error):
            raise
        counters = None
    return dict(mbm_llc=counters, swap=swap())


def metadata(rc):
    return dict(status='development', start=machine(), affinity='0-5', threads=6,
                schemata=(rc.root/GROUP_NAME/'schemata').read_text(), context=2048, gamma=None,
                llama_commit=sp.check_output(['git','-C',LLAMA,'rev-parse','HEAD'], text=True).strip(),
                build=[x for x in (LLAMA/'build/CMakeCache.txt').read_text().splitlines()
                       if x.startswith(('GGML_CUDA:', 'GGML_NATIVE:', 'CMAKE_CUDA_ARCHITECTURES:', 'CMAKE_BUILD_TYPE:'))])


def generate(folder, previous=None):
    rc = Resctrl()
    check_host(rc)
    paths = [folder/(name+'.jsonl') for name in ('train','evaluation')]
    train, evaluation = map(read, paths)
    validate_splits(train, evaluation, **WINDOW)
    out = folder/'labels'
    out.mkdir()
    server = driver.build_server_cmd(llama_server=str(driver.DEFAULT_LLAMA_SERVER), target=TARGET,
        draft=None, port=PORT, draft_threads=6, item=driver.parse_plan('none:0:all')[0]) + ['-t','6','-tb','6']
    cmd = [sys.executable,'-m','measure.exec_in_group',rc.root/GROUP_NAME/'tasks',
           '--','taskset','-c','0-5',*server]
    settings = dict(GREEDY, seed=1234)
    info = write_manifest(out,run_id=folder.name+'-labels',
        files=[TARGET,driver.DEFAULT_LLAMA_SERVER,*paths,Path(__file__),Path('src/data/fresh12.py')],
        extra=dict(**metadata(rc), sampler=settings, server=server, Q4_K_M=model_layout(TARGET)))
    if info['files'][0]['sha256'] != 'd98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785':
        raise ValueError('unexpected target')
    if previous:
        manifest = json.loads((previous/'manifest.json').read_text())
        if (info['files'][:2] != manifest['files'][:2] or
                any(info['extra'][k] != manifest['extra'][k] for k in ('sampler','server','llama_commit'))):
            raise ValueError("cannot reuse incompatible traces")
    with (out/'metrics.jsonl').open('x',buffering=1) as log:
        for split, rows in [('train',train),('evaluation',evaluation)]:
            check_host(rc)
            cached = {r['id']: r for r in read(previous/(split+'.jsonl'))} if previous else {}
            if not driver._port_free(PORT):
                raise RuntimeError('port busy')
            with (out/(split+'.log')).open('xb') as err, (out/(split+'.jsonl')).open('x',buffering=1) as f:
                proc = sp.Popen(cmd,stdout=err,stderr=err,start_new_session=True)
                try:
                    error = driver._wait_for_health(proc, PORT, lambda:False)
                    if error:
                        raise RuntimeError(error)
                    for row in rows:
                        old = cached.get(row['id'])
                        if old and all(old[key]==v for key,v in row.items()):
                            row.update(old)
                            print(json.dumps(dict(id=row['id'],reuse=str(previous))),file=log)
                            print(json.dumps(row,ensure_ascii=False),file=f)
                            continue
                        prompt = row['prompt']
                        request = dict(content=prompt,add_special=True,parse_special=True)
                        with urlopen(Request(f'http://127.0.0.1:{PORT}/tokenize',
                                             data=json.dumps(request).encode(),
                                             headers={'Content-Type':'application/json'}),timeout=30) as reply:
                            prefix = json.load(reply)['tokens']
                        before = host(rc)
                        res = observation(driver._post_completion(PORT,dict(settings,prompt=prompt)), 'none:0')
                        after = host(rc)
                        if len(prefix) != res['prompt_n'] or len(res['tokens']) < 2:
                            raise ValueError((row['id'],len(prefix),res['prompt_n'],len(res['tokens'])))
                        print(json.dumps(dict(id=row['id'],before=before,after=after,
                                              prefill_ms=res['prompt_ms'],decode_ms=res['predicted_ms'])),file=log)
                        row.update(prefix=prefix,**res)
                        if split == 'train':
                            row['text'] = prompt + res['content']
                        print(json.dumps(row,ensure_ascii=False),file=f)
                finally:
                    driver._stop_server(proc)
            validate_splits(train,evaluation,**WINDOW)


if __name__ == '__main__':
    generate(*map(Path,sys.argv[1:]))
