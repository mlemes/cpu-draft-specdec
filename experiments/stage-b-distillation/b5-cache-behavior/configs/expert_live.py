"""Direct speculative timing with model-specific GGUF and byte validation.

The original followup_live controller is hash-pinned to the parent run. Keep
its request boundaries and operation ordering for both extension profiles.
"""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

from fresh_teacher import TARGET, host
from run_depth import GROUP_NAME, check_host


def live(rc, binary, bank, cap, items, emit, log):
    check_host(rc)
    tasks = rc.root/GROUP_NAME/'tasks'
    cmd = [sys.executable, '-m', 'measure.exec_in_group', tasks, '--',
           'taskset', '-c', '0-5', binary, TARGET, bank.model['path'], bank.path]
    with log.open('x') as err, sp.Popen(cmd, stdin=sp.PIPE, stdout=sp.PIPE,
            stderr=err, text=True, env=dict(os.environ, DRAFT_LAYERS='6')) as proc:
        try:
            ready = json.loads(proc.stdout.readline())
            if ready['draft_bytes'] != bank.model['stored_tensor_bytes']:
                raise ValueError(ready)
            for state, item in [('first', items[0])] + [('warm', x) for x in items]:
                members = {p.name for p in Path(f'/proc/{proc.pid}/task').iterdir()}
                if set(tasks.read_text().split()) != members:
                    raise RuntimeError('worker escaped control group')
                before = host(rc)
                request = dict(prompt=item['prompt'], prompt_n=item.get('prompt_n', 0),
                               cap=cap, direct=True, text=True, diagnose_at=-1)
                start = time.perf_counter_ns()
                request['route'] = bank.route(item)
                routed = time.perf_counter_ns()
                print(json.dumps(request), file=proc.stdin, flush=True)
                line = proc.stdout.readline()
                stop = time.perf_counter_ns()
                result = json.loads(line)
                text = json.loads(proc.stdout.readline())
                after = host(rc)
                emit(dict(id=item['id'], domain=item['domain'], state=state,
                          route=request['route'], client_ms=(stop-start)/1e6,
                          router_ms=(routed-start)/1e6, before=before, after=after,
                          text=text, **result))
            proc.stdin.close()
            if proc.wait(timeout=30):
                raise RuntimeError(log)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    check_host(rc)
