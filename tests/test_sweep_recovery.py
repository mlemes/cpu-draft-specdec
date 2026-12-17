"""Power-loss fixtures use only temporary local files and small CPU tensors."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

CONFIGS = Path(__file__).resolve().parents[1]/'experiments/stage-b-distillation/b5-cache-behavior/configs'
sys.path.insert(0,str(CONFIGS))
from sweep_recovery import record_arm, stage_manifest, write


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_resumes_after_each_request_and_skips_finished_arm(self):
        inputs = [dict(id=str(i)) for i in range(4)]
        for cut in range(5):
            name = str(cut)
            def interrupt(items, emit, log):
                for i, item in enumerate([items[0],*items]):
                    if i == cut:
                        raise InterruptedError
                    emit(dict(item, state='first' if i==0 else 'warm', original=True))
            with self.assertRaises(InterruptedError):
                record_arm(self.folder,name,inputs,interrupt)
            def finish(items, emit, log):
                for i,item in enumerate([items[0],*items]):
                    emit(dict(item,state='first' if i==0 else 'warm',original=False))
            rows = record_arm(self.folder,name,inputs,finish)
            self.assertEqual([r['id'] for r in rows],['0','0','1','2','3'])
            self.assertEqual(sum(r['original'] for r in rows),cut)
            self.assertEqual(rows,record_arm(self.folder,name,inputs,self.fail))
            with self.assertRaises(ValueError):
                record_arm(self.folder,name,inputs[::-1],self.fail)

    def test_changed_stage_is_rejected(self):
        root=self.folder/'stage'
        data=self.folder/'data'
        data.write_bytes(b'x')
        result=stage_manifest(root,[data],dict(config=(1,2),seed=4))
        self.assertEqual(result['run_id'],stage_manifest(root,[data],dict(config=(1,2),seed=4))['run_id'])
        with self.assertRaises(ValueError):
            stage_manifest(root,[data],dict(config=(1,3),seed=4))
        data.write_bytes(b'y')
        with self.assertRaises(ValueError):
            stage_manifest(root,[data],dict(config=(1,2),seed=4))

    def test_adam_resume_matches_uninterrupted_across_epochs(self):
        import torch
        from fit_sweep import optimize, restore_progress

        def run(out,cut=None):
            out.mkdir(exist_ok=True)
            write(out/'manifest.json',dict(id=out.name))
            torch.manual_seed(777)
            param=torch.nn.Parameter(torch.tensor(0.2))
            opt=torch.optim.AdamW([param],lr=0.05)
            batches=[]
            def step(ids):
                if len(batches)==cut:
                    raise InterruptedError
                batches.append(ids)
                opt.zero_grad()
                loss=(param*torch.rand(())-sum(ids))**2
                loss.backward()
                opt.step()
                return loss.item()
            with (out/'metrics.jsonl').open('a') as log:
                state=restore_progress(out,log)
                optimize(out,log,state,0,list(range(5)),[param],opt,3,2,step,dict,interval=0)
            return param.item(),batches,(out/'metrics.jsonl').read_bytes()

        expected,order,metrics=run(self.folder/'baseline')
        for cut in (1,3,5,8):
            out=self.folder/str(cut)
            with self.assertRaises(InterruptedError):
                run(out,cut)
            with (out/'metrics.jsonl').open('ab') as log:
                log.write(b'incomplete')
            value,batches,log=run(out)
            self.assertEqual(order[cut:],batches)
            self.assertEqual(expected,value)
            self.assertEqual(metrics,log)

    def test_bank_keeps_only_committed_experts(self):
        from fit_sweep import save_progress,restore_progress,truncate_tail
        out=self.folder
        write(out/'manifest.json',dict(id='original'))
        with (out/'metrics.jsonl').open('a') as log, (out/'bank.bin').open('ab') as bank:
            bank.write(b'ABC')
            bank.flush()
            save_progress(out,log,1)
            bank.write(b'DE')
            block=restore_progress(out,log)['block']
            truncate_tail(bank,block*3)
            self.assertEqual((out/'bank.bin').read_bytes(),b'ABC')
            with self.assertRaises(ValueError):
                truncate_tail(bank,6)
            write(out/'manifest.json',dict(id='different'))
            with self.assertRaises(ValueError):
                restore_progress(out,log)

    def test_failed_worker_exit_does_not_mark_arm_complete(self):
        def fail(items,emit,log):
            emit(dict(state='first',id='a'))
            emit(dict(state='warm',id='a'))
            raise RuntimeError
        with self.assertRaises(RuntimeError):
            record_arm(self.folder,'failed',[dict(id='a')],fail)
        self.assertEqual((self.folder/'failed.jsonl').read_text().count('\n'),1)

    def test_transient_counter_failure_replays_only_uncommitted_measurements(self):
        from measure.draft_cache import sample
        from measure.resctrl import Resctrl
        rc=Resctrl(self.folder)
        counters=self.folder/'draftbench/mon_data/mon_L3_00'
        counters.mkdir(parents=True)
        inputs=[dict(id=x) for x in 'abcd']
        for counter in ('mbm_total_bytes','llc_occupancy'):
            for cut in (0,1,3,4):
                calls=[]
                def run(items,emit,log):
                    calls.append(([x['id'] for x in items],log))
                    for i,item in enumerate([items[0],*items]):
                        for f in ('mbm_total_bytes','llc_occupancy'):
                            fail=len(calls)==1 and i==cut and f==counter
                            (counters/f).write_text('Unavailable\n' if fail else '42\n')
                        emit(dict(item,state='first' if i==0 else 'warm',
                                  attempt=len(calls),counters=sample(rc)))
                name=counter+str(cut)
                rows=record_arm(self.folder,name,inputs,run)
                self.assertEqual(len(calls),2)
                self.assertNotEqual(calls[0][1],calls[1][1])
                self.assertEqual(calls[1][0],list('abcd'[max(0,cut-2):]))
                self.assertEqual([x['id'] for x in rows],list('aabcd'))
                self.assertEqual([x['attempt'] for x in rows],[1]*cut+[2]*(5-cut))
                self.assertTrue(all(tuple(x['counters'])==(42,42) for x in rows))
                self.assertEqual(len(record_arm(self.folder,name,inputs,self.fail)),5)

    def test_persistent_counter_failure_stops_and_other_errors_propagate(self):
        from measure.resctrl import Resctrl
        rc=Resctrl(self.folder)
        path=self.folder/'draftbench/mon_data/mon_L3_00/mbm_total_bytes'
        path.parent.mkdir(parents=True)
        for value,expected in [('Unavailable',4),('Error',1),('Unavailable extra',1)]:
            path.write_text(value)
            calls=[]
            def run(items,emit,log):
                calls.append(log)
                rc.read_mbm_total('draftbench')
            with self.assertRaises(ValueError):
                record_arm(self.folder,'broken',[dict(id='a')],run)
            self.assertEqual(len(calls),expected)
            self.assertEqual((self.folder/'broken.jsonl').read_bytes(),b'')

    def test_retry_limit_resets_only_when_more_measurements_are_saved(self):
        from measure.resctrl import CounterUnavailable
        calls=[]
        def run(items,emit,log):
            calls.append(log)
            for i,item in enumerate([items[0],*items]):
                if i==3 and len(calls)<=4:
                    raise CounterUnavailable('mbm_total_bytes: Unavailable')
                emit(dict(item,state='first' if i==0 else 'warm'))
        rows=record_arm(self.folder,'progress',[dict(id=x) for x in 'abcdef'],run)
        self.assertEqual([r['id'] for r in rows],list('aabcdef'))
        self.assertEqual(len(calls),5)
