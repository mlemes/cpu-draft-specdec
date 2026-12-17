import sys
import unittest
from pathlib import Path

import pytest

pytest.importorskip('gguf')
CONFIGS = Path(__file__).resolve().parents[1]/'experiments/stage-b-distillation/b5-cache-behavior/configs'
sys.path.insert(0,str(CONFIGS))
from label_sweep import subset, quotas, TASKS
from progressive_run import schedule, profiles, matched, bank_config
from sweep_routes import fit_router


class StagedRun(unittest.TestCase):
    def test_balanced_nested_labels(self):
        records=[dict(id=f'{i}-{d}',domain=d,prompt=d,prefix=[5],tokens=list(range(7)))
                 for i in range(5) for d in TASKS]
        small,large=[subset(records,b) for b in (123,241)]
        target={r['id']:r['tokens'] for r in large}
        for r in small:
            self.assertEqual(r['tokens'],target[r['id']][:len(r['tokens'])])
        for rows,b in [(small,123),(large,241)]:
            self.assertEqual(sum(len(r['tokens']) for r in rows),b)
            self.assertEqual({d:sum(len(r['tokens']) for r in rows if r['domain']==d)
                              for d in TASKS},quotas(b))
        self.assertTrue(all(len(r['tokens'])==7 for r in records))
        with self.assertRaises(ValueError):
            subset(records,1000)

    def test_stage_membership(self):
        self.assertEqual(len(schedule()),9)
        for winner in schedule():
            bank=profiles(winner)
            self.assertEqual(len(bank),12)
            for c in bank:
                self.assertEqual(c[:3],winner[:3])
                self.assertEqual(c[4],matched(c)[4])
                self.assertIn(matched(c),bank)

    def test_neural_and_oracle_reuse_one_bank(self):
        for c in profiles(schedule()[0]):
            if c[3] > 1:
                oracle=(*c[:-1],'domain')
                self.assertEqual(bank_config((*c[:-1],'neural')),bank_config(oracle))
                self.assertNotEqual(bank_config(c),bank_config(oracle))

    def test_domain_routers(self):
        rows=[dict(id=f'{d}-{i}',domain=d,prompt=f'{d} {i} {i}') for d in TASKS for i in range(5)]
        for k in (6,12,24):
            ids,choose=fit_router(rows,k,'domain')
            self.assertEqual(set(ids.values()),set(range(k)))
            self.assertEqual(ids,{r['id']:choose(r) for r in rows})
