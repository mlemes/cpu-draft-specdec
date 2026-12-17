"""Small follow-up fixtures. No hardware, external data or generated code execution."""
import json
from pathlib import Path
import sys

import pytest

pytest.importorskip('gguf')
CONFIGS = Path(__file__).resolve().parents[1]/'experiments/stage-b-distillation/b5-cache-behavior/configs'
sys.path.insert(0,str(CONFIGS))
from followup_data import format_prompt
from followup_fit import balance
from followup_run import answers, report
from train.prompt_router import PromptRouter


def test_training_capacity_keeps_examples_whole_and_deterministic():
    router = PromptRouter({'a':1, 'b':1}, [{'a':1}, {'b':1}])
    rows = [dict(id=str(i),prompt='a',tokens=[1,2]) for i in range(8)]
    labels,loads = balance(rows,router)
    assert loads == [8,8]
    assert balance(rows[::-1],router) == (labels,loads)
    assert router.predict(['a','b']) == [0,1]


def test_fixture_not_requested_and_no_train_answer_in_inputs():
    row = dict(material='event here',domain='python')
    prompts = [format_prompt(row,i) for i in range(6)]
    assert len(set(prompts)) == 6
    assert all(p.count('event here')==1 and 'def parse_record(line)' in p for p in prompts)
    old = [dict(content='old',text='teacher copied this sentence')]
    records = [dict(id='a',text='OLD!'),dict(id='b',text='Copied this'),dict(id='c',text='new')]
    assert answers(records,old) == ['a','b']


def test_unordered_arms_and_one_changed_repeat(tmp_path):
    boundary = dict(mbm_llc=None,swap={})
    arms = ['balanced','shuffled','shared','target','original']
    data = {a:[dict(id='item',repeat=i,route=0,domain='qa',completion='unscored',
                    tokens=[1,2],ended=True,before=boundary,after=boundary,
                    client_ms=4 if a=='target' else 2,prefill_ms=1,decode_ms=1,
                    proposed=0,accepted=0) for i in range(5)] for a in arms}
    data['shared'][4]['tokens'] = [1]
    data['original'][3]['after_restart'] = True
    report(tmp_path,data)
    result = json.loads((tmp_path/'summary.json').read_text())
    assert result['balanced']['greedy_gate']
    assert result['balanced']['target_over_arm_ci'][0] == 2
    assert result['shared']['exact_requests'] == 4
    assert not result['shared']['greedy_gate']
    assert result['shared']['matched_only_ratio'] is None
    assert result['target']['clean_requests'] == 4
    assert result['shared']['unavailable_boundaries'] == 10
    data['shared'][0]['id'] = 'wrong'
    with pytest.raises(ValueError,match='unpaired'):
        report(tmp_path,data)
