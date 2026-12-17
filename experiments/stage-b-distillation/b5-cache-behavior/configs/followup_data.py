"""Out-of-template development prompts. Never replace the original split."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys

from data.fresh12 import TASKS, WINDOW, qwen_chat, validate_splits
from data.fresh_guard import _normalize, _shingles
from data.progressive import pool
from followup_live import OLD, read
from measure.durable import atomic_binary

# Three tasks per workload, with reversed input order on the second split.
TASK = {
    'chat': (
        'Explain this to a primary school class. Include when and where it happened.',
        'Tell a child what happened, then explain two weather words from the report.',
        'Give parents a short account of the event and one question a child might ask.'),
    'instruction': (
        'Write a school newsletter headline, three facts and a discussion question.',
        'Prepare a classroom newsletter item. Give the date and state, then two short questions with answers.',
        'Give a headline, a one-sentence account and three bullet points for a school notice.'),
    'summary': (
        'Condense the event into a two-sentence news brief with a dateline.',
        'In one paragraph, describe the reported conditions and consequences.',
        'Produce a short radio bulletin that covers the location, date and reported impact.'),
    'qa': (
        'Where and when did this happen? Quote evidence for your answer.',
        'Which conditions were observed, and in which state? Cite a phrase.',
        'What does the record say happened on this date? Support the answer with a quotation.'),
    'translation': (
        'Render the entire report in Brazilian Portuguese, retaining all measurements.',
        'Translate the dated item for readers in Brazil. Preserve names and numbers.',
        'Give a faithful Portuguese translation for a Brazilian newspaper without added commentary.'),
    'json': (
        'Extract the event as one JSON object.',
        'Convert this bulletin to JSON without any prose.',
        'Normalize the observation for a JSON API. Emit only the object.'),
    'math': (
        'Count complete 250 m segments down to this depth and report leftover metres.',
        'Convert the depth to metres and divide by 250. Give the whole quotient and remainder.',
        'A probe logs a reading every 250 metres below ground. How many readings and how much depth left over?'),
    'python': (
        'Return Python code to parse the pipe-delimited event into a dictionary.',
        'Write a Python dictionary parser for any line in this format.',
        'Provide only Python that extracts fields from a new record of this form.'),
    'finance_en': (
        'Compute the long minus short Treasury spread in basis points and interpret the sign.',
        'For the reported date, show both yields and calculate the longer maturity premium in basis points.',
        'How far above or below the short rate was the long yield? Show the arithmetic in basis points.'),
    'finance_pt': (
        'Calcule a variação percentual da venda entre a abertura e o fechamento e mostre as contas.',
        'Compare as cotações de abertura e fechamento e determine a mudança percentual na venda.',
        'Quanto variou a taxa de venda em porcentagem durante o dia? Identifique a moeda e as duas taxas.'),
    'law_en': (
        'Summarize the rule, its scope and publication date. Include the document number.',
        'Prepare a neutral regulatory digest with the identifier and the change described.',
        'Identify the rule and explain whom it affects. Note anything the abstract leaves unclear.'),
    'law_pt': (
        'Identifique o projeto e a data e descreva a proposta sem presumir aprovação.',
        'Resuma o objetivo do projeto de lei e cite seu número e ano. Distinga proposta de lei vigente.',
        'Explique ao leitor o que mudaria se a proposta fosse aprovada. Cite o projeto.'),
}


def format_prompt(row, index):
    domain, body = row['domain'], row['material']
    request = TASK[domain][index%3]
    if domain in ('json', 'python'):
        request += ' Use fields id, time_utc, location, magnitude, depth_km in source order, with the last two numeric.'
    if domain=='python':
        request += ' Begin with def parse_record(line). Do not copy the sample or include a test fixture.'
    pt = domain.endswith('_pt')
    system = 'Use só os dados fornecidos. Responda em português.' if pt else 'Base the answer on this source alone.'
    if domain=='chat':
        return (qwen_chat(system, 'Keep this storm report for a follow-up.\n'+body) +
                'Ready.<|im_end|>\n<|im_start|>user\n'+request+
                '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
    return qwen_chat(system, '\n\n'.join([body,request] if index>=3 else [request,body]))


def build(root):
    train = read(OLD/'labels/train/rows.jsonl')
    pilot = OLD.parent/'fresh12-20261216'
    prior = read(OLD/'validation.jsonl') + read(OLD/'test.jsonl')
    prior += read(pilot/'train.jsonl') + read(pilot/'evaluation.jsonl')
    candidates = pool(root/'raw', 2026, prior+train)
    index = defaultdict(list)
    def novel(row):
        grams = _shingles(_normalize(row['material']).split())
        common = Counter(j for g in grams for j in index[g])
        if any(17*n >= 7*(len(grams)+sizes[j]) for j,n in common.items()):
            return False
        insert(grams)
        return True

    sizes = []
    def insert(grams):
        for gram in grams:
            index[gram].append(len(sizes))
        sizes.append(len(grams))

    for row in train+prior:
        insert(_shingles(_normalize(row['material']).split()))
    dates = {(r['domain'], r['published']) for r in prior}
    chosen = {}
    for domain in TASKS:
        random.Random('followup-1234-'+domain).shuffle(candidates[domain])
        rows = chosen[domain] = []
        for r in candidates[domain]:
            date = (domain, r['published'])
            if domain.startswith('finance') and date in dates:
                continue
            if not novel(r):
                continue
            dates.add(date)
            i = len(rows)
            template = i%3 + 3*(i//30)
            key = hashlib.sha256(r['group'].encode()).hexdigest()[:16]
            rows.append(dict(r, id=f'followup-{domain}-{key}', template=template,
                             prompt=format_prompt(r,template)))
            if len(rows)==60:
                break
        if len(rows)!=60:
            raise ValueError((domain,len(rows)))
    held = [chosen[d][i] for i in range(60) for d in TASKS]
    validate_splits(train, held, **WINDOW)
    for split, rows in [('validation', held[:360]), ('test', held[360:])]:
        path = root/(split+'.jsonl')
        payload = ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows).encode()
        if path.exists() and path.read_bytes()!=payload:
            raise ValueError('changed '+split)
        if not path.exists():
            with atomic_binary(path) as f:
                f.write(payload)
        print(split, len(rows), hashlib.sha256(payload).hexdigest(), flush=True)


if __name__=='__main__':
    build(Path(sys.argv[1]))
