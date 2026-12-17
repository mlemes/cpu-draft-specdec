"""Match new expert-count arms to already acquired target request order."""
import random

COUNTS = (12, 18, 24)


def paired_order(rows, reference, *, repeat, arms=COUNTS):
    """Require one first request followed by a permutation of all prompt IDs."""
    if type(repeat) is not int or repeat not in range(5):
        raise ValueError('invalid repeat')
    if not isinstance(rows, list) or not rows or not isinstance(reference, list):
        raise ValueError('expected prompts and a target journal')

    def key(row):
        if not isinstance(row, dict) or not isinstance(row.get('id'), str) or not row['id']:
            raise ValueError('invalid prompt ID')
        return row['id']

    prompts = {key(row): row for row in rows}
    if len(prompts) != len(rows) or len(reference) != len(rows)+1:
        raise ValueError('incomplete or duplicate prompts')
    ids = [key(r) for r in reference]
    if ids[0] != ids[1] or set(ids[1:]) != prompts.keys():
        raise ValueError('target prompt mismatch')
    for i, row in enumerate(reference):
        if 'repeat' in row or row.get('state') != ('warm' if i else 'first'):
            raise ValueError('invalid target journal')
    counts = list(arms)
    random.Random(1234+repeat).shuffle(counts)
    return [prompts[i] for i in ids[1:]], counts
