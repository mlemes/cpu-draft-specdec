"""Rebuild the two development splits from the dated snapshots in raw/."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

from data.fresh_guard import validate_splits
from data.prepare_prompts import qwen_chat

WINDOW = dict(cutoff="2025-04-29", as_of="2026-12-16")
TASKS = {
    "chat": "Please record this space station update for our newsletter.",
    "instruction": "Write a headline under eight words and two bullet points for a school newsletter. Use only this report.",
    "summary": "Summarize the main development and its context in one concise sentence in plain English.",
    "qa": "What did NASA report on this date? Identify the people or spacecraft involved where stated and cite one supporting phrase.",
    "translation": "Translate this news brief into Brazilian Portuguese. Preserve names and figures.",
    "json": "Return just a JSON object with keys id, time_utc, location, magnitude, depth_km. Use numbers for the last two.",
    "math": "Start with the actual event ID and its depth in metres. A sensor samples every 250 metres to that depth. How many full intervals fit and how many metres remain? Show your arithmetic.",
    "python": "Write only Python code. Begin by assigning the exact record to the variable example. Implement parse_event(line) returning a typed dictionary and test it on example.",
    "finance_en": "Begin with the first date and both yields from the data. Show the numeric 10-year minus 2-year spread in basis points for each date. Skip introductions and definitions. Describe the change across the sample.",
    "finance_pt": "Comece pela primeira data e as duas taxas observadas, sem introdução. Calcule a variação percentual da PTAX de venda entre o primeiro e o último dia. Indique a maior taxa de compra e a data.",
    "law_en": "Draft a neutral case note identifying the docket, decision date, holding and its limits. Use only the Court's summary.",
    "law_pt": "Redija uma nota legislativa com número, data de apresentação, objeto e possíveis efeitos do projeto. Não presuma aprovação.",
}


def clean(s):
    return ' '.join(html.unescape(re.sub('<[^>]+>', '', s)).split())


def records(raw, year, n):
    suffix = '' if year == 2025 else '26'
    rows = []

    def add(domain, date, key, group, material, evidence, link=None):
        if not date.startswith(str(year)):
            raise ValueError(date)
        source = (raw / (key + '.url')).read_text().strip()
        system = "Use only the supplied information."
        if domain.endswith('_pt'):
            system = "Responda em português com base nas informações fornecidas."
        prompt = qwen_chat(system, TASKS[domain] + '\n\n' + material)
        if domain == 'chat':
            prompt += ("I have the update for " + date + ".<|im_end|>\n<|im_start|>user\n"
                       "Now explain the main news to a ten-year-old in two sentences.<|im_end|>\n"
                       "<|im_start|>assistant\n<think>\n\n</think>\n\n")
        rows.append(dict(id=f"{year}-{domain}-{len(rows):03}", domain=domain, group=group,
                         published=date, evidence=evidence, source=link or source, snapshot=key,
                         snapshot_url=source, sha256=hashlib.sha256((raw/key).read_bytes()).hexdigest(),
                         material=material, prompt=prompt))

    # Dated mission dispatches. Skip teasers and incomplete excerpts.
    reports = []
    for m in ('06','06p2','07','07p2','08','08p2','09','09p2','11','12','12p2') if year == 2025 else ('06','07','08','09','','11'):
        key = f'iss{year}{m}'
        pattern = r'class="blog-excerpt"><p>(.*?)</p>\s*</div><a aria-label="Read full post: .*?" href="(.*?)"'
        for body, url in re.findall(pattern, (raw/key).read_text()):
            date = '-'.join(url.split('/')[5:8])
            if re.search(r'\b(will|planned|upcoming|scheduled|targeting|expected)\b|Soyuz MS-28', clean(body), re.I):
                continue
            if date.startswith(str(year)) and len(clean(body)) >= 110 and clean(body).endswith('.'):
                reports.append((date, key, clean(body), url))
    for i, (date, key, body, url) in enumerate(reports[:5*n]):
        add(list(TASKS)[i % 5], date, key, url, date+' — '+body, 'NASA ISS dispatch for this day', url)

    key = 'usgs'+suffix
    events = json.loads((raw/key).read_text())['features']
    # Fixed round depths (especially 10 km) repeat the same arithmetic.
    sampled = events[::5][:3*n]
    depths = set()
    replacements = iter(events[1::5])
    for i, event in enumerate(sampled):
        if i % 3 == 1:
            while (event['geometry']['coordinates'][2] in depths or
                   float(event['geometry']['coordinates'][2]).is_integer()):
                event = next(replacements)
            depths.add(event['geometry']['coordinates'][2])
        p = event['properties']
        time = datetime.fromtimestamp(p['time']/1000, timezone.utc).isoformat()
        material = (f"{event['id']} | {time} | {p['place']} | magnitude {p['mag']} | "
                    f"depth {event['geometry']['coordinates'][2]} km")
        add(('json','math','python')[i % 3], time[:10], key, event['id'], material,
            'USGS earthquake origin time in UTC, earliest possible event evidence', p['url'])

    for key, domain in [('treasury'+suffix,'finance_en'), ('ptax'+suffix,'finance_pt')]:
        if domain == 'finance_en':
            items = [{e.tag.split('}')[-1]:e.text for e in node}
                     for node in ET.parse(raw/key).findall('.//{*}properties')]
            days = [(x['NEW_DATE'][:10], f"2Y {x['BC_2YEAR']}%, 10Y {x['BC_10YEAR']}%") for x in items]
        else:
            days = [(x['dataHoraCotacao'][:10], f"compra {x['cotacaoCompra']}, venda {x['cotacaoVenda']}")
                    for x in json.loads((raw/key).read_text())['value']]
        days = sorted((d,x) for d,x in days if f'{year}-06-01' <= d <= f'{year}-11-30')
        for i in range(n):
            block = days[5*i:5*i+4]
            add(domain, block[-1][0], key, key+block[0][0], '\n'.join(' '.join(x) for x in block),
                'Official daily observations ending on this date, starting '+block[0][0])

    key = 'sc'+str(year-2001)
    pattern = (r'>(\d+/\d+/\d+)</td>\s*<td[^>]*>([^<]+)</td>\s*'
               r"""<td><a href='([^']+)' target='_blank' title="([^"]+)">([^<]+)</a>""")
    opinions = re.findall(pattern, (raw/key).read_text())
    for dt, docket, url, holding, caption in opinions[:n]:
        date = datetime.strptime(dt, '%m/%d/%y').date().isoformat()
        add('law_en', date, key, 'SCOTUS '+docket,
            f'{date} | {docket} | {clean(caption)} | {clean(holding)}',
            'US Supreme Court dated disposition on slip opinion index', 'https://www.supremecourt.gov'+url)

    key = f'br{year}'
    bills = [x for x in json.loads((raw/key).read_text())['dados'] if 145 < len(x['ementa']) < 360]
    for x in bills[:n]:
        date = x['dataApresentacao'][:10]
        add('law_pt', date, key, x['uri'], f"{date} | PL {x['numero']}/{year} | {clean(x['ementa'])}",
            'Câmara dos Deputados dataApresentacao of this specific filing', x['uri'])
    if Counter(x['domain'] for x in rows) != dict.fromkeys(TASKS, n) or len({x['group'] for x in rows}) != len(rows):
        raise ValueError(Counter(x['domain'] for x in rows))
    return rows


def build(folder):
    train = records(folder/'raw', 2025, 10)
    evaluation = records(folder/'raw', 2026, 5)
    validate_splits(train, evaluation, **WINDOW)
    for name, rows in [('train',train), ('evaluation',evaluation)]:
        with (folder/(name+'.jsonl')).open('x') as f:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=f)


if __name__ == '__main__':
    build(Path(sys.argv[1]))
