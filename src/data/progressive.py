"""Build nested development pools from pinned government records."""
from collections import defaultdict
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import random
import sys
import xml.etree.ElementTree as ET

from data.fresh12 import TASKS, WINDOW, clean, qwen_chat, validate_splits
from data.fresh_guard import _normalize, _shingles

INSTRUCTIONS = {
    'chat': 'Save this weather report for our local newsletter.',
    'summary': 'Summarize the event as a news brief. Include a dateline, a two-sentence lead, a bullet list of the reported observations and a short account of the impact. State any missing details.',
    'instruction': 'Write a headline and a school newsletter item. Give the date and state, three facts, and two questions for discussion with short suggested answers. Stick to the supplied event.',
    'qa': 'When and where was this event recorded? Explain the conditions, quoting a supporting phrase.',
    'law_en': 'Write a neutral regulatory brief identifying the final rule, its Federal Register document number, publication date and scope. Use only the supplied facts.',
    'finance_en': 'Lead with the observation date and both Treasury yields. Calculate the longer minus shorter maturity spread in basis points. Show your steps and interpret its sign.',
    'finance_pt': 'Apresente a data e a moeda. Compare as taxas de compra e venda na abertura e no fechamento. Calcule a variação percentual da venda e explique os passos.',
    'python': 'Write only Python code. Start with the exact input record as a test fixture, then write and test a function that parses the fields into a typed dictionary.',
}
SEED = 1234


def pool(raw, year, pilot):
    train = year == 2025
    pools = defaultdict(list)
    sources = {}
    seen = {r['group'] for r in pilot}
    texts = {_normalize(r['material']) for r in pilot}

    def add(domain,key,date,group,body,evidence,link=None):
        if date[:4] != str(year) or not WINDOW['cutoff'] < date <= WINDOW['as_of']:
            raise ValueError((key,date))
        norm = _normalize(body)
        if group in seen or not norm or norm in texts or '<|' in body:
            return
        seen.add(group)
        texts.add(norm)
        if key not in sources:
            sources[key] = ((raw/(key+'.url')).read_text().strip(),
                            hashlib.sha256((raw/key).read_bytes()).hexdigest())
        url,digest = sources[key]
        system = ('Responda em português com base no registro.' if domain.endswith('_pt')
                  else 'Use only the supplied record.')
        instruction = INSTRUCTIONS.get(domain,TASKS[domain])
        prompt = qwen_chat(system,instruction+'\n\n'+body)
        if domain == 'chat':
            prompt += ('I have the report for '+date+'.<|im_end|>\n<|im_start|>user\n'
                       'Explain the event to a ten-year-old. Include the date, place, how it happened and a short glossary of three terms.<|im_end|>\n'
                       '<|im_start|>assistant\n<think>\n\n</think>\n\n')
        pools[domain].append(dict(id=f'{year}-{domain}-{len(pools[domain]):05}',domain=domain,
            group=group,published=date,material=body,prompt=prompt,source=link or url,evidence=evidence,
            snapshot=key,snapshot_url=url,sha256=digest))

    key = 'storm'+str(year)
    episodes = {}
    stories = set()
    with gzip.open(raw/key,'rt',errors='replace') as stream:
        for row in csv.DictReader(stream):
            date = datetime.strptime(row['BEGIN_DATE_TIME'],'%d-%b-%y %H:%M:%S').date().isoformat()
            story = ' '.join(row['EPISODE_NARRATIVE'].split())
            if (date < f'{year}-05-08' and train) or len(story)<110 or '�' in story:
                continue
            if row['EPISODE_ID'] in episodes or story in stories:
                continue
            stories.add(story)
            episodes[row['EPISODE_ID']] = (date,row['STATE'],row['EVENT_TYPE'],story[:1250],row['EVENT_ID'])
    reports = sorted(episodes.items())
    random.Random(SEED).shuffle(reports)
    # Reserve longer descriptions for summaries and translations.
    reports.sort(key=lambda r: -len(r[1][3]))
    for i,(ep,(date,state,kind,story,ident)) in enumerate(reports):
        domain = ('translation','summary','chat','instruction','qa')[i%5]
        add(domain,key,date,'episode-'+ep,f'{date} | {state} | {kind}\n{story}',
            'NOAA observed storm event '+ident+' in episode '+ep,
            'https://www.ncdc.noaa.gov/stormevents/eventdetails.jsp?id='+ident)

    key='quakes' if train else 'usgs26'
    depths = {r['material'].split('depth ')[-1] for r in pilot if r['domain']=='math'}
    for event in json.loads((raw/key).read_text())['features']:
        p=event['properties']
        time=datetime.fromtimestamp(p['time']/1000,timezone.utc).isoformat()
        depth=event['geometry']['coordinates'][2]
        if depth<=0 or not p['place'] or p['type']!='earthquake':
            continue
        domain=min(('math','json','python'),key=lambda d:len(pools[d]))
        if domain=='math':
            if f'{depth} km' in depths or float(depth).is_integer():
                continue
            depths.add(f'{depth} km')
        body=f"{event['id']} | {time} | {p['place']} | magnitude {p['mag']} | depth {depth} km"
        add(domain,key,time[:10],event['id'],body,'USGS event origin UTC',p['url'])

    key='treasury' if train else 'treasury26'
    pairs=[('1MONTH','1YEAR'),('2MONTH','2YEAR'),('3MONTH','3YEAR'),
           ('4MONTH','5YEAR'),('6MONTH','7YEAR'),('10YEAR','30YEAR')]
    for node in ET.parse(raw/key).findall('.//{*}properties'):
        item={x.tag.split('}')[-1]:x.text for x in node}
        date=item['NEW_DATE'][:10]
        if date < f'{year}-05-01' and train:
            continue
        for a,b in pairs:
            if not all(item.get('BC_'+x) for x in (a,b)):
                continue
            body=f"{date} | {a} {item['BC_'+a]}% | {b} {item['BC_'+b]}%"
            add('finance_en',key,date,'UST-'+date+a,body,'Treasury daily yield observations '+a+' and '+b)

    for key in (['bcb',*['fx'+x for x in 'USD AUD CAD CHF DKK GBP JPY NOK SEK'.split()]] if train else ['fx26']):
        days=defaultdict(dict)
        currency='EUR' if key in ('bcb','fx26') else key[2:]
        for x in json.loads((raw/key).read_text())['value']:
            days[x['dataHoraCotacao'][:10]][x['tipoBoletim']]=x
        for date,obs in days.items():
            if not {'Abertura','Fechamento'}<=obs.keys():
                continue
            body=f'{date} | {currency} em reais'
            for label in ('Abertura','Fechamento'):
                x=obs[label]
                body+=f"\n{label} compra {x['cotacaoCompra']}, venda {x['cotacaoVenda']}"
            add('finance_pt',key,date,'PTAX-'+date+currency,body,'BCB PTAX daily bulletins')

    for key in (['fr','fr2'] if train else ['fr26']):
        for x in json.loads((raw/key).read_text())['results']:
            if x['type']!='Rule' or len(x['abstract'] or '')<90:
                continue
            date=x['publication_date']
            body=f"{date} | {x['document_number']} | {clean(x['title'])}\n{clean(x['abstract'])[:1300]}"
            add('law_en',key,date,'FR-'+x['document_number'],body,'Federal Register final rule publication',x['html_url'])
    keys=['br1']+[p.name for p in sorted(raw.glob('bill[012][1-9]')) if p.name!='bill26'] if train else ['evalbill']
    for key in keys:
        for x in json.loads((raw/key).read_text())['dados']:
            date=x['dataApresentacao'][:10]
            if x['ano']!=year or len(x['ementa'])<95 or date[:4]!=str(year):
                continue
            body=f"{date} | PL {x['numero']}/{year} | {clean(x['ementa'])[:1000]}"
            add('law_pt',key,date,x['uri'],body,'Câmara dos Deputados filing dataApresentacao',x['uri'])
    return pools


def build(folder,pilot):
    old=[json.loads(l) for name in ('train','evaluation') for l in (pilot/(name+'.jsonl')).read_text().splitlines()]
    splits=[]
    for year in (2025,2026):
        pools=pool(folder/'raw',year,old)
        print(year,{d:len(pools[d]) for d in TASKS},flush=True)
        for domain in TASKS:
            random.Random(f'{SEED}-{domain}').shuffle(pools[domain])
            if len(pools[domain])<(900 if year==2025 else 10):
                raise ValueError(domain)
        if year==2025:
            splits.append([pools[d][i] for i in range(1600) for d in TASKS if i<len(pools[d])])
        else:
            for start in (0,5):
                splits.append([pools[d][i] for i in range(start,start+5) for d in TASKS])
    held = splits[1]+splits[2]
    fingerprints = [_shingles(_normalize(x['material']).split()) for x in held]
    def allowed(row):
        g = _shingles(_normalize(row['material']).split())
        return all(17*len(g.intersection(h)) < 7*(len(g)+len(h)) for h in fingerprints)
    splits[0] = [x for x in splits[0] if allowed(x)]
    validate_splits(splits[0],held,**WINDOW)
    for name,rows in zip(('train','validation','test'),splits):
        with (folder/(name+'.jsonl')).open('x') as f:
            for row in rows:
                print(json.dumps(row,ensure_ascii=False),file=f)


if __name__=='__main__':
    build(*map(Path,sys.argv[1:]))
