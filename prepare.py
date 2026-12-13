"""Сначала фиксируем семейства, затем строим пары."""
from pathlib import Path
import hashlib
import pandas as pd

root = Path('data')
docs = pd.read_csv(root/'docs.csv').fillna('').set_index('doc_id')
groups = {}
for line in Path('groups.txt').read_text().splitlines():
    group, *methods = line.split()
    if not methods:
        split = group
    for method in methods:
        assert method not in groups
        groups[method] = split, group

def family(api):
    method = api.split('.')[-1]
    return groups.get(method, ('train', method.lstrip('r') if method.startswith('r') and method[1:] in groups else method))

queries, labels = [], []
def add(text, targets, kind, origin):
    split, group = family(targets[0])
    qid = f'{split}-{len(queries):04}'
    queries.append([qid, text, 'en', kind, group, split, origin])
    for api in targets:
        assert family(api) == (split, group)
        labels.append([qid, api, docs.loc[api,'summary']])

for line in Path('tasks.txt').read_text().splitlines():
    ids, text = line.split('|')
    targets = ['pandas.'+key.replace('D.', 'DataFrame.').replace('S.', 'Series.') for key in ids.split(',')]
    assert family(targets[0])[0] != 'train'
    add(text.lstrip('!='), targets, {'!':'contrast','=':'technical'}.get(text[0],'action'), 'AI')

for api, row in docs.iterrows():
    if family(api)[0] != 'train' or '__' in api or '.explode' in api:
        continue
    owner = api.rsplit('.',1)[0].split('.')[-1]
    method = api.split('.')[-1]
    equivalents = [api]
    for pair in [('mul','multiply'),('prod','product'),('kurt','kurtosis'),('div','truediv'),('rdiv','rtruediv')]:
        if method in pair:
            equivalents = [api.rsplit('.',1)[0]+'.'+m for m in pair if api.rsplit('.',1)[0]+'.'+m in docs.index]
    if api != equivalents[0]:
        continue
    add(owner+' '+row.summary, equivalents, 'summary', 'script')
    add(api+' '+' '.join(row.params.split()[:4]), [api], 'technical', 'script')

q = pd.DataFrame(queries, columns='query_id text language type group_id split origin'.split())
r = pd.DataFrame(labels, columns=['query_id','doc_id','evidence'])
duplicates = q[q.text.duplicated(False)]
print(duplicates.text.tolist())
q = q[~q.text.duplicated(False)]
r = r[r.query_id.isin(q.query_id)]
print(q.groupby('split').group_id.agg(['size','nunique']))
q.to_csv(root/'queries.csv',index=False)
r.to_csv(root/'qrels.csv',index=False)
for path in sorted(root.glob('*.csv')):
    print(hashlib.sha256(path.read_bytes()).hexdigest(), path)
