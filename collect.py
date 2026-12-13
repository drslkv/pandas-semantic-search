"""Сбор страниц, зарегистрированных в официальном индексе Sphinx."""
import inspect
import re
import zlib
from pathlib import Path
from urllib.request import urlretrieve
import pandas as pd

BASE = 'https://pandas.pydata.org/pandas-docs/version/2.2.3/'
assert pd.__version__ == '2.2.3'
source = Path('.cache/objects.inv')
source.parent.mkdir(exist_ok=True)
if not source.exists():
    urlretrieve(BASE + 'objects.inv', source)
inventory = zlib.decompress(source.read_bytes().split(b'\n', 4)[4]).decode()
rows = []
for line in inventory.splitlines():
    name, kind, _, link, title = line.split(' ', 4)
    if kind != 'std:doc' or not re.fullmatch(r'reference/api/pandas\.(?:(?:Series|DataFrame)\.)?\w+', name):
        continue
    api = name.split('/')[-1]
    obj = pd
    for part in api.split('.')[1:]:
        obj = getattr(obj, part, None)
    if obj is None or (api.count('.') == 1 and not inspect.isfunction(obj)):
        continue
    doc = inspect.getdoc(obj) or ''
    def clean(s):
        return ' '.join(re.sub(r':\w+:|[~`]', '', s).split())
    summary = clean(doc.split('\n\n')[0])
    params = re.findall(r'^(\w+)\s* : [^\n]+', doc.split('\nReturns')[0], re.M)
    if summary and not summary.startswith('..'):
        rows.append((api, api, summary, ' '.join(dict.fromkeys(params)), BASE + link))
docs = pd.DataFrame(rows, columns='doc_id name summary params url'.split())
docs.sort_values('name').to_csv('data/docs.csv', index=False)
print(len(docs))
