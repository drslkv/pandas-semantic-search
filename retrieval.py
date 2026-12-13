import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

REVISION = '614241f622f53c4eeff9890bdc4f31cfecc418b3'
MODEL = 'intfloat/multilingual-e5-small'


def load_data():
    for line in Path('data/SHA256SUMS').read_text().splitlines():
        digest, file = line.split()
        assert hashlib.sha256(Path(file).read_bytes()).hexdigest() == digest
    docs, q, rel = [pd.read_csv(f'data/{name}.csv').fillna('')
                    for name in ('docs', 'queries', 'qrels')]
    assert docs.doc_id.is_unique and q.query_id.is_unique
    assert (docs.url.str.endswith('.html')).all()
    assert set(q.query_id) == set(rel.query_id)
    assert set(rel.doc_id) <= set(docs.doc_id)
    assert not rel.duplicated(['query_id', 'doc_id']).any()
    assert q.groupby('group_id').split.nunique().max() == 1
    joined = rel.merge(q)
    assert joined.groupby('doc_id').split.nunique().max() == 1
    assert joined.groupby('doc_id').group_id.nunique().max() == 1
    assert q.text.str.lower().str.strip().is_unique and q.text.str.strip().ne('').all()
    # Почти одинаковые наборы слов в разных частях
    words = [set(tokens(t)) for t in q.text]
    for i, a in enumerate(words):
        for j, b in enumerate(words[:i]):
            if len(a & b) >= .85 * len(a | b):
                assert q.split[i] == q.split[j], (i, j)
    docs['text'] = (docs.name+' '+docs.summary+' '+docs.params).str.strip()
    targets = rel.groupby('query_id').doc_id.agg(list)
    q['targets'] = q.query_id.map(targets)
    return docs, q


def tokens(text):
    result = []
    for token in re.findall(r'\w+(?:\.\w+)*', text.lower()):
        result.extend(dict.fromkeys([token, *token.split('.'), *re.split('[._]+', token)]))
    return [t for t in result if t]


class BM25:
    def __init__(self, texts, k=1.5, b=.75):
        self.n = len(texts)
        rows = [tokens(t) for t in texts]
        avg = np.mean(list(map(len, rows)))
        postings = defaultdict(list)
        for i, row in enumerate(rows):
            for word, count in Counter(row).items():
                tf = count*(k+1)/(count+k*(1-b+b*len(row)/avg))
                postings[word].append((i, tf))
        self.index = {}
        for word, pairs in postings.items():
            idx, tf = map(np.array, zip(*pairs))
            self.index[word] = idx, tf*np.log1p((self.n-len(idx)+.5)/(len(idx)+.5))

    def __call__(self, text):
        scores = np.zeros(self.n)
        for word in tokens(text):
            if word in self.index:
                ids, values = self.index[word]
                scores[ids] += values
        return scores


def order(scores):
    return np.argsort(-scores, kind='stable')


def fusion(*scores):
    return sum(1/(61+np.argsort(order(s))) for s in scores)


def metrics(ranks):
    first = min(ranks)
    return {'MRR@10': 1/first if first <= 10 else 0.,
            'Hit@1': int(first == 1), 'Hit@5': int(first <= 5),
            'Recall@5': np.mean(np.array(ranks) <= 5)}


def batches(train, rng, size=16):
    # Распределяем самую большую группу по разным батчам.
    groups = [rng.permutation(frame.index) for _, frame in train.groupby('group_id')]
    buckets = [[] for _ in range(max(max(map(len, groups)), -(-len(train)//size)))]
    for group in groups:
        rng.shuffle(buckets)
        buckets.sort(key=len)
        for bucket, i in zip(buckets, group):
            bucket.append(i)
    rng.shuffle(buckets)
    for indices in buckets:
        block = train.loc[indices]
        assert 2 <= len(block) <= size and block.group_id.is_unique
        yield block
