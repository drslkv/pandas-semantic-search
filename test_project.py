import unittest
import numpy as np
from retrieval import BM25, batches, load_data, metrics, tokens, fusion


class Tests(unittest.TestCase):
    def test_metrics(self):
        rows = [list(metrics(r).values()) for r in ([2, 8], [11])]
        np.testing.assert_allclose(np.mean(rows, axis=0), [.25, 0, .5, .25])

    def test_data(self):
        docs, q = load_data()
        train = q[q.split == 'train']
        seen = []
        for batch in batches(train, np.random.default_rng(42)):
            seen.extend(batch.index)
            flat = sum(batch.targets, [])
            self.assertEqual(len(flat), len(set(flat)))
        self.assertCountEqual(seen, train.index)
        self.assertFalse(q.text.str.contains('Each order contains').any())

    def test_search(self):
        self.assertTrue({'df.drop_na', 'drop_na', 'drop', 'na'} <= set(tokens('DF.drop_na')))
        scores = BM25(['drop_na', 'hi'])('HI')
        self.assertEqual(fusion(scores, scores).argmax(), 1)
