import unittest

from competition.state_tracking import wc_question_swap as s


def log(pin, flags):
    return [{"sha256": pin}] + [x for i, f in enumerate(flags) for x in ({"started": i}, {"index": i, "flagged": f})]


class TestSwap(unittest.TestCase):
    def test_change_question_only(self):
        orig = s.panel.cases()
        rows = s.trials()
        self.assertEqual(s.digest(rows), s.PIN)
        self.assertEqual(len({orig[r["parent"]]["group"] for r in rows}), 32)
        for r in rows:
            old = orig[r["parent"]]
            self.assertEqual(old["answer"], r["answer"])
            self.assertNotEqual(old["flag"], r["flag"])
            self.assertEqual(sum(a != b for a, b in zip(old["context"].split(), r["context"].split(), strict=True)), 1)

    def test_intervention(self):
        parent = log(s.panel.FROZEN, [r["flag"] for r in s.panel.cases()])
        fresh = log(s.PIN, [r["flag"] for r in s.trials()])
        self.assertEqual(s.score(parent, fresh)["both_right"], 32)
        with self.assertRaises(ValueError):
            s.score(parent, fresh[:-1])
        constant = s.score(log(s.panel.FROZEN, [False] * 128), log(s.PIN, [False] * 32))
        self.assertEqual(constant["always_accept"], 32)
        self.assertEqual(constant["both_right"], 0)
