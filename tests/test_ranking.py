from silate.config import Config
from silate.ranking import combine, differences, rank, support


class Reader:
    def __init__(self, first, visual):
        self.first = first
        self.visual = visual
        self.calls = []

    def candidates(self, enc, count, *, visual_focus=False):
        self.calls.append(visual_focus)
        return (self.visual if visual_focus else self.first)[:count]


def test_independent_scores_and_consensus():
    first = [("GO HOME", -9001), ("GO NOW", -9001.1)]
    visual = [("GO ON", -3), ("GO NOW", -3.1)]
    assert combine(first, visual)[0][0] == "GO NOW"
    assert combine(first, []) == first
    assert support([]) == {}
    reader = Reader(first, visual)
    options = rank(reader, object(), Config(), lambda line: None)
    assert options == ["GO NOW", "GO HOME", "GO ON"]
    assert reader.calls == [False, True]


def test_skip_unneeded_pass_and_respect_setting():
    first = [("GO HOME", -3), ("GO NOW", -6)]
    reader = Reader(first, [])
    assert rank(reader, None, Config(), print)[0] == "GO HOME"
    assert reader.calls == [False]
    reader = Reader([("A", -1), ("B", -1.1)], [("B", -1)])
    assert rank(reader, None, Config(second_pass=False), print)[0] == "A"
    assert reader.calls == [False]
    assert rank(reader, None, Config(), print)[0] == "B"
    assert reader.calls == [False, False, True]


def test_compare_handles_insertions_and_deletions():
    assert differences("We leave on Friday", ["WE SHOULD LEAVE FRIDAY"]) == {2}
    assert differences("We leave on Friday", ["We leave on Monday"]) == {3}
    assert differences("I have no idea", ["I HAVE NO IDEA"]) == set()
