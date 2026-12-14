import collections

from skills import shuffled


def test_shuffle_breaks_stage_order_and_is_stable():
    items = [{"key": f"k{i}", "tags": {"no_slot": i < 500}} for i in range(1000)]
    a, b = shuffled(items), shuffled(list(reversed(items)))
    assert [x["key"] for x in a] == [x["key"] for x in b]
    first = collections.Counter(x["tags"]["no_slot"] for x in a[:200])
    assert 70 <= first[True] <= 130
