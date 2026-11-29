from importer.split import assign, counts
from schema import Case


def cases(number, merged=None):
    return [
        Case(
            "owner/name",
            n,
            n,
            "t",
            "b",
            "a" * 40,
            ["a.py"],
            merged or f"2026-05-01T{n // 3600:02}:{n // 60 % 60:02}:{n % 60:02}Z",
        )
        for n in range(number)
    ]


def split_of(items, name):
    return [case for case in items if case.split == name]


def test_spl_01_300_cases():
    items = cases(300)
    assert assign(items)
    assert counts(items) == {"learn": 150, "validate": 75, "test": 75}


def test_spl_02_and_04_older_cases_learn_and_each_has_one_split():
    items = list(reversed(cases(40)))
    assign(items)
    learn, validate, test = (split_of(items, name) for name in ("learn", "validate", "test"))
    assert max(c.merged_at for c in learn) < min(c.merged_at for c in validate)
    assert max(c.merged_at for c in validate) < min(c.merged_at for c in test)
    assert len(learn) + len(validate) + len(test) == 40


def test_spl_03_the_same_merge_time_gives_a_stable_order():
    first = cases(8, "2026-05-01T00:00:00Z")
    second = list(reversed(cases(8, "2026-05-01T00:00:00Z")))
    assign(first)
    assign(second)
    assert {c.pr_no: c.split for c in first} == {c.pr_no: c.split for c in second}
    assert [c.pr_no for c in split_of(first, "learn")] == [0, 1, 2, 3]


def test_spl_05_a_second_split_changes_nothing():
    items = cases(8)
    assign(items)
    before = [case.split for case in items]
    assert assign(items, size=4) is False
    assert [case.split for case in items] == before


def test_spl_06_only_the_oldest_get_a_split():
    items = cases(350)
    assign(items)
    assert counts(items) == {"learn": 150, "validate": 75, "test": 75, "none": 50}
    assert all(case.split == "" for case in items[300:])


def test_a_smaller_study():
    items = cases(200)
    assign(items, size=120)
    assert counts(items) == {"learn": 60, "validate": 30, "test": 30, "none": 80}
