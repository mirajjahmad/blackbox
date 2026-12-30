from urllib.parse import parse_qs, urlsplit

import pytest

from name_literature import decode_response, quality_flags, query_url
from name_literature_analysis import match_strata


def test_query_preserves_frozen_phrase_and_publication_window():
    query, url = query_url("IOBENGUANE I-131")
    params = parse_qs(urlsplit(url).query)
    assert query == 'TITLE_ABS:"IOBENGUANE I-131" AND FIRST_PDATE:[1600-01-01 TO 2024-12-31] AND SRC:MED'
    assert params["query"] == [query]
    assert params["synonym"] == ["false"]
    assert quality_flags("IOBENGUANE I-131", 1) == "multiword|nonalphabetic"


def test_no_hit_requires_a_valid_empty_api_response():
    payload = dict(version="6.9", hitCount=0, resultList=dict(result=[]))
    row = decode_response(payload)
    assert row["count"] == 0 and row["status"] == "no_hit"
    with pytest.raises(KeyError):
        decode_response(dict(error="query failed"))
    with pytest.raises(ValueError):
        decode_response(dict(payload, hitCount=1))


def test_matching_equalizes_label_and_fold_mix():
    def row(key, label, fold):
        return dict(ingredient_id=key, label=label, fold=fold)

    low = [row("a", 0, 0), row("b", 0, 1), row("c", 1, 1)]
    high = [row("d", 0, 0), row("e", 0, 0), row("f", 1, 1)]
    matched_low, matched_high = match_strata(low, high)
    assert [(r["label"], r["fold"]) for r in matched_low] == [(0, 0), (1, 1)]
    assert [(r["label"], r["fold"]) for r in matched_high] == [(0, 0), (1, 1)]
    assert match_strata(low[::-1], high[::-1]) == (matched_low, matched_high)
