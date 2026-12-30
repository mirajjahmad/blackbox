from name_stems import mask, terminal_stems, who_evidence


def test_terminal_stems_exclude_prefix_and_infix():
    assert terminal_stems("‑grel-/-grel or -adol; cef- / -cillin") == {
        "grel", "adol", "cillin"
    }


def test_who_accepts_confirmed_names_only_and_keeps_substem():
    page = """55
header
header
-ac anti-inflammatory agents
(a) -clofenac: diclofenac (28), salt
fauxfenac (29), aceclofenac (52)
(b) bufexamac (20)
(c) otherac (21)
cef- antibiotic agents
(a) cefac (10)
"""
    assert list(who_evidence([(55, page)])) == [
        ("diclofenac", "clofenac", "WHO 2024 p. 55, -ac, list 28"),
        ("aceclofenac", "clofenac", "WHO 2024 p. 55, -ac, list 52"),
    ]


def test_matched_masks_keep_case_and_remove_equal_lengths():
    evidence = {"atorvastatin": {"statin": {"short"}, "vastatin": {"long"}}}
    result = mask("ATORVASTATIN", "parent_connectivity_only", evidence)
    assert result["status"] == "eligible"
    assert result["source"] == "long"
    assert result["stem_removed"] == "ATOR"
    assert result["initial_removed"] == "ATIN"
    assert result["stem_only"] == "VASTATIN"
    assert mask("ATORVASTATIN", "unavailable", evidence)["status"] == "excluded_parent_mapping"
    assert mask("XAVASTATIN", "same_parent", evidence)["status"] == "no_confirmed_ending"
    assert mask("ATORVASTATIN CALCIUM", "same_parent", evidence)["status"] == "missing_or_non_single_word"
