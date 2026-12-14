from core import autonomy
from core.gates import factuality_gate, numbers_in


def test_numbers_parse_commas_and_decimals():
    assert numbers_in("cost $1,240,000 and 62.5%") == {1240000.0, 62.5}


def test_factuality_passes_when_numbers_come_from_facts():
    facts = {"p": "62%", "cost": "$1.24M"}
    assert factuality_gate("Chance 62% and cost $1.24M", facts)["passed"]


def test_factuality_fails_on_invented_number():
    facts = {"p": "62%"}
    g = factuality_gate("Chance 62% and saving 999,999,999", facts)
    assert not g["passed"] and "999,999,999" in g["detail"]


def test_autonomy_modes():
    assert autonomy.action_mode(1, True, True) == "inform"
    assert autonomy.action_mode(2, True, True) == "recommend"
    assert autonomy.action_mode(3, True, True) == "queue_for_approval"
    assert autonomy.action_mode(4, True, True) == "execute"
    assert autonomy.action_mode(4, False, True) == "queue_for_approval"
    assert autonomy.action_mode(4, True, False) == "refer_to_person"


def test_level_five_is_capped_in_regulated_mode(monkeypatch):
    monkeypatch.setenv("REGULATED_MODE", "true")
    assert autonomy.effective_level(5)[0] == 4
    monkeypatch.setenv("REGULATED_MODE", "false")
    assert autonomy.effective_level(5)[0] == 5
