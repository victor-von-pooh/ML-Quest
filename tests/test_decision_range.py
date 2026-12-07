import pytest

from ml_quest import answer, new_problem, get_value


def decide(value):
    problem = answer(new_problem("t"), "action.decision", value)
    return get_value(problem, "action.decision")


@pytest.mark.parametrize("value", [
    {"type": "quantity", "under_cost": -5, "over_cost": 1},
    {"type": "quantity", "under_cost": 1, "over_cost": 1, "stock": -1},
    {"type": "select", "value": 1, "cost": -5, "effect": 0.5},
    {"type": "select", "value": 1, "cost": 1, "effect": 1.5},
    {"type": "select", "value": 1, "cost": 1, "effect": -0.1},
    {"type": "select", "value": 1, "cost": 1, "effect": 0.5, "budget": 2.5},
    {"type": "select", "value": 1, "cost": 1, "effect": 0.5, "budget": -1},
    {"type": "select", "value": 1, "cost": 1, "effect": 1.1,
     "effect_kind": "uplift", "effect_goal": "reduce"},
    {"type": "select", "value": 1, "cost": 1, "effect": -1.1,
     "effect_kind": "uplift", "effect_goal": "reduce"},
    {"type": "triage", "miss_cost": 1, "false_alarm_cost": -1},
    {"type": "triage", "miss_cost": 1, "false_alarm_cost": 1,
     "capacity": 1.5},
    {"type": "treat", "budget": 0.5},
    {"type": "treat", "budget": -3},
    {"type": "price", "candidates": [0, -1], "max_change": 0.1},
    {"type": "price", "candidates": [0, 0.1], "max_change": -0.1},
    {"type": "order", "shortage_cost": -1, "holding_cost": 1,
     "max_order": 5},
    {"type": "order", "shortage_cost": 1, "holding_cost": 1,
     "max_order": -5},
    {"type": "search", "k": 0},
    {"type": "search", "k": 2.5},
    {"type": "search", "k": 3, "max_latency_ms": -1},
])
def test_out_of_range_is_refused(value):
    with pytest.raises(ValueError, match=r"\([a-z_]+\) は"):
        decide(value)


def test_message_tells_range_and_value():
    with pytest.raises(ValueError) as error:
        decide({"type": "select", "value": 1, "cost": 1, "effect": 1.5})
    assert str(error.value) == (
        "行動の効果 (effect) は 0 から 1 の間の数にしてください (今は 1.5)。"
    )
    with pytest.raises(ValueError) as error:
        decide({"type": "select", "value": 1, "cost": 1, "effect": 0.5,
                "effect_kind": "uplift", "effect_goal": "raise",
                "budget_cost": -2})
    assert str(error.value) == (
        "費用の上限 (budget_cost) は 0 以上にしてください (今は -2)。"
    )
    with pytest.raises(ValueError) as error:
        decide({"type": "price", "candidates": [0, -1], "max_change": 0.1})
    assert str(error.value) == (
        "値段の候補 (candidates) は全て -1 より大きい数にしてください。"
    )
    with pytest.raises(ValueError) as error:
        decide({"type": "treat", "budget": 2.5})
    assert str(error.value) == (
        "配る数の上限 (budget) は整数にしてください (今は 2.5)。"
    )


@pytest.mark.parametrize("value", [
    {"type": "quantity", "under_cost": 0, "over_cost": 0, "stock": 0},
    {"type": "select", "value": 0, "cost": 0, "effect": 0, "budget": 0},
    {"type": "select", "value": 1, "cost": 1, "effect": 1, "budget": 3.0},
    {"type": "select", "value": 1, "cost": 1, "effect": -1,
     "effect_kind": "uplift", "effect_goal": "reduce"},
    {"type": "select", "value": 1, "cost": 1, "effect": 1,
     "effect_kind": "uplift", "effect_goal": "raise"},
    {"type": "select", "value": "gain", "cost": "fee", "effect": 0.2},
    {"type": "triage", "miss_cost": 1, "false_alarm_cost": 1,
     "capacity": 0},
    {"type": "price", "candidates": [-0.5, 0, 0.1], "max_change": 0},
    {"type": "order", "shortage_cost": 1, "holding_cost": 1,
     "max_order": 0},
    {"type": "search", "k": 1, "max_latency_ms": 0},
])
def test_boundaries_are_accepted(value):
    assert decide(value)["type"] == value["type"]


def test_saved_out_of_range_value_is_still_read():
    problem = new_problem("t")
    problem["action"] = {"decision": {
        "type": "select", "value": 1, "cost": -5, "effect": 1.5,
    }}
    decision = get_value(problem, "action.decision")
    assert decision["cost"] == -5 and decision["effect"] == 1.5
