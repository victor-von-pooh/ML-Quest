import copy

from ml_quest.problem import set_value


def force_decision(problem: dict, decision: dict) -> dict:
    """
    範囲の外の値も含めて意思決定を入れた問題の設定を返す関数

    answer は範囲の外を断るので, check の確認に使う

    Parameters
    ----------
    problem: dict
        問題の設定
    decision: dict
        意思決定

    Returns
    ----------
    forced: dict
        意思決定を入れたコピー
    """
    forced = copy.deepcopy(problem)
    set_value(forced, "action.decision", decision)

    return forced
