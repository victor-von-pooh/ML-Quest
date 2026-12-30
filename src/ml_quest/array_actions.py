# 1 件に 2 種類以上の配列がそろうロボットや乗り物の記録で, 動作の配列を名前から見つけ,
# 仮に求めたい配列にする決まり. ML-EDA は, 名前で決まらない 2 種類の配列では後の方を
# 正解にする. フォルダの中は名前の順なので, action と obs では向きが逆になる
import re
from typing import Iterable, Optional

# 動作の配列の名前の終わりの語
ACTION_WORDS = ("action", "actions")

# 前や次の時刻の動作の名前に付く語
OTHER_WORDS = ("prev", "previous", "last", "past", "old", "next")

# 次の時刻の状態の名前に付く語
NEXT_WORD = "next"

# 動作をした後で分かる値の名前の語
LATER_WORDS = (
    NEXT_WORD, "reward", "rewards", "done", "dones", "terminal", "terminals",
    "terminated", "termination", "terminations", "truncated", "truncation",
    "truncations", "timeout", "timeouts"
)


def words_of(name: str) -> list[str]:
    """
    配列の名前を, 英字の語に分ける関数

    Parameters
    ----------
    name: str
        名前

    Returns
    ----------
    words: list[str]
        小文字にした語 (記号と数字と, 小文字に続く大文字の前で分ける)
    """
    words = [word.lower() for word in re.findall(
        r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", name
    )]

    return words


def is_later(name: str) -> bool:
    """
    動作をした後で分かる値の名前かを返す関数

    Parameters
    ----------
    name: str
        配列か値の名前

    Returns
    ----------
    later: bool
        次の状態, 報酬, 終わったかの印と分かる名前なら True
    """
    later = not {*LATER_WORDS}.isdisjoint(words_of(name))

    return later


def follows_action(name: str) -> bool:
    """
    動作の結果として決まる値の名前かを返す関数

    Parameters
    ----------
    name: str
        配列か値の名前

    Returns
    ----------
    follows: bool
        is_later のうち, 次の時刻の動作でなければ True
    """
    follows = is_later(name) and {*ACTION_WORDS}.isdisjoint(words_of(name))

    return follows


def next_names(names: Iterable[str]) -> list[str]:
    """
    次の時刻の状態の配列の名前を返す関数

    Parameters
    ----------
    names: Iterable[str]
        1 件にそろう配列の名前

    Returns
    ----------
    found: list[str]
        次の時刻と分かる名前 (次の時刻の動作は除く)
    """
    found = [name for name in names if NEXT_WORD in words_of(name)
             and {*ACTION_WORDS}.isdisjoint(words_of(name))]

    return found


def action_of(names: Iterable[str]) -> Optional[str]:
    """
    動作の配列の名前を返す関数

    Parameters
    ----------
    names: Iterable[str]
        1 件にそろう配列の名前

    Returns
    ----------
    action: Optional[str]
        action か actions か, その語で終わる名前 (前や次の時刻の動作は除く). 1 つに
        決まらなければ None
    """
    ended = [name for name in names if words_of(name)[-1:] and (
        words_of(name)[-1] in ACTION_WORDS
        and {*OTHER_WORDS}.isdisjoint(words_of(name))
    )]
    whole = [name for name in ended if len(words_of(name)) == 1]
    action = next((
        found[0] for found in (whole, ended) if len(found) == 1
    ), None)

    return action


def action_choice(
    reading: dict, columns: Iterable[str] = ()
) -> Optional[dict]:
    """
    動作を仮に求めるときの, 入力と正解にする配列を返す関数

    Parameters
    ----------
    reading: dict
        ML-EDA の guess_kinds の結果の, 読み方の 1 つ (named を足したもの)
    columns: Iterable[str] = ()
        1 件に 1 つの値なので, 表の列にした配列の名前

    Returns
    ----------
    choice: Optional[dict]
        target (動作の配列) と input (先に並べる入力の配列). 動作の配列が 1 つに決
        まらないか, 正解が名前で分かるか (次の状態は, 動作と両方あれば動作を先にす
        る), 動作を決めるのに使える配列が無ければ None
    """
    target = action_of(dict.fromkeys([*reading["names"], *columns]))
    named = reading["named"] and not next_names([str(reading["target"])])
    given = [name for name in (reading["main"], *reading["names"])
             if name != target and not is_later(name)]
    choice = {"target": target, "input": given[0]} if (
        target is not None and given and not named
    ) else None

    return choice
