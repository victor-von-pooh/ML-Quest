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

# 1 語だけが違う 2 つの名前で, 前の側と後の側と分かる語の組. 語で分けられない名前
# は, 文字のまま入れ替えて比べる
TURN_WORDS = (
    ("start", "end"), ("begin", "end"), ("initial", "final"),
    ("before", "after"), ("input", "output")
)
TURN_LETTERS = (("始め", "終わり"), ("前", "後"))
NEXT_LETTERS = "次の"

# はっきり正解と書いた名前の語. depth や mask や right のように, 写真から求める課題では
# 正解でも, 動作の記録では観測になる語は入れない
ANSWER_WORDS = (
    "target", "targets", "label", "labels", "y", "gt", "truth", "output",
    "outputs"
)
ANSWER_LETTERS = ("正解", "出力")

# 何回目の記録かを表す番号の名前の語 (それだけで番号と分かる語と, 番号の語が続くとき
# だけ分かる語) と, 行の通し番号の名前と, 後ろに続く番号の語
RUN_WORDS = ("episode", "ep", "traj", "trajectory", "rollout")
RUN_HEADS = (*RUN_WORDS, "demo", "run", "sequence", "seq")
ROW_NAMES = ("index", "idx")
ROW_HEADS = ("frame", "row")
NUMBER_WORDS = ("index", "idx", "id", "number")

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


def is_behind(name: str, names: Iterable[str]) -> bool:
    """
    並べた配列のうち, 後の時刻の側と名前で分かるものかを返す関数

    HDF5 のように名前の順に並ぶファイルでは, next_obs が obs より, temperature_end が
    temperature_start より前に来る. 新しい ML-EDA は, こうした名前を並びの順だけで
    入力に選ばない (filepairs.is_behind の写し. 同じことをテストで確かめる)

    Parameters
    ----------
    name: str
        配列の名前
    names: Iterable[str]
        一緒に並ぶ配列の名前

    Returns
    ----------
    behind: bool
        next の語か「次の」があるか, start と end のような 1 語だけが違う, 前の側の
        名前が names にあれば True
    """
    # 数字と英字でない文字は, 同じでなければ組とみなさない
    words, rest = words_of(name), re.findall(r"[^\W_A-Za-z]+", name)
    behind = NEXT_WORD in words or NEXT_LETTERS in name
    for other in names:
        parted = words_of(other)
        apart = [pair for pair in zip(parted, words) if pair[0] != pair[1]]
        behind = behind or len(parted) == len(words) and len(apart) == 1 and (
            apart[0] in TURN_WORDS
            and re.findall(r"[^\W_A-Za-z]+", other) == rest
        ) or any(
            back in name and other == name.replace(back, front, 1)
            for front, back in TURN_LETTERS
        )

    return behind


def is_answer(name: str) -> bool:
    """
    はっきり正解と書いた名前かを返す関数

    Parameters
    ----------
    name: str
        配列か値の名前

    Returns
    ----------
    answer: bool
        target, label, y, gt などの語があれば True (動作の後で分かる値の名前は除く)
    """
    told = not {*ANSWER_WORDS}.isdisjoint(words_of(name)) or any(
        word in name for word in ANSWER_LETTERS
    )
    answer = told and not is_later(name)

    return answer


def is_run(name: str) -> bool:
    """
    何回目の記録かを表す番号の名前かを返す関数

    Parameters
    ----------
    name: str
        配列か値の名前

    Returns
    ----------
    run: bool
        episode, episode_index, traj_id, run_id などなら True. 長さや合計
        (episode_length など) は False
    """
    words = words_of(name)
    run = len(words) == 1 and words[0] in RUN_WORDS or (
        len(words) == 2 and words[0] in RUN_HEADS
        and words[1] in NUMBER_WORDS
    )

    return run


def is_counter(name: str) -> bool:
    """
    何回目の記録か, 何番目の行かを表す番号の名前かを返す関数

    Parameters
    ----------
    name: str
        配列か値の名前

    Returns
    ----------
    counter: bool
        is_run の名前か, index, frame_index などなら True. 課題の番号 (task_index)
        と時刻 (timestamp, step) は, 求めたいものを決めるのに使えるので False
    """
    words = words_of(name)
    counter = is_run(name) or len(words) == 1 and words[0] in ROW_NAMES or (
        len(words) == 2 and words[0] in ROW_HEADS
        and words[1] in NUMBER_WORDS
    )

    return counter


def lead_of(names: Iterable[str]) -> Optional[str]:
    """
    入力にする配列のうち, 先頭に並べるものの名前を返す関数

    Parameters
    ----------
    names: Iterable[str]
        入力にする配列の名前

    Returns
    ----------
    lead: Optional[str]
        1 つ目の名前. 記録の番号は, ほかに入力があれば飛ばす (無ければ None)
    """
    names = [*names]
    lead = next((name for name in names if not is_counter(name)), None) or (
        names[0] if names else None
    )

    return lead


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


def state_pairs(names: Iterable[str]) -> list[tuple[str, str]]:
    """
    次の時刻の状態と, 組になっている今の状態の配列の名前を返す関数

    Parameters
    ----------
    names: Iterable[str]
        1 件にそろう配列の名前

    Returns
    ----------
    pairs: list[tuple[str, str]]
        next_obs と obs のように, next を除くと同じ名前になる組 (次の報酬や終わりの
        印は除く)
    """
    names = [*names]
    now = {bare_name(name): name for name in names
           if bare_name(name) and not is_later(name)}
    found = [(name, now.get(bare_name(name))) for name in next_names(names)]
    pairs = [(name, state) for name, state in found if state is not None]

    return pairs


def bare_name(name: str) -> str:
    """
    次の時刻の語と, 書き方の違いを除いた名前を返す関数

    Parameters
    ----------
    name: str
        名前

    Returns
    ----------
    bare: str
        next の語と区切りの記号を除いて, 小文字にした名前 (番号と日本語は残す)
    """
    words = [word for word in re.findall(
        r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|[^A-Za-z]+", name
    ) if word.lower() != NEXT_WORD]
    bare = re.sub(r"[\s_./-]+", "", "".join(words)).lower()

    return bare


def action_choice(
    reading: dict, columns: Iterable[str] = ()
) -> Optional[dict]:
    """
    動作か次の状態を仮に求めるときの, 入力と正解にする配列を返す関数

    Parameters
    ----------
    reading: dict
        ML-EDA の guess_kinds の結果の, 読み方の 1 つ (named を足したもの)
    columns: Iterable[str] = ()
        1 件に 1 つの値なので, 表の列にした配列の名前

    Returns
    ----------
    choice: Optional[dict]
        target (動作の配列) と input (先に並べる入力の配列). はっきり正解と書いた名
        前の配列を ML-EDA が正解にしたか, 求めるのに使える配列が無ければ None. 次の
        状態や深度や, 相手が写真というだけで正解にした配列より, 動作を先にする. 動作
        の配列が 1 つに決まらず, 正解が名前で決まらないか, 次の状態になるときは, 次の
        状態と今の状態 (state_pairs の初めの組. 無ければ ML-EDA の決めた入力と正解)
        にする. それも無ければ None
    """
    target = action_of(dict.fromkeys([*reading["names"], *columns]))
    later = next_names(filter(None, [reading["target"]]))
    pairs = state_pairs(reading["names"]) if target is None and (
        later or not reading["named"]
    ) else []
    if pairs:
        choice = {"target": pairs[0][0], "input": pairs[0][1]}
        return choice
    if target is None and later and not is_later(reading["main"]):
        choice = {"target": later[0], "input": reading["main"]}
        return choice
    named = reading["named"] and is_answer(str(reading["target"]))
    given = [name for name in (reading["main"], *reading["names"])
             if name != target and not is_later(name)]
    choice = {"target": target, "input": lead_of(given)} if (
        target is not None and given and not named
    ) else None

    return choice
