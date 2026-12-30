# 役割「式で組み立てる」の答えの, 読み取りの入口. 4 つの欄に 1 行ずつ書いた
# 文を読み, 直す所か, ML-Found の compose に渡す config を返す. 画面が書いた行
# をその場で確かめるので, PyTorch を読まない
import functools
from typing import Any, Mapping, Optional, Union

from ml_quest.compose_aligned import aligned_formulas, uneven
from ml_quest.compose_check import (
    Checker, add_fault, check_reading, config_formula, used_names
)
from ml_quest.compose_crossed import note_crossed
from ml_quest.compose_draws import check_draws
from ml_quest.compose_file_axes import written_order
from ml_quest.compose_files import file_notes
from ml_quest.compose_fit import UNEVEN
from ml_quest.compose_kinds import kind_faults, kind_notes, settle_kinds
from ml_quest.compose_letters import (
    letter_faults, letter_notes, settle_letters
)
from ml_quest.compose_lines import (
    LAW_BUDGET, LAW_SIZE, Fault, Reading, read_formulas, read_names
)
from ml_quest.compose_ranged import ranged_config
from ml_quest.compose_repair import rewritten
from ml_quest.compose_row_names import TABLES, is_parted
from ml_quest.compose_rows import row_faults, row_notes, row_shapes
from ml_quest.compose_search import is_searched, search_config
from ml_quest.compose_shapes import Shapes
from ml_quest.compose_starts import starts_count
from ml_quest.compose_uses import check_uses
from ml_quest.formula_book import PROGRESS, Book
from ml_quest.formula_syntax import DRAWS, parse_formula, relation_of

# 求める値の学習率. 小さい学習率では途中で止まりやすい (円を詰める課題で, 0.005
# では 3 回のうち 2 回が止まり, 0.02 では 3 回とも最良に届いた). モデルに合う
# 0.001 では, 範囲の端まで動く前に学習が終わる
FOUND_RATE = 0.02


def read_compose(
    names: Optional[str], terms: Optional[str],
    measures: Optional[str] = None,
    data: Optional[Mapping[str, Optional[list]]] = None,
    traits: Optional[Mapping[str, Mapping]] = None,
    uses: Optional[str] = None, levels: Optional[Mapping[str, int]] = None
) -> Reading:
    """
    4 つの欄の文を読み, 直す所を確かめる関数

    Parameters
    ----------
    names: Optional[str]
        「式で使うもの」の答え
    terms: Optional[str]
        「小さくするものと、守る条件」の答え
    measures: Optional[str] = None
        「結果の確認に使う値」の答え
    data: Optional[Mapping[str, Optional[list]]] = None
        書かなくても式で使えるデータの名前から, 1 件の形 (決まっていなければ
        None)
    traits: Optional[Mapping[str, Mapping]] = None
        画像や配列の名前から, データを入れたときの形の記録 (data.shapes. 件ご
        とに形が違うことと, 複素数かを読む)
    uses: Optional[str] = None
        「学習の後に使う値」の答え
    levels: Optional[Mapping[str, int]] = None
        0 から離れた値の数の列の名前から, 大体の平均 (分からなければ None)

    Returns
    ----------
    reading: Reading
        読んだ行 (直す所は faults. 無ければ compose_config に渡せる. データの
        今の形とだけ合わない所は notes)
    """
    reading = Reading(heads=set(data or {}), graph={
        name: trait for name, trait in (traits or {}).items()
        if "per" in trait
    }, kinds={
        name: trait.get("names") or []
        for name, trait in (traits or {}).items()
    })
    read_names(names, reading)
    read_formulas(terms, "terms", reading)
    read_formulas(measures, "measures", reading)
    read_formulas(uses, "uses", reading)
    given, held = data or {}, traits or {}
    noted = check_rows(reading, given, held)

    # 前後の行の値は, 書き出した後はデータの列と同じ
    data = {**given, **row_shapes(reading.rows, given)}
    data = settle_letters(reading, data, held)
    traits = {**held, **{
        name: {"complex": True} for name, item in reading.rows.items()
        if held.get(item["data"], {}).get("complex")
    }}
    settle_kinds(reading, data, held)
    check_reading(reading, data, traits)
    check_uses(reading, data, traits, levels)
    check_draws(reading, data)
    note_crossed(reading, data)
    mark_aligned(reading, data, traits)
    if not reading.faults:
        reading.faults += letter_faults(reading, data) or kind_faults(reading)
        reading.notes = [] if reading.faults else [
            *reading.notes, *noted, *kind_notes(reading),
            *letter_notes(reading), *file_notes(reading, held)
        ]

    return reading


def mark_aligned(
    reading: Reading, data: Mapping[str, Optional[list]],
    traits: Mapping[str, Mapping]
) -> None:
    """
    軸の数だけが合わない行に, 軸の数をそろえた行を付ける関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の, 直した行を足す)
    data: Mapping[str, Optional[list]]
        入れたデータの名前から, 1 件の形
    traits: Mapping[str, Mapping]
        入れたデータの名前から, 入れたときの記録

    Returns
    ----------
    None
    """
    found = [fault for fault in reading.faults if UNEVEN in fault.message]
    if not found:
        return
    checker = Checker(reading, data, traits)
    fixed = {
        reading.lines[place, name]: rewritten(reading, place, name, text,
                                              formula)
        for (place, name, text), formula in aligned_formulas(
            Shapes(reading, data), functools.partial(uneven, checker)
        ).items()
    }
    for fault in found:
        fault.sure = fixed.get((fault.line, fault.text), "")


def check_rows(
    reading: Reading, data: Mapping[str, Optional[list]],
    traits: Mapping[str, dict]
) -> list[Fault]:
    """
    前後の行の値に名前を付ける行の直す所を足し, 確認を求める所を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所を faults に足す)
    data: Mapping[str, Optional[list]]
        入れたデータの名前から, 1 件の形
    traits: Mapping[str, dict]
        入れたデータの名前ごとの記録 (表では, 文字の列だけ)

    Returns
    ----------
    notes: list[Fault]
        確認を求める所 (直す所があれば空)
    """
    # 写真や音のデータでは, 表の列でない, 1 件の中身の記録がある. 表の記録は, 文字
    # の列だけにあり, どれも表の列
    filed = not reading.graph and any(
        "column" not in trait for trait in traits.values()
    )
    faults = row_faults(reading.rows, data, traits, filed)
    for fault in faults:
        add_fault(reading, "names", *fault)
    notes = [] if faults else [
        Fault("names", *reading.lines["names", note.name], note.message)
        for note in row_notes(reading.rows, data, traits)
    ]

    return notes


def law_config(law: dict) -> dict:
    """
    形から探す式の行に, 書いていない決まりを足す関数

    書き出した後で, 長さと試す式の数を config から変えられるように, 書かなかった
    ときの値もそのまま並べる

    Parameters
    ----------
    law: dict
        読んだ行の models の 1 つ (inputs と formula)

    Returns
    ----------
    config: dict
        ML-Found の models の 1 つ
    """
    written = law["formula"] if isinstance(law["formula"], dict) else {}
    config = {"inputs": law["inputs"], "formula": {
        "size": LAW_SIZE, "budget": LAW_BUDGET, **written
    }}

    return config


def has_learner(reading: Reading) -> bool:
    """
    学習するモデルのある課題かを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    learned: bool
        学習しないモデルと, ほかのモデルに付いていくモデルのほかに, モデルがある
        なら True
    """
    learned = any(
        not any(model.get(key) for key in ("frozen", "follows", "of"))
        for model in reading.models.values()
    )

    return learned


def balanced_names(reading: Reading, written: bool = False) -> list[str]:
    """
    ML-Found が重みを自動で決める条件の名前を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    written: bool = False
        条件に重みを書いたために自動で決まらない課題でも, 名前を返すか (書い
        た重みを消せば, 自動で決まる)

    Returns
    ----------
    names: list[str]
        範囲から点を引き, 1 つの合計でモデルを学習する課題の, = の条件. ほかの
        課題と, = の条件が 1 つだけの課題では空
    """
    names = [
        name for name, item in reading.terms.items()
        if relation_of(parse_formula(item["formula"], reading.models)) == "=="
    ]
    special = (
        is_searched(reading) or reading.sequences
        or any("moves" in item for item in reading.terms.values())
    )
    if not (reading.places and has_learner(reading)) or special or (
        len(names) < 2
    ):
        return []
    if not written and any("weight" in reading.terms[name] for name in names):
        return []

    return names


def is_held(reading: Reading) -> bool:
    """
    守る条件の強さを, ML-Found が学習しながら決める課題かを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)

    Returns
    ----------
    held: bool
        小さくする式と守る条件を一緒に書いた課題なら True. 値だけを求める課題は,
        呼ぶ側が先に除く (強さを学習の前に決める). 条件によっては, 強さを変えず
        に学習する (1 件ごとにデータと等しくする条件など)
    """
    trees = [parse_formula(item["formula"], reading.models)
             for item in reading.terms.values()]
    mixed = len({relation_of(tree) is None for tree in trees}) == 2
    if not mixed or is_searched(reading) or reading.sequences:
        return False

    # stop を使う課題では, 式の合計が良さを表さない
    book = Shapes(reading, {}).book
    held = not any("stop" in used_names(tree, book) for tree in trees)

    return held


def can_stop_early(reading: Reading, batched: bool) -> bool:
    """
    良くならなくなったら, 学習を途中で終えてよい課題かを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    batched: bool
        データを小分けに渡すか (毎回全ての行を使うか, データが無ければ False)

    Returns
    ----------
    able: bool
        値だけを直接求め, 小さくする式の合計がいつも答えの良さを表す課題なら
        True. 次の課題は, 値が止まって見えた後に良くなるので, 最後まで続ける.
        守る条件のある課題 (条件を守らせる強さが後から上がる), 学習の進み具合で
        式が変わる課題, 式ごとに動かすものを分けた課題と stop を使う課題 (合計
        が良さを表さない), 乱数を引く課題とデータを小分けに渡す課題 (学習率が
        下がるまで値が揺れる)
    """
    direct = bool(reading.unknowns) and not (
        reading.models or reading.places or reading.sequences or batched
    )
    if not direct or is_searched(reading):
        return False
    trees = [parse_formula(item["formula"], reading.models)
             for item in reading.terms.values()]
    split = any("moves" in item for item in reading.terms.values())
    if split or any(map(relation_of, trees)):
        return False

    # 1 度だけ引いて使い続ける乱数 (「:」の行) は値を揺らさないので, たどらない
    book = Book(reading.models, reading.values, reading.loops)
    used = set().union(*(used_names(tree, book) for tree in trees))
    able = used.isdisjoint({"stop", PROGRESS, *DRAWS})

    return able


def term_config(item: Mapping[str, Any]) -> dict:
    """
    読んだ式 1 つを, ML-Found の config の形にする関数

    Parameters
    ----------
    item: Mapping[str, Any]
        読んだ式 (formula と, 書いてあれば weight, moves)

    Returns
    ----------
    term: dict
        config の terms の 1 つ. ML-Found は, weight の無い条件の強さを自動で決
        め, 書いた条件は (1 と書いても) その重みのまま学習するので, 書いていな
        い重みは書き出さない
    """
    term = {**item, "formula": config_formula(item["formula"])}

    return term


def has_own_rate(reading: Reading) -> bool:
    """
    求める値の学習率を, モデルの学習率と分けて書く課題かを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)

    Returns
    ----------
    own: bool
        モデルと求める値の両方を, 少しずつ動かして学習するか. 求める値だけの課
        題では, optimizer の学習率が求める値の学習率になる
    """
    own = bool(reading.unknowns and reading.models) and not (
        reading.law or is_searched(reading)
    )

    return own


def use_config(reading: Reading, item: Mapping[str, Any]) -> dict:
    """
    学習の後に使う値 1 つを, ML-Found の config の形にする関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    item: Mapping[str, Any]
        使う値の設定

    Returns
    ----------
    config: dict
        式を config の書き方にした設定. グラフを 1 枚ずつ学習する課題では, 新しい
        グラフの答えを並べる表の名前 (table) も
    """
    config = {key: [beside_config(reading, text) for text in value]
              if key == "beside" else config_formula(value)
              if key == "formula" else value for key, value in item.items()}
    config.update(ranged_config(reading, item["formula"]))
    if is_parted(reading) and item.get("rows"):
        config["table"] = TABLES[item["rows"]]

    return config


def beside_config(reading: Reading, text: str) -> Union[str, dict]:
    """
    使う値の横に並べる値 1 つを, ML-Found の config の形にする関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    text: str
        並べる値の式

    Returns
    ----------
    config: Union[str, dict]
        式. 範囲全体の図にした式なら, formula (式) と written (書き換える前の式)
    """
    formula = config_formula(text)
    written = ranged_config(reading, text).get("written")
    config = formula if written is None else {
        "formula": formula, "written": written
    }

    return config


def compose_config(reading: Reading, restart: bool = False) -> dict:
    """
    読んだ行を, ML-Found の config の compose の形にする関数

    Parameters
    ----------
    reading: Reading
        read_compose の結果 (直す所の無いもの)
    restart: bool = False
        始めの値を何通りも試せる課題か. True なら, 書いていなくても starts を
        1 と書き出す (実験ごとに変える所を見つけられるように)

    Returns
    ----------
    config: dict
        places, constants, unknowns, sequences, models, values, loops,
        terms, measures, uses, best, search, starts, unknown_lr のうち, 使う
        もの
    """
    count = starts_count(reading)
    config: dict[str, Any] = {
        "places": {name: reading.places[name]
                   for name in written_order(reading, {}, reading.places)},
        "constants": {name: config_formula(item) if isinstance(item, str)
                      else item for name, item in reading.constants.items()},
        "unknowns": reading.unknowns, "sequences": reading.sequences,
        "models": {name: law_config(item) if "formula" in item else item
                   for name, item in reading.models.items()},
        "values": {name: config_formula(text)
                   for name, text in reading.values.items()},
        "loops": {
            name: {"steps": loop["steps"], "state": {
                state: {key: config_formula(text)
                        for key, text in item.items()}
                for state, item in loop["state"].items()
            }} for name, loop in reading.loops.items()
        },
        "terms": {name: term_config(item)
                  for name, item in reading.terms.items()},
        "measures": {
            name: {**item, "formula": config_formula(item["formula"])}
            for name, item in reading.measures.items()
        },
        "uses": {name: use_config(reading, item)
                 for name, item in reading.uses.items()},
        "best": reading.best, "search": search_config(reading),
        "starts": count if restart or count > 1 else None,
        "unknown_lr": FOUND_RATE if has_own_rate(reading) else None
    }
    config = {name: part for name, part in config.items() if part}

    return config
