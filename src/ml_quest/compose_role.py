# 役割「式で組み立てる」の答えと, 問題の設定のほかの部分とのつなぎ. 入れたデ
# ータから式で使える名前を作り, 4 つの欄の直す所と, 要約の文を返す
import ast
import functools
import pickle
import re
from dataclasses import dataclass, field, replace
from typing import Any, Optional, Sequence

from ml_quest.compose_check import UNEVEN_PARTS, movable_parts
from ml_quest.compose_drafts import placed_kind
from ml_quest.compose_fit import (
    ALIGN_HINT, EMPTY_HINT, PARTLY_HINT, SINGLE_HINT, index_message
)
from ml_quest.compose_joined import joins_rows
from ml_quest.compose_language import talk_columns, talk_fronts, text_uses
from ml_quest.compose_laws import splits_rows
from ml_quest.compose_letters import letter_shapes, token_step
from ml_quest.compose_lines import (
    FIELDS, Fault, Reading, is_language_row
)
from ml_quest.compose_names import (
    BESIDE_NAME, CONTENT_NAMES, TARGET_NAME, TEXT_NAME, column_names,
    content_names, is_one_network, kind_columns
)
from ml_quest.compose_reasons import unbundled_reasons
from ml_quest.compose_rows import next_hint, row_shapes
from ml_quest.compose_search import is_searched, skipped_message
from ml_quest.compose_shapes import OUTSIDE, Shapes, read_data
from ml_quest.compose_sure import read_written
from ml_quest.compose_uneven_rows import uneven_rows
from ml_quest.compose_uses import use_kinds
from ml_quest.compose_voxels import FIXED
from ml_quest.demonstrations import unstopped_rows
from ml_quest.form import COMPOSE
from ml_quest.formula_syntax import FormulaError, parse_formula, relation_of
from ml_quest.problem import (
    active_value, content_kind_of, demonstrations_of, get_value, held_input,
    reading_options
)
from ml_quest.questions import PART

# 写真や音などのファイルのフォルダを読んだ表の, 1 件ごとのファイルの場所の列
PLACE = "path"

# 欄の名前から, 問いの識別子
COMPOSE_KEYS = {name: f"{PART}.compose.{name}" for name in FIELDS}

# 手元のデータの場所の問いの識別子
SOURCE_KEY = "data.source"

# 読んだ式を残しておく件数. 画面は答えを 1 つ変えるたびに, 確認と問いの一覧で同
# じ式を何度も読む. 段に分けた問題では, 段ごとの式を順に読む
READINGS_KEPT = 16

# 名前が無いと伝える文に足す, データを使うときの案内
DATA_HINT = ("手元のデータの名前なら、「手元のデータはどこにありますか」に、先"
             "にデータを入れてください。")

# 学ぶものを書いた行の目印
LEARNED_WORDS = re.compile("求め|モデル")

# 名前が無いと伝える文 (名前の後に, 似た名前か, 使える名前の一覧が続く)
UNKNOWN_NAME = re.compile(
    r"(\w+) という名前がありません。((?:近い|使える)名前|名前の代わり|$)"
)


# データの今の形と合わないことを伝える文に足す, 式を直さなくてよい場合
FIT_HINT = ("データの分析で形を変えて合わせるなら ({step}など)、式はこのままで"
            "構いません。合わせないなら、")
STOP_HINT = "直さないと、学習の始めに止まります。"
LOST_HINT = "直さないと、この値を使わずに学習するか、学習の始めに止まります。"
PART_HINT = "直さないと、画像の上の方だけで学習します。"

# モデルの大きさをデータの形から決めた課題で, 前処理で形を変えるときにすること
# (書き出し直しても, 前に書いた定義は残る)
RESIZE_HINT = (
    "前処理で形を変えるなら、書き出したプロジェクトの models の中の定義を消し、"
    "問題の設定で、モデルの行に、変えた後の大きさを数で書いて、書き出し直してくだ"
    "さい。"
)


def bundled_uses(problem: dict, reading: Reading) -> list[str]:
    """
    学習の後に使う値のうち, 推論パッケージにできるものを返す関数

    新しいデータ, 座標, 乱数から計算する値だけが, 学習の後も計算し直せる. 求めた
    半径そのもののように, 1 つに決まった値は, 学習の結果で見る. 文か言語モデルを
    途中の量を通してでも使う値は, 読むときに直す所になるので, ここには残らない

    Parameters
    ----------
    problem: dict
        書いた式から組み立てる問題の設定
    reading: Reading
        読んだ行

    Returns
    ----------
    names: list[str]
        使う値の名前 (直す所が残る間は, 何から計算する値かが分からないので, 学
        習するモデルのある課題では全て. 文を学ぶ課題では, 文を使う値を断ってい
        ることがあるので空)
    """
    if reading.faults:
        known = reading.models and not reading.sequences
        return [*reading.uses] if known else []
    names = [name for name, kind in use_kinds(
        reading, read_shapes(problem, reading)
    ).items() if kind not in ("", FIXED)]

    return names


def unbundled_lines(problem: dict, reading: Reading) -> list[str]:
    """
    学習の後に使う値のうち, 推論パッケージにならないものと理由の文を並べる関数

    Parameters
    ----------
    problem: dict
        書いた式から組み立てる問題の設定
    reading: Reading
        読んだ行

    Returns
    ----------
    lines: list[str]
        画面と, 学習の終わりに出す文 (どれも推論パッケージになるか, 直す所が残
        る間は空)
    """
    lines = [] if reading.faults else unbundled_reasons(
        reading, read_shapes(problem, reading)
    )

    return lines


def has_only_answers(problem: dict, reading: Reading) -> bool:
    """
    学習の後に使う値が, 1 つに決まった値だけかを返す関数

    Parameters
    ----------
    problem: dict
        書いた式から組み立てる問題の設定
    reading: Reading
        読んだ行

    Returns
    ----------
    only: bool
        使う値があり, どれも新しいデータ, 座標, 乱数を使わないなら True (直す所
        が残る間は False)
    """
    only = bool(reading.uses) and not reading.faults and all(
        kind == FIXED for kind in use_kinds(
            reading, read_shapes(problem, reading)
        ).values()
    )

    return only


def is_composed(problem: dict) -> bool:
    """
    書いた式から学習のコードを組み立てる問題かを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    composed: bool
        機械学習を使い, テンプレートが「式で組み立てる」か
    """
    composed = active_value(problem, f"{PART}.role") == COMPOSE

    return composed


def data_columns(problem: dict) -> dict[str, str]:
    """
    入れた表の, 式で使う名前から列の名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    columns: dict[str, str]
        式で使う名前から, 列の名前
    """
    columns = column_names(get_value(problem, "information.columns"))

    return columns


def data_traits(problem: dict) -> dict[str, dict]:
    """
    入れたデータの, データを入れたときに残した 1 件の形の記録を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    traits: dict[str, dict]
        式で使う名前から, content_shapes の記録 (文か, 記録の無い前の問題の設定で
        は空. 表では文字の列だけ)
    """
    traits, kind = get_value(problem, "data.shapes"), content_kind_of(problem)
    if not isinstance(traits, dict) or kind == "text":
        return {}
    if kind is None:
        # 使えるデータの列を減らすと, 式での名前が変わることがある
        traits = kind_columns(get_value(problem, "information.columns"),
                              traits)

    return traits


def data_levels(problem: dict) -> Optional[dict[str, int]]:
    """
    入れたデータの, 0 から離れた値の数の列の, 大体の平均を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    levels: Optional[dict[str, int]]
        式で使う名前から, 大体の平均 (0 に近い列は入らない. 記録の無い前の問題の
        設定では None)
    """
    held = get_value(problem, "data.levels")
    if not isinstance(held, dict):
        return None
    columns = file_columns(problem) if content_kind_of(problem) else (
        column_names(get_value(problem, "information.columns"))
    )
    levels = {name: held[column] for name, column in columns.items()
              if column in held}

    return levels


def written_split(problem: dict) -> Optional[dict]:
    """
    書き出しで使う, 入れたデータに書いてある分け方を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    split: Optional[dict]
        given_split の記録 (書いていないか, 分け方の無いグラフがあれば None. ML-
        EDA は, グラフを 1 枚ずつ除いて書き出せない)
    """
    split = get_value(problem, "data.split")
    if split and split.get("lacking") and content_kind_of(problem) == "graph":
        return None

    return split


def data_shapes(problem: dict) -> dict[str, Optional[list]]:
    """
    入れたデータの, 式で使える名前と 1 件の形を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    shapes: dict[str, Optional[list]]
        名前から 1 件の形 (表の列は 1 列. 件ごとに違うか, 分からないものは
        None. データを入れていなければ空)
    """
    if not get_value(problem, "data.source"):
        return {}
    traits = data_traits(problem)
    names = content_names(content_kind_of(problem), traits)
    shapes: dict[str, Optional[list]] = {
        name: traits.get(name, {}).get("shape") for name in names
    }
    if not names:
        shapes = {name: [1] for name in data_columns(problem)}

    return shapes


def read_shapes(problem: dict, reading: Reading) -> dict:
    """
    データと, 前後の行の値に付けた名前の, 1 件の形を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    reading: Reading
        読んだ行

    Returns
    ----------
    shapes: dict
        data_shapes の結果に, 前後の行の値と, 文のモデルに渡す所の名前を足したも
        の
    """
    given = data_shapes(problem)
    shapes = {**given, **row_shapes(reading.rows, given),
              **letter_shapes(reading)}

    return shapes


def place_column(problem: dict) -> str:
    """
    写真や音のあるデータの, 1 件ごとのファイルの場所の列を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    column: str
        ML-EDA が読んだ表の列の名前 (実演の記録では 1 台目のカメラの列)
    """
    cameras = demonstrations_of(problem).get("cameras")
    column = cameras[0] if cameras else PLACE

    return column


def file_columns(problem: dict) -> dict[str, str]:
    """
    写真や音のあるデータの, 式で使う名前から, 表の列の名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    columns: dict[str, str]
        名前から, 列の名前 (1 件の中身と, 何列かをまとめた名前は入らない)
    """
    columns = {name: trait["column"]
               for name, trait in data_traits(problem).items()
               if "column" in trait}

    return columns


def used_rows(reading: Reading, names: list[str]) -> dict[str, dict]:
    """
    式で使う, 前後の行の値に付けた名前だけを選ぶ関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    names: list[str]
        式で使うデータの名前 (used_data の結果)

    Returns
    ----------
    rows: dict[str, dict]
        reading.rows のうち, 式で使うもの
    """
    rows = {name: item for name, item in reading.rows.items()
            if name in names}

    return rows


def read_composed(problem: dict, names: Sequence[str] = ()) -> Reading:
    """
    4 つの欄の答えを読み, 直す所を確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)
    names: Sequence[str] = ()
        データを入れる前に, 入れるデータにあるとみなす名前 (waiting_names の結果.
        どれも 1 件に 1 つの数として読む)

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    texts = {name: active_value(problem, key)
             for name, key in COMPOSE_KEYS.items()}
    given = {
        "data": data_shapes(problem) or {name: [1] for name in names},
        "traits": data_traits(problem),
        "levels": data_levels(problem),
        **{name: text if isinstance(text, str) else None
           for name, text in texts.items()}
    }
    reading = pickle.loads(packed_reading(Answers(repr(given), given)))

    return reading


@dataclass(frozen=True)
class Answers:
    # 式を読むのに使う全ての値と, それを書き出した文. 文が同じなら, 同じ答えとし
    # て扱う (値は辞書なので, そのままでは比べる鍵にできない)
    text: str
    given: dict[str, Any] = field(compare=False)


@functools.lru_cache(maxsize=READINGS_KEPT)
def packed_reading(answers: Answers) -> bytes:
    """
    答えを読んだ結果を, 書き換えられない形で返す関数

    同じ答えなら, 前に読んだ結果を返す. 読んだ行は config を作る所などにそのまま
    渡るので, 呼び出した側が書き換えても残した結果が変わらないように, バイト列に
    して残す

    Parameters
    ----------
    answers: Answers
        読むのに使う値

    Returns
    ----------
    packed: bytes
        read_written の結果を pickle にしたもの
    """
    known = {name: value for name, value in answers.given.items()
             if name not in COMPOSE_KEYS}
    packed = pickle.dumps(read_written(
        {name: answers.given[name] for name in COMPOSE_KEYS}, **known
    ))

    return packed


def unneeded_keys(problem: dict) -> tuple[str, ...]:
    """
    計算だけの課題で, 答えなくてよくなる問いの識別子を返す関数

    最短経路や乱数で値段を出す計算のように, 書いた計算の答えだけを見る課題に
    は, 小さくするものも, 比べる相手も無い

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    keys: tuple[str, ...]
        問いの識別子 (計算だけの課題でなければ空)
    """
    if not is_composed(problem) or active_value(
        problem, COMPOSE_KEYS["terms"]
    ):
        return ()
    reading = read_composed(problem)

    # 求める値かモデルの行を読めなかっただけの課題は, 計算だけとはみなさない
    lost = any(fault.field == "names" and LEARNED_WORDS.search(fault.text)
               for fault in reading.faults)
    keys = (COMPOSE_KEYS["terms"], f"{PART}.baseline") if (
        reading.calculated and not lost
    ) else ()

    return keys


def needed_keys(problem: dict) -> tuple[str, ...]:
    """
    手元のデータを読む式を書いた課題で, 必ず答える問いの識別子を返す関数

    表の列を読む行 (文, 会話, 前後の行の値) か, 画像などのデータの名前があれば,
    データを入れるまで書き出せない. 表の列の名前だけを書いた式は, 書き間違いと
    見分けられないので, 必ず答える問いにしない

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    keys: tuple[str, ...]
        問いの識別子 (データを読む式と分からなければ空)
    """
    if not is_composed(problem):
        return ()
    reading = read_composed(problem)
    contents = set(read_data(reading, CONTENT_NAMES.values()))
    keys = (SOURCE_KEY,) if (
        reading.sequences or reading.rows or contents - set(reading.defined)
    ) else ()

    return keys


def waiting_names(problem: dict) -> list[str]:
    """
    データを入れるまで有るかを確かめられない, 式に書いた名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    names: list[str]
        入れるデータの名前とみなすもの (データを入れたか, 書き間違いと見分けら
        れない課題なら空)
    """
    if get_value(problem, SOURCE_KEY) or not needed_keys(problem):
        return []
    reading = read_composed(problem)
    drafted = placed_kind({name: get_value(problem, key) for name, key
                           in COMPOSE_KEYS.items()}) is not None
    if not (reading.sequences or reading.rows or drafted):
        return []
    names = [*text_uses(reading)]
    for item in reading.rows.values():
        names += [item["data"], *item["by"], *filter(None, [item["time"]])]
    names = list(dict.fromkeys(names))

    # 式ごとに, 知らない名前の初めの 1 つだけが分かるので, 増えなくなるまで読み
    # 直す. 書いた名前に近い名前は, 手を入れていない例でなければ, 書き間違いなの
    # で直す所に残す
    labels = ("使える名前", "近い名前") if drafted else ("使える名前",)
    while True:
        found = [UNKNOWN_NAME.search(fault.message)
                 for fault in read_composed(problem, names).faults]
        added = [name.group(1) for name in found
                 if name and name.group(2) in labels
                 and name.group(1) not in names]
        if not added:
            break
        names += dict.fromkeys(added)

    return names


def compose_faults(problem: dict) -> list[tuple[str, str]]:
    """
    4 つの欄の直す所を, 画面の文で返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    faults: list[tuple[str, str]]
        問いの識別子と文 (直す所が無ければ空). 答えていない欄は, 答えの抜け
        の確認が伝えるので除く. 入れるデータの名前が無いことも, データを入れる
        前は除く (することはデータを入れることだけで, 書いた行は間違っていない
        ため)
    """
    reading = read_composed(problem, waiting_names(problem))
    given, columns = bool(get_value(problem, SOURCE_KEY)), data_columns(
        problem
    )

    # 写真や音のあるデータでは, 1 件の中身の名前 (並びの初め) を例に使う
    names = [*columns] if content_kind_of(problem) not in CONTENT_NAMES else (
        [*reversed(data_shapes(problem))]
    )
    faults = [
        (COMPOSE_KEYS[fault.field], fault.sentence + (
            next_hint(unknown_name(fault), names, data_traits(problem))
            or name_hint(fault, given)
        ) + column_hint(fault, columns))
        for fault in reading.faults
        if active_value(problem, COMPOSE_KEYS[fault.field])
    ]

    return faults


def compose_notes(problem: dict) -> list[tuple[str, str]]:
    """
    4 つの欄の, 書いたとおりでよいかの確認を求める所と, 入れたデータの今の形と
    合わない所を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    notes: list[tuple[str, str]]
        問いの識別子と文 (直す所が残る間は空)
    """
    reading = read_composed(problem)
    # 種類の違うファイルの組では, 件と相手の両方の手順
    kinds = [content_kind_of(problem), *(
        trait["kind"] for trait in data_traits(problem).values()
        if "main_kind" in trait
    )]
    step = "か".join(filter(None, dict.fromkeys(
        movable_step(CONTENT_NAMES.get(kind)) for kind in kinds
    )))
    notes = [] if reading.faults else [
        *((COMPOSE_KEYS[note.field], note.sentence)
          for note in [*reading.notes, *unstopped_notes(problem, reading)]),
        *((COMPOSE_KEYS[note.field], unfit_sentence(note, step))
          for note in reading.unfit)
    ]

    return notes


def unstopped_notes(problem: dict, reading: Reading) -> list[Fault]:
    """
    実演の最後の行の操作を繰り返す行のうち, 最後の操作が 0 に近くない記録で, 確認
    を求める所を返す関数

    操作が速さや動かす量だと, 繰り返した行は, 止まらずに動き続ける見本になる. 学習
    は終わり, 誤差も小さいので, 結果からは気付けない

    Parameters
    ----------
    problem: dict
        問題の設定
    reading: Reading
        読んだ行 (直す所の無いもの)

    Returns
    ----------
    notes: list[Fault]
        確認を求める所 (実演の記録を入れていないか, 操作が次に向かう場所だと値か
        ら分かる記録では空)
    """
    found: dict[tuple[int, str], list[str]] = {}
    for name in unstopped_rows(problem, reading.rows, data_columns(problem)):
        found.setdefault(reading.lines["names", name], []).append(
            reading.rows[name]["data"]
        )
    notes = [Fault("names", *row, (
        f"実演の最後の行の {'、'.join(sources)} が、0 に近くありません。操作が向"
        "かう位置や角度なら、このままで正しいです。速さや動かす量なら、止まらずに"
        "動き続けることを学ぶので、「, 足りない行は端の値」を消してください (先の"
        "行が足りない行は、学習に使いません)。"
    )) for row, sources in found.items()]

    return notes


def movable_step(name: Optional[str]) -> str:
    """
    データの形を変える, データの分析の手順の名前を返す関数

    Parameters
    ----------
    name: Optional[str]
        データの名前 (画像, 音声, 点の集まりのほかは, 形を変える手順が無い)

    Returns
    ----------
    step: str
        手順の名前 (無ければ空)
    """
    step = UNEVEN_PARTS[name][1][0] if name in UNEVEN_PARTS else ""

    return step


def movable_shapes(problem: dict, reading: Reading) -> dict[str, list]:
    """
    モデルの大きさを決めた形のうち, データの分析の手順で変えられるものを返す
    関数

    Parameters
    ----------
    problem: dict
        問題の設定
    reading: Reading
        読んだ行

    Returns
    ----------
    shapes: dict[str, list]
        データの名前から, 1 件の形
    """
    parts = movable_parts(reading.measured, data_traits(problem))
    shapes = {name: reading.measured[name] for name in parts}

    return shapes


def unfit_sentence(note: Fault, step: str) -> str:
    """
    入れたデータの今の形と合わない所を, 式を直さなくてよい場合と, 直す場合に
    分けて伝える文を作る関数

    Parameters
    ----------
    note: Fault
        合わない所
    step: str
        形を変える, データの分析の手順の名前

    Returns
    ----------
    sentence: str
        画面に出す文
    """
    # 直し方は, 直さなくてよい場合より後ろに置く (先に「そろえてください」と
    # 言ってから「このままで構いません」と続けると, 逆のことを言ってしまう)
    message, repair = note.message, "式を直してください。"
    if note.example:
        repair = f"「{note.example}」のように直してください。"
    elif message.endswith(SINGLE_HINT):
        repair = SINGLE_HINT
    for hint in (ALIGN_HINT, SINGLE_HINT):
        message = message.removesuffix(hint)
    result = LOST_HINT if EMPTY_HINT in message else (
        PART_HINT if message.endswith(PARTLY_HINT) else STOP_HINT
    )
    told = replace(note, example="", message=(
        f"{message}{FIT_HINT.format(step=step)}{repair}{result}"
    ))
    sentence = told.sentence

    return sentence


def unknown_name(fault: Fault) -> str:
    """
    名前が無いと伝える文から, その名前を取り出す関数

    Parameters
    ----------
    fault: Fault
        直す所

    Returns
    ----------
    name: str
        書いてあった名前 (名前が無いこと以外の直す所なら空)
    """
    found = UNKNOWN_NAME.search(fault.message)
    name = found.group(1) if found else ""

    return name


def name_hint(fault: Fault, given: bool) -> str:
    """
    名前が無いと伝える文の後に足す, 名前を使えるようにする方法を返す関数

    Parameters
    ----------
    fault: Fault
        直す所
    given: bool
        手元のデータを入れたか

    Returns
    ----------
    hint: str
        画面の文 (名前が無いこと以外の直す所なら空)
    """
    found = UNKNOWN_NAME.search(fault.message)
    if found is None:
        return ""

    # 近い名前か, 直した行の例があれば, 書き間違いなので行を足すように勧めない.
    # データを入れた後の target などは, 入れていないデータの名前なので勧めない.
    # 文と会話の行に書くのは表の列なので, 数や式の行を足しても直らない
    name, label = found.groups()
    missing = given and name in (*CONTENT_NAMES.values(), TARGET_NAME)
    row = ("「式で使うもの」に、この名前の行を足してください。決まった値なら"
           f"「{name}: 3, 5, 8」、式で計算する量なら「{name} = 2 * pi」のように"
           "書きます。" if (
               label == "使える名前" and not fault.example and not missing
               and not (fault.field == "names" and is_language_row(fault.text))
           ) else "")
    hint = row + ("" if given else DATA_HINT)

    return hint


def column_hint(fault: Fault, columns: dict[str, str]) -> str:
    """
    「文」の行に列の名前を表のとおりに書いたときに足す, 式での名前を返す関数

    空白や記号のある列は, 式では別の名前になる. そのまま書いた行は読めないの
    に, 書き方の説明だけでは, 何を直すのかが分からない

    Parameters
    ----------
    fault: Fault
        直す所
    columns: dict[str, str]
        式で使う名前から, 列の名前

    Returns
    ----------
    hint: str
        画面の文 (名前の変わる列を書いていなければ空)
    """
    if fault.field != "names" or not is_language_row(fault.text):
        return ""
    renamed = [f"「{column}」は {name}" for name, column in columns.items()
               if name != column and column in fault.text]
    hint = (
        f"空白や記号のある列は、式で使う名前で書きます。{'、'.join(renamed)} "
        "と書いてください。" if renamed else ""
    )

    return hint


def written_columns(problem: dict) -> list[str]:
    """
    書いた式で, 文か会話として使う列の名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    names: list[str]
        表の列の名前 (式で組み立てない問題と, 「文」と「会話」の行が無い問題
        では空)
    """
    if not is_composed(problem):
        return []
    columns = data_columns(problem)
    used = read_composed(problem).text_columns
    names = [columns[name] for name in used if name in columns]

    return names


def joined_columns(problem: dict) -> list[str]:
    """
    書いた式で, つないで 1 つの問いにする列の名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    names: list[str]
        表の列の名前 (式で組み立てない問題と, つなぐ列の無い問題では空)
    """
    if not is_composed(problem):
        return []
    columns = data_columns(problem)
    names = [columns[name] for joined in read_composed(problem).joints.values()
             for name in joined if name in columns]

    return names


def talking_columns(problem: dict) -> list[str]:
    """
    書いた式で, 会話として使う列の名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    names: list[str]
        表の列の名前 (式で組み立てない問題と, 「会話」の行が無い問題では空)
    """
    if not is_composed(problem):
        return []
    columns = data_columns(problem)
    names = [columns[name] for name in talk_columns(read_composed(problem))
             if name in columns]

    return names


def talking_fronts(problem: dict) -> dict[str, Optional[str]]:
    """
    書いた式で会話を学ぶ列ごとの, 途中までの発言の入った列を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    fronts: dict[str, Optional[str]]
        assistant の発言を正解にする, 表の列の名前から, その前に付ける列の名
        前 (1 つの列に会話の全体があれば None). 表に無い列を使う行は除く
    """
    if not is_composed(problem):
        return {}
    columns = data_columns(problem)
    fronts = {
        columns[answer]: columns.get(front)
        for answer, front in talk_fronts(read_composed(problem)).items()
        if answer in columns and (front is None or front in columns)
    }

    return fronts


def loading_options(problem: dict) -> Any:
    """
    入れたデータの読み込みの設定に, 文字のまま読む列と, 前に読んだときの先頭の入力
    を足して返す関数

    文として学ぶ列を普通に読むと, 「001」は 1 に, 「None」と書いた答えは欠損
    になり, 書いてある文字を学べない. 先頭の入力は held_input を参照

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    options: Any
        reading_options の値 (足すものがあれば, as_written と input を足した辞書)
    """
    options, columns = reading_options(problem), written_columns(problem)
    held = held_input(problem)
    if held:
        options = {**(options if isinstance(options, dict) else {}), **held}
    if columns:
        options = {**(options if isinstance(options, dict) else {}),
                   "as_written": columns}

    return options


def used_data(problem: dict, reading: Reading) -> list[str]:
    """
    式とモデルが使う, データの名前を返す関数

    画面は, 欄を書いている途中の問題にもデータが要るかを聞く. 直す所のある
    式で止めると, 答えを保存した問題を画面で開けなくなるので, 読めない式は
    飛ばす (直す所を伝えるのは compose_faults)

    Parameters
    ----------
    problem: dict
        問題の設定
    reading: Reading
        読んだ行 (直す所があってもよい)

    Returns
    ----------
    names: list[str]
        データの名前と, 前後の行の値に付けた名前 (使わなければ空)
    """
    names = read_data(reading, read_shapes(problem, reading))

    return names


def paired_names(problem: dict, names: list[str]) -> dict[str, str]:
    """
    式で使うデータのうち, 画像や音声と組にした配列の, 入力データの名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    names: list[str]
        式で使うデータの名前

    Returns
    ----------
    paired: dict[str, str]
        式の名前から, データセットの入力データの名前 (無ければ空)
    """
    traits = data_traits(problem)
    paired = {name: traits[name]["material"] for name in names
              if "material" in traits.get(name, {})}

    return paired


def beside_columns(
    problem: dict, names: list[str]
) -> dict[str, list[str]]:
    """
    式で使うデータのうち, 画像や音声と一緒に置いた表の列を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    names: list[str]
        式で使うデータの名前

    Returns
    ----------
    columns: dict[str, list[str]]
        式の名前から, 表の列の名前の並び (ふつうは 1 列. ロボットの実演の記録の
        状態と操作は何列も. 無ければ空)
    """
    traits = data_traits(problem)
    columns = {
        name: list(traits[name].get("columns") or [traits[name]["column"]])
        for name in names if traits.get(name, {}).get("beside")
    }

    return columns


def is_target_array(problem: dict, name: str) -> bool:
    """
    式で使うデータの名前が, 正解の配列を指すかを返す関数

    target という名前の, 1 件に 1 つの数の列は, ほかの列と同じに使う

    Parameters
    ----------
    problem: dict
        問題の設定
    name: str
        式で使うデータの名前

    Returns
    ----------
    found: bool
        正解の配列なら True
    """
    trait = data_traits(problem).get(name, {})
    found = name == TARGET_NAME and "beside" not in trait and (
        content_kind_of(problem) in CONTENT_NAMES
    )

    return found


def letter_materials(
    problem: dict, reading: Reading, names: list[str]
) -> dict[str, dict]:
    """
    文のモデルに渡す文字の列を, データセットに足す入力データとして返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    reading: Reading
        読んだ行
    names: list[str]
        式で使うデータの名前

    Returns
    ----------
    materials: dict[str, dict]
        渡す所に付けた名前から, ML-EDA のレシピの materials の 1 つ (無ければ空.
        1 件が 1 つの文のデータでは, 文が先頭の入力データになるので空)
    """
    traits = data_traits(problem)
    if content_kind_of(problem) == "text":
        return {}

    # 入力データの名前は, ほかの入力データとも表の列とも重ねない (表のデータの学習のコードは,
    # 列と入力データを同じ名前の表から引く)
    taken = {name.lower() for name in (
        *paired_names(problem, list(traits)).values(), beside_name(problem),
        *data_columns(problem).values()
    )}
    materials = {}
    for mark in names:
        if mark not in reading.encoded:
            continue
        name, number = TEXT_NAME, 1
        while name in taken:
            number += 1
            name = f"{TEXT_NAME}{number}"
        taken.add(name)
        column = traits[reading.encoded[mark]["column"]]["column"]
        materials[mark] = {"name": name, "kind": "text", "column": column,
                           "item_steps": [token_step(reading, mark)]}

    return materials


def beside_name(problem: dict) -> str:
    """
    画像や音声と一緒に置いた表の列をまとめる入力データの, 名前を決める関数

    組にした配列の入力データは, フォルダの名前で呼ぶ. その名前と重なるときだけ番号を付け
    る (同じ名前の入力データが 2 つあると, データの分析で書き出せない)

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    name: str
        データセットの中の名前
    """
    taken = paired_names(problem, list(data_traits(problem))).values()
    name, number = BESIDE_NAME, 1
    while name in taken:
        number += 1
        name = f"{BESIDE_NAME}{number}"

    return name


def is_single_graph(problem: dict) -> bool:
    """
    1 枚だけのグラフのデータを入れた問題かを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    single: bool
        グラフのデータで, 枚数が 1 枚か
    """
    single = content_kind_of(problem) == "graph" and is_one_network(
        data_traits(problem)
    )

    return single


def takes_all_rows(problem: dict, reading: Reading) -> bool:
    """
    データを分割せず, 全ての行をまとめて使う課題かを返す関数

    倉庫の場所を店の表から決めるような, モデルの無い課題では, 表の全ての行が
    1 つの答えを決める. 学習用の行だけで求めると, 残りの行を無視した答えが,
    正しい答えのように見えてしまう. 式を形から探す課題では, 1 行ずつの式なら
    分けて, 使っていない行で確かめる. 隣の行を使う式なら, 時刻の順を崩さない
    ように分けない. 1 枚だけのグラフは, 頂点と辺がつながっていて分けられない
    ので, モデルがあっても毎回全て使う. 行の組か順に頼る式がある課題も, 分け
    ると行がそろわないので, モデルがあっても毎回全ての行を使う

    Parameters
    ----------
    problem: dict
        問題の設定
    reading: Reading
        読んだ行 (直す所があってもよい)

    Returns
    ----------
    whole: bool
        データを使い, 分割しないか
    """
    names = used_data(problem, reading)
    if not names:
        whole = False
    elif is_single_graph(problem):
        whole = True
    elif reading.law is not None:
        whole = not splits_rows(reading, names)
    else:
        whole = not reading.networks or joins_rows(
            reading, read_shapes(problem, reading)
        )

    return whole


def row_count_message(problem: dict, rows: int) -> str:
    """
    求める値や, 順番と選択の数が, 入れたデータの件数と合わないことを伝える関数

    式を書く画面では件数が分からないので, データを読む確認で, 件数を入れて確
    かめる

    Parameters
    ----------
    problem: dict
        問題の設定
    rows: int
        データの件数

    Returns
    ----------
    message: str
        画面の文 (合っているか, データの件を番号で選ばなければ空)
    """
    reading, data = read_composed(problem), data_shapes(problem)
    if reading.faults:
        return ""

    # 求める 1 件の値とは, データが 1 件のときだけ比べられる. データの形だけが合わない
    # 式は, 別に伝えている
    lone = uneven_rows(Shapes(reading, data), False) if (
        rows > 1 and not reading.unfit
    ) else []
    if lone or not is_searched(reading):
        return lone[0].message if lone else ""
    shapes = Shapes(reading, data, OUTSIDE, {
        name: None if shape is None else [rows, *shape]
        for name, shape in data.items()
    })
    trees = [*shapes.book.rows.values(), *(
        parse_formula(item["formula"], reading.models, True)
        for item in (*reading.terms.values(), *reading.measures.values())
    )]
    messages = (
        message for tree in trees for message in (
            *(index_message(shapes, node, None) for node in ast.walk(tree)
              if isinstance(node, ast.Subscript)),
            skipped_message(shapes, tree)
        ) if message
    )
    message = next(messages, "")

    return message


def compose_texts(problem: dict) -> list[str]:
    """
    書いた式を, 問題の設定の要約の文にする関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    texts: list[str]
        要約の文 (小さくするもの, 守る条件かデータから見つける式, 結果の確認に
        使う値, 学習の後に使う値, 学習のコード. 答えていないものは無し)
    """
    reading = read_composed(problem)
    aim, limit = "小さくするもの", (
        "守る条件" if reading.law is None else "データから見つける式"
    )
    parts: dict[str, list[str]] = {
        aim: [], limit: [],
        "結果の確認に使う値": [], "学習の後に使う値": []
    }
    for name, item in reading.terms.items():
        try:
            relation = relation_of(parse_formula(
                item["formula"], reading.models
            ))
        except FormulaError:
            continue
        # 書いた行をそのまま (式を直した形では, 自分の書いた式に見えない)
        parts[limit if relation else aim].append(
            f"「{reading.lines['terms', name][1]}」"
        )
    for title, place in (("結果の確認に使う値", "measures"),
                         ("学習の後に使う値", "uses")):
        parts[title] = [f"「{reading.lines[place, name][1]}」"
                        for name in getattr(reading, place)]
    texts = [f"{title}: {''.join(rows)}" for title, rows in parts.items()
             if rows]
    texts.append("学習のコード: 書いた式から書き出す")

    return texts
