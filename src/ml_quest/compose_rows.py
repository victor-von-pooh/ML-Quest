# 役割「式で組み立てる」の「式で使うもの」の行のうち, 続けて記録した表の前後の
# 行の値に名前を付ける行 (次の位置: 位置 の次の行, 回 ごと). 学習では行を混ぜて
# 使うので, 同じ回の隣の行を, データの分析の手順で先に同じ行へ並べておく. 写真や
# 音のある記録では, 同じ写真を何度も書き出さないように, 隣の行がどの写真のものか
# だけを並べ, 学習のコードがその行の値を引く.
# compose_lines が読み込むので, 読んだ行の型 (Reading) はここでは使わない
import re
from typing import Any, Iterable, Mapping, NamedTuple, Optional

from ml_quest.compose_names import FRAME_WORDS, MAX_NAMES
from ml_quest.compose_numbers import NAME

# 前後の行の値を並べる, ML-EDA の手順の名前と, 作る列の名前の終わり
NEIGHBOR_STEP = "neighbor_rows"
AHEAD, BEHIND = "_next", "_prev"

# 前後の何行までを書けるか (ML-EDA の手順の上限と同じ)
FARTHEST = 1000

# 並べる相手の行が同じ回に無いときの, ML-EDA の手順での扱い. 欠けたままにして行
# を除くか, 同じ回の端の行の値を繰り返す
MISSING, REPEAT = "missing", "repeat"

# 時刻の列だけで回を分けるときに, 回の番号を入れる列
RUN_COLUMN = "回の番号"

# 行のずれを読む形. 名前の並び, 「の」, 次の行か前の行か何行先か, 残り
UNITS = r"(?:行|時刻|ステップ|コマ)"
ROW_LINE = re.compile(
    rf"(?P<names>{NAME}?(?:\s*,\s*{NAME}?)*)\s*の\s*(?:"
    rf"(?P<side>次|前|直前|直後)(?:\s*の)?\s*{UNITS}|"
    rf"(?P<first>\d+)(?:\s*\.\.\s*(?P<last>\d+))?\s*(?:つ|{UNITS})?\s*"
    rf"(?P<way>先|後|前)(?:\s*の\s*{UNITS})?)(?:の値)?\s*(?:,\s*(?P<rest>.*))?"
)

# 行のずれを書こうとした行 (形が違っても, 書き方を伝える)
ROW_WORDS = re.compile(
    rf"の\s*(?:(?:次|前)\s*の?\s*)+{UNITS}|"
    rf"の\s*[\d.\s]+{UNITS}?\s*(?:先|後|前)(?!\w)"
)

# 回の分け方
EACH_RUN = re.compile(r"(.+?)\s*ごと(?:に)?")
AT_BREAKS = re.compile(rf"({NAME}?)\s*(?:で|が戻る所で)\s*(?:区切る|分ける)")
ONE_RUN = re.compile(r"全(?:体|て)で\s*1\s*回")
AT_EDGES = re.compile(
    rf"足りない\s*{UNITS}\s*(?:に)?は\s*(?:同じ回の\s*)?端の(?:行の値|行|値)"
    r"(?:を(?:使う|入れる|繰り返す))?"
)
EDGE_WAY = (
    "並べる相手の行が同じ回に無い行は、何も書かなければ除きます。同じ回の端の行"
    "の値を繰り返して入れるなら、後に「, 足りない行は端の値」と書きます。"
)
RUNS_WAY = (
    "回の分け方は、後に「, 回 ごと」(回の番号の列)、「, 時刻 で区切る」(回ごとに"
    "戻る時刻の列)、「, 全体で 1 回」のどれかで書きます。"
)
ROW_EXAMPLE = "次の位置: 位置 の次の行, 回 ごと"

# 画面の文に並べる列の数
LISTED = 12

# 回の番号と時刻に多い, 列の名前
RUN_WORDS = re.compile(
    r"(?:run|episode|trial|rollout|demo|traj(?:ectory)?|session)"
    r"s?(?:_?(?:id|no|num|number|index))?|.*(?:回|試行|走行|実演|エピソード)"
    r"(?:_?番号|_?id)?", re.IGNORECASE
)
CLOCK_WORDS = re.compile(
    r"t|time(?:_?(?:s|sec|ms|stamp))?|timestamp|clock|elapsed|"
    r".*(?:時刻|時間|秒|日時)", re.IGNORECASE
)

# 前後の行の値のつもりで付けることの多い名前
NEXT_NAME = re.compile(
    r"(?:次の|前の|直前の|next_|prev_|previous_)(\w+)|(\w+)_(?:next|prev)",
    re.IGNORECASE
)
BEFORE = re.compile(r"前の|直前の|prev", re.IGNORECASE)


class RowFault(NamedTuple):
    # 直す所か確認を求める所の, 付けた名前, 文, 直した行の例 (無ければ空)
    name: str
    message: str
    example: str = ""


def is_row_line(body: str) -> bool:
    """
    前後の行の値に名前を付ける行かを返す関数

    Parameters
    ----------
    body: str
        行の区切りの後

    Returns
    ----------
    found: bool
        そう書こうとした行なら True (読めない書き方も含む)
    """
    found = bool(ROW_LINE.fullmatch(body) or ROW_WORDS.search(body))

    return found


def rows_of(names: list[str], body: str) -> tuple[dict[str, dict], RowFault]:
    """
    前後の行の値に名前を付ける行を読む関数

    Parameters
    ----------
    names: list[str]
        行の頭の名前
    body: str
        区切りの後. 例: 位置, 速さ の次の行, 回 ごと

    Returns
    ----------
    rows: dict[str, dict]
        名前から, data (元の列の, 式での名前), offsets (行のずれの並び. 1 が次
        の行), by (回を分ける列の, 式での名前の並び), time (回を区切る時刻の
        列. 無ければ None), whole (全体で 1 回と書いたか), edge (並べる相手の
        行が無いときの扱い. MISSING か REPEAT). 読めなければ空
    fault: RowFault
        直す所 (読めたら文は空)
    """
    found = ROW_LINE.fullmatch(body)
    if found is None:
        return {}, RowFault(names[0], (
            "前後の行の値の書き方が読めません。「位置 の次の行」「位置 の 3 行前"
            "」「位置 の 0..9 行先」(10 行をまとめて 1 件にする) のように書きま"
            f"す。例: 「{ROW_EXAMPLE}」。"
        ))
    sources = [name.strip() for name in found["names"].split(",")]
    if len(sources) != len(names):
        return {}, RowFault(names[0], (
            f"「:」の前の名前は {len(names)} つ、「の」の前の列は "
            f"{len(sources)} つです。同じ数だけ、同じ順に並べてください。"
        ))
    offsets = offsets_of(found)
    if max(map(abs, offsets)) > FARTHEST or offsets == [0]:
        return {}, RowFault(names[0], (
            "今の行の値は、列の名前をそのまま式に書けば使えます。"
            if offsets == [0] else
            f"{FARTHEST} 行より遠い行は使えません。"
        ))
    runs, message = runs_of(found["rest"] or "")
    if message:
        return {}, RowFault(names[0], message)
    rows = {name: {"data": source, "offsets": list(offsets), **runs}
            for name, source in zip(names, sources)}

    return rows, RowFault(names[0], "")


def offsets_of(found: re.Match) -> list[int]:
    """
    読んだ行の, 行のずれの並びを返す関数

    Parameters
    ----------
    found: re.Match
        ROW_LINE に当たったもの

    Returns
    ----------
    offsets: list[int]
        古い行から順の, 行のずれ (次の行は 1, 前の行は -1)
    """
    if found["side"]:
        offsets = [1 if found["side"] in ("次", "直後") else -1]
        return offsets
    ends = [int(end) for end in (found["first"], found["last"]) if end]
    if found["way"] == "前":
        ends = [-end for end in ends]
    offsets = list(range(min(ends), max(ends) + 1))

    return offsets


def runs_of(text: str) -> tuple[dict, str]:
    """
    回の分け方と, 並べる相手の行が無いときの扱いを読む関数

    Parameters
    ----------
    text: str
        行のずれの後の「,」から後ろ (無ければ空)

    Returns
    ----------
    runs: dict
        by, time, whole, edge
    message: str
        直す所の文 (読めたら空)
    """
    runs: dict[str, Any] = {"by": [], "time": None, "whole": False,
                            "edge": MISSING}
    waiting: list[str] = []
    for part in filter(None, (item.strip() for item in text.split(","))):
        each, breaks = EACH_RUN.fullmatch(part), AT_BREAKS.fullmatch(part)
        if ONE_RUN.fullmatch(part):
            runs["whole"] = True
        elif AT_EDGES.fullmatch(part):
            runs["edge"] = REPEAT
        elif part.startswith("足りない"):
            return runs, f"「{part}」を読めません。{EDGE_WAY}"
        elif breaks:
            runs["time"] = breaks.group(1)
        elif each:
            # 「回, 台車 ごと」は, 2 つの列の値の組で分ける
            listed = re.split(r"\s+と\s+|\s*・\s*", each.group(1))
            runs["by"] += [*waiting, *listed]
            waiting = []
        elif re.fullmatch(NAME, part):
            waiting.append(part)
        else:
            return runs, f"「{part}」を読めません。{RUNS_WAY}"
    if waiting:
        return runs, f"「{waiting[0]}」が何かを読めません。{RUNS_WAY}"
    if runs["whole"] and (runs["by"] or runs["time"]):
        return runs, "「全体で 1 回」と、回を分ける列は、一緒に書けません。"
    unread = [name for name in runs["by"] if not re.fullmatch(NAME, name)]
    message = f"「{unread[0]}」を読めません。{RUNS_WAY}" if unread else ""

    return runs, message


def row_shapes(
    rows: Mapping[str, Mapping], data: Mapping[str, Optional[list]]
) -> dict[str, Optional[list]]:
    """
    前後の行の値に付けた名前の, 1 件の形を返す関数

    Parameters
    ----------
    rows: Mapping[str, Mapping]
        rows_of の結果 (Reading.rows)
    data: Mapping[str, Optional[list]]
        入れたデータの, 式で使える名前から, 1 件の形

    Returns
    ----------
    shapes: dict[str, Optional[list]]
        名前から, 1 件の形. 並べた行は最初の軸でつなぐ (表の列なら行の数, 写真な
        ら色の数の軸). データを入れる前は表の列とみなし, 形の分からないデータで
        は None
    """
    shapes: dict[str, Optional[list]] = {}
    for name, item in rows.items():
        shape = data.get(item["data"], [1])
        shapes[name] = None if not shape else [
            len(item["offsets"]) * shape[0], *shape[1:]
        ]

    return shapes


def row_faults(
    rows: Mapping[str, Mapping], data: Mapping[str, Optional[list]],
    traits: Mapping[str, dict], filed: bool
) -> list[RowFault]:
    """
    前後の行の値に名前を付ける行の, 直す所を返す関数

    Parameters
    ----------
    rows: Mapping[str, Mapping]
        rows_of の結果
    data: Mapping[str, Optional[list]]
        入れたデータの, 式で使える名前から, 1 件の形 (データを入れる前は空)
    traits: Mapping[str, dict]
        入れたデータの名前ごとの記録 (content_shapes の結果. 表では, 番号を付けた
        文字の列だけ)
    filed: bool
        入れたデータが, 1 件ごとに写真や音などのファイルのあるものか

    Returns
    ----------
    faults: list[RowFault]
        直す所 (無ければ空)
    """
    known, faults = list(data), []

    # 番号の付かない文字の列は, 式では使えないが, 回を分けるのには使える
    words = [name for name, trait in traits.items() if trait.get("text")]
    folders = next((name for name, trait in traits.items() if (
        trait.get("classes") and "written" not in trait
    )), "")

    # 表の列はどれも, 1 件に 1 つの値
    table = all(shape == [1] for shape in data.values())
    runs = {name: (item["by"], item["time"], item["whole"])
            for name, item in rows.items()}
    first = next(iter(rows), "")

    # 手順が作る列の名前は, 元の列と行のずれで決まるので, 扱いは 1 つしか選べない.
    # ファイルのあるデータでは, どの名前も, ファイルの場所の列から作る
    edges: dict[tuple[str, int], tuple[str, str]] = {}
    for name, item in rows.items():
        shared = [(offset, *edges.setdefault(
            ("" if filed else item["data"], offset), (item["edge"], name)
        )) for offset in item["offsets"] if offset]
        clash = next(((offset, other) for offset, edge, other in shared
                      if edge != item["edge"]), None)
        used = [item["data"], *(key for key in (*item["by"], item["time"])
                                if key and key not in words)]
        lost = [source for source in used if source not in known]
        unread = clock_text(item["time"], traits.get(item["time"], {}))
        if not known:
            faults.append(RowFault(name, (
                f"{item['data']} は、入れたデータの列の名前です。前後の行の値を"
                "使うには、先にデータを入れてください。"
            )))
        elif not table and not filed:
            faults.append(RowFault(name, (
                "前後の行の値を並べられるのは、1 行が 1 つの時刻の表と、1 件が 1 "
                "つの時刻の写真や音や配列のデータだけです。"
            )))
        elif name in known:
            faults.append(RowFault(name, (
                f"{name} は、入れたデータの名前です。別の名前を付けてください。"
            )))
        elif lost:
            faults.append(RowFault(name, (
                f"{lost[0]} という列が、入れたデータにありません。使える列は、"
                f"{'、'.join(known[:LISTED])}"
                f"{' など' if len(known) > LISTED else ''}です。"
            )))
        elif filed and data[item["data"]] is None:
            faults.append(RowFault(name, (
                f"{item['data']} は、数の列か、大きさのそろった写真や音ではない"
                "ので、前後の行の値を並べられません。"
            )))
        elif filed and not (item["by"] or item["time"]):
            # 分け方が無いと, 1 回の続いた写真が学習用と検証用の両方に入る
            run = run_name([*known, *words], traits)
            offer = (
                "1 つのフォルダに 1 回の記録を入れたのなら、行の後に「, "
                f"{folders} ごと」を書いてください。そうでなければ、"
            ) if folders else ""
            faults.append(RowFault(name, (
                "写真や音や配列のデータでは、続けて記録した 1 回分が学習用と検証"
                "用に分かれないように、回の番号が要ります。" + (
                    f"行の後に「, {run} ごと」を書いてください。" if run else
                    f"{offer}件ごとの回の番号 (写真なら表 metadata.csv の列、1 つの .npz"
                    " なら件の順に並べた配列) を足してデータを入れ直し、行の後に"
                    "「, その名前 ごと」を書いてください。"
                )
            )))
        elif unread:
            faults.append(RowFault(name, unread))
        elif runs[name] != runs[first]:
            faults.append(RowFault(name, (
                f"回の分け方が、{first} の行と違います。1 つの表の回の分け方は 1 "
                "つなので、同じに書いてください。"
            )))
        elif clash:
            offset, other = clash
            faults.append(RowFault(name, (
                f"{other} と {name} は、どちらも {abs(offset)} 行"
                f"{'先' if offset > 0 else '前'}の値を使うのに、「足りない行は端"
                "の値」が片方にしかありません。両方に書くか、両方から消してくださ"
                "い。"
            )))

    return faults


def clock_text(name: Optional[str], trait: Mapping[str, Any]) -> str:
    """
    回を区切る時刻の列を, 日時として読めない理由を伝える文を返す関数

    Parameters
    ----------
    name: Optional[str]
        時刻の列の, 式での名前 (時刻で区切らなければ None)
    trait: Mapping[str, Any]
        列の記録 (with_kinds の結果. 記録の無い列では空)

    Returns
    ----------
    text: str
        画面の文 (数の列か, 読み方の決まった列なら空)
    """
    clock = trait.get("clock", {})
    again = (
        f"元の表 (metadata.csv など) の {name} を、「2026-12-01 10:00:03」のよう"
        "に年、月、日の順に書いて、データを入れ直してください。"
    )
    if name is None or not {"text", "kinds"} & {*trait}:
        text = ""
    elif trait.get("classes"):
        text = (
            f"{name} は、クラスの名前です。時刻の順は分からないので、「, {name} で"
            f"区切る」とは書けません。{name} ごとに分けるなら、「, {name} ごと」と"
            "書いてください。"
        )
    elif not clock:
        text = f"{name} の列は、日時として読めていません。{again}"
    elif "numbers" in clock:
        count, value = clock["numbers"]
        text = (
            f"{name} の {count:,} 件は、数として読めません (初めは「{value}」)。元"
            "の表 (metadata.csv など) で、数に直すか空にして、データを入れ直してく"
            "ださい。"
        )
    elif "unread" in clock:
        count, value = clock["unread"]
        text = (
            f"{name} の {count:,} 件は、日時として読めません (初めは「{value}」)。"
            f"ほかの値は、「{clock['example'][0]}」を {clock['example'][1]} のよう"
            "に読んでいます。元の表 (metadata.csv など) で、同じ書き方に直すか空"
            "にして、データを入れ直してください。"
        )
    elif "offsets" in clock:
        text = (
            f"{name} に、時差の付いた日時 (「{clock['offsets'][0]}」など) と、付"
            f"かない日時 (「{clock['offsets'][1]}」など) が混ざっています。元の表"
            " (metadata.csv など) で、どちらかにそろえて、データを入れ直してくださ"
            "い。"
        )
    elif "either" in clock:
        value, *days = clock["either"]
        text = f"{name} の「{value}」は、{' とも '.join(days)} とも読めます。{again}"
    else:
        text = ""

    return text


def run_name(
    names: Iterable[str], traits: Mapping[str, Mapping]
) -> Optional[str]:
    """
    回を分けるのに勧める名前を, データの名前から選ぶ関数

    Parameters
    ----------
    names: Iterable[str]
        データの名前
    traits: Mapping[str, Mapping]
        入れたデータの名前ごとの記録

    Returns
    ----------
    name: Optional[str]
        1 つの .npy に並べた時刻ごとに分けたデータなら, 計算の名前. ほかのデータ
        では, 回の番号に多い名前 (無ければ None). ファイルの名前の列は, 表では行
        ごとに違うことが多いので, 名前だけでは選ばない
    """
    run = next(iter(FRAME_WORDS))
    name = next((key for key, trait in traits.items() if (
        trait.get("framed") and trait.get("column") == run
    )), None) or next((key for key in names if RUN_WORDS.fullmatch(key)), None)

    return name


def row_notes(
    rows: Mapping[str, Mapping], data: Iterable[str],
    traits: Mapping[str, dict]
) -> list[RowFault]:
    """
    回の分け方を書いていない行と, 写真が時刻の順に並んでいないように見える行の,
    確認を求める所を返す関数

    何回分も続けて記録した表を 1 回とみなすと, 回の最後の行と次の回の始めの行が
    組になる. 数は少ないので, 学習は終わり, 結果からは気付けない

    Parameters
    ----------
    rows: Mapping[str, Mapping]
        rows_of の結果 (直す所の無いもの)
    data: Iterable[str]
        入れたデータの, 式で使える名前
    traits: Mapping[str, dict]
        入れたデータの名前ごとの記録 (content_shapes の結果. 表では空)

    Returns
    ----------
    notes: list[RowFault]
        初めの行の 1 つ (確認を求める所が無ければ空)
    """
    name, item = next(iter(rows.items()), ("", {}))
    names = [*data, *(key for key, trait in traits.items()
                      if trait.get("text") and trait.get("clock"))]
    run = run_name(names, traits)
    clock = next((key for key in names if CLOCK_WORDS.fullmatch(key)), None)
    jumps = [traits.get(key, {}).get("jumps") for key in item.get("by", [])]
    if rows and jumps and all(jumps) and not item["time"]:
        first, second = jumps[0]["files"]
        notes = [RowFault(name, (
            f"フォルダのファイルは名前の順に読むので、{first} の次の行は {second}"
            " です。" + (
                "名前の数字の大きさの順ではありません。"
                if jumps[0]["by"] == "number" else
                "表 (metadata.csv) の順とは違います。名前の順が時刻の順でなけれ"
                "ば、"
            ) + "名前の数字の桁をそろえて (0002、0010) データを入れ直すか、行の後"
            f"に「, {clock or '時刻の列'} で区切る」も書き足してください (続いて"
            "いない行の組は使いません)。"
        ))]
        return notes
    if not rows or item["by"] or item["time"] or item["whole"]:
        return []
    ways = [
        f"「, {run or '回の列'} ごと」",
        f"「, {clock or '時刻の列'} で区切る」(時刻が戻った所と、長く空いた所で"
        "分けます)"
    ]
    if run is None and clock is not None:
        ways.reverse()
    notes = [RowFault(name, (
        "回の分け方が書かれていないので、表の全体を 1 回の続いた記録とみなしま"
        "す。何回分も入っている表なら、回の最後の行と、次の回の始めの行が組にな"
        f"ります。行の後に、{'か'.join(ways)} を書き足してください。1 回の記録だ"
        "けなら、「, 全体で 1 回」と書き足せば、この確認は出ません。"
    ))]

    return notes


def misused_class(name: str) -> str:
    """
    種類が多くて番号の付かないクラスの名前を, 番号として式に書いたときの文を返す
    関数

    Parameters
    ----------
    name: str
        クラスの名前の, 式での名前

    Returns
    ----------
    text: str
        画面の文
    """
    text = (
        f"{name} は、クラスの名前です。番号として式に使えるのは、種類が "
        f"{MAX_NAMES:,} までのときです。前後の行の値を並べるときの「, {name} ごと"
        "」には書けます。"
    )

    return text


def next_hint(
    name: str, data: Iterable[str], traits: Mapping[str, Mapping]
) -> str:
    """
    無い名前が前後の行の値のつもりに見えるときの, 書き方の文を返す関数

    Parameters
    ----------
    name: str
        式に書いてあった, 無い名前 (無ければ空)
    data: Iterable[str]
        入れた表の, 式で使える名前
    traits: Mapping[str, Mapping]
        入れたデータの名前ごとの記録

    Returns
    ----------
    hint: str
        画面の文 (前後の行の値のつもりに見えないか, 表が無ければ空)
    """
    names = list(data)
    found = NEXT_NAME.fullmatch(name)
    if found is None or not names:
        return ""
    source = next(filter(None, found.groups()))
    side = "前" if BEFORE.match(name) or name.endswith("_prev") else "次"
    run = run_name(names, traits) or "回"
    if source in names:
        hint = (
            f"続けて記録した表の{side}の行の値なら、「式で使うもの」に「{name}: "
            f"{source} の{side}の行, {run} ごと」の行を足してください ({run} は、"
            "回の番号の列です)。"
        )
    else:
        hint = (
            f"続けて記録した表の{side}の行の値を使うなら、「式で使うもの」に「"
            f"{side}の{names[-1]}: {names[-1]} の{side}の行, {run} ごと」のように"
            "、使う値ごとに行を足し、その名前から計算してください。"
        )

    return hint


def offset_columns(column: str, offsets: Iterable[int]) -> list[str]:
    """
    前後の行の値が入る, 書き出したデータの列の名前を返す関数

    Parameters
    ----------
    column: str
        元の列の名前
    offsets: Iterable[int]
        行のずれの並び

    Returns
    ----------
    columns: list[str]
        列の名前 (今の行は元の列. ほかは ML-EDA の手順が付ける名前)
    """
    columns = [
        f"{column}{AHEAD if offset > 0 else BEHIND}{abs(offset)}" if offset
        else column for offset in offsets
    ]

    return columns


def row_places(
    rows: Mapping[str, Mapping], columns: Mapping[str, str]
) -> dict[str, Any]:
    """
    前後の行の値に付けた名前から, 書き出したデータの列を引く表を作る関数

    Parameters
    ----------
    rows: Mapping[str, Mapping]
        rows_of の結果
    columns: Mapping[str, str]
        データの式での名前から, 列の名前

    Returns
    ----------
    places: dict[str, Any]
        名前から, 列の名前 (何行かを並べたものは, 古い行から順の列の並び)
    """
    places: dict[str, Any] = {}
    for name, item in rows.items():
        made = offset_columns(columns[item["data"]], item["offsets"])
        places[name] = made[0] if len(made) == 1 else made

    return places


def place_steps(
    rows: Mapping[str, Mapping], columns: Mapping[str, str], place: str
) -> list[dict]:
    """
    前後の行がどの写真 (音, 配列) のものかを並べる, データの分析の手順を作る関数

    行は除かない. 回の最後の行の写真も, 1 つ前の行から見た次の写真になる

    Parameters
    ----------
    rows: Mapping[str, Mapping]
        rows_of の結果 (式で使うもの)
    columns: Mapping[str, str]
        表の列の, 式での名前から, 列の名前
    place: str
        1 件ごとのファイルの場所の列

    Returns
    ----------
    steps: list[dict]
        手順 (rows が空なら空)
    """
    pointed = {name: {**item, "data": place} for name, item in rows.items()}
    steps = [step for step in row_steps(pointed, {**columns, place: place}, [])
             if step["op"] == NEIGHBOR_STEP]

    return steps


def far_rows(rows: Mapping[str, Mapping]) -> int:
    """
    1 回の記録につき, 前後の行がそろわずに除く行の数を返す関数

    端の行の値を繰り返す行は, 除かないので数えない

    Parameters
    ----------
    rows: Mapping[str, Mapping]
        rows_of の結果 (式で使うもの)

    Returns
    ----------
    count: int
        行の数 (回がこれより短ければ, その回の全ての行)
    """
    offsets = [offset for item in rows.values() if item["edge"] == MISSING
               for offset in item["offsets"]]
    count = max([0, *offsets]) - min([0, *offsets])

    return count


def source_names(
    rows: Mapping[str, Mapping], names: Iterable[str]
) -> list[str]:
    """
    式で使う名前を, 入れたデータの名前に直す関数

    Parameters
    ----------
    rows: Mapping[str, Mapping]
        rows_of の結果
    names: Iterable[str]
        式で使うデータの名前 (前後の行の値に付けた名前も含む)

    Returns
    ----------
    sources: list[str]
        データの名前 (重なりは除く)
    """
    sources = list(dict.fromkeys(
        rows[name]["data"] if name in rows else name for name in names
    ))

    return sources


def run_column(
    rows: Mapping[str, Mapping], columns: Mapping[str, str],
    together: bool = False
) -> Optional[str]:
    """
    同じ回の行を同じ側に入れるための, 分割に使う列の名前を返す関数

    Parameters
    ----------
    rows: Mapping[str, Mapping]
        rows_of の結果 (式で使うもの)
    columns: Mapping[str, str]
        データの式での名前から, 列の名前
    together: bool = False
        回の列の値が同じ行を, 時刻で区切った後も同じ側に入れるか. 続けて撮った写
        真は隣どうしがよく似ているので, 区切った所でも分けない

    Returns
    ----------
    column: Optional[str]
        回の列が 1 つならその列. 時刻で区切るか, 回の列が 2 つ以上なら, 手順が
        作る番号の列 (回を分けていなければ None)
    """
    item = next(iter(rows.values()), None)
    if item is None or not (item["by"] or item["time"]):
        return None
    if len(item["by"]) == 1 and (together or not item["time"]):
        return columns[item["by"][0]]
    column = RUN_COLUMN
    while column in columns.values():
        column += "_"

    return column


def row_steps(
    rows: Mapping[str, Mapping], columns: Mapping[str, str],
    used: Iterable[str]
) -> list[dict]:
    """
    前後の行の値を並べる, データの分析の手順を作る関数

    Parameters
    ----------
    rows: Mapping[str, Mapping]
        rows_of の結果 (式で使うもの)
    columns: Mapping[str, str]
        データの式での名前から, 列の名前
    used: Iterable[str]
        式で使う, 並べた後の表の列の名前

    Returns
    ----------
    steps: list[dict]
        行のずれと, 相手の行が無いときの扱いが同じ列ごとの手順と, 前後の行か値
        が無い行を除く手順 (rows が空なら空)
    """
    if not rows:
        return []
    item = next(iter(rows.values()))
    column = run_column(rows, columns)
    runs: dict[str, Any] = {
        **({"by": [columns[name] for name in item["by"]]}
           if item["by"] else {}),
        **({"time": columns[item["time"]]} if item["time"] else {})
    }

    # 同じ列の別のずれは 1 つの手順にまとめる (同じ名前の列を 2 度作れない)
    offsets: dict[tuple[str, str], set] = {}
    for item in rows.values():
        key = columns[item["data"]], item["edge"]
        offsets.setdefault(key, set()).update(filter(None, item["offsets"]))
    groups: dict[tuple[tuple, str], list] = {}
    for (name, edge), found in offsets.items():
        groups.setdefault((tuple(sorted(found)), edge), []).append(name)
    steps = [{"op": NEIGHBOR_STEP, "columns": names, "offsets": list(found),
              **runs, **({"edge": edge} if edge == REPEAT else {})}
             for (found, edge), names in groups.items()]
    if column is not None and column not in columns.values():
        steps[0]["run"] = column
    made = [made for (found, _), names in groups.items() for name in names
            for made in offset_columns(name, found)]

    # 測れなかった行は, 並べる前に除くと離れた行がつながり, 埋めると今の値と次の
    # 行の値が合わなくなる. 並べた後に, 元の列も見て除く
    steps.append({"op": "drop_missing", "columns": [
        *made, *(name for name in used if name not in made)
    ]})

    return steps


def row_text(
    rows: Mapping[str, Mapping], divided: bool, method: str
) -> list[str]:
    """
    前後の行の値を並べる手順と, 分割について伝える文を返す関数

    Parameters
    ----------
    rows: Mapping[str, Mapping]
        rows_of の結果 (式で使うもの)
    divided: bool
        回を分ける列があるか
    method: str
        レシピの分割の方法

    Returns
    ----------
    notes: list[str]
        画面の文 (rows が空なら空)
    """
    if not rows:
        return []
    lost = far_rows(rows)
    notes = [
        f"式で使う {'、'.join(rows)} を、「前後の行の値を並べる」の手順で作りま"
        "す。" + (
            "並べる相手の行が同じ回に無い行 (次の行を使うなら、回の最後の行) は"
            f"除きます (1 回の記録につき {lost} 行)。" if lost else ""
        ) + held_text(rows) + (
            "分割は、同じ回の行がいつも同じ側に入るようにしてあります。回が 1 つ"
            "だけだと、検証用に回せる回が無いので、学習のコードが、学習用の行の一"
            "部を検証用に使います。隣の行は値が近いので、検証用の値は実際より良く"
            "出ます。" if method == "group" else
            "分割は行ごとに無作為なので、隣どうしの行が学習用と検証用に分かれま"
            "す。隣の行は値が近いので、検証用の値は実際より良く出ます。"
            if method == "random" and not divided else ""
        )
    ]

    return notes


def held_text(rows: Mapping[str, Mapping]) -> str:
    """
    同じ回の端の行の値を繰り返すことを伝える文を返す関数

    Parameters
    ----------
    rows: Mapping[str, Mapping]
        rows_of の結果 (式で使うもの)

    Returns
    ----------
    text: str
        画面の文 (繰り返す名前が無ければ空)
    """
    held = [name for name, item in rows.items() if item["edge"] == REPEAT]
    if not held:
        return ""
    text = (
        f"{'、'.join(held)} では、並べる相手の行が同じ回に無い所に、同じ回の端の"
        "行の値を繰り返して入れます。"
    )
    if any(max(rows[name]["offsets"]) > 0 for name in held):
        text += (
            "先の値が速さや動かす量なら、回の最後の値が 0 でないと、止まらずに動"
            "き続けることを学びます。"
        )

    return text


def blank_text(
    rows: Mapping[str, Mapping], columns: Mapping[str, str],
    names: Iterable[str]
) -> str:
    """
    値の無い行を除くことを伝える文を返す関数

    Parameters
    ----------
    rows: Mapping[str, Mapping]
        rows_of の結果 (式で使うもの)
    columns: Mapping[str, str]
        データの式での名前から, 列の名前
    names: Iterable[str]
        式で使うデータの名前 (前後の行の値に付けた名前も含む)

    Returns
    ----------
    text: str
        画面の文
    """
    listed = [columns[name] for name in source_names(rows, names)]
    shown = "」「".join(listed[:LISTED]) + "」"
    if len(listed) > LISTED:
        shown += f"など {len(listed)} 列"
    shown += "のどれか" if len(listed) > 1 else ""
    text = (
        f"式で使う列「{shown}に値が無い行は、前後の行の値を並べた後に除きます。値"
        "の無い行を飛ばして、離れた行どうしが組になることはありません。"
    )

    return text


def lost_rows(
    rows: Mapping[str, Mapping], columns: Mapping[str, str], recipe: Mapping
) -> list[str]:
    """
    式で使う前後の行の値のうち, レシピの手順が作らないものの名前を返す関数

    Parameters
    ----------
    rows: Mapping[str, Mapping]
        rows_of の結果 (式で使うもの)
    columns: Mapping[str, str]
        データの式での名前から, 列の名前
    recipe: Mapping
        ML-EDA のレシピ

    Returns
    ----------
    names: list[str]
        名前 (全て作るなら空)
    """
    made = {
        column for step in recipe.get("steps") or []
        if isinstance(step, dict) and step.get("op") == NEIGHBOR_STEP
        for name in step.get("columns") or []
        for column in offset_columns(str(name), step.get("offsets") or [1])
    }
    names = [
        name for name, item in rows.items()
        if not made.issuperset(offset_columns(
            columns[item["data"]], filter(None, item["offsets"])
        ))
    ]

    return names
