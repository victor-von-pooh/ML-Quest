# 求めたい配列に, 場所ごとの種類の番号 (写真の画素ごとの物の種類, 時刻ごとの動作の種類
# など) が入った課題と, 1 件に 1 つの種類の番号 (ロボットの動作の番号など) を求める課題
# の, 役割「式で組み立てる」の欄に入れる式の例
from typing import (
    Any, Container, Mapping, NamedTuple, Optional, Sequence
)

from ml_quest.compose_names import free_name
from ml_quest.compose_padded import (
    CLEARED_NAME, COUNTED_NAME, Padded, blank_lines, kept_line, kept_name
)
from ml_quest.place_kinds import UNKNOWN
from ml_quest.questions import INTEGERS_TITLE

# 場所の軸に付ける文字 (einsum の式で, 件を b, 種類を c, 正解の配列のチャンネルを d
# と書く)
PLACE_LETTERS = "xyzuvw"

# 例で値に付ける名前 (使っていれば, 後ろに _ を付ける)
SCORES, TRUTH, TRUTHS = "点数", "正解の番号", "正解の数"
GUESSES, SHARED = "予測の数", "重なり"


class Integers(NamedTuple):
    """
    求めたい配列に入っている, 0 以上の整数

    Attributes
    ----------
    count: int
        値の数 (0 から count - 1 まで)
    classes: bool
        種類の番号とみなすか (個数や明るさのような, 大きさに意味のある数なら False)
    first: int
        一番小さい値 (1 から始まる番号なら, 0 の点数は使わない)
    blank: Optional[int]
        数えない所に付けた番号 (count に入れない. 無ければ None)
    marks: bool
        番号でなく, 選んだ種類の所だけを 1 にした並び (one-hot) か
    """
    count: int
    classes: bool
    first: int = 0
    blank: Optional[int] = None
    marks: bool = False


def integers_from(record: Mapping[str, Any], classes: bool) -> Integers:
    """
    見分けた結果の記録と, 種類の番号とみなすかから, 例に使う整数の記録を作る関数

    Parameters
    ----------
    record: Mapping[str, Any]
        target_integers か value_integers か point_integers の結果
    classes: bool
        種類の番号とみなすか

    Returns
    ----------
    integers: Integers
        値の数など. 大きさに意味のある数なら, -1 は数えない所でなく値の 1 つなので,
        一番小さい値にする
    """
    first, blank = int(record.get("first") or 0), record.get("blank")
    if blank == UNKNOWN and not classes:
        first, blank = UNKNOWN, None
    integers = Integers(int(record["count"]), classes, first, blank,
                        bool(record.get("marks")))

    return integers


def integers_note(
    name: str, integers: Integers, unit: str = "場所",
    again: str = f"「{INTEGERS_TITLE}」で選び直してください"
) -> str:
    """
    整数を何とみなしたかと, 選び直す所を伝える, 例の中の文を作る関数

    Parameters
    ----------
    name: str
        求めたい配列の, フォルダかファイルに書いてあった名前
    integers: Integers
        整数の値の数と, 種類の番号とみなしたか
    unit: str = "場所"
        1 つの整数が付いているもの. 例: 点 (1 件に 1 つの値なら空)
    again: str = "「正解の整数は何を表しますか」で選び直してください"
        みなし方が違うときに, すること

    Returns
    ----------
    note: str
        「式で使うもの」の欄に書く, 覚え書きの行
    """
    count, first = integers.count, integers.first
    each = f"{unit}ごとに" if unit else ""
    if integers.marks:
        read = (
            f"なので、{count} 種類から 1 つを選んだ印とみなしました。モデルは{each} "
            f"{count} 個の点数を出し、一番大きい種類の所だけを 1 にして答えます。大き"
            "さに意味のある数"
        ) if integers.classes else (
            "ですが、大きさに意味のある数とみなしました。種類を 1 つ選んだ印"
        )
        note = (f"# {name} は{each or ' 1 件ごとに'} 1 が 1 つだけで残りが 0 {read}"
                f"なら、{again}")
        return note
    held = "0 と 1 だけ" if (first, count) == (0, 2) else (
        f"{first} から {count - 1} の整数"
    )
    made = f"0 から {count - 1} の " if first else ""
    blank = "" if integers.blank is None else f"{integers.blank} を除くと "
    read, other = (
        f"なので、{count - first} 種類の番号とみなしました。モデルは{each} {made}"
        f"{count} 個の点数を出し、一番大きい種類を答えにします",
        "個数や明るさのように大きさに意味のある数"
    ) if integers.classes else (
        "ですが、個数や明るさのように大きさに意味のある数とみなしました", "種類の番号"
    )
    note = f"# {name} は {blank}{held}{read}。{other}なら、{again}"

    return note


def class_lines(
    ports: str, called: str, value: str, target: str, shape: tuple[int, ...],
    integers: Integers, padded: Optional[Padded], label: str,
    beside: Sequence[str], used: Container[str]
) -> dict[str, str]:
    """
    場所ごとか, 1 件に 1 つの種類を選ぶモデルの, 式の例を作る関数

    Parameters
    ----------
    ports: str
        モデルの行の, 出すものより前. 例: F: モデル array
    called: str
        モデルを呼ぶ式
    value: str
        選んだ種類の番号に付ける名前
    target: str
        求めたい配列の, 式で使う名前
    shape: tuple[int, ...]
        求めたい配列の 1 件の形 (チャンネル, 場所... 1 件に 1 つの値なら (1,))
    integers: Integers
        種類の番号の数と, あれば, 数えない所の番号
    padded: Optional[Padded]
        後ろを埋めた件があれば, 元の長さの名前と軸
    label: str
        学習の後に使う値の名前. 例: masks
    beside: Sequence[str]
        その値と並べて見せる, 正解のほかの名前. 例: array
    used: Container[str]
        使っている名前

    Returns
    ----------
    draft: dict[str, str]
        欄の名前 (compose_lines の FIELDS) から, 例
    """
    scores, truth, truths, guesses, shared, marked, cleared = [
        free_name([name], used)
        for name in (SCORES, TRUTH, TRUTHS, GUESSES, SHARED, COUNTED_NAME,
                     CLEARED_NAME)
    ]
    # 選んだ種類だけを 1 にした並びは, 種類の軸を番号に直して選ぶ
    marks = integers.marks
    shape = (1, *shape[1:] * (shape[0] > 1)) if marks else shape
    count, (channels, *places) = integers.count, shape
    single, letters = channels == 1, PLACE_LETTERS[:len(places)]

    # チャンネルが 1 つなら, その軸を無くす. 2 つ以上なら, それぞれで種類を選ぶ
    sizes = " x ".join(map(str, (count * channels, *places)))
    lines = [f"{ports} -> {sizes}"]
    split = ", ".join(map(str, (-1, count, *shape)))
    lines.append(f"{scores} = {called}" if single
                 else f"{scores} = reshape({called}, {split})")
    picked = "[:, 0]" if single else ""
    axes = len(places) + (1 if single else 2)
    dims = ", ".join(map(str, range(axes)))
    dims = f"({dims})" if axes > 1 else dims
    letters = letters if single else f"d{letters}"
    last = f"einsum('bc{letters}->b{letters}c', {scores})" if letters else (
        scores
    )
    counted, right, here = "", truth, target
    kept = kept_name(used) if padded is not None else None
    if padded is not None:
        lines += [
            f"# 短い件の後ろを埋めて {shape[padded.axis]} の長さにそろえてあります。"
            f"埋めた所を数えないように、元の長さ {padded.length} までを 1、その後ろ"
            "を 0 にします", kept_line(padded, kept)
        ]
    if integers.blank is not None:
        lines += blank_lines(
            target, integers.blank, kept, (marked, cleared),
            f"{integers.blank} も種類の 1 つなら、データの {integers.blank} を "
            f"{count} に直してください"
        )
        kept, target = marked, cleared
    if kept is not None:
        # 種類の軸を最後に足して, one_hot の結果に掛ける
        spread = ", ".join([":", "0" if single else ":", *[":"] * len(places)])
        counted = f" * {kept}[{spread}, None]"
        right = f"where({kept}{picked}, {truth}, -100)"
        here = cleared if target == cleared else f"where({kept}, {target}, 0)"
    known = f"{here}{picked if not (marks and places) else ''}"
    known = f"argmax({known}, dim=1)" if marks else known
    lines += [
        f"{truth} = {known}", f"{value} = argmax({scores}, dim=1)",
        *(f"{name} = sum({made}{counted}, dim={dims})" for name, made in (
            (truths, f"one_hot({truth}, {count})"),
            *([(guesses, f"one_hot({value}, {count})")] if places else []),
            (shared, f"one_hot({truth}, {count}) * one_hot({value}, {count})")
        ))
    ]

    # 答えを正解と同じ形にすると, 推論で, 長さの違う件の答えが元の長さに戻る
    shown = f"one_hot({value}, {count})" if marks else value
    shown = f"einsum('b{letters}c->bc{letters}', {shown})" if (
        marks and places
    ) else f"{shown}[:, None]" if single else shown

    # 場所の無い課題では, 普通は accuracy だけを見るので, 初めの mIoU を外す
    measures = class_measures(truths, guesses, shared)[0 if places else 1:]
    draft = {
        "names": "\n".join(lines), "terms": f"差: ce({last}, {right})",
        "measures": "\n".join(measures),
        "uses": f"{label} ({', '.join([*beside, target])} と並べる): {shown}"
    }

    return draft


def class_measures(truths: str, guesses: str, shared: str) -> list[str]:
    """
    場所ごとに選んだ種類が, どれだけ当たったかを測る行を作る関数

    Parameters
    ----------
    truths: str
        種類ごとの, 正解の数の名前
    guesses: str
        種類ごとの, 答えた数の名前
    shared: str
        種類ごとの, 当たった数の名前

    Returns
    ----------
    lines: list[str]
        確認に使う値の欄に書く行
    """
    either = f"{truths} + {guesses}"
    lines = [
        f"mIoU (大きいほど良い、最良 1): sum({shared} / max({either} - "
        f"{shared}, 1)) / count({either} > 0)",
        f"accuracy (大きいほど良い、最良 1): sum({shared}) / sum({truths})",
        f"いつも最も多い種類を答えたときの accuracy: max({truths}) / "
        f"sum({truths})"
    ]

    return lines
