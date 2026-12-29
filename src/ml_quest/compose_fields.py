# 役割「式で組み立てる」の, 縦と横に並ぶ 1 つの場や立体を, チャンネルの軸の無いま
# ま「格子 64 x 64」と書いたモデルの行. 初めの数はチャンネルの数と読まれるので,
# 64 個の値を持つ 64 点の並びになる. 学習は進み, 結果からは読まれ方に気付けないの
# で, 書き出す前に伝える. どちらの読み方が良いかは課題で変わる
from typing import Any, Mapping, Optional

from ml_quest.compose_lines import Fault, Reading, plain_line, split_outside
from ml_quest.compose_names import size_text
from ml_quest.compose_shapes import Shapes, Sizes, port_text

# チャンネルの数としては多く, 縦の長さの書き間違いかもしれないとみなす数の下限.
# 種類を書いた格子で, 軸が 2 つのとき
MANY_CHANNELS = 16

# 縦と横の数が同じなら, 場とみなす数の下限. 種類を書いていない行は, 表や行列のこ
# ともあるので, 大きいものだけ
EVEN_GRID = 4
EVEN_TABLE = 8


def field_kind(port: Mapping[str, Any], shape: Sizes) -> Optional[str]:
    """
    受け取るものか出すものを, 1 つの場か立体の書き間違いとみなすときの, 正しい種
    類を返す関数

    Parameters
    ----------
    port: Mapping[str, Any]
        受け取るものか出すもの
    shape: Sizes
        1 件の形 (分からなければ None)

    Returns
    ----------
    kind: Optional[str]
        縦と横の場なら image, 立体なら grid (書き間違いとみなさなければ None)
    """
    kind = port.get("kind")
    if shape is None or None in shape or kind not in (None, "grid"):
        return None
    even = len(set(shape)) == 1
    found = None
    if len(shape) == 2 and (
        even and shape[0] >= (EVEN_GRID if kind else EVEN_TABLE)
        or kind and shape[0] >= MANY_CHANNELS
    ):
        found = "image"
    elif len(shape) == 3 and kind and even and shape[0] >= EVEN_GRID:
        found = "grid"

    return found


def note_fields(shapes: Shapes) -> None:
    """
    1 つの場か立体の書き間違いかもしれないモデルの行に, 今の読み方と, 場として読
    む書き方を, 確認を求める所に足す関数

    たくさんのチャンネルを持つ並びのこともあるので, 直す所にはしない

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ (直す所の無い行のもの)

    Returns
    ----------
    None
    """
    reading = shapes.reading
    for name, network in reading.networks.items():
        ports = {place: [
            (port, shapes.item(port))
            for port in (network.get(place) or {}).values()
        ] for place in ("inputs", "outputs")}
        # 種類を書いていない出すものは, 受け取るものに合わせて読まれる
        found = next((
            pair for place, pairs in ports.items() for pair in pairs
            if field_kind(*pair) and (place == "inputs" or "kind" in pair[0])
        ), None)
        if found is None:
            continue
        number, shown = reading.lines[("names", name)]
        reading.notes.append(Fault(
            "names", number, shown, field_message(name, *found),
            field_line(reading, name, ports)
        ))


def field_message(
    name: str, port: Mapping[str, Any], shape: list[int]
) -> str:
    """
    今の読み方と, 1 枚の場か立体として読む書き方を伝える文を作る関数

    どちらの読み方が良いかは課題で変わるので, 読み方の違いだけを伝える

    Parameters
    ----------
    name: str
        モデルの名前
    port: Mapping[str, Any]
        1 枚の場か立体かもしれない, 受け取るものか出すもの
    shape: list[int]
        1 件の形

    Returns
    ----------
    message: str
        確認を求める文
    """
    size, (count, *rest) = size_text(shape), shape
    flat = len(rest) == 1
    spots = f"{rest[0]} 点の並び" if flat else f"{size_text(rest)} の画像"
    subject = f"モデル {name} の「格子 {size}」は、" if port.get("kind") else (
        f"モデル {name} は、1 件が {size} の値を、"
    )
    message = (
        f"{subject}1 点が {count} 個の値を持つ {spots}と読みます。このままでよけ"
        f"れば、「{'波形' if flat else '画像'} {size}」と書くと、この確認は出ま"
        "せん。"
    )
    if flat:
        message += f"縦 {count}、横 {rest[0]} の 1 枚の場なら、画像と書いてください。"
    else:
        axes = ", ".join(map(str, shape))
        message += (
            f"縦と横と奥行きが {count} の 1 つの立体なら、チャンネルの数の 1 を足し"
            f"てください。渡す値と比べる値も、「reshape(値, -1, 1, {axes})」のよう"
            "にそろえます。"
        )

    return message


def field_line(
    reading: Reading, name: str,
    ports: Mapping[str, list[tuple[Mapping[str, Any], Sizes]]]
) -> str:
    """
    1 枚の場か立体として読むように直した, モデルの行を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        モデルの名前
    ports: Mapping[str, list[tuple[Mapping[str, Any], Sizes]]]
        受け取るもの (inputs) と出すもの (outputs) の, 決まりと 1 件の形

    Returns
    ----------
    line: str
        モデルの行. 幅や深さは, 書いたまま
    """
    names = {"inputs": [port.get("source") for port, _ in ports["inputs"]],
             "outputs": reading.models[name].get("outputs") or [None]}
    left, right = ([
        port_text(field_kind(port, shape) or port.get("kind"),
                  [1, *shape] if field_kind(port, shape) == "grid" else shape,
                  word, port.get("complex", False))
        for (port, shape), word in zip(ports[place], names[place])
    ] for place in ("inputs", "outputs"))
    shown = plain_line(reading.lines[("names", name)][1]).replace("=>", "->")
    options = split_outside(shown.partition("->")[2], ",")[len(right):]
    line = f"{name}: モデル {', '.join(left)} -> {', '.join(right + options)}"

    return line
