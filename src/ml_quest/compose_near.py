# 役割「式で組み立てる」の, 格子のどのマスも, 近くのマスだけを見る同じ規則で値を決め
# るモデル (「1 マス先まで」と書いた行). 大きさを確かめ, 繰り返しで格子を進める課題
# には, この書き方を伝える
import ast
from typing import Any, Mapping

from ml_quest.compose_lines import Fault
from ml_quest.compose_names import size_text
from ml_quest.compose_shapes import Shapes, Sizes

# チャンネルと格子が並ぶものの種類 (書いていなければ, 軸の数から決める)
GRIDS = (None, "wave", "image", "grid")

# 書き方を伝える格子の, 軸 1 つの長さの下限. これより小さい表では, 近くだけを見る
# 規則と全体を見るモデルの差が小さい
WIDE = 5


def near_text(near: int) -> str:
    """
    見る広さの, モデルの行での書き方を返す関数

    Parameters
    ----------
    near: int
        何マス先までを見るか

    Returns
    ----------
    text: str
        例: 1 マス先まで
    """
    text = f"{near} マス先まで"

    return text


def port_sizes(
    shapes: Shapes, network: Mapping[str, Any]
) -> list[tuple[Mapping[str, Any], Sizes]]:
    """
    モデルの受け取るものと出すものの, 1 件の形を並べる関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    network: Mapping[str, Any]
        モデルの形の決まり

    Returns
    ----------
    found: list[tuple[Mapping[str, Any], Sizes]]
        受け取るものか出すものと, その形 (分からなければ None)
    """
    ports = [*network.get("inputs", {}).values(),
             *network.get("outputs", {}).values()]
    found = [
        (port, shapes.data.get(port["data"]) if "data" in port
         else shapes.item(port)) for port in ports
    ]

    return found


def check_near(shapes: Shapes) -> None:
    """
    近くのマスだけを見るモデルの, 受け取るものと出すものが, 同じ大きさの格子かを
    確かめる関数

    大きさがまだ分からないものは確かめない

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
        near = network.get("near")
        if near is None or "inputs" not in network:
            continue
        found = port_sizes(shapes, network)
        sizes = [size for _, size in found
                 if size is not None and None not in size]
        grids = [size[1:] for size in sizes]
        lone = next((port.get("source", port.get("data"))
                     for port, size in found if size == [1]), None)
        message = ""
        if any(len(size) not in (2, 3, 4) for size in sizes) or any(
            port.get("kind") not in GRIDS for port, _ in found
        ):
            message = (
                f"モデル {name} は近くのマスだけを見るので、受け取るものと出すも"
                "のは、チャンネルと格子が並ぶ大きさ (1 x 64、8 x 16 x 16、1 x 12 "
                "x 12 x 12 など) にしてください。"
            )
            grid = next((grid for grid in grids if grid), None)
            if lone and grid is not None:
                axes = ", ".join(["1"] * len(grid))
                sides = ", ".join(map(str, grid))
                spread = f"{lone}_grid"
                message += (
                    f"{lone} は 1 件に 1 つの数なので、「{spread} = reshape({lone}"
                    f", -1, 1, {axes}) * ones(1, 1, {sides})」の行を足して、"
                    f"{lone} の代わりに {spread} を渡すと、格子の全てのマスに同じ"
                    "数が並びます。"
                )
        elif any(grid != grids[0] for grid in grids):
            message = (
                f"モデル {name} は近くのマスだけを見るので、受け取るものと出すも"
                "のの格子の大きさをそろえてください (今は "
                + "、".join(size_text(size) for size in sizes) + ")。"
            )
        elif any((min if network.get("periodic") else max)(grid) < near
                 for grid in grids):
            message = (
                f"モデル {name} の「{near_text(near)}」は、格子の大きさ ("
                f"{size_text(grids[0])}) より広くなっています。マスの数より小さ"
                "い数にしてください。"
            )
        if message:
            number, shown = reading.lines[("names", name)]
            reading.faults.append(Fault("names", number, shown, message))


def note_whole(shapes: Shapes) -> None:
    """
    繰り返しで格子を進めるモデルが, 格子の全体を見ているときに, 近くのマスだけを
    見る書き方を, 確認を求める所に足す関数

    全体を見る方がよい課題もあるので, 直す所にはしない

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ (直す所の無い行のもの)

    Returns
    ----------
    None
    """
    reading = shapes.reading
    called = {
        node.id for loop in shapes.book.loops.values() if loop.steps > 1
        for tree in loop.nexts.values() for node in ast.walk(tree)
        if isinstance(node, ast.Name)
    }
    for name, network in reading.networks.items():
        if name not in called or "near" in network or "copies" in network or (
            not network.get("inputs")
        ):
            continue
        found = port_sizes(shapes, network)
        sizes = [size for _, size in found if size is not None]
        if len(sizes) < len(found) or any(
            port.get("kind") not in GRIDS for port, _ in found
        ) or any(
            len(size) not in (2, 3, 4) or None in size
            or size[1:] != sizes[0][1:] or min(size[1:]) < WIDE
            for size in sizes
        ):
            continue
        number, shown = reading.lines[("names", name)]
        reading.notes.append(Fault(
            "names", number, shown,
            f"{name} は、格子の全体を見て次の値を決めます。どのマスも、近くのマス"
            "だけを見る同じ規則で決まるなら (セルオートマトンや、熱や波の伝わり方"
            f"など)、行の終わりに「{near_text(1)}」を足してください。大きさの違う"
            "格子も受け取れるようになります。",
            f"{shown.rstrip()}, {near_text(1)}"
        ))
