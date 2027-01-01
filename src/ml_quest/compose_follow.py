# 役割「式で組み立てる」の, 相手を追うモデル (重みを相手にゆっくり近づける
# モデル). 相手と形が違うと学習を始められないので, 形は相手の行だけで決める. 追う
# モデルの行に違う形を書いていたら, 書き出す前に伝える
import ast
from string import digits
from typing import Any, Mapping, Optional

from ml_quest.compose_lines import (
    OPTION, PORT_KINDS, Fault, Reading, plain_line, split_outside
)
from ml_quest.compose_names import size_text
from ml_quest.compose_near import near_text
from ml_quest.compose_shapes import (
    Shapes, called_from, followed, joined_message, passed_trees, wrong_size
)

# 書かなかったときの, モデルの幅と深さ. 持ち主は ML-ModelControl の
# default_spec. ML-Quest の中心は ML-ModelControl に依存しないのでコピーを
# 置き, 入れた環境のテスト (tests/test_compose_follow.py) で同じことを確かめる
DEFAULT_SIZES = {"width": 64, "depth": 3}

# 直す所の文に出す, 幅と深さ, 受け取るものと出すものの名前
SIZE_WORDS = {"width": "幅", "depth": "深さ"}
PORT_WORDS = {"inputs": "受け取るもの", "outputs": "出すもの"}

# 追うモデルの行に要らない決まりの, 初めの語 (形と始めの重みは相手と同じ. 数は
# 「1 マス先まで」の初め)
SHAPE_OPTIONS = ("幅", "深さ", "複素数", "端がつながる", "重み", *digits)


def follow_path(reading: Reading, name: str) -> list[str]:
    """
    追う相手を, 相手のいないモデルまで順にたどって返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        モデルの名前

    Returns
    ----------
    path: list[str]
        初めが name で, 最後が自分の形を持つモデル. 互いに追っていれば, 最後
        は 2 回目に出てきたモデル
    """
    path = [name]
    while "copies" in reading.networks.get(path[-1], {}):
        path.append(reading.networks[path[-1]]["copies"])
        if path[-1] in path[:-1]:
            break

    return path


def follow_fault(reading: Reading, name: str) -> tuple[str, str]:
    """
    追うモデルの行で, 学習を始められない書き方を伝える関数

    値の大きさを使わずに, 行だけで分かることを確かめる

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        追うモデルの名前

    Returns
    ----------
    fault: tuple[str, str]
        何が合わないかの文と, 直した行の例 (無ければ空)
    """
    # 重みを学ぶモデルに着かない追い方
    leader, path = reading.models[name]["follows"], follow_path(reading, name)
    if len(set(path)) < len(path):
        message = (
            f"モデル {name} が追う相手をたどっても、重みを学ぶモデルがありませ"
            f"ん ({' → '.join(path)})。どれか 1 つの「追う」を消し、受け取るも"
            "のと出すものの大きさを書いてください。"
        )
        return message, ""
    if reading.models[name].get("frozen"):
        message = (f"モデル {name} の重みは {leader} を追って変わるので、「固定」"
                   "にはできません。")
        return message, kept_line(reading, name, ("固定",))
    if is_untuned(reading, leader):
        message = (
            f"モデル {leader} は調整の前のモデルで、重みが変わりません。{name} の"
            f"代わりに {leader} を式に書いてください。"
        )
        return message, ""
    if reading.models[leader].get("frozen"):
        message = (
            f"モデル {leader} は固定で、重みが変わりません。{name} に追わせるな"
            f"ら、{leader} の行の「固定」を消してください。固定のまま使うなら、"
            f"{name} の代わりに {leader} を式に書いてください。"
        )
        return message, ""

    # 相手と違う形. 出すものの名前は, 相手と同じ名前を付けられないので, 2 つ
    # 以上なら番号で選ぶ (1 つなら, どの名前でも同じ値)
    network, target = reading.networks[name], followed(reading, name)
    if "pretrained" in target and set(network) != {"copies"}:
        message = (
            f"モデル {name} は学習済みのモデル {leader} の重みを追うので、形は "
            f"{leader} と同じです。{name} の行に、幅や、受け取るものと出すものの大"
            "きさは書けません。"
        )
        return message, short_line(reading, name)
    if len(network.get("outputs", {})) > 1:
        message = (
            f"モデル {name} が出すものは {leader} と同じなので、名前を付けられま"
            f"せん。{name}(…)[0] のように、{leader} の行に書いた順の番号 (0 か"
            "ら) で選んでください。"
        )
        return message, short_line(reading, name)
    options = option_differences(name, leader, network, target)
    ports = port_differences(name, leader, network, target)
    if not options and not ports:
        return "", ""
    example = kept_line(reading, name, SHAPE_OPTIONS) if not ports else (
        "" if reading.models[name].get("inputs") else short_line(reading, name)
    )

    return differing(name, leader, [*options, *ports]), example


def is_untuned(reading: Reading, name: str) -> bool:
    """
    「調整の前」と書いたモデルかを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        モデルの名前

    Returns
    ----------
    untuned: bool
        学習済みのモデルの, 調整の前の重みを使うモデルなら True
    """
    network = reading.networks[name]

    # 全ての重みを調整するモデルの調整の前は, 相手を追わない同じ形のモデル
    untuned = "of" in network or (
        "copies" in network and "follows" not in reading.models[name]
    )

    return untuned


def differing(name: str, leader: str, found: list[str]) -> str:
    """
    追うモデルの形が相手と違うことを伝える文を作る関数

    Parameters
    ----------
    name: str
        追うモデルの名前
    leader: str
        相手の名前
    found: list[str]
        違う所 (1 つ以上)

    Returns
    ----------
    message: str
        直す所の文
    """
    message = (
        f"モデル {name} は {leader} の重みを追うので、形と始めの重みは {leader} と"
        f"同じにします。違う所: {'、'.join(found)}。変えるときは、{leader} の行を"
        "直してください。"
    )

    return message


def option_differences(
    name: str, leader: str, network: Mapping[str, Any],
    target: Mapping[str, Any]
) -> list[str]:
    """
    追うモデルの行に書いた幅などの決まりのうち, 相手と違うものを並べる関数

    Parameters
    ----------
    name: str
        追うモデルの名前
    leader: str
        相手の名前
    network: Mapping[str, Any]
        追うモデルの形の決まり
    target: Mapping[str, Any]
        相手の形の決まり

    Returns
    ----------
    found: list[str]
        違う所 (書いていない決まりは, 相手と同じ. 無ければ空)
    """
    found = []
    for key, word in SIZE_WORDS.items():
        size = target.get(key, DEFAULT_SIZES[key])
        if network.get(key, size) != size:
            usual = "" if key in target else "書いていないので"
            found.append(f"{word} ({name} は {network[key]}、{leader} は{usual} "
                         f"{size})")
    outputs = target.get("outputs", {}).values()
    if network.get("complex") and not any(
        may_be_complex(target, port) for port in outputs
    ):
        found.append(f"複素数 ({name} だけに書いてある)")
    if network.get("periodic") and not target.get("periodic"):
        found.append(f"端がつながる ({name} だけに書いてある)")
    near = network.get("near", target.get("near"))
    if near != target.get("near"):
        found.append(near_text(near) + (
            f" ({leader} は {near_text(target['near'])})" if "near" in target
            else f" ({name} だけに書いてある)"
        ))
    weights = network.get("weights")
    if weights is not None and weights != target.get("weights"):
        found.append(f"始めの重み ({name} の行にもファイルが書いてある)")

    return found


def port_differences(
    name: str, leader: str, network: Mapping[str, Any],
    target: Mapping[str, Any]
) -> list[str]:
    """
    追うモデルの行に書いた受け取るものと出すもののうち, 数か種類が相手と違う
    ものを並べる関数

    Parameters
    ----------
    name: str
        追うモデルの名前
    leader: str
        相手の名前
    network: Mapping[str, Any]
        追うモデルの形の決まり
    target: Mapping[str, Any]
        相手の形の決まり

    Returns
    ----------
    found: list[str]
        違う所 (片方にしか書いていないことは比べない. 無ければ空)
    """
    words = {kind: word for word, kind in reversed(PORT_KINDS.items())}
    found = []
    for part, label in PORT_WORDS.items():
        own, other = (list(item.get(part, {}).values())
                      for item in (network, target))
        if own and other and len(own) != len(other):
            found.append(f"{label}の数 ({name} は {len(own)} つ、{leader} は "
                         f"{len(other)} つ)")
            continue
        for ports in zip(own, other):
            kinds = [port.get("kind") for port in ports]
            if all(kinds) and kinds[0] != kinds[1]:
                found.append(f"{label}の種類 ({name} は{words[kinds[0]]}、"
                             f"{leader} は{words[kinds[1]]})")
            if ports[0].get("complex") and not may_be_complex(
                target, ports[1]
            ):
                found.append(f"{label}の種類 ({name} は複素数、{leader} は実数)")

    return found


def may_be_complex(
    network: Mapping[str, Any], port: Mapping[str, Any]
) -> bool:
    """
    モデルの受け取るものか出すものが, 複素数になりうるかを返す関数

    Parameters
    ----------
    network: Mapping[str, Any]
        モデルの形の決まり
    port: Mapping[str, Any]
        受け取るものか出すものの 1 つ

    Returns
    ----------
    possible: bool
        複素数と書いてあるか, 同じ形にするデータを見ないと分からないか
    """
    possible = bool(network.get("complex") or port.get("complex")
                    or "like" in port)

    return possible


def follow_misfits(shapes: Shapes) -> list[Fault]:
    """
    追うモデルの行に書いた大きさと, 追うモデルに渡している値の大きさのうち,
    相手と合わないものを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ (直す所の無い行のもの)

    Returns
    ----------
    found: list[Fault]
        モデルごとに 1 つまでの直す所 (無いか, 大きさが分からなければ空)
    """
    reading, found = shapes.reading, []
    for name, network in reading.networks.items():
        if "copies" not in network:
            continue
        number, shown = reading.lines[("names", name)]
        leader, target = network["copies"], followed(reading, name)
        sizes = [
            f"{label}の大きさ ({name} は {size_text(own)}、{leader} は "
            f"{size_text(other)})"
            for part, label in PORT_WORDS.items()
            for own, other in port_sizes(shapes, network, target, part)
            if not alike(own, other, part)
        ]
        if sizes:
            bare = reading.models[name].get("inputs")
            found.append(Fault(
                "names", number, shown, differing(name, leader, sizes),
                "" if bare else short_line(reading, name)
            ))
            continue
        passed = [
            (port["shape"], tree, port.get("kind"),
             called_from(shapes, name, tree))
            for port, trees in zip(target.get("inputs", {}).values(),
                                   passed_trees(reading, name))
            for tree in trees if port.get("shape")
        ]
        message = next(filter(None, (
            joined_message(there, name, wanted, tree)
            or passed_message(there, name, wanted, tree, kind)
            for wanted, tree, kind, there in passed
        )), "")
        if message:
            found.append(Fault("names", number, shown, message))

    return found


def passed_message(
    shapes: Shapes, name: str, wanted: list, tree: ast.expr,
    kind: Optional[str] = None
) -> str:
    """
    追うモデルに渡している値の大きさが, 相手の受け取る大きさと違うことを伝える
    関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    name: str
        追うモデルの名前
    wanted: list
        相手が受け取る 1 件の形
    tree: ast.expr
        渡している値の構文木
    kind: Optional[str] = None
        相手が受け取るものの種類 (書いていなければ None)

    Returns
    ----------
    message: str
        直す所の文 (合っているか, 分からなければ空)
    """
    shape = wrong_size(shapes, wanted, tree, kind)
    leader = shapes.reading.networks[name]["copies"]
    message = (
        f"モデル {name} が受け取る大きさは、{leader} と同じ {size_text(wanted)}"
        f" です。渡している値 {ast.unparse(tree)} の 1 件の大きさは "
        f"{size_text(shape)} なので、合いません。"
    ) if shape else ""

    return message


def port_sizes(
    shapes: Shapes, network: Mapping[str, Any], target: Mapping[str, Any],
    part: str
) -> list[tuple[list, list]]:
    """
    追うモデルの行に書いた大きさと, 相手の大きさを組にする関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    network: Mapping[str, Any]
        追うモデルの形の決まり
    target: Mapping[str, Any]
        相手の形の決まり
    part: str
        inputs か outputs

    Returns
    ----------
    sizes: list[tuple[list, list]]
        1 件の形の組 (どちらかが分からないものは除く)
    """
    pairs = zip(network.get(part, {}).values(), target.get(part, {}).values())
    sizes = [(shapes.item(own), shapes.item(other)) for own, other in pairs]
    sizes = [pair for pair in sizes
             if all(shape and None not in shape for shape in pair)]

    return sizes


def alike(own: list, other: list, part: str) -> bool:
    """
    2 つの大きさが, 同じ形のモデルで足りるかを返す関数

    Parameters
    ----------
    own: list
        追うモデルの行に書いた 1 件の形
    other: list
        相手の 1 件の形
    part: str
        inputs か outputs

    Returns
    ----------
    fits: bool
        同じか, 受け取るものが画像や波形で, 縦と横や長さだけが違うか (その
        ようなモデルは, 違う大きさでも使える)
    """
    fits = own == other or part == "inputs" and (
        len(own) == len(other) > 1
        and (own[0] == other[0] or own[-1] == other[-1])
    )

    return fits


def kept_line(reading: Reading, name: str, dropped: tuple[str, ...]) -> str:
    """
    追うモデルの行から, 要らない決まりを消した行を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        追うモデルの名前
    dropped: tuple[str, ...]
        消す決まりの, 初めの語

    Returns
    ----------
    line: str
        直した行. 例: T: モデル 8 -> 2, G を 0.01 で追う
    """
    head, _, body = plain_line(
        reading.lines[("names", name)][1]
    ).partition(":")
    kept = [piece for piece in split_outside(body, ",")
            if not (OPTION.match(piece) and piece.startswith(dropped))]
    line = f"{head.strip()}: {', '.join(kept)}"

    return line


def short_line(reading: Reading, name: str) -> str:
    """
    形を書かずに, 相手を追うことだけを書いた行を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        追うモデルの名前

    Returns
    ----------
    line: str
        直した行. 例: T: モデル, G を 0.01 で追う
    """
    model = reading.models[name]
    line = f"{name}: モデル, {model['follows']} を {model['rate']:g} で追う"

    return line
