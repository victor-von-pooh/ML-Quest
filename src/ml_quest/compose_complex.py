# 役割「式で組み立てる」の, 式の値が実数か複素数か. 計算はせず, 書いた行だけか
# ら求め, モデルの受け取るものと出すものに書き込む
import ast
from itertools import zip_longest
from typing import Mapping, Optional

from ml_quest.compose_follow import follow_path
from ml_quest.compose_lines import (
    Fault, Reading, plain_line, split_outside
)
from ml_quest.compose_names import size_text
from ml_quest.compose_numbers import arithmetic
from ml_quest.compose_repair import like_written
from ml_quest.compose_shapes import (
    Shapes, followed, passed_places, passed_trees
)
from ml_quest.formula_syntax import parse_formula

# 複素数を渡しても実数を返す関数と, 実数を渡しても複素数を返す関数. istft は, 音
# のような実数の波に戻すものとみなす. 複素数の波に戻すかは, 周波数の数で決まる.
# そのときは, 学習の始めに形を計算した所で, 「複素数」を付けるように伝わる
REAL_RESULTS = ("real", "imag", "abs", "angle", "norm", "count", "mse", "mae",
                "huber", "dist", "chamfer", "cosine", "istft")
COMPLEX_RESULTS = ("complex", "polar", "fft", "ifft", "fft2", "ifft2", "stft")

# 組で返す関数の, いつも実数になる値の番号 (特異値と固有値)
REAL_PLACES = {"svd": 1, "eigh": 0}

# 複素数のまま計算するかを選ぶときに, 必ず伝えること (どちらが良いかは課題に
# よって違う)
CHOICE = ("複素数のまま計算すると学習に 3〜4 倍の時間がかかり、実部と虚部を分け"
          "て渡す方が誤差の小さくなる課題もあります。")


def check_complex(shapes: Shapes, traits: Mapping[str, Mapping]) -> None:
    """
    モデルの受け取るものと出すものが複素数かを決め, 食い違う所を足す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ (直す所の無い行のもの)
    traits: Mapping[str, Mapping]
        画像や配列の名前から, データを入れたときの形の記録 (complex を読む)

    Returns
    ----------
    None
    """
    reading = shapes.reading

    # 出すものは, モデルの行に「複素数」と書いたものと, 複素数と同じ形にす
    # るもの. 途中の量の種類は出すものの種類で決まるので, 先に決める. 既製の
    # モデルには受け取るものの形が無く, ほかのモデルと同じ形にするモデルの形は,
    # 相手の行だけで決まる
    waves = {name for name, trait in traits.items() if trait.get("complex")}
    networks = {name: network for name, network in reading.networks.items()
                if "inputs" in network and "copies" not in network}
    for network in networks.values():
        for port in network["outputs"].values():
            if network.get("complex"):
                port["complex"] = True
    names = complex_names(shapes, waves)
    for network in networks.values():
        for port in network["outputs"].values():
            if port.get("like") in names:
                port["complex"] = True
    names = complex_names(shapes, waves)

    # 受け取るものは, 渡している値で決まる (同じ形にするモデルに渡す値も見る)
    for name, network in networks.items():
        given = zip_longest(*(
            passed_trees(reading, item) for item in reading.networks
            if follow_path(reading, item)[-1] == name
        ), fillvalue=[])
        for place, (port, trees) in enumerate(zip(
            network["inputs"].values(), given
        )):
            passed = next((tree for tree in sum(trees, [])
                           if is_complex(reading, tree, names)), None)
            if passed is not None and network.get("complex"):
                port["complex"] = True
            elif passed is not None and not port.get("complex"):
                number, shown = reading.lines[("names", name)]
                reading.faults.append(Fault(
                    "names", number, shown,
                    unmarked_message(reading, name, place, passed)
                ))
                break
            if port.get("complex"):
                # 座標は実数. 複素数にして渡すなら, 数の並びとして読む
                for item in ("low", "high", "cycles"):
                    port.pop(item, None)
                if port.get("kind") == "coordinate":
                    port.pop("kind")
        network.pop("complex", None)
        check_waved(reading, name)
    if not reading.faults:
        check_answers(reading, names)


def check_waved(reading: Reading, name: str) -> None:
    """
    複素数を受け取るモデルの座標に, 上下する回数を書いていれば, 直す所に足す
    関数

    回数で変わるのは活性化関数の sin で, 複素数を受け取るモデルは, 位相を残す
    別の活性化関数を使う

    Parameters
    ----------
    reading: Reading
        読んだ行 (faults に足す)
    name: str
        モデルの名前

    Returns
    ----------
    None
    """
    ports = reading.networks[name]["inputs"].values()
    waved = [place for port, trees in zip(ports, passed_trees(reading, name))
             if "cycles" in port
             for place in passed_places(port.get("source"), trees)
             if place in reading.cycles]
    if waved and any(port.get("complex") for port in ports):
        number, shown = reading.lines[("names", waved[0])]
        reading.faults.append(Fault(
            "names", number, shown,
            f"モデル {name} は複素数を受け取るので、上下する回数を使えません。"
            f"{waved[0]} の行から回数を消すか、複素数を実部と虚部に分けて渡して"
            "ください。"
        ))


def complex_names(shapes: Shapes, waves: set[str]) -> set[str]:
    """
    値が複素数の名前を, 全ての行から集める関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ (途中の量と繰り返しの構文木を持つもの)
    waves: set[str]
        複素数のデータの名前

    Returns
    ----------
    names: set[str]
        複素数の名前 (括弧なしで書くモデルと, 名前の付いた出力も含む)
    """
    reading = shapes.reading
    names = {
        *waves,
        *(name for name, item in reading.unknowns.items()
          if item.get("complex")),
        *(name for name, item in reading.constants.items()
          if isinstance(item, complex))
    }
    for name in reading.networks:
        ports = followed(reading, name).get("outputs") or {}
        # 同じ形にするモデルは, 出すものの名前だけを自分の行に書ける
        keys = reading.networks[name].get("outputs") or ports
        names.update(key for key, port in zip(keys, ports.values())
                     if port.get("complex") and key in reading.outputs)
        if any(port.get("complex") for port in ports.values()):
            names.add(name)

    # 途中の量と繰り返しは, 互いを使うので, 増えなくなるまで繰り返す
    rows = [
        *shapes.book.rows.items(),
        *(item for loop in shapes.book.loops.values()
          for trees in (loop.starts, loop.nexts) for item in trees.items())
    ]
    before = -1
    while len(names) != before:
        before = len(names)
        names.update(name for name, tree in rows
                     if is_complex(reading, tree, names))

    return names


def is_complex(reading: Reading, node: ast.AST, names: set[str]) -> bool:
    """
    式の値が複素数かを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    node: ast.AST
        式の部分
    names: set[str]
        複素数の名前

    Returns
    ----------
    found: bool
        複素数か
    """
    if isinstance(node, ast.Constant):
        return isinstance(node.value, complex)
    if isinstance(node, ast.Compare):
        return False
    if isinstance(node, ast.Name):
        return node.id in names
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Call):
        place = REAL_PLACES.get(node.value.func.id)
        if place is not None and ast.unparse(node.slice) == str(place):
            return False
    if isinstance(node, ast.Call):
        called = node.func.id
        if called in REAL_RESULTS:
            return False
        if called in COMPLEX_RESULTS or called in reading.models:
            return called in COMPLEX_RESULTS or called in names
        return any(is_complex(reading, item, names) for item in node.args)
    found = any(is_complex(reading, item, names)
                for item in ast.iter_child_nodes(node))

    return found


def unmarked_message(
    reading: Reading, name: str, place: int, passed: ast.AST
) -> str:
    """
    実数を受け取るモデルに複素数を渡しているときの文を作る関数

    直し方が 2 つあり, どちらが良いかは課題で違うので, 写すだけの例は出さない

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        モデルの名前
    place: int
        何番目の受け取るものか (0 から)
    passed: ast.AST
        渡している複素数の式

    Returns
    ----------
    message: str
        選べる 2 つの書き方の文
    """
    line = plain_line(reading.lines[("names", name)][1]).replace("=>", "->")
    head, _, right = line.partition("->")
    called, _, left = head.partition("モデル")
    pieces = split_outside(left.strip().removeprefix("(").removesuffix(")"),
                           ",")
    if place < len(pieces) and pieces[place]:
        pieces[place] = f"複素数 {pieces[place]}"
        marked = ", ".join(pieces)
        marked = f"({marked})" if left.strip().startswith("(") else marked
        shown = f"「{called}モデル {marked} ->{right}」"
    else:
        shown = "受け取るものの前に「複素数」"
    written = like_written(ast.unparse(passed), line)
    message = (
        f"{written} は複素数です。複素数のまま計算するなら、{shown}と書きま"
        f"す。実部と虚部を分けて渡すなら、「実部 = real({written})」「虚部 = "
        f"imag({written})」の 2 行を足し、その 2 つをモデル {name} に渡しま"
        f"す。{CHOICE}"
    )

    return message


def check_answers(reading: Reading, names: set[str]) -> None:
    """
    実数を出すモデルを複素数に合わせている所を, 確認を求める所に足す関数

    差の虚部が残るので, 学習は進むのに, 誤差がある所から下がらなくなる

    Parameters
    ----------
    reading: Reading
        読んだ行 (notes に足す)
    names: set[str]
        複素数の名前

    Returns
    ----------
    None
    """
    for name, item in reading.terms.items():
        tree = parse_formula(item["formula"], reading.models, mixed=True)
        real = next(filter(None, (
            real_model(reading, node, names) for node in ast.walk(tree)
        )), None)
        if real is not None:
            number, shown = reading.lines[("terms", name)]
            port = next(iter(followed(reading, real)["outputs"].values()))
            size = size_text(port["shape"]) if "shape" in port else "1"
            reading.notes.append(Fault(
                "terms", number, shown,
                f"モデル {real} が出すのは実数なので、複素数に合わせても虚部の"
                f"差が残ります。{real} の行の「->」の後を「複素数 {size}」のよ"
                "うに書くと、複素数を出します。"
            ))


def real_model(
    reading: Reading, node: ast.AST, names: set[str]
) -> Optional[str]:
    """
    複素数と比べている, 実数を出すモデルの名前を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    node: ast.AST
        式の部分
    names: set[str]
        複素数の名前

    Returns
    ----------
    name: Optional[str]
        モデルの名前 (比べる所でないか, 食い違いが無ければ None)
    """
    if isinstance(node, ast.Compare):
        pair = [node.left, node.comparators[0]]
    elif isinstance(node, ast.Call) and node.func.id in ("mse", "mae"):
        pair = node.args[:2]
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
        pair = [node.left, node.right]
    else:
        return None
    for side, other in (pair, pair[::-1]):
        side = plain_output(side)
        called = side.func if isinstance(side, ast.Call) else side
        name = getattr(called, "id", None)
        if name in reading.models and name not in names and (
            is_complex(reading, other, names)
        ):
            return name

    return None


def plain_output(node: ast.AST) -> ast.AST:
    """
    微分, 境目の値, 数の掛け算を外し, 元のモデルの呼び出しを返す関数

    どれも, 値が実数か複素数かを変えない

    Parameters
    ----------
    node: ast.AST
        式の部分. 例: -0.5 * d(u, x, x)

    Returns
    ----------
    node: ast.AST
        外した中身. 例: u (外す物が無ければ, そのまま)
    """
    inner: Optional[ast.AST] = node
    while inner is not None:
        node, inner = inner, None
        if isinstance(node, ast.Call) and node.func.id in ("d", "at"):
            inner = node.args[0]
        elif isinstance(node, ast.UnaryOp):
            inner = node.operand
        elif isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Mult, ast.Div)
        ):
            # 実数の数を掛けたものだけ (1j を掛けると複素数になる)
            sides = (node.left, node.right)
            inner = next((side for side, other in (sides, sides[::-1])
                          if arithmetic(other) is not None), None)

    return node
