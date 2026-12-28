# 役割「式で組み立てる」の式のうち, 値がとびとびに変わるもの. 個数, 順位, 四捨五入
# などを通ると, 求める値を少し動かしても式の値が変わらないので, 勾配では小さくで
# きない. 計算はしないので PyTorch を読まない
import ast

from ml_quest.compose_lines import Reading
from ml_quest.compose_shapes import Shapes
from ml_quest.formula_book import Book
from ml_quest.formula_syntax import parse_formula

# 値がとびとびに変わり, 勾配がどこでも 0 の関数
STEPPED = ("argmax", "argmin", "argsort", "ceil", "count", "floor", "int",
           "one_hot", "pick", "round", "sign")

# 初めの値だけが滑らかに伝わる関数 (後ろに並べるのは番号と数)
GROUPED = ("sum_at", "min_at", "max_at")


def stepped_terms(reading: Reading) -> dict[str, str]:
    """
    学ぶものを少し動かしても値が変わらず, とびとびにしか変わらない式を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (式はどれも読めたもの)

    Returns
    ----------
    found: dict[str, str]
        小さくするものと守る条件の名前から, とびとびにしか伝わらない学ぶものの名
        前 (無ければ空). どの学ぶものもとびとびにしか伝わらない式と, どの式にも
        とびとびにしか伝わらない学ぶもの (発注する在庫の境目など) を集める
    """
    book = Shapes(reading, {}).book
    learned = [*reading.unknowns, *(
        name for name, item in reading.models.items()
        if not any(item.get(key) for key in ("frozen", "follows", "of"))
    )]
    smooth: dict[str, list[str]] = {}
    jumping: dict[str, list[str]] = {}
    for name, item in reading.terms.items():
        tree = parse_formula(item["formula"], reading.models)
        moved = [key for key in learned if key in item.get("moves", learned)
                 and is_moved(book, tree, key, True)]
        smooth[name] = [key for key in moved
                        if is_moved(book, tree, key, False)]
        jumping[name] = [key for key in moved if key not in smooth[name]]
    helped = {key for keys in smooth.values() for key in keys}
    found = {}
    for name, keys in jumping.items():
        lost = [key for key in keys if key not in helped or not smooth[name]]
        found.update({name: lost[0]} if lost else {})

    return found


def is_moved(
    book: Book, tree: ast.expr, learned: str, jumps: bool
) -> bool:
    """
    学ぶものを動かすと, 式の値が変わるかを返す関数

    Parameters
    ----------
    book: Book
        途中の量と繰り返し
    tree: ast.expr
        小さくするものか, 守る条件の構文木
    learned: str
        求める値か, 学習するモデルの名前
    jumps: bool
        とびとびに変わることも, 変わるとみなすか. False なら, 滑らかに変わる
        ときだけ

    Returns
    ----------
    moved: bool
        変わるなら True
    """
    # 守る条件の全体は, 左右の差が変わるかを見る
    waiting: list[ast.AST] = [tree.left, *tree.comparators] if isinstance(
        tree, ast.Compare
    ) else [tree]
    seen: set[str] = set()
    while waiting:
        node = waiting.pop()
        if isinstance(node, ast.Name):
            name = book.outputs.get(node.id, node.id)
            if name == learned:
                return True
            if name in seen:
                continue
            seen.add(name)
            loop = book.owners.get(name)
            waiting += [book.rows[name]] if name in book.rows else (
                [] if loop is None else [loop.starts[name], loop.nexts[name]]
            )
        elif jumps:
            waiting += ast.iter_child_nodes(node)
        else:
            waiting += smooth_parts(node)

    return False


def smooth_parts(node: ast.AST) -> list[ast.AST]:
    """
    値を少し動かすと, 式の値も少し変わる部分だけを返す関数

    Parameters
    ----------
    node: ast.AST
        式の部分 (名前を除く)

    Returns
    ----------
    parts: list[ast.AST]
        中の部分. 比べた結果, 番号, 個数のように, とびとびに変わる所は除く
    """
    parts: list[ast.AST] = [*ast.iter_child_nodes(node)]
    if isinstance(node, ast.Compare):
        parts = []
    elif isinstance(node, ast.Subscript):
        parts = [node.value]
    elif isinstance(node, ast.Call):
        name = node.func.id
        if name in STEPPED:
            parts = []
        elif name == "where":
            parts = node.args[1:]
        elif name in GROUPED:
            parts = node.args[:1]

    return parts
