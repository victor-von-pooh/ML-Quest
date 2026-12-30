# 役割「式で組み立てる」の, 式の値の大きさの計算. モデルが受け取る値の大きさ
# を, 書かなくても式から決められるようにする. 大きさだけをたどり, 値は計算し
# ない. 画面が書いた行をその場で確かめるので, PyTorch を読まない
import ast
import math
import re
from typing import (
    Any, Callable, Container, Iterable, Mapping, Optional, Union
)

from ml_quest.compose_numbers import NAME, arithmetic, number_of
from ml_quest.compose_lines import (
    PORT_KINDS, Reading, plain_line
)
from ml_quest.compose_names import PER_NAMES, size_text
from ml_quest.formula_book import PROGRESS, STEP, Book, Loop
from ml_quest.formula_syntax import (
    CONSTANTS, FormulaError, formula_names, parse_formula
)

# 1 回に計算する件数の軸 (数は設定で決まるので, ここでは決めない)
ROWS = "件数"

# グラフのデータの値の, 件数の軸 (頂点と辺とグラフは, 数が違う)
PER_ROWS = {per: f"{word}の数" for per, word in PER_NAMES.items()}

# 件数の軸から, 並ぶもの 1 つの呼び名
ROW_WORDS = {ROWS: "件", **{PER_ROWS[per]: word
                            for per, word in PER_NAMES.items()}}

# 軸の大きさ (None は分からない軸) と, 値の大きさ (None は軸の数も分から
# ない値)
Size = Union[int, str, None]
Sizes = Optional[list]

# 繰り返しの外の式を表す名前 (繰り返しの名前には付けられない)
OUTSIDE = ""

# 軸の数とチャンネルの数を比べられる種類ごとの, チャンネルか列の軸の場所と, 1 件
# の形に書く軸の数の下限と上限. 点の集まりのほかは, チャンネルか列が 1 つなら, そ
# の軸を省いて書ける (下限は, 省いたときの数)
CHANNEL_PLACES = {
    "image": (0, 2, 3), "wave": (0, 1, 2), "grid": (0, 1, 4),
    "series": (-1, 1, 2), "points": (-1, 2, 2)
}

# 引数と同じ大きさの値を返す関数 (引数が 2 つ以上なら, 広げてそろえた大きさ)
SAME_SIZE = (
    "abs", "sqrt", "exp", "log", "sin", "cos", "tan", "atan2", "sinh",
    "cosh", "tanh", "sigmoid", "relu", "softplus", "softmax", "log_softmax",
    "cdf", "sign", "round", "floor", "ceil", "int", "clip", "where", "real",
    "imag", "conj", "angle", "complex", "polar", "cumsum", "cumprod", "sort",
    "argsort", "fft", "ifft", "fft2", "ifft2", "inv", "expm", "cross", "stop",
    "noise", "uniform_noise"
)

# 全体か 1 つの軸をまとめる関数と, 1 つの数を返す関数
REDUCED = ("mean", "sum", "prod", "var", "std", "norm", "logsumexp", "count",
           "max", "min", "argmax", "argmin")
SINGLE = ("chamfer", "mse", "mae", "huber", "ce", "bce", "kl", "gauss_kl",
          "nce")

# 番号ごとにまとめる関数と, 方程式を解く関数
GROUPED = ("sum_at", "min_at", "max_at")
SOLVERS = ("solve", "lstsq")

# 複素数になることのある書き方 (stft の周波数の数が, 実数の波と変わる)
COMPLEX_CALLS = ("complex", "polar", "conj", "fft", "ifft", "fft2", "ifft2",
                 "stft", "istft")


class Shapes:
    def __init__(
        self, reading: Reading, data: Mapping[str, Optional[list]],
        place: Optional[str] = None,
        held: Optional[Mapping[str, Sizes]] = None
    ):
        # 読んだ行と, データの名前から 1 件の形を保存
        self.reading = reading
        self.data = dict(data)

        # どの式の大きさかを保存. 繰り返しの中の式なら, その繰り返しの名前
        # (ほかの繰り返しの状態は, 全ての回数の値を並べたもの). 外の式なら
        # OUTSIDE. None なら, どの状態も 1 回分の値とみなす
        self.place = place

        # 途中の量, 繰り返し, 式で書いた決まっている値の構文木を保存
        settled = {name: text for name, text in reading.constants.items()
                   if isinstance(text, str)}
        self.book = Book(
            reading.models, {**settled, **reading.values}, reading.loops
        )

        # 求めた大きさと, 求めている途中の名前を保存. 外側の繰り返しの状態と,
        # 件数を数えたデータの大きさ (held) は, 先に決まっている
        self.held = dict(held or {})
        self.found: dict[str, Sizes] = dict(self.held)
        self.busy: set[str] = set()

        # 途中の量の名前から, 足した軸をたどった結果 (1 つの名前は 1 度だけたどる)
        self.ways: dict[str, str] = {}
        self.owned: dict[str, dict[int, Optional[ast.expr]]] = {}

        # 繰り返しの外でだけ使う途中の量 (場[-1] など) の, 大きさを求めるものの
        # 入れ物を用意
        self.outer: Optional[Shapes] = None
        self.stepped: frozenset = frozenset()

    def named(self, name: str) -> Sizes:
        """
        名前の値の大きさを返す関数

        Parameters
        ----------
        name: str
            名前

        Returns
        ----------
        sizes: Sizes
            件数の軸を含む大きさ (分からなければ None)
        """
        # 自分自身に戻る式の間違いは, 突き合わせの方で伝える
        if name in self.found:
            return self.found[name]
        if name in self.busy:
            return None
        self.busy.add(name)
        self.found[name] = self.worked(name)
        self.busy.discard(name)

        return self.found[name]

    def worked(self, name: str) -> Sizes:
        """
        名前の値の大きさを, 書いた行の種類ごとに求める関数

        Parameters
        ----------
        name: str
            名前

        Returns
        ----------
        sizes: Sizes
            大きさ (分からなければ None)
        """
        reading = self.reading
        sizes: Sizes = None
        if name in (*CONSTANTS, STEP, PROGRESS):
            sizes = []
        elif name in self.data:
            shape = self.data[name]
            per = reading.graph.get(name, {}).get("per")
            rows = PER_ROWS.get(per, ROWS)
            sizes = None if shape is None else [rows, *shape]
        elif name in reading.places:
            place = reading.places[name]
            sizes = [ROWS, place.get("size", 1) if isinstance(place, dict)
                     else 1]
        elif name in reading.texts:
            # 文の長さは, 1 回に渡す組ごとに変わる
            sizes = [ROWS, None]
        elif name in reading.unknowns:
            # 順番は, 並べる数が最後の軸になる
            item = reading.unknowns[name]
            sizes = [*self.count_axis(item), *(item.get("shape") or []),
                     *([item["order"]] if "order" in item else [])]
        elif name in self.book.rows:
            shapes = self if self.place is not None else self.outside(name)
            sizes = shapes.tree(self.book.rows[name])
        elif name in reading.constants:
            sizes = table_sizes(reading.constants[name])
        elif name in self.book.owners:
            loop = self.book.owners[name]
            sizes = self.state(name) if self.place in (None, loop.name) else (
                history_sizes(loop, type(self)(
                    reading, self.data, loop.name, self.settled()
                ).named(name))
            )
        elif name in reading.outputs or name in reading.models:
            owner = reading.outputs.get(name, name)
            given = [self.named(item) for item in
                     reading.models[owner].get("inputs") or []]
            sizes = self.output(owner, name if name != owner else None, given)

        return sizes

    def outside(self, name: str) -> "Shapes":
        """
        どの式の大きさかを決めていないときに, 途中の量の大きさを求めるものを返す
        関数

        Parameters
        ----------
        name: str
            途中の量の名前

        Returns
        ----------
        shapes: Shapes
            繰り返しの中で使う途中の量なら, 状態を 1 回分の値とみなすもの (自分
            自身). 外でだけ使うなら, 全ての回数の値を並べたものとみなすもの
        """
        if self.outer is None:
            self.outer = self if not self.book.loops else type(self)(
                self.reading, self.data, OUTSIDE, self.held
            )
            self.stepped = stepped_names(self.book)

        return self if name in self.stepped else self.outer

    def count_axis(self, item: Mapping) -> list[Size]:
        """
        求める値の形の先頭に付く, 件数の軸を返す関数

        Parameters
        ----------
        item: Mapping
            求める値の設定

        Returns
        ----------
        axis: list[Size]
            データの 1 件ごとに求める値なら, 件数の軸 1 つ (グラフのデータの 1
            件は, 1 枚のグラフ). ほかの値では空
        """
        rows = PER_ROWS["graph"] if self.reading.graph else ROWS

        return [rows] if item.get("each") else []

    def settled(self) -> dict[str, Sizes]:
        """
        内側の繰り返しを計算するときに, 決まっている状態の大きさを返す関数

        互いの値を使う 2 つの繰り返しを, 終わりなくたどらないために渡す

        Parameters
        ----------
        None

        Returns
        ----------
        sizes: dict[str, Sizes]
            今の繰り返しと, その外側の繰り返しの状態の, 1 回分の大きさ
        """
        sizes = {
            name: self.found[name] for name, loop in self.book.owners.items()
            if name in self.found and (loop.name == self.place
                                       or name in self.held)
        }

        return sizes

    def is_single(self, model: str) -> Optional[bool]:
        """
        1 列の値を 1 つだけ受け取るモデルかを返す関数

        Parameters
        ----------
        model: str
            モデルの名前

        Returns
        ----------
        single: Optional[bool]
            座標かデータの名前を 1 つだけ受け取り, その 1 件が 1 つの数なら
            True (1 件の形が分からないデータなら None)
        """
        names = self.reading.models[model].get("inputs") or []
        read = len(names) == 1 and (
            names[0] in self.data or names[0] in self.reading.places
        )
        sizes = self.named(names[0]) if read else [ROWS]
        single = None if sizes is None else sizes[1:] == [1]

        return single

    def state(self, name: str) -> Sizes:
        """
        繰り返しの状態の大きさを返す関数

        Parameters
        ----------
        name: str
            状態の名前

        Returns
        ----------
        sizes: Sizes
            大きさ (始めの値が 0 のような 1 つの数なら, 次の値に合わせる. 回
            を進めるたびに変わり続けるなら None)
        """
        loop = self.book.owners[name]
        starts = {state: self.tree(tree)
                  for state, tree in loop.starts.items()}
        kept, held = dict(self.found), self.busy

        # 一緒に進む状態は互いを使うので, 始めの値の大きさから, 変わらなくな
        # るまで進める. 1 つの状態の大きさは, 状態の数だけ進めれば全てに伝わ
        # る. 状態を使う途中の量は, 進めるたびに求め直し
        before, after = {}, starts
        for _ in range(2 * len(starts) + 1):
            if after == before:
                break
            before = after
            self.found, self.busy = {**kept, **before}, set()
            after = {state: spread(starts[state], self.tree(tree))
                     for state, tree in loop.nexts.items()}
        sizes = {state: size if size == before[state] else None
                 for state, size in after.items()}
        self.found, self.busy = {**kept, **sizes}, held

        return sizes[name]

    def output(
        self, model: str, output: Optional[str], given: list[Sizes]
    ) -> Sizes:
        """
        モデルが出す値の大きさを返す関数

        Parameters
        ----------
        model: str
            モデルの名前
        output: Optional[str]
            出すものの名前 (1 つだけのモデルでは None)
        given: list[Sizes]
            渡した値の大きさ

        Returns
        ----------
        sizes: Sizes
            大きさ (分からなければ None)
        """
        # 形から探す式は, 受け取った値を位置ごとに計算する
        if model == self.reading.law:
            return spread(*given)
        network = followed(self.reading, model)
        if "reads" in network:
            # 位置と特徴の数, 潜在表現の大きさは, 公開のモデルを読むまで分からな
            # い. 潜在表現から戻した画像は, 3 つの色を持つ. 文は 1 つに 1 本の特
            # 徴になる
            rows = given[0][:1] if given and given[0] else [ROWS]
            sizes = [*rows, *(
                [3, None, None] if network.get("part") == "decoder"
                else [None] * (3 if "part" in network else 1 if (
                    network.get("whole") or network["reads"] == "text"
                ) else 2)
            )]
            return sizes
        # 式で使う名前は, 定義の出力の名前と違うことがある (日本語の名前など)
        outputs = dict(network.get("outputs") or {})
        ports = list(outputs.values())
        outputs.update(zip(
            self.reading.models[model].get("outputs") or [], ports
        ))
        port = outputs.get(output) if output else (
            ports[0] if len(ports) == 1 else None
        )
        shape = None if port is None else self.item(port)
        if shape is None:
            return None

        # 数だけを渡した値の件数は, 学習のコードが決める
        if given and not any(item is None or item for item in given):
            return [None, *shape]

        # 件数の軸は, 渡した値と同じ
        first = given[0] if given else None
        if first and len(first) == 1 and first != [1]:
            single = self.is_single(model)
            if single is not False:
                # 並べた点を渡すと, 出力も同じ並び
                return None if single is None else [
                    *first, *(shape if shape != [1] else [])
                ]
        received = next(iter((network.get("inputs") or {}).values()), {})
        width = len(received["shape"]) if "shape" in received else (
            None if first is None else max(len(first) - 1, 0)
        )
        rows = [ROWS] if not first or width is None else (
            first[:len(first) - width] or [ROWS]
        )
        # 画像や波形のモデルは, 書いた大きさ (データをそのまま受け取るなら, 今
        # のデータの形) と違う大きさでも使える. data は, 行を読み終えるまでは
        # source に入っている
        wanted = received.get("shape", self.data.get(
            received.get("data", received.get("source"))
        ))
        if self.place is not None and width and width > 1 and first and (
            first[-width:] != wanted
        ):
            shape = [None] * len(shape)
        sizes = [*rows, *shape]

        return sizes

    def answered(self, node: ast.Call, output: Optional[str]) -> Sizes:
        """
        関数の形で呼んだモデルが出す値の大きさを返す関数

        Parameters
        ----------
        node: ast.Call
            モデルの呼び出しの構文木
        output: Optional[str]
            出すものの名前 (1 つだけのモデルでは None)

        Returns
        ----------
        sizes: Sizes
            大きさ (分からなければ None)
        """
        # 入れたデータは, 形が分からなくても 1 件ずつ並ぶ. 計算した値は, 軸の
        # 数が分からなければ, 出す値の軸の数も分からない
        given = [self.tree(item) for item in node.args]
        read = [isinstance(item, ast.Name) and item.id in self.data
                for item in node.args]
        unclear = bool(given) and given[0] is None and not read[0]
        sizes = None if unclear else self.output(node.func.id, output, given)

        return sizes

    def item(self, port: Mapping) -> Sizes:
        """
        モデルが受け取るものか出すものの, 1 件の形を返す関数

        Parameters
        ----------
        port: Mapping
            shape, source, like のどれかを持つ決まり

        Returns
        ----------
        shape: Sizes
            1 件の形 (分からなければ None)
        """
        name = port.get("like") or port.get("source")
        shape = port.get("shape")
        if shape is None and name is not None:
            shape = item_shape(self.named(name))

        return shape

    def tree(self, node: ast.AST) -> Sizes:
        """
        式の値の大きさを返す関数

        Parameters
        ----------
        node: ast.AST
            式の構文木

        Returns
        ----------
        sizes: Sizes
            大きさ (分からなければ None)
        """
        sizes: Sizes = None
        if isinstance(node, ast.Constant):
            sizes = []
        elif isinstance(node, ast.Name):
            sizes = self.named(node.id)
        elif isinstance(node, ast.UnaryOp):
            sizes = self.tree(node.operand)
        elif isinstance(node, ast.BinOp):
            pair = (self.tree(node.left), self.tree(node.right))
            sizes = (product_sizes(*pair) if isinstance(node.op, ast.MatMult)
                     else spread(*pair))
        elif isinstance(node, ast.Compare):
            sizes = spread(self.tree(node.left),
                           self.tree(node.comparators[0]))
        elif isinstance(node, ast.Subscript):
            sizes = self.chosen(node)
        elif isinstance(node, ast.Call):
            sizes = self.called(node)

        return sizes

    def called(self, node: ast.Call) -> Sizes:
        """
        関数かモデルを呼んだ値の大きさを返す関数

        Parameters
        ----------
        node: ast.Call
            呼び出しの構文木

        Returns
        ----------
        sizes: Sizes
            大きさ (決まりの分からない関数なら None)
        """
        name, given = node.func.id, node.args
        dim = next((item.value for item in node.keywords
                    if item.arg == "dim"), None)
        axis = None if dim is None else self.count(dim, signed=True)
        sizes: Sizes = None
        if name in self.reading.models:
            sizes = self.answered(node, None)
        elif name == "d":
            sizes = self.tree(given[-1])
        elif name == "at":
            # 点の数だけが替わる
            sizes = self.tree(given[0])
            sizes = [None, *sizes[1:]] if sizes else sizes
        elif name in REDUCED and len(given) == 1:
            sizes = folded_sizes(self.tree(given[0]), axis, dim is None, any(
                item.arg == "keepdim" and item.value.value
                for item in node.keywords
            ))
        elif name in (*SAME_SIZE, "max", "min"):
            sizes = spread(*(self.tree(item) for item in given))
        elif name in SINGLE:
            sizes = []
        elif name in ("cat", "stack"):
            sizes = joined([self.tree(item) for item in given], axis or 0,
                           name == "stack")
        elif name in COUNTED:
            sizes = COUNTED[name]([self.count(item, signed=True)
                                   for item in given])
        elif name in ("reshape", "one_hot"):
            sizes = self.tree(given[0])
            counts = [self.count(item, signed=True) for item in given[1:]]
            sizes = reshaped(sizes, counts) if name == "reshape" else (
                None if sizes is None else [*sizes, *counts]
            )
        elif name in GROUPED:
            sizes = grouped_sizes(self.tree(given[0]), self.tree(given[1]),
                                  self.slots(given[2]), axis or 0)
        elif name == "einsum":
            sizes = contracted_sizes(
                given[0].value, [self.tree(item) for item in given[1:]]
            )
        elif name == "between":
            sizes = divided_rows(self.tree(given[0]), self.count(given[1]))
        elif name in SOLVERS:
            sizes = solved_sizes(*(self.tree(item) for item in given[:2]))
        elif name == "stft":
            sizes = framed_sizes(self.tree(given[0]), *(
                self.count(item) for item in given[1:]
            ), self.is_real(given[0]))
        elif name == "istft":
            sizes = self.waved(node)
        elif name == "conv":
            sizes = filtered_sizes(*(self.tree(item) for item in given), {
                item.arg: self.count(item.value) for item in node.keywords
            })
        elif name == "diff":
            sizes = next_gaps(self.tree(given[0]),
                              -1 if dim is None else axis)
        elif name in ARRANGED:
            sizes = ARRANGED[name](*(self.tree(item) for item in given))

        return sizes

    def slots(self, node: ast.AST) -> Size:
        """
        番号ごとにまとめる関数の 3 つ目から, 番号の数を返す関数

        Parameters
        ----------
        node: ast.AST
            数か, 長さを合わせる並びの構文木

        Returns
        ----------
        size: Size
            番号の数 (分からなければ None)
        """
        sizes = self.tree(node)
        size = sizes[0] if sizes else self.count(node)

        return size

    def waved(self, node: ast.Call) -> Sizes:
        """
        周波数と時刻の表を戻した, 波形の大きさを返す関数

        Parameters
        ----------
        node: ast.Call
            istft の呼び出し

        Returns
        ----------
        sizes: Sizes
            最後の 2 つの軸を, 波形の長さに替えた大きさ
        """
        table = self.tree(node.args[0])
        if table is None or len(table) < 2:
            return None
        step, times = self.count(node.args[2]), table[-1]
        length: Size = None
        if len(node.args) > 3:
            # 長さか, 長さを合わせる波形
            wave = self.tree(node.args[3])
            length = wave[-1] if wave else self.count(node.args[3])
        elif isinstance(times, int) and step:
            length = (times - 1) * step
        sizes = [*table[:-2], length]

        return sizes

    def returns_real(self, node: ast.AST) -> bool:
        """
        周波数と時刻の表を, 実数の波に戻す呼び出しかを返す関数

        Parameters
        ----------
        node: ast.AST
            式の部分

        Returns
        ----------
        real: bool
            istft の呼び出しで, 周波数の数が実数の波のものなら True
        """
        if not isinstance(node, ast.Call) or node.func.id != "istft":
            return False
        table, window = self.tree(node.args[0]), self.count(node.args[1])
        real = bool(table and window) and len(table) > 1 and (
            table[-2] == window // 2 + 1
        )

        return real

    def is_real(self, node: ast.AST) -> bool:
        """
        式の値が, 必ず実数だと言えるかを返す関数

        Parameters
        ----------
        node: ast.AST
            式の構文木

        Returns
        ----------
        real: bool
            複素数になりうる値を使わなければ True (入れたデータの array と
            target は, 複素数のことがある)
        """
        waiting, seen = [node], set()
        while waiting:
            item = waiting.pop()
            if self.returns_real(item):
                continue
            if isinstance(item, ast.Constant) and isinstance(
                item.value, complex
            ) or isinstance(item, ast.Call) and item.func.id in COMPLEX_CALLS:
                return False
            if not isinstance(item, ast.Name) or item.id in seen:
                waiting += ast.iter_child_nodes(item)
                continue
            seen.add(item.id)
            owner = self.reading.outputs.get(item.id, item.id)
            if item.id in ("array", "target") and item.id in self.data or (
                followed(self.reading, owner).get("complex")
            ):
                return False
            loop = self.book.owners.get(item.id)
            waiting += [self.book.rows[item.id]] if (
                item.id in self.book.rows
            ) else [] if loop is None else [
                *loop.starts.values(), *loop.nexts.values()
            ]

        return True

    def count(self, node: ast.AST, signed: bool = False) -> Optional[int]:
        """
        式に書いた整数を返す関数

        Parameters
        ----------
        node: ast.AST
            式の構文木 (決まっている値の名前も使える)
        signed: bool = False
            負の数も読むか (後ろから数える番号と, 残りを表す -1)

        Returns
        ----------
        count: Optional[int]
            整数 (決まった数でなければ None)
        """
        if not isinstance(node, ast.expr) or isinstance(
            node, (ast.Slice, ast.Tuple)
        ):
            return None
        text = ast.unparse(node)
        for name in set(re.findall(NAME, text)):
            value = self.reading.constants.get(name)
            if isinstance(value, (int, float)):
                text = re.sub(rf"(?<![\w.]){re.escape(name)}(?!\w)",
                              f"({value})", text)
        number = number_of(text)
        count = None if number is None or number != int(number) or (
            number < 0 and not signed
        ) else int(number)

        return count

    def drawn(self, node: ast.AST) -> Sizes:
        """
        整数の乱数を, 書いた数のとおりに並ぶ値として, 大きさを返す関数

        データの件を引く乱数は, 1 つ目の軸を件数とみなす. 画素のように件でない
        ものを引くときは, 書いた数がそのまま大きさになる

        Parameters
        ----------
        node: ast.AST
            式の構文木

        Returns
        ----------
        sizes: Sizes
            大きさ (分からなければ None)
        """
        source = named_row(self.book.rows, node)
        random = isinstance(source, ast.Call) and source.func.id == "randint"
        sizes = as_written([
            self.count(item) for item in source.args[1:]
        ]) if random else self.tree(node)

        return sizes

    def chosen(self, node: ast.Subscript) -> Sizes:
        """
        [ ] で選んだ値の大きさを返す関数

        Parameters
        ----------
        node: ast.Subscript
            添字の構文木

        Returns
        ----------
        sizes: Sizes
            大きさ (分からなければ None)
        """
        index = node.slice
        parts = index.elts if isinstance(index, ast.Tuple) else [index]

        # 2 つ以上を出すモデルの, 何番目か (途中の量に名前を付けた出力も)
        source = named_row(self.book.rows, node.value)
        if isinstance(source, ast.Call) and source.func.id in PARTS:
            place = self.count(index)
            parts = PARTS[source.func.id](*map(self.drawn, source.args))
            sizes = parts[place] if place in range(len(parts)) else None

            return sizes
        if isinstance(source, ast.Call):
            model = source.func.id
            names = list(followed(self.reading, model).get("outputs") or {})
            place = self.count(index)
            if len(names) > 1:
                sizes = self.answered(source, names[place]) if (
                    place is not None and place < len(names)
                ) else None
                return sizes

        # 軸ごとの, 範囲か番号
        sizes = self.tree(node.value)
        if sizes is None or len(parts) > len(sizes):
            return None
        if len(parts) > 1 and not any(
            isinstance(part, ast.Slice) for part in parts
        ):
            # 全ての軸を番号で選ぶ費用[人, 仕事] は, 番号どうしをそろえた大き
            # さになる (1 つの番号は, どの大きさにもそろう)
            picked = spread(*(
                [] if self.count(part, signed=True) is not None
                else self.tree(part) for part in parts
            ))
            sizes = None if picked is None else [*picked, *sizes[len(parts):]]

            return sizes
        kept: list = []
        for size, part in zip(sizes, parts):
            if isinstance(part, ast.Slice):
                kept.append(self.ranged(size, part))
            elif self.count(part, signed=True) is None:
                # 番号の並びで選ぶと, その並びの大きさが入る (今の回数のよう
                # な 1 つの番号なら, 何も入らない)
                inner = self.tree(part)
                if inner is None or inner and len(parts) > 1 and any(
                    not isinstance(item, ast.Slice) for item in parts
                    if item is not part
                ):
                    return None
                kept.extend(inner)
        sizes = [*kept, *sizes[len(parts):]]

        return sizes

    def ranged(self, size: Size, part: ast.Slice) -> Size:
        """
        1 つの軸から範囲で選んだ後の, 軸の大きさを返す関数

        Parameters
        ----------
        size: Size
            選ぶ前の大きさ
        part: ast.Slice
            範囲の構文木

        Returns
        ----------
        chosen: Size
            選んだ後の大きさ (選べる値が無ければ 0, 分からなければ None)
        """
        places = (part.lower, part.upper, part.step)
        ends = [None if end is None else self.count(end, signed=True)
                for end in places]
        chosen = slice_size(size, ends, [end is not None for end in places])

        return chosen


def history_sizes(loop: Loop, sizes: Sizes) -> Sizes:
    """
    繰り返しの全ての回数の値を並べた, 状態の大きさを返す関数

    Parameters
    ----------
    loop: Loop
        繰り返し
    sizes: Sizes
        1 回分の大きさ

    Returns
    ----------
    stacked: Sizes
        始めの値と, 1 回ごとの値を並べた大きさ (分からなければ None)
    """
    stacked = None if sizes is None else [loop.steps + 1, *sizes]

    return stacked


def table_sizes(item: object) -> Sizes:
    """
    数の表の大きさを返す関数

    Parameters
    ----------
    item: object
        数か, 入れ子のリスト

    Returns
    ----------
    sizes: Sizes
        大きさ
    """
    sizes = []
    while isinstance(item, list):
        sizes.append(len(item))
        item = item[0] if item else None

    return sizes


def one_row(sizes: Sizes) -> Sizes:
    """
    件数の軸を除いた, 1 件の形を返す関数

    Parameters
    ----------
    sizes: Sizes
        値の大きさ

    Returns
    ----------
    shape: Sizes
        1 件の形 (分からない軸があるか, 8 個の数のように, 8 件か 8 列かを
        決められなければ None). 1 つの数は, ML-Found が件数の分だけ並べて
        渡すので 1 列
    """
    shape = None
    if sizes is not None:
        shape = sizes[1:] if sizes else [1]
        if not all(isinstance(size, int) for size in shape) or (
            len(sizes) == 1 and isinstance(sizes[0], int)
        ):
            shape = None

    return shape


def stepped_names(book: Book) -> frozenset:
    """
    繰り返しの次の値の式で使う名前を, 途中の量とモデルが受け取る名前もたどって集
    める関数

    Parameters
    ----------
    book: Book
        途中の量と繰り返しの式

    Returns
    ----------
    names: frozenset
        名前 (繰り返しの状態も含む)
    """
    seen: set[str] = set()
    waiting = [name for loop in book.loops.values()
               for tree in loop.nexts.values() for name in formula_names(tree)]
    while waiting:
        name = waiting.pop()
        if name in seen:
            continue
        seen.add(name)
        waiting += book.models.get(book.outputs.get(name, name), ())
        if name in book.rows:
            waiting += formula_names(book.rows[name])

    return frozenset(seen)


def named_row(rows: Mapping[str, ast.expr], tree: ast.AST) -> ast.AST:
    """
    名前だけの式を, その名前の行に書いた式までたどる関数

    r = r や, w = r と r = w のように自分に戻る名前は, 1 度たどった名前で止め
    る (直す所を探す段では, まだ直していない式のまま呼ばれるため)

    Parameters
    ----------
    rows: Mapping[str, ast.expr]
        途中の量の名前から式
    tree: ast.AST
        式の構文木

    Returns
    ----------
    source: ast.AST
        たどった先の式 (データやモデルの名前なら, そのまま)
    """
    source, seen = tree, set()
    while isinstance(source, ast.Name) and source.id in rows and (
        source.id not in seen
    ):
        seen.add(source.id)
        source = rows[source.id]

    return source


def item_shape(sizes: Sizes) -> Sizes:
    """
    大きさを書いていないモデルの, 1 件の形を決める関数

    写真ごとに選んだ光線の上の点 (件数 x 24 x 件数 x 3) や, 点の組の差 (件数 x
    件数 x 2) のように件数の軸が 2 つ以上ある値は, 最後の件数の軸より後ろが 1
    件. 大きさを書いた行と比べるときは, 5 点の組をまとめて 5 x 2 と書いたのか
    を決められないので, one_row を使う

    Parameters
    ----------
    sizes: Sizes
        値の大きさ

    Returns
    ----------
    shape: Sizes
        1 件の形 (決められないか, 値が 1 つも無ければ None)
    """
    shape = one_row(sizes)
    if shape is None and any(map(is_rows, (sizes or [])[1:])):
        last = max(index for index, size in enumerate(sizes, 1)
                   if is_rows(size))
        shape = one_row([ROWS, *sizes[last:]]) or None
    if shape is not None and 0 in shape:
        shape = None

    return shape


def is_rows(size: Size) -> bool:
    """
    件数の軸の大きさかを返す関数

    Parameters
    ----------
    size: Size
        1 つの軸の大きさ

    Returns
    ----------
    rows: bool
        件数か, グラフのデータの頂点, 辺, グラフの数なら True
    """
    rows = isinstance(size, str)

    return rows


def slice_size(
    size: Size, ends: list[Optional[int]], written: list[bool]
) -> Size:
    """
    範囲で選んだ後の, 1 つの軸の大きさを返す関数

    Parameters
    ----------
    size: Size
        選ぶ前の大きさ
    ends: list[Optional[int]]
        範囲の始め, 終わり, 間隔 (分からないか, 書いていなければ None)
    written: list[bool]
        始め, 終わり, 間隔を書いてあるか

    Returns
    ----------
    chosen: Size
        選んだ後の大きさ (分からなければ None)
    """
    if not any(written):
        return size
    known = [end is not None for end in ends] == written
    if known and size is None and (ends[0] or 0, ends[1]) == (0, 1):
        # データの軸には値が 1 つはあるので, 始めの 1 つは必ず選べる
        return 1
    if not known or not isinstance(size, int) or ends[2] == 0:
        return None
    chosen = len(range(*slice(*ends).indices(size)))

    return chosen


def spread(*given: Sizes) -> Sizes:
    """
    位置ごとに計算した値の大きさを返す関数

    Parameters
    ----------
    given: Sizes
        値の大きさ

    Returns
    ----------
    sizes: Sizes
        広げてそろえた大きさ (分からないか, そろわなければ None)
    """
    if None in given:
        return None
    longest = max((len(item) for item in given), default=0)
    sizes = []
    for index in range(longest):
        sizes.append(wider(item[index - longest + len(item)]
                           for item in given
                           if index - longest + len(item) >= 0))

    return sizes


def wider(axes: Iterable[Size]) -> Size:
    """
    広げてそろえた後の, 1 つの軸の大きさを返す関数

    Parameters
    ----------
    axes: Iterable[Size]
        値ごとの, その軸の大きさ

    Returns
    ----------
    size: Size
        大きさ (どれも 1 なら 1. 2 つ以上あって決められなければ None)
    """
    kinds = {axis for axis in axes if axis != 1}
    size = 1 if not kinds else kinds.pop() if len(kinds) == 1 else None

    return size


def without_axis(sizes: Sizes, axis: Optional[int]) -> Sizes:
    """
    1 つの軸をまとめた後の大きさを返す関数

    Parameters
    ----------
    sizes: Sizes
        まとめる前の大きさ
    axis: Optional[int]
        まとめる軸 (負なら後ろから数える. 分からなければ None)

    Returns
    ----------
    left: Sizes
        まとめた後の大きさ (分からなければ None)
    """
    if sizes is None or axis is None or not -len(sizes) <= axis < len(sizes):
        return None
    left = [size for index, size in enumerate(sizes)
            if index != axis % len(sizes)]

    return left


def folded_sizes(
    sizes: Sizes, axis: Optional[int], whole: bool, kept: bool
) -> Sizes:
    """
    全体か 1 つの軸をまとめた後の大きさを返す関数

    Parameters
    ----------
    sizes: Sizes
        まとめる前の大きさ
    axis: Optional[int]
        まとめる軸 (分からなければ None)
    whole: bool
        軸を書かずに, 全体をまとめるか
    kept: bool
        まとめた軸を, 長さ 1 で残すか (keepdim=True)

    Returns
    ----------
    folded: Sizes
        まとめた後の大きさ (分からなければ None)
    """
    folded = [] if whole else without_axis(sizes, axis)
    if kept and whole:
        folded = None if sizes is None else [1] * len(sizes)
    elif kept and folded is not None:
        folded.insert(axis % len(sizes), 1)

    return folded


def grouped_sizes(value: Sizes, index: Sizes, count: Size, axis: int) -> Sizes:
    """
    番号が同じ値をまとめた後の大きさを返す関数

    Parameters
    ----------
    value: Sizes
        まとめる値の大きさ (1 つの数なら, 全ての番号に同じ数を使う)
    index: Sizes
        番号の大きさ
    count: Size
        番号の数
    axis: int
        番号が並ぶ, 値の軸

    Returns
    ----------
    sizes: Sizes
        番号の軸を, 番号の数に替えた大きさ (分からなければ None)
    """
    if value is None or not index:
        return None
    if not value:
        value, axis = index, 0
    if not -len(value) <= axis < len(value):
        return None
    axis %= len(value)
    sizes = [*value[:axis], count, *value[axis + len(index):]]

    return sizes


def contracted_sizes(subscripts: str, given: list[Sizes]) -> Sizes:
    """
    einsum の値の大きさを返す関数

    Parameters
    ----------
    subscripts: str
        値ごとの軸の名前と, 残す軸の名前. 例: ij,jk->ik
    given: list[Sizes]
        渡した値の大きさ

    Returns
    ----------
    sizes: Sizes
        残す軸の大きさ (値の大きさが分からない軸は None)
    """
    terms, kept = subscripts.replace(" ", "").split("->")
    known: dict[str, Size] = {}
    for term, sizes in zip(terms.split(","), given):
        for name, size in zip(term, sizes or []):
            known[name] = known.get(name) or size
    sizes = [known.get(name) for name in kept]

    return sizes


def is_listed(table: Sizes, target: Sizes) -> bool:
    """
    方程式の右の値が, 解く組 1 つ (並び) かを返す関数

    Parameters
    ----------
    table: Sizes
        左の行列の大きさ
    target: Sizes
        右の値の大きさ

    Returns
    ----------
    listed: bool
        並びなら True (組を列に並べた表なら False)
    """
    listed = len(target) < 2 or target == table[:-1]

    return listed


def solved_sizes(table: Sizes, target: Sizes) -> Sizes:
    """
    連立方程式か最小 2 乗法の解の大きさを返す関数

    Parameters
    ----------
    table: Sizes
        左の行列の大きさ
    target: Sizes
        右の値の大きさ

    Returns
    ----------
    sizes: Sizes
        解の大きさ (分からなければ None)
    """
    if target is None or table is None or len(table) < 2:
        return None
    # 分からない軸があると, 並びか表かを決められない
    if len(target) == len(table) - 1 and len(target) > 1 and (
        None in (*table, *target)
    ):
        return None
    if is_listed(table, target):
        return [*table[:-2], table[-1]]
    front = spread(table[:-2], target[:-2])
    sizes = None if front is None else [*front, table[-1], target[-1]]

    return sizes


def framed_sizes(sizes: Sizes, window: Size, step: Size, real: bool) -> Sizes:
    """
    短い区間ごとのフーリエ変換の大きさを返す関数

    Parameters
    ----------
    sizes: Sizes
        波の大きさ
    window: Size
        1 つの区間の長さ
    step: Size
        ずらす数
    real: bool
        必ず実数の波か (複素数の波は, 負の周波数の分だけ増える)

    Returns
    ----------
    framed: Sizes
        最後の軸を, 周波数と時刻の数に替えた大きさ
    """
    if not sizes:
        return None
    bins = window // 2 + 1 if real and window else None

    # 区間の中央を時刻に合わせるので, 両端に区間の半分ずつ足した長さで数える
    known = isinstance(sizes[-1], int) and window and step
    times = (sizes[-1] - window % 2) // step + 1 if known else None
    framed = [*sizes[:-1], bins, times]

    return framed


def filtered_sizes(
    sizes: Sizes, kernel: Sizes, options: Mapping[str, Size]
) -> Sizes:
    """
    畳み込んだ値の大きさを返す関数

    Parameters
    ----------
    sizes: Sizes
        値の大きさ
    kernel: Sizes
        フィルタか, チャンネルを混ぜる重みの大きさ
    options: Mapping[str, Size]
        動かす幅 (stride) と, 端に足す数 (pad)

    Returns
    ----------
    filtered: Sizes
        畳み込んだ後の大きさ (分からなければ None)
    """
    if not sizes or not kernel:
        return None
    mixes = mixes_channels(sizes, kernel)
    axes = len(kernel) - 2 * mixes
    if len(sizes) < axes + 2 * mixes:
        return None
    step, margin = options.get("stride", 1), options.get("pad", 0)
    places = [
        (size + 2 * margin - width) // step + 1
        if isinstance(size, int) and isinstance(width, int)
        and step and margin is not None else None
        for size, width in zip(sizes[-axes:], kernel[-axes:])
    ]
    front = [sizes[0], kernel[0]] if mixes else sizes[:-axes]
    filtered = [*front, *places]

    return filtered


def mixes_channels(sizes: list, kernel: list) -> bool:
    """
    conv に渡す重みが, フィルタでなくチャンネルを混ぜる重みかを返す関数

    3 つの軸の重みは, 値の軸が 3 つなら長さの並びのチャンネルを混ぜる重み, 4 つ
    以上なら立体のフィルタになる

    Parameters
    ----------
    sizes: list
        値の大きさ
    kernel: list
        重みの大きさ

    Returns
    ----------
    mixes: bool
        (出す数, 入れる数, 場所…) の重みなら True
    """
    mixes = len(kernel) > 3 or len(kernel) == 3 and len(sizes) <= 3

    return mixes


def picked_sizes(sizes: Sizes, places: Sizes) -> Sizes:
    """
    格子の値を, 決めた場所で取り出した大きさを返す関数

    Parameters
    ----------
    sizes: Sizes
        格子の値の大きさ
    places: Sizes
        場所の大きさ (最後の軸が, 格子の軸の数)

    Returns
    ----------
    picked: Sizes
        格子の軸を, 場所の数に替えた大きさ (分からなければ None)
    """
    axes = places[-1] if places else None
    if sizes is None or not isinstance(axes, int) or (
        axes > len(sizes) or not is_placed(sizes, places)
    ):
        return None
    front = sizes[:len(sizes) - axes]
    picked = [*front, *places[len(front):-1]]

    return picked


def is_placed(sizes: list, places: list) -> bool:
    """
    値の前の軸 (件や色) が, 取り出す場所にも付いているかを返す関数

    Parameters
    ----------
    sizes: list
        格子の値の大きさ
    places: list
        場所の大きさ (最後の軸が, 格子の軸の数)

    Returns
    ----------
    placed: bool
        前の軸がどれも同じ大きさか, 場所の側が 1 なら True (分からない軸は, 合う
        とみなす)
    """
    front = sizes[:len(sizes) - places[-1]]
    placed = len(places) > len(front) and all(
        given == wanted or given == 1 or None in (given, wanted)
        for given, wanted in zip(places, front)
    )

    return placed


def first_axis(sizes: Sizes, *others: Sizes) -> Sizes:
    """
    1 件ごとに 1 つの数を求める関数の, 値の大きさを返す関数

    Parameters
    ----------
    sizes: Sizes
        大きさ
    others: Sizes
        正しい番号の大きさ (使わない)

    Returns
    ----------
    rows: Sizes
        先頭の軸だけの大きさ
    """
    rows = sizes[:1] if sizes else None

    return rows


def singular_sizes(sizes: Sizes) -> list[Sizes]:
    """
    特異値分解の, 3 つの値の大きさを返す関数

    Parameters
    ----------
    sizes: Sizes
        行列の大きさ

    Returns
    ----------
    parts: list[Sizes]
        左の特異ベクトル, 特異値, 右の特異ベクトルの大きさ
    """
    if sizes is None or len(sizes) < 2:
        return [None] * 3
    *front, rows, columns = sizes
    count = min(rows, columns) if isinstance(rows, int) and isinstance(
        columns, int
    ) else None
    parts = [[*front, rows, count], [*front, count], [*front, columns, count]]

    return parts


def eigen_sizes(sizes: Sizes) -> list[Sizes]:
    """
    対称な行列の, 固有値と固有ベクトルの大きさを返す関数

    Parameters
    ----------
    sizes: Sizes
        行列の大きさ

    Returns
    ----------
    parts: list[Sizes]
        固有値と, 固有ベクトルの大きさ
    """
    parts = [None if not sizes else sizes[:-1], sizes]

    return parts


def ray_sizes(
    image: Sizes, pose: Sizes, lens: Sizes, *spots: Sizes
) -> list[Sizes]:
    """
    写真の画素を通る光線の, 3 つの値の大きさを返す関数

    Parameters
    ----------
    image: Sizes
        画像の大きさ
    pose: Sizes
        カメラの位置の大きさ
    lens: Sizes
        焦点距離と主点の大きさ
    *spots: Sizes
        使う画素の番号の大きさ (書いていなければ, 全ての画素)

    Returns
    ----------
    parts: list[Sizes]
        始点, 向き, 画素の色の大きさ
    """
    if image is None or len(image) < 3 or pose is None:
        return [None] * 3
    front = image[:-3] or pose[:-2]
    color, high, wide = image[-3:]
    if spots:
        count = spots[0][-1] if spots[0] else None
    else:
        count = high * wide if isinstance(high, int) and isinstance(
            wide, int
        ) else None
    parts: list[Sizes] = [[*front, count, 3], [*front, count, 3],
                          [*front, count, color]]

    return parts


def product_sizes(left: Sizes, right: Sizes) -> Sizes:
    """
    行列の積の大きさを返す関数

    Parameters
    ----------
    left: Sizes
        左の大きさ
    right: Sizes
        右の大きさ

    Returns
    ----------
    sizes: Sizes
        積の大きさ (分からなければ None)
    """
    if not left or not right:
        return None
    if len(right) == 1:
        sizes = left[:-1]
    elif len(left) == 1:
        sizes = [*right[:-2], right[-1]]
    else:
        front = spread(left[:-2], right[:-2])
        sizes = None if front is None else [*front, left[-2], right[-1]]

    return sizes


def turned(sizes: Sizes) -> Sizes:
    """
    最後の 2 つの軸を入れ替えた大きさを返す関数

    Parameters
    ----------
    sizes: Sizes
        大きさ

    Returns
    ----------
    swapped: Sizes
        入れ替えた大きさ (軸が 2 つ無ければ None)
    """
    swapped = None if not sizes or len(sizes) < 2 else [
        *sizes[:-2], sizes[-1], sizes[-2]
    ]

    return swapped


def paired(first: Sizes, second: Sizes = None) -> Sizes:
    """
    点どうしの距離の大きさを返す関数

    Parameters
    ----------
    first: Sizes
        点の集まりの大きさ (最後の 2 つの軸が, 点の数と次元)
    second: Sizes = None
        もう 1 つの点の集まりの大きさ (1 つの中の全ての組なら None)

    Returns
    ----------
    sizes: Sizes
        距離の並びか表の大きさ. 件ごとなら, 前に件の軸が付く (分からなければ
        None)
    """
    if any(sizes is not None and len(sizes) < 2
           for sizes in (first, second)) or first is None:
        return None
    count = first[-2]
    if second is None:
        pairs = count * (count - 1) // 2 if isinstance(count, int) else None
        return [*first[:-2], pairs]
    items = spread(first[:-2], second[:-2])
    sizes = None if items is None else [*items, count, second[-2]]

    return sizes


def without_last(sizes: Sizes, count: int = 1) -> Sizes:
    """
    最後の軸を除いた大きさを返す関数

    Parameters
    ----------
    sizes: Sizes
        大きさ
    count: int = 1
        除く軸の数

    Returns
    ----------
    left: Sizes
        除いた後の大きさ (軸が足りなければ None)
    """
    left = None if sizes is None or len(sizes) < count else (
        sizes[:len(sizes) - count]
    )

    return left


def matrix_value(sizes: Sizes) -> Sizes:
    """
    行列 1 つから数 1 つを求める関数の, 値の大きさを返す関数

    Parameters
    ----------
    sizes: Sizes
        行列の大きさ

    Returns
    ----------
    left: Sizes
        行列の 2 つの軸を除いた大きさ
    """
    left = without_last(sizes, 2)

    return left


def next_gaps(sizes: Sizes, axis: Optional[int]) -> Sizes:
    """
    隣との差の大きさを返す関数

    Parameters
    ----------
    sizes: Sizes
        大きさ
    axis: Optional[int]
        差を取る軸 (分からなければ None)

    Returns
    ----------
    shorter: Sizes
        差を取る軸が 1 つ短い大きさ (軸が無ければ None)
    """
    if sizes is None or axis not in range(-len(sizes), len(sizes)):
        return None
    shorter = [*sizes]
    size = shorter[axis]
    shorter[axis] = size - 1 if isinstance(size, int) else None

    return shorter


def divided_rows(sizes: Sizes, count: Size) -> Sizes:
    """
    隣り合う行の間を等分した点も並べた大きさを返す関数

    Parameters
    ----------
    sizes: Sizes
        元の値の大きさ
    count: Size
        隣り合う行の間を, いくつに分けるか

    Returns
    ----------
    wider: Sizes
        1 つ目の軸だけを増やした大きさ
    """
    wider = None if not sizes else [
        (sizes[0] - 1) * count + 1 if isinstance(sizes[0], int)
        and isinstance(count, int) else None, *sizes[1:]
    ]

    return wider


def shifted(sizes: Sizes, *others: Sizes) -> Sizes:
    """
    ずらした値, ぼかした値, 1 か所を替えた値の大きさを返す関数

    Parameters
    ----------
    sizes: Sizes
        大きさ
    others: Sizes
        ずらす数, ぼかす広がり, 替える場所と値の大きさ (使わない)

    Returns
    ----------
    same: Sizes
        元と同じ大きさ
    """
    same = sizes

    return same


def row_values(first: Sizes, second: Sizes) -> Sizes:
    """
    2 つの値の行ごとに 1 つの数を求める関数の, 値の大きさを返す関数

    Parameters
    ----------
    first: Sizes
        1 つ目の大きさ
    second: Sizes
        2 つ目の大きさ

    Returns
    ----------
    sizes: Sizes
        最後の軸を除いた大きさ
    """
    sizes = without_last(spread(first, second))

    return sizes


def joined(given: list[Sizes], axis: int, new: bool) -> Sizes:
    """
    つないだ値か, 新しい軸に並べた値の大きさを返す関数

    Parameters
    ----------
    given: list[Sizes]
        つなぐ値の大きさ
    axis: int
        つなぐ軸 (負なら後ろから数える)
    new: bool
        新しい軸を作って並べるか

    Returns
    ----------
    sizes: Sizes
        つないだ大きさ (分からないか, 軸が無ければ None)
    """
    if None in given or len({len(item) for item in given}) != 1:
        return None
    count = len(given[0]) + new
    if not -count <= axis < count:
        return None
    axis %= count
    if new:
        same = spread(*given)
        return [*same[:axis], len(given), *same[axis:]]
    parts = [item[axis] for item in given]
    total = sum(parts) if all(isinstance(part, int) for part in parts) else (
        None
    )
    others = spread(*([*item[:axis], 1, *item[axis + 1:]] for item in given))
    sizes = [*others[:axis], total, *others[axis + 1:]]

    return sizes


def reshaped(sizes: Sizes, counts: list[Optional[int]]) -> Sizes:
    """
    形を変えた値の大きさを返す関数

    Parameters
    ----------
    sizes: Sizes
        変える前の大きさ
    counts: list[Optional[int]]
        書いた大きさ (-1 は残りの数)

    Returns
    ----------
    changed: Sizes
        変えた後の大きさ
    """
    if -1 not in counts:
        return list(counts)
    others = [count for count in counts if count != -1]
    rest: Size = None
    if sizes and all(isinstance(item, int) for item in [*sizes, *others]):
        rest = math.prod(sizes) // max(math.prod(others), 1)
    elif sizes and counts[0] == -1 and is_rows(sizes[0]):
        # 件数の軸を残して, 1 件の中だけを変える書き方
        rest = sizes[0] if None not in (*sizes, *others) and math.prod(
            sizes[1:]
        ) == math.prod(others) else None
    changed = [rest if count == -1 else count for count in counts]

    return changed


def as_written(counts: list[Optional[int]]) -> Sizes:
    """
    zeros(3, 2) のように, 書いた数がそのまま大きさになる値の大きさを返す関数

    Parameters
    ----------
    counts: list[Optional[int]]
        書いた数

    Returns
    ----------
    sizes: Sizes
        大きさ
    """
    sizes = list(counts)

    return sizes


def drawn_numbers(counts: list[Optional[int]]) -> Sizes:
    """
    整数の乱数の大きさを返す関数

    Parameters
    ----------
    counts: list[Optional[int]]
        上限と, 並べる数

    Returns
    ----------
    sizes: Sizes
        大きさ (初めの軸は, 引く件数)
    """
    sizes = [ROWS, *counts[2:]]

    return sizes


def last_written(counts: list[Optional[int]]) -> Sizes:
    """
    arange(5) と linspace(0, 1, 50) のように, 最後の数だけ並ぶ値の大きさを
    返す関数

    Parameters
    ----------
    counts: list[Optional[int]]
        書いた数

    Returns
    ----------
    sizes: Sizes
        大きさ
    """
    sizes = [counts[-1]]

    return sizes


def square(counts: list[Optional[int]]) -> Sizes:
    """
    単位行列の大きさを返す関数

    Parameters
    ----------
    counts: list[Optional[int]]
        書いた数

    Returns
    ----------
    sizes: Sizes
        大きさ
    """
    sizes = [counts[0], counts[0]]

    return sizes


# 引数に書いた数で大きさが決まる関数と, 並びや行列の形を変える関数から, 大き
# さの決まり
COUNTED: dict[str, Callable[[list], Sizes]] = {
    "normal": as_written, "uniform": as_written, "zeros": as_written,
    "ones": as_written, "randint": drawn_numbers, "arange": last_written,
    "linspace": last_written, "eye": square
}
ARRANGED: dict[str, Callable[..., Sizes]] = {
    "transpose": turned, "trace": matrix_value, "det": matrix_value,
    "logdet": matrix_value, "dist": paired, "roll": shifted, "put": shifted,
    "blur": shifted, "cosine": row_values, "pick": without_last,
    "resample": picked_sizes, "logp": first_axis
}

# 2 つ以上の値を返す関数から, 値ごとの大きさの決まり
PARTS: dict[str, Callable[..., list[Sizes]]] = {
    "svd": singular_sizes, "eigh": eigen_sizes, "rays": ray_sizes
}


def followed(reading: Reading, name: str) -> dict:
    """
    モデルの形の決まりを, 同じ形にする相手か, 調整して作るもとのモデルまで
    たどって返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        モデルの名前

    Returns
    ----------
    network: dict
        inputs と outputs を持つ決まり (既製のモデルなら pretrained. 相手が
        無ければ空)
    """
    seen = [name]
    network = reading.networks.get(name, {})
    leader = network.get("copies") or network.get("of")
    while leader is not None and leader not in seen:
        seen.append(leader)
        network = reading.networks.get(leader, {})
        leader = network.get("copies") or network.get("of")

    return network


def formula_texts(reading: Reading) -> list[str]:
    """
    学習の間に計算する全ての式を, 1 つに並べる関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    texts: list[str]
        小さくするもの, 確認に使う値, 途中の量, 繰り返しの式
    """
    texts = [
        *(item["formula"] for item in reading.terms.values()),
        *(item["formula"] for item in reading.measures.values()),
        *reading.values.values(),
        *(text for item in reading.states.values() for text in item.values())
    ]

    return texts


def read_data(reading: Reading, data: Iterable[str]) -> list[str]:
    """
    データのうち, 式とモデルが使うものの名前を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所があってもよい. 読めない式は飛ばす)
    data: Iterable[str]
        データの名前

    Returns
    ----------
    names: list[str]
        使うデータの名前 (使わなければ空)
    """
    found = {port.get(key) for network in reading.networks.values()
             for part in ("inputs", "outputs")
             for port in network.get(part, {}).values()
             for key in ("source", "like")}
    found |= set(reading.text_columns)
    starts = [item["start"] for item in reading.unknowns.values()
              if isinstance(item.get("start"), str)]
    for text in [*formula_texts(reading), *use_texts(reading), *starts]:
        try:
            tree = parse_formula(text, reading.models, mixed=True)
        except FormulaError:
            continue
        found |= set(formula_names(tree))
    names = [name for name in data if name in found]

    return names


def use_texts(reading: Reading) -> list[str]:
    """
    学習の後に使う値と, 並べて見せる値の式を, 1 つに並べる関数

    学習の間は計算しないので, モデルの大きさを決めるときには使わない

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    texts: list[str]
        式
    """
    texts = [text for item in reading.uses.values()
             for text in (item["formula"], *item.get("beside", []))]

    return texts


def calls_of(reading: Reading, name: str) -> list[ast.Call]:
    """
    モデルを関数の形で呼んでいる所を, 全ての式から集める関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        モデルの名前

    Returns
    ----------
    calls: list[ast.Call]
        呼び出しの構文木 (読めない式は飛ばす)
    """
    calls = []
    for text in formula_texts(reading):
        try:
            tree = parse_formula(text, reading.models, mixed=True)
        except FormulaError:
            continue
        calls.extend(node for node in ast.walk(tree)
                     if isinstance(node, ast.Call) and node.func.id == name)

    return calls


def opened(
    data: Mapping[str, Optional[list]], movable: Container[str]
) -> dict[str, Optional[list]]:
    """
    データの 1 件の形から, 変わりうるものを外す関数

    表の列は, どれも 1 件に 1 つの値のまま変わらない

    Parameters
    ----------
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形
    movable: Container[str]
        形が変わりうるデータの名前

    Returns
    ----------
    fixed: dict[str, Optional[list]]
        データの名前から, 変わらない形 (変わりうるものは None)
    """
    fixed = {name: None if name in movable and shape != [1] else shape
             for name, shape in data.items()}

    return fixed


def fill_ports(shapes: Shapes, fixed: Shapes, name: str) -> list[ast.AST]:
    """
    モデル 1 つが受け取るものの大きさを, 式から埋める関数

    範囲を書いた座標には種類と範囲と, 書いてあれば上下する回数も付ける
    (ML-ModelControl の定義が, 値を -1 から 1 に直し, 回数に合うモデルにする).
    入れたデータをそのまま受け取る所には, 形を書かずに, データの名前を data に
    残す (学習のコードが, 実際のデータから埋める)

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    fixed: Shapes
        データの分析の手順で変わらない形だけから求めた, 名前ごとの大きさ
    name: str
        モデルの名前

    Returns
    ----------
    measured: list[ast.AST]
        今のデータの形から大きさを決めた値の構文木
    """
    reading = shapes.reading
    network = reading.networks[name]

    # 大きさも書いていないモデルは, 渡している値の数だけ受け取る
    given = passed_trees(reading, name)
    if not network["inputs"] and given:
        network["inputs"] = {f"in{index + 1}": {}
                             for index in range(len(given))}
    measured: list[ast.AST] = []
    for port, trees in zip(network["inputs"].values(), given):
        # 入れたデータ 1 つをそのまま受け取るモデル
        names = {tree.id if isinstance(tree, ast.Name) else None
                 for tree in trees}
        if len(names) == 1 and names <= set(shapes.data):
            port["data"] = names.pop()

        # データの分析の手順で変わらない大きさを先に使う
        found = [item_shape(sizes.tree(tree)) for sizes in (fixed, shapes)
                 for tree in trees]
        shape = next((item for item in found if item is not None), None)
        if port.get("data", port.get("source")) in shapes.data and (
            shape != [1]
        ):
            shape = None
        elif "shape" not in port and shape is not None and not any(
            item is not None for item in found[:len(trees)]
        ):
            measured += trees
        # 数 1 つを (件数,) で渡すモデルを, 1 列と書いた場合
        if "shape" not in port or [port["shape"], shape] == [[1], []]:
            port.update({} if shape is None else {"shape": shape})

        # 範囲から引いた座標を渡すモデル (境界の値を渡す式もある)
        ends = place_ends(reading, port.get("source"), trees)
        if ends and port.get("kind") in (None, "coordinate"):
            port.update({
                "kind": "coordinate", "low": min(end[0] for end in ends),
                "high": max(end[1] for end in ends)
            })
            waved = [reading.cycles[place]
                     for place in passed_places(port.get("source"), trees)
                     if place in reading.cycles]
            port.update({"cycles": max(waved)} if waved else {})

    return measured


def passed_places(
    source: Optional[str], trees: list[ast.AST]
) -> list[Optional[str]]:
    """
    モデルの受け取るもの 1 つにそのまま渡している, 名前を並べる関数

    Parameters
    ----------
    source: Optional[str]
        モデルの行に書いた, 受け取るものの名前
    trees: list[ast.AST]
        渡している値の構文木

    Returns
    ----------
    names: list[Optional[str]]
        名前 (名前でない式は None)
    """
    names = [source, *(getattr(tree, "id", None) for tree in trees)]

    return names


def place_ends(
    reading: Reading, source: Optional[str], trees: list[ast.AST]
) -> list[tuple[float, float]]:
    """
    モデルの受け取るもの 1 つに渡す座標の, 範囲を集める関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    source: Optional[str]
        モデルの行に書いた, 受け取るものの名前
    trees: list[ast.AST]
        渡している値の構文木

    Returns
    ----------
    ends: list[tuple[float, float]]
        範囲の下と上 (座標の名前と数のほかも渡していれば空. 範囲の名前で受け
        取ると書いたモデルでは, その範囲だけ)
    """
    ends, found = [], False
    for tree in [ast.Name(id=source)] if source in reading.places else trees:
        place = reading.places.get(getattr(tree, "id", None))
        number = arithmetic(tree) if place is None else None
        if place is None and number is None:
            return []
        found = found or place is not None
        ends.append(
            (number, number) if place is None
            else (place["low"], place["high"]) if isinstance(place, dict)
            else tuple(place)
        )
    ends = ends if found else []

    return ends


def passed_trees(reading: Reading, name: str) -> list[list[ast.AST]]:
    """
    モデルに渡している値の式を, 受け取るもの 1 つずつにまとめる関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        モデルの名前

    Returns
    ----------
    given: list[list[ast.AST]]
        受け取るものごとの, 渡している値の構文木. 括弧なしで呼ぶモデルでは
        行に書いた名前
    """
    named = reading.models[name].get("inputs") or []
    calls = [node.args for node in calls_of(reading, name) if node.args]
    if named:
        calls = [[ast.Name(id=source) for source in named], *calls]
    given = [list(trees) for trees in zip(*calls)]

    return given


def size_mismatch(shapes: Shapes, name: str) -> tuple[str, str]:
    """
    モデルに書いた大きさが, 渡している値と違うことを伝える関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    name: str
        モデルの名前

    Returns
    ----------
    fault: tuple[str, str]
        何が合わないかの文と, 直した行の例 (合っているか, 分からなければ空)
    """
    reading = shapes.reading
    ports = reading.networks[name]["inputs"]
    trees = passed_trees(reading, name)
    for (key, port), given in zip(ports.items(), trees):
        written = port.get("shape")
        for tree in given:
            there = called_from(shapes, name, tree)
            message = joined_message(there, name, written, tree)
            if message:
                return message, ""
            shape = wrong_size(there, written, tree, port.get("kind"))
            if shape is None:
                continue
            value = ast.unparse(tree)
            message = (
                f"モデル {name} が受け取る大きさは {size_text(written)} と書い"
                f"てありますが、渡している値 {value} の 1 件の大きさは "
                f"{size_text(shape)} です。"
            )
            if port.get("kind") == "grid" and [1, *shape] == written and (
                len(shape) == 3
            ):
                # 立体の格子は, 初めの軸をチャンネルと読むので省けない
                axes = ", ".join(map(str, written))
                message += (f"「reshape({value}, -1, {axes})」のように、1 つだ"
                            "けのチャンネルの軸を足して渡してください。")
                return message, ""
            right = {**ports, key: resized_port(port, shape)}
            return message, model_example(reading, name, right)

    return "", ""


def called_from(shapes: Shapes, name: str, tree: ast.AST) -> Shapes:
    """
    モデルに渡している値の大きさを, 繰り返しの中と外のどちらで求めるかを決める関
    数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    name: str
        モデルの名前
    tree: ast.AST
        渡している値の構文木

    Returns
    ----------
    there: Shapes
        繰り返しの次の値の式で渡しているなら, 状態を 1 回分の値とみなすもの (受け
        取ったもの). 外でだけ渡しているなら, 全ての回の値を並べたものとみなすもの
    """
    book = shapes.book
    if shapes.place is not None or not book.loops:
        return shapes
    inner = [item for loop in book.loops.values()
             for item in loop.nexts.values()]
    for loop in book.loops.values():
        held = frozenset([*loop.starts, STEP])
        inner += [
            book.rows[row] for item in loop.nexts.values()
            for child in formula_names(item)
            for row in book.reach(child, held) if row in book.rows
        ]
    nodes = [node for item in inner for node in ast.walk(item)]
    text = ast.unparse(tree)
    # 括弧なしで呼ぶモデルでは, 行に書いた名前を渡す
    inside = any(
        isinstance(node, ast.Call) and node.func.id == name
        and text in map(ast.unparse, node.args) for node in nodes
    ) or text in book.models.get(name, ()) and any(
        isinstance(node, ast.Name) and node.id == name for node in nodes
    )

    return shapes if inside else Shapes(shapes.reading, shapes.data, OUTSIDE)


def joined_message(
    shapes: Shapes, name: str, written: Optional[list], tree: ast.expr
) -> str:
    """
    モデルに渡す値の並べ方を変えれば, 受け取る大きさに合うことを伝える関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    name: str
        モデルの名前
    written: Optional[list]
        受け取る 1 件の形 (決まっていなければ None)
    tree: ast.expr
        渡している値の構文木

    Returns
    ----------
    message: str
        直す所の文 (今のままで合うか, 並べ方を変えても合わないか, cat か
        stack で並べた値でなければ空)
    """
    # 途中の量なら, その行に書いた式を直す
    head = f"{tree.id} = " if isinstance(tree, ast.Name) else ""
    call = shapes.book.rows.get(tree.id) if head else tree
    if not written or not isinstance(call, ast.Call) or (
        call.func.id not in ("cat", "stack")
    ):
        return ""
    sizes = shapes.tree(call)
    ends = sizes[-len(written):] if sizes else [None]
    if None in ends or ends == written:
        return ""

    # 先頭の軸に並べると, 件数が増えるか, 件数の軸が後ろにずれる. ずれた値は,
    # 受け取る大きさの数が違っていても, 先に並べ方を直す
    dim = next((item.value for item in call.keywords if item.arg == "dim"),
               ast.Constant(value=0))
    first = shapes.count(dim, signed=True) in (0, -len(sizes))
    moved = first and call.func.id == "stack" and len(written) == 1 and (
        not is_rows(ends[-1])
    )
    joins = [item for item in rowwise_joins(shapes, call)
             if one_row(shapes.tree(item))]
    lined = next(
        (item for item in joins if is_given_as(shapes.tree(item), written)),
        joins[0] if joins and moved else None
    )
    if lined is None:
        return ""

    shown, better = (f"{head}{ast.unparse(item)}".replace("**", "^")
                     for item in (call, lined))
    shape = one_row(sizes)
    message = ""
    if first:
        way = ("件数が増える向きに値をつなぎます。" if call.func.id == "cat"
               else "先頭に新しい軸を作るので、値が 1 件ごとに並びません。")
        message = (f"モデル {name} に渡している {shown} は、{way}「{better}」と"
                   "書くと、1 件ごとに並びます。")
    elif shape:
        message = (
            f"モデル {name} が受け取る大きさは {size_text(written)} ですが、渡し"
            f"ている値 {shown} の 1 件の大きさは {size_text(shape)} です。「"
            f"{better}」と書くと、1 件の大きさが {size_text(written)} になりま"
            "す。"
        )

    return message


def rowwise_joins(shapes: Shapes, call: ast.Call) -> list[ast.Call]:
    """
    値を並べた式を, 1 件ごとに並べる式に直したものを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    call: ast.Call
        cat か stack の呼び出し

    Returns
    ----------
    joins: list[ast.Call]
        案内する順の式. 1 件の中の初めの軸か最後の軸でつなぐ cat と, 1 件が
        1 つの数の値を並べる stack (件数がそろっていないか, 分からなければ空)
    """
    given = [shapes.tree(item) for item in call.args]
    aligned = all(given) and len({sizes[0] for sizes in given}) == 1
    ways = [("cat", axis) for axis in dict.fromkeys([1, len(given[0]) - 1])
            if axis] + [("stack", 1)] if aligned else []
    joins = [ast.Call(
        func=ast.Name(id=called), args=call.args,
        keywords=[ast.keyword(arg="dim", value=ast.Constant(value=axis))]
    ) for called, axis in ways]

    return joins


def is_given_as(sizes: Sizes, written: list) -> bool:
    """
    値の 1 件が, モデルの受け取る大きさのとおりに並んでいるかを返す関数

    Parameters
    ----------
    sizes: Sizes
        件数の軸を含む大きさ (分からなければ None)
    written: list
        受け取る 1 件の形

    Returns
    ----------
    given: bool
        件数の軸の後ろが, 受け取る大きさと同じなら True. 1 つの並びを受け取る
        モデルは時刻ごとの値も読めるので, 最後の軸だけを比べる
    """
    given = bool(sizes) and len(sizes) > 1 and (
        sizes[-1:] == written or sizes[1:] == written
    )

    return given


def wrong_size(
    shapes: Shapes, written: Optional[list], tree: ast.AST,
    kind: Optional[str] = None
) -> Optional[list]:
    """
    モデルに渡している値の 1 件の形を, 受け取る大きさと合わなければ返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    written: Optional[list]
        受け取る 1 件の形 (決まっていなければ None)
    tree: ast.AST
        渡している値の構文木
    kind: Optional[str] = None
        モデルの行に書いた, 受け取るものの種類 (書いていなければ None)

    Returns
    ----------
    shape: Optional[list]
        渡している値の 1 件の形 (合っているか, 分からなければ None)
    """
    # 1 つの数と, 件数の軸の無い 1 件だけの値も渡せる
    sizes = shapes.tree(tree)
    shape = one_row(sizes)
    if not (written and shape and sizes) or 0 in shape:
        return None
    kind = kind or guessed_kind(written)
    if kind in CHANNEL_PLACES:
        fits = is_readable(sizes, written, kind)
    else:
        fits = len(written) > 1 or sizes[-1] in (*written, None)

    return None if fits else shape


def guessed_kind(written: list) -> Optional[str]:
    """
    種類を書いていない受け取るものを, ML-ModelControl が読む種類を返す関数

    Parameters
    ----------
    written: list
        受け取る 1 件の形

    Returns
    ----------
    kind: Optional[str]
        種類 (軸が 1 つの数の並びと, 軸の数から決まらない形なら None)
    """
    kind = {3: "image", 4: "grid"}.get(len(written))
    if len(written) == 2:
        kind = "series" if written[0] > written[1] else "wave"

    return kind


def is_readable(sizes: list[Size], written: list, kind: str) -> bool:
    """
    渡している値を, 画像, 波形, 時系列, 格子, 点の集まりを読むモデルが受け取れる
    かを返す関数

    縦と横, 長さ, 点の数は, 書いた大きさと違っていても使えることがある. 軸の数
    と, チャンネルか列の数だけを比べる

    Parameters
    ----------
    sizes: list[Size]
        渡している値の, 件数の軸を含む大きさ
    written: list
        受け取る 1 件の形
    kind: str
        受け取るものの種類

    Returns
    ----------
    readable: bool
        受け取れるか, 分からなければ True
    """
    place, least, most = CHANNEL_PLACES[kind]
    extra = len(sizes) - len(written)
    if extra == 1 or extra == 0 and not is_rows(sizes[0]):
        # 軸の数が合う値か, 件数の軸の無い 1 件だけの値. チャンネルの軸を省い
        # て書いた行では, 縦と横を 1 列に並べた値だけを, 合わないとみなす
        plain = len(written) == least and kind != "points"
        flat = extra == 0 and sizes[1:] == [math.prod(written)]
        readable = not flat if plain else (
            sizes[extra:][place] == written[place]
        )
    else:
        # 軸の数が違う値. ほかの軸も並べた値は, どこまでが 1 件かを決められない
        readable = extra > 1 and len(sizes) - 1 > most

    return readable


def resized_port(port: Mapping[str, Any], shape: list) -> dict[str, Any]:
    """
    受け取るものの大きさを, 渡している値の 1 件の形に直した設定を返す関数

    Parameters
    ----------
    port: Mapping[str, Any]
        受け取るもの
    shape: list
        渡している値の 1 件の形

    Returns
    ----------
    resized: dict[str, Any]
        直したもの (written に, 元の種類と大きさを足す). 書いた種類で読めない軸
        の数なら, 種類を消す
    """
    kind = port.get("kind")
    resized = {**port, "shape": shape, "written": (kind, port["shape"])}
    _, least, _ = CHANNEL_PLACES.get(kind, (0, 0, 0))
    if len(shape) < least:
        resized.pop("kind")
    elif kind == "grid" and [1, *shape] == port["shape"] and len(shape) == 2:
        # 縦と横だけの格子は, チャンネルの軸を省くと「64 x 64」が 64 チャンネル
        # の 1 つの軸と読まれる. 同じように読む画像で書く
        resized["kind"] = "image"

    return resized


def port_text(
    kind: Optional[str], shape: Optional[list], source: Optional[str] = None,
    imaginary: bool = False
) -> str:
    """
    受け取るものか出すもの 1 つを, モデルの行の書き方にする関数

    Parameters
    ----------
    kind: Optional[str]
        種類 (書いていなければ None)
    shape: Optional[list]
        1 件の形 (書いていなければ None)
    source: Optional[str] = None
        渡す値の名前 (書いていなければ None)
    imaginary: bool = False
        複素数と書いてあるか

    Returns
    ----------
    text: str
        例: 複素数 波形 1 x 64
    """
    kinds = {key: word for word, key in reversed(PORT_KINDS.items())}
    text = " ".join(filter(None, (
        "複素数" if imaginary else "", kinds.get(kind), source,
        "" if shape is None else size_text(shape)
    )))

    return text


def model_example(
    reading: Reading, name: str, ports: Mapping[str, Mapping]
) -> str:
    """
    受け取るものを直した, モデルの行を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        モデルの名前
    ports: Mapping[str, Mapping]
        受け取るものの, 直した形

    Returns
    ----------
    example: str
        モデルの行. 「->」の右は書いたまま. 1 つだけのチャンネルの軸を足すか消
        すときは, 同じ大きさのものを出す所も一緒に直す
    """
    # 「波形」などの種類も, 書いたまま残す
    pieces = [port_text(port.get("kind"), port.get("shape"),
                        port.get("source"), port.get("complex", False))
              for port in ports.values()]
    left = ", ".join(pieces)
    if len(pieces) > 1 and not reading.models[name].get("inputs"):
        left = f"({left})"
    shown = plain_line(reading.lines[("names", name)][1]).replace("=>", "->")
    after = shown.partition("->")[2]
    for port in ports.values():
        kind, before = port.get("written") or (None, [])
        if kind and "kind" in port and len(before) != len(port["shape"]) and (
            math.prod(before) == math.prod(port["shape"])
        ):
            after = re.sub(
                rf"{port_text(kind, before)}(?! x|[\w.])",
                port_text(port["kind"], port["shape"]), after
            )
    example = f"{name}: モデル {left} ->{after}"

    return example
