# 役割「式で組み立てる」の「式で使うもの」に書き写した行で, u += 1 のように値をその場
# で変える行が, 同じ値を指す別の名前の値も変える所を見つける部分. PyTorch と NumPy で
# は w = u の後に u += 1 と書くと w も変わるが, 式としては w は元の値のままになる
import ast
import copy
from dataclasses import dataclass, field, replace
import itertools
import re
from typing import Collection, Iterator, Mapping, NamedTuple, Optional

from ml_quest.compose_defs import Rule
from ml_quest.compose_lines import FIELDS, Fault, numbered_lines

# 値を写さずに, 同じ値を別の形で指す関数と, 括弧を付けずに書くもの. 型を変える関数は,
# 型が元と同じなら同じ値を指す
VIEWS = {
    "view", "reshape", "transpose", "permute", "t", "unsqueeze", "squeeze",
    "expand", "flatten", "contiguous", "detach", "narrow", "select", "chunk",
    "split", "unbind", "tensor_split", "unfold", "ravel", "diagonal",
    "unflatten", "expand_as", "view_as", "broadcast_to", "movedim",
    "moveaxis", "swapaxes", "swapdims", "to", "float", "double", "type",
    "type_as", "asarray", "as_tensor", "from_numpy", "numpy", "cpu", "cuda"
}
VIEW_PARTS = ("T", "mT", "H", "data", "real", "imag")

# 道具の名前. torch.reshape(x, …) では, 値は 1 つ目に渡したもの
TOOLS = ("torch", "np", "numpy", "F", "jnp")

# 配列の大きさを返すもの. 1 つの数なので, その場で変えても別の名前は変わらない
COUNTS = ("shape", "size", "len", "ndim", "dim", "numel", "item")

# 数だけを渡すと, 1 つの数を返す関数
NUMBERS = ("int", "float", "max", "min")

# inplace=True を付けた部品と関数の, 直し方の文
UNPLACED = "「inplace=True」を消してください。"


class Piece(NamedTuple):
    # 値の一部. 分ける前の値の番号と, 軸ごとに選んだ所. 例: h[:, :4] なら :, :4
    whole: int
    places: list[ast.expr]


class Source(NamedTuple):
    # 式がそのまま指している値. 名前と, 一部だけを指すときの選んだ所
    name: str
    piece: Optional[Piece] = None


class Change(NamedTuple):
    # 値をその場で変える所. 変える値と, 別の名前を後で使うときに直す所と, 変えた後に
    # 同じ行で読む名前と, 変える値をその行で渡しているか
    source: Source
    fault: Fault
    later: Collection[str] = ()
    passed: bool = True


@dataclass
class Scope:
    # 名前から, 指している値の番号, 一部だけを指すときの選んだ所, 名前を付けた回ごと
    # の番号と, ただの数の名前. stale は, 一緒に変わった名前から, 直す所. taken は,
    # 値の番号から, その値を受け取った名前か, def の外の名前. inner は, def の中の名前
    values: dict[str, int] = field(default_factory=dict)
    pieces: dict[str, Optional[Piece]] = field(default_factory=dict)
    turns: dict[str, int] = field(default_factory=dict)
    counts: set[str] = field(default_factory=set)
    stale: dict[str, Fault] = field(default_factory=dict)
    taken: dict[int, str] = field(default_factory=dict)
    inner: Collection[str] = ()


@dataclass
class Effect:
    # 1 つの決まりを呼ぶと起きること. changed は, 受け取る値か外の名前から, その値を
    # 変える行. later は, 同じ名前から, 変えた後に読む外の名前. reads は, 読む外の名前
    # の全て. shown は, 終わりの式がそのまま指す名前. faults は, 決まりの中の直す所
    changed: dict[str, Fault] = field(default_factory=dict)
    later: dict[str, set[str]] = field(default_factory=dict)
    reads: set[str] = field(default_factory=set)
    shown: Optional[str] = None
    faults: list[Fault] = field(default_factory=list)


def shared_faults(
    texts: Mapping[str, Optional[str]], rules: Mapping[str, Rule]
) -> list[Fault]:
    """
    値をその場で変えたために, 後で使う別の名前の値も変わる所を返す関数

    Parameters
    ----------
    texts: Mapping[str, Optional[str]]
        欄の名前から, 答えの文
    rules: Mapping[str, Rule]
        値を受け取る形で書いた決まり

    Returns
    ----------
    faults: list[Fault]
        値を変える行と, 直し方 (def の中の行は, 呼んだ所で別の名前が変わるときも,
        def の中の行を返す. 初めの 1 つだけ)
    """
    follower = Follower(texts, rules)
    inner = {number for rule in rules.values()
             for number in (rule.line, *rule.rest)}
    rows = [
        (place, number, shown, plain)
        for place in FIELDS if place in texts
        for number, shown, plain in numbered_lines(texts[place])
        if place != "names" or number not in inner
    ]
    faults = follower.inner_faults() or follower.followed(rows, Scope())

    return faults[:1]


class Follower:
    """
    行を上から順にたどり, 名前の指す値を調べるクラス

    Attributes
    ----------
    rules: Mapping[str, Rule]
        値を受け取る形で書いた決まり
    lines: dict[int, tuple[str, str]]
        「式で使うもの」の行の番号から, 書いた行と, 字の形をそろえた行
    effects: dict[str, Effect]
        決まりの名前から, 呼ぶと起きること
    """
    def __init__(
        self, texts: Mapping[str, Optional[str]], rules: Mapping[str, Rule]
    ) -> None:
        """
        行と決まりを受け取る関数

        Parameters
        ----------
        texts: Mapping[str, Optional[str]]
            欄の名前から, 答えの文
        rules: Mapping[str, Rule]
            値を受け取る形で書いた決まり
        """
        self.rules = rules
        self.lines = {number: (shown, plain) for number, shown, plain
                      in numbered_lines(texts.get("names"))}
        self.effects: dict[str, Effect] = {}
        self.fresh = itertools.count()

    def inner_faults(self) -> list[Fault]:
        """
        def の中だけで, 別の名前の値が変わる所を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        faults: list[Fault]
            直す所
        """
        faults = [fault for name in self.rules
                  for fault in self.studied(name).faults]

        return faults

    def studied(self, name: str) -> Effect:
        """
        1 つの決まりの中をたどる関数

        先に書いた決まりが後の決まりを呼ぶこともあるので, たどった結果は, 直す所も
        含めて覚えておく

        Parameters
        ----------
        name: str
            決まりの名前

        Returns
        ----------
        effect: Effect
            呼ぶと起きることと, 決まりの中の直す所
        """
        if name in self.effects:
            return self.effects[name]

        # 自分を呼ぶ決まりで, 終わりなくたどらないようにする
        effect = self.effects[name] = Effect()
        rule = self.rules[name]
        scope = Scope(inner=rule.inner())
        for taken in rule.taken:
            scope.values[taken] = next(self.fresh)
            scope.taken[scope.values[taken]] = taken
        rows = [("names", number, *self.lines[number])
                for number in rule.rest if number in self.lines]
        if not rows:
            rows = [("names", rule.line, "", f"return {rule.body}")]
        effect.faults = self.followed(rows, scope, effect)

        return effect

    def followed(
        self, rows: list[tuple[str, int, str, str]], scope: Scope,
        effect: Optional[Effect] = None
    ) -> list[Fault]:
        """
        行を上から順にたどる関数

        Parameters
        ----------
        rows: list[tuple[str, int, str, str]]
            欄の名前, 行の番号, 書いた行, 字の形をそろえた行
        scope: Scope
            名前の指す値
        effect: Optional[Effect] = None
            def の中をたどるときに, 呼ぶと起きることを書き込む所

        Returns
        ----------
        faults: list[Fault]
            値をその場で変える行と, 直し方
        """
        faults = []
        for place, number, shown, plain in rows:
            tree = statement(plain)
            faults += [scope.stale[word] for word in names_in(tree, plain)
                       if word in scope.stale]
            if tree is None:
                continue
            if effect is not None:
                self.outer_reads(tree, scope, effect)
            value = getattr(tree, "value", None)
            targets = [tree.target] if isinstance(tree, ast.AnnAssign) else (
                getattr(tree, "targets", [])
            )
            made = [item.id for target in targets if value is not None
                    for item in ast.walk(target) if isinstance(item, ast.Name)]
            row = Fault(place, number, shown, "")
            for change in self.changes(tree, row, scope):
                faults += self.changed(change, scope, made, tree, effect)
            if made:
                self.named(targets, value, scope)
            elif isinstance(tree, ast.AnnAssign) and is_count(
                tree.annotation, scope
            ):
                scope.counts.update(names_in(ast.parse(
                    ast.unparse(tree.target)
                ).body[0], ""))
            elif effect is not None and isinstance(tree, ast.Return):
                source = self.source(value, scope)
                effect.shown = scope.taken.get(
                    self.number(source.name, scope)
                ) if source else None

        return faults

    def changes(
        self, tree: ast.stmt, row: Fault, scope: Scope
    ) -> Iterator[Change]:
        """
        1 行の中で, 値をその場で変える所を返す関数

        Parameters
        ----------
        tree: ast.stmt
            行の構文木
        row: Fault
            行の場所
        scope: Scope
            名前の指す値

        Yields
        ----------
        change: Change
            変える名前と, 直す所. 文の {} には, 一緒に変わる名前が入る
        """
        name = tree.target.id if isinstance(tree, ast.AugAssign) and (
            isinstance(tree.target, ast.Name)
        ) else ""
        if name in scope.counts:
            scope.turns[name] = next(self.fresh)
        elif name:
            example = kept_form(tree)
            message = (
                f"{name} と {{}} は同じ値を指しているので、PyTorch と NumPy では、こ"
                f"の行で {{}} の値も変わります。{{}} を元の値のまま使うなら、「"
                f"{example}」と書いてください。"
            )
            yield Change(Source(name, scope.pieces.get(name)),
                         replace(row, example=example, message=message))
        for node in ast.walk(tree):
            source = self.source(node.args[0], scope) if (
                is_inplace(node)
            ) else None
            if source:
                yield Change(source, replace(row, message=(
                    f"この行は、渡した {source.name} の値も変えます (inplace=Tr"
                    f"ue の働き)。{{}} を後でも使うので、{UNPLACED}"
                )))
            if not isinstance(node, ast.Call) or not isinstance(
                node.func, ast.Name
            ) or node.func.id not in self.rules:
                continue
            rule = self.rules[node.func.id]
            effect = self.studied(rule.name)
            for taken, fault in effect.changed.items():
                source = self.source(given_to(rule, node, taken), scope)
                if source:
                    yield Change(source, fault, effect.later[taken],
                                 taken in rule.taken)

    def changed(
        self, change: Change, scope: Scope, made: list[str], tree: ast.stmt,
        effect: Optional[Effect]
    ) -> list[Fault]:
        """
        値をその場で変えた後の, 名前の様子を書き込む関数

        Parameters
        ----------
        change: Change
            変える所
        scope: Scope
            名前の指す値
        made: list[str]
            この行で名前を付ける値
        tree: ast.stmt
            行の構文木
        effect: Optional[Effect]
            def の中なら, 呼ぶと起きることを書き込む所

        Returns
        ----------
        faults: list[Fault]
            決まりを呼んだ行の中で, 変わる値をほかの所にも使っている場合の直す所
        """
        (name, piece), fault, later, passed = change
        number = self.number(name, scope)
        kept = isinstance(tree, ast.AugAssign) and tree.target.id == name
        others = [other for other, value in scope.values.items()
                  if value == number and not (kept and other == name)
                  and not are_apart(piece, scope.pieces.get(other))]
        for other in others:
            if other not in made:
                scope.stale[other] = replace(
                    fault, message=fault.message.replace("{}", other)
                )
        taken = scope.taken.get(number)
        if effect is not None and taken is not None:
            way = "呼ぶときに渡した" if taken in scope.inner else "def の外の"
            effect.later.setdefault(taken, set()).update(
                later, () if kept else {*names_in(tree, "")} - {*scope.inner}
            )
            effect.changed.setdefault(taken, replace(fault, message=(
                f"この行は、{way} {{}} の値も変えます (PyTorch と NumPy の動き)。"
                "{} をほかの所でも使っているので、" + (
                    f"「{fault.example}」と書いてください。" if fault.example
                    else UNPLACED
                )
            )))

        # f(h) * h のように, 同じ行のほかの所でも使う値と, h を渡した def の中で, h の
        # まま読む値
        used = [*later, *(node.id for node in ast.walk(tree)
                          if isinstance(node, ast.Name)
                          and isinstance(node.ctx, ast.Load))]
        again = [other for other in others
                 if used.count(other) > (passed and other == name)]
        faults = [] if kept or not again else [replace(
            fault, message=fault.message.replace("{}", again[0])
        )]

        return faults

    def named(
        self, targets: list[ast.expr], value: ast.expr, scope: Scope
    ) -> None:
        """
        名前を付けた値を書き込む関数

        Parameters
        ----------
        targets: list[ast.expr]
            付ける名前. a = b = 式 では 2 つ
        value: ast.expr
            式
        scope: Scope
            名前の指す値

        Returns
        ----------
        None
        """
        pairs = []
        for target in targets:
            listed = isinstance(target, (ast.Tuple, ast.List))
            names = target.elts if listed else [target]
            parts = value.elts if listed and isinstance(
                value, ast.Tuple
            ) and len(value.elts) == len(names) else [value] * len(names)
            pairs += [(name.id, part) for name, part in zip(names, parts)
                      if isinstance(name, ast.Name)]

        # 値は, 名前を付け直す前のもの
        found = [(name, self.source(part, scope), is_count(part, scope))
                 for name, part in pairs]
        fresh, parted = next(self.fresh), len(pairs) > len(targets) and (
            len({id(part) for _, part in pairs}) == 1
        )
        numbers = [self.number(source.name, scope)
                   if source else fresh if len(targets) > 1
                   else next(self.fresh) for _, source, _ in found]
        for place, ((name, source, counted), number) in enumerate(
            zip(found, numbers)
        ):
            # a, b = h.chunk(2, dim=1) の a と b は, 重ならない
            scope.pieces[name] = Piece(fresh, [ast.Constant(place)]) if (
                parted
            ) else source.piece if source else None
            scope.values[name], scope.turns[name] = number, next(self.fresh)
            scope.stale.pop(name, None)
            scope.counts.discard(name)
            if counted:
                scope.counts.add(name)

    def number(self, name: str, scope: Scope) -> int:
        """
        名前の指す値の番号を返す関数

        Parameters
        ----------
        name: str
            名前
        scope: Scope
            名前の指す値 (初めて見る名前は, def の外の名前として書き込む)

        Returns
        ----------
        number: int
            番号
        """
        if name not in scope.values:
            scope.values[name] = next(self.fresh)
            scope.taken[scope.values[name]] = name

        return scope.values[name]

    def outer_reads(
        self, tree: ast.stmt, scope: Scope, effect: Effect
    ) -> None:
        """
        def の中の 1 行が読む, 外の名前を書き込む関数

        Parameters
        ----------
        tree: ast.stmt
            行の構文木
        scope: Scope
            名前の指す値
        effect: Effect
            呼ぶと起きること

        Returns
        ----------
        None
        """
        names = {*names_in(tree, "")}

        # r = h[:, :] の後の r は, 外の h を読む
        names |= {scope.taken[number] for name, number in scope.values.items()
                  if name in names and number in scope.taken}
        names -= {*scope.inner}
        for name in names & {*self.rules}:
            names |= self.studied(name).reads
        effect.reads |= names - {*self.rules}

        # 値を変えた行より後の行で読む名前だけを, 変えた後に読む名前とみなす
        for later in effect.later.values():
            later |= names

    def source(
        self, node: Optional[ast.expr], scope: Scope
    ) -> Optional[Source]:
        """
        式が, 計算せずにそのまま指している値を返す関数

        Parameters
        ----------
        node: Optional[ast.expr]
            式. 例: u, u[:, 1:], u.view(-1, 2)
        scope: Scope
            名前の指す値

        Returns
        ----------
        source: Optional[Source]
            値 (計算した新しい値なら None)
        """
        inner: Optional[ast.expr] = None
        if isinstance(node, ast.Name):
            return None if node.id in scope.counts else (
                Source(node.id, scope.pieces.get(node.id))
            )
        if isinstance(node, ast.Subscript):
            inner = node.value if is_slice(node.slice, scope) else None
        elif isinstance(node, ast.Attribute):
            inner = node.value if node.attr in VIEW_PARTS else None
        elif is_inplace(node):
            inner = node.args[0]
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            rule = self.rules.get(node.func.id)
            shown = self.studied(rule.name).shown if rule else None
            inner = given_to(rule, node, shown) if rule and shown else (
                node.args[0] if rule is None and node.args
                and node.func.id in VIEWS else None
            )
        elif isinstance(node, ast.Call) and isinstance(
            node.func, ast.Attribute
        ) and node.func.attr in VIEWS:
            owner = node.func.value
            tooled = isinstance(owner, ast.Name) and owner.id in TOOLS
            inner = owner if not tooled else (
                node.args[0] if node.args else None
            )
        source = self.source(inner, scope) if inner is not None else None
        if source and source.piece is None and isinstance(
            node, ast.Subscript
        ) and isinstance(inner, ast.Name):
            items = node.slice.elts if isinstance(
                node.slice, ast.Tuple
            ) else [node.slice]
            source = Source(source.name, Piece(
                scope.turns.setdefault(source.name, next(self.fresh)),
                [self.marked(item, scope) for item in items]
            ))

        return source

    def marked(self, item: ast.expr, scope: Scope) -> ast.expr:
        """
        選んだ所の中の名前に, 名前を付けた回の番号を足す関数

        Parameters
        ----------
        item: ast.expr
            1 つの軸の選び方. 例: :d
        scope: Scope
            名前の指す値

        Returns
        ----------
        marked: ast.expr
            番号を足した構文木 (d -= 1 の前と後の d を, 別の数として比べる)
        """
        marked = copy.deepcopy(item)
        for node in ast.walk(marked):
            if isinstance(node, ast.Name):
                turn = scope.turns.setdefault(node.id, next(self.fresh))
                node.id = f"{node.id} {turn}"

        return marked


def separate_texts(
    texts: Mapping[str, Optional[str]]
) -> dict[str, Optional[str]]:
    """
    関数に渡した inplace=True を除いた文を返す関数

    式の値は, 新しい値を作るときと同じになる. 渡した値が変わる所は, 除く前に調べる

    Parameters
    ----------
    texts: Mapping[str, Optional[str]]
        欄の名前から, 答えの文

    Returns
    ----------
    given: dict[str, Optional[str]]
        除いた文
    """
    given = {field: text and re.sub(
        r",\s*inplace\s*=\s*(?:True|False)\b", "", text
    ) for field, text in texts.items()}

    return given


def is_inplace(node: Optional[ast.AST]) -> bool:
    """
    inplace=True を付けて, 渡した値を変える呼び出しかを返す関数

    Parameters
    ----------
    node: Optional[ast.AST]
        構文木

    Returns
    ----------
    inplace: bool
        例: F.relu(h, inplace=True) なら True
    """
    inplace = isinstance(node, ast.Call) and bool(node.args) and any(
        item.arg == "inplace" and isinstance(item.value, ast.Constant)
        and item.value.value is True for item in node.keywords
    )

    return inplace


def given_to(rule: Rule, call: ast.Call, name: str) -> Optional[ast.expr]:
    """
    決まりの中の名前が指す, 呼んだ所の式を返す関数

    Parameters
    ----------
    rule: Rule
        呼ぶ決まり
    call: ast.Call
        呼び出し
    name: str
        決まりの受け取る値の名前か, 決まりの外の名前

    Returns
    ----------
    given: Optional[ast.expr]
        渡した式 (渡していなければ None). 外の名前なら, 同じ名前
    """
    values = {**dict(zip(rule.taken, call.args)), **{
        item.arg: item.value for item in call.keywords if item.arg
    }}
    given = values.get(name) if name in rule.taken else (
        ast.Name(name, ast.Load())
    )

    return given


def are_apart(first: Optional[Piece], second: Optional[Piece]) -> bool:
    """
    同じ値の 2 つの一部が, 重ならないと言い切れるかを返す関数

    Parameters
    ----------
    first: Optional[Piece]
        一方の選んだ所 (全体なら None)
    second: Optional[Piece]
        もう一方の選んだ所

    Returns
    ----------
    apart: bool
        h[:, :4] と h[:, 4:] のように, どれかの軸で重ならなければ True
    """
    if first is None or second is None or first.whole != second.whole:
        return False

    # None と ... は軸をずらすので, 同じ場所にあるときだけ比べる
    moved = [[place for place, item in enumerate(piece.places)
              if isinstance(item, ast.Constant)
              and item.value in (None, Ellipsis)] for piece in (first, second)]
    apart = moved[0] == moved[1] and (
        not moved[0] or len(first.places) == len(second.places)
    ) and any(is_passed(one, other) or is_passed(other, one)
              for one, other in zip(first.places, second.places))

    return apart


def is_passed(first: ast.expr, second: ast.expr) -> bool:
    """
    1 つの軸で, 選んだ所の終わりが, もう一方の始まりより前かを返す関数

    Parameters
    ----------
    first: ast.expr
        前にあるかを調べる方. 例: :4, 0
    second: ast.expr
        後にあるかを調べる方. 例: 4:, 1

    Returns
    ----------
    passed: bool
        言い切れれば True. 負の数は, 軸の長さが分からないので, 同じ書き方のときだけ
        比べる
    """
    start = second.lower if isinstance(second, ast.Slice) else second
    end = first.upper if isinstance(first, ast.Slice) else (
        ast.Constant(first.value + 1) if is_whole(first) else None
    )
    if end is None or start is None:
        return False
    whole = is_whole(end) and is_whole(start)
    passed = end.value <= start.value if whole else (
        ast.dump(end) == ast.dump(start)
    )

    return passed


def is_whole(node: ast.expr) -> bool:
    """
    0 以上の整数を書いた所かを返す関数

    Parameters
    ----------
    node: ast.expr
        構文木

    Returns
    ----------
    whole: bool
        整数なら True
    """
    whole = isinstance(node, ast.Constant) and type(node.value) is int

    return whole


def statement(plain: str) -> Optional[ast.stmt]:
    """
    1 行を Python の文として読む関数

    Parameters
    ----------
    plain: str
        字の形をそろえた行

    Returns
    ----------
    tree: Optional[ast.stmt]
        構文木 (「w: 求める 3」のような行と, 書きかけの行では None)
    """
    try:
        body = ast.parse(plain.replace("^", "**")).body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    tree = body[0] if len(body) == 1 else None

    return tree


def names_in(tree: Optional[ast.stmt], plain: str) -> list[str]:
    """
    行の式で使う名前を返す関数

    Parameters
    ----------
    tree: Optional[ast.stmt]
        行の構文木
    plain: str
        字の形をそろえた行. Python の文でない行では, 使っていそうな名前を全て返す
        (モデルの行は, 受け取る値の名前を書くだけなので除く)

    Returns
    ----------
    names: list[str]
        名前
    """
    if tree is None and re.match(r"[^:]+:\s*モデル", plain):
        return []
    names = re.findall(r"(?<![\w.])[^\W\d]\w*", plain) if tree is None else [
        node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
        and (isinstance(node.ctx, ast.Load)
             or isinstance(tree, ast.AugAssign) and node is tree.target)
    ]

    return names


def kept_form(tree: ast.AugAssign) -> str:
    """
    その場で変える行を, 新しい値を作る行に直す関数

    Parameters
    ----------
    tree: ast.AugAssign
        行の構文木. 例: u += 1

    Returns
    ----------
    text: str
        直した行. 例: u = u + 1
    """
    value = ast.BinOp(ast.Name(tree.target.id, ast.Load()), tree.op,
                      tree.value)
    text = f"{tree.target.id} = {ast.unparse(value)}".replace("**", "^")

    return text


def is_slice(node: ast.expr, scope: Scope) -> bool:
    """
    値を写さずに, 一部を指す選び方かを返す関数

    Parameters
    ----------
    node: ast.expr
        [] の中. 例: :, 1:
    scope: Scope
        名前の指す値

    Returns
    ----------
    sliced: bool
        範囲と 1 つの数だけなら True (番号の並びか条件で選ぶと, 新しい値になる)
    """
    items = node.elts if isinstance(node, ast.Tuple) else [node]
    sliced = all(isinstance(item, ast.Slice) or isinstance(
        item, ast.Constant
    ) or is_count(item, scope) for item in items)

    return sliced


def is_count(node: ast.expr, scope: Scope) -> bool:
    """
    配列でない, ただの数かを返す関数

    Parameters
    ----------
    node: ast.expr
        式. 例: 3, u.shape[0], 2 * n
    scope: Scope
        名前の指す値

    Returns
    ----------
    counted: bool
        数と, 配列の大きさと, その計算だけなら True
    """
    if isinstance(node, ast.Constant):
        counted = isinstance(node.value, (int, float))
    elif isinstance(node, ast.Name):
        counted = node.id in scope.counts
    elif isinstance(node, ast.BinOp):
        counted = is_count(node.left, scope) and is_count(node.right, scope)
    elif isinstance(node, ast.UnaryOp):
        counted = is_count(node.operand, scope)
    elif isinstance(node, ast.Subscript):
        counted = is_count(node.value, scope)
    elif isinstance(node, ast.Attribute):
        counted = node.attr in COUNTS
    elif isinstance(node, ast.Call):
        name = getattr(node.func, "id", getattr(node.func, "attr", ""))
        counted = name in COUNTS or name in NUMBERS and bool(node.args) and (
            all(is_count(item, scope) for item in node.args)
        )
    else:
        counted = False

    return counted
