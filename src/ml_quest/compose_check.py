# 役割「式で組み立てる」の, 読んだ行の突き合わせ. 式に出てくる名前, モデルの
# 呼び方, 学ぶものと小さくするもののつながりを確かめ, 直した行の例を作る.
# 画面が書いた行をその場で確かめるので, PyTorch を読まない
import ast
import re
from typing import Iterable, Mapping, Optional

from ml_quest.compose_lines import NAME, Fault, Reading, plain_line
from ml_quest.compose_shapes import (
    Shapes, calls_of, fill_ports, followed, model_example, size_mismatch
)
from ml_quest.formula_book import STEP, Book
from ml_quest.formula_syntax import (
    FUNCTIONS, FormulaError, clean_text, formula_error, formula_names,
    near_names, parse_formula
)

# 学習のコードがまだ探せない, 求める値の種類 (config の項目から, 画面の言葉)
UNSEARCHED: dict[str, str] = {
    "order": "順列", "integer": "整数", "binary": "0/1", "choice": "選択"
}

# 微分をほかの書き方で書いた所 (u_xx, du/dx, ∂u/∂x, ∂^2u/∂x^2)
FRACTION = re.compile(
    rf"[d∂](?:\^(\d))?\s*({NAME})\s*/\s*[d∂]\s*({NAME}?)(?:\^(\d))?(?!\w)"
)


class Checker:
    def __init__(
        self, reading: Reading, data: Mapping[str, Optional[list]]
    ):
        # 読んだ行と, データの名前から 1 件の形を保存
        self.reading = reading
        self.data = dict(data)

        # 式で使える名前と, そのうち d と at で使える名前 (モデルのほか) を保存
        self.names = [*self.data, *reading.defined, *sorted(reading.broken)]
        self.models = [
            *reading.models,
            *(name for name in reading.broken if name not in reading.defined)
        ]
        self.moving = [name for name in self.names
                       if name not in (*reading.models, *reading.outputs)]

    def settled_message(self, text: str) -> str:
        """
        学習の前に 1 回だけ計算する式の, 直す所を確かめる関数

        Parameters
        ----------
        text: str
            決まっている値か, 始めの値か, 既知の値の式

        Returns
        ----------
        message: str
            直す所の文 (無ければ空)
        """
        usable = [*self.reading.constants, *sorted(self.reading.broken)]
        message = formula_error(text, usable, mixed=True)
        if message is None:
            return ""
        try:
            names = formula_names(parse_formula(
                text, self.models, mixed=True
            ))
        except FormulaError:
            return message
        moving = next((name for name in names if name in self.names
                       and name not in usable), None)
        if moving is not None:
            message = (
                f"{moving} は、学習の間に変わる値です。ここで使えるのは、決まっ"
                "ている値だけです。"
            )

        return message

    def formula_message(
        self, text: str, looped: bool = False, mixed: bool = True
    ) -> str:
        """
        1 つの式の直す所を, 計算の前に確かめる関数

        Parameters
        ----------
        text: str
            式
        looped: bool = False
            繰り返しの中で計算する式か (今の回数の step を使える)
        mixed: bool = True
            条件を 0 か 1 の値として計算に混ぜてよいか

        Returns
        ----------
        message: str
            直す所の文 (無ければ空)
        """
        names = [*self.names, STEP] if looped else self.names
        message = formula_error(text, names, self.moving, self.models, mixed)
        if message is None:
            message = self.call_message(
                parse_formula(text, self.models, mixed)
            )
        elif message.startswith(f"{STEP} という名前"):
            message = (
                f"{STEP} (繰り返しの今の回数) は、繰り返しと途中の量の式だけで"
                "使えます。"
            )

        text = message or ""

        return text

    def call_message(self, tree: ast.expr) -> str:
        """
        モデルの呼び方と, 微分する名前の直す所を返す関数

        Parameters
        ----------
        tree: ast.expr
            式の構文木

        Returns
        ----------
        message: str
            直す所の文 (無ければ空)
        """
        networks = self.reading.networks
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fixed = [] if node.func.id != "d" else [
                item.id for item in node.args[1:]
                if isinstance(item, ast.Name)
                and item.id in self.reading.constants
            ]
            if fixed:
                message = (
                    f"{fixed[0]} は決まっている値なので、微分できません。学習で"
                    f"求める値なら、「{fixed[0]}: 求める」と書いてください。"
                )
                return message
            if node.func.id not in networks:
                continue
            name, count = node.func.id, len(node.args)
            wanted = len(
                followed(self.reading, name).get("inputs") or {}
            )
            if wanted and count != wanted:
                message = (
                    f"モデル {name} に渡す値の数が合いません ({count} つ)。"
                    f"受け取るのは {wanted} つです。"
                )
                return message
        for name in formula_names(tree):
            owner = self.reading.outputs.get(name, name)
            model = self.reading.models.get(owner)
            if model is not None and not model.get("inputs"):
                message = (
                    f"モデル {owner} は大きさだけで決めているので、括弧なしの "
                    f"{name} は使えません。{owner}(…) のように、渡す値を括弧の"
                    "中に書いてください。"
                )
                return message

        return ""

    def repaired(
        self, text: str, looped: bool = False, mixed: bool = True
    ) -> str:
        """
        よくある書き間違いを直した式を返す関数

        Parameters
        ----------
        text: str
            合わない式
        looped: bool = False
            繰り返しの中で計算する式か
        mixed: bool = True
            条件を 0 か 1 の値として計算に混ぜてよいか

        Returns
        ----------
        repaired: str
            直した式 (直す所が残るなら空)
        """
        steps = (spelled_bars, self.spelled_slopes, spelled_products,
                 self.spelled_names)
        fixed = plain_line(text)
        for step in steps:
            fixed = step(fixed)
            if not self.formula_message(fixed, looped, mixed):
                return fixed

        return ""

    def spelled_slopes(self, text: str) -> str:
        """
        u_xx や du/dx の形の微分を, d(u, x, x) に直す関数

        Parameters
        ----------
        text: str
            式

        Returns
        ----------
        spelled: str
            直した式
        """
        spelled = text
        for found in list(FRACTION.finditer(text)):
            count, name, place, _ = found.groups()
            if name in self.names and place in self.names:
                order = ", ".join([place] * int(count or 1))
                spelled = spelled.replace(found.group(),
                                          f"d({name}, {order})")
        for word in set(re.findall(NAME, spelled)):
            head, line, tail = word.rpartition("_")
            order = split_places(tail, self.moving) if line else []
            if word not in self.names and head in self.names and order:
                spelled = re.sub(rf"(?<!\w){re.escape(word)}(?!\w)",
                                 f"d({head}, {', '.join(order)})", spelled)

        return spelled

    def spelled_names(self, text: str) -> str:
        """
        無い名前を, つづりの近い名前に直す関数

        Parameters
        ----------
        text: str
            式

        Returns
        ----------
        spelled: str
            直した式
        """
        spelled = text
        usable = [*self.names, *FUNCTIONS, STEP]
        for word in dict.fromkeys(re.findall(NAME, text)):
            near = [] if word in usable else near_names(word, usable)
            if near:
                spelled = re.sub(rf"(?<!\w){re.escape(word)}(?!\w)", near[0],
                                 spelled)

        return spelled


def split_places(text: str, places: Iterable[str]) -> list[str]:
    """
    u_xt の xt のように続けて書いた座標を, 名前に分ける関数

    Parameters
    ----------
    text: str
        続けて書いた座標
    places: Iterable[str]
        座標の名前

    Returns
    ----------
    order: list[str]
        座標の名前 (分けられなければ空)
    """
    longest = sorted(places, key=len, reverse=True)
    order: list[str] = []
    while text:
        name = next((item for item in longest if text.startswith(item)), None)
        if name is None:
            return []
        order.append(name)
        text = text[len(name):]

    return order


def split_chain(text: str) -> list[str]:
    """
    0 <= p <= 1 の形の条件を, 2 つの条件に分ける関数

    Parameters
    ----------
    text: str
        式

    Returns
    ----------
    sides: list[str]
        2 つの条件 (この形でなければ空)
    """
    pieces = re.split(r"\s*(<=|>=|<|>|≤|≥|≦|≧)\s*", text)
    sides = [] if len(pieces) != 5 else [
        " ".join(pieces[:3]), " ".join(pieces[2:])
    ]

    return sides


def spelled_bars(text: str) -> str:
    """
    |x| を abs(x) に直す関数

    Parameters
    ----------
    text: str
        式

    Returns
    ----------
    spelled: str
        直した式
    """
    spelled = re.sub(r"\|([^|]+)\|", r"abs(\1)", text)

    return spelled


def spelled_products(text: str) -> str:
    """
    書き忘れた掛け算の * を足す関数

    Parameters
    ----------
    text: str
        式. 例: sin(2 pi x)

    Returns
    ----------
    spelled: str
        直した式. 例: sin(2*pi*x)
    """
    # 1e-3 と 2j の e と j は, 数の一部
    spelled = re.sub(
        r"(?<![\w.])(\d+(?:\.\d+)?)(?![\d.]|[eE][+-]?\d|j(?!\w))\s*"
        r"(?=[^\W\d]|\()", r"\1*", text
    )
    spelled = re.sub(r"\)\s*(?=[\w(])", ")*", spelled)
    spelled = re.sub(r"(?<=\w)\s+(?=[\w(])", "*", spelled)

    return spelled


def check_reading(
    reading: Reading, data: Mapping[str, Optional[list]]
) -> None:
    """
    読んだ行を突き合わせ, 直す所を足す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所を faults に足す)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)

    Returns
    ----------
    None
    """
    checker = Checker(reading, data)
    check_data(reading, data)
    check_constants(checker)
    check_values(checker)
    check_models(checker)
    check_formulas(checker)
    if not reading.faults:
        check_learned(reading)
    if not reading.faults:
        check_sizes(reading, data)
    reading.faults.sort(key=fault_place)


def fault_place(fault: Fault) -> tuple[int, int]:
    """
    直す所を, 欄と行の順に並べるための値を返す関数

    Parameters
    ----------
    fault: Fault
        直す所

    Returns
    ----------
    place: tuple[int, int]
        欄の順と行の番号
    """
    place = (("names", "terms", "measures").index(fault.field), fault.line)

    return place


def add_fault(
    reading: Reading, place: str, name: str, message: str, example: str = ""
) -> None:
    """
    名前を書いた行に, 直す所を 1 つ足す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    place: str
        欄の名前
    name: str
        名前 (欄に無ければ, 欄の全体)
    message: str
        何が合わないかの文
    example: str = ""
        直した行の例

    Returns
    ----------
    None
    """
    number, shown = reading.lines.get((place, name), (0, ""))
    reading.faults.append(Fault(place, number, shown, message, example))


def check_data(
    reading: Reading, data: Mapping[str, Optional[list]]
) -> None:
    """
    データの名前と同じ名前を付けていないかを確かめる関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前

    Returns
    ----------
    None
    """
    for name in reading.defined:
        if name in data:
            add_fault(
                reading, "names", name,
                f"{name} は、入れたデータの名前です。書かなくても式で使えます。"
                "別のものなら、名前を替えてください。"
            )


def check_constants(checker: Checker) -> None:
    """
    学習の前に 1 回だけ計算する式 (決まっている値, 求める値の始めの値, 既知の
    値) を確かめる関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの

    Returns
    ----------
    None
    """
    reading = checker.reading
    written = [
        *(("names", name, "", text)
          for name, text in reading.constants.items()),
        *(("names", name, "始めの値の式: ", item.get("start"))
          for name, item in reading.unknowns.items()),
        *(("measures", name, "最良の値の式: ", item.get("known"))
          for name, item in reading.measures.items())
    ]
    for place, name, label, text in written:
        message = checker.settled_message(text) if (
            isinstance(text, str)
        ) else ""
        if message:
            # 毎回変わる値を使う式は, 途中の量の書き間違い
            moved = not label and not checker.formula_message(text)
            add_fault(
                reading, place, name, label + message
                + ("毎回計算する量は、「=」で書いてください。" if moved
                   else ""), f"{name} = {text}" if moved else ""
            )


def check_values(checker: Checker) -> None:
    """
    途中の量と繰り返しの式と, 求める値の種類を確かめる関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの

    Returns
    ----------
    None
    """
    reading = checker.reading
    for name, item in reading.unknowns.items():
        word = next((label for key, label in UNSEARCHED.items()
                     if key in item), None)
        if word:
            add_fault(
                reading, "names", name,
                f"{word}を求める課題の学習のコードは、まだ書き出せません。"
                "連続の値に置き換えられる課題なら、範囲で書いてください。"
            )

    # 途中の量は, 繰り返しの中で使うことがあるので step も使える
    written = {
        **{name: [("", text)] for name, text in reading.values.items()},
        **{name: [("始めの値", item["start"]), ("次の値", item["next"])]
           for name, item in reading.states.items()}
    }
    for name, parts in written.items():
        for label, text in parts:
            looped = label != "始めの値"
            message = checker.formula_message(text, looped)
            if message:
                fixed = checker.repaired(text, looped)
                shown = reading.lines[("names", name)][1]
                add_fault(
                    reading, "names", name,
                    (f"{label}の式: " if label else "") + message,
                    f"{name} = {fixed}" if fixed and not label
                    else shown.replace(text, fixed) if fixed
                    and text in shown else ""
                )


def check_models(checker: Checker) -> None:
    """
    モデルが受け取るものと, 追いかける相手と, 同じ形にする相手を確かめる
    関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの

    Returns
    ----------
    None
    """
    reading = checker.reading
    for name, network in reading.networks.items():
        leader = reading.models[name].get("follows")
        if leader is not None and (
            leader == name or leader not in checker.models
        ):
            others = [item for item in reading.models if item != name]
            add_fault(
                reading, "names", name,
                f"追いかける相手 {leader} というモデルがありません。モデルの"
                f"名前: {'、'.join(others) or 'ありません'}。"
            )
        sources = [
            item.get("source") or item.get("like")
            for part in ("inputs", "outputs")
            for item in network.get(part, {}).values()
        ]
        for source in sources:
            if source is None:
                continue
            if source in checker.names and source not in reading.models:
                continue
            near = near_names(source, checker.names)
            usable = near or [item for item in checker.names
                              if item not in reading.models]
            add_fault(
                reading, "names", name,
                f"{source} という名前がありません。"
                + ("近い名前" if near else "使える名前")
                + f": {'、'.join(usable) or 'ありません'}。大きさだけで決める"
                f"なら「{name}: モデル 16 -> 2」と書き、{name}(…) と呼びます。"
            )


def check_formulas(checker: Checker) -> None:
    """
    小さくするものと, 守る条件と, 確認に使う値の式を確かめる関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの

    Returns
    ----------
    None
    """
    reading = checker.reading
    for place in ("terms", "measures"):
        for name, item in getattr(reading, place).items():
            mixed = place == "measures"
            message = checker.formula_message(item["formula"], mixed=mixed)
            if not message:
                continue
            fixed = checker.repaired(item["formula"], mixed=mixed)
            weight = item.get("weight", 1)
            sides = split_chain(item["formula"])
            add_fault(
                reading, place, name, message,
                f"「{name}: {sides[0]}」と「{name} 2: {sides[1]}」の 2 行"
                if sides else f"{name}: " + (
                    f"{weight} * ({fixed})" if weight != 1 else fixed
                ) if fixed else ""
            )


def check_learned(reading: Reading) -> None:
    """
    学ぶものと小さくするものが, つながっているかを確かめる関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (式はどれも読めたもの)

    Returns
    ----------
    None
    """
    # 途中の量が自分自身に戻らないこと
    trees = {name: parse_formula(item["formula"], reading.models)
             for name, item in reading.terms.items()}
    settled = {name: text for name, text in reading.constants.items()
               if isinstance(text, str)}
    book = Book(reading.models, {**settled, **reading.values}, reading.loops,
                trees.values())
    for name in [*book.rows, *book.owners]:
        try:
            book.reach(name)
        except FormulaError as error:
            add_fault(reading, "names", name, str(error))
            return

    # 学ぶもの
    learned = [
        *(name for name, item in reading.models.items()
          if not item.get("frozen") and not item.get("follows")),
        *reading.unknowns
    ]
    if not learned:
        reading.faults.append(Fault(
            "names", 0, "", "学ぶものがありません。求める値か、学ぶモデルを "
            "1 つ以上書いてください。", "p: 求める 8 x 2, -3..3"
        ))
        return

    # 小さくするもの 1 つずつが使う, 学ぶもの
    reached: set[str] = set()
    for name, tree in trees.items():
        moves = reading.terms[name].get("moves") or learned
        used = [item for item in used_names(tree, book) if item in moves]
        reached.update(used)
        if not used:
            add_fault(
                reading, "terms", name,
                f"この式は、学ぶもの ({'、'.join(moves)}) を使っていないので、"
                "学習で小さくできません。"
            )
    if not trees:
        return
    for name in learned:
        if name not in reached and not reading.faults:
            add_fault(
                reading, "names", name,
                f"{name} を使う式が、「小さくするものと、守る条件」にありませ"
                "ん。使わないなら、この行を消してください。"
            )


def check_sizes(
    reading: Reading, data: Mapping[str, Optional[list]]
) -> None:
    """
    モデルが受け取るものの大きさを式から埋め, 決められない所を足す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの. networks に大きさを埋める)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (データを見るまで決まらなければ None)

    Returns
    ----------
    None
    """
    shapes = Shapes(reading, data)
    for name, network in reading.networks.items():
        if "copies" in network:
            continue
        counts = {len(node.args) for node in calls_of(reading, name)
                  if node.args}
        if len(counts) > 1:
            add_fault(
                reading, "names", name,
                f"モデル {name} に渡す値の数が、式によって違います ("
                f"{'、'.join(map(str, sorted(counts)))} つ)。そろえてください。"
            )
            continue
        fill_ports(shapes, name)
        message, example = size_mismatch(shapes, name)
        if message:
            add_fault(reading, "names", name, message, example)
            continue

        # 形を見るまで決まらないデータは, 学習のコードが埋める
        opened = {key: port for key, port in network["inputs"].items()
                  if "shape" not in port and data.get(
                      port.get("source"), [0]) is not None}
        if opened or not network["inputs"]:
            source = next((port["source"] for port in opened.values()
                           if "source" in port), None)
            filled = {
                key: {"shape": [16], **port} if key in opened else port
                for key, port in network["inputs"].items()
            } or {"in1": {"shape": [16]}}
            add_fault(
                reading, "names", name,
                (f"{source} " if source else f"モデル {name} に渡す値")
                + "の大きさを、式から決められませんでした。渡す値の列の数を書い"
                "てください。画像なら 3 x 64 x 64 のように書きます。",
                model_example(reading, name, filled)
            )


def used_names(tree: ast.expr, book: Book) -> set[str]:
    """
    式の計算に要る全ての名前を, 途中の量をたどって集める関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木
    book: Book
        途中の量と繰り返しの式

    Returns
    ----------
    names: set[str]
        名前 (関数の形で呼んだモデルも含む)
    """
    names: set[str] = set()
    trees = [tree]
    while trees:
        node = trees.pop()
        found = set(called_names(node))
        for name in formula_names(node):
            found |= book.reach(name)
        for name in found - names:
            loop = book.owners.get(name)
            trees += [book.rows[name]] if name in book.rows else (
                [*loop.starts.values(), *loop.nexts.values()]
                if loop is not None else []
            )
        names |= found

    return names


def called_names(tree: ast.expr) -> list[str]:
    """
    関数の形で呼んだ名前を返す関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木

    Returns
    ----------
    names: list[str]
        関数かモデルの名前
    """
    names = [node.func.id for node in ast.walk(tree)
             if isinstance(node, ast.Call)]

    return names


def config_formula(text: str) -> str:
    """
    書いた式を, config に書く形にする関数

    Parameters
    ----------
    text: str
        式

    Returns
    ----------
    formula: str
        記号をそろえた式 (条件の = は ==, べき乗の ^ は **)
    """
    formula = clean_text(text)

    return formula
