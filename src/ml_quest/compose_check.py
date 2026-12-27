# 役割「式で組み立てる」の, 読んだ行の突き合わせ. 式に出てくる名前, モデルの
# 呼び方, 学ぶものと小さくするもののつながりを確かめ, 直した行の例を作る.
# 画面が書いた行をその場で確かめるので, PyTorch を読まない
import ast
import re
from typing import Mapping, Optional

from ml_quest.compose_fit import check_fit, outer_rows
from ml_quest.compose_hints import (
    USABLE, bracket_hint, function_hint, kind_hint, symbol_hint
)
from ml_quest.compose_lines import Fault, Reading, split_outside
from ml_quest.compose_repair import (
    like_written, repaired, short_message, split_rows
)
from ml_quest.compose_shapes import (
    Shapes, calls_of, fill_ports, followed, model_example, size_mismatch
)
from ml_quest.formula_book import STEP, Book
from ml_quest.formula_syntax import (
    FormulaError, clean_text, formula_error, formula_names, near_names,
    parse_formula, relation_of
)

# 学習のコードがまだ探せない, 求める値の種類 (config の項目から, 画面の言葉)
UNSEARCHED: dict[str, str] = {
    "order": "順列", "integer": "整数", "binary": "0/1", "choice": "選択"
}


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
        else:
            message = self.explained(text, message, looped)

        return message

    def explained(self, text: str, message: str, looped: bool) -> str:
        """
        式を読めなかった理由を, 直し方の分かる文にする関数

        Parameters
        ----------
        text: str
            式
        message: str
            式の読み取りの文
        looped: bool
            繰り返しの中で計算する式か

        Returns
        ----------
        explained: str
            画面に出す文 (言い換えられなければ, 元の文)
        """
        word = message.split(" ")[0]
        if "という関数は使えません" in message:
            hint = function_hint(message) or symbol_hint(word) or (
                f"{message}モデルを呼ぶなら、使える名前: "
                f"{'、'.join(self.models)}。"
                if self.models and "近い名前" not in message
                and word not in self.names else ""
            )
        elif message.startswith(f"{word} という名前がありません"):
            # 数式で決まった意味を持つ 1 文字と, 番号の付いた名前
            usual = re.fullmatch(r"[eijknT]|\w+_[ijkn]|[Ee]pochs?", word)
            hint = symbol_hint(text) if usual else ""
            if looped and len(word) == 1:
                hint = f"今の回数は {STEP} (0 から) と書きます。"
            elif re.search(rf"\[\s*{re.escape(word)}\s*\]", text) and (
                word in ("end", "last", "最後", "最終", "終わり")
            ):
                hint = "最後の値は [-1] で選びます。"
            hint = f"{word} という名前がありません。{hint}" if hint else ""
        elif message.startswith(f"式「{clean_text(text)}」を読めません"):
            hint = "この書き方は読めません。" + (
                bracket_hint(text) or symbol_hint(text) or USABLE
            )
        elif "の書き方は使えません" in message:
            hint = symbol_hint(text) if (
                len(split_outside(text, ",")) == 1
            ) else "2 つの式は、行を分けて、1 つずつ名前を付けてください。"
            hint = f"この書き方は読めません。{hint}" if hint else ""
        else:
            hint = ""
        explained = hint or message

        return explained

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
                value = self.reading.constants[fixed[0]]
                limits = isinstance(value, list) and len(value) == 2
                message = (
                    f"{fixed[0]} は決まっている値なので、微分できません。" + (
                        f"範囲なら、「{fixed[0]}: {value[0]:g}..{value[1]:g}」と"
                        "書いてください。" if limits and all(
                            isinstance(item, (int, float)) for item in value
                        ) else f"学習で求める値なら、「{fixed[0]}: 求める」と書"
                        "いてください。"
                    )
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
    if not reading.faults:
        check_fit(Shapes(reading, data))
    name_kinds(checker)
    reading.faults.sort(key=fault_place)


def name_kinds(checker: Checker) -> None:
    """
    まだ書けない種類の行で, 直す所の文を, 種類の案内に替える関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの

    Returns
    ----------
    None
    """
    reading = checker.reading
    faults, hinted = [], set()
    for fault in reading.faults:
        hint = "" if fault.field != "names" or not fault.line else (
            kind_hint(fault.text, checker.names)
        )
        if not hint:
            faults.append(fault)
        elif fault.line not in hinted:
            hinted.add(fault.line)
            faults.append(Fault(fault.field, fault.line, fault.text, hint))
    reading.faults[:] = faults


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
            # 行の語から決まる案内 (name_kinds) に替わる
            add_fault(reading, "names", name,
                      f"{word}を求める課題は、まだ式で書けません。")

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
                shown = reading.lines[("names", name)][1]
                fixed = like_written(repaired(checker, text, looped), shown)
                message = short_message(message, fixed)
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
                f"追いかける相手のモデル {leader} がありません。" + (
                    f"使えるモデル: {'、'.join(others)}。" if others else ""
                )
            )
        sources = [
            item.get("source") or item.get("like")
            for part in ("inputs", "outputs")
            for item in network.get(part, {}).values()
        ]
        for source in dict.fromkeys(sources):
            if source is None:
                continue
            if source in checker.names and source not in reading.models:
                continue
            near = near_names(source, checker.names)
            usable = near or [item for item in checker.names
                              if item not in reading.models]
            add_fault(
                reading, "names", name,
                f"{source} という名前がありません。" + (
                    f"{'近い' if near else '使える'}名前: "
                    f"{'、'.join(usable)}。" if usable else ""
                ) + "名前の代わりに「16」や「3 x 64 x 64」のように大きさだけを書"
                f"くと、{name}(…) の形で、どの値でも渡せます。"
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
            mixed, text = place == "measures", item["formula"]
            message = checker.formula_message(text, mixed=mixed)
            if not message:
                continue
            weight = item.get("weight", 1)
            rows = [] if mixed else split_rows(checker, text)
            if rows:
                message = "条件は、1 行に 1 つずつ書いてください。"
            else:
                shown = reading.lines[(place, name)][1]
                fixed = like_written(repaired(checker, text, mixed=mixed),
                                     shown)
                message = short_message(message, fixed)
                rows = [fixed] if fixed else []
            whole = [
                titled(reading, place, name, f"{weight} * ({row})"
                       if weight != 1 else row, count)
                for count, row in enumerate(rows, 1)
            ]
            example = "".join(whole) if len(whole) < 2 else (
                "と".join(f"「{row}」" for row in whole)
                + f"の {len(whole)} 行"
            )
            add_fault(reading, place, name, message, example)

    # 大きくしたいと書いたのに, 小さくする式
    for name, item in reading.terms.items():
        # 「最大の誤差」のように, 小さくするものの名前にも「最大」は付く
        wanted = re.search(
            r"大き(?:く(?:する|したい)|いほど)|最大(?:化|に(?:する|したい))|"
            r"[Mm]aximi[sz]e|\((?:最大|[Mm]ax)\)$|^(?:最大|[Mm]ax)$|"
            r"(?:高い|多い|長い)ほど", name
        )
        if not wanted or checker.formula_message(
            item["formula"], mixed=False
        ) or item["formula"].startswith("-"):
            continue
        tree = parse_formula(item["formula"], reading.models)
        if relation_of(tree) is None:
            weight, whole = item.get("weight", 1), item["formula"]
            if isinstance(tree, ast.BinOp):
                whole = f"({whole})"
            if weight != 1:
                whole = f"{weight} * {whole}"
            add_fault(
                reading, "terms", name,
                "この欄に書いた式は、小さくします。大きくしたいものは、式の前に "
                "- を付けてください。",
                titled(reading, "terms", name, "-" + like_written(
                    whole, reading.lines[("terms", name)][1]
                ))
            )


def titled(
    reading: Reading, place: str, name: str, formula: str, count: int = 1
) -> str:
    """
    式だけを替えた行を, 書いた名前のまま作る関数

    「識別 (C だけ)」や「半径 (大きいほど良い)」の括弧を落とすと, 直した行を
    写したときに, 動かすものや向きが黙って変わる

    Parameters
    ----------
    reading: Reading
        読んだ行
    place: str
        欄の名前 (terms か measures)
    name: str
        式の名前
    formula: str
        替えた式
    count: int = 1
        1 行を分けたときの何行目か (2 行目からは, 名前に番号を付ける)

    Returns
    ----------
    line: str
        直した行 (名前を書いていない行なら, 式だけ)
    """
    title, *rest = split_outside(reading.lines[(place, name)][1], ":：", 1)
    if count > 1:
        title = title.replace(name, f"{name} {count}", 1)
    line = f"{title}: {formula}" if rest else formula

    return line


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

    # 繰り返しの外では, 今の回数が決まらない
    outer = outer_rows(book, [*trees.values(), *(
        parse_formula(item["formula"], reading.models, mixed=True)
        for item in reading.measures.values()
    )])
    wrong = next((name for name in outer
                  if STEP in formula_names(book.rows[name])), None)
    if wrong is not None:
        add_fault(
            reading, "names", wrong,
            f"{STEP} は、繰り返しの今の回数です。{wrong} は繰り返しの外の式でも"
            "使っているので、値が決まりません。学習の進み具合で変わる値は、まだ"
            "式で書けません。"
        )
        return

    # 小さくするもの 1 つずつが使う, 学ぶもの
    found: set[str] = set()
    for name, tree in trees.items():
        moves = reading.terms[name].get("moves") or learned
        used = [item for item in used_names(tree, book) if item in moves]
        found.update(used)
        if not used:
            add_fault(
                reading, "terms", name,
                f"この式は、学ぶもの ({'、'.join(moves)}) を使っていないので、"
                "学習で小さくできません。"
            )
    if not trees:
        return
    for name in learned:
        if name not in found and not reading.faults:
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

        # 形を見るまで決まらないデータは, 学習のコードが埋める. 途中の量は,
        # データから計算したものでも埋められない
        opened = {key: port for key, port in network["inputs"].items()
                  if "shape" not in port and data.get(
                      port.get("source"), [0]) is not None}
        copied = {key: port["like"] for key, port in network["outputs"].items()
                  if shapes.item(port) is None and port["like"] not in data}
        if opened or copied or not network["inputs"]:
            add_fault(reading, "names", name,
                      *unsized_message(reading, name, opened, copied))


def unsized_message(
    reading: Reading, name: str, opened: Mapping[str, Mapping],
    copied: Mapping[str, str]
) -> tuple[str, str]:
    """
    受け取るものと出すものの大きさが決まらないときの, 文と例を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        モデルの名前
    opened: Mapping[str, Mapping]
        受け取るもののうち, 大きさの決まらないもの
    copied: Mapping[str, str]
        出すもののうち, 同じ形にする相手の大きさが決まらないものから, 相手の
        名前

    Returns
    ----------
    message: str
        直す所の文
    example: str
        直した行の例
    """
    inputs = reading.networks[name]["inputs"]
    source = next((port["source"] for port in opened.values()
                   if "source" in port), next(iter(copied.values()), None))
    message = (
        (f"{source} " if source else f"モデル {name} に渡す値")
        + "の大きさを、式から決められませんでした。"
        + ("渡す値の列の数を書いてください。" if opened or not inputs else "")
        + ("出すものの大きさは、「と同じ」でなく数で書いてください。" if copied
           else "") + "画像なら 3 x 64 x 64 のように書きます。"
    )
    filled = {
        key: {"shape": [16], **port} if key in opened else port
        for key, port in inputs.items()
    } or {"in1": {"shape": [16]}}
    example = model_example(reading, name, filled)
    for leader in copied.values():
        example = re.sub(
            rf"(?:は\s*)?(?<!\w){leader}\s*と同じ(?:形|大きさ)?", "16", example
        )

    return message, example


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
