# 役割「式で組み立てる」の「式で使うもの」に書き写した, Python の def の関数を, 値を受
# け取る形で書いた決まりとして読む部分. 中の行は「名前 = 式」と「return 式」だけを読む
import ast
from dataclasses import dataclass, field
import re
from typing import Optional

from ml_quest.compose_lines import Fault, numbered_lines, split_outside
from ml_quest.compose_numbers import NAME
from ml_quest.compose_repair import closing
from ml_quest.formula_syntax import clean_text

# def f(u, v=1) -> 型: の, 受け取る値の前と後. 後には, 同じ行に続けて書いた文がある
DEF_START = re.compile(rf"def\s+({NAME})\s*\(")
DEF_END = re.compile(r"\s*(?:->[^:]+)?:\s*(.*)$")

# 受け取る値の, 名前, 型, 渡さないときの値. 例: u: float = 1
TAKEN_VALUE = re.compile(rf"({NAME})\s*(?::\s*[^=]+?)?\s*(?:=\s*(\S.*))?$")

# 中の行. 例: a = 2 * u, a, b = b, a, a += 1, return a
MADE_LINE = re.compile(
    rf"\(?({NAME}(?:\s*,\s*{NAME})*)\s*,?\)?\s*(?::\s*[\w.\[\], ]+?)?"
    r"\s*=(?!=)\s*(\S.*)$"
)
CHANGED_LINE = re.compile(rf"({NAME})\s*(\*\*|[-+*/@])=\s*(\S.*)$")
RETURN_LINE = re.compile(r"return\b\s*(.*)$")
NOTED = ('"""', "'''")

# 名前を続けて付ける行. 例: a = b = 2 * u
AGAIN_LINE = re.compile(rf"({NAME})\s*=(?!=)\s*({NAME}\s*=(?!=)\s*\S.*)$")

# 中の行に書けるものを伝える文
INSIDE = ("def の中で読めるのは、「名前 = 式」の行と、終わりの「return 式」だけで"
          "す。")
INSTEAD = (
    (re.compile(r"(?:if|elif|else)\b"), "条件で値を変えるなら where(条件, 成り立"
     "つ値, 成り立たない値) と書きます。"),
    (re.compile(r"(?:for|while)\b"), "同じ計算を繰り返すなら、def の外に「r: 40"
     " 回, 始め 0, 次 r + 1」のように書きます。"),
    (re.compile(r"with\b.*no_grad"), "勾配を流さない値は、stop(式) と書きます。"),
    (re.compile(r"(?:assert\b|print\s*\()"), "計算に使わない行は、消してくださ"
     "い。")
)


@dataclass
class Made:
    # 中で付けた名前の並びと, それぞれの式
    names: list[str]
    texts: list[str]


@dataclass
class Rule:
    # 値を受け取る形で書いた 1 つの決まり. taken は, 受け取る値の名前から, 渡さな
    # いときの値 (無ければ空). made は, def の中で順に名前を付けた式. rest は, def
    # の後に続く行の番号
    name: str
    line: int
    taken: dict[str, str]
    body: str = ""
    made: list[Made] = field(default_factory=list)
    rest: list[int] = field(default_factory=list)

    def texts(self) -> list[str]:
        """
        決まりの中の全ての式を, 計算する順に返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        texts: list[str]
            名前を付けた式と, 終わりの式
        """
        texts = [text for made in self.made for text in made.texts]

        return [*texts, self.body]

    def inner(self) -> set[str]:
        """
        決まりの中だけで使う名前を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        names: set[str]
            受け取る値の名前と, def の中で付けた名前
        """
        names = {name for made in self.made for name in made.names}

        return names | {*self.taken}


def written_rules(text: Optional[str]) -> tuple[list[Rule], list[Fault]]:
    """
    def で書いた関数を集める関数

    Parameters
    ----------
    text: Optional[str]
        「式で使うもの」の答えの文

    Returns
    ----------
    rules: list[Rule]
        読んだ関数 (読めない行のあるものも含む)
    faults: list[Fault]
        読めない行 (1 つの関数で 1 つまで)
    """
    rows = str(text or "").splitlines()
    rules: list[Rule] = []
    faults: dict[int, Fault] = {}
    inside, noted = False, ""
    for number, shown, plain in numbered_lines(text):
        # return までを def の中の行とみなす. 字下げは, 手で書いた設定のファイルでは
        # 無いことがある
        inside = inside and not rules[-1].body
        found = None if inside else DEF_START.match(plain)
        if not inside and found is None:
            continue
        if found:
            name = found.group(1)
            last = closing(plain, found.end() - 1) or len(plain)
            ended = DEF_END.match(plain, last + 1)
            values = [TAKEN_VALUE.match(piece) for piece in
                      split_outside(plain[found.end():last], ",") if piece]
            rules.append(Rule(name, number, {
                value.group(1): value.group(2) or ""
                for value in values if value
            }))
            inside, noted = True, ""
            message = (
                f"def {name}(u, v=1): のように、受け取る値と「:」までを 1 行に書"
                "いてください。" if ended is None else
                f"{name} の受け取る値を読めません。{name}(u, v=1) のように、名前"
                "と、渡さないときの値だけを書いてください。" if None in values
                else ""
            )
            plain = ended.group(1) if ended else plain
        else:
            rules[-1].rest.append(number)
            message = ""
        if rules[-1].line in faults or not plain:
            continue

        # """ で囲んだ説明の行は読まない
        if noted or plain.startswith(NOTED):
            mark = noted or plain[:3]
            noted = "" if mark in plain[0 if noted else 3:] else mark
            continue
        message = message or added_message(rules[-1], plain)
        if message:
            faults[rules[-1].line] = Fault("names", number, shown, message)
    for rule in rules:
        if not rule.body and rule.line not in faults:
            faults[rule.line] = Fault(
                "names", rule.line, " ".join(rows[rule.line - 1].split()),
                f"{rule.name} の終わりに「return 式」がありません。呼んだ所の値に"
                "する式を書いてください。"
            )

    return rules, list(faults.values())


def kept_indents(text: str) -> list[str]:
    """
    答えの文を整えるときに, 行の頭に残す空白を返す関数

    def の中の行だけは, 書き写したままの字下げで画面に出す

    Parameters
    ----------
    text: str
        「式で使うもの」の答えの文

    Returns
    ----------
    indents: list[str]
        行ごとの空白 (def の外の行では空)
    """
    indents, inside, base = [], False, 0
    for line in text.expandtabs(4).splitlines():
        bare = line.lstrip()
        lead = len(line) - len(bare)
        started = bool(DEF_START.match(bare))
        indents.append(" " * max(lead - base, 0) if inside and bare and (
            not started
        ) else "")
        base = lead if started else base
        inside = bare.split("#")[0].rstrip().endswith(":") if started else (
            inside and not RETURN_LINE.match(bare)
        )

    return indents


def added_message(rule: Rule, plain: str) -> str:
    """
    def の中の 1 行を関数に足し, 読めなければ理由を返す関数

    Parameters
    ----------
    rule: Rule
        読んでいる関数
    plain: str
        字の形をそろえた行

    Returns
    ----------
    message: str
        直す所の文 (読めれば空)
    """
    ended, made = RETURN_LINE.match(plain), MADE_LINE.match(plain)
    changed, again = CHANGED_LINE.match(plain), AGAIN_LINE.match(plain)
    if ended:
        rule.body = ended.group(1).strip()
        return "" if rule.body else "return の後に、値にする式を書いてください。"
    if changed:
        name, sign, body = changed.groups()
        rule.made.append(Made([name], [f"{name} {sign} ({body})"]))
        return ""
    if again:
        name, rest = again.groups()
        message = added_message(rule, rest)
        rule.made.append(Made([name], [re.match(NAME, rest).group()]))
        return message
    if made is None:
        return f"「{plain}」は読めません。{INSIDE}" + next(
            (text for start, text in INSTEAD if start.match(plain)), ""
        )
    names = [name.strip() for name in made.group(1).split(",")]
    body = made.group(2).strip()
    if len(names) == 1:
        rule.made.append(Made(names, [body]))
        return ""
    parted = parted_values(names, body)
    if parted is None:
        return (f"「{plain}」は読めません。名前を {len(names)} つ並べて受け取れるの"
                "は、「a, b = u, 2 * u」のように、名前と同じ数の式を並べた行だけです。")
    rule.made.append(parted)

    return ""


def parted_values(names: list[str], body: str) -> Optional[Made]:
    """
    2 つ以上の名前で受け取る式を, 1 つずつの式に分ける関数

    Parameters
    ----------
    names: list[str]
        受け取る名前
    body: str
        値の組の式. 例: b, a や u.shape

    Returns
    ----------
    made: Optional[Made]
        付ける名前と式 (値の組でなければ None)
    """
    source = clean_text(body)
    try:
        tree = ast.parse(source, mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    if isinstance(tree, ast.Tuple):
        texts = [ast.get_source_segment(source, item) or ""
                 for item in tree.elts]
        return Made(names, texts) if len(texts) == len(names) else None
    if isinstance(tree, ast.Attribute) and tree.attr == "shape":
        return Made(names, [f"{source}[{place}]"
                            for place in range(len(names))])

    return None
