# 役割「式で組み立てる」の「式で使うもの」の, 流量(k) = 上限 * k * (1 - k) のように
# 値を受け取る形で書いた決まりを, 呼んだ所の式に展開する部分. 1 つの決まりを, 渡す
# 値を替えて何度も使う課題 (B スプライン, 車の流れ, ぼかし) を, 書き写さずに書ける
from dataclasses import dataclass, field
import itertools
import re
from typing import Collection, Iterator, Mapping, NamedTuple, Optional

from ml_quest.compose_chosen import wrapped
from ml_quest.compose_lines import (
    FIELDS, Fault, Reading, numbered_lines, split_outside
)
from ml_quest.compose_numbers import NAME
from ml_quest.compose_repair import closing
from ml_quest.formula_syntax import DRAWS, MAX_LENGTH

# 受け取る値の並び. a=2 のように, 渡さないときの値も書ける
TAKEN = rf"\s*{NAME}\s*(?:=[^=,()]+)?(?:,\s*{NAME}\s*(?:=[^=,()]+)?)*,?\s*"

# 流量(k) = 式 と, 流量 = lambda k: 式
MADE_LINES = (
    re.compile(rf"({NAME})\s*\(({TAKEN})\)\s*=(?!=)\s*(\S.*)$"),
    re.compile(rf"({NAME})\s*=\s*lambda\s+({TAKEN}):\s*(\S.*)$")
)

# 引数の名前を付けて渡した値と, 式の中の, 引用符で囲んだ文, 名前, 数, 1 つの記号
NAMED = re.compile(rf"({NAME})\s*=(?!=)\s*(\S.*)$")
TOKEN = re.compile(rf"'[^']*'|\"[^\"]*\"|{NAME}|\d[\w.]*|.", re.DOTALL)

# 計算するたびに値の変わる関数. 展開するのは, torch.randn_like(x) などを noise(x) に
# 直す前なので, PyTorch と NumPy の名前も見る
DRAWN = {
    *DRAWS, "rand", "randn", "rand_like", "randn_like", "randint_like",
    "randperm", "normal_", "uniform_", "bernoulli", "multinomial", "dropout",
    "sample", "rsample", "choice", "permutation"
}

Texts = Mapping[str, Optional[str]]


class Token(NamedTuple):
    # 式の中の, 名前か記号と, 始まる場所. x.sum() の sum と sum(x, dim=0) の dim の
    # ような, 値を表さない名前なら named は False
    place: int
    word: str
    named: bool


@dataclass
class Rule:
    # 値を受け取る形で書いた 1 行. taken は, 受け取る値の名前から, 渡さないときの
    # 値 (無ければ空)
    name: str
    line: int
    taken: dict[str, str]
    body: str


@dataclass
class Opened:
    # 展開した文と, 呼び方の合わない所. added は, 式の後に足した行の番号から, 呼ん
    # だ行の欄の名前と番号
    texts: dict[str, Optional[str]]
    faults: list[Fault] = field(default_factory=list)
    added: dict[int, tuple[str, int]] = field(default_factory=dict)


class CallError(ValueError):
    # 呼び方が, 決まりの行と合わないことを表す例外
    pass


def opened_texts(
    texts: Texts, reading: Reading, data: Collection[str]
) -> Opened:
    """
    値を受け取る形で書いた決まりを, 呼んだ所の式に展開する関数

    Parameters
    ----------
    texts: Texts
        欄の名前から, 答えの文
    reading: Reading
        展開する前の文を読んだもの (ほかの名前を知るために使う)
    data: Collection[str]
        入れたデータの名前

    Returns
    ----------
    opened: Opened
        展開した文. 決まりの行は空にし, 名前だけを書いた式があれば, 括弧を外した
        行にする (決まりの行が無ければ, 受け取った文のまま)
    """
    rules, faults = made_rules(texts, reading, data)
    if faults or not rules:
        return Opened(dict(texts), faults)
    opener = Opener(texts, rules, reading, {*data, *reading.defined})
    opened = opener.opened()

    return opened


def made_rules(
    texts: Texts, reading: Reading, data: Collection[str]
) -> tuple[dict[str, Rule], list[Fault]]:
    """
    値を受け取る形で書いた行を集める関数

    Parameters
    ----------
    texts: Texts
        欄の名前から, 答えの文
    reading: Reading
        展開する前の文を読んだもの
    data: Collection[str]
        入れたデータの名前

    Returns
    ----------
    rules: dict[str, Rule]
        決まりの名前から, 読んだ行
    faults: list[Fault]
        同じ名前が 2 つある所と, 決まりの中で同じ決まりを呼ぶ所
    """
    rules, faults = {}, []
    for number, shown, plain in numbered_lines(texts.get("names")):
        made = next(filter(None, (way.match(plain) for way in MADE_LINES)),
                    None)
        if made is None:
            continue
        name, taken, body = made.groups()
        pieces = [piece.partition("=") for piece in taken.split(",")
                  if piece.strip()]
        before = rules[name].line if name in rules else (
            reading.lines.get(("names", name), (number,))[0]
        )
        if name in data:
            faults.append(Fault(
                "names", number, shown, f"{name} は、入れたデータの名前です。別"
                "の名前にしてください。"
            ))
        elif before != number:
            faults.append(Fault(
                "names", number, shown, f"{name} は {before} 行目でも書いていま"
                "す。どちらかの名前を替えてください。"
            ))
        elif any(token.named and token.word == name for token in tokens(body)):
            faults.append(Fault(
                "names", number, shown, f"{name} の式の中で {name} を呼ぶと、計"
                "算が終わりません。前の値から次の値を決めるなら、「r: 40 回, 始め"
                " 0, 次 r + 1」のように書きます。"
            ))
        else:
            rules[name] = Rule(name, number, {
                word.strip(): given.strip() for word, _, given in pieces
            }, body)

    return rules, faults


def tokens(text: str) -> Iterator[Token]:
    """
    式を, 名前と記号に分ける関数

    Parameters
    ----------
    text: str
        式

    Yields
    ----------
    token: Token
        名前か記号 (つなぐと, 元の式に戻る)
    """
    depth = 0
    for found in TOKEN.finditer(text):
        word = found.group()
        depth += (word in "([") - (word in ")]")
        after = text[found.end():]
        yield Token(found.start(), word, bool(re.match(NAME, word)) and not (
            text[:found.start()].rstrip().endswith(".")
            or depth and re.match(r"\s*=(?!=)", after)
        ))


def replaced(text: str, given: Mapping[str, str]) -> str:
    """
    式の中の名前を, 渡した値の式に替える関数

    Parameters
    ----------
    text: str
        式
    given: Mapping[str, str]
        名前から, 渡した値の式

    Returns
    ----------
    changed: str
        替えた式
    """
    changed = "".join(
        placed(text, token.place, token.place + len(token.word),
               given[token.word])
        if token.named and token.word in given else token.word
        for token in tokens(text)
    )

    return changed


def placed(text: str, start: int, end: int, value: str) -> str:
    """
    式の一部に入れる値を, 要るときだけ括弧で囲んで返す関数

    Parameters
    ----------
    text: str
        式
    start: int
        替える部分の始まり
    end: int
        替える部分の終わり
    value: str
        入れる値の式

    Returns
    ----------
    shown: str
        式 (式の全体か, 関数に渡す値の全体になるなら, 囲まない. 読めない式は囲む)
    """
    before, after = text[:start].rstrip()[-1:], text[end:].lstrip()[:1]
    if before in ("", "(", ",") and after in ("", ")", ","):
        return value
    try:
        shown = wrapped(value)
    except SyntaxError:
        shown = f"({value})"

    # 直す所の文に, 書いたままのべき乗の記号で出す
    shown = shown if "**" in value else shown.replace("**", "^")

    return shown


class Opener:
    def __init__(
        self, texts: Texts, rules: Mapping[str, Rule], reading: Reading,
        known: Collection[str]
    ) -> None:
        """
        決まりを呼んだ所を展開する部分

        Parameters
        ----------
        texts: Texts
            欄の名前から, 答えの文
        rules: Mapping[str, Rule]
            決まりの名前から, 読んだ行
        reading: Reading
            展開する前の文を読んだもの
        known: Collection[str]
            決まりのほかに, 式で使える名前

        Returns
        ----------
        None
        """
        self.texts, self.rules, self.reading = texts, rules, reading
        self.known = known

        # 繰り返しの行の番号から, 回ごとに計算する次の値の式. 始めの値は, 1 度だけ
        # 計算する
        self.nexts = {
            reading.lines[("names", name)][0]: state["next"]
            for name, state in reading.states.items()
            if ("names", name) in reading.lines
        }

        # 式の後に足す行と, 呼んだ行. 足す行は, 名前から式
        self.extra: dict[str, str] = {}
        self.spots: list[tuple[str, int]] = []
        self.spot, self.looped = ("names", 0), False

    def opened(self) -> Opened:
        """
        全ての欄の文を展開する関数

        Parameters
        ----------
        None

        Returns
        ----------
        opened: Opened
            展開した文と, 呼び方の合わない所
        """
        faults, changed = [], {place: {} for place in self.texts}
        lines = {rule.line: rule for rule in self.rules.values()}
        for place in (name for name in FIELDS if name in self.texts):
            for number, shown, plain in numbered_lines(self.texts[place]):
                rule = lines.get(number) if place == "names" else None
                self.spot, self.looped = (place, number), False
                try:
                    line = self.kept_line(rule) if rule else (
                        self.opened_line(place, plain)
                    )
                except CallError as error:
                    faults.append(Fault(place, number, shown, str(error)))
                else:
                    if line != plain:
                        changed[place][number] = line
        texts = {place: None if text is None else "\n".join([
            changed[place].get(number, line)
            for number, line in enumerate(text.splitlines(), 1)
        ]) for place, text in self.texts.items()}

        # 2 か所で使う値の行は, 番号がずれないように, 後ろに足す
        count = len(str(self.texts.get("names") or "").splitlines())
        texts["names"] = "\n".join([str(texts.get("names") or ""), *(
            f"{name} = {text}" for name, text in self.extra.items()
        )])
        opened = Opened(texts, faults,
                        dict(enumerate(self.spots, count + 1)))

        return opened

    def kept_line(self, rule: Rule) -> str:
        """
        決まりの行を, 展開した後に残す形にする関数

        Parameters
        ----------
        rule: Rule
            決まりの行

        Returns
        ----------
        line: str
            名前だけを書いた式があれば, 括弧を外した行 (無ければ空)

        Raises
        ----------
        CallError
            名前だけを書いた式があり, 受け取る値が分からない場合
        """
        if not self.is_bare(rule.name):
            return ""
        used = {token.word for token in tokens(rule.body) if token.named}
        unknown = [name for name in rule.taken
                   if name in used and name not in self.known]
        if unknown:
            raise CallError(
                f"{rule.name} は、{'、'.join(rule.taken)} を渡して使う式です。"
                f"{rule.name} とだけ書いた所を、{rule.name}(渡す値) のように書いて"
                "ください。"
            )
        line = f"{rule.name} = {self.spelled(rule.body, (rule.name,))}"

        return line

    def is_bare(self, name: str) -> bool:
        """
        決まりの名前だけを, 値を渡さずに書いた式があるかを返す関数

        Parameters
        ----------
        name: str
            決まりの名前

        Returns
        ----------
        bare: bool
            あれば True
        """
        rules = {rule.line: rule for rule in self.rules.values()}
        bodies = [
            rules[number].body if place == "names" and number in rules else
            plain[self.head_end(place, plain):]
            for place, text in self.texts.items()
            for number, _, plain in numbered_lines(text)
        ]
        bare = any(
            token.named and token.word == name
            and text[token.place + len(name):].lstrip()[:1] != "("
            for text in bodies for token in tokens(text)
        )

        return bare

    def head_end(self, place: str, plain: str) -> int:
        """
        行の, 付けた名前が終わる場所を返す関数

        Parameters
        ----------
        place: str
            欄の名前
        plain: str
            字の形をそろえた行

        Returns
        ----------
        end: int
            式の始まる場所 (名前の無い行なら 0)
        """
        letters, depth = ":=" if place == "names" else ":", 0
        for index, letter in enumerate(plain):
            depth += (letter in "([") - (letter in ")]")
            if letter in letters and depth <= 0:
                return index + 1

        return 0

    def opened_line(self, place: str, plain: str) -> str:
        """
        1 行の式の中の, 決まりを呼んだ所を展開する関数

        Parameters
        ----------
        place: str
            欄の名前
        plain: str
            字の形をそろえた行

        Returns
        ----------
        line: str
            展開した行 (呼んだ所が無ければ, 受け取った行)
        """
        end = self.head_end(place, plain)
        followed = self.nexts.get(self.spot[1], "") if place == "names" else ""
        spot = plain.rfind(followed) if followed else len(plain)

        # 次の値の式より前は, 名前と始めの値. 見つからなければ, 行の全体を回ごとに計
        # 算するものとみなす
        turn = max(spot, end)
        line = plain[:end] + self.spelled(plain[end:turn])
        self.looped = bool(followed)
        line += self.spelled(plain[turn:])

        return line

    def spelled(self, text: str, within: tuple[str, ...] = ()) -> str:
        """
        式の中の, 決まりを呼んだ所を展開する関数

        Parameters
        ----------
        text: str
            式
        within: tuple[str, ...] = ()
            今展開している決まりの名前

        Returns
        ----------
        spelled: str
            展開した式

        Raises
        ----------
        CallError
            渡す値が合わない場合と, 展開が終わらない場合
        """
        pieces, end = [], 0
        for start, word, named in tokens(text):
            opening = re.compile(r"\s*\(").match(text, start + len(word))
            if start < end or not named or word not in self.rules or (
                opening is None
            ):
                continue
            place = opening.end() - 1
            last = closing(text, place)
            if last is None:
                continue
            if word in within:
                raise CallError(f"{word} の計算の中で、また {word} を呼ぶことに"
                                "なるので、計算が終わりません。")
            given = self.bound(self.rules[word], text[start:last + 1], [
                self.spelled(piece, within)
                for piece in split_outside(text[place + 1:last], ",")
                if piece
            ])
            body = self.spelled(replaced(self.rules[word].body, given),
                                (*within, word))
            pieces += [text[end:start], placed(text, start, last + 1, body)]
            end = last + 1
        spelled = "".join([*pieces, text[end:]])
        if len(spelled) > MAX_LENGTH >= len(text):
            raise CallError(
                f"呼んだ式を全て書き出すと、{MAX_LENGTH:,} 字を超えます。途中の値"
                "に名前を付けて、行を分けてください。"
            )

        return spelled

    def bound(
        self, rule: Rule, call: str, given: list[str]
    ) -> dict[str, str]:
        """
        渡した値を, 受け取る名前と組にする関数

        Parameters
        ----------
        rule: Rule
            呼んだ決まり
        call: str
            呼んだ所. 例: 流量(k0)
        given: list[str]
            渡した値の式

        Returns
        ----------
        bound: dict[str, str]
            受け取る名前から, 式に入れる値の式

        Raises
        ----------
        CallError
            渡した値の数か名前が, 受け取る値と合わない場合
        """
        plain = [text for text in given if not NAMED.match(text)]
        named = dict(NAMED.match(text).groups() for text in given
                     if NAMED.match(text))
        taken = list(rule.taken)
        bound = {**dict(zip(taken, plain)), **named}
        late = {*named} & {*taken[:len(plain)]} or {*named} - {*taken}
        whole = {name: bound.get(name) or value
                 for name, value in rule.taken.items()}
        if late or len(plain) > len(taken) or "" in whole.values():
            raise CallError(
                f"{rule.name} は、{rule.line} 行目で、{'、'.join(taken)} の "
                f"{len(taken)} つの値を受け取る式にしています。「{call}」の渡し方"
                "が合いません。"
            )
        bound = {name: self.shared(rule, name, value)
                 for name, value in whole.items()}

        return bound

    def shared(self, rule: Rule, name: str, value: str) -> str:
        """
        2 か所で使う乱数とモデルの値を, 1 度だけ計算する行にする関数

        Parameters
        ----------
        rule: Rule
            呼んだ決まり
        name: str
            受け取る値の名前
        value: str
            渡した値の式

        Returns
        ----------
        text: str
            決まりの式に入れる値 (そのまま入れてよければ, 渡した値の式)

        Raises
        ----------
        CallError
            繰り返しの行で, 乱数を 2 か所で使う場合
        """
        words = [token.word for token in tokens(value) if token.named]
        drawn = any(
            token.word in DRAWN
            and value[token.place + len(token.word):].lstrip()[:1] == "("
            for token in tokens(value)
        )
        places = [token for token in tokens(rule.body)
                  if token.named and token.word == name]
        if len(places) < 2 or not drawn and not any(
            word in self.reading.models for word in words
        ):
            return value
        if drawn and self.looped:
            raise CallError(
                f"{rule.name} の式は {name} を {len(places)} か所で使うので、繰り"
                f"返しの中で「{value}」を渡すと、別々の乱数になります。{name} を 1"
                " か所だけで使う式にしてください。"
            )
        same = next((made for made, text in self.extra.items()
                     if text == value and not drawn), None)
        if same is None:
            taken = {*self.known, *self.extra, *self.rules}
            same = next(made for made in names_after(f"{rule.name}_{name}")
                        if made not in taken)
            self.extra[same] = value
            self.spots.append(self.spot)

        return same


def names_after(name: str) -> Iterator[str]:
    """
    まだ使っていない名前を選ぶための, 名前の候補を返す関数

    Parameters
    ----------
    name: str
        初めの候補

    Yields
    ----------
    made: str
        名前か, 後ろに数を付けた名前
    """
    yield name
    for number in itertools.count(2):
        yield f"{name}{number}"
