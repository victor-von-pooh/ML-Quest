# 役割「式で組み立てる」の, 学習の後に使う値の行のうち, 音として聞くもの. ML-Found
# は, サンプリング周波数の分かる音のデータと同じ長さの値を, 波形のほかに WAV でも残
# す. ここでは, 横に並べて聞く音を決め, 周波数を調べる学習のコードを書く
import ast
from typing import Container, Mapping, Optional

from ml_quest.compose_check import used_names
from ml_quest.compose_lines import Reading, form_of
from ml_quest.compose_names import size_text
from ml_quest.compose_shapes import OUTSIDE, Shapes
from ml_quest.formula_syntax import formula_names, parse_formula

# データの種類の名前. 1 件の中身が音のデータでは, 式で使う名前も同じ
AUDIO = "audio"

# 値とデータを比べる関数
COMPARED = ("mse", "mae", "huber")

# 音とみなすサンプル数の下限と, チャンネルの数の上限 (ML-Found の決まりの写し. 同じ
# ことをテストで確かめる)
LEAST_SAMPLES, MOST_CHANNELS = 16, 8


class Contents:
    # 途中の量の名前ごとに, 中身を表す番号を 1 度だけ求めて覚える部分. 名前で書い
    # ても式で書いても, 計算するものが同じなら番号も同じになる. 名前を式に替えた木
    # は, 前の値を 2 回使う行が続くと 1 行ごとに 2 倍になるので作らない
    def __init__(self, reading: Reading):
        super(Contents, self).__init__()

        # 構文木の部分ごとの番号と, 番号を付けた中身
        self.numbers: dict[ast.AST, int] = {}
        self.known: dict[tuple, int] = {}

        # 途中の量の式と, 名前ごとの番号 (行は, 使う行より先に書いてある)
        self.rows = {
            name: parse_formula(text, reading.models, True)
            for name, text in reading.values.items()
        }
        self.names: dict[str, int] = {}
        for name, tree in self.rows.items():
            self.names[name] = self.number(tree)

    def number(self, node: ast.AST) -> int:
        """
        構文木の中身を表す番号を返す関数

        Parameters
        ----------
        node: ast.AST
            構文木か, その部分

        Returns
        ----------
        number: int
            番号 (途中の量の名前は, その式の番号)
        """
        if isinstance(node, ast.Name) and node.id in self.names:
            return self.names[node.id]
        if node not in self.numbers:
            parts: list = [type(node).__name__]
            for field, value in ast.iter_fields(node):
                if field != "ctx":
                    items = value if isinstance(value, list) else [value]
                    parts.append((field, *(
                        self.number(item) if isinstance(item, ast.AST)
                        else repr(item) for item in items
                    )))
            self.numbers[node] = self.known.setdefault(
                tuple(parts), len(self.known)
            )

        return self.numbers[node]

    def holders(self, wanted: int) -> set[str]:
        """
        ある中身を式の中に持つ, 途中の量の名前を集める関数

        Parameters
        ----------
        wanted: int
            探す中身の番号

        Returns
        ----------
        names: set[str]
            名前
        """
        names: set[str] = set()
        for name, tree in self.rows.items():
            if self.holds(tree, wanted, names):
                names.add(name)

        return names

    def holds(
        self, tree: ast.AST, wanted: int, names: Container[str]
    ) -> bool:
        """
        式の中に, ある中身があるかを返す関数

        Parameters
        ----------
        tree: ast.AST
            式の構文木
        wanted: int
            探す中身の番号
        names: Container[str]
            その中身を持つと分かっている, 途中の量の名前

        Returns
        ----------
        held: bool
            式そのものか, その一部が同じ中身なら True
        """
        held = any(
            isinstance(part, ast.expr) and self.number(part) == wanted
            or isinstance(part, ast.Name) and part.id in names
            for part in ast.walk(tree)
        )

        return held

    def reached(self, tree: ast.AST) -> set[str]:
        """
        式に出てくる名前を, 途中の量の式の中までたどって集める関数

        Parameters
        ----------
        tree: ast.AST
            式の構文木

        Returns
        ----------
        names: set[str]
            名前 (途中の量の名前も含む)
        """
        names: set[str] = set()
        trees = [tree]
        while trees:
            fresh = {*formula_names(trees.pop())} - names
            names |= fresh
            trees += [self.rows[name] for name in fresh if name in self.rows]

        return names


def sound_names(traits: Mapping[str, Mapping]) -> list[str]:
    """
    音のファイルから読んだデータの名前を集める関数

    Parameters
    ----------
    traits: Mapping[str, Mapping]
        データの名前から, データを入れたときの形の記録

    Returns
    ----------
    names: list[str]
        式で使う名前
    """
    names = [name for name, trait in traits.items()
             if AUDIO in (name, trait.get("kind"))]

    return names


def add_beside(
    reading: Reading, data: Mapping[str, Optional[list]],
    traits: Mapping[str, Mapping], item: dict
) -> None:
    """
    音になる値の横に, もとの音と, 近づけた相手の音を並べる関数

    聞き比べる相手が無いと, 音の良し悪しが分からない. 並べる値を書いた行と, 音に
    ならない値は, 書いたままにする

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)
    traits: Mapping[str, Mapping]
        データの名前から, データを入れたときの形の記録
    item: dict
        使う値 (ML-Found の uses の 1 つ. beside を足す)

    Returns
    ----------
    None
    """
    sounds = sound_names(traits)
    if "beside" in item or form_of(item) or not sounds:
        return
    tree = parse_formula(item["formula"], reading.models, True)
    shapes = Shapes(reading, data, OUTSIDE)
    lengths = {data[name][-1] for name in sounds if data.get(name)}
    size = shapes.tree(tree)
    if "sound" not in item and not (size and size[-1] in lengths):
        return
    used = used_names(tree, shapes.book)
    near = compared(reading, item["formula"])
    beside = [name for names in (used, near - used) for name in sounds
              if name in names]
    if beside and item["formula"].strip() not in beside:
        item["beside"] = beside


def compared(reading: Reading, formula: str) -> set[str]:
    """
    値か, その一部を近づけた相手の式に出てくる名前を集める関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    formula: str
        使う値の式

    Returns
    ----------
    names: set[str]
        名前 (途中の量の名前も含む. 比べていなければ空)
    """
    contents = Contents(reading)
    wanted = contents.number(parse_formula(formula, reading.models, True))
    holders, names = contents.holders(wanted), set()
    trees = [parse_formula(item["formula"], reading.models, True)
             for item in (*reading.terms.values(),
                          *reading.measures.values())]
    rows = set().union(*map(contents.reached, trees)) & {*contents.rows}
    for tree in (*trees, *(contents.rows[name] for name in rows)):
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and node.func.id in COMPARED:
                first, second = node.args[:2]
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
                first, second = node.left, node.right
            else:
                continue
            for side, other in ((first, second), (second, first)):
                if contents.holds(side, wanted, holders):
                    names |= contents.reached(other)

    return names


def sound_message(
    reading: Reading, data: Mapping[str, Optional[list]], item: dict
) -> str:
    """
    音にすると書いた値が, 音の形でないことを伝える文を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)
    item: dict
        データの件ごとに決まる使う値

    Returns
    ----------
    message: str
        文 (音にすると書いていないか, 音の形か, 大きさが分からなければ空)
    """
    size = Shapes(reading, data, OUTSIDE).tree(
        parse_formula(item["formula"], reading.models, True)
    )
    if "sound" not in item or not size or not all(
        isinstance(count, int) for count in size[1:]
    ):
        return ""
    shape = size[1:]
    if len(shape) in (1, 2) and max(shape) >= LEAST_SAMPLES and (
        len(shape) == 1 or min(shape) <= MOST_CHANNELS
    ):
        return ""
    message = (
        "音にできるのは、1 件が 長さ か チャンネル x 長さ の値だけです (長さは "
        f"{LEAST_SAMPLES} 以上、チャンネルは {MOST_CHANNELS} まで)。この値は、1 "
        f"件が {size_text(shape) if shape else '1 つの数'} です。"
    )

    return message


def sound_text(reading: Reading, sounded: bool) -> str:
    """
    README の学習の後に使う値の行に続ける, 音の聞き方の文を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    sounded: bool
        音のデータを使うか

    Returns
    ----------
    text: str
        文 (音になる値の無い課題では空)
    """
    if not sounded and not any("sound" in item
                               for item in reading.uses.values()):
        return ""
    text = (
        ". 音は, 波の図の横で聞ける. もとの音, 求めた音, 比べる音の順に, 同じ件"
        "を並べる. 1 件の音は全て同じ倍率なので, 大きさの違いも比べられる"
    )

    return text


# 書き出す学習のコードの, 音のデータの周波数を調べる部分
RATES_PART = '''

def sample_rates(cfg: Any, tensors: dict) -> dict:
    """
    音のデータのサンプリング周波数を, データセットから調べる関数

    学習の後に使う値を, 波形のほかに音としても聞けるようにする

    Parameters
    ----------
    cfg: Any
        config (data.dataset と data.names)
    tensors: dict
        分割の名前から, 名前を付けたデータ

    Returns
    ----------
    rates: dict
        式の名前から, 1 秒のサンプル数 (1 つに決まらない音は入れない)
    """
    place = PROJECT_DIR / cfg.data.dataset
    recipe = OmegaConf.load(place / "recipe.yaml")
    steps = {"x": recipe.get("item_steps") or []}
    steps.update({item.name: item.get("item_steps") or []
                  for item in recipe.get("materials") or []
                  if item.kind == "audio"})
    changed = {part: [int(step.rate) for step in items
                      if step.op == "resample"]
               for part, items in steps.items()}

    # 周波数をそろえていなければ, 元のファイルの周波数 (件ごとに違えば決めない)
    rows = load_dataset(place).frames["train"]
    files = [] if "sample_rate" not in rows else (
        list(rows["sample_rate"].dropna().unique())
    )
    found = changed["x"][-1:] or files
    own = float(found[0]) if len(found) == 1 else 0.0

    # 組の相手の周波数は表に無い. 組の 2 つの音は同じ時間なので, 長さの比から決める
    # (長さを変える手順をかけていれば, 同じ長さのときだけ)
    lengths = {part: tensors["train"][name].shape[-1]
               for name, part in cfg.data.names.items() if part in steps}
    rates = {}
    for name, part in cfg.data.names.items():
        if part not in steps:
            continue
        ratio = lengths[part] / lengths.get("x", lengths[part])
        kept = ratio == 1 or not (steps[part] or steps["x"])
        rate = changed[part][-1] if changed[part] else own * ratio * kept
        if rate and rate == int(rate):
            rates[name] = int(rate)

    return rates
'''

# 件が画像で, 音声が組の相手のときの, 同じ働きの部分. 相手の周波数は, データセットの
# 説明の, 組にしたファイルの記録にある
PARTNER_RATES_PART = '''

def sample_rates(cfg: Any) -> dict:
    """
    組にした音声のサンプリング周波数を, データセットから調べる関数

    学習の後に使う値を, 波形のほかに音としても聞けるようにする

    Parameters
    ----------
    cfg: Any
        config (data.dataset と data.names)

    Returns
    ----------
    rates: dict
        式の名前から, 1 秒のサンプル数 (1 つに決まらない音は入れない)
    """
    place = PROJECT_DIR / cfg.data.dataset
    recipe = OmegaConf.load(place / "recipe.yaml")
    source = load_dataset(place).info["source"]
    files = {item["column"]: item for item in source["paired_files"]}
    parts = {item.name: item for item in recipe.materials
             if item.kind == "audio"}
    rates = {}
    for name, part in cfg.data.names.items():
        if part not in parts:
            continue
        changed = [int(step.rate) for step in (
            parts[part].get("item_steps") or []
        ) if step.op == "resample"]

        # 周波数をそろえていなければ, 元のファイルの周波数 (件ごとに違えば決めない)
        file = files[parts[part].column]
        own = 0 if file.get("rates") else int(file.get("rate") or 0)
        rate = changed[-1] if changed else own
        if rate:
            rates[name] = rate

    return rates
'''
