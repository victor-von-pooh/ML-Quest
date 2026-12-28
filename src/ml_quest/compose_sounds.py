# 役割「式で組み立てる」の, 学習の後に使う値の行のうち, 音として聞くもの. ML-Found
# は, サンプリング周波数の分かる音のデータと同じ長さの値を, 波形のほかに WAV でも残
# す. ここでは, 横に並べて聞く音を決め, 周波数を調べる学習のコードを書く
import ast
from typing import Mapping, Optional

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


class Opener(ast.NodeTransformer):
    # 途中の量の名前を, その式に替える部分
    def __init__(self, reading: Reading):
        super(Opener, self).__init__()

        # 読んだ行を保存
        self.reading = reading

    def visit_Name(self, node: ast.Name) -> ast.expr:
        """
        名前が途中の量なら, 式に替えて返す関数

        Parameters
        ----------
        node: ast.Name
            名前の構文木

        Returns
        ----------
        opened: ast.expr
            替えた構文木
        """
        text = self.reading.values.get(node.id)
        opened = node if text is None else self.opened(text)

        return opened

    def opened(self, text: str) -> ast.expr:
        """
        式を読み, 途中の量の名前を全て式に替えて返す関数

        Parameters
        ----------
        text: str
            式

        Returns
        ----------
        tree: ast.expr
            構文木
        """
        tree = self.visit(parse_formula(text, self.reading.models, True))

        return tree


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
        名前 (比べていなければ空)
    """
    opener = Opener(reading)
    wanted, names = ast.unparse(opener.opened(formula)), set()
    for item in (*reading.terms.values(), *reading.measures.values()):
        for node in ast.walk(opener.opened(item["formula"])):
            if isinstance(node, ast.Call) and node.func.id in COMPARED:
                first, second = node.args[:2]
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
                first, second = node.left, node.right
            else:
                continue
            for side, other in ((first, second), (second, first)):
                if any(ast.unparse(part) == wanted for part in ast.walk(side)
                       if isinstance(part, ast.expr)):
                    names |= {*formula_names(other)}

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
