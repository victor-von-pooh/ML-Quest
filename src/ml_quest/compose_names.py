# 入れたデータを, 役割「式で組み立てる」の式で使うときの名前. 問いの説明にも出
# すので, 問題の設定のほかのモジュールを読まない
import keyword
import re
import unicodedata
from typing import Any, Container, Mapping, Optional, Sequence

from ml_quest.formula_book import PROGRESS, STEP
from ml_quest.formula_syntax import CONSTANTS, FUNCTIONS
from ml_quest.given_split import SPLIT_TITLES, quoted_values

# 列の名前には使えない, 式で意味の決まっている名前
FIXED_NAMES = (*FUNCTIONS, *CONSTANTS, STEP, PROGRESS)

# 1 件の中身で学ぶデータの種類から, 式で使う名前
CONTENT_NAMES = {"image": "image", "text": "text", "audio": "audio",
                 "pointcloud": "points", "array": "array", "graph": "graph"}

# 組の件の側にできる種類の, 画面での名前
KIND_WORDS = {"image": "画像", "audio": "音声"}

# 1 件を 1 つのファイルに入れる種類の, 画面での名前 (組にできる種類が先)
FILE_WORDS = {**KIND_WORDS, "array": "配列", "pointcloud": "点群"}

# 件の種類から, ファイルのまま組にできる相手の種類 (.npy の配列は, どちらの相手にも
# なる)
PARTNER_KINDS = {"image": ("image", "audio", "pointcloud"),
                 "audio": ("image", "audio")}

# 正解の配列もあるデータの, 正解の名前
TARGET_NAME = "target"

# 画像や音声と一緒に置いた表の列をまとめた入力データの, データセットの中の名前 (組にした
# ものと重なるときは, compose_role の beside_name が番号を付ける)
BESIDE_NAME = "columns"

# 1 件に 1 つの値の配列が, 全ての件をまとめた配列のフォルダに入っていたときの, 置き
# 場所の記録 (packed の値. .npz なら True)
STACKED_PLACE = "folder"

# 文のモデルに渡す文字の列の入力データの, データセットの中の名前 (重なるときは番号を付け
# る)
TEXT_NAME = "text"

# カメラのあるロボットの実演の記録で, 何本もの列をまとめた名前 (1 歩に何十個もあ
# り, 1 列ずつ並べると式が長くなる)
STATE, ACTION = "state", "action"

# ロボットの実演の記録で, 実演ごとの作業の文の列 (ML-EDA の読み込みが作る)
TASK_COLUMN = "task"

# まとめた列を説明するときに並べる, 列の名前の数
SHOWN_COLUMNS = 6

# グラフのデータの, つながりを表す名前 (グラフの中の頂点の番号, 頂点がどのグラ
# フのものか, 辺の両端, グラフごとの頂点と辺の数). ML-EDA が書き出す配列の名前
# と同じ
SOURCE_END, TARGET_END, OWNER = "src", "dst", "graph"
NODE_COUNT, EDGE_COUNT = "nodes", "edges"
LINK_NAMES = ("node", OWNER, SOURCE_END, TARGET_END, NODE_COUNT, EDGE_COUNT)

# グラフのデータの値が, 何ごとに 1 つかの呼び名
PER_NAMES = {"node": "頂点", "edge": "辺", "graph": "グラフ"}

# 問いの説明に並べる名前の数の上限と, 分けた数を書く列の数の上限
SHOWN_NAMES, SHOWN_MARKS = 20, 3

# 表の文字の列で, 番号を付ける種類の数の上限 (並びを問題の設定に残すので, 商品の
# 番号のように種類の多い列では, 設定の読み書きが遅くなる) と, 種類を番号と組にして
# 画面に並べる数の上限
MAX_NAMES, SHOWN_KINDS = 1000, 6

# 1 回の計算の全ての時刻を 1 つの .npy に並べたデータで, ML-EDA が足す列と, 画面の
# 言葉
FRAME_WORDS = {"file": "1 回の計算の名前 (ファイルの名前)",
               "frame": "1 回の計算の中の時刻の番号 (0 から)"}


def plain_name(text: str) -> str:
    """
    表の列や配列の名前の, 式で使えない文字を _ に替える関数

    Parameters
    ----------
    text: str
        元の名前

    Returns
    ----------
    name: str
        数字で始まらない, 文字と数字と _ だけの名前
    """
    plain = unicodedata.normalize("NFKC", text)
    name = re.sub(r"\W+", "_", plain).strip("_") or "column"
    if name[0].isdigit():
        name = f"x_{name}"

    return name


def usable_name(text: str, taken: Container[str]) -> str:
    """
    表の列や配列の名前を, 式で使える名前に直す関数

    Parameters
    ----------
    text: str
        元の名前
    taken: Container[str]
        ほかのデータが使っている名前

    Returns
    ----------
    name: str
        plain_name の名前. 関数や決まった数やほかのデータと同じ名前には, 後ろ
        に _ を付ける
    """
    name = plain_name(text)
    while name in taken or name in FIXED_NAMES or keyword.iskeyword(name):
        name += "_"

    return name


def free_name(choices: Sequence[str], taken: Container[str]) -> str:
    """
    候補のうち, 使っていない先頭の名前を返す関数

    Parameters
    ----------
    choices: Sequence[str]
        名前の候補
    taken: Container[str]
        使っている名前

    Returns
    ----------
    name: str
        名前 (全て使っていれば, 最後の候補の後ろに _ を付ける)
    """
    name = next((item for item in choices if item not in taken), choices[-1])
    while name in taken:
        name += "_"

    return name


def column_names(columns: Any) -> dict[str, str]:
    """
    表の列を式で使うときの名前を決める関数

    Parameters
    ----------
    columns: Any
        列の名前の並び

    Returns
    ----------
    names: dict[str, str]
        式で使う名前 (usable_name) から, 列の名前
    """
    names: dict[str, str] = {}
    for column in columns if isinstance(columns, list) else []:
        names[usable_name(str(column), names)] = str(column)

    return names


def kind_columns(
    columns: Any, shapes: Mapping[str, Mapping]
) -> dict[str, dict]:
    """
    表の文字の列の記録を, 今の式での名前から引けるようにする関数

    Parameters
    ----------
    columns: Any
        使えるデータの列の名前の並び
    shapes: Mapping[str, Mapping]
        データを入れたときに残した記録 (data.shapes)

    Returns
    ----------
    traits: dict[str, dict]
        式で使う名前から, 文字の列の記録 (種類ごとの番号を付ける列と, 文のモデルに
        だけ渡せる列)
    """
    held = {trait["column"]: dict(trait) for trait in shapes.values()
            if "names" in trait or trait.get("text")}
    traits = {name: held[column]
              for name, column in column_names(columns).items()
              if column in held}

    return traits


def kinds_text(names: list[str]) -> str:
    """
    種類と番号の組を, 画面の文にする関数

    Parameters
    ----------
    names: list[str]
        種類の並び

    Returns
    ----------
    text: str
        例: 0: アルミ、1: ゴム、2: 木 (多ければ, 間を省いて最後を出す)
    """
    shown = [f"{index}: {name}" for index, name in enumerate(names)]
    if len(shown) > SHOWN_KINDS:
        shown = [*shown[:SHOWN_KINDS - 1], "…", shown[-1]]
    text = "、".join(shown)

    return text


def content_names(
    kind: Optional[str], shapes: Optional[Mapping[str, Mapping]] = None
) -> list[str]:
    """
    1 件の中身で学ぶデータの, 式で使える名前を返す関数

    Parameters
    ----------
    kind: Optional[str]
        入力の種類 (content_kind_of の値)
    shapes: Optional[Mapping[str, Mapping]] = None
        データを入れたときに残した 1 件の形 (data.shapes)

    Returns
    ----------
    names: list[str]
        名前 (表なら空). 形が残っていれば, 正解の配列や, 画像と組にした配列の
        うち, データにあるものと, 一緒に置いた表の数の列だけ. 残っていない数値の
        配列では, 正解の配列の名前も入れる
    """
    names = [CONTENT_NAMES[kind]] if kind in CONTENT_NAMES else []
    if names and shapes:
        names = [name for name, trait in shapes.items()
                 if not trait.get("text")]
    elif kind == "array":
        names.append(TARGET_NAME)

    return names


def renamed_data(shapes: Mapping[str, Mapping]) -> dict[str, str]:
    """
    付けた名前のままでは式に書けない配列の, 元の名前を返す関数

    日本語のフォルダの名前や, target のように別の意味に使う名前は, データの分
    析が, 学習のコードで使える名前に替える

    Parameters
    ----------
    shapes: Mapping[str, Mapping]
        データを入れたときに残した 1 件の形 (data.shapes)

    Returns
    ----------
    renamed: dict[str, str]
        式で使う名前から, 元のフォルダか列の名前
    """
    renamed = {name: str(trait["column"]) for name, trait in shapes.items()
               if trait.get("column")
               and plain_name(str(trait["column"])) != name}

    return renamed


def listed_names(names: Sequence[str]) -> str:
    """
    まとめた列の名前を, 多すぎない数だけ並べた文字にする関数

    Parameters
    ----------
    names: Sequence[str]
        列の名前

    Returns
    ----------
    text: str
        名前の並び (多ければ, 残りの数を書く)
    """
    text = "、".join(names[:SHOWN_COLUMNS])
    rest = len(names) - SHOWN_COLUMNS
    text += f"、ほか {rest:,} 個" if rest > 0 else ""

    return text


def size_text(shape: Any) -> str:
    """
    1 件の形を, 画面の書き方の文字にする関数

    Parameters
    ----------
    shape: Any
        1 件の形 (数の並び)

    Returns
    ----------
    text: str
        例: 3 x 64 x 64
    """
    text = " x ".join(str(size) for size in shape) or "1"

    return text


def length_text(names: list[str]) -> str:
    """
    長さの違う配列をそろえたときに, ML-EDA が足す元の長さの列が何かを伝える文を作
    る関数

    Parameters
    ----------
    names: list[str]
        長さをそろえた配列の, 元の名前

    Returns
    ----------
    text: str
        文 (文の終わりの「。」は付けない)
    """
    space = " " if names[-1].isascii() else ""
    text = f"{'、'.join(names)}{space}の、そろえる前の件ごとの長さ"

    return text


def point_text(trait: Mapping) -> str:
    """
    点群の 1 点ずつの値の, 1 点の値の数の文を作る関数

    Parameters
    ----------
    trait: Mapping
        data.shapes の 1 つ (along のあるもの)

    Returns
    ----------
    text: str
        例: 点ごとに 1 個の値, 点ごとに 9 個の値。3 x 3 を行ごとに並べた順
    """
    text = f"点ごとに {trait['shape'][1]} 個の値"
    if trait.get("value_shape"):
        text += f"。{size_text(trait['value_shape'])} を行ごとに並べた順"

    return text


def integers_text(integers: Mapping[str, Any], unit: str) -> str:
    """
    正解の配列に入った整数の範囲を, 名前の説明の文にする関数

    Parameters
    ----------
    integers: Mapping[str, Any]
        place_kinds の target_integers か point_integers の結果
    unit: str
        種類の所だけを 1 にした並びで, 1 が 1 つあるもの. 例: 場所

    Returns
    ----------
    text: str
        例: 0 から 3 の整数と、数えない所の 255
    """
    if integers.get("marks"):
        return f"{unit}ごとに 1 が 1 つだけで、残りは 0"
    blank, most = integers.get("blank"), integers["count"] - 1

    # -1 は, 種類の番号とみなすときだけ数えない所なので, 値の範囲だけを伝える
    text = f"-1 から {most} の整数" if blank == -1 else (
        f"{integers.get('first', 0)} から {most} の整数" + (
            "" if blank is None else f"と、数えない所の {blank}"
        )
    )

    return text


def trait_text(
    trait: Mapping, origin: Optional[str] = None, noun: str = ""
) -> str:
    """
    1 件の形の記録 1 つを, 名前の後ろに付ける括弧の文にする関数

    Parameters
    ----------
    trait: Mapping
        data.shapes の 1 つ
    origin: Optional[str] = None
        式で使う名前と違うときの, 元のフォルダか列の名前
    noun: str = ""
        組の片方の, 種類の名前 (FILE_WORDS の値)

    Returns
    ----------
    text: str
        例: 「 (1 x 32、複素数)」「 (3 x 32 x 32、フォルダ「blur」の画像)」「
        (種類ごとの番号。0: アルミ、1: ゴム)」 (書くことが無ければ空)
    """
    words = []
    if trait.get("classes"):
        # 列の名前は ML-EDA が付けたもの. 書いた名前だけを出す
        origin = trait.get("written")
        origin = None if origin == trait["column"] else origin
        words.append("フォルダの名前" if "written" not in trait else "表の列")
    elif trait.get("beside") and "columns" not in trait:
        words.append(FRAME_WORDS[trait["column"]] if trait.get("framed") else (
            length_text(trait["lengths"]) if trait.get("lengths")
            else "1 件に 1 つの値" if trait.get("packed") else "表の列"
        ))
    elif trait.get("shape") and "names" not in trait and (
        "uneven" not in trait
    ):
        words.append(point_text(trait) if "along" in trait
                     else size_text(trait["shape"]))
        if trait.get("stored"):
            words.append(f"ファイルの {size_text(trait['stored'])} の最後の軸を"
                         "先頭に移した順")
    elif trait.get("uneven"):
        words.append("件ごとに違う形")
    if trait.get("complex"):
        words.append("複素数")
    if trait.get("integers"):
        words.append(integers_text(
            trait["integers"], "1 件" if trait["shape"][0] == 1 else "場所"
        ))

    # 組のどちらかと, 件の側のフォルダの名前 (式の名前は image か audio になり,
    # フォルダの名前が残らないため)
    if trait.get("folder"):
        words.append(f"フォルダ「{trait['folder']}」の{noun}")
    elif trait.get("camera"):
        words.append(f"カメラ「{trait['camera']}」の" + (
            "深度。単位はメートル" if trait.get("depth") else "画像"
        ))
    elif trait.get("kind"):
        words.append("組の相手")
    elif trait.get("origin"):
        words.append(f"{trait['origin']} の配列")
    if origin:
        words.append(f"元の名前は「{origin}」")
    if "names" in trait:
        words.append(f"種類ごとの番号。{kinds_text(trait['names'])}")
    if trait.get("files"):
        words.append(located_text(trait))
    elif trait.get("text"):
        words.append("文。公開の文のモデルに渡して使う")
    text = f" ({'、'.join(words)})" if words else ""

    return text


def located_text(trait: Mapping) -> str:
    """
    ファイルの場所を書いた列であることを, 名前の説明に足す文を作る関数

    Parameters
    ----------
    trait: Mapping
        列の記録 (files に, ファイルの種類と値の例)

    Returns
    ----------
    text: str
        文 (文の終わりの「。」は付けない)
    """
    noun = FILE_WORDS[trait["files"]["kind"]]
    text = f"{noun}のファイルの場所。{noun}の中身は読み込んでいない"

    return text


def names_text(
    kind: Optional[str], columns: Any,
    shapes: Optional[Mapping[str, Mapping]] = None
) -> str:
    """
    入れたデータで使える名前を並べた, 問いの説明に足す文を作る関数

    Parameters
    ----------
    kind: Optional[str]
        入力の種類 (content_kind_of の値)
    columns: Any
        表の列の名前の並び
    shapes: Optional[Mapping[str, Mapping]] = None
        データを入れたときに残した 1 件の形 (data.shapes)

    Returns
    ----------
    text: str
        文 (使える名前が無ければ空)
    """
    if kind == "graph" and shapes:
        text = graph_text(shapes)
        return text
    inside = content_names(kind, shapes)
    held = (shapes or {}) if inside else kind_columns(columns, shapes or {})
    names = [*inside, *(name for name, trait in held.items()
                        if trait.get("text"))] if inside else (
        list(column_names(columns))
    )
    renamed = renamed_data(held)
    traits = {name: trait_text(held.get(name) or {}, renamed.get(name),
                               KIND_WORDS.get(kind, "")) for name in names}
    shown = "、".join(f"{name}{traits.get(name, '')}"
                      for name in names[:SHOWN_NAMES])
    rest = len(names) - SHOWN_NAMES
    head = "入れたデータで使える名前" + (
        " (括弧の中は 1 件の形)" if inside and any(traits.values()) else ""
    )
    text = f"{head}: {shown}" if names else ""
    text += f"、ほか {rest} 個。" if rest > 0 else "。" if names else ""

    return text


def graph_text(shapes: Mapping[str, Mapping]) -> str:
    """
    グラフのデータで使える名前と, 頂点の値と辺の値のつなぎ方の文を作る関数

    Parameters
    ----------
    shapes: Mapping[str, Mapping]
        データを入れたときに残した記録 (data.shapes)

    Returns
    ----------
    text: str
        問いの説明に足す文
    """
    owner, single = shapes[OWNER], is_one_network(shapes)
    groups = f"列「{owner['column']}」の値ごとに分けた " if (
        owner.get("column")
    ) else ""
    count = shapes[NODE_COUNT].get("count")
    text = f"入れたデータは、{groups}{owner['count']:,} 枚のグラフです。" + (
        f"頂点は {count:,} 個、辺は {shapes[EDGE_COUNT]['count']:,} 個です。"
        if count else ""
    ) + (
        "分けずに、毎回全ての頂点と辺を使います。" if single else ""
    ) + (
        f"頂点ごとに求める値は「u: 求める {count} x 1」と書きます。"
        if count else ""
    ) + (
        "" if groups or not single else
        "1 つの表に何枚ものグラフが入っているなら、どのグラフの行かを書いた列の名"
        "前を、頂点の表と辺の表の両方で graph_id に替えて、データを入れ直してく"
        "ださい。"
    )

    # 頂点, 辺, グラフごとの値 (番号とつながりは, 使い方と一緒に後で並べる)
    renamed = renamed_data(shapes)
    for per, word in PER_NAMES.items():
        names = [name for name, trait in shapes.items()
                 if trait["per"] == per and name not in LINK_NAMES
                 and "points_to" not in trait and "part" not in trait]
        shown = [
            name + number_text(name, shapes[name], renamed.get(name))
            for name in names[:SHOWN_NAMES]
        ]
        rest = len(names) - SHOWN_NAMES
        text += "" if not names else (
            f"{word}ごとの値: {'、'.join(shown)}"
            + (f"、ほか {rest} 個。" if rest > 0 else "。")
        )
    first, last = end_names(shapes)
    text += (
        f"辺の両端の頂点の番号: {first}、{last}。頂点がどのグラフのものかの番号"
        f": {OWNER}。グラフごとの頂点と辺の数: {NODE_COUNT}、{EDGE_COUNT}。"
    )

    # 値のつなぎ方. 辺は書いた向きだけなので, 両方の向きの書き方も
    held = next((name for name, trait in shapes.items()
                 if trait["per"] == "node" and trait.get("shape")), None)
    if held is not None:
        reached = f"sum_at({held}[{first}], {last}, {held})"
        returned = f"sum_at({held}[{last}], {first}, {held})"
        text += (
            f"「{held}[{first}]」は、辺ごとの、{first} の頂点の {held} です。"
            f"「{reached}」は、{held}[{first}] を、{last} の頂点ごとに合計した"
            f"値です (最小は min_at、最大は max_at)。辺の表の 1 行は、{first} か"
            f"ら {last} への一方向です。どちらの向きにもつながる道や線なら、「"
            f"{reached} + {returned}」のように、両端を入れ替えた式も足します。グ"
            f"ラフごとの合計は「sum_at({held}, {OWNER}, {NODE_COUNT})」です。"
        )
    text += parts_text(shapes)

    return text


def is_one_network(traits: Mapping[str, Mapping]) -> bool:
    """
    入れたデータが, 分けられない 1 枚だけのグラフかを返す関数

    Parameters
    ----------
    traits: Mapping[str, Mapping]
        グラフのデータの名前から, data.shapes の記録

    Returns
    ----------
    single: bool
        グラフの枚数が 1 枚か (グラフのデータでなければ False)
    """
    single = traits.get(OWNER, {}).get("count") == 1

    return single


def mark_groups(traits: Mapping[str, Mapping]) -> dict[str, dict[str, str]]:
    """
    印を, 分けた答えか分け方の列ごとにまとめる関数

    Parameters
    ----------
    traits: Mapping[str, Mapping]
        グラフのデータの名前から, data.shapes の記録

    Returns
    ----------
    groups: dict[str, dict[str, str]]
        答えか分け方の列の名前から, 分割の名前 (train, valid, test) ごとの印の
        名前 (印の無いデータでは空)
    """
    groups: dict[str, dict[str, str]] = {}
    for name, trait in traits.items():
        if "part" in trait:
            groups.setdefault(trait["part_of"], {})[trait["part"]] = name

    return groups


def parts_text(shapes: Mapping[str, Mapping]) -> str:
    """
    1 枚のグラフの, 学習用と検証用の印の使い方の文を作る関数

    Parameters
    ----------
    shapes: Mapping[str, Mapping]
        データを入れたときに残した記録 (data.shapes)

    Returns
    ----------
    text: str
        問いの説明に足す文 (印も, 読めない分け方の列も無ければ空)
    """
    text = "".join(
        f"列「{trait['column']}」に分け方が書いてありますが、"
        f"{quoted_values(trait['unread'])}を学習用、検証用、テスト用のどれにする"
        "か決められないので、この列からは印を作りません。その値を train、valid、"
        "test のどれかに直してから、データを入れ直してください。"
        for trait in shapes.values() if "unread" in trait
    )
    groups, used = mark_groups(shapes), ""
    for name, marks in list(groups.items())[:SHOWN_MARKS]:
        per = PER_NAMES[shapes[name]["per"]]
        counts = "、".join(
            f"{SPLIT_TITLES[part]} {shapes[mark]['count']:,} 個 ({mark})"
            for part, mark in marks.items()
        )
        written = "words" in shapes[marks["train"]]
        text += (
            f"列「{shapes[name]['column']}」に書いてある{per}の分け方は、"
            f"{counts} です。" if written else
            f"{name} には値の無い{per}があるので、値のある{per}を、{counts} に分"
            "けます。"
        )
        used = used or marks_text(marks, "答え" if written else name)
    rest = len(groups) - SHOWN_MARKS
    text += "" if rest < 1 else (
        f"ほかの {rest} 列も同じように分け、名前の後ろに _train、_valid、_test を"
        "付けます。"
    )

    return text + used


def marks_text(marks: Mapping[str, str], answer: str) -> str:
    """
    学習用と検証用の印を, 式でどう使うかの文を作る関数

    Parameters
    ----------
    marks: Mapping[str, str]
        分割の名前から, 印の名前
    answer: str
        例の式に書く, 答えの名前

    Returns
    ----------
    text: str
        問いの説明に足す文
    """
    train, valid = marks["train"], marks.get("valid")
    text = (
        "括弧の中は、その分割なら 1、ほかは 0 の印です。小さくする式は「sum"
        f"({train} * (予測 - {answer})^2) / sum({train})」のように、学習用の答え"
        "だけを使って書いてください。"
    ) + ("" if valid is None else (
        f"確認に使う値に「検証の差 (小さいほど良い): sum({valid} * abs(予測 - "
        f"{answer})) / sum({valid})」と書くと、この値が最も良い時点の結果を残し"
        "ます。"
    ))

    return text


def graph_names(shapes: Mapping[str, Mapping]) -> dict[str, str]:
    """
    グラフのデータで使える名前の 1 つずつの, 意味の文を返す関数

    Parameters
    ----------
    shapes: Mapping[str, Mapping]
        データを入れたときに残した記録 (data.shapes)

    Returns
    ----------
    texts: dict[str, str]
        式で使う名前から, 画面の一覧に出す文. 辺の両端は, データの列の名前があ
        ればその名前だけ
    """
    first, last = end_names(shapes)
    texts = {
        "node": "グラフの中での頂点の番号",
        OWNER: "頂点がどのグラフのものかの番号",
        first: "辺の始まりの頂点の番号",
        last: "辺の終わりの頂点の番号",
        NODE_COUNT: "グラフごとの頂点の数",
        EDGE_COUNT: "グラフごとの辺の数"
    }
    renamed = renamed_data(shapes)
    texts |= {
        name: f"{PER_NAMES[trait['per']]}ごとの値"
              + number_text(name, trait, renamed.get(name))
        for name, trait in shapes.items()
        if name not in LINK_NAMES and "points_to" not in trait
    }

    return texts


def number_text(name: str, trait: Mapping, origin: Optional[str]) -> str:
    """
    グラフのデータの値 1 つの, 名前の後ろに付ける括弧の文を作る関数

    Parameters
    ----------
    name: str
        式で使う名前
    trait: Mapping
        data.shapes の 1 つ
    origin: Optional[str]
        式で使う名前と違うときの, 元の列の名前

    Returns
    ----------
    text: str
        文字の列なら番号の使い方, 値のあるなしと分割の印ならその意味 (書くこ
        とが無ければ空)
    """
    words = []
    if "kinds" in trait:
        words.append(f"{trait['kinds']} 種類の番号。モデルには one_hot({name}, "
                     f"{trait['kinds']}) を渡す")
    if "known_of" in trait:
        words.append(f"{trait['known_of']} の値があれば 1、欠けていれば 0")
    if "part" in trait:
        words.append(f"{SPLIT_TITLES[trait['part']]}の {trait['count']:,} 個なら"
                     " 1、ほかは 0")
    if origin:
        words.append(f"元の名前は「{origin}」")
    text = f" ({'、'.join(words)})" if words else ""

    return text


def end_names(shapes: Mapping[str, Mapping]) -> tuple[str, str]:
    """
    辺の両端の頂点の番号の, 画面に出す名前を返す関数

    Parameters
    ----------
    shapes: Mapping[str, Mapping]
        データを入れたときに残した記録 (data.shapes)

    Returns
    ----------
    names: tuple[str, str]
        データの列の名前 (始点, 終点など). 列の名前が無ければ src と dst
    """
    names = {end: end for end in (SOURCE_END, TARGET_END)}
    for name, trait in shapes.items():
        if trait.get("array") in names and trait.get("column"):
            names[trait["array"]] = name
    ends = (names[SOURCE_END], names[TARGET_END])

    return ends
