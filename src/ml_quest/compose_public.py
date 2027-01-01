# 役割「式で組み立てる」の, 公開のモデル (画像と音と文の特徴を取り出すモデルと, 画
# 像と潜在表現の間を行き来する VAE) の突き合わせ. 学習済みのモデルの行が, 言語モデル
# を含むどれかを決め, 渡している値がそのモデルに合うかを確かめる. 画面が書いた行を
# その場で確かめるので, PyTorch を読まない
import ast
import math
import re
from typing import Container, Mapping, Optional, Sequence

from ml_quest.compose_hints import LATENT_EXAMPLE, OTHER_MODELS
from ml_quest.compose_lines import Reading
from ml_quest.compose_names import CONTENT_NAMES, SHOWN_NAMES, size_text
from ml_quest.compose_shapes import (
    SAME_SIZE, Shapes, followed, passed_trees
)

# 公開のモデルが読むものの印 (networks の reads) から, 画面での呼び方
IMAGE, SOUND, LATENT, TEXT = "image", "audio", "latent", "text"
READS = {IMAGE: "画像", SOUND: "音", LATENT: "潜在表現", TEXT: "文"}

# 音の刻みか画像の位置ごとの特徴の, 軸の並びの印 (default_spec の種類. series
# は 刻みか位置 x 特徴, wave は 特徴 x 刻みか位置) から, transpose した後の印
TURNED_FEATURES = {"series": "wave", "wave": "series"}

# 読むものの印から, それを読むモデルの画面での呼び方
READERS = {IMAGE: "画像のモデル", SOUND: "音のモデル",
           LATENT: "潜在表現を画像に戻すモデル", TEXT: "文のモデル"}

# VAE の行の終わりに書く使い方から, 読むものと出すもの
PARTS = {"encoder": (IMAGE, LATENT), "decoder": (LATENT, IMAGE)}

# VAE の例
LATENT_SAMPLE = "madebyollin/taesd"

# 公開されているモデルの名前から分かる種類. 上から順に探す. 名前で分からないも
# のは, 入れたデータで決める. 文の特徴を取り出すために公開されたモデルには, 言語モ
# デルの名前も入っていることがある (Qwen3-Embedding など) ので, 先に探す
FAMILIES = tuple((name, re.compile(
    rf"(?:^|[_.-])(?:{words})(?![^\W\d_])", re.IGNORECASE
)) for name, words in (
    (TEXT, (
        r"minilm|mpnet|e5|bge|gte|ruri|labse|glucose|distiluse|"
        r"(?:sup-|unsup-)?simcse|sbert|sentence|embed(?:dings?)?"
    )),
    ("language", (
        r"qwen|llama|gpt|gemma|phi|mi[sx]tral|smollm|openelm|opt|bloom|falcon|"
        r"olmo|sarashina|deepseek|instruct|chat"
    )),
    (LATENT, r"vae|tae(?:sd(?:xl|3)?|f1)"),
    ("scenery", r"unet|stable-diffusion|sdxl|flux"),
    ("codec", r"encodec|mimi|dac|snac"),
    ("scene", r"ast|clap"),
    (SOUND, (
        r"wav2vec2?|w2v|(?:distil)?hubert|wavlm|unispeech|data2vec-audio|"
        r"whisper"
    )),
    (TEXT, r"(?:distil|al|modern)?bert|(?:xlm-)?roberta|m?t5|deberta|luke"),
    (IMAGE, (
        r"clip|siglip|dino(?:v\d)?|[dm]?vit|[db]eit|swin|resnet|convnext|mae|"
        r"ijepa"
    ))
))

# 畳み込みだけでできた画像のモデル. 途中の計算を捨ててメモリを減らす機能が無
# い. resnet には, LoRA を足せる全結合の層も無い
CONVOLUTIONS = re.compile(r"resnet|convnext", re.IGNORECASE)

# まだ使えない種類から, 何をするモデルか
UNUSABLE = {
    "scenery": "文から画像を作る",
    "codec": "音を番号の並びに変えるか、そこから音を作る",
    "scene": "音の全体を 1 つの特徴にまとめる"
}

# 色の数をそろえるデータの分析の手順
COLOR_STEP = "RGB への変換"

# 名前に書いていないときの, 画像のモデルが読む画像の高さと幅
IMAGE_SIDE = 224

# VAE は縦横を 8 分の 1 に縮めるので, 画像の高さと幅はこの数の倍数. 縦か横が
# LATENT_LIMIT より大きい画像は, 手元の PC で学べる大きさ (VAE に渡すなら,
# LATENT_SIDE の 2 乗の画素の数) に縮める
LATENT_STEP, LATENT_LIMIT, LATENT_SIDE = 8, 512, 256

# 公開の音のモデルのほとんどが学習した, 音のサンプリング周波数
SOUND_RATE = 16000

# 1 件の中の, チャンネルの数とみなす数の上限. これより多ければ, 音の並びと別の値
CHANNELS = 8


def family_of(place: str) -> str:
    """
    公開のモデルの種類を, 名前から決める関数

    Parameters
    ----------
    place: str
        Hugging Face の名前か, 重みのフォルダ

    Returns
    ----------
    family: str
        FAMILIES の種類 (分からなければ空)
    """
    name = place.rstrip("/").rsplit("/", 1)[-1]
    family = next((family for family, words in FAMILIES
                   if words.search(name)), "")

    return family


def passed_kind(
    reading: Reading, name: str, data: Mapping[str, Optional[list]]
) -> str:
    """
    学習済みのモデルに名前だけで渡しているデータが, 画像か音に見えるかを返す関数

    写真と音の組では, 件の種類だけでは, 名前から分からないモデルが読むものを決めら
    れない

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        モデルの名前
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形

    Returns
    ----------
    kind: str
        IMAGE (3 つの軸) か SOUND (長い波形). どちらにも見えなければ空
    """
    shapes = [data.get(tree.id) or [] for given in passed_trees(reading, name)
              for tree in given if isinstance(tree, ast.Name)]
    kind = IMAGE if any(len(shape) == 3 for shape in shapes) else (
        SOUND if any(len(shape) == 2 and shape[0] <= 2 and shape[1] > 1000
                     for shape in shapes) else ""
    )

    return kind


def settle_ready(
    reading: Reading, data: Mapping[str, Optional[list]]
) -> list[tuple[str, str]]:
    """
    学習済みのモデルの行ごとに, 言語モデル, 画像のモデル, 音のモデル, 文のモデル,
    VAE のどれかを決める関数

    画像と音のモデルは, 書かなければ固定する. 配られた特徴をそのまま使う課題が
    多く, 固定した特徴は 1 回だけ計算すればよいため. 文のモデルと VAE はいつも固
    定する

    Parameters
    ----------
    reading: Reading
        読んだ行 (言語モデルでないものの models と networks を直す. 文の列を渡し
        ているので文のモデルと決めたものには, もう reads がある)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形

    Returns
    ----------
    faults: list[tuple[str, str]]
        直す行の名前と, 文
    """
    # 音のデータと, 画像か, 画像と同じ 3 つの軸を持つ配列のあるデータ. 表の列
    # は [1]
    contents = {name for name, shape in data.items() if shape != [1]}
    sounded = CONTENT_NAMES["audio"] in contents
    pictured = not sounded and (CONTENT_NAMES["image"] in contents or any(
        len(data[name] or []) == 3 for name in contents
    ))
    faults = []
    for name, network in reading.networks.items():
        if "pretrained" not in network:
            continue
        place, part = network["pretrained"], network.get("part")
        family = network.get("reads") or family_of(place) or (
            LATENT if part else passed_kind(reading, name, data) or (
                SOUND if sounded else IMAGE if pictured else "language"
            )
        )
        if family == LATENT or part and family not in UNUSABLE:
            network["reads"] = PARTS[part][0] if part else LATENT
            message = latent_fault(name, place, family, reading)
            reading.models[name] = {"frozen": True}
            faults += [(name, message)] if message else []
        elif family in UNUSABLE:
            # 言語モデルとしての直し方まで伝えないように, 種類を残す
            network["reads"] = family
            faults.append((name, (
                f"{place} は、{UNUSABLE[family]}モデルです。{OTHER_MODELS}" + (
                    "潜在表現の中で画像の生成を学ぶなら、「"
                    f"{LATENT_EXAMPLE}」のように VAE を書いてください。"
                    if family == "scenery" else ""
                )
            )))
        elif family == TEXT:
            network["reads"] = family
            if "lora" in reading.models[name]:
                faults.append((name, (
                    f"{place} は文のモデルなので、LoRA は足せません。配られた重"
                    "みのまま使い、特徴を受け取るモデルの方を学習します。「, LoR"
                    "A」を消してください。"
                )))
            reading.models[name] = {"frozen": True}
        elif family in READS:
            network["reads"] = family
            found = CONVOLUTIONS.search(place.rstrip("/").rsplit("/", 1)[-1])
            if "lora" not in reading.models[name]:
                reading.models[name] = {"frozen": True}
            elif found and found.group().lower() == "resnet":
                faults.append((name, (
                    f"{place} には、LoRA を足せる層がありません。「, LoRA」を消"
                    "して固定のまま使うか、facebook/dinov2-small のような別の画"
                    "像のモデルを書いてください。"
                )))
            elif found:
                reading.models[name].pop("checkpointing", None)
        elif network.pop("whole", False):
            faults.append((name, (
                "「全体」を付けられるのは、画像と音のモデルだけです。"
                f"{place} は言語モデルなので、「全体」を消してください。"
            )))
        elif "layer" in network:
            faults.append((name, (
                "層の番号を書けるのは、画像、音、文の特徴を取り出すモデルだけで"
                f"す。{place} は続きを書く言語モデルで、続きを最後の層の値から決"
                f"めるので、「, 層 {network['layer']}」を消してください。"
            )))

    return faults


def latent_fault(
    name: str, place: str, family: str, reading: Reading
) -> str:
    """
    VAE の行の, 直す所を返す関数

    Parameters
    ----------
    name: str
        モデルの名前
    place: str
        Hugging Face の名前か, 重みのフォルダ
    family: str
        名前から分かる種類
    reading: Reading
        読んだ行

    Returns
    ----------
    message: str
        直す所の文 (無ければ空)
    """
    network, part = reading.networks[name], reading.networks[name].get("part")
    if family != LATENT:
        message = (
            f"「{part}」を付けられるのは、画像と潜在表現の間を行き来するモデル "
            f"(VAE) だけです。{place} は VAE ではないので、「, {part}」を消す"
            f"か、{LATENT_SAMPLE} のような VAE を書いてください。"
        )
    elif not part:
        message = (
            f"{place} は、画像と潜在表現の間を行き来するモデル (VAE) です。画像"
            "を潜在表現に移すなら「, encoder」、潜在表現を画像に戻すなら「, dec"
            "oder」を、行の終わりに付けてください。両方を使うなら、2 行に分けて"
            "書きます。"
        )
    elif "lora" in reading.models[name]:
        message = (
            f"{place} には LoRA を足せません。潜在表現に移す側と画像に戻す側が"
            "ずれないように、配られた重みのまま使います。「, LoRA」を消してくだ"
            "さい。"
        )
    elif network.pop("whole", False):
        message = (
            "「全体」を付けられるのは、画像と音の特徴を取り出すモデルだけです。"
            f"{place} は VAE なので、「全体」を消してください。"
        )
    elif "layer" in network:
        message = (
            "層の番号を書けるのは、画像、音、文の特徴を取り出すモデルだけです。"
            f"{place} は VAE なので、「, 層 {network['layer']}」を消してください"
            "。"
        )
    else:
        message = ""

    return message


def is_public(reading: Reading, name: str, kind: str = "") -> bool:
    """
    言語モデルでない公開のモデルか, その調整の前のモデルかを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        モデルの名前
    kind: str = ""
        READS のキー (空なら, どれでもよい)

    Returns
    ----------
    public: bool
        言語モデルでない公開のモデルなら True
    """
    reads = followed(reading, name).get("reads")
    public = reads == kind if kind else reads in READS

    return public


def feature_kind(shapes: Shapes, node: ast.AST) -> str:
    """
    公開のモデルの, 音の刻みか画像の位置ごとの特徴から計算した値の, 軸の並びを
    返す関数

    default_spec は, 2 つの軸のうち大きい方を, 刻みか位置が並ぶ軸とみなす. 特徴
    の数の方が大きいことも多いので, 式から決めて伝える

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.AST
        値の構文木

    Returns
    ----------
    kind: str
        series (刻みか位置 x 特徴) か wave (特徴 x 刻みか位置). 1 件の軸が 2
        つでないか, 並びが分からなければ空
    """
    sizes = shapes.tree(node)
    rows, called = shapes.book.rows, isinstance(node, ast.Call)
    name = node.func.id if called else getattr(node, "id", "")
    if sizes is None or len(sizes) != 3:
        kind = ""
    elif called and is_public(shapes.reading, name):
        kind = "series"
    elif called and name == "transpose":
        kind = TURNED_FEATURES.get(feature_kind(shapes, node.args[0]), "")
    elif isinstance(node, ast.Name):
        kind = feature_kind(shapes, rows[name]) if name in rows else ""
    elif called and name not in (*SAME_SIZE, "cat") or (
        isinstance(getattr(node, "op", None), ast.MatMult)
    ):
        kind = ""
    else:
        # 位置ごとの計算では, 並びの分かる値にそろえる. 長さ 1 の軸を残してまと
        # めた値などは, 並びが分からなくてもよい
        parts = node.args if called else ast.iter_child_nodes(node)
        kinds = {feature_kind(shapes, item) for item in parts} - {""}
        kind = kinds.pop() if len(kinds) == 1 else ""

    return kind


def public_names(reading: Reading, kind: str = "") -> list[str]:
    """
    重みを別に持つ, 言語モデルでない公開のモデルの名前を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    kind: str = ""
        READS のキー (空なら, 全て)

    Returns
    ----------
    names: list[str]
        モデルの名前 (LoRA を切って呼ぶだけのものは除く)
    """
    names = [name for name, network in reading.networks.items()
             if "of" not in network and is_public(reading, name, kind)]

    return names


def public_message(
    reading: Reading, tree: ast.expr, data: Mapping[str, Optional[list]]
) -> str:
    """
    公開のモデルの呼び方の, 直す所を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    tree: ast.expr
        式の構文木
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形

    Returns
    ----------
    message: str
        直す所の文 (無ければ空)
    """
    calls = {id(node.func): node for node in ast.walk(tree)
             if isinstance(node, ast.Call)}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Name) or not is_public(reading, node.id):
            continue
        name, call = node.id, calls.get(id(node))
        kind = followed(reading, name)["reads"]
        word, reader = READS[kind], READERS[kind]
        if call is None or len(call.args) != 1:
            sample = next(iter(spoken(reading)), "説明") if kind == TEXT else (
                CONTENT_NAMES.get(kind, "z")
            )
            message = (
                f"{reader} {name} には、{name}({sample}) のように、{word}"
                f"{'の列' if kind == TEXT else ''}を 1 つだけ渡してください。"
            )
            return message
        given = getattr(call.args[0], "id", None)
        if kind == TEXT:
            if given in reading.encoded:
                continue
            message = letters_message(reading, name, ast.unparse(call.args[0]))
            return message
        others = [CONTENT_NAMES[other] for other in (IMAGE, SOUND)
                  if other != kind]
        if given in reading.texts or data.get(given) == [1] or (
            given in others and given in data
        ):
            message = (
                f"{name} は{reader}なので、{given} は渡せません。渡せるのは、"
                f"{word}のデータか、式で作った{word}だけです。"
            )
            return message

    return ""


def spoken(reading: Reading) -> list[str]:
    """
    文のモデルに渡すように勧める, 文字の列の名前を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    names: list[str]
        ファイルの場所を書いた列 (読むのが名前の文字だけになる) を除いた名前
    """
    names = [name for name, trait in reading.letters.items()
             if not trait.get("files")]

    return names


def letters_message(reading: Reading, name: str, given: str) -> str:
    """
    文のモデルに, 文字の列でないものを渡していることを伝える関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        文のモデルの名前
    given: str
        渡している式

    Returns
    ----------
    message: str
        直す所の文
    """
    message = f"{name} は文のモデルなので、{given} は渡せません。" + (
        "渡せるのは、文字の列を 1 つだけです: "
        f"{'、'.join(spoken(reading)[:SHOWN_NAMES])}。" if spoken(reading)
        else "渡せるのは文字の列だけですが、入れたデータには見つかりません。画像"
        "や音に文を付けるなら、フォルダの直下に表 metadata.csv を置き、列 file_n"
        "ame にファイルの場所、ほかの列に文を書いてください。もう文字の列がある"
        "なら、データを入れ直してください。"
    )

    return message


def fitting_message(sizes: Shapes, name: str) -> str:
    """
    公開のモデルに渡す値の形が, 読めるものと違うことを伝える関数

    Parameters
    ----------
    sizes: Shapes
        名前ごとの大きさ (データの分析の手順で変わらない形だけから求めたもの)
    name: str
        公開のモデルの名前

    Returns
    ----------
    message: str
        直す所の文 (合っているか, 分からなければ空)
    """
    if is_public(sizes.reading, name, SOUND):
        message = sound_message(sizes, name)
    elif is_public(sizes.reading, name, LATENT):
        message = latent_message(sizes, name)
    elif is_public(sizes.reading, name, TEXT):
        message = ""
    else:
        message = picture_message(sizes, name)

    return message


def sound_message(sizes: Shapes, name: str) -> str:
    """
    音のモデルに渡す値の形が, 音の波形と違うことを伝える関数

    Parameters
    ----------
    sizes: Shapes
        名前ごとの大きさ
    name: str
        音のモデルの名前

    Returns
    ----------
    message: str
        直す所の文 (合っているか, 分からなければ空)
    """
    for tree in [tree for given in passed_trees(sizes.reading, name)
                 for tree in given]:
        shape, text = sizes.tree(tree), ast.unparse(tree)
        if shape is None or len(shape) == 2 or (
            len(shape) == 3 and shape[1] in (None, 1)
        ):
            continue
        message = (
            f"音のモデル {name} に渡せるのは、1 チャンネルの波形だけです。"
            f"{text} の 1 件の形は違います。"
        )
        if len(shape) == 3 and isinstance(shape[1], int) and (
            shape[1] <= CHANNELS
        ):
            message = (
                f"音のモデル {name} に渡せるのは、1 チャンネルの波形だけです。"
                f"{text} のチャンネルの数は {shape[1]} です。「mean({text}, dim"
                "=1)」のように、1 つにまとめて渡してください。"
            )
        return message

    return ""


def latent_message(sizes: Shapes, name: str) -> str:
    """
    潜在表現を画像に戻すモデルに渡す値の形が, 潜在表現と違うことを伝える関数

    Parameters
    ----------
    sizes: Shapes
        名前ごとの大きさ
    name: str
        VAE の戻す側の名前

    Returns
    ----------
    message: str
        直す所の文 (合っているか, 分からなければ空)
    """
    for tree in [tree for given in passed_trees(sizes.reading, name)
                 for tree in given]:
        shape = sizes.tree(tree)
        if shape is not None and len(shape) != 4:
            message = (
                f"{name} に渡せるのは、潜在表現 (チャンネル x 高さ x 幅) を何件"
                f"か並べたものだけです。{ast.unparse(tree)} の形は違います。"
            )
            return message

    return ""


def picture_message(sizes: Shapes, name: str) -> str:
    """
    画像のモデルに渡す値の形が, 画像と違うことを伝える関数

    Parameters
    ----------
    sizes: Shapes
        名前ごとの大きさ (データの分析の手順で変わらない形だけから求めたもの)
    name: str
        画像のモデルの名前

    Returns
    ----------
    message: str
        直す所の文 (合っているか, 分からなければ空). 高さと幅がモデルに合うか
        は, モデルを読む学習のコードが確かめる
    """
    for tree in [tree for given in passed_trees(sizes.reading, name)
                 for tree in given]:
        shape, text = sizes.tree(tree), ast.unparse(tree)
        if shape is None:
            continue
        if len(shape) == 3 and shape[0] in (1, 3):
            message = (
                f"画像のモデル {name} には、何枚かを並べた画像を渡します。"
                f"{text} の大きさを、1 x {size_text(shape)} のように、先頭に枚"
                "数を付けて書いてください。"
            )
        elif len(shape) != 4:
            message = (
                f"画像のモデル {name} に渡せるのは、画像 (色 x 高さ x 幅) だけ"
                f"です。{text} の 1 件の形は違います。"
            )
        elif isinstance(shape[1], int) and shape[1] != 3:
            message = (
                f"画像のモデル {name} が受け取るのは、赤、緑、青の 3 つの色の画"
                f"像です。{text} の色の数は {shape[1]} です。" + (
                    f"灰色の画像なら、「cat({text}, {text}, {text}, dim=1)」の"
                    "ように、同じ値を 3 つ並べて渡してください。"
                    if shape[1] == 1 else
                    "色の数を 3 つにして渡してください。"
                )
            )
        else:
            continue
        return message

    return ""


def image_side(place: str) -> int:
    """
    公開の画像のモデルが読む画像の高さと幅を, 名前から決める関数

    Parameters
    ----------
    place: str
        Hugging Face の名前か, 重みのフォルダ

    Returns
    ----------
    side: int
        名前の終わりの方の 3 桁の数 (vit-base-patch16-384 なら 384. resnet-152
        のような層の数は, 区切りの 14 でも 16 でも割れないので読まない)
    """
    name = place.rstrip("/").rsplit("/", 1)[-1]
    sides = [side for side in map(int, re.findall(r"[-_](\d{3})(?!\w)", name))
             if side % 14 == 0 or side % 16 == 0]
    side = sides[-1] if sides else IMAGE_SIDE

    return side


def latent_size(shape: Optional[list]) -> list[int]:
    """
    VAE に渡す画像の高さと幅を, 今の大きさから決める関数

    Parameters
    ----------
    shape: Optional[list]
        画像の 1 件の形 (分からないか, そろっていなければ None)

    Returns
    ----------
    size: list[int]
        高さと幅 (今の大きさに一番近い, VAE が読める大きさ. 大きい画像は, 縦横
        の比を保って縮める)
    """
    sides = (shape or [])[1:]
    if not sides:
        return [LATENT_SIDE, LATENT_SIDE]
    scale = LATENT_SIDE / math.sqrt(math.prod(sides)) if (
        max(sides) > LATENT_LIMIT
    ) else 1
    size = [max(round(side * scale / LATENT_STEP), 1) * LATENT_STEP
            for side in sides]

    return size


def sees_made(reading: Reading, name: str) -> bool:
    """
    公開のモデルに, 学習するモデルが作った値を渡しているかを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        公開のモデルの名前

    Returns
    ----------
    made: bool
        渡す式か, その途中の量か繰り返しの中で, 学習するモデルを呼んでいれば
        True
    """
    book, seen = Shapes(reading, {}).book, set()
    trees = [tree for given in passed_trees(reading, name) for tree in given]
    while trees:
        fresh = {node.id for node in ast.walk(trees.pop())
                 if isinstance(node, ast.Name)} - seen
        seen |= fresh
        trees += [book.rows[key] for key in fresh if key in book.rows]
        loops = [book.owners[key] for key in fresh if key in book.owners]
        trees += [tree for loop in loops for tree in (
            *loop.starts.values(), *loop.nexts.values()
        )]
    made = any(key in reading.models and not is_public(reading, key)
               for key in seen)

    return made


def own_sides(reading: Reading) -> dict[str, int]:
    """
    渡された画像の大きさを自分で合わせる, 画像の特徴のモデルを返す関数

    大きさの違うモデルに同じ画像を渡す課題では, データの分析の手順で 1 つの大き
    さにそろえても, どちらかが読めない. VAE は渡した画像と同じ大きさで計算する
    ので, 特徴のモデルに合わせて広げると, 時間とメモリが何倍にもなる. 学習する
    モデルが作る画像も, 入れた画像と同じ大きさにしたい. どちらの作った画像にも,
    途中で大きさを変える手順は挟めない

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    sides: dict[str, int]
        モデルの名前から, 合わせる高さと幅 (入れた画像だけを渡し, VAE も使わず,
        モデルの大きさも 1 つなら, データの分析の手順でそろえるので空)
    """
    networks = {name: reading.networks[name]
                for name in public_names(reading, IMAGE)}
    sides = {name: image_side(network["pretrained"])
             for name, network in networks.items() if "part" not in network}
    paired = any("part" in network for network in reading.networks.values())
    if not paired and len({*sides.values()}) < 2 and not any(
        sees_made(reading, name) for name in sides
    ):
        sides = {}

    return sides


def fed_names(reading: Reading, kind: str) -> dict[str, dict]:
    """
    公開のモデルに, そのまま渡しているデータを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    kind: str
        READS のキー

    Returns
    ----------
    fed: dict[str, dict]
        E(image) のように名前だけで渡している値の名前から, そのモデルの
        networks の行 (式で切り出してから渡している画像は, 元の大きさを変えると
        切り出す場所がずれるので入れない)
    """
    fed: dict[str, dict] = {}

    # 特徴のモデルは自分で大きさを合わせられるので, VAE か, 大きいモデルを先に見
    # る (渡す画像は, 先に見つけた方に合わせる)
    sides = own_sides(reading)
    for name in sorted(public_names(reading, kind), key=lambda name: (
        "part" not in reading.networks[name], -sides.get(name, 0)
    )):
        for tree in [tree for given in passed_trees(reading, name)
                     for tree in given]:
            if isinstance(tree, ast.Name):
                fed.setdefault(tree.id, reading.networks[name])

    return fed


def fitting_steps(
    reading: Reading, kind: str, shape: Optional[list],
    pictures: Sequence[str]
) -> list[dict]:
    """
    公開のモデルに渡せる値にそろえる, レシピの 1 件ごとの前処理を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    kind: str
        データの 1 件の中身の種類 (READS のキー)
    shape: Optional[list]
        画像か音の 1 件の形 (分からないか, そろっていなければ None)
    pictures: Sequence[str]
        同じ手順がかかる画像の名前 (組にした画像では, 件の側に書いた大きさの手
        順が相手にもかかるので, 相手だけを渡すモデルにも合わせる)

    Returns
    ----------
    steps: list[dict]
        ML-EDA の手順 (その種類のモデルが無いか, もうそろっていれば空). 音の周波
        数は, 元の音と同じでも書く. 学習のコードがこの手順から読み, モデルに合う
        かを確かめるため
    """
    if not public_names(reading, kind):
        return []
    if kind == SOUND:
        steps = [{"op": "resample", "rate": SOUND_RATE},
                 {"op": "mix_channels", "channels": 1}]
        return steps
    steps = [] if shape and shape[0] == 3 else [{"op": "rgb"}]
    fed = fed_names(reading, IMAGE)
    given = [fed[name] for name in pictures if name in fed]
    if not given:
        return steps
    sides = own_sides(reading)
    if any("part" in network for network in given):
        size = latent_size(shape)
    elif sides and shape and max(shape[1:]) <= LATENT_LIMIT:
        # どの大きさの画像も読めるので, 入れた大きさのまま使う
        size = shape[1:]
    else:
        size = [max(image_side(network["pretrained"])
                    for network in given)] * 2
    if (shape or [])[1:] != size:
        steps.append({"op": "resize", "width": size[1], "height": size[0]})

    return steps


def fitting_text(
    reading: Reading, names: Sequence[str], files: Container[str] = (),
    drafted: bool = False
) -> str:
    """
    データの分析の段階での, 画像と音のそろえ方を伝える文を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    names: Sequence[str]
        式で使うデータの名前
    files: Container[str] = ()
        組にした画像か音声の名前 (件の側と同じ手順がかかるので, 配列のように
        前もってそろえておくことを求めない)
    drafted: bool = False
        件の側をそろえる手順を下書きに入れたことを, ほかの文で伝えるか

    Returns
    ----------
    text: str
        画面の文 (公開のモデルに渡すデータが無ければ空)
    """
    picture, sound = CONTENT_NAMES["image"], CONTENT_NAMES["audio"]
    sides = {name: "" if "part" in network else image_side(
        network["pretrained"]
    ) for name, network in fed_names(reading, IMAGE).items()}
    texts = []
    fitted = own_sides(reading)
    models = "、".join(public_names(reading, IMAGE))
    if models and picture in names:
        side = sides.get(picture)
        turned = "、".join(f"{name} は {own} x {own}"
                          for name, own in fitted.items())
        size = "" if side is None else "「画像のリサイズ」で" + (
            f"高さと幅を {LATENT_STEP} の倍数に、" if side == "" else
            "どれも同じ大きさに、" if fitted else f" {side} x {side} に、"
        )
        texts.append(
            ("" if drafted else
             f"公開の画像のモデル {models} に渡せるように、画像は、{size}「"
             f"{COLOR_STEP}」で 3 つの色にそろえてください。")
            + "値の範囲は学習のコードがモデルに合わせるので、「画素の正規化」と"
            "「学習済みのモデルの画像の前処理」は足さないでください。" + (
                f"{turned} の画像を読むので、学習のコードが大きさを変えてから渡"
                "します。小さい画像を広げても、細かい所は増えません。"
                if turned and side is not None else ""
            )
        )
    models = "、".join(public_names(reading, SOUND))
    if models and sound in names:
        texts.append(
            ("" if drafted else
             f"公開の音のモデル {models} に渡せるように、音声は、「リサンプリン"
             f"グ」で {SOUND_RATE:,} Hz に、「チャンネル数の統一」で 1 チャンネ"
             "ルにそろえてください。長さが違う音声があれば、「長さの統一」も足し"
             "てください。")
            + "「学習済みのモデルの特徴の抽出」は、学習のコードが行うので足さないでく"
            "ださい。"
        )

    # 画像や音と組にした配列の形は, 手順で変えられない
    texts += [
        f"{name} は、" + (
            f"3 x {side} x {side} の形" if side and not fitted else
            "3 x 高さ x 幅の形" if side else
            f"3 x 高さ x 幅 (高さと幅は {LATENT_STEP} の倍数) の形"
        ) + "で、値が 0 から 1 の配列にしておいてください。"
        for name, side in sides.items()
        if name in names and name != picture and name not in files
    ]
    texts += [
        f"{name} は、{SOUND_RATE:,} Hz の 1 チャンネルの波形で、値が -1 から 1 "
        "の配列にしておいてください。" for name in fed_names(reading, SOUND)
        if name in names and name != sound and name not in files
    ]
    text = "".join(texts)

    return text


def kept_text(reading: Reading) -> str:
    """
    公開のモデルの重みを学習で変えるかと, どの層の特徴を使うかを伝える文を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    text: str
        画面の文 (言語モデルでない公開のモデルが無ければ空)
    """
    settled = [name for name in public_names(reading)
               if "part" in reading.networks[name]
               or is_public(reading, name, TEXT)]
    names = [name for name in public_names(reading) if name not in settled]
    fixed = [name for name in names if reading.models[name].get("frozen")]
    tuned = [name for name in names if reading.models[name].get("lora")]
    text = "".join([
        f"{'、'.join(fixed)} は配られた重みのまま使い、学習では変えません (言語"
        "モデルと違い、何も書かなければ固定します)。変えるなら、行の終わりに「"
        ", LoRA 8」を足してください。" if fixed else "",
        f"{'、'.join(tuned)} は、配られた重みを残したまま、足した小さな重み (Lo"
        "RA) だけを学習します。" if tuned else "",
        f"{'、'.join(settled)} は配られた重みのまま使い、学習では変えません。"
        if settled else ""
    ])
    for name in public_names(reading):
        layer = reading.networks[name].get("layer")
        if layer is not None:
            place = f"{layer} 番目の層" if layer else "最初の層に入る前"
            text += f"{name} が出すのは、{place}の特徴です。"

    return text
