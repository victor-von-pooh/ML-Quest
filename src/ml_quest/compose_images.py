# 役割「式で組み立てる」の, 画像の公開のモデルの突き合わせ. 既製のモデルの行が,
# 言語モデルと画像のモデルのどちらかを決め, 渡している値が画像かを確かめる. 画面
# が書いた行をその場で確かめるので, PyTorch を読まない
import ast
import re
from typing import Mapping, Optional, Sequence

from ml_quest.compose_hints import OTHER_MODELS
from ml_quest.compose_lines import Reading
from ml_quest.compose_names import CONTENT_NAMES, size_text
from ml_quest.compose_shapes import Shapes, followed, passed_trees

# 画像のモデルの行に付ける印 (networks の reads)
IMAGE = "image"

# 公開されているモデルの名前から分かる種類. 上から順に探す. 名前で分からないも
# のは, 入れたデータで決める
FAMILIES = {name: re.compile(
    rf"(?:^|[_.-])(?:{words})(?![^\W\d_])", re.IGNORECASE
) for name, words in {
    "language": (
        r"qwen|llama|gpt|gemma|phi|mi[sx]tral|smollm|openelm|opt|bloom|falcon|"
        r"olmo|sarashina|deepseek|instruct|chat"
    ),
    "latent": r"vae|taesd|unet|stable-diffusion|flux",
    "audio": r"wav2vec|(?:distil)?hubert|wavlm|whisper|encodec",
    "text": r"(?:distil|al)?bert|(?:xlm-)?roberta|m?t5|deberta",
    IMAGE: (
        r"clip|siglip|dino(?:v\d)?|[dm]?vit|[db]eit|swin|resnet|convnext|mae|"
        r"ijepa"
    )
}.items()}

# 畳み込みだけでできた画像のモデル. 途中の計算を捨ててメモリを減らす機能が無
# い. resnet には, LoRA を足せる全結合の層も無い
CONVOLUTIONS = re.compile(r"resnet|convnext", re.IGNORECASE)

# まだ使えない種類から, 何をするモデルか
UNUSABLE = {
    "latent": "画像を小さな表現に変えるか、そこから画像を作る",
    "audio": "音の", "text": "文を特徴に変える"
}

# 色の数をそろえるデータの分析の手順
COLOR_STEP = "RGB への変換"

# 名前に書いていないときの, 画像のモデルが読む画像の高さと幅
IMAGE_SIDE = 224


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
        FAMILIES のキー (分からなければ空)
    """
    name = place.rstrip("/").rsplit("/", 1)[-1]
    family = next((family for family, words in FAMILIES.items()
                   if words.search(name)), "")

    return family


def settle_ready(
    reading: Reading, data: Mapping[str, Optional[list]]
) -> list[tuple[str, str]]:
    """
    既製のモデルの行ごとに, 言語モデルか画像のモデルかを決める関数

    画像のモデルは, 書かなければ固定する. 配られた特徴をそのまま使う課題が多
    く, 固定した特徴は 1 回だけ計算すればよいため

    Parameters
    ----------
    reading: Reading
        読んだ行 (画像のモデルの models と networks を直す)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形

    Returns
    ----------
    faults: list[tuple[str, str]]
        直す行の名前と, 文
    """
    # 画像か, 画像と同じ 3 つの軸を持つ配列のあるデータ. 表の列は [1]
    contents = {name for name, shape in data.items() if shape != [1]}
    pictured = CONTENT_NAMES["image"] in contents or any(
        len(data[name] or []) == 3 for name in contents
    )
    faults = []
    for name, network in reading.networks.items():
        if "pretrained" not in network:
            continue
        place = network["pretrained"]
        family = family_of(place) or (
            IMAGE if pictured
            else "audio" if CONTENT_NAMES["audio"] in contents else "language"
        )
        if family in UNUSABLE:
            # 言語モデルとしての直し方まで伝えないように, 種類を残す
            network["reads"] = family
            faults.append((name, (
                f"{place} は、{UNUSABLE[family]}モデルです。{OTHER_MODELS}"
            )))
        elif family == IMAGE:
            network["reads"] = IMAGE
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
                f"「全体」を付けられるのは、画像のモデルだけです。{place} は言"
                "語モデルなので、「全体」を消してください。"
            )))

    return faults


def is_image(reading: Reading, name: str) -> bool:
    """
    画像の公開のモデルか, その調整の前のモデルかを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        モデルの名前

    Returns
    ----------
    image: bool
        画像のモデルなら True
    """
    image = followed(reading, name).get("reads") == IMAGE

    return image


def image_names(reading: Reading) -> list[str]:
    """
    重みを別に持つ, 画像の公開のモデルの名前を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    names: list[str]
        モデルの名前 (LoRA を切って呼ぶだけのものは除く)
    """
    names = [name for name, network in reading.networks.items()
             if "of" not in network and is_image(reading, name)]

    return names


def image_message(
    reading: Reading, tree: ast.expr, data: Mapping[str, Optional[list]]
) -> str:
    """
    画像のモデルの呼び方の, 直す所を返す関数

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
    picture = CONTENT_NAMES["image"]
    calls = {id(node.func): node for node in ast.walk(tree)
             if isinstance(node, ast.Call)}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Name) or not is_image(reading, node.id):
            continue
        name, call = node.id, calls.get(id(node))
        if call is None or len(call.args) != 1:
            message = (
                f"画像のモデル {name} には、{name}({picture}) のように、画像を "
                "1 つだけ渡してください。"
            )
            return message
        given = getattr(call.args[0], "id", None)
        if given in reading.texts or data.get(given) == [1]:
            message = (
                f"{name} は画像のモデルなので、{given} は渡せません。渡せるのは"
                "、画像のデータか、式で作った画像だけです。"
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


def fed_pictures(reading: Reading) -> dict[str, int]:
    """
    画像のモデルに, そのまま渡しているデータを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    sides: dict[str, int]
        E(image) のように名前だけで渡している値の名前から, そのモデルが読む画像
        の高さと幅 (式で切り出してから渡している画像は, 元の大きさを変えると切
        り出す場所がずれるので入れない)
    """
    sides: dict[str, int] = {}
    for name in image_names(reading):
        side = image_side(reading.networks[name]["pretrained"])
        for tree in [tree for given in passed_trees(reading, name)
                     for tree in given]:
            if isinstance(tree, ast.Name):
                sides.setdefault(tree.id, side)

    return sides


def picture_steps(reading: Reading, shape: Optional[list]) -> list[dict]:
    """
    画像のモデルに渡せる画像にそろえる, レシピの 1 件ごとの前処理を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    shape: Optional[list]
        画像の 1 件の形 (分からないか, そろっていなければ None)

    Returns
    ----------
    steps: list[dict]
        ML-EDA の手順 (画像のモデルが無いか, もうそろっていれば空)
    """
    if not image_names(reading):
        return []
    side = fed_pictures(reading).get(CONTENT_NAMES["image"])
    steps: list[dict] = [] if shape and shape[0] == 3 else [{"op": "rgb"}]
    if side and (shape or [])[1:] != [side, side]:
        steps.append({"op": "resize", "width": side, "height": side})

    return steps


def picture_text(reading: Reading, names: Sequence[str]) -> str:
    """
    データの分析の段階での, 画像のそろえ方を伝える文を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    names: Sequence[str]
        式で使うデータの名前

    Returns
    ----------
    text: str
        画面の文 (画像の公開のモデルに渡す画像のデータが無ければ空)
    """
    picture, sides = CONTENT_NAMES["image"], fed_pictures(reading)
    models, texts = "、".join(image_names(reading)), []
    if models and picture in names:
        side = sides.get(picture)
        size = f"「画像のリサイズ」で {side} x {side} に、" if side else ""
        texts.append(
            f"公開の画像のモデル {models} に渡せるように、画像は、{size}「"
            f"{COLOR_STEP}」で 3 つの色にそろえてください。値の範囲は学習のコー"
            "ドがモデルに合わせるので、「画素の正規化」と「既製のモデルの画像の"
            "前処理」は足さないでください。"
        )
    # 画像と組にした配列の形は, 手順で変えられない
    texts += [
        f"{name} は、3 x {side} x {side} の形で、値が 0 から 1 の配列にしておい"
        "てください。" for name, side in sides.items()
        if name in names and name != picture
    ]
    text = "".join(texts)

    return text


def kept_text(reading: Reading) -> str:
    """
    画像のモデルの重みを学習で変えるかを伝える文を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    text: str
        画面の文 (画像のモデルが無ければ空)
    """
    names = image_names(reading)
    fixed = [name for name in names if reading.models[name].get("frozen")]
    tuned = [name for name in names if reading.models[name].get("lora")]
    text = "".join([
        f"{'、'.join(fixed)} は配られた重みのまま使い、学習では変えません (言語"
        "モデルと違い、何も書かなければ固定します)。変えるなら、行の終わりに「"
        ", LoRA 8」を足してください。" if fixed else "",
        f"{'、'.join(tuned)} は、配られた重みを残したまま、足した小さな重み (Lo"
        "RA) だけを学習します。" if tuned else ""
    ])

    return text
