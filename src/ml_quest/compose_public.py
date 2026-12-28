# 役割「式で組み立てる」の, 特徴を取り出す公開のモデル (画像と音) の突き合わせ.
# 既製のモデルの行が, 言語モデル, 画像のモデル, 音のモデルのどれかを決め, 渡して
# いる値がそのモデルに合うかを確かめる. 画面が書いた行をその場で確かめるので,
# PyTorch を読まない
import ast
import re
from typing import Mapping, Optional, Sequence

from ml_quest.compose_hints import OTHER_MODELS
from ml_quest.compose_lines import Reading
from ml_quest.compose_names import CONTENT_NAMES, size_text
from ml_quest.compose_shapes import Shapes, followed, passed_trees

# 特徴を取り出すモデルの行に付ける印 (networks の reads) から, 画面での呼び方
IMAGE, SOUND = "image", "audio"
READS = {IMAGE: "画像", SOUND: "音"}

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
    "codec": r"encodec|mimi|dac|snac",
    "scene": r"ast|clap",
    SOUND: (
        r"wav2vec2?|w2v|(?:distil)?hubert|wavlm|unispeech|data2vec-audio|"
        r"whisper"
    ),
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
    "codec": "音を番号の並びに変えるか、そこから音を作る",
    "scene": "音の全体を 1 つの特徴にまとめる",
    "text": "文を特徴に変える"
}

# 色の数をそろえるデータの分析の手順
COLOR_STEP = "RGB への変換"

# 名前に書いていないときの, 画像のモデルが読む画像の高さと幅
IMAGE_SIDE = 224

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
    既製のモデルの行ごとに, 言語モデル, 画像のモデル, 音のモデルのどれかを決め
    る関数

    画像と音のモデルは, 書かなければ固定する. 配られた特徴をそのまま使う課題が
    多く, 固定した特徴は 1 回だけ計算すればよいため

    Parameters
    ----------
    reading: Reading
        読んだ行 (画像と音のモデルの models と networks を直す)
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
        place = network["pretrained"]
        family = family_of(place) or (
            SOUND if sounded else IMAGE if pictured else "language"
        )
        if family in UNUSABLE:
            # 言語モデルとしての直し方まで伝えないように, 種類を残す
            network["reads"] = family
            faults.append((name, (
                f"{place} は、{UNUSABLE[family]}モデルです。{OTHER_MODELS}"
            )))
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

    return faults


def is_public(reading: Reading, name: str, kind: str = "") -> bool:
    """
    特徴を取り出す公開のモデルか, その調整の前のモデルかを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        モデルの名前
    kind: str = ""
        READS のキー (空なら, 画像と音のどちらでもよい)

    Returns
    ----------
    public: bool
        特徴を取り出す公開のモデルなら True
    """
    reads = followed(reading, name).get("reads")
    public = reads == kind if kind else reads in READS

    return public


def public_names(reading: Reading, kind: str = "") -> list[str]:
    """
    重みを別に持つ, 特徴を取り出す公開のモデルの名前を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    kind: str = ""
        READS のキー (空なら, 画像と音のどちらも)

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
    画像と音のモデルの呼び方の, 直す所を返す関数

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
        word = READS[kind]
        if call is None or len(call.args) != 1:
            message = (
                f"{word}のモデル {name} には、{name}({CONTENT_NAMES[kind]}) の"
                f"ように、{word}を 1 つだけ渡してください。"
            )
            return message
        given = getattr(call.args[0], "id", None)
        other = CONTENT_NAMES[SOUND if kind == IMAGE else IMAGE]
        if given in reading.texts or data.get(given) == [1] or (
            given == other and given in data
        ):
            message = (
                f"{name} は{word}のモデルなので、{given} は渡せません。渡せるの"
                f"は、{word}のデータか、式で作った{word}だけです。"
            )
            return message

    return ""


def fitting_message(sizes: Shapes, name: str) -> str:
    """
    公開のモデルに渡す値の形が, 読めるものと違うことを伝える関数

    Parameters
    ----------
    sizes: Shapes
        名前ごとの大きさ (データの分析の手順で変わらない形だけから求めたもの)
    name: str
        画像か音のモデルの名前

    Returns
    ----------
    message: str
        直す所の文 (合っているか, 分からなければ空)
    """
    if is_public(sizes.reading, name, SOUND):
        message = sound_message(sizes, name)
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


def fed_names(reading: Reading, kind: str) -> dict[str, str]:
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
    places: dict[str, str]
        E(image) のように名前だけで渡している値の名前から, そのモデルの Hugging
        Face の名前か重みのフォルダ (式で切り出してから渡している画像は, 元の大
        きさを変えると切り出す場所がずれるので入れない)
    """
    places: dict[str, str] = {}
    for name in public_names(reading, kind):
        for tree in [tree for given in passed_trees(reading, name)
                     for tree in given]:
            if isinstance(tree, ast.Name):
                places.setdefault(tree.id,
                                  reading.networks[name]["pretrained"])

    return places


def fitting_steps(
    reading: Reading, kind: str, shape: Optional[list]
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
    place = fed_names(reading, IMAGE).get(CONTENT_NAMES["image"])
    side = image_side(place) if place else 0
    if side and (shape or [])[1:] != [side, side]:
        steps.append({"op": "resize", "width": side, "height": side})

    return steps


def fitting_text(reading: Reading, names: Sequence[str]) -> str:
    """
    データの分析の段階での, 画像と音のそろえ方を伝える文を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    names: Sequence[str]
        式で使うデータの名前

    Returns
    ----------
    text: str
        画面の文 (公開のモデルに渡すデータが無ければ空)
    """
    picture, sound = CONTENT_NAMES["image"], CONTENT_NAMES["audio"]
    sides = {name: image_side(place)
             for name, place in fed_names(reading, IMAGE).items()}
    texts = []
    models = "、".join(public_names(reading, IMAGE))
    if models and picture in names:
        side = sides.get(picture)
        size = f"「画像のリサイズ」で {side} x {side} に、" if side else ""
        texts.append(
            f"公開の画像のモデル {models} に渡せるように、画像は、{size}「"
            f"{COLOR_STEP}」で 3 つの色にそろえてください。値の範囲は学習のコー"
            "ドがモデルに合わせるので、「画素の正規化」と「既製のモデルの画像の"
            "前処理」は足さないでください。"
        )
    models = "、".join(public_names(reading, SOUND))
    if models and sound in names:
        texts.append(
            f"公開の音のモデル {models} に渡せるように、音声は、「リサンプリン"
            f"グ」で {SOUND_RATE:,} Hz に、「チャンネル数の統一」で 1 チャンネ"
            "ルにそろえてください。長さが違う音声があれば、「長さの統一」も足し"
            "てください。「既製のモデルの特徴の抽出」は、学習のコードが行うので"
            "足さないでください。"
        )

    # 画像や音と組にした配列の形は, 手順で変えられない
    texts += [
        f"{name} は、3 x {side} x {side} の形で、値が 0 から 1 の配列にしておい"
        "てください。" for name, side in sides.items()
        if name in names and name != picture
    ]
    texts += [
        f"{name} は、{SOUND_RATE:,} Hz の 1 チャンネルの波形で、値が -1 から 1 "
        "の配列にしておいてください。" for name in fed_names(reading, SOUND)
        if name in names and name != sound
    ]
    text = "".join(texts)

    return text


def kept_text(reading: Reading) -> str:
    """
    公開のモデルの重みを学習で変えるかを伝える文を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    text: str
        画面の文 (画像と音のモデルが無ければ空)
    """
    names = public_names(reading)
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
