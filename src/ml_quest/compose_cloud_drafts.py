# 写真と点群の組から, 写真を渡すと 3D の形 (点の集まり) を出すモデルを作る課題の, 役割
# 「式で組み立てる」の欄に入れる式の例
from typing import NamedTuple

from ml_quest.compose_names import free_name
from ml_quest.compose_set_drafts import MODEL_NAMES, VALUE_NAMES

# 例の名前
CLOUD_KIND = "cloud"


class Clouds(NamedTuple):
    """
    写真から点の集まりを出す式の例に入れる名前

    Attributes
    ----------
    image: str
        写真の, 式で使う名前
    cloud: str
        写真と組にした点群の, 式で使う名前
    names: tuple[str, ...]
        式で使えるデータの名前の全て
    others: tuple[str, ...] = ()
        写真と組にした, ほかの写真 (右の写真など) の名前
    """
    image: str
    cloud: str
    names: tuple[str, ...]
    others: tuple[str, ...] = ()


def cloud_draft(clouds: Clouds) -> dict[str, str]:
    """
    写真から点の集まりを出し, 組の点群と近くする式の例を作る関数

    点の並びの順には意味が無いので, 点ごとの差でなく, 一番近い点との距離で比べる

    Parameters
    ----------
    clouds: Clouds
        名前

    Returns
    ----------
    draft: dict[str, str]
        欄の名前 (compose_lines の FIELDS) から, 例
    """
    cloud, images = clouds.cloud, (clouds.image, *clouds.others)
    given = ", ".join(images)
    told = "、".join(images)
    model, value = [free_name(names, clouds.names)
                    for names in (MODEL_NAMES, VALUE_NAMES)]
    lines = [
        f"# 入れたデータに合わせてあります。{model} は、画像"
        + (f" {told} " if clouds.others else "")
        + f"から、{cloud} と同じ数の点の位置 (x, y, z) を出すモデルです",
        f"{model}: モデル {given} -> {cloud} と同じ",
        f"{value} = {model}({given})"
    ]

    # 写真を見ずに出せる答えより近いかを比べる. 点の並びに意味が無いので, 平均の点
    # 群とは比べず, 平均の写真を渡したときの答えと比べる
    means = ", ".join(f"0 * {image} + mean({image}, dim=0, keepdim=True)"
                      for image in images)
    blind = f"{model}({means})"
    draft = {
        "names": "\n".join(lines),
        "terms": f"# 点の順番には意味が無いので、一番近い点との距離で比べます\n"
                 f"近さ: chamfer({value}, {cloud})",
        "measures": "\n".join([
            f"Chamfer 距離 (小さいほど良い、最良 0): chamfer({value}, {cloud})",
            "どの件にも平均の画像を渡したときの Chamfer 距離: "
            f"chamfer({blind}, {cloud})",
            "ほかの件の形をそのまま答えたときの Chamfer 距離: "
            f"chamfer(roll({cloud}, 1, dim=0), {cloud})"
        ]),
        "uses": f"3D の形: {value}"
    }

    return draft
