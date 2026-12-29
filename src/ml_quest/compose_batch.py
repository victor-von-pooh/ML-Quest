# 役割「式で組み立てる」の課題で, 公開のモデルの計算がメモリを多く使うときに, 1 回に
# 渡す件数を 1 件の大きさから少なく決める部分. 学習するモデルが作った画像を公開の
# モデルに通すときと, 公開のモデルの重みも学習するときは, 途中の値を全て残すので,
# 何件も渡すとメモリが足りなくなる. 重みを変えずに特徴を求めるだけなら, 公開のモ
# デルの部品が何件かずつに分けて計算するので, 件数を減らさなくてよい
import math
from typing import Mapping, NamedTuple, Optional

from ml_quest.compose_draws import Draws
from ml_quest.compose_lines import Reading
from ml_quest.compose_making import calls_in
from ml_quest.compose_public import (
    IMAGE, SOUND, SOUND_RATE, TEXT, image_side, is_public, latent_size,
    own_sides
)
from ml_quest.compose_shapes import followed
from ml_quest.formula_syntax import parse_formula

# 公開のモデルに 1 回に通す量の上限 (VAE と画像の特徴のモデルは画素の数, 音のモデ
# ルは音の値の数). モデルだけを 3 GB のメモリで動かせる量の, 半分ほど. 残りは, 学
# 習するモデルが使う. VAE は TAESD の 256 x 256, 画像の特徴のモデルは
# dinov2-small の 224 x 224, 音のモデルは distilhubert の 1 秒の音で測った. LoRA を
# 足したモデルに入れた画像を渡すときは, 途中の値を計算し直して残さないので, 多く
# 渡せる
LATENT_PART, TUNED_IMAGE = "part", "tuned"
AMOUNTS = {
    LATENT_PART: 4 * 256 ** 2, IMAGE: 8 * 224 ** 2, TUNED_IMAGE: 16 * 224 ** 2,
    SOUND: 16 * SOUND_RATE
}

# 音の長さが分からないときの, 1 件の長さ (秒)
SECONDS = 4

# 件どうしを比べる式で学びにくくなることを伝える件数の上限
FEW = 4

# 1 回に渡せる件数を増やす方法 (config のコメントと README では, 読点を替える)
SMALLER = {
    SOUND: "データの分析で音を短く切る", LATENT_PART: "データの分析で画像を小さくする",
    IMAGE: "モデル $model を小さい画像を読むモデルに替える"
}
FIXED = "モデル $model の行の LoRA を外して重みを固定する"


class Limit(NamedTuple):
    # 1 回に渡す件数, その件数に決めたモデルの名前, 件数を増やす方法, 公開のモデルでな
    # く, 学習するモデルが丸ごと計算する 1 件が大きいからか
    count: int
    model: str
    ways: str
    whole: bool = False


def batch_limit(
    reading: Reading, traits: Mapping[str, Mapping], usual: int
) -> Optional[Limit]:
    """
    公開のモデルに通す量から, 1 回に渡す件数を決める関数

    学習で変わる値を通すか, 公開のモデルの重みも学習するときだけ数える

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    traits: Mapping[str, Mapping]
        データの名前から, データを入れたときの形の記録
    usual: int
        ほかの課題の件数

    Returns
    ----------
    limit: Optional[Limit]
        件数と, そう決めたモデル (usual のままでよければ None)
    """
    draws = Draws(reading, {})
    learned = {*reading.unknowns, *(
        name for name in reading.models if not is_public(reading, name)
    )}
    terms = [parse_formula(item["formula"], reading.models, mixed=True)
             for item in reading.terms.values()]
    limits = []
    for call in calls_in(draws, terms):
        if not is_public(reading, call.model):
            continue
        network = followed(reading, call.model)
        kind = LATENT_PART if LATENT_PART in network else network["reads"]
        made = any(draws.used(value) & learned for value in call.inputs)
        tuned = bool(reading.models[call.model].get("lora"))
        if (made or tuned) and kind != TEXT:
            amount = AMOUNTS[
                TUNED_IMAGE if kind == IMAGE and not made else kind
            ]
            size = item_size(reading, call.model, traits)
            # 学習で変わる値を通すなら, 重みを固定しても多くは渡せない
            ways = [SMALLER[kind], *([] if made else [FIXED])]
            limits.append(Limit(
                max(amount // size, 1), call.model,
                "か、".join(ways).replace("$model", call.model)
            ))
    limit = min(limits, default=None)
    if limit is not None and limit.count >= usual:
        limit = None

    return limit


def item_size(
    reading: Reading, name: str, traits: Mapping[str, Mapping]
) -> int:
    """
    公開のモデルに通す 1 件の, 画素か音の値の数を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        公開のモデルの名前
    traits: Mapping[str, Mapping]
        データの名前から, データを入れたときの形の記録

    Returns
    ----------
    size: int
        数 (入れたデータの中で一番大きい画像か音のもの)
    """
    network = followed(reading, name)
    shapes = [shape for trait in traits.values()
              for shape in [trait.get("shape"), *trait.get("uneven", [])]
              if shape]
    if network["reads"] == SOUND:
        # 組にした波形は, チャンネルの軸の無いこともある
        size = max((shape[-1] for shape in shapes if len(shape) < 3),
                   default=0)
        size = size if size > 1 else SECONDS * SOUND_RATE
    elif LATENT_PART in network:
        # データの分析の手順の下書きが, VAE の読める大きさにそろえる
        pictures = [shape for shape in shapes if len(shape) == 3]
        size = max(math.prod(latent_size(shape))
                   for shape in pictures or [None])
    else:
        side = own_sides(reading).get(name, image_side(network["pretrained"]))
        size = side ** 2

    return size
