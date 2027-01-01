# 式で組み立てる課題の画像, 音声, 点群のうち, 形が 1 件ごとに違うデータの記録. どの形に
# そろえるかと, そろえると何件が変わるかを, データを読み直さずに決められるように, デー
# タを入れたときに, 一番多い形と, 形ごとの件の数を残す
from collections import Counter
from typing import Any, Iterable, Optional, Sequence

import pandas as pd

from ml_quest.compose_clouds import CLOUD, even_count
from ml_quest.compose_lines import Reading
from ml_quest.compose_names import CONTENT_NAMES
from ml_quest.compose_public import IMAGE, SOUND
from ml_quest.compose_role import data_traits, is_composed
from ml_quest.content_shapes import FIXED_SIZES, SIZE_COLUMNS
from ml_quest.mixed_pairs import drafted_shape
from ml_quest.problem import content_kind_of

# 焦点距離と主点の, ML-EDA が付ける入力データの名前. 元の写真の画素の位置で書かれている
LENS = "camera_intrinsics"

# 形の種類がこれより多ければ, 形ごとの件の数を残さず, 下書きのそろえ方で変わる件の数
# だけを残す (問題の設定が長くなりすぎるため)
MOST_FORMS = 20

# 一番多い長さの音声が全体のこの数分の 1 に満たなければ, たまたま同じ長さになったとみ
# る. 100 件の録音では, ほとんどの場合, 2, 3 件の長さが同じになる. 決めた長さで区切っ
# たデータでは, もっと多くの件がそろう. ML-EDA の, 組にした音声の下書きと同じ
COMMON_PART = 4

# 縦横の比がこの割合より違う画像は, そろえると形がゆがむとみなす
BENT_RATE = 0.02


def with_forms(data: Any, shapes: Optional[dict]) -> Optional[dict]:
    """
    1 件の形の記録に, 件ごとに形の違うデータを, どの形にそろえるかを決める値を足す関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data
    shapes: Optional[dict]
        1 件の形の記録 (content_shapes の結果)

    Returns
    ----------
    traits: Optional[dict]
        形か周波数のそろわない画像, 音声, 点群に, shape (一番多い形. 数が同じなら先の
        件の形. 同じ長さの音声が少なければ, 真ん中の長さ), forms (形ごとの件の数. 種
        類が多ければ, 代わりに下書きのそろえ方で変わる件の数 changes) を足した記録.
        同じ形の件が 1 組も無い画像と点群と, 真ん中の長さにする音声には, scattered
        (True) も足す. 音声には rate (一番多い周波数) と, 周波数の違う件があれば
        rates (その件の数) も足す. 件と同じ種類の相手には shape と, 件とは大きさ (音
        声では周波数かチャンネルの数) が別なら apart (True) を足す. 全てそろっていれ
        ば, 渡したもの
    """
    name, source = CONTENT_NAMES.get(data.kind), data.source or {}
    trait = (shapes or {}).get(name, {})
    columns = [*SIZE_COLUMNS.get(data.kind, ()), *(
        ["sample_rate"] if data.kind == SOUND else []
    )]
    if not columns or not {"shape", "uneven"} & {*trait} or (
        {"whole", "camera"} & {*trait}
    ) or not {*columns} <= {*data.frame.columns}:
        return shapes

    # 読めなかった件は, 列が欠けている
    frame = data.frame.dropna(subset=columns)
    forms = counted_forms(frame, columns)
    own, traits = common_form(data.kind, forms), dict(shapes or {})
    records = {item["column"]: item
               for item in source.get("paired_files") or []}
    pairs = {label: item for label, item in traits.items()
             if item.get("column") in records and "main_kind" not in item}
    odd = "uneven" in trait or "rates" in own
    if odd:
        traits[name] = {**trait, **own, "uneven": trait.get("uneven", [
            own["shape"]
        ])}
        if data.kind != SOUND and len(forms) > 1 and forms[0][1] == 1:
            traits[name]["scattered"] = True
        if len(forms) <= MOST_FORMS:
            traits[name]["forms"] = [[*form, count] for form, count in forms]
        else:
            draft = {**traits[name], "kind": data.kind}
            traits[name]["changes"] = form_changes(
                data.kind, forms, default_shape(draft), own.get("rate")
            )
    for label, item in pairs.items():
        # 相手の無い件を除いて, 件の側と比べる
        record, shown = records[item["column"]], common_form(
            data.kind, counted_forms(
                frame.dropna(subset=[item["column"]]), columns
            )
        )
        apart = (record["rate"], record["shape"][0]) != (
            shown["rate"], shown["shape"][0]
        ) if data.kind == SOUND else (
            [*record["shape"][1:]] != shown["shape"][1:]
        )
        if not odd and "uneven" not in item and (
            apart or not record.get("rates")
        ):
            continue
        traits[label] = {
            **item, "shape": [3 if {"op": "rgb"} in item.get("steps", [])
                              else record["shape"][0], *record["shape"][1:]],
            **({"apart": True} if apart else {}),
            **({"rate": record["rate"]} if data.kind == SOUND else {}),
            **({"rates": record["rates"]}
               if record.get("rates") and not apart else {})
        }
        if data.kind == SOUND:
            traits[name].setdefault("rate", own["rate"])

    return traits


def counted_forms(
    frame: pd.DataFrame, columns: Sequence[str]
) -> list[tuple[tuple[int, ...], int]]:
    """
    形ごとの件の数を, 多い順に数える関数

    Parameters
    ----------
    frame: pd.DataFrame
        1 行が 1 件の一覧の表 (読めた件だけ)
    columns: Sequence[str]
        形の軸の列 (音声では, 後ろに周波数)

    Returns
    ----------
    forms: list[tuple[tuple[int, ...], int]]
        形と件の数 (数が同じなら, 先に出た件の形が先)
    """
    rows = zip(*(frame[column].astype(int).tolist() for column in columns))
    forms = Counter(rows).most_common()

    return forms


def common_form(kind: str, forms: list[tuple[tuple[int, ...], int]]) -> dict:
    """
    一番多い形を返す関数

    Parameters
    ----------
    kind: str
        データの種類
    forms: list[tuple[tuple[int, ...], int]]
        形と件の数 (counted_forms の結果)

    Returns
    ----------
    form: dict
        shape. 音声では rate と, 周波数の違う件があれば rates も (形は, 一番多い周波数
        にそろえた後の長さで比べる). 同じ長さの音声が少なければ, 真ん中の長さにして
        scattered (True) も
    """
    form: dict[str, Any] = {}
    if kind == SOUND:
        rates: Counter = Counter()
        for (*_, rate), count in forms:
            rates[rate] += count
        common, held = rates.most_common(1)[0]
        lengths: Counter = Counter()
        for (channels, frames, rate), count in forms:
            lengths[channels, resampled(frames, rate, common)] += count
        lost, (shape, scattered) = rates.total() - held, sound_form(lengths)
        if {channels for channels, _ in lengths} - {1, shape[0]}:
            # 4 チャンネルから 2 チャンネルのように, 混ぜ方の決まらない数がある
            shape[0] = 1
        form = {"shape": shape, "rate": common,
                **({"rates": lost} if lost else {}),
                **({"scattered": True} if scattered else {})}
    else:
        sizes = [size for size, _ in forms]
        channels = {size[0] for size in sizes}
        shape = [*sizes[0], *FIXED_SIZES.get(kind, ())]
        if kind == IMAGE and len(channels) > 1:
            # 透明度のある画像も混ざるなら, 透明度を除いてそろえる
            shape[0] = 1 if shape[0] < 3 else 3
        form = {"shape": shape}

    return form


def sound_form(forms: Counter) -> tuple[list[int], bool]:
    """
    長さのそろわない音声を, どの形にそろえるかを決める関数

    録音の長さはほとんどそろわないので, 先頭の件や, たまたま同じ長さになった 2, 3 件に
    合わせると, それが短いだけで全ての件の終わりを切る. ML-EDA の, 組にした音声の下書き
    と同じ決め方

    Parameters
    ----------
    forms: Counter
        チャンネルの数と, 周波数をそろえた後のサンプルの数の組ごとの件の数

    Returns
    ----------
    form: tuple[list[int], bool]
        チャンネルの数とサンプルの数と, 真ん中の長さにしたか (一番多い長さが 1 件だけ
        か, 全体の 1 / COMMON_PART に満たないとき. 件の数が偶数なら, 真ん中の 2 つの長
        い方で, チャンネルは一番多い数)
    """
    channels: Counter = Counter()
    lengths: Counter = Counter()
    for (channel, length), count in forms.items():
        channels[channel] += count
        lengths[length] += count
    total, (length, most) = forms.total(), lengths.most_common(1)[0]
    scattered = total > 1 and (most == 1 or most * COMMON_PART < total)
    if scattered:
        length = sorted(lengths.elements())[total // 2]
    shape, count = forms.most_common(1)[0]
    if scattered or count == 1:
        shape = channels.most_common(1)[0][0], length
    form = [*shape], scattered

    return form


def resampled(frames: int, rate: int, target: int) -> int:
    """
    周波数を変えた後の, サンプルの数を返す関数

    Parameters
    ----------
    frames: int
        元のサンプルの数
    rate: int
        元の周波数
    target: int
        変えた後の周波数

    Returns
    ----------
    count: int
        サンプルの数 (端数は切り上げ. ML-EDA の「リサンプリング」と同じ)
    """
    count = -(-frames * target // rate)

    return count


def default_shape(trait: dict) -> list[int]:
    """
    モデルの行に形を書いていない件を, 下書きの手順でそろえた後の形を返す関数

    Parameters
    ----------
    trait: dict
        形の記録 (kind と shape のあるもの)

    Returns
    ----------
    shape: list[int]
        1 件の形 (大きい画像を縮めるかは, 式で決まるので数えない)
    """
    if trait["kind"] == CLOUD:
        shape = [even_count(Reading(), trait), *trait["shape"][1:]]
    elif trait["kind"] == SOUND:
        shape = drafted_shape(trait)
    else:
        shape = trait["shape"]

    return shape


def form_changes(
    kind: str, forms: Iterable[tuple[Sequence[int], int]], shape: list[int],
    rate: Optional[int]
) -> dict[str, int]:
    """
    そろえると変わる件の数を数える関数

    Parameters
    ----------
    kind: str
        データの種類
    forms: Iterable[tuple[Sequence[int], int]]
        形と件の数
    shape: list[int]
        そろえた後の形
    rate: Optional[int]
        音声の, そろえた後の周波数

    Returns
    ----------
    changes: dict[str, int]
        画像では changed (大きさの変わる件) と bent (そのうち縦横の比の変わる件), 音
        声と点群では cut (余りを使わない件) と filled (足りない所を足す件)
    """
    counts: Counter = Counter()
    for form, count in forms:
        if kind == IMAGE:
            counts["changed"] += count * ([*form[1:]] != shape[1:])
            counts["bent"] += count * (abs(
                form[1] * shape[2] / (form[2] * shape[1]) - 1
            ) > BENT_RATE)
            continue
        size, wanted = (resampled(form[1], form[2], rate), shape[1]) if (
            kind == SOUND
        ) else (form[0], shape[0])
        counts["cut"] += count * (size > wanted)
        counts["filled"] += count * (size < wanted)
    changes = {key: count for key, count in counts.items() if count}

    return changes


def is_uneven(trait: dict) -> bool:
    """
    件ごとに形か周波数が違うデータの記録かを返す関数

    Parameters
    ----------
    trait: dict
        形の記録

    Returns
    ----------
    uneven: bool
        違えば True
    """
    uneven = bool({"uneven", "rates"} & {*trait})

    return uneven


def is_drafted(problem: dict, columns: list[str]) -> bool:
    """
    組の相手をそろえる手順が, 書き出しの手順の下書きに入るかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    columns: list[str]
        相手の場所を持つ列

    Returns
    ----------
    drafted: bool
        入るなら True (件と同じ種類の相手では, 形をそろえる値を記録した, 件ごとに形の
        違うデータを, 式で組み立てる課題で使うときだけ)
    """
    traits, composed = data_traits(problem), is_composed(problem)
    own = traits.get(CONTENT_NAMES.get(content_kind_of(problem)), {})
    drafted = any(
        "main_kind" in trait or composed and "shape" in trait and (
            is_uneven(trait) or is_uneven(own) and "shape" in own
        ) for trait in traits.values() if trait.get("column") in columns
    )

    return drafted


def uses_lens(problem: dict, names: Iterable[str]) -> bool:
    """
    写真の大きさを変えると合わなくなる, カメラの値を使うかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    names: Iterable[str]
        式で使うデータの名前

    Returns
    ----------
    used: bool
        焦点距離と主点を使うなら True (光線の向きを, 画素の位置から計算する)
    """
    traits = data_traits(problem)
    used = any(traits.get(name, {}).get("material") == LENS
               for name in names)

    return used
