# 式で組み立てる課題で, 件と種類の違う相手 (写真の件の音声など) だけにかける, 1 件ごと
# の前処理の下書きと, その案内. 件の側の手順は種類の違う相手にはかからない. 画面では
# 入力データに手順を足せず, 下書きに入れた手順の数だけを変えられるので, 要る手順は全て入れる
from typing import Optional, Sequence

from ml_quest.compose_lines import Reading
from ml_quest.compose_clouds import CLOUD
from ml_quest.compose_names import FILE_WORDS
from ml_quest.compose_photos import LONG_SIDE, shrinking_step, small_sides
from ml_quest.compose_public import (
    IMAGE, READS, SOUND, fitting_steps, public_names
)
from ml_quest.compose_role import data_traits, read_composed, used_data
from ml_quest.compose_rows import source_names
from ml_quest.folder_pairs import mixed_files
from ml_quest.long_sounds import (
    PART_SAMPLES, WAYS, WHOLE_SAMPLES, length_text
)

# 手順ごとの, 何をどうそろえるかの文
STEP_TEXTS = {
    "resample": "「リサンプリング」で {rate:,} Hz に",
    "mix_channels": "「チャンネル数の統一」で {channels} チャンネルに",
    "fix_length": "「長さの統一」で {seconds:g} 秒に",
    "rgb": "「RGB への変換」で 3 つの色に",
    "grayscale": "「グレースケール化」で白黒に",
    "resize": "「画像のリサイズ」で {width:,} x {height:,} に",
    "sample_points": "「点の数の統一」で {points:,} 点に"
}

# 同じ長さの音声が少ないときの, どの長さに合わせたかの文
MIDDLE_TEXT = (
    "長さがほとんどそろっていないので、真ん中の長さに合わせてあります。"
)

# 画像と音声と点群の, 1 件の形の軸の数と, チャンネルか座標の軸の場所と, 書ける数
AXES = {IMAGE: 3, SOUND: 2, CLOUD: 2}
CHANNELS = {IMAGE: (0, (1, 3)), SOUND: (0, (1, 2)), CLOUD: (1, (3,))}


def partner_steps(
    problem: dict, reading: Reading, names: Sequence[str]
) -> dict[str, list[dict]]:
    """
    件と種類の違う相手ごとに, その入力データだけにかける手順の下書きを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (式に直す所の無いもの)
    reading: Reading
        読んだ行
    names: Sequence[str]
        式で使うデータの名前

    Returns
    ----------
    steps: dict[str, list[dict]]
        式で使う名前から, ML-EDA の手順 (読み込みが付けた手順, 公開のモデルに渡せる
        形にする手順, 形をそろえるか小さくする手順の順. どれも要らなければ空)
    """
    traits, steps = data_traits(problem), {}
    for name, kind in mixed_files(problem, list(names)).items():
        trait = traits[name]
        fitted = fitting_steps(
            reading, kind, None if "uneven" in trait else trait["shape"],
            [name, *(row for row, item in reading.rows.items()
                     if item.get("data") == name)]
        )
        written = written_shape(problem, reading, name)
        if kind == SOUND:
            shaped = sound_steps(trait, written, fitted)
        elif kind == CLOUD:
            shaped = cloud_steps(trait, written)
        elif written not in (None, trait["shape"]) or "uneven" in trait:
            shaped = picture_steps(trait, written)
        else:
            shrinking = shrinking_step(problem)
            shaped = [shrinking] if shrinking else []
        changed = {step["op"] for step in fitted}
        steps[name] = [
            *trait.get("steps", []), *fitted,
            *(step for step in shaped if step["op"] not in changed)
        ]

    return steps


def sound_steps(
    trait: dict, written: Optional[list[int]], fitted: list[dict]
) -> list[dict]:
    """
    音声の相手の周波数, チャンネルの数, 長さをそろえ, 長い音声を短くする手順を返す関数

    Parameters
    ----------
    trait: dict
        形の記録
    written: Optional[list[int]]
        モデルの行に書いた形 (無ければ None)
    fitted: list[dict]
        公開のモデルに渡せる形にする手順

    Returns
    ----------
    steps: list[dict]
        ML-EDA の手順 (そろっていて, モデルの行に書いた形とも合い, 長くもなければ空)
    """
    rate, shape = trait["rate"], trait["shape"]
    target = written or shape
    seconds = None if written else long_seconds(trait)
    steps = [{"op": "resample", "rate": rate}] if trait.get("rates") else []
    if steps or "uneven" in trait or target != shape:
        steps.append({"op": "mix_channels", "channels": target[0]})
        # モデルの行に書いた長さは, 周波数をそろえた後の数
        after = next((step["rate"] for step in fitted
                      if step["op"] == "resample"), rate)
        seconds = seconds or even_seconds(
            target[1], after if written else rate
        )
    if seconds is not None:
        steps.append({"op": "fix_length", "seconds": seconds})

    return steps


def even_seconds(count: int, rate: int) -> float:
    """
    サンプルの数を, 同じ数に戻せる短い小数の秒数にする関数

    Parameters
    ----------
    count: int
        1 件のサンプルの数
    rate: int
        サンプリング周波数

    Returns
    ----------
    seconds: float
        秒数 (「長さの統一」は, 秒数と周波数の積を四捨五入する)
    """
    exact = count / rate
    seconds = next((
        short for short in (round(exact, digits) for digits in range(1, 9))
        if int(short * rate + 0.5) == count
    ), exact)

    return seconds


def cloud_steps(trait: dict, written: Optional[list[int]]) -> list[dict]:
    """
    点群の相手の, 点の数をそろえる手順を返す関数

    Parameters
    ----------
    trait: dict
        形の記録
    written: Optional[list[int]]
        モデルの行に書いた形 (無ければ None)

    Returns
    ----------
    steps: list[dict]
        ML-EDA の手順 (点の数がそろっていて, 多すぎず, モデルの行に書いた数とも合え
        ば空)
    """
    count, *_ = written or drafted_shape(trait)
    needed = "points" in trait or "uneven" in trait or (
        count != trait["shape"][0]
    )
    steps = [{"op": "sample_points", "points": count}] if needed else []

    return steps


def picture_steps(
    trait: dict, written: Optional[list[int]]
) -> list[dict]:
    """
    画像の相手の大きさと色の形式を, そろえる手順を返す関数

    Parameters
    ----------
    trait: dict
        形の記録 (uneven があるか, モデルの行に書いた形と違うもの)
    written: Optional[list[int]]
        モデルの行に書いた形 (無ければ None)

    Returns
    ----------
    steps: list[dict]
        ML-EDA の手順. 大きさを書いていない大きい写真は, 小さくしてそろえる
    """
    shape = written or drafted_shape(trait)
    # 元の数で使う深度の画像は, 色の形式を変えない
    color = None if trait.get("steps") else (
        {3: "rgb", 1: "grayscale"}.get(shape[0])
    )
    steps: list[dict] = [{"op": color}] if color else []
    steps.append({"op": "resize", "width": shape[2], "height": shape[1]})

    return steps


def drafted_shape(trait: dict) -> list[int]:
    """
    モデルの行に大きさを書いていない相手を, 下書きの手順でそろえた後の形を返す関数

    Parameters
    ----------
    trait: dict
        形の記録

    Returns
    ----------
    shape: list[int]
        1 件の形. 大きさのそろわない大きい写真は小さくし, 長い音声は短くし, 点の数の
        そろわない点群は ML-EDA が決めた数にする (公開のモデルに渡せる形にする手順は
        数えない)
    """
    if trait["kind"] == CLOUD:
        shape = [trait.get("points", trait["shape"][0]), *trait["shape"][1:]]
        return shape
    channels, *sides = trait["shape"]
    if trait["kind"] == SOUND:
        seconds = long_seconds(trait)
        sides = sides if seconds is None else [int(seconds * trait["rate"])]
    elif "uneven" in trait and max(sides) > LONG_SIDE:
        sides = small_sides(sides)
    shape = [channels, *sides]

    return shape


def written_shape(
    problem: dict, reading: Reading, name: str
) -> Optional[list[int]]:
    """
    モデルの行に数で書いた, 相手の 1 件の形を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (式に直す所の無いもの)
    reading: Reading
        読んだ行
    name: str
        データの名前

    Returns
    ----------
    shape: Optional[list[int]]
        そのデータを受け取る所の形. 書いていなければ, そのデータと比べる値を出す所
        の形 (どちらも無いか, 下書きの形のままで式に合うなら None)
    """
    ports = [port for network in reading.networks.values()
             for port in network.get("inputs", {}).values()]
    kind = data_traits(problem)[name]["kind"]
    taken = [port["shape"] for port in ports
             if port.get("data") == name and is_whole(port, kind)]
    shape = taken[0] if taken else compared_shape(problem, reading, {
        name: drafted_shape(data_traits(problem)[name])
    }, kind)

    return shape


def is_whole(port: dict, kind: str) -> bool:
    """
    モデルが受け取るか出すところの大きさが, 1 件の画像か音声か点群の形に見えるかを返
    す関数

    Parameters
    ----------
    port: dict
        受け取るか出すところの記録
    kind: str
        種類 (AXES のキー)

    Returns
    ----------
    whole: bool
        軸の数と, チャンネルか座標の数が合えば True
    """
    shape, (place, counts) = port.get("shape") or [], CHANNELS[kind]
    whole = len(shape) == AXES[kind] and shape[place] in counts

    return whole


def compared_shape(
    problem: dict, reading: Reading, drafts: dict[str, list[int]], kind: str,
    parts: Sequence[str] = ("outputs",)
) -> Optional[list[int]]:
    """
    モデルの行に書いた形のうち, データをその形にすると式に合うものを返す関数

    潜在変数にも, 音声や画像と同じ軸の数の形を書けるので, 形の見た目だけでは決めない.
    下書きの形, 今の形, 書いた形の順に試し, 直す所の一番少ないものにする

    Parameters
    ----------
    problem: dict
        問題の設定 (式に直す所の無いもの)
    reading: Reading
        読んだ行
    drafts: dict[str, list[int]]
        一緒に形を変えるデータの名前から, 下書きの形 (初めのデータの形を返す)
    kind: str
        データの種類 (AXES のキー)
    parts: Sequence[str] = ("outputs",)
        書いた形を探す所 (モデルの inputs と outputs)

    Returns
    ----------
    shape: Optional[list[int]]
        形 (下書きの形のままで合うか, どの形にしても合わなければ None)
    """
    traits, (name, *others) = data_traits(problem), drafts
    ports = [port for network in reading.networks.values()
             for part in parts for port in network.get(part, {}).values()]
    found, own = [port["shape"] for port in ports if is_whole(port, kind)], (
        drafts[name]
    )
    if kind == "pointcloud" and others:
        # 点ごとの値を受け取るか出す所に書いた数も, 点の数かもしれない
        found += [[port["shape"][0], *own[1:]] for port in ports
                  if len(port.get("shape") or []) == AXES[kind]]

    # チャンネルの数は, 式に合うなら変えない
    shapes = [own, traits[name]["shape"]]
    for shape in found:
        shapes += [[own[0], *shape[1:]] if kind != "pointcloud" else shape,
                   shape]
    shapes = [shape for index, shape in enumerate(shapes)
              if shape not in shapes[:index]]
    counts = []
    for shape in shapes if len(shapes) > 1 else []:
        changed = read_composed(shaped_problem(problem, {
            name: shape, **{other: shape_alike(kind, drafts[other], shape)
                            for other in others}
        }))
        counts.append(len(changed.faults) + len(changed.unfit))
    best = counts.index(min(counts)) if counts else 0
    shape = shapes[best] if best else None

    return shape


def shape_alike(
    kind: str, draft: list[int], shape: Sequence[int]
) -> list[int]:
    """
    件の側を決めた形にしたときの, 一緒に形を変えるデータの形を返す関数

    Parameters
    ----------
    kind: str
        件の種類
    draft: list[int]
        一緒に形を変えるデータの, 今の形
    shape: Sequence[int]
        件の側の, 決めた形

    Returns
    ----------
    alike: list[int]
        画像と音声ではチャンネルの数, 点群では 1 点の値の数だけを残し, ほかを決めた形
        にそろえたもの
    """
    alike = [shape[0], *draft[1:]] if kind == "pointcloud" else [
        *draft[:1 - len(shape)], *shape[1:]
    ]

    return alike


def shaped_problem(problem: dict, shapes: dict[str, list[int]]) -> dict:
    """
    件か相手の 1 件の形を変えた後の, 問題の設定を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定
    shapes: dict[str, list[int]]
        データの名前から, 変えた後の形

    Returns
    ----------
    changed: dict
        1 件の形の記録だけを変えた問題の設定 (元の辞書は変えない). 変えた記録には
        fitted (True) を付け, そろっていないことの記録は除く
    """
    traits = dict(problem["data"]["shapes"])
    for name, shape in shapes.items():
        traits[name] = {**{key: value for key, value in traits[name].items()
                           if key not in ("uneven", "rates")},
                        "shape": shape, "fitted": True}
    changed = {**problem, "data": {**problem["data"], "shapes": traits}}

    return changed


def long_seconds(trait: dict) -> Optional[float]:
    """
    そのままではメモリが足りなくなる長い音声の相手を, 何秒にするかを返す関数

    Parameters
    ----------
    trait: dict
        形の記録

    Returns
    ----------
    seconds: Optional[float]
        長い録音を件にしたときの区間と同じ秒数 (長くなければ None)
    """
    seconds = None if trait["shape"][-1] <= WHOLE_SAMPLES else next(
        (way for way in WAYS if way * trait["rate"] <= PART_SAMPLES), WAYS[-1]
    )

    return seconds


def points_reason(trait: dict) -> str:
    """
    点群の相手の点の数を, なぜその数にそろえるかの文を作る関数

    Parameters
    ----------
    trait: dict
        形の記録

    Returns
    ----------
    text: str
        理由と, 数を変えた方がよい課題
    """
    reason = "点の数が件ごとに違うので、" if "uneven" in trait else (
        "位置が数でない点を除くので、" if "lost" in trait else
        "点が多いと、近さの計算に時間がかかるので、"
    )
    text = (
        f"{reason}ほとんどの件で同じ点を重ねずに済む数にしてあります。細かい形ま"
        "で比べる課題なら、点の数を大きくしてください。"
    )

    return text


def fitted_partners(problem: dict) -> dict:
    """
    種類の違う相手の形を, 下書きの手順でそろえた後の形にした問題の設定を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    fitted: dict
        問題の設定 (種類の違う相手が無いか, 式に直す所があれば, 渡したもの)
    """
    traits, fitted = data_traits(problem), problem
    if not mixed_files(problem, [*traits]):
        return fitted
    reading = read_composed(problem)
    if reading.faults:
        return fitted
    names = source_names(reading.rows, used_data(problem, reading))
    for name in mixed_files(problem, names):
        shape = written_shape(problem, reading, name) or (
            drafted_shape(traits[name])
        )
        fitted = shaped_problem(fitted, {name: shape})

    return fitted


def partners_text(
    problem: dict, reading: Reading, names: Sequence[str]
) -> str:
    """
    件と種類の違う相手をそろえる手順を, 下書きに入れたことを伝える文を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (式に直す所の無いもの)
    reading: Reading
        読んだ行
    names: Sequence[str]
        式で使うデータの名前

    Returns
    ----------
    text: str
        画面の文 (大きい写真を縮める手順は photos_text が伝える. ほかの手順が無けれ
        ば空)
    """
    traits, texts = data_traits(problem), []
    shrinking = shrinking_step(problem)
    for name, steps in partner_steps(problem, reading, names).items():
        trait = traits[name]
        kind, told = trait["kind"], [*trait.get("steps", []), shrinking]
        models = public_names(reading, kind)
        written = written_shape(problem, reading, name)
        shown = [STEP_TEXTS[step["op"]].format(**step) for step in steps
                 if step not in told]
        if not shown:
            continue
        reasons = []
        if models:
            reasons.append(f"公開の{READS[kind]}のモデル {'、'.join(models)} に"
                           "渡せる形です。")
        if written:
            reasons.append("モデルの行に書いた大きさに合わせてあります。手順の数"
                           "を変えるときは、その行も合わせてください。")
        elif kind == CLOUD:
            reasons.append(points_reason(trait))
        elif "scattered" in trait:
            reasons.append(MIDDLE_TEXT)
        elif "uneven" in trait or trait.get("rates"):
            reasons.append("件ごとに違うので、一番多い形に合わせてあります。")
        if kind == SOUND and not written and long_seconds(trait):
            seconds = trait["shape"][-1] / trait["rate"]
            reasons.append(
                f"元の音声は {length_text(seconds)}と長く、そのままでは 1 件でも"
                "メモリが足りなくなることがあるので、始めの所だけを使います。長い"
                "音が要る課題なら、秒数を大きくしてください。"
            )
        texts.append(
            f"組にした{FILE_WORDS[kind]} {name} は、{'、'.join(shown)}そろえま"
            "す。この手順は、データの分析の「書き出す入力データ」の下書きに入れてありま"
            f"す。{''.join(reasons)}"
        )
    text = "".join(texts)

    return text
