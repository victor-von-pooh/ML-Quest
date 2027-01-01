# 式で組み立てる課題で, 件の側の画像, 音声, 点群の形が 1 件ごとに違うときに, 1 つの形に
# そろえる, 1 件ごとの前処理の下書きと, その案内. 種類の違う相手 (写真の件の音声など)
# と同じ決め方にする. 件と同じ種類の相手 (ぼけた写真ときれいな写真など) は, 件の側と
# 一緒にそろえる. 本物の写真や録音はそろっていない方が普通なので, 手順が無いと, 書き出
# しで必ず止まる
import copy
from typing import NamedTuple, Optional

from ml_quest.compose_clouds import even_count
from ml_quest.compose_lines import Reading
from ml_quest.compose_names import CONTENT_NAMES, FILE_WORDS
from ml_quest.compose_photos import shrinking_step
from ml_quest.compose_public import (
    IMAGE, READS, SOUND, fitting_steps, public_names
)
from ml_quest.compose_role import data_traits, read_composed, used_data
from ml_quest.compose_rows import source_names
from ml_quest.folder_pairs import paired_files
from ml_quest.item_forms import CLOUD, form_changes, is_uneven, uses_lens
from ml_quest.long_sounds import length_text
from ml_quest.mixed_pairs import (
    AXES, MIDDLE_TEXT, STEP_TEXTS, compared_shape, drafted_shape, is_whole,
    long_seconds, picture_steps, shape_alike, shaped_problem, sound_steps
)
from ml_quest.problem import content_kind_of

# そろえると件がどう変わるかの文. 件の数が分からなければ, 2 つ目の文にする
CHANGE_TEXTS = {
    IMAGE: (
        ("changed", "大きさの違う {count:,} 件を伸び縮みさせます。"),
        ("bent", "縦横の比が違う {count:,} 件は、形がゆがみます。"),
    ),
    SOUND: (
        ("cut", "長い {count:,} 件は、終わりを切ります。"),
        ("filled", "短い {count:,} 件は、足りない所を無音にします。"),
    ),
    CLOUD: (
        ("cut", "点の多い {count:,} 件は、選んだ点だけを使います。"),
        ("filled", "点の少ない {count:,} 件は、同じ点を重ねて使います。"),
    )
}

# 種類ごとの, 先頭の軸と, ほかの軸の呼び方
UNEVEN_WORDS = {IMAGE: ("色の形式", "大きさ"),
                SOUND: ("チャンネルの数", "長さ")}
UNCOUNTED_TEXTS = {
    IMAGE: "大きさの違う画像は伸び縮みさせるので、縦横の比が違えば形がゆがみます。",
    SOUND: "長い音声は終わりを切り、短い音声は足りない所を無音にします。",
    CLOUD: "点の多い点群は選んだ点だけを使い、少ない点群は同じ点を重ねて使います。"
}
LARGE_TEXT = (
    "元の画像は {before} と大きいので、縮めてあります。細かい所を見分ける課題なら、"
    "「画像のリサイズ」の幅と高さを大きくしてください。写真の大きさを変えると、1 回"
    "に渡す件数も、学習の始めに自動で変わります。"
)
LONG_TEXT = (
    "元の音声は {length}と長く、そのままでは 1 件でもメモリが足りなくなることがある"
    "ので、始めの所だけを使います。長い音が要る課題なら、秒数を大きくしてください。"
)
CLOUD_TEXT = (
    "細かい形まで比べる課題なら、「点の数の統一」の点の数を大きくしてください。"
)


class ItemFit(NamedTuple):
    # 件の側にかける手順
    steps: list[dict]

    # 式で使う名前から, そろえた後の形 (件の側と, 同じ種類の相手)
    shapes: dict[str, list[int]]

    # 件の側とは別の大きさにそろえる, 同じ種類の相手の手順
    apart: dict[str, list[dict]]

    # モデルの行に書いた形に合わせたか
    written: bool


def item_fit(problem: dict) -> Optional[ItemFit]:
    """
    件の側と同じ種類の相手を, 1 つの形にそろえる手順の下書きを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    fit: Optional[ItemFit]
        手順とそろえた後の形 (全てそろっているか, 式に直す所があるか, 形をそろえる値
        の無い前の記録か, 写真の大きさを変えると合わなくなる値を使うなら None)
    """
    kind, traits = content_kind_of(problem), data_traits(problem)
    name = CONTENT_NAMES.get(kind)
    if kind not in AXES or "shape" not in traits.get(name, {}):
        return None
    reading = read_composed(problem)
    used = [] if reading.faults else source_names(
        reading.rows, used_data(problem, reading)
    )
    group = {item: {**traits[item], "kind": kind}
             for item in (name, *paired_files(problem, used))}
    if reading.faults or uses_lens(problem, used) or (
        not any(map(is_uneven, group.values()))
    ) or any("shape" not in trait for trait in group.values()):
        return None
    if kind == CLOUD:
        fit = cloud_fit(problem, reading, group)
    else:
        fit = (sound_fit if kind == SOUND else picture_fit)(
            problem, reading, group
        )

    return fit


def asked_shape(
    problem: dict, reading: Reading, drafts: dict[str, list[int]], kind: str
) -> Optional[list[int]]:
    """
    モデルの行に数で書いた, 件の形を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (式に直す所の無いもの)
    reading: Reading
        読んだ行
    drafts: dict[str, list[int]]
        一緒にそろえるデータの名前から, 下書きの形 (初めのデータの形を返す)
    kind: str
        データの種類

    Returns
    ----------
    shape: Optional[list[int]]
        データをそのまま受け取る所の形. 書いていなければ, 式に合う形のうち, モデル
        の行に書いたもの (下書きの形のままで合えば None)
    """
    first, *_ = drafts
    names = {name: name for name in drafts} | {
        row: item["data"] for row, item in reading.rows.items()
        if item.get("data") in drafts
    }
    taken = [(names[port["data"]], port["shape"])
             for network in reading.networks.values()
             for port in network.get("inputs", {}).values()
             if port.get("data") in names and is_whole(port, kind)]
    if taken:
        name, shape = taken[0]
        shape = shape if name == first else shape_alike(
            kind, drafts[first], shape
        )
    else:
        shape = compared_shape(problem, reading, drafts, kind,
                               ("outputs", "inputs"))

    return shape


def picture_fit(
    problem: dict, reading: Reading, group: dict[str, dict]
) -> ItemFit:
    """
    件の側の画像と, 組にした画像の大きさと色の形式をそろえる手順を決める関数

    Parameters
    ----------
    problem: dict
        問題の設定 (式に直す所の無いもの)
    reading: Reading
        読んだ行
    group: dict[str, dict]
        件の側 (初め) と, 組にした画像の, 形の記録

    Returns
    ----------
    fit: ItemFit
        手順とそろえた後の形. 大きい写真は, 縮めてよい式なら縮める. 公開のモデルに渡す
        写真は, そのモデルに合わせる
    """
    name, *_ = group
    small, bases = shrinking_step(problem), {
        item: trait["shape"] for item, trait in group.items()
    }
    drafts = {
        item: shape if small is None else [
            shape[0], small["height"], small["width"]
        ] for item, shape in bases.items()
        if small or "apart" not in group[item]
    }
    written = asked_shape(problem, reading, drafts, IMAGE)
    models = fitting_steps(reading, IMAGE, None, [*group, *(
        row for row, item in reading.rows.items() if item["data"] in group
    )])
    ops = {step["op"] for step in models}
    steps = [*models, *(step for step in picture_steps(
        {"shape": drafts[name], "kind": IMAGE}, written
    ) if step["op"] not in ops and (
        # 公開のモデルに渡す画像は, 3 つの色にそろえてある
        not models or step["op"] == "resize"
    ))]
    size = next(step for step in steps if step["op"] == "resize")
    colors = {"rgb": 3, "grayscale": 1}
    channels = next((colors[step["op"]] for step in steps
                     if step["op"] in colors), bases[name][0])
    shapes = {item: [channels if item == name else bases[item][0],
                     size["height"], size["width"]]
              for item in drafts}
    fit = with_apart(problem, reading, group, ItemFit(
        steps, shapes, {}, written is not None and "resize" not in ops
    ))

    return fit


def sound_fit(
    problem: dict, reading: Reading, group: dict[str, dict]
) -> ItemFit:
    """
    件の側の音声と, 組にした音声の周波数, チャンネルの数, 長さをそろえる手順を決める関数

    Parameters
    ----------
    problem: dict
        問題の設定 (式に直す所の無いもの)
    reading: Reading
        読んだ行
    group: dict[str, dict]
        件の側 (初め) と, 組にした音声の, 形の記録

    Returns
    ----------
    fit: ItemFit
        手順とそろえた後の形. 長い音声は, 始めの所だけにする
    """
    name, *_ = group
    models = fitting_steps(reading, SOUND, None, [*group])
    together = [item for item, trait in group.items()
                if models or "apart" not in trait]

    # 件の側がそろっていても, 相手をそろえる手順は件の側にも書く. 推論で渡す新しい音
    # 声は周波数が違うことがあるので, 周波数もいつもそろえる (同じなら音は変わらない)
    trait = {**group[name], "uneven": [], "rates": len(group)}
    drafts = {item: [group[item]["shape"][0], drafted_shape(trait)[1]]
              for item in together}
    written = asked_shape(problem, reading, drafts, SOUND)
    ops = {step["op"] for step in models}
    steps = [*models, *(step for step in sound_steps(trait, written, models)
                        if step["op"] not in ops)]
    fit = with_apart(problem, reading, group, ItemFit(
        steps, {item: heard_shape(steps, trait) for item in together}, {},
        written is not None
    ))

    return fit


def heard_shape(steps: list[dict], trait: dict) -> list[int]:
    """
    手順をかけた後の, 音声の 1 件の形を返す関数

    Parameters
    ----------
    steps: list[dict]
        ML-EDA の手順 (チャンネルの数と長さをそろえるもの)
    trait: dict
        形の記録 (rate のあるもの)

    Returns
    ----------
    shape: list[int]
        チャンネルの数とサンプルの数
    """
    values = {step["op"]: step for step in steps}
    rate = values.get("resample", trait)["rate"]
    shape = [values["mix_channels"]["channels"],
             int(values["fix_length"]["seconds"] * rate + 0.5)]

    return shape


def cloud_fit(
    problem: dict, reading: Reading, group: dict[str, dict]
) -> ItemFit:
    """
    点の数の違う点群を, 同じ点の数にそろえる手順を決める関数

    Parameters
    ----------
    problem: dict
        問題の設定 (式に直す所の無いもの)
    reading: Reading
        読んだ行
    group: dict[str, dict]
        件の側の, 形の記録

    Returns
    ----------
    fit: ItemFit
        手順とそろえた後の形
    """
    (name, trait), = group.items()
    count, traits = even_count(reading, trait), data_traits(problem)

    # 点ごとの値は, ML-EDA が, 点群と同じ点のものを選ぶ
    values = [item for item in used_data(problem, reading)
              if "along" in traits.get(item, {})
              and traits[item].get("shape")]
    drafts = {item: [count, *traits[item]["shape"][1:]]
              for item in (name, *values)}
    written = asked_shape(problem, reading, drafts, CLOUD)
    shape = written or drafts[name]
    shapes = {item: shape_alike(CLOUD, draft, shape)
              for item, draft in drafts.items()}
    fit = ItemFit([{"op": "sample_points", "points": shape[0]}], shapes, {},
                  written is not None)

    return fit


def with_apart(
    problem: dict, reading: Reading, group: dict[str, dict], fit: ItemFit
) -> ItemFit:
    """
    件の側とは別の大きさか周波数の相手を, それぞれの一番多い形にそろえる手順を足す関数

    粗い写真と細かい写真の組を同じ大きさにすると, 細かくする課題が無くなる

    Parameters
    ----------
    problem: dict
        問題の設定 (式に直す所の無いもの)
    reading: Reading
        読んだ行
    group: dict[str, dict]
        件の側 (初め) と相手の, 形の記録
    fit: ItemFit
        件の側と, 同じ大きさの相手をそろえた結果

    Returns
    ----------
    added: ItemFit
        手順とそろえた後の形を足したもの (別の大きさの相手が無ければ, 渡したもの)
    """
    changed, apart, shapes = shaped_problem(problem, fit.shapes), {}, {}
    for name, trait in group.items():
        if name in fit.shapes:
            continue
        kind, base = trait["kind"], trait["shape"]
        if kind == SOUND:
            # 件の側と同じ時刻の音になるように, 秒数は同じにする
            length = next(step for step in fit.steps
                          if step["op"] == "fix_length")
            steps = [{"op": "resample", "rate": trait["rate"]},
                     {"op": "mix_channels", "channels": base[0]},
                     {**length}]
            shapes[name] = heard_shape(steps, trait)
        else:
            wanted = asked_shape(changed, reading, {name: base}, kind) or base
            shapes[name] = [base[0], *wanted[1:]]
            steps = [*copy.deepcopy(trait.get("steps", [])), {
                "op": "resize", "width": wanted[2], "height": wanted[1]
            }]
        apart[name] = steps
    added = fit._replace(shapes={**fit.shapes, **shapes}, apart=apart)

    return added


def fitted_items(problem: dict) -> dict:
    """
    件の側と同じ種類の相手の形を, 下書きの手順でそろえた後の形にした問題の設定を返す
    関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    fitted: dict
        問題の設定 (手順を入れなければ, 渡したもの)
    """
    fit = item_fit(problem)
    fitted = problem if fit is None else shaped_problem(problem, fit.shapes)

    return fitted


def items_text(problem: dict, fit: ItemFit) -> str:
    """
    件の側をそろえる手順を, 下書きに入れたことを伝える文を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (式に直す所の無いもの)
    fit: ItemFit
        item_fit の結果

    Returns
    ----------
    text: str
        何にそろえるか, どの形に合わせたか, 変わる件の数, 組にした相手の大きさ
    """
    kind, traits = content_kind_of(problem), data_traits(problem)
    name, *others = fit.shapes
    trait, noun = traits[name], FILE_WORDS[kind]
    uneven = [f"{noun}の{uneven_text(kind, trait)}"] if is_uneven(trait) else [
        f"組にした{noun} {other} の{uneven_text(kind, traits[other])}"
        for other in others if is_uneven(traits[other])
    ]
    models = public_names(read_composed(problem), kind)
    shown = "、".join(STEP_TEXTS[step["op"]].format(**step)
                     for step in fit.steps)
    text = (
        f"{'と、'.join(uneven)}が件ごとに違うので、{shown}そろえる手順を、書き出"
        "しの手順の下書きに入れてあります。"
        f"{reason_text(kind, trait, fit, models)}"
    ) + changes_text(kind, trait, fit, models) + partners_text(noun, fit, [
        other for other in others
        if other not in fit.apart and "along" not in traits[other] and (
            is_uneven(trait) or not is_uneven(traits[other])
        )
    ])
    values = [other for other in others if "along" in traits[other]]
    if values:
        text += (f"点ごとの値 {'、'.join(values)} も、使う点と同じ点の値だけを使い"
                 "ます。")

    # 大きい画像と長い音声は, 小さくした理由と, 戻し方も伝える
    if kind == IMAGE and is_shrunk(trait, fit, models):
        height, width = trait["shape"][1:]
        text += LARGE_TEXT.format(before=f"{width:,} x {height:,}")
    elif kind == SOUND and not fit.written and long_seconds(trait):
        text += LONG_TEXT.format(
            length=length_text(trait["shape"][1] / trait["rate"])
        )
    elif kind == CLOUD and not fit.written:
        text += CLOUD_TEXT

    return text


def uneven_text(kind: str, trait: dict) -> str:
    """
    件ごとに何が違うかの言葉を返す関数

    Parameters
    ----------
    kind: str
        データの種類
    trait: dict
        形の記録

    Returns
    ----------
    text: str
        例: 大きさ, 長さとチャンネルの数 (組にした相手のように, 形が 1 つしか残って
        いなければ, 違うかもしれないものを「か」で並べる)
    """
    if kind == CLOUD:
        return "点の数"
    channels, sizes = UNEVEN_WORDS[kind]
    forms = trait.get("forms") or trait.get("uneven") or []
    found = [word for word, counts in (
        (sizes, {tuple(form[1:3]) for form in forms}),
        (channels, {form[0] for form in forms})
    ) if len(counts) > 1]
    if "rates" in trait:
        # 周波数が違うと, 同じ長さの音でもサンプルの数が違う
        found = ["サンプリング周波数", *(word for word in found
                                      if word == channels)]
    text = "と".join(found) or f"{sizes}か{channels}"

    return text


def is_shrunk(trait: dict, fit: ItemFit, models: list[str]) -> bool:
    """
    大きい写真を縮めてそろえるかを返す関数

    Parameters
    ----------
    trait: dict
        件の側の形の記録
    fit: ItemFit
        item_fit の結果
    models: list[str]
        件を渡す公開のモデルの名前

    Returns
    ----------
    shrunk: bool
        縮めるなら True (モデルの行か公開のモデルに合わせた大きさでは False)
    """
    shape = next(iter(fit.shapes.values()))
    shrunk = not fit.written and not models and (
        max(shape[1:]) < max(trait["shape"][1:])
    )

    return shrunk


def reason_text(
    kind: str, trait: dict, fit: ItemFit, models: list[str]
) -> str:
    """
    どの形に合わせたかの文を作る関数

    Parameters
    ----------
    kind: str
        データの種類
    trait: dict
        件の側の形の記録
    fit: ItemFit
        item_fit の結果
    models: list[str]
        件を渡す公開のモデルの名前

    Returns
    ----------
    text: str
        文 (点の数のように, 一番多い形に合わせていなければ空)
    """
    if fit.written:
        text = ("モデルの行に書いた大きさに合わせてあります。手順の数を変えるとき"
                "は、その行も合わせてください。")
    elif models:
        text = (f"公開の{READS[kind]}のモデル {'、'.join(models)} に渡せる形です"
                "。")
    elif kind == CLOUD or "uneven" not in trait:
        text = ""
    elif "scattered" in trait:
        text = MIDDLE_TEXT if kind == SOUND else (
            "同じ形の件が無いので、先頭の件に合わせてあります。"
        )
    else:
        text = "一番多い形に合わせてあります。"

    return text


def changes_text(
    kind: str, trait: dict, fit: ItemFit, models: list[str]
) -> str:
    """
    そろえると変わる件の数の文を作る関数

    Parameters
    ----------
    kind: str
        データの種類
    trait: dict
        件の側の形の記録
    fit: ItemFit
        item_fit の結果
    models: list[str]
        件を渡す公開のモデルの名前

    Returns
    ----------
    text: str
        文 (件の側がそろっていれば空)
    """
    if not is_uneven(trait):
        return ""
    shape = next(iter(fit.shapes.values()))
    rate = next((step["rate"] for step in fit.steps
                 if step["op"] == "resample"), trait.get("rate"))
    if "forms" in trait:
        changes = form_changes(kind, (
            (form, count) for *form, count in trait["forms"]
        ), shape, rate)
    elif fit.written or models:
        return UNCOUNTED_TEXTS[kind]
    else:
        changes = trait["changes"]
    # 大きい写真は全て縮めるので, 数を書くのはゆがむ件だけ
    text = "".join(
        line.format(count=changes[key]) for key, line in CHANGE_TEXTS[kind]
        if changes.get(key) and not (
            key == "changed" and is_shrunk(trait, fit, models)
        )
    )

    return text


def partners_text(noun: str, fit: ItemFit, same: list[str]) -> str:
    """
    件と同じ種類の相手も, そろえることを伝える文を作る関数

    Parameters
    ----------
    noun: str
        種類の画面での名前
    fit: ItemFit
        item_fit の結果
    same: list[str]
        件の側と同じ大きさにする相手の名前

    Returns
    ----------
    text: str
        文 (相手が無ければ空)
    """
    sizes = "長さ" if noun == FILE_WORDS[SOUND] else "大きさ"
    text = f"組にした{noun} {'、'.join(same)} も、同じ{sizes}になります。" if (
        same
    ) else ""
    for name, steps in fit.apart.items():
        shown = "、".join(STEP_TEXTS[step["op"]].format(**step)
                         for step in steps if step["op"] in STEP_TEXTS)
        text += (
            f"組にした{noun} {name} は、{shown}そろえます。この手順は、データの分"
            "析の「書き出す入力データ」の下書きに入れてあります。"
        )

    return text
