# 式で組み立てる課題で, フォルダに分けた画像か音声の組 (ぼけた画像ときれいな画像,
# 混ざった音と元の音, 写真とその場の音など) を, クラスでなく組として読むかどうかの決
# 定.
# 式ではフォルダの名前をクラスとして使えないので, 組に見えるフォルダは組で読む
import re
from pathlib import Path
from typing import Any, Optional

from ml_quest.compose_clouds import CLOUD
from ml_quest.compose_names import (
    CONTENT_NAMES, FILE_WORDS, KIND_WORDS, listed_names, usable_name
)
from ml_quest.compose_role import (
    COMPOSE_KEYS, beside_columns, data_traits, is_composed, letter_materials,
    paired_names, read_composed
)
from ml_quest.form import COMPOSE, makes_solid
from ml_quest.names import ROLE_NAMES
from ml_quest.problem import active_value, applies, form_answers, get_value
from ml_quest.questions import BY_ID, PART

# フォルダの分け方の設定を持つ, ML-EDA の読み込みの名前から, データの種類
FOLDER_KINDS = {"image_folder": "image", "audio_folder": "audio"}

# 点群の読み込みと, 点群を画像の組の相手として読むときの読み込みの名前
CLOUD_LOADER, PICTURE_LOADER = "pointcloud", "image_folder"

# 件の種類から, 種類の違う組の相手になる種類
OTHER_KINDS = {"image": "audio", "audio": "image"}

# フォルダの分け方の設定の名前と, 組として読む値 (ML-EDA の OPTION_NAMES と
# FOLDER_WAYS の写し. 同じことをテストで確かめる)
FOLDERS_OPTION = "folders"
PAIR_WAY = "pair"

# 同じ種類の組に, 種類の違う相手も足して読む値 (ML-EDA の EVERY_WAY の写し. 前の版の
# ML-EDA には無い)
EVERY_WAY = "pair_all"

# 音声と組にした 1 本の数の並びが, この個数より長ければ, 音の波形かもしれないと
# みなす. 公開のモデルが出す 1 本の特徴は, 長くても 4,096 個ほど
WAVE_SIZE = 8000


def paired_files(problem: dict, names: list[str]) -> list[str]:
    """
    式で使うデータのうち, 件と同じ種類の組にした, 画像か音声の名前を返す関数

    組にした配列と, 種類の違う相手 (写真の件の音声など) は入れない (件の側の前処理
    がかからないため)

    Parameters
    ----------
    problem: dict
        問題の設定
    names: list[str]
        式で使うデータの名前

    Returns
    ----------
    files: list[str]
        組にした画像か音声の, 式で使う名前
    """
    traits = data_traits(problem)
    files = [name for name in names if "kind" in traits.get(name, {})
             and "main_kind" not in traits[name]]

    return files


def mixed_files(problem: dict, names: list[str]) -> dict[str, str]:
    """
    式で使うデータのうち, 件と種類の違う組にした, 画像か音声を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    names: list[str]
        式で使うデータの名前

    Returns
    ----------
    files: dict[str, str]
        式で使う名前から, 種類 (image か audio)
    """
    traits = data_traits(problem)
    files = {name: traits[name]["kind"] for name in names
             if "main_kind" in traits.get(name, {})}

    return files


def materials_text(problem: dict, names: list[str]) -> str:
    """
    組にしたものと, 一緒に置いた表の列と, 文のモデルに渡す列を入力データに足すことを伝え
    る文を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定
    names: list[str]
        式で使うデータの名前

    Returns
    ----------
    text: str
        画面の文 (どれも使わなければ空)
    """
    traits = data_traits(problem)
    parts: dict[str, list[str]] = {}
    for name, part in paired_names(problem, names).items():
        word = FILE_WORDS.get(traits[name].get("kind"), "配列")
        parts.setdefault(f"組にした{word}", []).append(f"`{part}`")
    for columns in beside_columns(problem, names).values():
        parts.setdefault("表の列", []).append(
            listed_names([f"`{column}`" for column in columns])
        )
    for item in letter_materials(problem, read_composed(problem),
                                 names).values():
        parts.setdefault("文の列", []).append(
            f"`{item['column']}` (名前は `{item['name']}`)"
        )
    listed = " と、".join(f"{word} {'、'.join(group)}"
                         for word, group in parts.items())
    text = f"入力データに、{listed} を足してください。" if listed else ""

    return text


def with_pairs(
    problem: dict, location: Path, options: dict, loader: Optional[str],
    eda: Any
) -> tuple[dict, Optional[dict]]:
    """
    組に見えるフォルダを組として読む, 読み方の設定を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    location: Path
        データの場所 (絶対パス)
    options: dict
        読み方の設定
    loader: Optional[str]
        答えから決まった読み込みの名前 (None なら ML-EDA の推定)
    eda: Any
        ML-EDA

    Returns
    ----------
    result: tuple[dict, Optional[dict]]
        読み方の設定 (組として読まなければ渡されたまま) と, 後で答え直されたか
        を調べるための記録 main (1 件ずつのデータにするフォルダ), others (相手
        のフォルダ), names (相手を式で使う名前), count (組の数), alike (組どうし
        の中身が似ているか. 種類の違う組では, 組にしても件が変わらないか),
        paired (組として読んだか) と, 種類の違う組では kinds (相手の種類) と way
        (名前の違う所. 正解の表の列なら table), 組にしないと点群だけを読むデータな
        ら led (True), 画像どうしの組と同じ名前の音声か,
        音声どうしの組と同じ名前の画像があれば unread (読まないものの数). 同じ種類
        の組に種類の違う相手も足せるなら, unread の代わりに more (names に式で使う
        名前, kinds に種類, count に件の数, way) と, 足して読んだかの every. 組に見
        えないか, 分け方を設定で選んでいれば None
    """
    if FOLDERS_OPTION in options or not location.is_dir():
        return options, None
    name = loader or next(
        (item["loader"] for item in eda.detect(location, **options)), ""
    )
    kind, led = FOLDER_KINDS.get(name), name == CLOUD_LOADER
    if led:
        # 点群の場所を表に書いた写真のフォルダなどは, 点群だけのデータに見える
        kind = FOLDER_KINDS[PICTURE_LOADER]
    guess = eda.guess_pairs(location, kind, mixed=True) if kind else None
    more = more_kinds(location, kind, eda) if kind else None
    if guess is None and more is not None and not led:
        # 同じ種類の相手の場所は表に書いてあるので, 選ばなくても組になる
        guess = {"main": "", "others": [], "names": [], "count": 0,
                 "alike": False}
    if guess is None or led and CLOUD not in guess.get("kinds", []):
        return options, None
    names: list[str] = []
    for item in guess["names"]:
        names.append(usable_name(item, names))
    record = {"main": guess["main"], "others": list(guess["others"]),
              "names": names, "count": int(guess["count"]),
              "alike": bool(guess["alike"]),
              **{key: guess[key] for key in ("kinds", "way")
                 if "kinds" in guess}, **({"led": True} if led else {})}
    if more is not None and "kinds" not in guess:
        record |= {"more": more, "every": False}
    elif kind in OTHER_KINDS and "kinds" not in guess:
        # 写真と深度と音声や, 写真と 2 種類の音声のように 3 種類あると, 同じ種類ど
        # うしの組になり, 残りの 1 種類は組に入らない
        crossed = eda.guess_pairs(
            location, OTHER_KINDS[kind], mixed=True
        ) or {}
        if "kinds" in crossed:
            record["unread"] = int(crossed["count"])
    record["paired"] = wants_pairs(problem, record)
    if record["paired"]:
        options = {**options, FOLDERS_OPTION: PAIR_WAY}
    if wants_every(problem, record):
        record |= {"paired": True, "every": True}
        options = {**options, FOLDERS_OPTION: EVERY_WAY}

    return options, record


def more_kinds(location: Path, kind: str, eda: Any) -> Optional[dict]:
    """
    同じ種類の組に足せる, 種類の違う相手を返す関数

    左右の写真から 3D の形を求める課題のように, 写真どうしの組のほかに点群もあるデー
    タのため

    Parameters
    ----------
    location: Path
        データの場所 (絶対パス)
    kind: str
        件の種類 (image か audio)
    eda: Any
        ML-EDA

    Returns
    ----------
    more: Optional[dict]
        names (式で使う名前), kinds (種類), count (相手のある件の数), way (場所を表に
        書いていれば table, ほかは空). 足せるものが無いか, 足す読み方の無い前の版の
        ML-EDA なら None
    """
    guess_every = getattr(eda, "guess_every", None)
    guess = guess_every(location, kind) if guess_every else None
    if guess is None:
        return None
    names: list[str] = []
    for item in guess["names"]:
        names.append(usable_name(item, names))
    others = [index for index, other in enumerate(guess["kinds"])
              if other != kind]
    more = {
        "names": [names[index] for index in others],
        "kinds": [guess["kinds"][index] for index in others],
        "count": int(guess["count"]),
        "way": "" if guess["main"] else "table"
    }

    return more


def wants_every(problem: dict, record: dict) -> bool:
    """
    今の答えでは, 同じ種類の組に, 種類の違う相手も足して読むかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    record: dict
        with_pairs の記録

    Returns
    ----------
    wanted: bool
        種類の違う相手の名前を式に書いたか, 写真から 3D の形を作る課題と答えて, 点群を
        足せるなら True (式で組み立てない課題なら False)
    """
    more = record.get("more")
    if more is None or not is_composed(problem):
        return False
    wanted = is_written(problem, more["names"]) or (
        CLOUD in more["kinds"] and makes_solid(form_answers(problem))
    )

    return wanted


def wants_pairs(problem: dict, record: dict) -> bool:
    """
    今の答えでは, 組に見えるフォルダを組として読むかを返す関数

    同じ番号の名前を付けたクラスのフォルダもあるので, 中身が似ていなければ, 相手の
    フォルダの名前を式に書いたときだけ組とする

    Parameters
    ----------
    problem: dict
        問題の設定
    record: dict
        with_pairs の記録

    Returns
    ----------
    wanted: bool
        組として読むか (式で組み立てない課題では, フォルダの名前をクラスに使え
        るので False)
    """
    if not is_composed(problem):
        return False
    if record.get("way") == "table" and is_numbered(problem, record["others"]):
        return False
    if record.get("led"):
        # 点群だけを使う課題の読み方は変えない
        wanted = is_written(problem, [CONTENT_NAMES["image"]]) or (
            makes_solid(form_answers(problem))
            and not is_written(problem, [CONTENT_NAMES[CLOUD]])
        )
        return wanted
    wanted = record["alike"] or is_written(
        problem, [*record["names"], *record["others"]]
    )

    return wanted


def is_numbered(problem: dict, columns: list[str]) -> bool:
    """
    ファイルの場所を書いた列を, 種類ごとに求める値の種類として使っているかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    columns: list[str]
        列の名前

    Returns
    ----------
    numbered: bool
        「k: 求める 音ごと」のように書いていれば True (中身を読むと, 種類が無くな
        る)
    """
    text = active_value(problem, COMPOSE_KEYS["names"]) or ""
    numbered = any(re.search(rf"求める\s*{re.escape(column)}\s*ごと", text)
                   for column in columns)

    return numbered


def is_written(problem: dict, names: list[str]) -> bool:
    """
    データの名前を, 式で組み立てる課題の欄のどれかに書いているかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    names: list[str]
        フォルダかファイルの名前から決めた, データの名前

    Returns
    ----------
    written: bool
        1 つでも書いていれば True (欄の中で, 式や数に付けた名前は除く)
    """
    texts = [active_value(problem, key) for key in COMPOSE_KEYS.values()]
    text = "\n".join(item for item in texts if isinstance(item, str))
    defined = read_composed(problem).defined
    written = any(
        re.search(rf"(?<![A-Za-z0-9_.]){re.escape(name)}(?![A-Za-z0-9_])",
                  text) for name in {*names} - set(defined)
    )

    return written


def pairs_changed(problem: dict) -> Optional[str]:
    """
    組として読むかどうかが, データを読んだときの答えから変わったかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    key: Optional[str]
        変えた答えの問いの識別子 (役割か, 式で使うもの. 読み直しが要らなければ
        None. 機械学習を使わないと答えていれば, 役割の問いが無いので None)
    """
    record = pairs_record(problem)
    role = f"{PART}.role"
    if record is None or not applies(problem, BY_ID[role]):
        return None
    key = None
    if record.get("every") is False and wants_every(problem, record):
        key = COMPOSE_KEYS["names"]
    elif record["paired"]:
        key = None if is_composed(problem) else role
    elif wants_pairs(problem, record):
        key = role if record["alike"] and not record.get("led") else (
            COMPOSE_KEYS["names"]
        )

    return key


def pairs_record(problem: dict) -> Optional[dict]:
    """
    データを読んだときの, 組に見えるフォルダの記録を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    record: Optional[dict]
        with_pairs の記録 (無ければ None)
    """
    reading = get_value(problem, "data.reading")
    record = reading.get("folders") if isinstance(reading, dict) else None
    record = record if isinstance(record, dict) else None

    return record


def separate_text(problem: dict) -> str:
    """
    式で組み立てる課題で, 組にも見えるフォルダを 1 つずつ別の件として読んだことを
    伝える文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    text: str
        画面の文 (組として読んだか, 組に見えなければ空)
    """
    record = pairs_record(problem)
    if record is None or record["paired"] or not is_composed(problem):
        return ""
    if not record["names"]:
        return ""
    if record.get("led"):
        text = led_text(record)
        return text
    kind = FOLDER_KINDS.get(get_value(problem, "data.loader"), "")
    if not kind:
        return ""
    noun, main = KIND_WORDS[kind], record["main"]
    names = "、".join(record["names"])
    if record.get("kinds"):
        text = mixed_text(record, kind)
        return text
    folders = "".join(f"「{name}」" for name in (main, *record["others"]))
    text = (
        f"フォルダ{folders}の{noun}を、1 つずつ別のデータとして読みました。同じ"
        f"名前か番号の{noun}どうしが組なら ({record['count']:,} 組あります)、"
        f"相手の名前 {names} を式に書いてから、データを読み直してください。"
        f"{CONTENT_NAMES[kind]} が「{main}」の{noun}になり、{names} がその相手"
        "になります。"
    )

    return text


def mixed_text(record: dict, kind: str) -> str:
    """
    種類の違うファイルの組の, 片方だけを読んだことを伝える文を作る関数

    Parameters
    ----------
    record: dict
        with_pairs の記録 (kinds のあるもの)
    kind: str
        読んだ方の種類 (image か audio)

    Returns
    ----------
    text: str
        画面の文
    """
    noun, names = KIND_WORDS[kind], "、".join(record["names"])
    other = "と".join(FILE_WORDS[item]
                     for item in dict.fromkeys(record["kinds"]))
    place = "表に場所を書いた" if record.get("way") == "table" else (
        "名前か番号が同じ"
    )
    text = (
        f"{noun}だけを読みました。{place}{other}が {record['count']:,} 件ありま"
        f"す。{noun}と組にして使うなら、相手の名前 {names} を式に書いてから、デー"
        f"タを読み直してください。{CONTENT_NAMES[kind]} が{noun}になり、{names} "
        "がその相手になります。" + (
            "" if record["alike"] else f"相手の無い{noun}は使いません。"
        )
    )

    return text


def led_text(record: dict) -> str:
    """
    画像と点群の組の, 点群だけを読んだことを伝える文を作る関数

    Parameters
    ----------
    record: dict
        with_pairs の記録 (led のあるもの)

    Returns
    ----------
    text: str
        画面の文
    """
    image, names = CONTENT_NAMES["image"], "、".join(record["names"])
    text = (
        f"点群だけを読みました。点群と組になる画像も {record['count']:,} 件ありま"
        f"す。画像から 3D の形を作る課題のように、画像も使うなら、{image} と、組の"
        f"相手の名前 {names} を式に書いてから、データを読み直してください。"
        f"{image} が画像になり、{names} がその相手になります。" + (
            "" if record["alike"] else "相手の無い画像は使いません。"
        )
    )

    return text


def unread_text(problem: dict) -> str:
    """
    同じ種類どうしの組に見えるデータで, 同じ名前の, もう片方の種類のファイルを読んで
    いないことを伝える文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    text: str
        画面の文 (式で組み立てる課題でないか, 読んでいないものが無ければ空)
    """
    record = pairs_record(problem) or {}
    if record.get("every") is False:
        text = more_text(problem, record)
        return text
    if not is_composed(problem) or "unread" not in record:
        return ""
    kind = FOLDER_KINDS[get_value(problem, "data.loader")]
    noun, other = KIND_WORDS[kind], KIND_WORDS[OTHER_KINDS[kind]]
    names = "、".join([CONTENT_NAMES[kind], *record["names"]])
    shown = f" ({names}) " if record["paired"] else ""
    text = (
        f"名前か番号が同じ{other}も {record['unread']:,} 件ありますが、読んでいま"
        f"せん。{noun}どうしの組{shown}と{other}は、まだ一緒に使えません。{other}"
        f"を使うなら、{noun}を 1 種類だけ残して、データを入れ直してください。"
    )

    return text


def more_text(problem: dict, record: dict) -> str:
    """
    同じ種類の組に足せる, 種類の違う相手を読んでいないことと, 使い方を伝える文を作る
    関数

    役割を選ぶ前から伝える. データを並べて入れただけでは, 読んでいないことが分からない
    ため

    Parameters
    ----------
    problem: dict
        問題の設定
    record: dict
        with_pairs の記録 (every が False のもの)

    Returns
    ----------
    text: str
        画面の文 (式で組み立てるほかの役割を選んでいれば空)
    """
    chosen, more = active_value(problem, f"{PART}.role"), record["more"]
    if chosen is not None and not is_composed(problem):
        return ""
    kind = FOLDER_KINDS[get_value(problem, "data.loader")]
    noun, names = KIND_WORDS[kind], "、".join(more["names"])
    other = "と".join(FILE_WORDS[item]
                     for item in dict.fromkeys(more["kinds"]))
    place = "表に場所を書いた" if more["way"] == "table" else (
        "名前か番号が同じ"
    )
    way = "" if chosen else f"「{ROLE_NAMES[COMPOSE]}」を選び、"
    text = (
        f"{place}{other}も {more['count']:,} 件ありますが、読んでいません。{noun}"
        f"どうしの組と{other}を一緒に使うなら、{way}{names} という名前を式に書いて"
        "から、データを読み直してください。"
    )

    return text


def wave_arrays(problem: dict) -> dict[str, int]:
    """
    音声と組にした配列のうち, 音の波形に見えるものを返す関数

    件の側の音声と同じ長さか, WAVE_SIZE より長い, 1 本の実数の並びを選ぶ. 周波
    数と時刻の表のように, 軸が 2 つあるものは選ばない

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    waves: dict[str, int]
        式で使う名前から, 1 件の数の個数 (件ごとに違えば, 一番多い長さ)
    """
    traits = data_traits(problem)
    own = (traits.get(CONTENT_NAMES["audio"]) or {}).get("shape") or [0]
    waves = {}
    for name, trait in traits.items():
        if "material" not in trait or trait.get("kind") or (
            trait.get("complex")
        ):
            continue
        shapes = [trait["shape"]] if trait.get("shape") else (
            trait.get("uneven") or [[]]
        )
        sizes = [size for size in shapes[0] if size > 1]
        if len(sizes) == 1 and (sizes[0] == own[-1] or sizes[0] > WAVE_SIZE):
            waves[name] = sizes[0]

    return waves


def wave_text(problem: dict) -> str:
    """
    音の波形を配列で入れたかもしれないときに, 入れ直し方を伝える文を返す関数

    配列は, 波の形を扱うモデルでなく, 数の並びを出すモデルになる. 音を作る課題で
    は, 学習しても無音に近い音しか作れない

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    text: str
        画面の文 (当てはまる配列が無いか, 音声を入れて式で組み立てる課題でなけれ
        ば空)
    """
    sounded = FOLDER_KINDS.get(get_value(problem, "data.loader")) == "audio"
    waves = wave_arrays(problem) if sounded and is_composed(problem) else {}
    if not waves:
        return ""
    names = "".join(f"「{name}」" for name in waves)
    size = next(iter(waves.values()))
    text = (
        f"{names}の 1 件は、{size:,} 個の数の並びです。これが音なら、.npy でな"
        "く WAV などの音声のファイルにして、データを入れ直してください。数の並"
        "びのままだと、波の形を扱わないモデルになり、学習しても無音に近い音しか"
        "作れないことがあります。音でなければ、このまま使えます。"
    )

    return text
