# 式で組み立てる課題で, フォルダに分けた画像か音声の組 (ぼけた画像ときれいな画像,
# 混ざった音と元の音など) を, クラスでなく組として読むかどうかの決定.
# 式ではフォルダの名前をクラスとして使えないので, 組に見えるフォルダは組で読む
import re
from pathlib import Path
from typing import Any, Optional

from ml_quest.compose_names import (
    CONTENT_NAMES, KIND_WORDS, listed_names, usable_name
)
from ml_quest.compose_role import (
    COMPOSE_KEYS, beside_columns, data_traits, is_composed, letter_materials,
    paired_names, read_composed
)
from ml_quest.problem import active_value, applies, get_value
from ml_quest.questions import BY_ID, PART

# フォルダの分け方の設定を持つ, ML-EDA の読み込みの名前から, データの種類
FOLDER_KINDS = {"image_folder": "image", "audio_folder": "audio"}

# フォルダの分け方の設定の名前と, 組として読む値 (ML-EDA の OPTION_NAMES と
# FOLDER_WAYS の写し. 同じことをテストで確かめる)
FOLDERS_OPTION = "folders"
PAIR_WAY = "pair"

# 音声と組にした 1 本の数の並びが, この個数より長ければ, 音の波形かもしれないと
# みなす. 公開のモデルが出す 1 本の特徴は, 長くても 4,096 個ほど
WAVE_SIZE = 8000


def paired_files(problem: dict, names: list[str]) -> list[str]:
    """
    式で使うデータのうち, 組にした画像か音声の名前を返す関数

    組にした配列は入れない (配列には, 件の側の前処理がかからないため)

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
    files = [name for name in names if "kind" in traits.get(name, {})]

    return files


def materials_text(problem: dict, names: list[str]) -> str:
    """
    組にしたものと, 一緒に置いた表の列と, 文のモデルに渡す列を材料に足すことを伝え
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
        word = KIND_WORDS.get(traits[name].get("kind"), "配列")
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
    text = f"材料に、{listed} を足してください。" if listed else ""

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
        の中身が似ているか), paired (組として読んだか). 組に見えないか, 分け方を
        設定で選んでいれば None
    """
    if FOLDERS_OPTION in options or not location.is_dir():
        return options, None
    name = loader or next(
        (item["loader"] for item in eda.detect(location, **options)), ""
    )
    kind = FOLDER_KINDS.get(name)
    guess = eda.guess_pairs(location, kind) if kind else None
    if guess is None:
        return options, None
    names: list[str] = []
    for item in guess["names"]:
        names.append(usable_name(item, names))
    record = {"main": guess["main"], "others": list(guess["others"]),
              "names": names, "count": int(guess["count"]),
              "alike": bool(guess["alike"])}
    record["paired"] = wants_pairs(problem, record)
    if record["paired"]:
        options = {**options, FOLDERS_OPTION: PAIR_WAY}

    return options, record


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
    wanted = record["alike"] or is_written(
        problem, [*record["names"], *record["others"]]
    )

    return wanted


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
    if record["paired"]:
        key = None if is_composed(problem) else role
    elif wants_pairs(problem, record):
        key = role if record["alike"] else COMPOSE_KEYS["names"]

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
    kind = FOLDER_KINDS.get(get_value(problem, "data.loader"), "")
    if not kind:
        return ""
    noun, main = KIND_WORDS[kind], record["main"]
    names = "、".join(record["names"])
    folders = "".join(f"「{name}」" for name in (main, *record["others"]))
    text = (
        f"フォルダ{folders}の{noun}を、1 つずつ別のデータとして読みました。同じ"
        f"名前か番号の{noun}どうしが組なら ({record['count']:,} 組あります)、"
        f"相手の名前 {names} を式に書いてから、データを読み直してください。"
        f"{CONTENT_NAMES[kind]} が「{main}」の{noun}になり、{names} がその相手"
        "になります。"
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
