"""
データを入れた後に, 読み方に効く答えが変わったときの読み直し

答える関数 (answer) はデータを読み直さない. 先にデータを入れてから時刻の列や
入力データに答えると, 前の読み方のままになる. 違いを見つけ
(stale_reading), 同じ場所を読み直し (reread_data), 読んでいる間に答えが進んで
いれば今の答えに重ね (overlay_data), 何が変わったかを返す (data_changes).
読み直すまでは, 前処理の手順と学習のプロジェクトを作らない (stale_message)
"""
import copy
from pathlib import Path
from typing import Any, Optional

from ml_quest.array_sets import (
    CLASS_WAY, SET_OPTIONS, STACKED_WAY, sets_changed, sets_record
)
from ml_quest.array_tables import packs_changed, table_loader
from ml_quest.array_times import TIMES_OPTION, times_changed, times_record
from ml_quest.data import (
    CAPTURE_LOADER, GOAL_OPTION, ITEMS_LOADER, PHOTO_LOADER, READING_KEYS,
    STEPS_OPTION, answered_loader, classes_unread, import_eda, kinds_changed,
    needs_arrays, packed_guess, photos_changed, put_reading, read_values
)
from ml_quest.folder_pairs import (
    EVERY_WAY, FOLDERS_OPTION, PAIR_WAY, pairs_changed, pairs_record
)
from ml_quest.long_sounds import SECONDS_OPTION, saved_sounds, sounds_changed
from ml_quest.parts import require_single
from ml_quest.problem import (
    action_columns, active_value, applies, chosen_goal, chosen_steps,
    data_location, demonstrations_of, get_value, is_answered, quoted,
    read_goal, set_value, upgrade_problem, worded
)
from ml_quest.questions import (
    AHEAD, BY_ID, CONTENT_LOADERS, GOAL, INPUT_LOADERS, INPUT_NAMES,
    MAX_ACTIONS, PART, QUESTIONS
)

# 読み方に効く答えの問いの識別子
TIME_COLUMN, MATERIALS, TARGET_KIND, ROLE = (
    f"{PART}.time_column", f"{PART}.materials", f"{PART}.target.kind",
    f"{PART}.role"
)

# 目的変数の列の問いの識別子
TARGET_COLUMN = f"{PART}.target.column"

# numpy のファイルの, 数値の配列でない読み込みの名前. 数値の配列とどちらで読むか
# を答えで決める
NUMPY_LOADERS = ("npy", "pointcloud")

# 撮影のフォルダの読み込みの名前. 1 件を 1 回の撮影とするか写真 1 枚とするかを,
# 役割で決める
CAPTURE_LOADERS = (CAPTURE_LOADER, PHOTO_LOADER)

# 問いではない, 読んだ結果の項目の名前
READING_TITLES = {"data.loader": "データの読み方",
                  "data.options": "読み方の設定",
                  "data.interval_seconds": "時刻の間隔"}

# 時刻の間隔の単位 (秒, 名前). 大きい順
TIME_UNITS = ((86400, "日"), (3600, "時間"), (60, "分"))

# 変わった項目の文に名前を並べる数の上限
LISTED = 3

# 読み方の設定の, 決まった値の名前 (設定の名前は ML-EDA の OPTION_NAMES から
# 引く)
AXIS_NAMES = {"none": "軸なし", "first": "先頭", "last": "最後"}
OPTION_VALUES = {
    "kind": {"table": "表"},
    "input_axis": AXIS_NAMES,
    "target_axis": AXIS_NAMES,
    "episode_end": {"repeat": "最後の行動を繰り返す", "drop": "その行を除く"},
    "cameras": {"none": "使わない"},
    "goal": {"none": "付けない"},
    FOLDERS_OPTION: {
        CLASS_WAY: "クラス", PAIR_WAY: "組",
        "pair_folder": "組 (フォルダごとに種類が違う)",
        "pair_file": "組 (ファイル名ごとに種類が違う)",
        STACKED_WAY: "まとめた配列", EVERY_WAY: "組 (種類の違うファイルも全て)"
    },
}


def stale_reading(problem: dict) -> list[str]:
    """
    データを入れた後に変わった, 読み方に効く答えを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (元は変えない)

    Returns
    ----------
    keys: list[str]
        変わった問いの識別子 (空なら読み直しは要らない. データを入れていない
        か, ファイルの組のデータセットなら空)
    """
    # 何の答えで読んだかの記録 (data.reading) が無い前の問題の設定は, 時刻の列に
    # 答えているか, 数値の配列と答えたのに .npy などを表や点群のまま読んで
    # いれば, 1 度読み直す
    problem = upgrade_problem(problem)
    loader = get_value(problem, "data.loader")
    if not isinstance(loader, str) or loader == ITEMS_LOADER:
        return []
    reading = get_value(problem, "data.reading")
    reading = reading if isinstance(reading, dict) else {}
    keys = []
    time = active_value(problem, TIME_COLUMN) or reading.get("guessed_time")
    if time != reading.get("time_column"):
        keys.append(TIME_COLUMN)

    # 表のファイルや画像は, 数値の配列と答えても読み方が変わらない
    arrays = needs_arrays(problem)
    array = CONTENT_LOADERS.get(loader) == "array"
    if (array or loader in NUMPY_LOADERS) and arrays != reading.get(
        "arrays", arrays and array
    ):
        kind = active_value(problem, TARGET_KIND) == "array"
        keys.append(TARGET_KIND if kind else MATERIALS)

    # 実演の記録の, 1 度に出す行動の歩数 (多すぎる歩数は, 読み直しても読めない
    # ので除く)
    action = demonstrations_of(problem).get("action")
    steps = chosen_steps(problem)
    if action and steps not in (None, action["steps"]) and (
        steps * len(action["names"]) <= MAX_ACTIONS
    ):
        keys.append(AHEAD)

    # 実演の記録の, 目標の写真にするカメラ
    if applies(problem, BY_ID[GOAL]) and (
        chosen_goal(problem) != read_goal(problem)
    ):
        keys.append(GOAL)

    # 撮影の写真を 1 枚ずつ読むか, 文字の列に種類ごとの番号を付けるか, .npz の全て
    # の配列を読むか
    if photos_changed(problem) or kinds_changed(problem) or (
        classes_unread(problem) or packs_changed(problem)
    ):
        keys.append(ROLE)

    # フォルダに分けた画像か音声を, 組として読むか
    pairs = pairs_changed(problem)
    if pairs and pairs not in keys:
        keys.append(pairs)

    # どの配列のファイルを集めて 1 件にするかと, 求めたい配列
    sets = sets_changed(problem)
    if sets and sets not in keys:
        keys.append(sets)

    # 1 つのファイルに並んだ時刻を, 件に分けるか
    times = times_changed(problem)
    if times and times not in keys:
        keys.append(times)

    # 長い録音を, 区間に分けるか
    sounds = sounds_changed(problem)
    if sounds and sounds not in keys:
        keys.append(sounds)

    return keys


def stale_message(problem: dict) -> Optional[str]:
    """
    入れたデータを読み直すまで, 前処理の手順と学習のプロジェクトを作れない理由
    を返す関数

    前の答えで読んだ時刻の間隔や列から作ると, 何も言わずに今の答えと食い違う
    ものになるため

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    message: Optional[str]
        画面の文 (今の答えと合っているか, 食い違っても使わないか, どの時刻の列
        で読んだかの記録が無ければ None)
    """
    # 時刻の列に答えない課題では, 時刻の間隔を使わない. 記録の無い前の問題の設
    # 定は, 合っていることも多いので止めない. クラスの名前を読んでいないだけなら,
    # 今の式には出てこない
    problem = upgrade_problem(problem)
    recorded = isinstance(get_value(problem, "data.reading"), dict)
    timed = recorded and bool(active_value(problem, TIME_COLUMN))
    skipped = {*(() if timed else (TIME_COLUMN,)), *((ROLE,) if (
        classes_unread(problem) and not photos_changed(problem)
        and ROLE not in (pairs_changed(problem), sets_changed(problem))
    ) else ())}
    names = "".join(f"「{worded(problem, BY_ID[key])['title']}」"
                    for key in stale_reading(problem) if key not in skipped)
    message = (
        f"入れたデータの読み方が、{names}の今の答えと合っていません。問題の設定の"
        "段階で、データを読み直してください。読み直せないときは、答えを元に戻す"
        "か、データを入れ直してください。"
    ) if names else None

    return message


def reread_data(problem: dict) -> dict:
    """
    入れたデータを, 同じ場所と読み方の設定のまま, 今の答えで読み直す関数

    元の問題の設定は変えない. 使う人が変えた答えは残す

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    updated: dict
        読み直した結果を重ねた問題の設定 (ファイルの組のデータセットは,
        答えで読み方が変わらないので読まない)

    Raises
    ----------
    ValueError
        データを入れていない場合, ML-EDA が無い場合, 読めない場合
    """
    # コピーが消えていれば元の場所から読む. 残す場所は変えない
    problem = upgrade_problem(problem)
    require_single(problem, "データの読み直し")
    place = data_location(problem)
    if place is None:
        raise ValueError("データを入れていないので、読み直せません。")
    if get_value(problem, "data.loader") == ITEMS_LOADER:
        return copy.deepcopy(problem)
    location = Path(place).expanduser().resolve()
    try:
        # コピーが消えていて元の場所が HDF5 なら, 一時フォルダに広げた .npz を読む
        location, _ = import_eda().open_hdf5(location)
        options = usable_options(problem, location)
        values, columns = read_values(problem, location, options)
    except ValueError:
        raise
    except Exception as error:
        raise ValueError(f"データを読み直せません: {error}") from error
    values |= {key: get_value(problem, f"data.{key}")
               for key in ("origin", "opened")}
    names = kept_columns(problem, values, columns)
    updated = put_reading(
        problem, get_value(problem, "data.source"), values, names
    )

    return updated


def usable_options(problem: dict, location: Path) -> dict:
    """
    読み直しに使う, 読み方の設定を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)
    location: Path
        データの場所 (絶対パス)

    Returns
    ----------
    options: dict
        今の設定 (答えから足すものを除く. まとめる歩数, フォルダや時刻や録音の分
        け方, 求めたい配列など. 目標の写真にするカメラは, 今の答え). 読み込みの種
        類が替わるなら, 新しい種類にもある設定だけ
    """
    # 種類が替わるのは numpy のファイルと撮影のフォルダだけなので, ほかは候補を
    # 調べない
    options = active_value(problem, "data.options")
    options = copy.deepcopy(options) if isinstance(options, dict) else {}
    if demonstrations_of(problem):
        options.pop(STEPS_OPTION, None)
    if applies(problem, BY_ID[GOAL]):
        options.pop(GOAL_OPTION, None)
        camera = chosen_goal(problem)
        options |= {} if camera is None else {GOAL_OPTION: camera}
    if pairs_record(problem) is not None:
        options.pop(FOLDERS_OPTION, None)
    if sets_record(problem) is not None:
        for key in SET_OPTIONS:
            options.pop(key, None)
    if times_record(problem) is not None:
        options.pop(TIMES_OPTION, None)
    if saved_sounds(problem) is not None:
        options.pop(SECONDS_OPTION, None)
    current = get_value(problem, "data.loader")
    if not options or CONTENT_LOADERS.get(current) != "array" and (
        current not in (*NUMPY_LOADERS, *CAPTURE_LOADERS)
    ):
        return options
    eda = import_eda()
    guess = packed_guess(problem, location, options)
    loader = table_loader(problem, guess) or answered_loader(
        problem, location, options
    ) or next(
        (item["loader"] for item in eda.detect(location, **options)), current
    )
    if loader != current:
        known = {entry["name"]: entry["options"]
                 for entry in eda.describe_loaders()}.get(loader, {})
        options = {key: value for key, value in options.items()
                   if key in known}

    return options


def kept_columns(
    problem: dict, values: dict, columns: list[str]
) -> list[str]:
    """
    使えるデータの列の今の答えを, 読み直した列に合わせて返す関数

    同じ種類の読み込みなら, 使う人が外した列は外したまま, 足した列は足したまま
    にする. 実演の記録で行動の歩数が変わったときは, その列だけを替える. 回の番号が無
    い記録で, 何回目かを新しく数えたときは, その列を足す

    Parameters
    ----------
    problem: dict
        読み直す前の問題の設定
    values: dict
        読み直した結果 (READING_KEYS の項目)
    columns: list[str]
        読み直したデータの列の名前

    Returns
    ----------
    names: list[str]
        使えるデータの列 (答えていないか, 読み込みの種類か, 時刻や録音の分け方か,
        1 件に集める配列か, フォルダの分け方が替わったら, 読んだ列の全て)
    """
    current = get_value(problem, "information.columns")
    before = get_value(problem, "data.options") or {}
    options = values.get("options") or {}
    divided = any(
        record is not None and bool(record.get("split")) != bool(
            options.get(option)
        ) for record, option in ((times_record(problem), TIMES_OPTION),
                                 (saved_sounds(problem), SECONDS_OPTION))
    ) or any(
        record is not None and any(before.get(key) != options.get(key)
                                   for key in keys)
        for record, keys in ((sets_record(problem), SET_OPTIONS),
                             (pairs_record(problem), (FOLDERS_OPTION,)))
    )
    if not isinstance(current, list) or not current or divided or get_value(
        problem, "data.loader"
    ) not in (None, values.get("loader")):
        return list(columns)
    old = action_columns(demonstrations_of(problem))
    new = action_columns(values.get("demonstrations") or {})
    names = [name for name in current if name not in old or name in new]
    made = [name for name in new if name not in old]
    runs = (values.get("reading") or {}).get("runs") or {}
    if runs.get("counted") and get_value(problem, "data.reading.runs") is None:
        made.append(runs["column"])
    added = [name for name in made if name not in names]
    if added:
        order = {name: index for index, name in enumerate(columns)}
        names = sorted(names + added,
                       key=lambda name: order.get(name, len(order)))

    return names


def overlay_data(problem: dict, attached: dict, keep: bool = False) -> dict:
    """
    別に読んだデータの結果を, 今の問題の設定に重ねる関数

    大きなデータを読んでいる間に進んだ答えを残すために使う. データの場所,
    読んだ結果, 使えるデータの列と, 実演の記録から決まる答えだけを替える

    Parameters
    ----------
    problem: dict
        今の問題の設定 (元は変えない)
    attached: dict
        attach_data か reread_data が返した問題の設定 (元は変えない)
    keep: bool = False
        使えるデータの列の今の答えを残すか (読み直しなら True. 新しく
        入れたデータなら, 読んだ列の全てに替えるので False)

    Returns
    ----------
    updated: dict
        重ねた問題の設定 (keep なら, 読み直している間に別のデータを入れたか
        外していれば, 今の設定のまま)
    """
    problem = upgrade_problem(problem)
    for item in (problem, attached):
        require_single(item, "データの読み込み")
    if keep and get_value(problem, "data.source") != get_value(
        attached, "data.source"
    ):
        return copy.deepcopy(problem)

    # 読んだ結果でない data の項目 (レシピなど) は今のまま. ファイルの組の
    # データセットは列を持たない
    values = {key: get_value(attached, f"data.{key}") for key in READING_KEYS}
    columns = get_value(attached, "information.columns")
    if values["loader"] == ITEMS_LOADER or not isinstance(columns, list):
        columns = None
    elif keep:
        columns = kept_columns(problem, values, columns)
    updated = put_reading(
        problem, get_value(attached, "data.source"), values, columns
    )

    # 読み方の設定で渡した歩数と, 目標の写真にするカメラ (attach_data が答えにす
    # る)
    for key in () if keep else (AHEAD, GOAL):
        if get_value(updated, key) is None:
            set_value(updated, key, get_value(attached, key))

    return updated


def data_changes(before: dict, after: dict) -> list[dict]:
    """
    データを読み直す前と後で変わった項目を, 画面に出す文と一緒に返す関数

    Parameters
    ----------
    before: dict
        読み直す前の問題の設定
    after: dict
        読み直した問題の設定

    Returns
    ----------
    changes: list[dict]
        変わった項目の並び (画面に出る順. 答えで選んでいた列がデータに無く
        なったことは最後). id (項目の場所), title (問いの題か
        項目の名前), before, after (値. 無ければ None), text (何が変わったか
        の文). データの場所, ファイルの大きさと時刻, 読み直した後に聞かない
        問い, 配列や画像の列, 使う人が問いで答えた歩数は含めない
    """
    before, after = upgrade_problem(before), upgrade_problem(after)
    titles = {**READING_TITLES, **{
        question["id"]: worded(after, question)["title"]
        for question in QUESTIONS if question["id"] != "data.source"
    }}
    labels = {question["id"]: {
        str(choice["value"]): choice["label"]
        for choice in question.get("choices") or []
        if isinstance(choice, dict)
    } for question in QUESTIONS}

    # 配列や画像の列は, ファイルの場所や値の範囲の一覧で, 使う人は選ばない
    if get_value(after, "data.loader") in CONTENT_LOADERS:
        titles.pop("information.columns")
    changes = []
    for key, title in titles.items():
        old, new = get_value(before, key), get_value(after, key)
        if key == "data.options":
            old, new = without_answers(old), without_answers(new)
        if old == new or key in BY_ID and not applies(after, BY_ID[key]):
            continue
        shown = title if key in READING_TITLES else quoted(title)
        changes.append({
            "id": key, "title": title, "before": copy.deepcopy(old),
            "after": copy.deepcopy(new),
            "text": change_text(key, shown, old, new, labels.get(key, {})),
        })
    changes += lost_columns(before, after, titles)

    return changes


def lost_columns(
    before: dict, after: dict, titles: dict[str, str]
) -> list[dict]:
    """
    表から配列のようにデータの読み方が替わって, 答えで選んでいた列がデータに
    無くなったことを, 画面に出す文と一緒に返す関数

    答えは残るので, 前と後の値は変わらない

    Parameters
    ----------
    before: dict
        読み直す前の問題の設定 (バージョン 2)
    after: dict
        読み直した問題の設定 (バージョン 2)
    titles: dict[str, str]
        問いの識別子から題

    Returns
    ----------
    changes: list[dict]
        data_changes と同じ形の並び (選んでいた列が全て残れば空)
    """
    loader = get_value(before, "data.loader")
    columns = get_value(after, "information.columns")
    if loader in (None, get_value(after, "data.loader")) or not isinstance(
        columns, list
    ):
        return []
    changes = []
    for question in QUESTIONS:
        key = question["id"]
        value = active_value(before, key)
        if question["kind"] not in ("column", "columns") or not value:
            continue
        names = [name for name in (
            value if isinstance(value, list) else [value]
        ) if name not in columns]
        if not names:
            continue
        shown = "".join(f"「{name}」" for name in names[:LISTED])
        if len(names) > LISTED:
            shown += f"など {len(names)} 個"
        place = ("目的変数に" if key == TARGET_COLUMN
                 else f"{quoted(titles[key])}で")
        changes.append({
            "id": key, "title": titles[key], "before": copy.deepcopy(value),
            "after": copy.deepcopy(get_value(after, key)),
            "text": f"{place}選んでいた{shown}は、データに無くなりました。",
        })

    return changes


def without_answers(options: Any) -> Any:
    """
    読み方の設定から, 問いで答えた, まとめる歩数と目標の写真のカメラを除いて返す
    関数

    Parameters
    ----------
    options: Any
        読み方の設定 (無ければ None)

    Returns
    ----------
    options: Any
        除いた設定 (ほかに無ければ None)
    """
    if isinstance(options, dict):
        options = {key: value for key, value in options.items()
                   if key not in (STEPS_OPTION, GOAL_OPTION)} or None

    return options


def change_text(
    key: str, title: str, before: Any, after: Any, labels: dict[str, str]
) -> str:
    """
    変わった項目 1 つを, 画面に出す文にする関数

    Parameters
    ----------
    key: str
        項目の場所
    title: str
        項目の名前 (問いなら, かぎ括弧で囲んだ題)
    before: Any
        前の値
    after: Any
        今の値
    labels: dict[str, str]
        選択肢の値から名前

    Returns
    ----------
    text: str
        「時刻の間隔: 1 日 → 31 日」の形の文. 名前の並びは, 増えたものと
        減ったもの. 画面の言葉で書けない値なら, 変わったことだけ
    """
    if key == "data.options":
        text = options_text(title, before or {}, after or {})
        return text
    if not (is_plain(before) and is_plain(after)):
        text = f"{title}が変わりました。"
        return text

    # 名前の並びは長くなるので, 前と後の全ては書かない
    names = [value or [] for value in (before, after)]
    if all(isinstance(value, list) for value in names):
        old, new = ([labels.get(str(name), str(name)) for name in value]
                    for value in names)
        moves = [(listed([name for name in new if name not in old]), "追加"),
                 (listed([name for name in old if name not in new]), "削除")]
        parts = [f"{shown}を{verb}" for shown, verb in moves if shown]
        text = f"{title}: {'、'.join(parts) or '順番だけが変わりました。'}"
        return text
    text = (f"{title}: {value_text(key, before, labels)} → "
            f"{value_text(key, after, labels)}")

    return text


def is_plain(value: Any) -> bool:
    """
    値をそのまま文に書けるかを返す関数

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    plain: bool
        文字列, 数, 真偽値か, 文字列と数だけのリスト, または None か.
        辞書は内部のキーを持つので書けない
    """
    items = value if isinstance(value, list) else [value]
    plain = value is None or all(isinstance(item, (str, int, float))
                                 for item in items)

    return plain


def options_text(title: str, before: dict, after: dict) -> str:
    """
    読み方の設定の変わった分を, 画面に出す文にする関数

    Parameters
    ----------
    title: str
        項目の名前
    before: dict
        前の設定
    after: dict
        今の設定

    Returns
    ----------
    text: str
        「読み方の設定の「配列の名前」: x → 指定なし」の形の文. 名前か値を
        画面の言葉で書けない設定が 1 つでもあれば, 変わったことだけを書く
    """
    # 設定の内部のキーと値は, コードを書かない人には読めないので出さない
    try:
        known = import_eda().OPTION_NAMES
    except ValueError:
        known = {}
    parts = []
    for key in {**before, **after}:
        if key in before and key in after and before[key] == after[key]:
            continue
        old, new = option_text(key, before), option_text(key, after)
        if key not in known or old is None or new is None:
            return f"{title}が変わりました。"
        parts.append(f"「{known[key]}」: {old} → {new}")
    text = f"{title}の{'、'.join(parts)}"

    return text


def option_text(key: str, options: dict) -> Optional[str]:
    """
    読み方の設定の値 1 つを, 画面に出す文にする関数

    Parameters
    ----------
    key: str
        設定の内部のキー
    options: dict
        読み方の設定

    Returns
    ----------
    text: Optional[str]
        値の文 (画面の言葉で書けなければ None)
    """
    # 空白だけの値 (区切り文字のタブなど) は, 書いても見えない
    if key not in options:
        return "指定なし"
    value = options[key]
    if not is_plain(value) or not str(value).strip():
        text = None
    elif isinstance(value, list):
        text = listed([str(item) for item in value]).strip() or "なし"
    else:
        text = value_text("data.options", value, OPTION_VALUES.get(key, {}))

    return text


def listed(names: list[str]) -> str:
    """
    助詞の前に置く, 名前の並びの文を作る関数 (初めの LISTED 個だけ書く)

    Parameters
    ----------
    names: list[str]
        名前の並び

    Returns
    ----------
    text: str
        「a、b 」か「a、b、c など 12 個」の形の文 (空なら空の文字列)
    """
    # 名前と助詞の間は空ける
    text = "、".join(names[:LISTED])
    if len(names) > LISTED:
        text += f" など {len(names)} 個"
    elif names:
        text += " "

    return text


def value_text(key: str, value: Any, labels: dict[str, str]) -> str:
    """
    項目の値 1 つを, 画面に出す文にする関数

    Parameters
    ----------
    key: str
        項目の場所
    value: Any
        値
    labels: dict[str, str]
        選択肢の値から名前

    Returns
    ----------
    text: str
        選択肢なら名前, 時刻の間隔なら単位を付けた数, 読み方ならデータの種類
        (無ければ「なし」)
    """
    if not is_answered(value):
        text = "なし"
    elif key == "data.interval_seconds":
        text = span_text(value)
    elif key == "data.loader":
        kind = {**INPUT_LOADERS, **CONTENT_LOADERS}.get(value, "table")
        text = INPUT_NAMES[kind]
    elif isinstance(value, bool):
        text = "はい" if value else "いいえ"
    else:
        text = labels.get(str(value), str(value))

    return text


def span_text(seconds: float) -> str:
    """
    秒の長さを, 割り切れる最も大きい単位で書く関数

    Parameters
    ----------
    seconds: float
        長さ (秒)

    Returns
    ----------
    text: str
        「31 日」「10 分」「0.02 秒」の形の文
    """
    size, unit = next(
        ((size, unit) for size, unit in TIME_UNITS if seconds % size == 0),
        (1, "秒")
    )
    text = f"{seconds / size:g} {unit}"

    return text
