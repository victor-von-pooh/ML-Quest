# 数値の配列のフォルダか .npz で, どの配列を集めて 1 件にするかの決定. 部品にかかる
# 力, 形, 温度の分布から動いた量を求める課題では, 1 件に 2 種類以上の配列を使う.
# 種類ごとのフォルダもクラスごとのフォルダも中のファイルの名前がそろうので, 名前だ
# けでは見分けられない. 読み方を件の数と一緒に見せて聞き, 答えで読み直す
import copy
from pathlib import Path
from typing import Any, Optional

from ml_quest.array_actions import (
    action_choice, follows_action, is_counter, is_later, lead_of, next_names,
    state_pairs
)
from ml_quest.array_times import FOLDER_LOADER
from ml_quest.compose_flat import direct_names, reached
from ml_quest.compose_names import CONTENT_NAMES, TARGET_NAME
from ml_quest.compose_role import is_composed, read_composed
from ml_quest.folder_pairs import FOLDERS_OPTION, is_written
from ml_quest.form import COMPOSE
from ml_quest.known_kinds import ARRAYS
from ml_quest.problem import (
    GATHERED, NAMES_KEY, PART_DRAFTED, PART_SETTLED, active_value, applies,
    drafted_kind, get_value, held_input, is_answered, set_value, settled_role
)
from ml_quest.questions import (
    BY_ID, CONTENT_LOADERS, PART, SETS, SETS_TITLE, SOUGHT, SOUGHT_TITLE
)

# 入力と正解にする配列の設定の名前 (ML-EDA の OPTION_NAMES の写し. 同じことをテスト
# で確かめる)
INPUT_OPTION, TARGET_OPTION = "input", "target"

# 1 つの .npz の読み込みの名前と拡張子, 入力と正解のほかの配列も読むかの設定の名前
# (ML-EDA の写し)
FILE_LOADER, FILE_SUFFIX = "array_file", ".npz"
EXTRA_OPTION = "extra_arrays"

# 全ての件をまとめた .npy を配列ごとに置いたフォルダを読む, 設定 FOLDERS_OPTION の
# 値 (ML-EDA の写し)
STACKED_WAY = "stacked"

# まとめた配列に見えるフォルダも, 1 つのファイルを 1 件として読む, 同じ設定の値
# (ML-EDA の写し)
CLASS_WAY = "class"

# 組の読み方で決まる, 読み込みの設定
SET_OPTIONS = (FOLDERS_OPTION, EXTRA_OPTION, INPUT_OPTION, TARGET_OPTION)

# 問いの値. 名前の並びを種類とみなすか, 種類と計算を入れ替えるか, 1 つのファイルを
# 1 件とするか, .npz の初めの配列だけを表として読むか
KINDS_WAY, SWAPPED_WAY, SINGLE_WAY = "kinds", "swapped", "single"
TABLE_WAY = "table"

# 正解の種類の問いの識別子と, 配列を出す課題の答え
TARGET_KIND, ARRAY_TARGET = f"{PART}.target.kind", "array"

# 選択肢と文に並べる, 種類の名前の数
SHOWN_KINDS = 6

# 役割の問いの識別子
ROLE = f"{PART}.role"


def with_sets(
    problem: dict, location: Path, options: dict, loader: Optional[str],
    eda: Any, origin: Optional[Path] = None
) -> tuple[dict, Optional[dict]]:
    """
    1 件に 2 種類以上の配列がそろうフォルダか .npz を, 組として読む設定を返す関数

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
    origin: Optional[Path] = None
        元のデータの場所 (コピーして入れるときだけ)

    Returns
    ----------
    result: tuple[dict, Optional[dict]]
        読み方の設定 (組として読まなければ渡されたまま) と, 後で答え直されたかを
        調べるための記録. 組に見えないか, 読み方を設定で選んでいれば記録は None

        - ML-EDA の guess_kinds の結果 (files, clear, readings と, 答えなくても
          組として読むフォルダでは plain)
        - way: 読んだときの問いの値
        - sought: 求めたい配列. 選んでいなければ None
        - settled: 読み方が 1 つしか無く, まとめ方を聞かないか
        - gathered: 種類の数を, 役割を自動で決めるのに使うか
        - asks: 予測でも組として読めば, 求めたい配列を聞くか

        readings の項目には, 正解を名前で決めたかの named を足す. 動作の配列が
        あれば, with_action の acts と with_goal の leads も足す
    """
    seen = is_seen(problem, location, origin)
    packed = location.is_file() and location.suffix.lower() == FILE_SUFFIX
    held = held_input(problem) if seen and packed else {}
    if held and held[INPUT_OPTION] not in eda.arrays.file_headers(location):
        # 同じ場所に, 別の配列のファイルを置き直した
        held = {}
    if {*SET_OPTIONS} & {*options} or not (location.is_dir() or packed):
        return {**options, **held}, None
    name = loader or next(
        (item["loader"] for item in eda.detect(location, **options)), ""
    )
    guess = eda.guess_kinds(location) if (
        name in (FOLDER_LOADER, FILE_LOADER)
    ) else None
    if guess is None:
        # 組として読まない前の問題には, 向きの記録が無い
        return {**options, **held}, None
    record = {**guess, "way": SINGLE_WAY, "sought": None, "readings": [
        {**item, "named": is_named(item, eda)} for item in guess["readings"]
    ]}
    if is_settled(guess) and not guess.get("unsure"):
        record["settled"] = True
    old = sets_record(problem)
    if "asks" in (old or {}) or not is_same_place(problem, location):
        record["asks"] = len(record["readings"][0]["names"]) > 1
    if old is not None and old.get("values") and same_sets(old, record):
        record["values"] = old["values"]
        record["numbers"] = [name for name in old.get("numbers") or []
                             if name in record["readings"][0]["names"]]
    if gathers_inputs(problem, location, record):
        record["gathered"] = True
    record = with_action(problem, held_turns(problem, record, seen), seen)
    if composes_with(problem, record):
        record |= {"way": chosen_way(problem, record)}
        record = with_goal(problem, record, seen)
        if record.get("unsure") and record["way"] == SINGLE_WAY:
            options = {**options, FOLDERS_OPTION: CLASS_WAY}
    elif predicts_arrays(problem, record):
        record |= {"way": predicted_way(problem, record)}
        record |= {"sought": predicted_sought(problem, record)}
    options = set_options(options, record)

    return options, record


def is_named(reading: dict, eda: Any) -> bool:
    """
    正解にした配列を, ML-EDA が名前で決めたかを返す関数

    名前で決まらない 2 種類の配列では, ML-EDA は名前の順で後の方を正解にする

    Parameters
    ----------
    reading: dict
        ML-EDA の guess_kinds の結果の, 読み方の 1 つ
    eda: Any
        ML-EDA のモジュール

    Returns
    ----------
    named: bool
        正解か, 残りの 1 種類が入力だと分かる名前なら True
    """
    pairs, target = eda.filepairs, reading["target"]
    named = target is not None and bool(
        pairs.is_known(target, pairs.ANSWER_WORDS)
        or len(reading["names"]) == 2
        and pairs.is_known(reading["main"], pairs.MAIN_WORDS)
    )

    return named


def held_turns(problem: dict, record: dict, seen: bool) -> dict:
    """
    前に入れたデータを読み直すときに, 入力と正解の向きを前のままにして返す関数

    ML-EDA が名前から選ぶ入力は, 新しくすると変わることがある. next_obs が obs より前
    に並ぶデータを前に入れた問題では, 手で直した式の名前が, 別の配列を指してしまう

    Parameters
    ----------
    problem: dict
        データを入れる前の問題の設定
    record: dict
        これから残す, with_sets の記録
    seen: bool
        前に入れたデータを, もう一度読むところか (is_seen)

    Returns
    ----------
    record: dict
        先頭の入力が前の記録と違う読み方を, 前の names, main, target, named にし, 先
        頭の入力を設定で選んだ記録. 違わないか, 初めて読むデータなら元のまま
    """
    old = sets_record(problem) if seen else None
    if old is None or not same_sets(old, record):
        return record
    readings = [*record["readings"]]
    for place, (item, before) in enumerate(zip(readings, old["readings"])):
        if item["main"] == before["main"] or (
            {*item["names"]} != {*before["names"]}
        ):
            continue
        readings[place] = {
            **item, **{key: before[key] for key in (
                "names", "main", "target", "named"
            ) if key in before},
            "options": {**item["options"], INPUT_OPTION: before["main"]}
        }
    record = {**record, "readings": readings}

    return record


def with_action(problem: dict, record: dict, seen: bool) -> dict:
    """
    動作か次の状態を仮に求めるときの入力と正解を, 読み方の記録に足して返す関数

    Parameters
    ----------
    problem: dict
        データを入れる前の問題の設定
    record: dict
        これから残す記録
    seen: bool
        前に入れたデータを, もう一度読むところか (is_seen)

    Returns
    ----------
    record: dict
        readings の項目に action (array_actions の action_choice) と, acts (仮に
        選んだ動作の配列を正解にして読むか) を足した記録. 動作の配列が無いか, この
        決まりの前に入れたデータなら, 向きを変えないように元のまま
    """
    # 前は表として読んだデータには, 変えてはいけない配列の向きが無い
    numbers = record.get("numbers") or []
    choices = [action_choice(item, numbers) for item in record["readings"]]
    old = sets_record(problem)
    alike = seen and (same_sets(old, record) if old is not None else (
        CONTENT_LOADERS.get(get_value(problem, "data.loader")) == "array"
    ))
    if not any(choices) or alike and "acts" not in (old or {}):
        return record
    if alike:
        held = [item.get("action") for item in old["readings"]]
        held += [None] * (len(choices) - len(held))
        choices = [
            before if choice and before and (
                before["target"] == choice["target"]
            ) else choice for before, choice in zip(held, choices)
        ]
    record = {**record, "acts": None, "readings": [
        item if choice is None else {**item, "action": choice}
        for item, choice in zip(record["readings"], choices)
    ]}

    return record


def with_goal(problem: dict, record: dict, seen: bool) -> dict:
    """
    式で組み立てる課題の今の答えで, 求めたい配列を決め, 読み方の記録に足して返す関数

    Parameters
    ----------
    problem: dict
        データを入れる前の問題の設定
    record: dict
        with_action の記録 (way は, 今の答えでの読み方)
    seen: bool
        前に入れたデータを, もう一度読むところか (is_seen)

    Returns
    ----------
    record: dict
        sought (選んだ配列) と, 動作の配列があれば acts (seeks_action の結果), 先頭
        の入力を替えるなら leads (goal_lead の結果), 1 種類だけの配列を条件の値から
        求めるなら alone を足した記録. この決まりの前に同じ配列を選んで読んだデータ
        なら, 書いた式の名前が変わらないように leads と alone は足さない
    """
    record = {key: value for key, value in record.items()
              if key not in ("leads", "alone")}
    record["sought"] = chosen_sought(problem, record)
    if "acts" in record:
        record["acts"] = seeks_action(problem, record)
    old, lead = sets_record(problem), goal_lead(record)
    same = seen and old is not None and goal_name(old) == goal_name(record)
    if same:
        lead = old.get("leads")
        names = (reading_of(record) or {"names": []})["names"]
        lead = lead if lead in names else None
    if lead is not None:
        record["leads"] = lead
    if record["sought"] is not None and (
        record["sought"] == lone_field(record)
    ) and not (same and "alone" not in old):
        record["alone"] = True

    return record


def goal_lead(record: dict) -> Optional[str]:
    """
    読み方の 1 つ目の配列の代わりに, 先頭の入力にする配列の名前を返す関数

    フォルダの中は名前の順なので, next_obs や episode が先頭になることがある. .npz
    では入力らしい名前の配列を求めると, 入力にも同じ配列が選ばれる

    Parameters
    ----------
    record: dict
        sought と acts を決めた with_action の記録

    Returns
    ----------
    lead: Optional[str]
        動作の結果を求めるなら, 動作を求めるときの先頭の入力. ほかでは, 番号でない
        初めの配列. 替えなくてよければ None
    """
    reading = reading_of(record)
    if reading is None or record.get("acts") or (
        reading["main"] == lone_field(record)
    ):
        return None
    if action_before(record) is not None:
        lead = reading["action"]["input"]
        return lead
    goal, main = record["sought"] or reading["target"], reading["main"]
    lead = lead_of(name for name in reading["names"] if name != goal)
    turned = main == goal and reading["options"].get(EXTRA_OPTION)
    lead = lead if lead is not None and (
        turned or is_counter(main) and not is_counter(lead)
    ) else None

    return lead


def seeks_action(problem: dict, record: dict) -> bool:
    """
    式で組み立てる課題の今の答えで, 動作の配列を正解にするかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    record: dict
        with_action の記録 (way と sought は, 今の答えでの読み方)

    Returns
    ----------
    seeks: bool
        求めたい配列に動作を選んでいるか, 答えていなければ True. 動作の配列の名前を
        自分で式に書いていれば, その名前で使えるように False. 1 件に 1 つの文字の
        動作は, そのままでは正解にできないので False
    """
    choice = (reading_of(record) or {}).get("action")
    if choice is None or record["sought"] is not None:
        seeks = choice is not None and record["sought"] == choice["target"]
        return seeks
    if choice["target"] in (record.get("numbers") or []):
        old = sets_record(problem)
        held = old is not None and old.get("acts") and same_sets(old, record)
        others = [TARGET_NAME, *([] if held else [choice["target"]])]
        seeks = drafted_kind(problem) is not None or not (
            is_written(problem, others)
        )
        return seeks
    if choice["target"] in (record.get("values") or []):
        return False
    seeks = is_written(problem, [TARGET_NAME]) or not is_written(
        problem, [choice["target"]]
    )

    return seeks


def set_options(options: dict, record: dict) -> dict:
    """
    読み方の設定に, 組の読み方で決まるものを足して返す関数

    Parameters
    ----------
    options: dict
        読み方の設定
    record: dict
        with_sets の記録

    Returns
    ----------
    options: dict
        足した設定 (1 つのファイルを 1 件とするなら, 渡されたまま)
    """
    reading = reading_of(record)
    if reading is None:
        return options
    options = {**options, **reading["options"]}
    if record.get("acts"):
        options |= {INPUT_OPTION: reading["action"]["input"],
                    TARGET_OPTION: reading["action"]["target"]}
        return options
    if record.get("alone"):
        return options
    if record["sought"] is not None:
        options[TARGET_OPTION] = record["sought"]
    if record.get("leads"):
        options[INPUT_OPTION] = record["leads"]
    if options.get(INPUT_OPTION) == record["sought"]:
        # 種類を見分けるために選んだ入力を, 正解に替えたとき
        options.pop(INPUT_OPTION, None)
        options |= {INPUT_OPTION: next(
            item for item in reading["names"] if item != record["sought"]
        )} if INPUT_OPTION in reading["options"] else {}

    return options


def apart_sets(problem: dict, record: Optional[dict]) -> Optional[dict]:
    """
    1 つのファイルを 1 件としては読めなかったデータを, 組として読む記録を返す関数

    断面と寸法や, 力の場と 1 件に 1 つの速さのように, 種類ごとに形が違うデータは,
    1 種類の配列だけを使うテンプレートでも, 組にするほかに読み方が無い

    Parameters
    ----------
    problem: dict
        データを入れる前の問題の設定
    record: Optional[dict]
        読めなかったときの with_sets の記録

    Returns
    ----------
    record: Optional[dict]
        way を組にし, apart を足した記録. 種類と件を名前と形から決められないか,
        自分で読み方を選んでいるか, もう組として読んでいたなら None
    """
    if record is None or not record["clear"] or (
        record["way"] != SINGLE_WAY or composes_with(problem, record)
    ):
        return None
    record = {**record, "way": predicted_way(problem, record), "apart": True}
    record["sought"] = predicted_sought(problem, record)

    return record


def told_sets(
    problem: dict, record: dict, values: list[str], numbers: list[str],
    seen: bool
) -> dict:
    """
    読んで分かった, 表の列にした種類の名前を, 記録に足して返す関数

    Parameters
    ----------
    problem: dict
        データを入れる前の問題の設定
    record: dict
        読んだときの記録
    values: list[str]
        1 件に 1 つの値なので, 表の列にした種類の名前
    numbers: list[str]
        値のうち, 式で組み立てる課題で求めたい配列に選べる数の名前
    seen: bool
        前に入れたデータを, もう一度読むところか (is_seen)

    Returns
    ----------
    record: dict
        values と numbers と, 組にして読んだなら apart を足し, asks と sought と
        acts を決め直した記録
    """
    lead = given_value(record)
    if lead is not None and lead not in values:
        values, numbers = [*values, lead], [*numbers, lead]
    record = {key: value for key, value in record.items() if key != "values"}
    record["numbers"] = numbers
    if values:
        record["values"] = values
    if values and record["way"] != SINGLE_WAY:
        record["apart"] = True
    if "asks" in record:
        fields = {*record["readings"][0]["names"]} - {*values}
        record["asks"] = len(fields) > 1
    record = with_action(problem, record, seen)
    if composes_with(problem, record):
        record = with_goal(problem, record, seen)
    elif record["way"] != SINGLE_WAY:
        record["sought"] = predicted_sought(problem, record)

    return record


def given_value(record: dict) -> Optional[str]:
    """
    仮に次の状態を求めるときに, 先頭の入力の配列として読んだ, 1 件に 1 つの値の名
    前を返す関数

    表の列には入らないので, 数えないと, ほかの配列を選び直したときに, 場などの 1 種
    類だけの配列を条件の値から求める読み方にならない

    Parameters
    ----------
    record: dict
        読んだときの, with_sets の記録

    Returns
    ----------
    name: Optional[str]
        名前 (次の状態を仮に求めていないか, 先頭の入力が値でなければ None)
    """
    reading = reading_of(record) or {}
    action = reading.get("action") if record.get("acts") else None
    name = action["input"] if action is not None and (
        follows_action(action["target"])
        and action["input"] in (reading.get("values") or [])
    ) else None

    return name


def predicts_arrays(problem: dict, record: dict) -> bool:
    """
    「予測する」で配列を出す課題で, 組にした 1 件から正解の配列を選ぶかを返す関数

    1 つのファイルを 1 件とすると, 入力の配列ごとの正解が無く, 学習できない. クラス
    ごとのフォルダかもしれないと迷う名前でも, 組にする

    Parameters
    ----------
    problem: dict
        問題の設定
    record: dict
        with_sets の記録

    Returns
    ----------
    predicts: bool
        選ぶなら True. 名前で分かる入力と正解だけを読むデータと, asks の無い前の
        記録なら, 前の読み方を変えない
    """
    paired = record.get("plain") is not None and not (
        record.get("settled") or record.get("unsure")
    )
    predicts = record.get("asks") is True and not paired and (
        not is_composed(problem)
        and active_value(problem, TARGET_KIND) == ARRAY_TARGET
    )

    return predicts


def predicted_way(problem: dict, record: dict) -> str:
    """
    予測に使う課題で, 組にして読むときの, 組の読み方を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    record: dict
        with_sets の記録

    Returns
    ----------
    way: str
        問いの値 (1 つのファイルを 1 件とする答えは, 式で組み立てる課題だけのもの
        なので使わない)
    """
    way = chosen_way(problem, record)
    way = KINDS_WAY if way == SINGLE_WAY else way

    return way


def predicted_sought(problem: dict, record: dict) -> Optional[str]:
    """
    予測に使う課題で, 今の答えでの求めたい配列を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    record: dict
        way が kinds の記録

    Returns
    ----------
    sought: Optional[str]
        種類の名前 (答えていないか, 配列が 1 種類しか無いか, 目的変数に選ぶ値の名
        前なら None)
    """
    sought = chosen_sought(problem, record)
    sought = sought if record.get("asks") and sought not in {
        *(record.get("values") or []), *(record.get("numbers") or [])
    } else None

    return sought


def is_settled(guess: dict) -> bool:
    """
    何も選ばなくても, 1 件に全ての種類の配列を集めて読むデータかを返す関数

    Parameters
    ----------
    guess: dict
        ML-EDA の guess_kinds の結果

    Returns
    ----------
    settled: bool
        全ての件をまとめた配列のように, 読み方が 1 つしか無ければ True
    """
    plain = guess.get("plain") or {}
    settled = sorted(plain.get("names") or []) == sorted(
        guess["readings"][0]["names"]
    )

    return settled


def chosen_role(problem: dict) -> bool:
    """
    役割を, 答えから自動で決めたのでなく, 自分で選んだかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    chosen: bool
        自分で選んだ役割があるなら True
    """
    role = get_value(problem, ROLE)
    chosen = role is not None and role != get_value(
        problem, f"{PART}.{PART_SETTLED}"
    )

    return chosen


def is_same_place(problem: dict, location: Path) -> bool:
    """
    前に入れたデータを読み直すところかを返す関数

    Parameters
    ----------
    problem: dict
        データを入れる前の問題の設定
    location: Path
        これから読むデータの場所

    Returns
    ----------
    same: bool
        読んだ記録があり, 場所も同じなら True
    """
    same = get_value(problem, "data.reading") is not None and (
        get_value(problem, "data.source") == str(location)
    )

    return same


def is_seen(
    problem: dict, location: Path, origin: Optional[Path] = None
) -> bool:
    """
    前に入れたデータを, 読み直すか入れ直すところかを返す関数

    Parameters
    ----------
    problem: dict
        データを入れる前の問題の設定
    location: Path
        これから読むデータの場所
    origin: Optional[Path] = None
        元のデータの場所 (コピーして入れるときだけ)

    Returns
    ----------
    seen: bool
        読んだ場所か元の場所が, 前に入れたデータと同じなら True
    """
    known = {get_value(problem, f"data.{key}") for key in (
        "source", "origin"
    )} - {None}
    seen = bool(known & {str(location), str(origin)})

    return seen


def gathers_inputs(problem: dict, location: Path, record: dict) -> bool:
    """
    1 件に 2 種類以上の入力の配列がそろうことを, 役割を自動で決めるのに使うかを返
    す関数

    「予測する」のテンプレートは入力の配列を 1 種類しか使わないので, 自動で入ると,
    気付かないうちに残りの配列を使わないモデルになる

    Parameters
    ----------
    problem: dict
        データを入れる前の問題の設定
    location: Path
        データの場所
    record: dict
        ML-EDA の guess_kinds の結果

    Returns
    ----------
    gathered: bool
        正解のほかに 2 種類以上の配列があるなら True. 役割を自分で選んでいるか,
        読み直しなら, 前の問題の答えを変えないように前の記録のまま
    """
    if not record["clear"] or len(record["readings"][0]["names"]) < 3:
        return False
    if is_same_place(problem, location):
        gathered = get_value(problem, GATHERED) is True
        return gathered
    gathered = not chosen_role(problem)

    return gathered


def composes_with(problem: dict, record: dict) -> bool:
    """
    データを入れた後の役割が, 「式で組み立てる」かを返す関数

    Parameters
    ----------
    problem: dict
        データを入れる前の問題の設定
    record: dict
        これから残す, with_sets の記録

    Returns
    ----------
    composed: bool
        自分で選んだ役割か, 記録を入れて自動で決め直した役割がそうなら True
    """
    if chosen_role(problem):
        composed = is_composed(problem)
        return composed
    planned = copy.deepcopy(problem)
    set_value(planned, "data.reading", {"sets": record})
    composed = settled_role(planned) == COMPOSE

    return composed


def goal_names(record: dict) -> list[str]:
    """
    式で組み立てる課題で, 求めたい配列に選べる名前を返す関数

    Parameters
    ----------
    record: dict
        with_sets の記録

    Returns
    ----------
    names: list[str]
        今の読み方の, 種類と 1 件に 1 つの数の名前 (組として読んでいなければ空. 配
        列が 1 種類だけなら, それを求めるのに使える数があるときだけ入れる. 記録の番
        号と, 報酬のように後で分かる値は数えない. 1 件に 1 つの動作の記録では, 動作
        から観測を求めることは無いので入れない)
    """
    reading = reading_of(record)
    if reading is None:
        return []
    numbers = record.get("numbers")
    names = [*reading["names"], *(
        name for name in numbers or [] if name not in reading["names"]
    )]
    # action には, 動作の配列が無ければ, 仮に求める次の状態が入る
    goal = (reading.get("action") or {}).get("target")
    lone = lone_field(record)
    given = numbers is None or any(
        not is_counter(name) and not is_later(name) for name in numbers
    ) and (goal is None or goal == lone or follows_action(goal))
    names = names if given else [name for name in names if name != lone]

    return names


def lone_field(record: dict) -> Optional[str]:
    """
    1 件に 1 種類だけの配列の名前を返す関数

    条件の値からこの配列を求めるときは, ML-EDA に正解の配列として渡さない. 渡すと,
    入力にする配列が無いので, 値の 1 つを配列として読む

    Parameters
    ----------
    record: dict
        with_sets の記録

    Returns
    ----------
    name: Optional[str]
        配列の名前 (組として読んでいないか, 1 件に 1 つの値のほかに 2 種類以上の配列
        があれば None)
    """
    reading = reading_of(record) or {"names": []}
    values = {*(record.get("values") or reading.get("values") or [])}
    fields = [name for name in reading["names"] if name not in values]
    name = fields[0] if len(fields) == 1 else None

    return name


def named_field(
    source: Optional[dict], numbers: dict[str, str]
) -> Optional[str]:
    """
    まとめた配列の x.npy と y.npy のうち, 名前で正解と分かる場の名前を返す関数

    値が x で場が y のとき, ML-EDA は求めたい配列を選ばせず, 1 種類だけの場を入力とし
    て読む

    Parameters
    ----------
    source: Optional[dict]
        ML-EDA の読み込みの記録 (求めたい配列を聞かず, 正解の値も無いデータのもの)
    numbers: dict[str, str]
        content_shapes の single_numbers の結果

    Returns
    ----------
    name: Optional[str]
        場の名前 (まとめた配列でないか, 場が 1 種類でないか, 場を決められる値が無けれ
        ば None)
    """
    kinds = (source or {}).get("array_kinds") or {}
    given = [name for name in numbers
             if not is_counter(name) and not is_later(name)]
    name = kinds.get("main") if given and kinds.get("way") == STACKED_WAY and (
        kinds.get("names") == [kinds.get("main")]
    ) else None

    return name


def goal_name(record: Optional[dict]) -> Optional[str]:
    """
    選んだか, 仮に選んだ, 求めたい配列の名前を返す関数

    Parameters
    ----------
    record: Optional[dict]
        データを読んだときの, with_sets の記録 (無ければ None)

    Returns
    ----------
    name: Optional[str]
        仮に選んだ動作か, 選んだ種類か値の名前. 決まっていなければ None
    """
    if record is None or not record.get("acts"):
        name = (record or {}).get("sought")
        return name
    name = reading_of(record)["action"]["target"]

    return name


def action_before(record: Optional[dict]) -> Optional[str]:
    """
    求めるものを決めるときに, 次の状態や報酬がまだ分からないなら, その前に決まる配列
    の名前を返す関数

    Parameters
    ----------
    record: Optional[dict]
        データを読んだときの, with_sets の記録 (無ければ None)

    Returns
    ----------
    action: Optional[str]
        動作か, 動作の結果 (次の状態, 報酬, 終わったかの印) を求めるときの, 動作の配列
        の名前. 動作の配列が無く, 次の状態を仮に求めるデータなら, 求める配列の名前.
        ほかのものを求めるか, どちらも無いか, with_action の決まりの前に入れたデータ
        なら None
    """
    reading, goal = reading_of(record) if record else None, goal_name(record)
    choice = (reading or {}).get("action")
    action = choice["target"] if choice and goal is not None and (
        goal == choice["target"] or follows_action(goal)
    ) else None
    if action is not None and follows_action(action):
        action = goal

    return action


def joined_states(problem: dict) -> list[str]:
    """
    次の状態を仮に求めるデータで, 一緒に求めるほかの次の状態の配列の名前を返す関数

    位置と速度のように, 次の状態を 2 つ以上に分けて残した記録では, どれか 1 つだけ
    を求めても, その先の時刻を続けて求められない

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    joined: list[str]
        配列の名前 (求めたい配列を選んでいるか, 動作を仮に求めるなら無い. 複素数の配
        列と, 後ろを埋めて長さをそろえた配列と, 整数だけの正解は差の取り方が違うの
        で除く)
    """
    record, traits = sets_record(problem), get_value(problem, "data.shapes")
    goal = goal_name(record)
    if record is None or not record.get("acts") or record["sought"] or (
        goal is None or not follows_action(goal)
    ) or not isinstance(traits, dict):
        return []
    named = {trait.get("origin") or trait.get("column"): trait
             for trait in traits.values()}
    unlike = {name for name, trait in named.items() if not trait.get("shape")
              or {"complex", "padded", "integers", "few"} & {*trait}}
    joined = [name for name, _ in state_pairs(reading_of(record)["names"])
              if name != goal and name in named and name not in unlike
              and goal not in unlike]

    return joined


def reading_of(record: dict, way: Optional[str] = None) -> Optional[dict]:
    """
    記録のうち, 問いの値の読み方を返す関数

    Parameters
    ----------
    record: dict
        with_sets の記録
    way: Optional[str] = None
        問いの値 (None なら, データを読んだときのもの)

    Returns
    ----------
    reading: Optional[dict]
        names (種類の名前), main (入力), target (名前で分かる正解か None), items
        (件の数), options (読み方の設定). 1 つのファイルを 1 件とするか, その読み
        方が無ければ None
    """
    place = {KINDS_WAY: 0, SWAPPED_WAY: 1}.get(way or record["way"])
    readings = record["readings"]
    reading = readings[place] if (
        place is not None and place < len(readings)
    ) else None

    return reading


def sets_record(problem: dict) -> Optional[dict]:
    """
    データを読んだときの, 組に見える配列のフォルダの記録を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    record: Optional[dict]
        with_sets の記録 (無いか, 手で崩してあれば None)
    """
    reading = get_value(problem, "data.reading")
    record = reading.get("sets") if isinstance(reading, dict) else None
    if not isinstance(record, dict) or not isinstance(
        record.get("files"), int
    ):
        return None
    readings, plain = record.get("readings"), record.get("plain")
    whole = isinstance(readings, list) and bool(readings) and all(
        isinstance(item, dict) and isinstance(item.get("items"), int)
        and isinstance(item.get("names"), list)
        for item in [*readings, *([] if plain is None else [plain])]
    ) and all(
        isinstance(item.get("options"), dict) for item in readings
    ) and record.get("way") in (
        KINDS_WAY, SWAPPED_WAY, SINGLE_WAY,
        *([TABLE_WAY] if isinstance(record.get("table"), dict) else [])
    )
    record = record if whole else None

    return record


def same_sets(first: dict, second: dict) -> bool:
    """
    2 つの記録が, 同じ種類の配列のデータのものかを返す関数

    Parameters
    ----------
    first: dict
        with_sets の記録
    second: dict
        with_sets の記録

    Returns
    ----------
    same: bool
        一番もっともらしい読み方の, 種類の名前が同じなら True (件の数と, 名前の
        順は違ってもよい. .npz では, ファイルに入れた順に並ぶため)
    """
    names = [sorted(record["readings"][0]["names"])
             for record in (first, second)]
    same = names[0] == names[1]

    return same


def chosen_way(problem: dict, record: dict) -> str:
    """
    今の答えでの, 組の読み方を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (式で組み立てる課題)
    record: dict
        今のデータの記録 (with_sets の結果か, ML-EDA の guess_kinds の結果)

    Returns
    ----------
    way: str
        問いの値. 答えていなければ, 配列の種類と分かる名前か, その名前を式に書い
        てあるか, アプリが全てを使う式を作る課題のときだけ組とする (クラスごとのフォ
        ルダかもしれないため. 前に入れた, 別の種類のデータへの答えは使わない)
    """
    if record.get("settled"):
        return KINDS_WAY
    old, way = sets_record(problem), get_value(problem, SETS)
    if (old is None or same_sets(old, record)) and is_answered(way) and (
        way == (TABLE_WAY if "table" in record else SINGLE_WAY)
        or reading_of({**record, "way": way}) is not None
    ):
        return way
    known = record["clear"] or is_written(
        problem, record["readings"][0]["names"]
    ) or get_value(problem, f"{PART}.{PART_DRAFTED}") == ARRAYS
    way = KINDS_WAY if known else SINGLE_WAY

    return way


def chosen_sought(problem: dict, record: dict) -> Optional[str]:
    """
    今の答えでの, 求めたい配列の種類の名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    record: dict
        今のデータの記録 (way は, 今の答えでの読み方)

    Returns
    ----------
    sought: Optional[str]
        種類か, 1 件に 1 つの数の名前 (答えていないか, 組として読まないか, 今の読
        み方の名前でなければ None)
    """
    sought = get_value(problem, SOUGHT)
    sought = sought if sought in goal_names(record) else None

    return sought


def sets_changed(problem: dict) -> Optional[str]:
    """
    どのファイルを集めて 1 件にするかが, データを読んだときの答えから変わったかを
    返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    key: Optional[str]
        変えた答えの問いの識別子 (役割, まとめ方, 求めたい配列, 式で使うもののどれ
        か. 読み直しが要らなければ None. 機械学習を使わないと答えていれば, 役割の問
        いが無いので None)
    """
    record = sets_record(problem)
    if record is None or not applies(problem, BY_ID[ROLE]):
        return None
    composed = is_composed(problem)
    gathered = record.get("apart") is True or predicts_arrays(problem, record)
    way = chosen_way(problem, record) if composed else (
        predicted_way(problem, record) if gathered else SINGLE_WAY
    )
    if way != record["way"]:
        if composed:
            asked = is_answered(get_value(problem, SETS)) or (
                way == SINGLE_WAY or not record["clear"]
                or record["way"] == TABLE_WAY
            )
        else:
            # 役割か出すものの答えで, 組にするかが変わるとき以外
            asked = not {SINGLE_WAY, TABLE_WAY} & {way, record["way"]}
        key = SETS if asked else ROLE
        return key
    sought = chosen_sought(problem, record) if composed else (
        predicted_sought(problem, record) if gathered else None
    )
    key = None if sought == record.get("sought") else SOUGHT
    if key is None and "acts" in record:
        acts = composed and seeks_action(problem, record)
        if acts != bool(record["acts"]):
            # 式に動作の配列の名前を書いたときと, 役割が変わったとき
            written = composed and record["acts"] is not None
            key = NAMES_KEY if written else ROLE

    return key


def forget_sets(problem: dict, before: dict) -> None:
    """
    前に入れた別の種類のデータへの, まとめ方と求めたい配列の答えを消す関数

    Parameters
    ----------
    problem: dict
        データを入れた問題の設定 (書き換える)
    before: dict
        入れる前の問題の設定

    Returns
    ----------
    None
    """
    old, new = sets_record(before), sets_record(problem)
    if old is not None and (new is None or not same_sets(old, new)):
        for key in (SETS, SOUGHT):
            set_value(problem, key, None)


def named(names: list[str]) -> str:
    """
    種類の名前を, 画面の文に入れる数まで並べる関数

    Parameters
    ----------
    names: list[str]
        種類の名前

    Returns
    ----------
    text: str
        「、」で並べた名前 (多ければ, 残りの数を書く)
    """
    rest = len(names) - SHOWN_KINDS
    text = "、".join(names[:SHOWN_KINDS]) + (
        f"、ほか {rest:,} 個" if rest > 0 else ""
    )

    return text


def sets_choices(problem: dict, choices: list[dict]) -> list[dict]:
    """
    まとめ方の選択肢の言葉を, 入れたデータの名前と件の数に替えて返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    choices: list[dict]
        問いの元の選択肢

    Returns
    ----------
    worded: list[dict]
        言葉を替えた選択肢 (記録が無ければ元のまま)
    """
    record = sets_record(problem)
    if record is None:
        return choices
    if "table" in record:
        labels = table_labels(record)
        worded = [{**choice, "label": labels.get(
            choice["value"], choice["label"]
        )} for choice in choices]
        return worded
    worded = []
    for choice in choices:
        reading = reading_of({**record, "way": choice["value"]})
        plain = reading is None
        if not record.get("unsure"):
            reading = reading or record.get("plain")
        label = (
            f"1 つのファイルが 1 件 ({record['files']:,} 件として読みます)"
        ) if reading is None else (
            f"{named(reading['names'])} の {len(reading['names'])} つ"
            f"{'だけ' * plain}で 1 件 ({reading['items']:,} 件として読みます)"
        )
        worded.append({**choice, "label": label})

    return worded


def sets_help(problem: dict, text: str) -> str:
    """
    まとめ方の問いの説明を, 入れたデータの記録に合わせて返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    text: str
        組にしたフォルダやファイルの説明

    Returns
    ----------
    text: str
        画面の文 (表としても読める .npz でなければ, 受け取ったもの)
    """
    record = sets_record(problem)
    if record is not None and "table" in record:
        text = (
            "式で使う配列を選びます。画面では、答えるとデータを読み直します。"
        )

    return text


def table_labels(record: dict) -> dict[str, str]:
    """
    表としても読める .npz の, まとめ方の選択肢の言葉を返す関数

    Parameters
    ----------
    record: dict
        table のある記録

    Returns
    ----------
    labels: dict[str, str]
        問いの値から選択肢の言葉 (どの配列を使えるかを先に書く)
    """
    first, table = record["readings"][0], record["table"]
    labels = {
        KINDS_WAY: f"{named([*first['names'], *table['values']])} を使う "
                   f"({first['items']:,} 件として読みます)",
        TABLE_WAY: f"{table['name']} だけを表として読む "
                   f"(列は {column_text(table['columns'] or 1)})"
    }

    return labels


def column_text(columns: int) -> str:
    """
    .npz の配列を表として読むときの, 列の名前の並びを返す関数

    Parameters
    ----------
    columns: int
        列の数

    Returns
    ----------
    text: str
        x0 からの名前 (4 つ以上なら, 間を「…」で省く)
    """
    names = [f"x{index}" for index in range(columns)]
    text = "、".join(names if columns < 4 else [*names[:2], "…", names[-1]])

    return text


def sought_names(problem: dict) -> list[str]:
    """
    求めたい配列の候補を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    names: list[str]
        式で組み立てる課題では goal_names. 予測に使う課題では, 今の読み方の種類の
        名前 (組として読んでいなければ空. 目的変数に選ぶ 1 件に 1 つの値を除く)
    """
    record = sets_record(problem)
    if record is not None and is_composed(problem):
        names = goal_names(record)
        return names
    reading = None if record is None else reading_of(record)
    names = [] if reading is None else [
        name for name in reading["names"]
        if name not in (record.get("values") or [])
    ]

    return names


def sought_choices(problem: dict) -> list[dict]:
    """
    求めたい配列の選択肢を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    choices: list[dict]
        種類の名前の value と label の並び. 答えなくても正解として読んだ配列には,
        名前から決めたか, 仮に選んだだけかを書く (named の無い前の記録では, 正解と
        して読んだことだけ)
    """
    record = sets_record(problem)
    reading = None if record is None else reading_of(record)
    guessed = None if reading is None or record.get("sought") else (
        reading["action"]["target"] if record.get("acts")
        else reading.get("target")
    )
    told = "" if guessed is None else (
        " (名前から、仮に求めたい配列としました)"
    ) if record.get("acts") else {
        True: " (名前から、求めたい配列として読みました)",
        False: " (名前から決められないので、仮に求めたい配列としました)"
    }.get(reading.get("named"), " (求めたい配列として読みました)")
    guesses = [] if guessed is None else [guessed, *joined_states(problem)]
    choices = [{"value": name, "label": name + (told if (
        name in guesses
    ) else "")} for name in sought_names(problem)]

    return choices


def sought_help(problem: dict, text: str) -> str:
    """
    求めたい配列の問いの説明を, 入れたデータに合わせて返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    text: str
        元の説明

    Returns
    ----------
    text: str
        画面の文 (動作か次の状態を正解にして読んだデータに, ほかの次の状態の配列もあ
        れば, それを求める課題では選び直すことを足したもの)
    """
    record, joined = sets_record(problem), joined_states(problem)
    if joined:
        goals = named([goal_name(record), *joined])
        text += f"選ぶまでは、次の状態 ({goals}) をまとめて求めます。"
        return text
    states = [name for name in next_names(sought_names(problem))
              if name != goal_name(record)] if (
        record is not None and record.get("acts")
    ) else []
    if states:
        text += f"次の状態 ({named(states)}) を求めるなら、ここで選び直します。"

    return text


def action_note(problem: dict) -> Optional[tuple[str, str, str]]:
    """
    名前から, 動作の配列を仮に求めたい配列にしたことを伝える, 気付きの中身を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    note: Optional[tuple[str, str, str]]
        重大度, 問いの識別子, 画面の文. 仮に選んでいないか, 式で組み立てない課題なら
        None
    """
    record = sets_record(problem)
    if record is None or not record.get("acts") or record["sought"] or (
        not is_composed(problem)
    ):
        return None
    target, joined = goal_name(record), joined_states(problem)
    goals = " と ".join([str(target), *joined])
    other = "1 つだけを求めるか、ほかの配列を求める" if joined else "違う"
    note = "info", SOUGHT, (
        f"名前から、仮に {goals} を求めたい配列としました。{other}なら、"
        f"「{SOUGHT_TITLE}」で選び直してください。"
    )

    return note


def sought_fault(problem: dict) -> Optional[str]:
    """
    答えた求めたい配列の, 直す所を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    reason: Optional[str]
        入れたデータの種類の名前でないことを伝える画面の文 (直す所が無ければ
        None)
    """
    sought, names = get_value(problem, SOUGHT), sought_names(problem)
    reason = (
        f"{sought} は入れたデータの配列の種類の名前ではありません。"
        f"{named(names)} から選んでください。"
    ) if names and is_answered(sought) and sought not in names else None

    return reason


def use_names(problem: dict) -> Optional[set[str]]:
    """
    学習の後に使う値の式が, 途中の量の元までたどって使う名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (式で組み立てる課題)

    Returns
    ----------
    names: Optional[set[str]]
        名前 (使う値を書いていないか, 直す所のある行があれば None)
    """
    reading = read_composed(problem)
    if reading.faults or not reading.uses:
        return None
    direct = direct_names({"models": reading.models, "values": reading.values,
                           "loops": reading.loops})
    names = reached([item["formula"] for item in reading.uses.values()],
                    reading.models, direct)

    return names


def sets_note(problem: dict) -> Optional[tuple[str, str, str]]:
    """
    どのファイルを集めて 1 件としたかについて, 確認や答えが要ることを伝える, 気付
    きの中身を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    note: Optional[tuple[str, str, str]]
        重大度, 問いの識別子, 画面の文. 伝えることが無ければ None
    """
    record = sets_record(problem)
    if record is None:
        return None
    first = record["readings"][0]
    fields = {*first["names"]} - {*(record.get("values") or [])}
    if not is_composed(problem) and len(fields) < 2:
        # 1 件に 1 つの値は表の列なので, 1 種類の配列だけを使う課題でも使える
        return None
    if not is_composed(problem) and applies(problem, BY_ID[SOUGHT]):
        note = answer_note(problem, record)
        return note
    if not is_composed(problem):
        # クラスごとのフォルダを予測に使う課題では, 組にするように勧めない
        held = (
            f"1 件に使える配列が {len(first['names'])} つ "
            f"({named(first['names'])}) あります。"
        ) if first["options"].get(EXTRA_OPTION) or (
            first["options"].get(FOLDERS_OPTION) == STACKED_WAY
        ) else (
            f"名前の {named(first['names'])} の所だけが違う配列が "
            f"{first['items']:,} 組あります。"
        )
        note = ("info", "data.source", (
            f"{held}「予測する」などの学習のコードは"
            "入力に 1 種類の配列だけを使います。1 件に 2 種類以上の配列を使うな"
            "ら、役割を「式で組み立てる」にしてください。"
        )) if record["clear"] else None
        return note
    if record["way"] == SINGLE_WAY:
        plain = record.get("plain")
        read = (
            f"1 つのファイルを 1 件とし、{record['files']:,} 件として"
        ) if plain is None else (
            f"{named(plain['names'])} だけを使い、{plain['items']:,} 件として"
        )
        note = None if is_answered(get_value(problem, SETS)) else (
            "warning", SETS, (
                f"{read}読みました。1 件に {named(first['names'])} の "
                f"{len(first['names'])} つを使うなら、「{SETS_TITLE}」で選んでく"
                "ださい。"
            )
        )
        return note
    if record["way"] == TABLE_WAY:
        return None
    shapes = get_value(problem, "data.shapes") or {}
    main, used = CONTENT_NAMES["array"], use_names(problem)
    # 形の記録が無ければ, 求めたい配列を選んだかが分からない
    if used is None or not shapes or TARGET_NAME in shapes or main in used:
        note = table_note(problem, record)
        return note
    note = "warning", SOUGHT, (
        f"使う値の式に {main} ({reading_of(record)['main']} の配列) が出てきませ"
        "んが、新しいデータで計算するときにも、この配列のファイルが要ります。求め"
        f"たい配列なら、「{SOUGHT_TITLE}」で選んでください。選ぶと、その配列の無"
        "い新しいデータでも計算できます。"
    )

    return note


def table_note(problem: dict, record: dict) -> Optional[tuple[str, str, str]]:
    """
    表としても読める .npz の, 全ての配列を読んだことと選び直す所を伝える, 気付きの
    中身を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    record: dict
        組として読んだ記録

    Returns
    ----------
    note: Optional[tuple[str, str, str]]
        重大度, 問いの識別子, 画面の文. 読み方が 1 つしか無いか, まとめ方を選んで
        あれば None
    """
    table = record.get("table")
    if table is None or is_answered(get_value(problem, SETS)):
        return None
    names = named([*record["readings"][0]["names"], *table["values"]])
    shapes = get_value(problem, "data.shapes") or {}

    # array と target のほかに, 式に書けない文字や, 式の名前と重なる名前も替わる
    before = {name: trait.get("origin") or trait.get("column")
              for name, trait in shapes.items()}
    called = "、".join(f"{held} は {name}" for name, held in before.items()
                      if held not in (None, name))
    how = f"式では、{called} と書きます。" if called else ""
    again = "" if table["columns"] is None else (
        f"{table['name']} だけを表の列 ({column_text(table['columns'])}) として"
        f"使うなら、「{SETS_TITLE}」で選び直してください。"
    )
    note = "info", SETS, f"{names} を使えます。{how}{again}"

    return note


def unsure_note(problem: dict) -> Optional[tuple[str, str, str]]:
    """
    まとめた配列とみなして読んだファイルが, 1 件ずつのこともあるのを伝える, 気付き
    の中身を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    note: Optional[tuple[str, str, str]]
        重大度, 問いの識別子, 画面の文. ファイルごとの長さがそろっているか, まとめ
        方を選んであれば None
    """
    record = sets_record(problem)
    if record is None or record.get("unsure") is not True:
        return None
    composed = is_composed(problem)
    if composed and is_answered(get_value(problem, SETS)):
        return None
    first = record["readings"][0]
    way = "" if composed else "役割を「式で組み立てる」にしてから、"
    # 件が 2 つか 3 つだけのデータは学習に使えないので, 強くは疑わない
    level = "warning" if record["files"] > 3 else "info"
    note = level, SETS if composed else "data.source", (
        f"{named(first['names'])} は先頭の軸の長さがそろっているので、全ての件をま"
        f"とめた配列とみなし、{first['items']:,} 件として読みました。残りの軸の長さ"
        "はファイルごとに違うので、長さの違うスペクトログラムのように、1 つのファイ"
        f"ルが 1 件 (全部で {record['files']:,} 件) のことも考えられます。その場合"
        f"は、{way}「{SETS_TITLE}」で「1 つのファイルが 1 件」を選んでください。"
    )

    return note


def has_many_inputs(problem: dict) -> bool:
    """
    組にした配列に, 求めるもののほかに 2 種類以上あるかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    many: bool
        2 種類以上あるか (1 件に 1 つの値も 1 種類に数える. 種類を名前で見分けられず,
        組としても読んでいなければ False)
    """
    record = sets_record(problem)
    reading = None if record is None else reading_of(record) or (
        record["readings"][0] if record["clear"] else None)
    many = reading is not None and len({*reading["names"]}) > 2

    return many


def is_goal_open(problem: dict) -> bool:
    """
    どの配列を求めるかを, 使う人が選ばないと決められないかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    is_open: bool
        名前から正解が分からず, 問いにも答えていないか
    """
    record = sets_record(problem)
    reading = None if record is None else reading_of(record)
    is_open = reading is not None and not reading.get("named") and applies(
        problem, BY_ID[SOUGHT]) and not is_answered(
            get_value(problem, SOUGHT))

    return is_open


def answer_note(problem: dict, record: dict) -> Optional[tuple[str, str, str]]:
    """
    組にした配列を予測に使う課題で, どれを正解にしたかを伝える, 気付きの中身を返す
    関数

    Parameters
    ----------
    problem: dict
        問題の設定
    record: dict
        組として読んだ記録 (配列が 2 種類以上)

    Returns
    ----------
    note: Optional[tuple[str, str, str]]
        重大度, 問いの識別子, 画面の文. 求めたい配列を選んでいて, 使わない配列も無
        ければ None
    """
    reading, names = reading_of(record), sought_names(problem)
    named_target = reading.get("named") is True
    texts = []
    if record["sought"] is None:
        target = reading["target"]
        texts = [
            f"1 件に {named(names)} の {len(names)} つの配列を集め、"
            f"{reading['items']:,} 件として読みました。",
            f"種類と件を逆に読んでいるなら、「{SETS_TITLE}」で選び直してください。"
            if len(record["readings"]) > 1
            and not is_answered(get_value(problem, SETS)) else "",
            f"名前から、{target} を求めたい配列 (正解) としました。違うなら、"
            f"「{SOUGHT_TITLE}」で選び直してください。" if named_target else
            "どれを求めるかは名前から決められません。"
            f"「{SOUGHT_TITLE}」で選んでください。" + (
                "選ぶまでは、正解が無いので学習できません。" if target is None else
                f"選ぶまでは、仮に {target} を求めたい配列 (正解) とします。"
            )
        ]
    if len(names) > 2:
        texts.append(
            "「予測する」は入力に 1 種類の配列だけを使います。残りの配列も入力に"
            "使うなら、役割を「式で組み立てる」にしてください。"
        )
    level = "info" if named_target or record["sought"] else "warning"
    note = (level, SOUGHT, "".join(texts)) if texts else None

    return note


def role_note(problem: dict) -> Optional[tuple[str, str, str]]:
    """
    入れた配列の種類の数から, 役割を自動で「式で組み立てる」にしたことを伝える, 気
    付きの中身を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    note: Optional[tuple[str, str, str]]
        重大度, 問いの識別子, 画面の文. 自分で選んだ役割か, 入力の配列が 1 種類の
        データなら None
    """
    record = sets_record(problem)
    if record is None or record.get("gathered") is not True or (
        chosen_role(problem) or not is_composed(problem)
    ):
        return None
    note = "info", "data.source", (
        f"1 件に {named(record['readings'][0]['names'])} の "
        f"{len(record['readings'][0]['names'])} つの配列があるので、役割を「式で"
        "組み立てる」にしました。「予測する」は入力に 1 種類の配列だけを使いま"
        "す。1 種類だけから求めるなら、役割を「予測する」に選び直してください。"
    )

    return note
