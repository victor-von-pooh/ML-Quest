"""
ロボットの実演の記録 (LeRobot の形のフォルダ) を入れた課題で, 記録から決まる
答えとレシピの下書きを作る部分

列の名前と下書きの元は, データを入れたときに ML-EDA が返した値 (問題の設定の
data.demonstrations) だけを使い, 列の名前からは推測しない
"""
import copy
import math
import statistics
from typing import Any, Mapping, Optional, Sequence

import pandas as pd

from ml_quest.compose_names import STATE, TASK_COLUMN
from ml_quest.compose_rows import REPEAT
from ml_quest.problem import (
    active_value, demonstrations_of, follows_demonstrations, get_value,
    left_actions
)
from ml_quest.questions import AHEAD_TITLE, PART
from ml_quest.recipe_columns import (
    material_columns, without_column, without_material
)

# 実演をまねる課題の train.py で, 正解の標準化の後に足す行
STILL_ACTIONS = """
    # 学習用の全ての行で同じ行動 (動かさない軸) は, 標準偏差が 0 なので割らない
    scale[y_train.amax(dim=0) == y_train.amin(dim=0)] = 1.0"""

# 状態の列をまとめた入力データの名前 (ML-EDA の下書きと同じ)
STATE_MATERIAL = "robot_state"

# 今の状態と行動が同じ量とみなす, 差の 2 乗の平均の上限 (いつも平均の行動を答えたと
# きを 1 とする). 行動が動かす量の記録では, 状態とのつながりが弱く, 1 の近くになる
SAME_AMOUNT = 0.5

# 1 回の実演の終わりに動きが止まったとみなす, 最後の行動の大きさの上限 (全ての行での
# 大きさを 1 とする)
STOPPED_SIZE = 0.2


def demonstration_record(eda: Any, data: Any) -> Optional[dict]:
    """
    ML-EDA が読んだ実演の記録から, 問題の設定に残すものを返す関数

    Parameters
    ----------
    eda: Any
        ML-EDA
    data: Any
        ML-EDA の Data

    Returns
    ----------
    record: Optional[dict]
        cameras (カメラの列), goals (目標の写真の列の名前から, その写真を撮った
        カメラの列. 付けなければ空), depths (cameras のうち, 測った距離で使う深度
        のカメラの列), state (状態の列), action (行動の名前 names
        と, まとめる歩数 steps), episodes (実演の数), length (1 回の実演の行の数の,
        一番短い min と一番長い max など), recipe (レシピの下書き),
        rating (報酬の列を reward, 成功した行にだけ 1 が付く列を success とす
        る辞書. どちらも無ければ空), sizes (状態と, 初めの歩の行動と, 報酬の列
        の, 値の中心と幅. 値が 1 つも無い状態か行動の列のある記録では空), still
        (今の状態のまま動かないことを表す状態の列. still_columns を参照),
        unstopped (実演の最後の値が 0 に近くない, 初めの歩の行動の列), tasks (作
        業の文の種類の数. 作業の文が無ければ 0). 実演の記録でなければ None
    """
    found = (data.source or {}).get("demonstrations")
    if not isinstance(found, dict):
        return None
    record = {name: copy.deepcopy(found[name])
              for name in ("cameras", "state", "action", "episodes", "length")}
    record["goals"] = dict(found.get("goals") or {})
    record["depths"] = [*(found.get("depths") or {})]
    record["recipe"] = eda.demonstration_recipe(data)
    names = record["recipe"]["targets"][:len(record["action"]["names"])]
    record["rating"] = rating_of(data.frame[found.get("outcomes") or []])
    sizes = {
        name: spread_of(data.frame[name]) for name in (
            *record["state"], *names, *filter(None, [
                record["rating"].get("reward")
            ])
        )
    }

    # 値が 1 つも無い状態か行動の列は式で使えないので, 例を記録に合わせない
    record["sizes"] = {} if None in sizes.values() else sizes
    record["still"] = still_columns(data.frame, record, names)
    record["unstopped"] = unstopped_columns(
        data.frame, record["recipe"]["split"]["column"], names
    )
    record["tasks"] = int(data.frame[TASK_COLUMN].nunique()) if (
        TASK_COLUMN in data.frame
    ) else 0

    return record


def still_columns(
    frame: pd.DataFrame, record: dict, targets: Sequence[str]
) -> list[str]:
    """
    今の状態のまま動かないことを表す, 行動と同じ名前の状態の列を返す関数

    行動が次に向かう場所の記録では, 今の状態と同じ行動が, 動かないことになる. 行動
    が動かす量の記録では, 状態と比べても意味が無い. どちらの記録でも, 状態と行動に
    同じ名前が付いていることがある (motor_0 など) ので, 値の近さも見る. 手先は動か
    す量で, 指の開きだけは向かう場所の記録や, ほとんど動かない関節だけが少しずれた
    まま止まる記録があるので, 列ごとに見て, 半分より多くの列が近いかで決める

    Parameters
    ----------
    frame: pd.DataFrame
        実演の記録の表
    record: dict
        記録の cameras, state, action, sizes
    targets: Sequence[str]
        初めの歩の行動の列

    Returns
    ----------
    columns: list[str]
        行動の並びの順の, 状態の列 (同じ名前の列が, 状態の中に同じ順で続いてい
        ないか, 値が近いと言えなければ空)
    """
    columns = [f"{STATE}_{name}" for name in record["action"]["names"]]
    if not record["sizes"] or columns[0] not in record["state"]:
        return []
    start = record["state"].index(columns[0])
    if record["state"][start:start + len(columns)] != columns:
        return []

    # 列ごとの, 行動の幅で割った差の 2 乗の平均
    gaps = [
        (finite_values(frame[target] - frame[column])
         / record["sizes"][target][1]).pow(2).mean()
        for column, target in zip(columns, targets)
    ]
    still = columns if statistics.median(gaps) < SAME_AMOUNT else []

    return still


def unstopped_columns(
    frame: pd.DataFrame, run: str, targets: Sequence[str]
) -> list[str]:
    """
    1 回の実演の最後の値が 0 に近くない, 行動の列を返す関数

    行動が速さや動かす量なら, 実演が終わっても動きが止まっていない. 行動が向かう場
    所なら, 最後の値が 0 でなくても止まっている. どちらかは値から決められない

    Parameters
    ----------
    frame: pd.DataFrame
        実演の記録の表
    run: str
        1 回の実演ごとの番号の列
    targets: Sequence[str]
        初めの歩の行動の列

    Returns
    ----------
    columns: list[str]
        大きさ (2 乗の平均の平方根) が, 最後の行では全ての行の STOPPED_SIZE 倍を
        超える列 (値が無いか, どの行も 0 の列は入れない)
    """
    last = frame.drop_duplicates(run, keep="last")
    columns = [
        name for name in targets
        if finite_values(last[name]).pow(2).mean()
        > STOPPED_SIZE ** 2 * finite_values(frame[name]).pow(2).mean()
    ]

    return columns


def unstopped_rows(
    problem: dict, rows: Mapping[str, Mapping], columns: Mapping[str, str]
) -> list[str]:
    """
    端の行の値を繰り返す行のうち, 実演の最後の値が 0 に近くない行動を使うものの
    名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    rows: Mapping[str, Mapping]
        前後の行の値に付けた名前から, compose_rows.rows_of の結果
    columns: Mapping[str, str]
        表の列の, 式での名前から, 列の名前

    Returns
    ----------
    names: list[str]
        rows の名前 (実演の記録を入れていないか, 行動が次に向かう場所だと値から分
        かる記録では空)
    """
    record = demonstrations_of(problem)
    moving = {*([] if record.get("still") else record.get("unstopped") or [])}
    traits, names = get_value(problem, "data.shapes") or {}, []
    for name, item in rows.items():
        # カメラのある記録では, 何歩分かの行動の列を 1 つの名前にまとめてある
        held = traits.get(item["data"], {}).get("columns") or [
            columns.get(item["data"])
        ]
        if item["edge"] == REPEAT and moving & {*held}:
            names.append(name)

    return names


def finite_values(values: pd.Series) -> pd.Series:
    """
    欠けた値と無限大を除いた値を返す関数

    センサーの記録には, 測れなかった行がこの形で残ることがある

    Parameters
    ----------
    values: pd.Series
        列の値

    Returns
    ----------
    finite: pd.Series
        有限の値だけの並び
    """
    finite = values[~values.isin([math.inf, -math.inf])].dropna()

    return finite


def rating_of(outcomes: pd.DataFrame) -> dict[str, str]:
    """
    行動の後の結果の列から, 方策を学ぶのに使う列を 1 つ選ぶ関数

    Parameters
    ----------
    outcomes: pd.DataFrame
        結果の列 (ML-EDA の残した reward と success. 無ければ列は空)

    Returns
    ----------
    rating: dict[str, str]
        reward (値の違う数の報酬) か success (成功した行にだけ 1 が付く) から
        列の名前. どの行も同じ値の列しか無ければ空
    """
    found = {name: finite_values(outcomes[name]) for name in outcomes}
    varied = [name for name, values in found.items() if values.nunique() > 1]
    marks = [name for name in varied if found[name].isin([0, 1]).all()]
    rewards = [name for name in varied if name not in marks]
    rating = ({"reward": rewards[0]} if rewards
              else {"success": marks[0]} if marks else {})

    return rating


def spread_of(values: pd.Series) -> Optional[list[float]]:
    """
    記録の列の, 値の中心と幅を, 式に書ける桁の数に丸めて返す関数

    Parameters
    ----------
    values: pd.Series
        列の値

    Returns
    ----------
    spread: Optional[list[float]]
        平均と標準偏差 (全ての行で同じ値なら, 幅は 1). 幅を 2 桁に丸め, 中心も
        同じ位まで残す. 有限の値が 1 つも無ければ None
    """
    values = finite_values(values)
    if values.empty:
        return None

    # 動かない軸は値の種類で見分ける. 同じ値だけの列でも, 計算の誤差で標準偏差が
    # ちょうど 0 にならないことがあるため
    center = float(values.mean())
    width = float(values.std(ddof=0)) if values.nunique() > 1 else 1.0
    digits = 1 - math.floor(math.log10(width))

    # 0 を足すのは, 丸めた後の -0 を 0 にするため
    spread = [round(center, digits) + 0.0, round(width, digits)]

    return spread


def drafted_recipe(problem: dict) -> Optional[dict]:
    """
    実演をまねる課題の, レシピの下書きを返す関数

    ML-EDA の下書きから, 正解にしない行動と, 学習に使わないと答えた列を外す

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    recipe: Optional[dict]
        ML-EDA のレシピ. 実演をまねる課題でないか, 実演の記録を入れていないか,
        目的変数を行動でない列に変えていれば None (ふつうの下書きを使う)
    """
    record = demonstrations_of(problem)
    first = active_value(problem, f"{PART}.target.column")
    if not follows_demonstrations(problem) or not record or (
        first not in record["recipe"]["targets"]
    ):
        return None
    # 正解は, 行動の順に並べ直す (答えた順のままだと, 推論で歩ごとの行動に
    # 戻せない. 先頭は目的変数にする ML-EDA の決まり)
    extra = active_value(problem, f"{PART}.target.extra") or []
    order = record["recipe"]["targets"]
    targets = [first, *(name for name in order if name in extra),
               *(name for name in extra if name not in order)]
    recipe = {"format_version": 1, "target": first,
              **copy.deepcopy(record["recipe"])}
    recipe["task"] = active_value(problem, f"{PART}.task") or recipe["task"]
    recipe["targets"] = targets

    # 学習に使わない列 (分割に使う列は, 落としても元の表の列で分けられる)
    known = active_value(problem, "information.known") or []
    columns = active_value(problem, "information.columns") or []
    unused = [name for name in columns
              if name not in known and name not in targets] if known else []
    recipe = without_columns(recipe, unused, bool(record["cameras"]))
    recipe = with_state(recipe, record, known)
    if len(targets) == 1:
        del recipe["targets"]

    return recipe


def without_columns(recipe: dict, names: list[str], imaged: bool) -> dict:
    """
    レシピの下書きから, 学習に使わない列を外す関数

    Parameters
    ----------
    recipe: dict
        レシピの下書き
    names: list[str]
        使わない列
    imaged: bool
        読み込んだデータが画像か. 画像のほかに学習に使うのは, 足した入力データの列
        だけなので, 入力データから外せば足りる. 表では, 残した列の全てを学習に使う
        ので, 落とす手順に入れる

    Returns
    ----------
    recipe: dict
        外した後のレシピ (入力データが残らなければ materials の無いレシピ)
    """
    recipe = {**recipe, "materials": recipe.get("materials") or []}
    for name in names:
        recipe["steps"] = without_column(recipe["steps"], name)
        recipe["materials"] = without_material(recipe["materials"], name)
    if not imaged:
        recipe["steps"] = [
            {"op": "drop_columns", "columns": names}, *(
                step for step in recipe["steps"]
                if step.get("op") != "drop_columns"
            )
        ] if names else recipe["steps"]
    if not recipe["materials"]:
        del recipe["materials"]

    return recipe


def with_state(recipe: dict, record: dict, known: list[str]) -> dict:
    """
    カメラのある実演の下書きに, 学習に使うと答えたほかの数の列を足す関数

    Parameters
    ----------
    recipe: dict
        レシピの下書き
    record: dict
        実演の記録 (demonstration_record の結果)
    known: list[str]
        予測の時点で分かっている列の答え

    Returns
    ----------
    recipe: dict
        状態の入力データに列を足したレシピ (足す列が無ければ同じ中身)
    """
    # カメラの無い表では, 落とさない列の全てを学習に使う
    texts = {item["column"] for item in record["recipe"].get("materials", [])
             if item["kind"] == "text"}
    added = [name for name in known
             if name not in {*record["cameras"], *record["state"], *texts}]
    if not record["cameras"] or not added:
        return recipe
    materials = list(recipe.get("materials") or [])
    state = next((item for item in materials
                  if item["name"] == STATE_MATERIAL), None)
    columns = [*(state["columns"] if state else []), *added]
    filled = {"name": STATE_MATERIAL, "kind": "table", "columns": columns}
    recipe = {
        **recipe, "materials": [filled, *(item for item in materials
                                          if item is not state)],
        "steps": [{"op": "standardize", "columns": columns}],
    }

    return recipe


def idle_columns(problem: dict, recipe: dict) -> set[str]:
    """
    カメラのある実演の, 学習に使わない列を返す関数

    画像のデータでは, 表の列は, 足した入力データに選んだものだけを学習に使う

    Parameters
    ----------
    problem: dict
        問題の設定
    recipe: dict
        ML-EDA のレシピ

    Returns
    ----------
    names: set[str]
        列の名前 (カメラのある実演でなければ空)
    """
    cameras = demonstrations_of(problem).get("cameras") or []
    if not cameras:
        return set()
    columns = active_value(problem, "information.columns") or []
    names = {*columns} - material_columns(recipe) - {cameras[0]}

    return names


def score_lines(problem: dict) -> list[str]:
    """
    README の学習・評価に足す, 評価の値の読み方の行を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    lines: list[str]
        行 (実演をまねる課題でなければ空)
    """
    lines = [
        "    - 評価の値は, 実演の行動との差. 差が小さくても, 動かしたときに"
        "課題が成功するとは限らない (自分の動きで実演に無い状況に入ると, "
        "ずれが重なる). 成功した割合は, 実機かシミュレータで動かして数える"
    ] if follows_demonstrations(problem) else []

    return lines


def action_lines(problem: dict) -> list[str]:
    """
    README の推論に足す, 予測を歩ごとの行動の配列にする方法の行を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    lines: list[str]
        行 (実演の記録の行動を正解にする課題でなければ空. 正解に無い行動があれ
        ば, 配列に戻せないことを書く)
    """
    recipe = drafted_recipe(problem)
    if recipe is None:
        return []
    record = demonstrations_of(problem)
    learned = recipe.get("targets") or [recipe["target"]]
    steps, names = record["action"]["steps"], record["action"]["names"]
    left = ", ".join(f"`{name}`" for name in left_actions(problem))
    if left:
        return ["    - 予測は行動の列ごとに 1 列で出る. 正解に入っていない行動 "
                f"({left}) があるので, 歩ごとの行動の配列 (`ml_inference` の "
                "`actions_of`) では受け取れない"]
    lines = [
        "    - 予測は行動の列ごとに 1 列で出る. `ml_inference` の "
        "`actions_of` に推論パッケージと `predict` の結果を渡すと, (件数, "
        f"{steps}, {len(names)}) の配列になる (2 つ目が歩, 3 つ目が行動)"
    ] if learned == record["recipe"]["targets"] else []

    return lines


def demonstration_lines(problem: dict) -> list[str]:
    """
    README のデータの分析に足す, 実演の記録の行を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    lines: list[str]
        行 (実演をまねる課題でないか, 実演の記録を入れていなければ空)
    """
    record = demonstrations_of(problem)
    if not record or not follows_demonstrations(problem):
        return []
    action = record["action"]
    steps, names = action["steps"], ", ".join(
        f"`{name}`" for name in action["names"]
    )
    ahead = (f"その時刻から {steps} 歩分の" if steps > 1
             else "その時刻の")
    lines = [
        f"    - 1 行が実演の 1 時刻. 正解は{ahead}行動 ({names})"
        + ("" if steps > 1 else ". 何歩分かをまとめて出すこともできる")
        + ". 1 度に出す行動の歩数 (action chunking のチャンクの長さ) は, 問い"
        f"「{AHEAD_TITLE}」の答えで決まる (変えたら, データを読み直して書き出し"
        "直す). まとめて出すと, 動きが滑らかにつながりやすくなる. 長いほど良いとは"
        "限らないので, 動かしたときの成功率で比べる",
        "    - 分割は実演ごと (同じ実演の時刻は隣どうしでほとんど同じなので, "
        "行ごとに分けると評価が実際より良く出る)"
    ]

    return lines
