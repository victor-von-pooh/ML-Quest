from pathlib import Path
from pprint import pformat
from string import Template
from typing import Any, Callable, Optional

from ml_quest.bridge import recipe_from
from ml_quest.check import reported_range
from ml_quest.data import content_kind
from ml_quest.names import METRIC_NAMES
from ml_quest.problem import active_value, applies, get_value, questions
from ml_quest.questions import (
    BY_ID, METRICS, METRIC_TITLES, PART, PART_CURRENT_TEXTS
)

# 比べる相手の評価の名前の頭 (evaluations/baseline_<分割>.json)
EVALUATION_PREFIX = "baseline_"

# 今のやり方での指標の値の問いの場所
KEY = f"{PART}.evaluation.current"

# 比べる相手の名前を答えていない場合の名前
DEFAULT_NAME = "今のやり方"

# 元のデータの行を, データセットの分割の行とそろえる部分 (今のやり方と比べる
# 部分 BASELINE と, 損得を列の名前で書いた問題の損の差の表が使う)
ALIGN = '''

# プロジェクトにコピーした元のデータと読み方, 目的の列と時刻の列. 元の
# データの行は, 前処理した学習に使う列と目的の値でデータセットの行とそろえる
DATA_FILE = PROJECT_DIR / $data_file
LOADER = $loader
OPTIONS = $options
TARGET = $target
TIME_COLUMN = $time_column

# まとめて予測する正解の列 (データセットの targets. 1 つなら空)
TARGETS = $targets

# 前処理した値を同じ行とみなす桁 (小数の誤差の除外)
DIGITS = 6

# 表を整える手順 (ML-EDA の行の集計と記録の無い日の 0 埋め. レシピの先頭
# にだけ置ける. 行の数が変わる)
SHAPE_STEPS = ("aggregate_rows", "fill_dates")
$target_code

def shape_specs(dataset: Dataset) -> list[dict]:
    """
    レシピの先頭から続く, 表を整える手順を返す関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット

    Returns
    ----------
    specs: list[dict]
        表を整える手順の並び (無ければ空)
    """
    # 表を整える手順でない手順の手前まで
    specs = []
    for spec in dataset.recipe.get("steps") or []:
        if not isinstance(spec, dict) or spec.get("op") not in SHAPE_STEPS:
            break
        specs.append(spec)

    return specs


def name_list(value: object) -> list[str]:
    """
    手順の引数に書いた列の名前 (1 つの名前か並び) を, 名前の並びにする関数

    Parameters
    ----------
    value: object
        引数の値 (文字か並び. 無ければ None)

    Returns
    ----------
    names: list[str]
        列の名前の並び (書いていなければ空)
    """
    # 文字 1 つなら, 要素 1 つの並びにする
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    names = [str(name) for name in value]

    return names


def day_keys(
    frame: pd.DataFrame, columns: list[str], time: Optional[str]
) -> pd.DataFrame:
    """
    手順のまとめる列の値を, 突き合わせられる文字の表にする関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    columns: list[str]
        まとめる列
    time: Optional[str]
        日にそろえる列 (時刻を切り捨てる. 無ければ None)

    Returns
    ----------
    keys: pd.DataFrame
        文字にした列の表 (日にそろえる列は日の値)
    """
    # 日にそろえる列は日の値 (時差のある値は時差を外す)
    keys = frame[columns].copy()
    if time is not None and time in keys:
        days = pd.to_datetime(keys[time], errors="coerce", format="mixed")
        if getattr(days.dt, "tz", None) is not None:
            days = days.dt.tz_localize(None)
        keys[time] = days.dt.normalize()
    keys = keys.astype(str)

    return keys


def shaped_frame(
    dataset: Dataset, frame: pd.DataFrame
) -> tuple[pd.DataFrame, bool]:
    """
    元のデータに, レシピの先頭の表を整える手順をかける関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット
    frame: pd.DataFrame
        元のデータ

    Returns
    ----------
    shaped: tuple[pd.DataFrame, bool]
        整えた表 (行の名前は 0 からの位置. 手順が無ければ元のデータ
        のまま) と, 整えたか
    """
    # 手順の無いレシピは元のデータのまま (行の数は変わらない)
    steps = dataset.recipe.get("steps") or []
    first = steps[0] if steps and isinstance(steps[0], dict) else {}
    if first.get("op") not in SHAPE_STEPS:
        shaped = (frame, False)
        return shaped
    shaped = (dataset.shape(frame), True)

    return shaped


def lead_params(dataset: Dataset) -> Optional[dict]:
    """
    データセットのレシピの, 正解を先へずらす手順の引数を返す関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット

    Returns
    ----------
    params: Optional[dict]
        lead の引数 (horizon, by, time, freq など. 無ければ None)
    """
    # 問題の設定ではなく, 書き出したデータセットの手順 (データの分析の段階で
    # 期先を変えていることがある)
    spec = next((spec for spec in dataset.recipe.get("steps") or []
                 if spec["op"] == "lead"), None)
    if spec is None:
        return None
    params = {key: value for key, value in spec.items()
              if key not in ("op", "state")}

    return params


def lead_rows(dataset: Dataset, frame: pd.DataFrame) -> pd.DataFrame:
    """
    正解を先へずらす手順の手前まで, 元のデータに学習のときと同じ手順をかける
    関数

    行でずらす手順は並んだ行の次の値を正解にするので, 先に落とした行がある
    と, 元のデータの次の行の値とは変わる

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット (正解を先へずらす手順があるもの)
    frame: pd.DataFrame
        元のデータ (表を整える手順があれば, shaped_frame で整えた表)

    Returns
    ----------
    rows: pd.DataFrame
        残った行の表 (行の名前は frame のまま)
    """
    # 目的の値の欠けた行は, 手順より前に除かれる (1〜N 期先の全ての列は元の
    # データに無いので, 元の目的の列で見る)
    names = [name for name in TARGETS if name in frame] or [TARGET]
    rows = frame[frame[names].notna().all(axis=1)]
    for spec in dataset.recipe["steps"]:
        if spec["op"] == "lead":
            break
        if spec["op"] in SHAPE_STEPS:
            continue
        state = spec.get("state") or {}
        params = {key: value for key, value in spec.items()
                  if key not in ("op", "state")}
        if "columns" in state:
            params["columns"] = state["columns"]
        rows = STEPS[spec["op"]].apply(rows, params, state)

    return rows


def led_values(
    rows: pd.DataFrame, values: pd.Series, lead: dict
) -> pd.Series:
    """
    元のデータの行ごとに, 正解と同じ期先の行の値を引く関数

    Parameters
    ----------
    rows: pd.DataFrame
        学習のときに先へずらした行の表 (lead_rows)
    values: pd.Series
        元のデータの行ごとの値
    lead: dict
        正解を先へずらす手順の引数 (lead_params)

    Returns
    ----------
    led: pd.Series
        行ごとの先の値 (values の行の順. 先の行が無い行と, 学習のときに
        落とした行は欠損)
    """
    work = rows.assign(__value__=values.reindex(rows.index))
    params = {**lead, "column": "__value__", "mode": "point"}
    shifted = STEPS["lead"].apply(work, params, {})
    led = pd.to_numeric(shifted["__value__"], errors="coerce")
    led = led.reindex(values.index)

    return led


def row_keys(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """
    行を見分ける値 (数にして丸めた値) の表を作る関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    columns: list[str]
        使う列

    Returns
    ----------
    keys: pd.DataFrame
        数にして DIGITS 桁に丸めた表 (日時は数, 数にできない値は欠損)
    """
    # 列ごとに数にしてから丸め
    keys = frame[columns].apply(pd.to_numeric, errors="coerce")
    keys = keys.astype("float64").round(DIGITS)

    return keys


def matched_current(
    dataset: Dataset, split: str, frame: pd.DataFrame,
    current: pd.Series, target: pd.Series, shaped: bool = False
) -> pd.Series:
    """
    分割の行ごとに, 元のデータの同じ行の今のやり方の値を引く関数

    元のデータにデータセットの前処理をかけ, 学習に使う列と目的の値が
    そろう行を同じ行とみなす

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット
    split: str
        分割の名前
    frame: pd.DataFrame
        元のデータ (表を整える手順があれば, shaped_frame で整えた表)
    current: pd.Series | pd.DataFrame
        元のデータの行ごとの今のやり方の値 (正解の列が複数なら列ごと)
    target: pd.Series | pd.DataFrame
        元のデータの行ごとの目的の値 (分類はクラスの番号. 正解の列が
        複数なら列ごと)
    shaped: bool = False
        frame が整えた表か (整えた表に表を整える手順をかけ直すと,
        個数の集計などが数え直しになる)

    Returns
    ----------
    found: pd.Series | pd.DataFrame
        分割の行の順の今のやり方の値 (見つからない行と, 同じ値の行で
        今のやり方が違う行は欠損. 正解の列が複数なら列ごと)
    """
    # 元のデータの前処理した値 (データセットに時刻の列が残っていれば時刻も)
    # と, 同じ値の行で 1 つに決まる今のやり方
    names = TARGETS or [TARGET]
    targets = target.to_frame(TARGET) if target.ndim == 1 else target
    columns = [*dataset.features, *names]
    raw = (dataset.transform(frame, shaped=True) if shaped
           else dataset.transform(frame))
    for name in names:
        raw[name] = targets[name].to_numpy()
    if TIME_COLUMN in dataset.frames[split] and TIME_COLUMN in frame:
        columns.append(TIME_COLUMN)
        raw[TIME_COLUMN] = pd.to_datetime(frame[TIME_COLUMN]).to_numpy()
    raw = row_keys(raw, columns)
    values = (current.to_frame("__current__") if current.ndim == 1
              else current.add_prefix("__current__"))
    picked = list(values.columns)
    for name in picked:
        raw[name] = values[name].to_numpy()
    grouped = raw.dropna().groupby(columns)[picked]
    single = grouped.nunique().max(axis=1) == 1
    table = grouped.first()[single].reset_index()

    # 分割の行の順に引く (left の merge は左の並びのまま)
    rows = dataset.frames[split].copy()
    if TIME_COLUMN in columns:
        rows[TIME_COLUMN] = pd.to_datetime(rows[TIME_COLUMN])
    rows = row_keys(rows, columns)
    found = rows.merge(table, on=columns, how="left")[picked]
    if current.ndim == 1:
        return found["__current__"]
    found.columns = list(current.columns)

    return found
'''

# 今のやり方の値を作り, 検証用とテスト用で学習したモデルと比べる部分 (元の
# データの行をそろえる部分 ALIGN の後ろに置く)
BASELINE = '''

# 比べる相手 (今のやり方). 問題の設定の今のやり方 (action.current) を,
# プロジェクトにコピーした元のデータの上で作り, 検証用とテスト用で学習した
# モデルと同じ行で比べる
BASELINE_NAME = $name
BASELINE_LABEL = $label
CURRENT = $current
SERIES_BY = $series_by
INTERVAL_SECONDS = $interval

# 1〜N 期先の全てを当てるか (k 番目の列が k 期先). 今のやり方は正解の列
# ごとに作る
RANGE = $range

# 評価の表の列ごとの指標の向き (ML-Found が同じ指標の _baseline と _diff の
# 列にも広げる)
BETTER = $better
$values

def mixed_current(dataset: Dataset, frame: pd.DataFrame) -> Optional[str]:
    """
    列で書いた今のやり方が, 行の集計でまとめる行の中で違う値を持つかを
    見る関数

    集計する列に無い列は, まとめた行の最初の値になるので, 値が違えば
    今のやり方の値が決まらない

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット
    frame: pd.DataFrame
        元のデータ (整える前)

    Returns
    ----------
    reason: Optional[str]
        比べない理由 (比べられれば None)
    """
    # 列で書いた今のやり方が, まとめる列にも集計する列にも無い集計だけ
    column = CURRENT.get("column") if CURRENT["type"] == "column" else None
    if column is None or column not in frame:
        return None
    for spec in shape_specs(dataset):
        by = name_list(spec.get("by"))
        if spec["op"] != "aggregate_rows" or column in (
            by + name_list(spec.get("columns"))
        ) or not all(name in frame for name in by):
            continue
        keys = day_keys(frame, by, spec.get("time"))
        keys["__current__"] = frame[column].to_numpy()
        kinds = keys.groupby(by, dropna=False)["__current__"].nunique()
        if bool((kinds > 1).any()):
            reason = (
                f"今のやり方の列 {column} が, 行の集計で集計する列に入って"
                "おらず, まとめる行の中で値が違います (集計する列に足すと"
                "比べます)"
            )
            return reason

    return None


def filled_rows(
    dataset: Dataset, source: pd.DataFrame, shaped: pd.DataFrame
) -> Optional[pd.Series]:
    """
    記録の無い日の 0 埋めで足した行のうち, 列で書いた今のやり方の値が
    分からない行を見分ける関数

    0 で埋める列に無い列は, 足した行で前の日の値になるので, 今のやり方
    の値として使えない

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット
    source: pd.DataFrame
        元のデータ (整える前)
    shaped: pd.DataFrame
        整えた表

    Returns
    ----------
    added: Optional[pd.Series]
        整えた表の行ごとの, 足した行か (整えた表の日付と系列が元の
        データに無い行. 比べない行が無ければ None)
    """
    # 列で書いた今のやり方が, 0 で埋める列に無い 0 埋めだけ
    column = CURRENT.get("column") if CURRENT["type"] == "column" else None
    if column is None:
        return None
    added = pd.Series(False, index=shaped.index)
    for spec in shape_specs(dataset):
        time = spec.get("time")
        if spec["op"] != "fill_dates" or not isinstance(time, str) or (
            column in name_list(spec.get("columns"))
        ):
            continue
        # 整えた表の日付と系列を, 元のデータと突き合わせ
        by = [*name_list(spec.get("by")), time]
        if not all(name in source and name in shaped for name in by):
            continue
        before = day_keys(source, by, time).drop_duplicates()
        before["__kept__"] = True
        after = day_keys(shaped, by, time)
        kept = after.merge(before, on=by, how="left")["__kept__"]
        added |= kept.isna().to_numpy()
    if not bool(added.any()):
        return None

    return added


def blanked(frame: pd.DataFrame, added: Optional[pd.Series]) -> pd.DataFrame:
    """
    足した行の今のやり方の列を欠損にした表を返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        整えた表
    added: Optional[pd.Series]
        行ごとの, 足した行か (filled_rows. None なら表のまま)

    Returns
    ----------
    result: pd.DataFrame
        今のやり方の列の足した行を欠損にした表
    """
    # 前処理にかける表は変えないので, コピーを直す
    if added is None:
        return frame
    result = frame.copy()
    column = CURRENT["column"]
    result[column] = result[column].where(~added)

    return result


def ahead_note(dataset: Dataset) -> str:
    """
    先の値を当てるときに, 列で書いた今のやり方をどの行から読んだかの文を
    返す関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット

    Returns
    ----------
    note: str
        評価の表の説明の後ろに足す文. 先の値を当てないか, 列で書いていない
        なら空
    """
    lead = lead_params(dataset)
    if lead is None or CURRENT["type"] != "column":
        return ""
    ahead = int(lead["horizon"])
    span = f"1〜{ahead}" if RANGE and ahead > 1 else f"{ahead}"
    note = (f"今のやり方には、{span} 期先の行の「{CURRENT['column']}」の"
            "値を使いました。予測の時点より後に決めた値なら、今のやり方の"
            "ほうが新しい情報を使っているので、今のやり方に有利な比べです。")

    return note


def compare_baseline(
    model: nn.Module, dataset: Dataset, experiment: Experiment,
    center: float, scale: float
) -> Optional[dict]:
    """
    検証用とテスト用で学習したモデルと今のやり方を同じ行で比べ, 評価の表
    (evaluations/baseline_<分割>.json) に書く関数

    Parameters
    ----------
    model: nn.Module
        学習した後のモデル
    dataset: Dataset
        ML-EDA のデータセット
    experiment: Experiment
        実験 (train.log と evaluations/ に書く)
    center: float
        目的の値の中心 (回帰と予測. 分類は 0)
    scale: float
        目的の値の幅 (回帰と予測. 分類は 1)

    Returns
    ----------
    current: Optional[dict]
        今のやり方の名前 (name), 判定の表に書く呼び方 (label) と, 分割
        ごとの行の順の今のやり方の値 (splits. 結果の良し悪しの判定の表にも
        並べる), 評価の表の説明に足す文 (note). 比べなければ None
    """
    # 比べられる形か (学習に使う列が無いと, 目的の値で行を選んでしまう.
    # 正解の列が 1 つのデータセットの targets は空かその列だけ)
    targets = list(dataset.targets or [])
    targets = targets if len(targets) > 1 else []
    reason = None
    if not DATA_FILE.exists():
        reason = f"{DATA_FILE} がありません"
    elif dataset.target != (TARGETS or [TARGET])[0]:
        reason = (f"データセットの目的変数 {dataset.target} が問題の "
                  f"{(TARGETS or [TARGET])[0]} と違います")
    elif targets != TARGETS:
        reason = (f"データセットの正解の列 {dataset.targets} が問題の "
                  f"{TARGETS} と違います")
    elif not dataset.features:
        reason = "学習に使う列が無いので, 元のデータの行とそろえられません"
    if reason:
        experiment.logger.info(f"今のやり方とは比べません: {reason}")
        return None

    # 元のデータと, 行ごとの今のやり方と目的の値, 分割ごとの行のそろえ
    # (作れなければ通知だけ. 学習と推論パッケージは済んでいる)
    try:
        # 表を整える手順があれば, 整えた表の行で今のやり方と目的の値を作る.
        # 列で書いた今のやり方が集計されず, まとめる行の中で値が違えば
        # 比べない. 0 埋めで足した行は今のやり方が分からないので外す
        data = load_data(DATA_FILE, loader=LOADER, **OPTIONS)
        source = data.frame.reset_index(drop=True)
        mixed = mixed_current(dataset, source)
        if mixed is not None:
            raise ValueError(mixed)
        frame, shaped = shaped_frame(dataset, source)
        added = filled_rows(dataset, source, frame) if shaped else None
        if added is not None:
            experiment.logger.info(
                f"記録の無い日の 0 埋めで足した {int(added.sum())} 行は, "
                f"今のやり方の列 {CURRENT['column']} が 0 で埋める列に無く"
                ", 値が分からないので比べません"
            )
        current = current_values(blanked(frame, added), dataset)
        target = target_values(frame, dataset)
        found_rows = {
            split: matched_current(
                dataset, split, frame, current, target, shaped
            )
            for split in ("valid", "test") if split in dataset.frames
        }
    except (OSError, KeyError, ValueError, TypeError) as error:
        experiment.logger.info(f"今のやり方とは比べません: {error}")
        return None

    # 分割ごとに, 今のやり方の分かる行だけで比べる
    model = model.cpu().eval()
    for split, found in found_rows.items():
        # 正解の列が複数なら, 全ての列の今のやり方が分かる行
        known = found.notna() if found.ndim == 1 else found.notna().all(1)
        keep = torch.tensor(known.to_numpy())
        if not bool(keep.any()):
            experiment.logger.info(
                f"{split}: 今のやり方と比べられる行がありません (元のデータ"
                "とデータセットの行がそろわないか, 今のやり方の値が欠損している)"
            )
            continue
        x, y = dataset.tensors(split)
        with torch.no_grad():
            output = model(x[keep])
        base = torch.tensor(found[known].to_numpy(dtype="float64"))
        row = {"rows": int(keep.sum()), "split_rows": len(found),
               **scores(output, y[keep], base, center, scale)}
        save_evaluation(
            experiment, f"$prefix{split}", row, split=split,
            baseline=BASELINE_NAME, better=BETTER,
            description=(
                f"{BASELINE_LABEL} との比較 (書き方 {CURRENT})。"
                f"元のデータの同じ行が分かる {row['rows']} 行 ({len(found)} "
                f"行のうち) で求めた。{ahead_note(dataset)}"
            )
        )
        experiment.logger.info(f"{split} の今のやり方との比較: {row}")
    current = {"name": BASELINE_NAME, "label": BASELINE_LABEL,
               "splits": found_rows, "note": ahead_note(dataset)}

    return current'''

# 回帰と予測: 今のやり方の値は目的の値と同じ単位
REGRESSION_VALUES = '''

def current_values(
    frame: pd.DataFrame, dataset: Dataset
) -> pd.Series | pd.DataFrame:
    """
    元のデータの行ごとに, 今のやり方の値を作る関数

    Parameters
    ----------
    frame: pd.DataFrame
        元のデータ
    dataset: Dataset
        ML-EDA のデータセット (正解を先へずらす手順を読む)

    Returns
    ----------
    values: pd.Series | pd.DataFrame
        今のやり方の値 (前の期の値が無い行は欠損. 正解の列が複数なら
        TARGETS の列ごと)
    """
    # 正解の列が 1 つならその値. 1〜N 期先の全ては k 番目の列を k 期先と
    # して, まとめて予測する列はそれぞれの列で作る
    lead = lead_params(dataset)
    rows = frame if lead is None else lead_rows(dataset, frame)
    if not TARGETS:
        values = column_current(frame, TARGET, lead, rows)
        return values
    if RANGE:
        values = pd.DataFrame({
            name: column_current(
                frame, TARGET, {**lead, "horizon": shift}, rows
            ) for shift, name in enumerate(TARGETS, start=1)
        })
        return values
    values = pd.DataFrame({name: column_current(frame, name, lead, rows)
                           for name in TARGETS})

    return values


def column_current(
    frame: pd.DataFrame, target: str, lead: Optional[dict],
    rows: pd.DataFrame
) -> pd.Series:
    """
    元のデータの行ごとに, 1 つの正解の列の今のやり方の値を作る関数

    Parameters
    ----------
    frame: pd.DataFrame
        元のデータ
    target: str
        今のやり方の値を作る目的の列 (k 期前と平均で使う)
    lead: Optional[dict]
        正解を先へずらす手順の引数 (horizon はその列の何期先. 無ければ
        None)
    rows: pd.DataFrame
        学習のときに先へずらした行の表 (lead_rows)

    Returns
    ----------
    values: pd.Series
        今のやり方の値 (前の期の値が無い行は欠損)
    """
    # 列はそのまま. k 期前と平均は ML-EDA の過去の値の手順を時刻でずらす
    # 扱い (休みで日が飛んでも暦の k 期前. 系列ごと)
    # 何期先の値を当てる場合 (lead), 行 t の答えは horizon 期先の時刻の
    # 値. 列は答えの時刻の行の値を引く. k 期前は, 答えの時刻の k 期前が
    # 決める時点 t より後なら, 決める時点の値をそのまま答える (k 期前が
    # まだ分からないため. k が horizon 以下なら t の値). 平均は決める時点
    # で求めた値
    if CURRENT["type"] == "column":
        values = pd.to_numeric(frame[CURRENT["column"]], errors="coerce")
        if lead:
            values = led_values(rows, values, lead)
        return values
    k = int(CURRENT["periods"])
    if lead and CURRENT["type"] == "lag":
        k = k - int(lead["horizon"])
        if k <= 0:
            values = pd.to_numeric(frame[target], errors="coerce")
            return values
    params = {"columns": [target], "by": SERIES_BY, "time": TIME_COLUMN,
              "freq": f"{int(INTERVAL_SECONDS)}s", "match": "exact"}
    if CURRENT["type"] == "lag":
        params["lags"] = [k]
        name = f"{target}_lag{k}"
    else:
        params.update(lags=[], windows=[k])
        name = f"{target}_mean{k}"
    shifted = STEPS["lag"].apply(frame, params, {})
    values = pd.to_numeric(shifted[name], errors="coerce")

    return values


def target_values(
    frame: pd.DataFrame, dataset: Dataset
) -> pd.Series | pd.DataFrame:
    """
    元のデータの行ごとの目的の値を返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        元のデータ
    dataset: Dataset
        ML-EDA のデータセット (正解を先へずらす手順を読む)

    Returns
    ----------
    values: pd.Series | pd.DataFrame
        目的の値 (数でない値は欠損. 正解の列が複数なら TARGETS の列ごと)
    """
    # 数の値 (何期先の値を当てる場合は, その期先の時刻の行の値. 1〜N 期先
    # の全ては k 番目の列が k 期先)
    names = [TARGET] if RANGE else TARGETS or [TARGET]
    values = frame[names].apply(pd.to_numeric, errors="coerce")
    lead = lead_params(dataset)
    if lead is not None:
        rows = lead_rows(dataset, frame)
        values = pd.DataFrame({
            name: led_values(rows, values[TARGET], {**lead, "horizon": shift})
            for shift, name in enumerate(TARGETS, start=1)
        } if RANGE else {
            name: led_values(rows, values[name], lead) for name in names
        })
    if not TARGETS:
        return values[TARGET]

    return values


def scores(
    output: torch.Tensor, y: torch.Tensor, current: torch.Tensor,
    center: float, scale: float
) -> dict:
    """
    モデルと今のやり方の ${label} と, その差を求める関数

    Parameters
    ----------
    output: torch.Tensor
        モデルの出力 (標準化した値)
    y: torch.Tensor
        目的の値
    current: torch.Tensor
        今のやり方の値
    center: float
        目的の値の中心
    scale: float
        目的の値の幅

    Returns
    ----------
    result: dict
        $key (モデル), ${key}_baseline (今のやり方), ${key}_diff (モデル -
        今のやり方. 負ならモデルが良い)
    """
    # 元の単位に戻した誤差
    pred = output.squeeze(-1).double() * scale + center
    y = y.double()
    error = pred - y
    model_value = $expression.item()
    error = current - y
    base_value = $expression.item()
    result = {"$key": model_value, "${key}_baseline": base_value,
              "${key}_diff": model_value - base_value}

    return result
'''

# 分類: 元のデータの目的の値をクラスの番号にする部分 (元のデータの行を
# そろえる部分 ALIGN に入れる. 前処理は POSITIVE_READING の関数でかける)
CLASSIFICATION_TARGET = '''

def target_values(frame: pd.DataFrame, dataset: Dataset) -> pd.Series:
    """
    元のデータの行ごとのクラスの番号を返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        元のデータ
    dataset: Dataset
        ML-EDA のデータセット (クラスの名前と前処理のレシピ)

    Returns
    ----------
    values: pd.Series
        クラスの番号 (クラスに無い値は欠損)
    """
    # データセットを書き出したときと同じ手順をかけた値から番号
    index = {name: number for number, name in enumerate(
        class_names(dataset.info["classes"])
    )}
    labels = applied(frame[TARGET].dropna(), target_specs(dataset)).dropna()
    values = pd.Series(class_names(labels.tolist()), index=labels.index)
    values = values.map(index).reindex(frame.index).astype("float64")

    # 正解を先へずらしたデータセットなら, その期先の行の値
    lead = lead_params(dataset)
    if lead is not None:
        values = led_values(lead_rows(dataset, frame), values, lead)

    return values
'''

# 分類: 今のやり方は当たりのクラスに回したか (行動したか) の列
CLASSIFICATION_VALUES = '''

def acted(column: pd.Series) -> pd.Series:
    """
    行動したかの列を真偽値にする関数

    Parameters
    ----------
    column: pd.Series
        列 (真偽値, 数, yes や true の文字)

    Returns
    ----------
    flags: pd.Series
        行動したか (読めない値と欠損は欠損)
    """
    # 数は 0 より大きいか, 文字は決まった言葉 (読めない文字は欠損)
    if pd.api.types.is_bool_dtype(column):
        flags = column.astype("boolean")
        return flags
    if pd.api.types.is_numeric_dtype(column):
        flags = (column > 0).astype("boolean").where(column.notna())
        return flags
    text = column.astype(str).str.strip().str.lower()
    yes = text.isin(["yes", "y", "true", "1", "はい", "済"])
    no = text.isin(["no", "n", "false", "0", "いいえ", "未"])
    flags = yes.astype("boolean").where(yes | no)

    return flags


def current_values(frame: pd.DataFrame, dataset: Dataset) -> pd.Series:
    """
    元のデータの行ごとに, 今のやり方が選んだクラスの番号を作る関数

    Parameters
    ----------
    frame: pd.DataFrame
        元のデータ
    dataset: Dataset
        ML-EDA のデータセット (クラスの名前)

    Returns
    ----------
    values: pd.Series
        行動した行は当たりのクラス, しなかった行はもう 1 つのクラスの番号
        (読めない行は欠損. 先の値を当てるなら, その期先の行の値)

    Raises
    ----------
    ValueError
        2 クラスでない場合
    """
    # 2 クラスで, 当たりのクラスがあること
    hit = positive_number(dataset)
    if hit is None:
        raise ValueError(
            f"当たりのクラス {POSITIVE_CLASS} のある 2 クラスの分類だけ比べ"
            f"ます (クラス: {class_names(dataset.info['classes'])})"
        )

    # 行動したかから, 選んだクラス
    flags = acted(frame[CURRENT["column"]])
    chosen = flags.fillna(False).astype(bool)
    known = flags.notna().astype(bool)
    values = pd.Series(float(1 - hit), index=frame.index).where(
        ~chosen, float(hit)
    ).where(known)

    # 正解を先へずらしたデータセットなら, 正解の行 (その期先の行) の値
    lead = lead_params(dataset)
    if lead is not None:
        values = led_values(lead_rows(dataset, frame), values, lead)

    return values


def scores(
    output: torch.Tensor, y: torch.Tensor, current: torch.Tensor,
    center: float, scale: float
) -> dict:
    """
    モデルと今のやり方の accuracy と, その差を求める関数

    Parameters
    ----------
    output: torch.Tensor
        モデルの出力 (softmax を付けない値)
    y: torch.Tensor
        クラスの番号
    current: torch.Tensor
        今のやり方が選んだクラスの番号
    center: float
        回帰とそろえるための引数 (使わない)
    scale: float
        回帰とそろえるための引数 (使わない)

    Returns
    ----------
    result: dict
        accuracy (モデル), accuracy_baseline (今のやり方), accuracy_diff
        (モデル - 今のやり方. 正ならモデルが良い)
    """
    # accuracy
    model_value = (output.argmax(dim=1) == y).float().mean().item()
    base_value = (current.long() == y).float().mean().item()
    result = {"accuracy": model_value, "accuracy_baseline": base_value,
              "accuracy_diff": model_value - base_value}

    return result
'''

# 今のやり方をデータの上で作れない骨組み (画像, 文, 音声, 点群, 画像の領域と
# 点群の正解)
# で, 答えた今のやり方での指標の値とテスト用の値を並べる部分
REPORTED = '''

# 比べる相手 (今のやり方). 今のやり方の結果を 1 件ずつ並べられないので, 問題
# の設定で答えた今のやり方での指標の値 (ml.parts.0.evaluation.current) と,
# テスト用の分割のモデルの値を並べる. 数えた件が違うので目安
BASELINE_NAME = $name
BASELINE_VALUE = $value
REPORTED_TEXT = $text

# 並べる指標の画面の名前と, 数え方と単位
METRIC_NAME = $metric_name
METRIC_COUNTING = $counting

# 評価の表の列ごとの指標の向き (ML-Found が同じ指標の _baseline と _diff の
# 列にも広げる)
BETTER = $better


def save_reported(experiment: Experiment, key: str, value: float) -> None:
    """
    テスト用の分割のモデルの値を, 答えた今のやり方の値と並べて評価の表
    (evaluations/${prefix}test.json) に書く関数

    Parameters
    ----------
    experiment: Experiment
        実験 (train.log と evaluations/ に書く)
    key: str
        指標の名前
    value: float
        テスト用の分割のモデルの値

    Returns
    ----------
    None
    """
    # モデル, 今のやり方 (答えた値), 差 (モデル - 今のやり方)
    row = {key: value, f"{key}_baseline": BASELINE_VALUE,
           f"{key}_diff": value - BASELINE_VALUE}
    save_evaluation(experiment, "${prefix}test", row, split="test",
                    baseline=BASELINE_NAME, better=BETTER,
                    description=REPORTED_TEXT)
    experiment.logger.info(
        f"テスト用の {METRIC_NAME} ({METRIC_COUNTING}): モデル {value:.4f}, "
        f"{BASELINE_NAME} (答えた値) {BASELINE_VALUE:.4f}. 別のデータで"
        "数えた値との比較なので, 目安です"
    )
'''

# 今のやり方での指標の値と並べる指標の, 数え方と単位 (名前は METRIC_TITLES)
REPORTED_METRICS = {
    "accuracy": "テスト用の件のうち当たった割合. 0 から 1",
    "mae": "目的の値の単位",
    "rmse": "目的の値の単位",
    "iou": ("クラスごとの重なりの画素数を和の画素数で割り, 背景を除くクラスで"
            "平均. 予測にも正解にも無いクラスは 1. 0 から 1"),
    "miou": ("クラスごとの重なりの画素数を和の画素数で割り, 背景を除くクラス"
             "で平均. 予測にも正解にも無いクラスは 1. 0 から 1"),
    "chamfer": ("予測の点から正解の最も近い点までの 2 乗しない距離の平均と, "
                "逆向きの平均の和の半分. データセットの座標の単位"),
}

# 回帰と予測の指標 (名前, 式, 名前の文)
METRIC_EXPRESSIONS = {
    "mae": ("error.abs().mean()", METRIC_NAMES["mae"]),
    "rmse": ("error.pow(2).mean().sqrt()", METRIC_NAMES["rmse"]),
}


def metric_better(metric: str) -> str:
    """
    最良を選ぶ指標の候補の向きを返す関数

    Parameters
    ----------
    metric: str
        指標の名前 (METRICS の値)

    Returns
    ----------
    better: str
        lower (小さいほど良い) か higher (大きいほど良い)
    """
    # 候補の表の向き (loss は 2 つあるがどちらも lower)
    better = next(item["better"] for item in METRICS
                  if item["value"] == metric)

    return better


def python_value(value: Any) -> str:
    """
    値を, 79 文字に収まる Python の式にする関数

    Parameters
    ----------
    value: Any
        辞書, 並び, 文字, 数, 真偽値か None

    Returns
    ----------
    text: str
        式 (長い値は括弧の中で折り返す)
    """
    # pprint の形 (Python の式として有効. 真偽値と None もそのまま)
    text = pformat(value, width=60, sort_dicts=False)

    return text


def baseline_reason(
    problem: dict, stages: dict, data_file: Optional[Path],
    current_key: str = "action.current"
) -> Optional[str]:
    """
    学習のスクリプトで今のやり方と比べられない理由を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)
    stages: dict
        受け渡し
    data_file: Optional[Path]
        プロジェクトに写すデータ (無ければ None)
    current_key: str = "action.current"
        比べる相手を答える場所 (段に分けた問題の最後でない段は
        ml.parts.<番号>.current. 答えていない理由の文に書く)

    Returns
    ----------
    reason: Optional[str]
        理由の文 (比べられるなら None)
    """
    # 1 件の中身で学ぶデータか, 今のやり方をデータで書いたか, データを入れたか
    current = active_value(problem, "action.current")
    task = stages["data"]["task"]
    reason: Optional[str] = None
    if content_kind(stages) is not None:
        reason = ("入れたデータが 1 件の中身で学ぶ画像, 文, 音声か点群で, "
                  "データセットに学習に使う列が無く, 元のデータの同じ行が"
                  "分からない")
    elif not isinstance(current, dict) or "type" not in current:
        reason = (
            "問題に今のやり方をデータで書いていない (今のやり方をデータで"
            "書く問い, action.current)" if current_key == "action.current"
            else "問題にこの段の比べる相手をデータで書いていない (この段の"
            f"予測をデータの上の何と比べるかの問い, {current_key})"
        )
    elif stages["data"].get("targets") and current["type"] == "column":
        reason = ("まとめて予測する列があり, 今のやり方の値の列からは正解の"
                  "列ごとの値を作れない")
    elif data_file is None:
        reason = "問題に手元のデータを入れていない"

    # k 期前と平均は時刻の列と間隔, 分類は当たりのクラスと列
    elif current["type"] != "column" and (
        not stages["data"]["time_column"]
        or not get_value(problem, "data.interval_seconds")
    ):
        reason = "k 期前と平均を数える時刻の列か, 時刻の間隔が分からない"
    elif task == "classification" and (
        current["type"] != "column"
        or active_value(problem, f"{PART}.positive") is None
    ):
        reason = ("分類は当たりのクラス (positive) と, 当たりのクラスに"
                  "回したかの列で書いた今のやり方だけと比べる")

    return reason


def baseline_note(
    problem: dict, reason: str, comment_lines: Callable, retry: bool = True,
    hint: str = ""
) -> str:
    """
    今のやり方と比べない理由を, 学習のスクリプトのコメントにする関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)
    reason: str
        比べない理由
    comment_lines: Callable
        文を 1 行ずつのコメントにする関数 (skeleton.comment_lines)
    retry: bool = True
        答えて書き出し直せば比べることを書くか (画像, 文, 音声, 点群では
        False で, 代わりに hint を書く)
    hint: str = ""
        retry でないときに書く, 今のやり方での指標の値を答えれば並べる
        ことの文 (reported_hint)

    Returns
    ----------
    note: str
        コメントの行
    """
    # 比べる相手の名前と理由と, 比べるための手
    name = active_value(problem, f"{PART}.baseline") or DEFAULT_NAME
    text = f"比べる相手 ({name}): {reason}ので, 今のやり方とは比べない"
    if retry:
        text += (". 答えて雛形を書き出し直すと, 検証用とテスト用で今のやり方"
                 "と比べた評価の表 (evaluations/"
                 f"{EVALUATION_PREFIX}<分割>.json) を書く")
    else:
        text += f". {hint}"
    note = "\n" + comment_lines(text, indent="")

    return note


def screen_reason(reason: str) -> str:
    """
    今のやり方と比べない理由 (学習のスクリプトのコメントの文) を, 画面の文の
    句読点 (「、」「。」) にする関数

    ML-Dashboard の評価のタブが current_untested.json の reason をそのまま
    出すので, 他の画面の文と句読点をそろえるため

    Parameters
    ----------
    reason: str
        比べない理由 (baseline_reason. 「, 」でつなぎ, 句点の無い文)

    Returns
    ----------
    text: str
        「, 」を「、」にし, 末尾を「。」で閉じた文
    """
    text = reason.replace(", ", "、").rstrip(". ") + "。"

    return text


def untested_code(
    problem: dict, stages: dict, reason: str, literal: Callable,
    current_key: str = "action.current"
) -> str:
    """
    今のやり方と比べなかったことを, 結果の良し悪しの判定の文に足すための
    定数の行を作る関数

    判定は学習用のデータから作った, 常に同じ値を返すモデルとだけ比べるので, 何も足さないと,
    ユーザーは問題の設定で答えた比べる相手 (前の日と同じ, など) に勝ったと
    誤解するため. 学習のスクリプトの save_trivial が, この定数を
    evaluations/current_untested.json に書き, ml_quest.verdict が読む

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)
    stages: dict
        受け渡し
    reason: str
        比べない理由 (baseline_reason. 画面の文の句読点にして書く)
    literal: Callable
        文字を Python の式にする関数 (skeleton.literal)
    current_key: str = "action.current"
        比べる相手を答える場所 (段に分けた問題の最後でない段は
        ml.parts.<番号>.current)

    Returns
    ----------
    code: str
        前に空行を 2 つ置いた, 定数 UNTESTED の行
    """
    # 問題の設定で答えた比べる相手の名前と, 答えると比べられる問いの題 (データを
    # 書く問いに答えていないときで, その問いが出る問題だけ)
    name = active_value(problem, f"{PART}.baseline")
    current = active_value(problem, "action.current")
    question = ""
    if (content_kind(stages) is None
            and not (isinstance(current, dict) and "type" in current)
            and applies(problem, BY_ID["action.current"])):
        question = (BY_ID["action.current"]["title"]
                    if current_key == "action.current"
                    else PART_CURRENT_TEXTS["title"])
    code = (
        "\n\n# 結果の良し悪しの判定の文に足す, 今のやり方と比べなかったこと "
        "(問題の設定で答えた\n# 比べる相手, 答えると比べられる問い, 理由. "
        "save_trivial が評価の表に書く)\n"
        "UNTESTED = {\"untested\": {\n"
        f"    \"name\": {literal(name if isinstance(name, str) else '')},\n"
        f"    \"question\": {literal(question)},\n"
        f"    \"reason\": {literal(screen_reason(reason))},\n"
        "}}"
    )

    return code


def baseline_code(
    problem: dict, stages: dict, data_file: Path, literal: Callable
) -> str:
    """
    今のやり方と比べる部分の学習のスクリプトを作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 比べられるもの)
    stages: dict
        受け渡し
    data_file: Path
        プロジェクトに写すデータ (プロジェクトからの相対)
    literal: Callable
        文字を Python の式にする関数 (skeleton.literal)

    Returns
    ----------
    code: str
        定数, 今のやり方の値, 行のそろえ, 比べる関数
    """
    # 今のやり方の値と比べ方 (タスクごと. 分類は accuracy で比べる)
    data = stages["data"]
    metric = stages["training"]["metric"]
    if data["task"] == "classification":
        values = CLASSIFICATION_VALUES
        metric = "accuracy"
    else:
        expression, label = METRIC_EXPRESSIONS[metric]
        values = Template(REGRESSION_VALUES).substitute(
            key=metric, expression=expression, label=label
        )

    # 定数 (元のデータの読み方はデータの分析の段階と同じ). 行のそろえの後ろに
    name = active_value(problem, f"{PART}.baseline") or DEFAULT_NAME
    code = align_code(problem, stages, data_file, literal)
    code += Template(BASELINE).substitute(
        name=literal(str(name)), label=literal(reported_label(problem)),
        current=python_value(active_value(problem, "action.current")),
        series_by=python_value(list(data["series_by"])),
        interval=python_value(get_value(problem, "data.interval_seconds")),
        range=python_value(data.get("horizon_mode") == "range"
                           and not data.get("targets")),
        values=values, prefix=EVALUATION_PREFIX,
        better=python_value({metric: metric_better(metric)}),
    )

    return code


def align_code(
    problem: dict, stages: dict, data_file: Path, literal: Callable
) -> str:
    """
    元のデータの行をデータセットの分割の行とそろえる部分の学習のスクリプト
    を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)
    stages: dict
        受け渡し
    data_file: Path
        プロジェクトに写すデータ (プロジェクトからの相対)
    literal: Callable
        文字を Python の式にする関数 (skeleton.literal)

    Returns
    ----------
    code: str
        元のデータの読み方と目的の列の定数, 表を整える手順と行のそろえの
        関数 (分類は目的の値をクラスの番号にする関数も)
    """
    # 元のデータの読み方はデータの分析の段階と同じ
    data = stages["data"]
    load = recipe_from(problem)["load"] or {}
    code = Template(ALIGN).substitute(
        data_file=literal(data_file.as_posix()),
        loader=literal(load.get("loader")),
        options=python_value(load.get("options") or {}),
        target=literal(data["target"]),
        time_column=literal(data["time_column"]),
        targets=python_value(target_names(data)),
        target_code=CLASSIFICATION_TARGET
        if data["task"] == "classification" else "",
    )

    return code


def target_names(data: dict) -> list[str]:
    """
    データセットの正解の列の並びを返す関数 (ML-EDA の Dataset.targets と
    同じ並び)

    Parameters
    ----------
    data: dict
        受け渡しのデータの分析の値

    Returns
    ----------
    names: list[str]
        まとめて予測する列 (targets) か, 1〜N 期先の全ての列
        (<目的の列>_lead<k>). 正解の列が 1 つなら空
    """
    # range の lead が作る列の名前は ML-EDA の lead_labels と同じ
    if data.get("targets"):
        names = list(data["targets"])
        return names
    horizon = data.get("horizon") or 1
    if data.get("horizon_mode") == "range" and isinstance(horizon, int):
        names = [f"{data['target']}_lead{shift}"
                 for shift in range(1, horizon + 1)]
        return names
    names = []

    return names


def reported_value(problem: dict) -> Optional[float]:
    """
    答えた今のやり方での指標の値を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    value: Optional[float]
        値 (問いが要らないか, 答えていないか, エラーがあれば None)
    """
    # 要る問いの, 確認でエラーの無い答えだけ (有限でない数, 負, 割合の指標
    # で 1 を超える値は答えていない扱い)
    value = active_value(problem, KEY)
    if value is None or reported_error(problem) is not None:
        value = None
    else:
        value = float(value)

    return value


def reported_hint(problem: dict, metrics: str) -> str:
    """
    今のやり方での指標の値を答えれば並べられることの文を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)
    metrics: str
        その骨組みで並べられる指標 (例: accuracy)

    Returns
    ----------
    hint: str
        文 (句点なし. 答えた値にエラーがあればその直し方, 問いが要る指標
        なら問いの題, 他は指標の選び直しと問いの題)
    """
    # 答えた値のエラー, 答える問い, 並べられる指標
    error = reported_error(problem)
    title = f"8 の「{question_title(problem)}」({KEY}) "
    if error:
        hint = (f"答えた今のやり方での指標の値は使えないので並べない ({error})"
                f". {title}の答えを直して書き出し直すと, テスト用の値と並べる")
    elif applies(problem, BY_ID[KEY]):
        hint = f"{title}に答えて書き出し直すと, テスト用の値と並べる"
    else:
        hint = (f"最良を選ぶ指標を {metrics} にし, {title}に答えて書き出し"
                "直すと, テスト用の値と並べる")

    return hint


def question_title(problem: dict) -> str:
    """
    今のやり方での指標の値の問いの題を, 画面と同じ文で返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    title: str
        questions の返す題 (「この指標」を最良を選ぶ指標の名前に)
    """
    # 画面の問いの並びと同じ題
    title = next(item["title"] for item in questions(problem)
                 if item["id"] == KEY)

    return title


def reported_error(problem: dict) -> Optional[str]:
    """
    答えた今のやり方での指標の値のエラーを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    error: Optional[str]
        確認の文 (答えていないか, エラーが無ければ None)
    """
    # 問いが要るときの答えだけを, 確認と同じ決まりで
    value = active_value(problem, KEY)
    metric = active_value(problem, f"{PART}.evaluation.metric")
    found = reported_range(metric, value, problem)
    error = found[0]["message"] if found else None

    return error


def reported_label(problem: dict) -> str:
    """
    答えた値の説明の文の, 比べる相手の呼び方を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    label: str
        「今のやり方」か「今のやり方 (名前)」(名前が既定と同じなら省く)
    """
    # 既定の名前を括弧で繰り返さない呼び方
    name = active_value(problem, f"{PART}.baseline") or DEFAULT_NAME
    label = DEFAULT_NAME if name == DEFAULT_NAME else (
        f"{DEFAULT_NAME} ({name})"
    )

    return label


def reported_code(problem: dict, literal: Callable, metric: str) -> str:
    """
    答えた今のやり方での指標の値とテスト用の値を並べる部分の学習の
    スクリプトを作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 今のやり方での指標の値を答えたもの)
    literal: Callable
        文字を Python の式にする関数 (skeleton.literal)
    metric: str
        並べる指標の名前 (REPORTED_METRICS の鍵)

    Returns
    ----------
    code: str
        定数と, 評価の表に書く関数 (前後の空行なし. 置く側が空行を足す)
    """
    # 相手の名前, 答えた値, 表の説明 (数え方と単位)
    name = active_value(problem, f"{PART}.baseline") or DEFAULT_NAME
    better = "大きい" if metric_better(metric) == "higher" else "小さい"
    text = (f"{reported_label(problem)} の値は問題で答えた値 ("
            f"{PART}.evaluation.current) で、モデルの値はテスト用の分割で"
            f"求めた {METRIC_TITLES[metric]} ({REPORTED_METRICS[metric]})"
            f"。差 ({metric}_diff) はモデル"
            f" − 今のやり方で、{metric} は{better}ほど良い。別のデータで"
            "数えた値との比較なので、目安です。")
    code = Template(REPORTED).substitute(
        name=literal(str(name)),
        value=python_value(reported_value(problem)),
        text=literal(text), prefix=EVALUATION_PREFIX,
        metric_name=literal(METRIC_TITLES[metric]),
        counting=literal(REPORTED_METRICS[metric]),
        better=python_value({metric: metric_better(metric)}),
    ).strip("\n")

    return code


def reported_current(problem: dict, literal: Callable, metric: str) -> str:
    """
    答えた今のやり方の値を, 結果の良し悪しの判定の表 (trivial_test) の
    相手にも入れるための定数の行を作る関数

    判定が今のやり方を見ないと, 今のやり方に負けたモデルでも, 常に最頻値を
    返すモデルに勝てば良いと出て, ユーザーが誤った結論を信じるため

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 今のやり方での指標の値を答えたもの)
    literal: Callable
        文字を Python の式にする関数 (skeleton.literal)
    metric: str
        並べる指標の名前 (accuracy, mae か rmse)

    Returns
    ----------
    code: str
        前に空行を 2 つ置いた, 定数 REPORTED の行
    """
    # 相手の呼び方, 答えた値, 指標と画面の名前 (save_trivial が読む)
    code = (
        "\n\n# 結果の良し悪しの判定の相手にも入れる, 答えた今のやり方の値\n"
        "REPORTED = {\n"
        f"    \"name\": {literal(reported_label(problem))},\n"
        "    \"reported\": BASELINE_VALUE,\n"
        f"    \"metric\": {literal(metric)},\n"
        f"    \"metric_name\": {literal(METRIC_TITLES[metric])},\n"
        "}"
    )

    return code


def reported_sentence(problem: dict, metric: str) -> str:
    """
    README の, 答えた今のやり方での指標の値と並べることの文を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 今のやり方での指標の値を答えたもの)
    metric: str
        並べる指標の名前

    Returns
    ----------
    sentence: str
        文 (句点なし)
    """
    # 何と並べ, どう数え, どこに書き, どれだけ確かか
    value = reported_value(problem)
    sentence = (
        "今のやり方とは同じ件で比べず, 問題で答えた今のやり方での "
        f"`{metric}` の値 ({value:g}. `{PART}.evaluation.current`) と, "
        f"テスト用の分割のモデルの {METRIC_TITLES[metric]} ("
        f"{REPORTED_METRICS[metric]}) を評価の"
        f"表 (`evaluations/{EVALUATION_PREFIX}test.json`) に並べる (別の"
        "データで数えた値との比較なので, 目安です. テスト用の分割が無ければ並べず"
        ", `train.log` に書く)"
    )

    return sentence


def predict_log(problem: dict) -> str:
    """
    train.log の初めの行の, 予測することの句を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    text: str
        f 文字列の中に置く句 (何を出すかが空なら空)
    """
    # 何を出すかが空のときの句の省略
    text = ("予測すること: {PREDICT}. "
            if active_value(problem, f"{PART}.what") else "")

    return text
