"""
つないだ部品から, 学習のプロジェクトを書き出す

train.py は, 部品ごとのコードをつないだ順に並べて作る. どの部品のコードも (cfg,
work) を受け取って work に結果を足す同じ形なので, 部品を増やすときは BLOCK_CODES に
足すだけでよい
"""
import json
from string import Template
from typing import Any, Callable

from ml_quest.block_sets import ENCODINGS, TABLE_SEPARATORS, item_table
from ml_quest.blocks import (
    BLOCKS_KEY, assumed_blocks, block_problem, block_sentences
)
from ml_quest.problem import content_kind_of, get_value, reading_options
from ml_quest.questions import PART

# 学習のスクリプトが読み込むライブラリの, ML-Found の登録簿の機能の名前
BLOCK_LIBRARIES = ["eda", "inference", "huggingface"]

# 全ての件の前に, 最後まで動くかを試す件数
TRIAL = 40

# 1 回にモデルに渡す件数
BATCH_SIZE = 8

# 書き出した後にすること (画面と README の文. ファイルの名前とコマンドは ` で囲む)
BLOCK_STEPS = [
    {"stage": "train", "optional": False,
     "text": "学習・評価の段階で学習を始めてください (自分で動かすなら `python "
             "train.py`)。先に少ない件数で最後まで動くかを試し、動いたら全ての件に"
             "進みます。取り出した特徴は保存するので、途中で止めても続きから始まり"
             "ます。"},
    {"stage": "infer", "optional": False,
     "text": "推論の段階で、グループごとの代表を見るか聴いて、特徴を言葉にしてくだ"
             "さい。新しい件を渡すと、どのグループに近いかも分かります。"},
]

# 学習のスクリプトの頭 (読み込みと, 問題の設定から決まる値)
BLOCK_HEAD = '''"""
問題の設定 (problem.yaml) から ML-Quest が書き出した学習のスクリプト

次の部品を, この順につないで動かす. 公開モデルの特徴をそのまま使うので, モデルの学
習はしない

$chain
"""
from dataclasses import dataclass, replace
from functools import partial
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Callable, Optional
import unicodedata

from ml_eda import Data, load_data
from ml_found import (
    load_project_config, save_evaluation, start_experiment, track_run,
    write_task
)
from ml_inference import (
    $names
)
import numpy as np
import pandas as pd

# このプロジェクトのディレクトリ (ML-Found のプロジェクト)
PROJECT_DIR = Path(__file__).resolve().parent

# 問題の名前と, task.yaml に書く何の実験か (正解は使わないので none)
PROBLEM_NAME = $name
TASK = {
    "role": "group", "output": "cluster", "method": "pretrained",
    "what": $what,
    "target": {"origin": {"type": "none"}},
}

# データの読み方 (ML-EDA の load_data に渡す. None は ML-EDA の推定)
LOADER = $loader
OPTIONS = $options

# 件ごとの情報の表の, 区切りの文字と, 順に試す文字コード
SEPARATORS = $separators
ENCODINGS = $encodings


@dataclass
class Work:
    # 読んだデータと, 件と同じ順の件ごとの情報の表 (文字のまま. 無ければ None)
    data: Data
    table: Optional[pd.DataFrame]
    # 評価と推論パッケージを書くフォルダと, 取り出した特徴のファイル
    place: Path
    features_file: Path
    # 使うデバイスと, 少ない件数で試しているところか
    device: str
    trial: bool
    # 進み具合を伝える関数, この件数より前に終えた件数, 全体の件数
    tell: Callable[[int, int], None]
    done: int
    total: int
    # 部品が順に足す結果
    features: Optional[ItemFeatures] = None
    clusters: Optional[Clusters] = None
    compared: Optional[dict] = None
'''

# データと表を読み, 部品を順に動かす所 (どの並びでも同じ)
BLOCK_COMMON = '''

def place_key(path: str) -> str:
    """
    同じファイルを指す場所を比べるための文字にする関数

    Parameters
    ----------
    path: str
        場所

    Returns
    ----------
    key: str
        濁点などの書き方をそろえた文字 (ファイルの名前と表の文字では, 同じ字でも中
        の書き方が違うことがあるため)
    """
    key = unicodedata.normalize("NFC", path)

    return key


def text_of(value: Any) -> str:
    """
    表の値を文字にする関数

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    text: str
        前後の空白を除いた文字 (欠けた値は空. 整数の列が欠けた値のために 1.0 にな
        っていれば 1)
    """
    if pd.isna(value):
        return ""
    whole = isinstance(value, float) and value.is_integer()
    text = str(int(value) if whole else value).strip()

    return text


def read_table(path: Path) -> pd.DataFrame:
    """
    件ごとの情報の表を, 文字のまま読む関数

    Parameters
    ----------
    path: Path
        表の場所

    Returns
    ----------
    table: pd.DataFrame
        表

    Raises
    ----------
    ValueError
        どの文字コードでも読めない場合
    """
    for encoding in ENCODINGS:
        try:
            table = pd.read_csv(
                path, dtype=str, keep_default_na=False, encoding=encoding,
                sep=SEPARATORS[path.suffix.lower()]
            )
        except UnicodeDecodeError:
            continue
        table = table.apply(lambda column: column.str.strip())
        return table

    raise ValueError(f"{path.name} の文字コードを読めません。")


def item_places(data: Data) -> dict[str, int]:
    """
    ファイルの場所から, データの何件目かを引く辞書を作る関数

    Parameters
    ----------
    data: Data
        読んだデータ

    Returns
    ----------
    places: dict[str, int]
        リンクのままの場所と, リンクをたどった場所から件の位置
    """
    root = Path(data.source.get("root") or data.source["path"])
    places: dict[str, int] = {}
    for index, item in enumerate(data.frame[data.roles.get("path", "file")]):
        path = root / str(item)
        for place in (os.path.abspath(path), os.path.realpath(path)):
            places.setdefault(place_key(place), index)

    return places


def item_table(cfg: Any, data: Data) -> Optional[pd.DataFrame]:
    """
    件ごとの情報の表を, データの件と同じ順に並べる関数

    Parameters
    ----------
    cfg: Any
        config (data.table, data.file_column)
    data: Data
        読んだデータ

    Returns
    ----------
    table: Optional[pd.DataFrame]
        件と同じ順の表 (表に無い件は空の文字. 表の無いデータでは None)

    Raises
    ----------
    ValueError
        config に書いた表か, ファイルの場所の列が無い場合
    """
    # 表の中の文と, フォルダの名前が正解の画像は, 読んだ表が件ごとの情報
    if cfg.data.table is None:
        used = set(data.roles.values()) - {data.roles.get("label")}
        names = [name for name in data.frame.columns
                 if name not in used and name != "file"
                 and (data.kind == "text" or name == data.roles.get("label"))]
        table = pd.DataFrame({
            str(name): [text_of(value) for value in data.frame[name]]
            for name in names
        }) if names else None
        return table

    # 表のあるフォルダか, その直下のフォルダからの場所でのファイルとの対応付け
    path = Path(cfg.data.dataset).expanduser() / cfg.data.table
    table = read_table(path) if path.is_file() else pd.DataFrame()
    if cfg.data.file_column not in table:
        raise ValueError(
            f"表 {path.name} が無いか、「{cfg.data.file_column}」の列がありません。"
            "config の data.table と data.file_column を直してください。"
        )
    places = item_places(data)
    folders = [path.parent, *sorted(
        folder for folder in path.parent.iterdir() if folder.is_dir()
    )]
    order = np.full(len(data.frame), -1)
    for number, value in enumerate(table[cfg.data.file_column]):
        found = [places.get(place_key(read(folder / value)))
                 for folder in folders if value
                 for read in (os.path.abspath, os.path.realpath)]
        index = next((item for item in found if item is not None), None)
        if index is not None and order[index] < 0:
            order[index] = number
    table = table.drop(columns=cfg.data.file_column)
    table = table.reindex(order).fillna("").reset_index(drop=True)

    return table


def numbered(table: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """
    表の, 数だけの列を数にする関数

    Parameters
    ----------
    table: Optional[pd.DataFrame]
        文字のままの表

    Returns
    ----------
    numbers: Optional[pd.DataFrame]
        表 (空の文字は欠けた値にする. 007 のように 0 で始まる値のある列は番号とみな
        して, 文字のまま残す)
    """
    if table is None:
        return None
    numbers = table.replace("", None)
    for name in numbers.columns:
        given = numbers[name].dropna()
        if len(given) and given.str.fullmatch(
            r"-?(0|[1-9]\\d*)(\\.\\d+)?"
        ).all():
            numbers[name] = pd.to_numeric(numbers[name])

    return numbers


def spread(rows: np.ndarray, count: int) -> np.ndarray:
    """
    並びから, 間を空けて同じ間隔で選ぶ関数

    Parameters
    ----------
    rows: np.ndarray
        件の位置の並び
    count: int
        選ぶ件数

    Returns
    ----------
    picked: np.ndarray
        選んだ位置 (足りなければ全て)
    """
    if len(rows) <= count:
        return rows
    picked = rows[np.linspace(0, len(rows) - 1, count).round().astype(int)]

    return picked


def load_picked(data: Data, rows: np.ndarray, index: int) -> Any:
    """
    選んだ件の中身を読む関数

    Parameters
    ----------
    data: Data
        元のデータ
    rows: np.ndarray
        選んだ件の, 元のデータでの位置
    index: int
        選んだ中での位置

    Returns
    ----------
    item: Any
        中身
    """
    item = data.load_item(int(rows[index]))

    return item


def trial_work(cfg: Any, work: Work, folder: Path) -> Optional[Work]:
    """
    少ない件数で最後まで試すための, 一部の件だけの Work を作る関数

    Parameters
    ----------
    cfg: Any
        config (data.trial)
    work: Work
        全ての件
    folder: Path
        試した結果を書くフォルダ

    Returns
    ----------
    small: Optional[Work]
        選んだ件だけの Work (全ての件が選んだ件の 2 倍までなら, 試す意味が無いので
        None)
    """
    everything = np.arange(len(work.data.frame))
    rows = np.unique(np.concatenate([
        spread(everything, cfg.data.trial),
        *(part for pick in PICKS for part in pick(cfg, work))
    ])).astype(int)
    if len(everything) <= len(rows) * 2:
        return None
    data = replace(
        work.data, frame=work.data.frame.iloc[rows].reset_index(drop=True),
        item_loader=partial(load_picked, work.data, rows), head_loader=None
    )
    table = None if work.table is None else (
        work.table.iloc[rows].reset_index(drop=True))
    small = replace(
        work, data=data, table=table, place=folder, trial=True,
        features_file=folder / "features.npz"
    )

    return small


def run_blocks(cfg: Any, work: Work) -> list[str]:
    """
    つないだ部品を順に動かす関数

    Parameters
    ----------
    cfg: Any
        config
    work: Work
        データ (部品が結果を足す)

    Returns
    ----------
    notes: list[str]
        train.log に残す, 部品ごとの結果の文
    """
    notes = []
    for block in BLOCKS:
        notes += block(cfg, work)

        # 特徴を取り出した後も部品の区切りで止めるための, 進み具合の通知
        work.tell(work.done + len(work.data.frame), work.total)

    return notes
'''

# 部品ごとのコード. ml_inference から読む名前, つなぐ関数, 試すときに入れる件を選ぶ
# 関数 (無ければ空), コードの順
BLOCK_CODES: dict[str, tuple[tuple[str, ...], str, str, str]] = {}

BLOCK_CODES["public_features"] = (
    ("extract_features",), "take_features", "", '''

def tell_part(work: Work, done: int, count: int) -> None:
    """
    特徴を取り出した件数を, 全体の進み具合にして伝える関数

    Parameters
    ----------
    work: Work
        データと, 前に終えた件数
    done: int
        終えた件数
    count: int
        取り出す件数 (同じファイルの件は 1 つと数えるので, データの件数より少ない
        ことがある)

    Returns
    ----------
    None
    """
    work.tell(work.done + round(done / count * len(work.data.frame)),
              work.total)


def take_features(cfg: Any, work: Work) -> list[str]:
    """
    公開モデルで 1 件ごとの特徴を取り出す関数

    Parameters
    ----------
    cfg: Any
        config (blocks.public_features)
    work: Work
        features を足す

    Returns
    ----------
    notes: list[str]
        train.log に残す文
    """
    part = cfg.blocks.public_features
    work.features = extract_features(
        {"name": part.model, "layer": part.layer}, work.data,
        work.features_file, seconds=part.seconds, batch_size=part.batch_size,
        device=work.device, progress=partial(tell_part, work)
    )
    settings, failed = work.features.settings, [
        reason for reason in work.features.reasons if reason]
    layer = f" の {settings['layer']} 層目" if settings["layer"] else ""
    fine = len(work.data.frame) - len(failed)
    notes = [f"特徴: {settings['name']}{layer}で {fine:,} 件から取り出しました"]
    if failed:
        most = max(set(failed), key=failed.count).rstrip("。")
        notes.append(f"特徴を取り出せなかった件: {len(failed):,} 件 (一番多い理由: "
                     f"{most})")

    return notes
''')

BLOCK_CODES["split_clusters"] = (
    ("split_clusters", "summarize_clusters"), "make_groups", "enough_rows", '''
# グループの数ごとの安定性と, グループの要約の評価の名前 (evaluations/<名前>.json)
COUNTS = "group_counts"
SUMMARY = "group_summary"


def enough_rows(cfg: Any, work: Work) -> list[np.ndarray]:
    """
    グループに分けられるだけの件を選ぶ関数

    Parameters
    ----------
    cfg: Any
        config (blocks.split_clusters)
    work: Work
        全ての件

    Returns
    ----------
    rows: list[np.ndarray]
        件の位置の並び
    """
    rows = [spread(np.arange(len(work.data.frame)),
                   3 * cfg.blocks.split_clusters.min_count)]

    return rows


def make_groups(cfg: Any, work: Work) -> list[str]:
    """
    特徴の近い件をグループに分け, 数ごとの安定性とグループの要約を残す関数

    Parameters
    ----------
    cfg: Any
        config (blocks.split_clusters, experiment.seed)
    work: Work
        clusters を足す

    Returns
    ----------
    notes: list[str]
        train.log に残す文
    """
    part = cfg.blocks.split_clusters
    work.clusters = split_clusters(
        work.features.values, range(part.min_count, part.max_count + 1),
        seed=cfg.experiment.seed
    )
    count, tried = len(work.clusters.centers), work.clusters.tried
    chosen = next(row for row in tried if row["count"] == count)
    firm = ("分け直しても、ほぼ同じグループになります。" if work.clusters.stable else
            "分け直すとグループが変わるので、はっきりした境目は無いとみてください。")
    how = (f"グループの数は、config で {count} に決めています。{firm}"
           if len(tried) == 1 else
           "分け直してもほぼ同じグループになる数のうち、グループどうしが最も離れている "
           f"{count} つに分けました。" if work.clusters.stable else
           f"分け直したときの一致が最も高い {count} つに分けました。{firm}")
    save_evaluation(
        work.place, COUNTS, tried, "all", kind="curve", x="count",
        better={"stability": "higher", "silhouette": "higher"},
        description="グループの数ごとに、一部の件で分け直したときの一致 (1 は同じ、0 は"
        "偶然と同じ) と、シルエット係数 (1 に近いほどグループどうしが離れている) を比べ"
        f"た表です。{how}"
    )
    save_evaluation(
        work.place, SUMMARY,
        summarize_clusters(work.clusters, numbered(work.table)), "all",
        description="グループごとの件数と割合です。件ごとの情報は、数の列なら平均、ほか"
        "の列なら最も多い値とその割合です。最後の行は全ての件です。"
    )
    notes = [f"グループの数: {count} (分け直したときの一致 "
             f"{chosen['stability']:.2f})。{firm}"]

    return notes
''')

BLOCK_CODES["compare_sets"] = (
    ("compare_sets",), "measure_sets", "set_rows", '''
# 挙げた 2 組を比べた評価の名前と, できなかった評価の名前
SETS = "group_sets"
FAILED = "failed_evaluations"

# 離れているかの判定 (compare_sets の apart) の言い方
VERDICTS = {True: "離れている", False: "離れているとは言えない",
            None: "決められない"}


def set_rows(cfg: Any, work: Work) -> list[np.ndarray]:
    """
    比べる 2 組の件を返す関数

    Parameters
    ----------
    cfg: Any
        config (blocks.compare_sets)
    work: Work
        データと表

    Returns
    ----------
    rows: list[np.ndarray]
        組ごとの, 件の位置 (試すために選ぶときは 10 件ずつ. 表に列が無ければ空)

    Raises
    ----------
    ValueError
        組を比べるときに, 表に列が無い場合
    """
    part = cfg.blocks.compare_sets
    known = [] if work.table is None else list(work.table.columns)
    lost = [name for name in (part.column, part.together)
            if name is not None and name not in known]
    if lost and work.features is None:
        return []
    if lost:
        raise ValueError(f"件ごとの情報の表に「{lost[0]}」の列がありません。")
    rows = [np.flatnonzero(work.table[part.column] == str(name))
            for name in (part.first, part.second)]
    if work.features is None:
        rows = [spread(side, 10) for side in rows]

    return rows


def measure_sets(cfg: Any, work: Work) -> list[str]:
    """
    挙げた 2 組が離れているかを測る関数

    測れないときは, グループ分けの結果を残すために止めず, 理由を評価に残す

    Parameters
    ----------
    cfg: Any
        config (blocks.compare_sets, experiment.seed)
    work: Work
        compared を足す

    Returns
    ----------
    notes: list[str]
        train.log に残す文
    """
    part = cfg.blocks.compare_sets
    try:
        sides = set_rows(cfg, work)

        # 少ない件数で試すときに, 比べる件が残らないことを避けるための省略
        made = None if work.trial or part.together is None else (
            work.table[part.together].replace("", None))
        found = compare_sets(
            work.clusters.points(work.features.values), *sides,
            work.clusters.labels, made, part.near, part.wanted,
            cfg.experiment.seed
        )
    except ValueError as error:
        save_evaluation(
            work.place, FAILED, [{
                "name": "挙げた 2 組の比較", "reason": str(error),
                "next": "config の blocks.compare_sets の列と組の名前を見直して、もう"
                "一度学習を始めてください。取り出した特徴はそのまま使います。"}], "all",
            description="できていない評価と、その理由です。"
        )
        notes = [f"「{part.first}」と「{part.second}」を比べられませんでした: {error}"]
        return notes

    # 組ごとの行と, 両方を合わせた行
    names = [str(part.first), str(part.second)]
    work.compared = {**found, "first": names[0], "second": names[1],
                     "column": part.column}
    rows = []
    for number, name in enumerate(names):
        inside = found["clusters"][number]
        most = max(inside, key=inside.get)
        rows.append({
            "set": name, "rows": found["counts"][number],
            "units": found["units"][number] if made is not None else None,
            "same": found["sides"][number], "chance": None, "high": None,
            "wanted": None,
            "group": f"{most} ({inside[most] / sum(inside.values()):.0%})",
            "verdict": None
        })
    verdict = VERDICTS[found["apart"]]
    rows.append({
        "set": "全体", "rows": sum(found["counts"]), "units": None,
        "same": found["same"], "chance": found["chance"],
        "high": found["chance_high"], "wanted": part.wanted, "group": None,
        "verdict": verdict
    })
    left_out = "" if made is None else (
        f"{part.together} が同じ件どうしは、近くて当然なので比べていません。")
    few = "件数" if made is None else f" {part.together} の種類"
    unsure = "" if found["apart"] is not None else (
        f"近い件の多くは同じ組ですが、組ごとの{few}が少なく、偶然でないと言い切れませ"
        "ん。")
    save_evaluation(
        work.place, SETS, rows, "all",
        description=f"2 組の件だけを並べ、1 件ごとに、近い {found['near']} 件のうち同"
        "じ組の割合を数えた表です。この割合が、組を混ぜたときの上限より高く、"
        f"{part.wanted:.0%} 以上なら、離れているとみなします。{left_out}{unsure}"
    )
    notes = [f"「{names[0]}」と「{names[1]}」: {verdict} (近い {found['near']} 件のう"
             f"ち同じ組は {found['same']:.0%}、組を混ぜると {found['chance']:.0%})。"
             f"{unsure}"]

    return notes
''')

BLOCK_CODES["show_representatives"] = (
    ("make_feature_group",), "show_examples", "", '''
# グループごとの代表の評価の名前
EXAMPLES = "group_examples"


def item_name(data: Data, index: int) -> str:
    """
    件の呼び方を返す関数

    Parameters
    ----------
    data: Data
        読んだデータ
    index: int
        件の位置

    Returns
    ----------
    name: str
        ファイルの場所 (文のデータでは, 文の初めの 80 文字)
    """
    name = (str(data.load_item(index))[:80] if data.kind == "text"
            else str(data.frame[data.roles["path"]].iloc[index]))

    return name


def show_examples(cfg: Any, work: Work) -> list[str]:
    """
    グループの真ん中に近い件を代表として残し, 推論パッケージを作る関数

    Parameters
    ----------
    cfg: Any
        config (blocks.show_representatives, experiment.name)
    work: Work
        データと, グループに分けた結果

    Returns
    ----------
    notes: list[str]
        train.log に残す文
    """
    clusters, table = work.clusters, numbered(work.table)
    rows = []
    for group in range(len(clusters.centers)):
        inside = np.flatnonzero(clusters.labels == group)
        order = inside[np.argsort(clusters.distance[inside], kind="stable")]
        for rank, index in enumerate(
            order[:cfg.blocks.show_representatives.count]
        ):
            told = {} if table is None else {
                f"{name} (入力)" if name in ("group", "rank", "item", "distance")
                else name: value for name, value in table.iloc[index].items()}
            rows.append({
                "group": group, "rank": rank + 1,
                "item": item_name(work.data, int(index)), **told,
                "distance": float(clusters.distance[index])
            })
    save_evaluation(
        work.place, EXAMPLES, pd.DataFrame(rows), "all",
        description="グループごとの、真ん中に近い順の代表です。代表を見るか聴いて、"
        "グループの特徴を言葉にしてください。"
    )

    # 代表の中身を見て, 新しい件も割り当てるための推論パッケージ
    info = make_feature_group(
        work.place / "inference", work.features, clusters, work.data, table,
        work.compared, cfg.experiment.name
    )
    notes = ["推論パッケージ: inference/", *info["notes"]]

    return notes
''')

# 学習のスクリプトの最後 (つなぐ順と, 始めから終わりまで)
BLOCK_MAIN = '''

# つないだ部品 (動かす順) と, 試すときに必ず入れる件を選ぶ関数
BLOCKS = ($blocks,)
PICKS = ($picks)


def main() -> None:
    """
    少ない件数で最後まで試してから, 全ての件で部品を順に動かす関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    cfg, diff = load_project_config(str(PROJECT_DIR))
    place = Path(cfg.data.dataset).expanduser()
    if not place.exists():
        print(f"データ {place} がありません。移したなら、config の data.dataset を今"
              "の場所に書き直してください。")
        sys.exit(1)
    experiment = start_experiment(cfg, diff, str(PROJECT_DIR))
    write_task(experiment, TASK)
    run_dir = Path(experiment.run_dir)
    shutil.copy(PROJECT_DIR / "problem.yaml", run_dir / "problem.yaml")
    log = experiment.logger.info
    with track_run(experiment) as tell:
        log(f"問題: {PROBLEM_NAME}. データ: {place}")
        data = load_data(place, loader=LOADER, **OPTIONS)
        count = len(data.frame)
        work = Work(
            data, item_table(cfg, data), run_dir,
            PROJECT_DIR / cfg.data.features, str(experiment.device), False,
            tell, 0, count
        )

        # 長い計算の前に, 最後まで動くことの確認
        with tempfile.TemporaryDirectory() as folder:
            small = trial_work(cfg, work, Path(folder))
            if small is not None:
                work.done = len(small.data.frame)
                small.total = work.total = count + work.done
                log(f"先に {work.done} 件で、最後まで動くかを試します")
                run_blocks(cfg, small)
                log(f"最後まで動いたので、{count:,} 件の全てに進みます")
        for note in run_blocks(cfg, work):
            log(note)
    print(f"保存先: {run_dir}")


if __name__ == "__main__":
    main()
'''

# config の基準
BLOCK_CONFIG = Template('''\
# ML-Found が使う設定 (ML-Quest が問題から書き出したテンプレート)
$requires
experiment:
  name: $experiment
  seed: 0

# プロジェクト固有の設定
data:
  # 読むデータ. コピーせず, 元の場所のまま読む
  dataset: $dataset
  # dataset の中の, 件ごとの情報の表と, ファイルの場所が入った列 (表が無ければ null)
  table: $table
  file_column: $file_column
  # 取り出した特徴を保存するファイル. 次に動かすときも使う
  features: outputs/features.npz
  # 全ての件の前に, 最後まで動くかを試す件数
  trial: $trial

# つないだ部品の設定 (動かす順)
blocks:
$blocks''')

# config の部品の設定に付ける説明
SETTING_NOTES = {
    "layer": "特徴を取り出す層 (null なら, 音声は真ん中の層, 画像と文は最後の層)",
    "seconds": "音声の真ん中から読む秒 (null なら全て)",
    "min_count": "グループの数の範囲 (同じ数にすると, その数に分ける)",
    "column": "比べる 2 組の, 表の列と値",
    "together": "一緒に作られた件の列 (同じ値の件どうしは比べない)",
    "near": "1 件ごとに見る近い件の数と, 離れているとみなす割合",
    "count": "グループごとに見せる代表の件数",
}


def block_script(problem: dict, stages: dict, literal: Callable) -> str:
    """
    つないだ部品から, 学習のスクリプトを作る関数

    Parameters
    ----------
    problem: dict
        問題の設定
    stages: dict
        受け渡し (blocks を持つもの)
    literal: Callable
        値を Python の式にする関数 (skeleton.literal)

    Returns
    ----------
    script: str
        train.py の中身
    """
    codes = [BLOCK_CODES[block["name"]] for block in stages["blocks"][1:]]
    names = sorted({"Clusters", "ItemFeatures",
                    *(name for code in codes for name in code[0])})
    options = reading_options(problem)
    head = Template(BLOCK_HEAD).substitute(
        chain="\n".join(f"{number}. {block['title']}" for number, block
                        in enumerate(stages["blocks"], 1)),
        names=folded(names, 4), name=literal(str(problem.get("name", ""))),
        what=literal(get_value(block_problem(problem), f"{PART}.what")),
        loader=literal(get_value(problem, "data.loader")),
        options=literal(options if isinstance(options, dict) else {}),
        separators=literal(TABLE_SEPARATORS),
        encodings=literal(list(ENCODINGS)),
    )
    picks = [code[2] for code in codes if code[2]]
    tail = Template(BLOCK_MAIN).substitute(
        blocks=", ".join(code[1] for code in codes),
        picks="".join(f"{name}, " for name in picks).strip()
    )
    script = head + BLOCK_COMMON + "".join(
        f"\n{code[3]}" if code[3].startswith("\n#") else code[3]
        for code in codes) + tail

    return script


def folded(names: list[str], indent: int) -> str:
    """
    名前の並びを, 1 行に収まるように折り返す関数

    Parameters
    ----------
    names: list[str]
        名前
    indent: int
        2 行目からの字下げ

    Returns
    ----------
    text: str
        「, 」でつないだ文字
    """
    lines = [""]
    for name in names:
        if indent + len(lines[-1]) + len(name) + 1 > 79:
            lines.append("")
        lines[-1] += f"{name}, "
    text = ("\n" + " " * indent).join(line.rstrip() for line in lines)
    text = text.rstrip(",")

    return text


def block_config(
    problem: dict, stages: dict, experiment: str, requires: str
) -> str:
    """
    つないだ部品の config の基準を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定
    stages: dict
        受け渡し (blocks を持つもの)
    experiment: str
        実験の名前
    requires: str
        一番上の requires の行 (skeleton.requires_text)

    Returns
    ----------
    text: str
        configs/default/train.yaml の中身
    """
    lines = []
    for block in stages["blocks"][1:]:
        settings = dict(block["settings"])
        if block["name"] == "public_features":
            settings["batch_size"] = BATCH_SIZE
        lines += [f"  # {block['title']}", f"  {block['name']}:"]
        for key, value in settings.items():
            # data に書く表の場所と, 数え直す件数は除外
            if key in ("table", "file_column", "counts"):
                continue
            if key in SETTING_NOTES:
                lines.append(f"    # {SETTING_NOTES[key]}")
            lines.append(f"    {key}: {yaml_value(value)}")
    sets = next((block["settings"] for block in stages["blocks"]
                 if block["name"] == "compare_sets"), None)
    table, file_column = item_table(problem, sets)
    text = BLOCK_CONFIG.substitute(
        requires=requires, experiment=yaml_value(experiment),
        dataset=yaml_value(get_value(problem, "data.source")),
        table=yaml_value(table), file_column=yaml_value(file_column),
        trial=TRIAL,
        blocks="\n".join(lines) + "\n"
    )

    return text


def yaml_value(value: Any) -> str:
    """
    値を, YAML の 1 行に書ける文字にする関数

    Parameters
    ----------
    value: Any
        文字列, 数, 真偽値か None

    Returns
    ----------
    text: str
        文字 (${ で始まる部分は, ほかの設定を指す書き方とみなされないようにする)
    """
    text = json.dumps(value, ensure_ascii=False).replace("${", "\\\\${")

    return text


def block_name(problem: dict) -> str:
    """
    つないだ部品の問題の, 実験の名前の元を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    raw: str
        データの種類とすること (audio_group など)
    """
    raw = f"{content_kind_of(problem)}_group"

    return raw


def block_readme(problem: dict, stages: dict) -> str:
    """
    つないだ部品のプロジェクトの README を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定
    stages: dict
        受け渡し (blocks を持つもの)

    Returns
    ----------
    text: str
        Markdown の文書
    """
    assumed = assumed_blocks(problem)
    lines = [f"# {problem.get('name', '')}", "",
             "ML-Quest で問題 (`problem.yaml`) から書き出した, ML-Found の学習のプロ"
             "ジェクト.", "", "## 帰着した形", ""]
    lines += [f"- {sentence}" for sentence in block_sentences(problem)]
    lines += ["", "## つないだ部品", "",
              "`train.py` が次の順に動かす. 設定は `configs/default/train.yaml` の "
              "`blocks` にある.", ""]
    keys = []
    for number, block in enumerate(stages["blocks"], 1):
        keys.append(f"{BLOCKS_KEY}.{block['name']}")
        lines.append(f"{number}. {block['title']}")
        lines += [f"    - {entry['text']}" for entry in assumed
                  if entry["key"] == keys[-1]]
    left = [f"- {entry['text']}" for entry in assumed
            if entry["key"] not in keys]
    lines += ["", *left] if left else []
    lines += ["", "## 次にすること", ""]
    lines += [f"{number}. {step['text']}"
              for number, step in enumerate(BLOCK_STEPS, 1)]
    lines += ["", "データはコピーせず, 元の場所のまま読む. ほかの PC で動かすときは"
              ", データを移して, config の `data.dataset` をその場所に書き直す.",
              ""]
    text = "\n".join(lines)

    return text
