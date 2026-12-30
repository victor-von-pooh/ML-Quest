# 役割「式で組み立てる」の, 書き出すプロジェクトの中身 (config, 学習のスクリプ
# ト, README, モデルの定義). 式は config の compose に書き, 学ばせ方は ML-Found
# が式から決める
import ast
from functools import partial
import json
import math
from pathlib import Path
import re
from string import Template
import textwrap
from typing import Any, Callable, Optional

import yaml

from ml_quest.compose import (
    FOUND_RATE, balanced_names, can_stop_early, compose_config, has_learner,
    has_own_rate, is_held
)
from ml_quest.compose_batch import FEW, Limit, batch_limit
from ml_quest.compose_check import used_names
from ml_quest.compose_clouds import cloud_names, mark_clouds
from ml_quest.compose_file_axes import written_order
from ml_quest.compose_follow import follow_path
from ml_quest.compose_grids import fitted_problem, grids_text
from ml_quest.compose_imitated import (
    LAST_CHANGE, LAST_HINT, LAST_LINES, keeps_last
)
from ml_quest.compose_language import (
    asked_name, learned_names, ready_names, writing_names
)
from ml_quest.compose_language_skeleton import (
    AFTER_LINES, BEFORE_LINES, FIXED_LINES, GATHERED, GIVEN_LINES,
    LANGUAGE_BATCH, LANGUAGE_EPOCHS, LANGUAGE_LIBRARY, LANGUAGE_UPDATES,
    LORA_LIBRARY, NUMBER_LINES, READY_PART, TRAINER_LINES, WHOLE_LINES,
    fixed_names, language_changes, language_config, language_rate,
    language_results, language_split, merge_lines, number_part, ready_spec,
    rename_ready, text_values, writer_line, writer_part
)
from ml_quest.compose_laws import LAW_STEP, law_changes, law_results
from ml_quest.compose_letters import tokens_text
from ml_quest.compose_lines import FIELDS, Reading, form_of
from ml_quest.compose_making import makes_new
from ml_quest.compose_names import (
    CONTENT_NAMES, OWNER, TARGET_NAME, is_one_network, kinds_text, mark_groups,
    size_text
)
from ml_quest.compose_photos import (
    KEPT_ITEMS, LIGHT_LINE, POINTS, QUICK, ROOM_LINE, ROOM_PART, amount_limit,
    amount_room, photos_text, point_counts
)
from ml_quest.compose_public import (
    IMAGE, PARTS, SOUND, TEXT, fitting_text, image_side, kept_text, own_sides,
    public_names
)
from ml_quest.compose_public_skeleton import (
    FED_NOTE, LAYER_PART, OWN_STEPS, PARTNER_STEPS, PUBLIC_NOTE, SOUND_PART,
    TERMS_LINES, TERMS_PART, TUNED_BATCH, TUNED_EPOCHS, TUNED_LINES,
    TUNED_UPDATES, fed_lines, fed_part, feeding_first, public_changes,
    public_results, tunes_public
)
from ml_quest.compose_rates import (
    MODEL_RATE, RATE_CHANGE, RATE_NOTE, RATE_PART, RATE_STEP, learns_numbers,
    numbers_guide, rate_lines
)
from ml_quest.compose_role import (
    COMPOSE_KEYS, RESIZE_HINT, beside_columns, beside_name, bundled_uses,
    data_columns, data_traits, file_columns, is_single_graph,
    is_target_array, letter_materials, movable_shapes, paired_names,
    place_column, read_composed, read_shapes, takes_all_rows, unbundled_lines,
    used_data, used_rows, written_split
)
from ml_quest.compose_row_names import (
    listed_text, names_argument, names_part, row_tables
)
from ml_quest.compose_rows import (
    offset_columns, row_places, run_column, source_names
)
from ml_quest.compose_rows_skeleton import (
    COMPLEX_LINE, NEAR_ALL, NEAR_FIRST, NEAR_HELD_SPLITS, NEAR_SPLITS,
    NEAR_VALUES
)
from ml_quest.compose_search import (
    is_searched, search_config, searched_kind
)
from ml_quest.compose_shapes import Shapes, formula_texts
from ml_quest.compose_sounds import (
    PARTNER_RATES_PART, RATES_PART, sound_text
)
from ml_quest.compose_spread_names import SPREAD
from ml_quest.compose_starts import (
    USUAL_STARTS, is_settled, more_starts, starts_count, starts_example,
    starts_fault
)
from ml_quest.compose_talks import asked_talk, has_fronts, has_talks
from ml_quest.folder_pairs import (
    materials_text, mixed_files, paired_files
)
from ml_quest.formula_book import Book, PROGRESS
from ml_quest.formula_syntax import (
    formula_names, parse_formula, relation_of
)
from ml_quest.graph_parts import part_settings
from ml_quest.handoff import describe
from ml_quest.item_fit import fitted_items, item_fit, items_text
from ml_quest.mixed_pairs import partners_text
from ml_quest.names import TASK_NAMES
from ml_quest.problem import active_value, content_kind_of
from ml_quest.questions import BY_ID, PART

# 学習に要るライブラリの, ML-Found の登録簿の機能の名前
DATA_LIBRARY = "eda"
MODEL_LIBRARY = "modelcontrol"
LATENT_LIBRARY = "diffusers"
INFERENCE_LIBRARY = "inference"

# 端がつながるモデルと, 近くのマスだけを見るモデルの, 形の軸の数から決める種類
# (ほかは grid)
PERIODIC_KINDS = {2: "wave", 3: "image"}

# データの分析の段階がデータセットを書き出す場所 (プロジェクトのディレクトリ
# から)
COMPOSE_DATASET = "outputs/dataset"

# 更新の回数の目安 (求める値だけの課題と, モデルのある課題と, その中で乱数から
# 新しいものを作る課題) と, データが無いときの 1 エポックの更新の回数. データが
# あるときは, 件数から同じくらいの回数になるエポック数にする. 求める値だけの課題
# は 1 回の更新が軽いので, 守る条件があっても届くように長くする. 乱数から作る課題
# は, 3,000 回では形になる前に終わる
SEARCH_UPDATES = 6000
UPDATES = 3000
MAKING_UPDATES = 10000
STEPS = 20

# データを 1 回に渡す件数 (1 枚に何十もの頂点があるグラフは少なく), 無作為に分け
# るときの学習用の割合, 元の分け方に検証用が無いときに学習用から分ける割合, エポ
# ック数の下と上 (件数が多くても何度かは見せ, 少なくても終わらなくならないように)
BATCH_SIZE = 64
GRAPH_BATCH_SIZE = 16
TRAIN_RATIO = 0.7
HELD_RATIO = 0.15
EPOCH_LIMITS = (20, 1000)

# 値を求める課題の README に書く, 比べる相手 (ML-Found が選ぶものに合わせる)
TRIAL_RIVAL = "無作為に何度も試した中で最も良い解"
START_RIVAL = "学習する前の状態"
LAW_RIVAL = "いつも平均を答える式"

# 計算だけの課題で, 学習を始めると何をするかの画面の文
CALCULATED_STEP = "学ぶものが無いので、書いた計算を 1 回だけ行って終わります。"

# 公開のモデルの計算がメモリを多く使うので, 1 回に渡す件数を少なくしたわけの, 画面
# の文と config の注釈. change は, それでも足りないときに変える所
BATCH_STEP = Template(
    "公開のモデル $model の計算はメモリを多く使うので、1 回に渡す件数は、1 件の大"
    "きさに合わせて $count 件にしてあります。それでもメモリが足りなければ、"
    "$change。"
)
BATCH_LINES = Template(
    "  # 公開のモデル $model の計算はメモリを多く使うので, 1 回に渡す件数を, 1 件"
    "の大き\n  # さに合わせて少なくしてある\n"
)
FEWER_CHANGE = "学習を起動する画面の「調整する」でバッチサイズを減らしてください"

# 学習するモデルが丸ごと計算する 1 件が大きいので, 1 回に渡す件数を少なくしたわけの,
# 画面の文と config の注釈
WHOLE_STEP = Template(
    "モデル $model が丸ごと計算する 1 件が大きいので、1 回に渡す件数は、$count 件"
    "にしてあります。それでもメモリが足りなければ、$change。"
)
WHOLE_BATCH = Template(
    "  # モデル $model が丸ごと計算する 1 件が大きいので, 1 回に渡す件数を少なく"
    "してある\n"
)
SMALLER_CHANGE = Template("$waysと、メモリを減らせます")

# 1 回の件数がとても少ないときの, 件どうしを比べる式への注意 (config のコメントと
# README の文)
FEW_NOTE = ("ほかの件と比べる式 (対照学習など) では, 1 件だと何も学べず, 少ないほど"
            "学びにくい")
FEW_LINES = Template(f"  # {FEW_NOTE}.\n  # $waysと, 件数を増やせる\n")

# 乱数から新しいものを作る課題で, 学習が長いわけと, 短くするときに変える所の, 画面
# の文と config の注釈. most は, 件数が少ないときのエポック数の上限の話
MAKING_STEP = Template(
    "乱数から新しいものを作る課題は、学習が短いと、形になる前に終わることがあり"
    "ます。更新の回数が約 1 万回になるように、エポック数を多めに決めてあります"
    "$most。早く結果を見たいときは、学習を起動する画面の「調整する」でエポック数"
    "を減らしてください。"
)
MAKING_LINES = (
    "  # 乱数から新しいものを作る課題は, 学習が短いと, 形になる前に終わることが"
    "ある.\n  # 更新の回数が約 1 万回になるように決めてある. 早く結果を見たいな"
    "ら減らす\n"
)
MOST_LINE = f"  # (データが少なければ {EPOCH_LIMITS[1]:,} エポックまで)\n"
MOST_EPOCHS = f" (データが少なければ {EPOCH_LIMITS[1]:,} エポックまで)"
# 学習を起動する画面が, エポック数の欄の下に出す説明 (画面は, 値の書き場所と同じ
# 名前で hints を読む). 行の終わりの \ は, 空白を入れずに次の行へ続ける印
MAKING_HINTS = Template(r'''
# 学習を起動する画面で, 値の欄の下に出す説明. 学習には使わない
hints:
  trainer:
    epochs: "乱数から新しいものを作る課題は、学習が短いと、形になる前に終わるこ\
      とがあります。初めの値は、更新の回数が約 1 万回になるようにしてあり\
      ます$most。早く結果を見たいときは減らしてください。$last"
''')
LAST_HINTS = Template(r'''
# 学習を起動する画面で, 値の欄の下に出す説明. 学習には使わない
hints:
  trainer:
    epochs: "$last"
''')

# README の手順の頭に書く, 後ろの段階の名前と, 使うライブラリ
STEP_STAGES = {
    "data": ("データの分析", "ML-EDA"),
    "model": ("モデルの作成・選定", "ML-ModelControl"),
    "train": ("学習・評価", "ML-Found"),
    "infer": ("推論", "ML-Inference"),
}

# 学習のスクリプトの頭と, main までの関数
HEAD = Template('''"""
問題の設定 (problem.yaml) から ML-Quest が書き出した学習のスクリプト

問題に書いた式は config の compose にあり, ML-Found がその式のとおりに$does.
${changed}を変えるときは, このファイルでなく config を直す
"""
from pathlib import Path
import shutil
import sys$typing

${numpy}from omegaconf import OmegaConf$torch

${modules}from ml_found import (
    $found
)
from ml_found.compose import $composed$talks

# このプロジェクトのディレクトリ (ML-Found のプロジェクト)
PROJECT_DIR = Path(__file__).resolve().parent

# 問題の名前と, 作るもの
PROBLEM_NAME = $name
PREDICT = $predict
$told

def stop(message: str, lines: list[str]) -> None:
    """
    直す所を表示して, 学習を始める前に終える関数

    Parameters
    ----------
    message: str
        何が起きたか
    lines: list[str]
        直す所 (1 つずつ)

    Returns
    ----------
    None
    """
    print(message)
    print("\\n".join(f"- {line}" for line in lines))
    sys.exit(1)
''')

# データセットを読む関数
DATA_PART = Template('''

def read_data(cfg: Any) -> tuple[dict, dict]:
    """
    ML-EDA のデータセットから, 式で使うデータを取り出す関数

    Parameters
    ----------
    cfg: Any
        config (data.dataset と, 式の名前からデータの中の名前への data.names)

    Returns
    ----------
    tensors: dict
        $tensors
    info: dict
        データセットの説明 (dataset.yaml の中身)
    """
    place = PROJECT_DIR / cfg.data.dataset
    if not (place / "dataset.yaml").is_file():
        stop(f"{place} にデータセットがありません。", [
            "README の「次にすること」の 1 で、データの分析から書き出してくだ"
            "さい。"
        ])
    dataset: Dataset = load_dataset(place)
$collect
    return tensors, dataset.info


$values''')

# 分割がそろっているかを確認する行 (モデルのある課題)
SPLIT_CHECK = '''\
    if not {"train", "valid"} <= set(dataset.frames):
        stop("データセットに、学習用と検証用の分割がそろっていません。", [
            "データの分析で、検証用の割合を 0 より大きくするか、分け方の列に "
            "valid と書いた行を入れて、書き出してください。"
        ])
'''

# 検証用の無い分け方が書いてあるデータで, 分割を確認する行
HELD_CHECK = '''\
    if len(dataset.frames.get("train", ())) < 2:
        stop("データセットに、学習用の分割が 2 件以上ありません。", [
            "データの分析で、学習用の件数を増やして書き出してください。"
        ])
'''

# 分割ごとに取り出す行
SPLIT_ROWS = Template('''\
    names = dict(cfg.data.names)
    tensors = {split: split_values(dataset, split, names$texts)
               for split in ("train", "valid", "test")
               if split in dataset.frames}
''')

# 学習用の一部を検証用にする行 (グラフのデータでも使う)
HELD_ROWS = Template('''\
    # 元の分け方には検証用が無い. テスト用は最後の確認に残し, 学習用から分ける
    if "valid" not in tensors:
        count = $count
        held = max(1, round(count * $ratio))
        order = torch.randperm(
            count, generator=torch.Generator().manual_seed(0)
        )
        whole = tensors["train"]
        tensors["valid"], tensors["train"] = (
            {name: $picked for name, value in whole.items()}
            for rows in (order[:held], order[held:])
        )
        print(f"検証用の分割が無いので, 学習用の {count:,} 件のうち {held:,} 件"
              "を検証用に使います.")
''')

# 会話の列の, 同じ側に入れる会話で同じになる文字
TALK_STARTS = Template('''\
[
            conversations.conversation_start(value) or str(value)
            for value in whole[$name]
        ]''')

# 文の列のあるデータで, 学習用の問いの一部を検証用にする行
HELD_TEXTS = Template('''\
    # 元の分け方には検証用が無い. テスト用は最後の確認に残し, 学習用から分ける.
    # $same, 同じ側に入れる
    if "valid" not in tensors:
        whole = tensors["train"]
        asked = $asked
        kinds = list(dict.fromkeys(asked))
        if len(kinds) < 2:
            stop("学習用の${kind}が 1 種類だけで、検証用に分けられません。", [
                "データの分析で、学習用の件数を増やして書き出してください。"
            ])
        order = torch.randperm(
            len(kinds), generator=torch.Generator().manual_seed(0)
        ).tolist()
        held = {kinds[spot]
                for spot in order[:max(1, round(len(kinds) * $ratio))]}
        rest = {split: tensors[split] for split in tensors if split != "train"}
        for split in ("train", "valid"):
            rows = [row for row, text in enumerate(asked)
                    if (text in held) == (split == "valid")]
            tensors[split] = {
                name: value[rows] if isinstance(value, torch.Tensor)
                else [value[row] for row in rows]
                for name, value in whole.items()
            }
        print(f"検証用の分割が無いので, 学習用の {len(asked):,} 件のうち "
              f"{len(rows):,} 件を検証用に使います.")

        # 学習の後に文を書かせるのは, 最後の分割
        tensors = {split: tensors[split] for split in ("train", "valid")}
        tensors.update(rest)
''')

# 全ての行を取り出す行 (求める値だけの課題)
ALL_ROWS = '''\
    names = dict(cfg.data.names)
    # 全ての行が 1 つの答えを決めるので, 分割があっても合わせて使う
    splits = [split_values(dataset, split, names) for split in dataset.frames]
    tensors = {name: torch.cat([values[name] for values in splits])
               for name in names}
'''

# グラフのデータで, 分割がそろっているかを確認する行と, 検証用の無い分け方が書い
# てあるときに確認する行, 分割ごとに取り出す行, 全てのグラフを取り出す行
GRAPH_CHECK = '''\
    if dataset.info.get("unit") != "graph" or not (
        {"train", "valid"} <= set(dataset.info["splits"])
    ):
        stop("データセットに、学習用と検証用のグラフがそろっていません。", [
            "データの分析で、グラフの 1 枚を 1 件にし、検証用の割合を 0 より大"
            "きくするか、分け方の列に valid と書いたグラフを入れて、書き出して"
            "ください。"
        ])
'''
GRAPH_HELD_CHECK = '''\
    if dataset.info.get("unit") != "graph" or (
        dataset.info["splits"].get("train", {}).get("graphs", 0) < 2
    ):
        stop("データセットに、学習用のグラフが 2 枚以上ありません。", [
            "データの分析で、グラフの 1 枚を 1 件にし、学習用のグラフを増やして"
            "書き出してください。"
        ])
'''
GRAPH_ROWS = '''\
    names = dict(cfg.data.names)
    tensors = {split: split_values(dataset, split, names)
               for split in ("train", "valid", "test")
               if split in dataset.info["splits"]}
'''
ALL_GRAPHS = '''\
    # 全てのグラフが 1 つの答えを決めるので, 1 つにつなげて使う
    if dataset.info.get("unit") != "graph" or (
        list(dataset.info["splits"]) != ["train"]
    ):
        stop("データセットのグラフが、いくつかの分割に分かれています。", [
            "全てのグラフを使って 1 つの答えを決めます。データの分析で、分け方"
            "を「全て学習用」にして書き出してください。"
        ])
    names = dict(cfg.data.names)
    tensors = {name: values[:] for name, values
               in split_values(dataset, "train", names).items()}
'''

# 1 枚だけのグラフを取り出す行
ONE_GRAPH = '''\
    # 頂点と辺はつながっていて分けられないので, 毎回全て使う
    if dataset.info.get("unit") != "whole":
        stop("データセットが、1 枚のグラフを分けずに書き出したものではありません。", [
            "データの分析で、1 件にするものを「分けない」にして書き出してくださ"
            "い。"
        ])
    tensors = graph_values(dataset, dict(cfg.data.names))
'''

# 学習用, 検証用, テスト用の頂点か辺の印を足す行
ONE_MARKS = '''\
    for row in cfg.data.parts:
        tensors.update(part_marks(dataset, row))
'''

# 1 枚だけのグラフの, 頂点と辺の値を取り出す関数
ONE_VALUES = '''\
def graph_values(dataset: Any, names: dict) -> dict:
    """
    1 枚のグラフの, 式で使う頂点と辺の値を取り出す関数

    Parameters
    ----------
    dataset: Any
        ML-EDA のグラフのデータセット
    names: dict
        式の名前から, 書き出した値の名前

    Returns
    ----------
    values: dict
        式の名前から値. 辺の両端などの番号は整数の並び, ほかは (件数, 1) の小数
    """
    parts = dataset.whole()

    # 頂点がどのグラフのものかの番号. 1 枚なので, 全て 0
    parts["graph"] = torch.zeros_like(parts["node"])
    missing = [part for part in names.values() if part not in parts]
    if missing:
        stop("データセットに、式で使う値がありません。", [
            f"データの分析で、書き出す列に {part} を足してください。"
            for part in dict.fromkeys(missing)
        ])
    numbers = {"node", "graph", *(
        item["name"] for item in dataset.info["arrays"]
        if item["dtype"] == "int64"
    )}
    values = {name: parts[part] if part in numbers
              else parts[part].float()[:, None]
              for name, part in names.items()}

    return values
'''

# 答えのある頂点か辺を分けて, 印を作る関数
MARKS_PART = '''

def part_marks(dataset: Any, row: Any) -> dict:
    """
    学習用, 検証用, テスト用の頂点か辺に, 1 の付いた印を作る関数

    どの答えを学習に使い, どの答えで確かめるかは, 式がこの印を掛けて決める

    Parameters
    ----------
    dataset: Any
        ML-EDA のグラフのデータセット
    row: Any
        config の data.parts の 1 行. marks (分割の名前から, 式で使う印の名前)
        と, 分け方の列があれば column と words (分割の名前から列の値), 無ければ
        known (値があるかの配列), valid と test (割合), seed (乱数の種)

    Returns
    ----------
    marks: dict
        印の名前から, (件数, 1) の 1 と 0
    """
    values = dataset.whole()
    if "column" in row:
        # 文字の列は, ML-EDA が番号に直してある
        kinds = next(item["kinds"] for item in dataset.info["arrays"]
                     if item["name"] == row.column)
        places = {
            part: torch.isin(values[row.column], torch.tensor(
                [index for index, word in enumerate(kinds) if word in words]
            )).nonzero().flatten() for part, words in row.words.items()
        }
    else:
        # 値のあるものを, 決まった乱数の種で並べ替えて分ける
        known = values[row.known].nonzero().flatten()
        order = known[torch.randperm(
            len(known), generator=torch.Generator().manual_seed(row.seed)
        )]
        valid, test = (max(1, round(len(known) * ratio))
                       for ratio in (row.valid, row.test))
        places = {"valid": order[:valid], "test": order[valid:valid + test],
                  "train": order[valid + test:]}
    marks = {}
    for part, name in row.marks.items():
        size = len(values[row.get("column") or row.known])
        marks[name] = torch.zeros(size, 1)
        marks[name][places[part]] = 1.0
        print(f"{name}: {len(places[part]):,} 個")

    return marks
'''

# 頂点と辺の値を取り出す関数
GRAPH_VALUES = '''\
class Rows:
    def __init__(self, values: Any):
        # グラフの番号で選べる, 頂点か辺かグラフごとの値を保存
        self.values = values

    def __len__(self) -> int:
        """
        グラフの枚数を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        count: int
            枚数
        """
        return len(self.values)

    def __getitem__(self, index: Any) -> torch.Tensor:
        """
        選んだグラフの値を, 式で使う形にして返す関数

        Parameters
        ----------
        index: Any
            グラフの番号の並びか範囲

        Returns
        ----------
        rows: torch.Tensor
            選んだグラフの値をつなげた, (件数, 1) の小数
        """
        rows = self.values[index].float()[:, None]

        return rows


def split_values(dataset: Any, split: str, names: dict) -> dict:
    """
    分割 1 つの, 頂点と辺とグラフの値を取り出す関数

    1 枚ごとに大きさが違うので, 値は, グラフの番号で選ぶと, 選んだ分だけをつな
    げて返す入れ物にする

    Parameters
    ----------
    dataset: Any
        ML-EDA のグラフのデータセット
    split: str
        分割の名前
    names: dict
        式の名前から, 書き出した値の名前

    Returns
    ----------
    values: dict
        式の名前から, グラフの番号で選べる値. 辺の両端などの番号は整数の並び,
        ほかは (件数, 1)
    """
    parts = dataset.joined(split)
    missing = [part for part in names.values() if part not in parts]
    if missing:
        stop("データセットに、式で使う値がありません。", [
            f"データの分析で、書き出す列に {part} を足してください。"
            for part in dict.fromkeys(missing)
        ])
    numbers = {"node", "graph", *(
        item["name"] for item in dataset.info["arrays"]
        if item["dtype"] == "int64"
    )}
    values = {name: parts[part] if part in numbers else Rows(parts[part])
              for name, part in names.items()}

    return values
'''

# 選んだグラフだけを持つ入れ物 (学習用の一部を検証用にするとき)
PICKED_GRAPHS = '''\
class Picked:
    def __init__(self, values: Any, rows: torch.Tensor):
        # グラフの番号で選べる値と, 持つグラフの番号を保存
        self.values, self.rows = values, rows

    def __len__(self) -> int:
        """
        グラフの枚数を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        count: int
            枚数
        """
        return len(self.rows)

    def __getitem__(self, index: Any) -> torch.Tensor:
        """
        持っているグラフから選んだものの値を返す関数

        Parameters
        ----------
        index: Any
            持っているグラフの中での, 番号の並びか範囲

        Returns
        ----------
        rows: torch.Tensor
            選んだグラフの値をつなげたもの
        """
        return self.values[self.rows[index]]


'''

# 表の列を取り出す関数
COLUMN_VALUES = '''\
def split_values(dataset: Dataset, split: str, names: dict) -> dict:
    """
    分割 1 つの, 式で使う列を取り出す関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット
    split: str
        分割の名前
    names: dict
        式の名前から, 列の名前

    Returns
    ----------
    values: dict
        式の名前から, (件数, 列の数) の値
    """
    frame, values, faults = dataset.frames[split], {}, []
    for name, written in names.items():
        # 列は 1 つか, 前後の何行かの値を並べた列
        columns = [written] if isinstance(written, str) else list(written)
        for column in columns:
            if column not in frame:
                faults.append(f"列 {column} が、データセットにありません。")
            elif frame[column].dtype.kind not in "biuf":
                faults.append(
                    f"列 {column} は数の列ではありません。データの分析で数に直"
                    "してください。"
                )
            elif frame[column].isna().any():
                faults.append(
                    f"列 {column} に、欠けた値があります。データの分析で「欠損"
                    "の補完」か「欠損のある行の削除」の手順を足してください。"
                )
        if not faults:
            values[name] = torch.tensor(
                frame[columns].to_numpy(dtype="float32", copy=True)
            )
    if faults:
        stop(f"データセット ({split}) に、式で使えない列があります。", faults)

    return values
'''

# 番号の並びにして書き出した文の列も, 一緒に取り出すように替える所
LETTER_LINES = (
    ('        式の名前から, 列の名前\n',
     '        式の名前から, 列の名前 (文の列は, 番号の並びにした材料の名前)\n'),
    ('        式の名前から, (件数, 列の数) の値\n',
     '        式の名前から, (件数, 列の数) の値 (文の列は, 件ごとに番号とマスク)\n'),
    ('    for name, written in names.items():\n',
     '    parts = dataset.materials(split)\n'
     '    parts.pop("x")\n'
     '    for name, written in names.items():\n'
     '        if str(written) in parts:\n'
     '            values[name] = open_values(parts[str(written)])\n'
     '            continue\n')
)

# 配列をファイルに置いたまま開く関数
OPEN_VALUES = '''\


def open_values(values: np.ndarray) -> torch.Tensor:
    """
    配列を, 全てメモリに読み込まずに tensor にする関数

    画像の枚数が多いとメモリに入らないので, ファイルに置いたまま, 使う件だけを
    読む

    Parameters
    ----------
    values: np.ndarray
        ML-EDA のデータセットの配列

    Returns
    ----------
    opened: torch.Tensor
        同じ値 (書き替えても, ファイルの中身は変わらない)
    """
    if isinstance(values, np.memmap):
        values = np.load(values.filename, mmap_mode="c", allow_pickle=False)
    opened = torch.from_numpy(values)

    return opened
'''

# 1 件ごとの中身と正解を取り出す関数
CONTENT_VALUES = '''\
def split_values(dataset: Dataset, split: str, names: dict) -> dict:
    """
    分割 1 つの, 1 件ごとの中身と正解を取り出す関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット
    split: str
        分割の名前
    names: dict
        式の名前から, x (1 件の中身) か y (正解)

    Returns
    ----------
    values: dict
        式の名前から, (件数, 1 件の形) の値
    """
    inputs, target = dataset.arrays(split)
    parts = {"x": inputs} if target is None else {"x": inputs, "y": target}
    missing = [name for name, part in names.items() if part not in parts]
    if missing:
        stop("データセットに、正解がありません。", [
            f"式で {name} を使うなら、データの分析で正解も入れて書き出してく"
            "ださい。" for name in missing
        ])
    values = {name: open_values(parts[part]) for name, part in names.items()}

    return values
'''

# 材料が 2 つ以上あるデータの, 1 件ごとの中身を取り出す関数
MATERIAL_VALUES = '''\
def split_values(dataset: Dataset, split: str, names: dict) -> dict:
    """
    分割 1 つの, 1 件ごとの中身と, 組にした配列を取り出す関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット
    split: str
        分割の名前
    names: dict
        式の名前から, 材料の名前 (1 件の中身は x)

    Returns
    ----------
    values: dict
        式の名前から, (件数, 1 件の形) の値
    """
    parts = dataset.materials(split)
    missing = [part for part in names.values() if part not in parts]
    if missing:
        stop("データセットに、式で使う配列がありません。", [
            f"データの分析で、材料に {part} を足して書き出してください。"
            for part in missing
        ])
    values = {name: open_values(parts[part]) for name, part in names.items()}

    return values
'''

# 正解の配列も, 組にした配列と一緒に取り出すように替える所
TRUTH_LINES = (
    ('組にした配列を取り出す関数\n',
     '組にした配列と, 正解を取り出す関数\n'),
    ('        式の名前から, 材料の名前 (1 件の中身は x)\n',
     '        式の名前から, 材料の名前 (1 件の中身は x, 正解は y か target)\n'),
    ('    parts = dataset.materials(split)\n',
     '    # 正解の配列は, 材料とは別に書き出される. y という名前の材料もあれば,\n'
     '    # target で引く\n'
     '    parts, target = dataset.materials(split), dataset.arrays(split)[1]\n'
     '    if target is not None:\n'
     '        parts["target"] = target\n'
     '        parts.setdefault("y", target)\n')
)

# 1 件ごとの中身と, 組にした配列と, 一緒に置いた表の列を取り出す関数
BESIDE_VALUES = Template('''\
def split_values(dataset: Dataset, split: str, names: dict) -> dict:
    """
    分割 1 つの, 1 件ごとの中身と, 組にした配列と, 表の列を取り出す関数

    正解の配列があれば, target と, 同じ名前の材料が無ければ y の名前で取り出す

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット
    split: str
        分割の名前
    names: dict
        式の名前から, 材料の名前 (1 件の中身は x, 表の列は $place.<列の名前>
        か, その並び)

    Returns
    ----------
    values: dict
        式の名前から, (件数, 1 件の形) の値 (表の列は (件数, 列の数))
    """
    # 正解の配列は, 材料とは別に書き出される
    parts, target = dataset.materials(split), dataset.arrays(split)[1]
    if target is not None:
        parts["target"] = target
        parts.setdefault("y", target)

    # 表の列は, 1 つの配列に並んでいる
    table = parts.pop("$place", None)
    places = {} if table is None else {
        f"$place.{column}": index
        for index, column in enumerate(dataset.features)
    }
    written = {name: [part] if isinstance(part, str) else list(part)
               for name, part in names.items()}
    missing = [part for listed in written.values() for part in listed
               if part not in parts and part not in places]
    if missing:
        stop("データセットに、式で使う値がありません。", [
            f"データの分析で、材料に {part.removeprefix('$place.')} を足して書"
            "き出してください。" for part in missing
        ])
    values = {name: open_values(
        parts[listed[0]] if listed[0] in parts
        else table[:, [places[part] for part in listed]]
    ) for name, listed in written.items()}

    return values
''')

# モデルを用意する関数
MODEL_PART = Template('''

def make_networks(cfg: Any$data_argument) -> dict:
    """
    モデルを定義から組み立てる関数

    定義のファイルが無ければ, config の networks の形から書く. 定義は手でも,
    モデルの作成の段階でも直せる

    Parameters
    ----------
    cfg: Any
        config (networks)$data_document

    Returns
    ----------
    networks: dict
        名前からモデル
    """
    rows = OmegaConf.to_container(cfg.networks, resolve=True)
$rate    networks = {}
    for name, row in rows.items():
        # 追いかけるモデルは, 相手と同じ定義
        shape = rows[row.get("copies", name)]
        spec = PROJECT_DIR / shape["spec"]
        if not spec.is_file():
            spec.parent.mkdir(parents=True, exist_ok=True)
            dump_spec($written)
        issues = [issue["message"] for issue in validate(spec)
                  if issue["severity"] == "error"]
        if issues:
            stop(f"{spec} の定義に、直す所があります。", issues)
$fitted        networks[name] = $built$after

    return networks
''')

# 定義を書く関数
WRITER_PART = Template('''

def write_spec(row: dict$argument) -> dict:
    """
    モデル 1 つの定義を, config の形から書く関数

    Parameters
    ----------
    row: dict
        inputs と outputs (名前から形), width, depth$document

    Returns
    ----------
    spec: dict
        ML-ModelControl の定義
    """
    settings = {key: row[key] for key in ("width", "depth") if key in row}
$fill    spec = default_spec(row["inputs"], row["outputs"], **settings)

    return spec
''')

# 端がつながるモデルと, 近くのマスだけを見るモデルで, データの形から種類を決め
# る行 (FILL_LINES の, 形を埋めた後に足す)
SHAPE_LINE = ('            port.setdefault("shape", list(values.shape[1:]))'
              '\n')
PERIODIC_LINES = '''            axes = len(port["shape"])
            if axes > 1 and any(
                {"periodic", "near"} & set(taken)
                for taken in row["inputs"].values()
            ):
                kind = {2: "wave", 3: "image"}.get(axes, "grid")
                port.setdefault("kind", kind)
'''

# データの 1 件の形と範囲を埋める行
FILL_LINES = '''    for part in ("inputs", "outputs"):
        for port in row[part].values():
            if "data" not in port:
                continue
            data = port.pop("data")
            values = tensors["train"][data]
            port.setdefault("shape", list(values.shape[1:]))
            if port.get("complex"):
                continue
            if values.is_complex():
                stop(f"{data} は複素数なので、このモデルにはそのまま使えません。", [
                    "問題の設定で、モデルの行の受け取るものか出すものの前に「複"
                    "素数」を付けてください (例: モデル 複素数 z -> 1)。",
                    "実部と虚部を分けて渡すなら、「式で使うもの」に「実部 = "
                    "real(z)」と「虚部 = imag(z)」のように書き、その 2 つをモ"
                    "デルに渡してください。"
                ])
            low, high = float(values.min()), float(values.max())
            # 1 列の値は, 範囲を渡すと定義が -1 から 1 に直して使う
            if part == "inputs" and port["shape"] == [1] and (
                low < high and "kind" not in port
            ):
                port.update({"kind": "coordinate", "low": low, "high": high})
'''

# モデルの大きさを決めた形が, 変わっていないかを調べる関数 (大きさを今のデータ
# の形から決めた課題だけ). 形が変わっても計算できる式は, 番号で選ぶ所がずれて,
# 書いたつもりと違う課題を学ぶことがあるので, 止めずに伝える
SHAPES_PART = '''

def changed_shapes(cfg: Any, tensors: dict, stopped: bool) -> list[str]:
    """
    モデルの大きさを決めたときと, 今のデータセットの, 1 件の形の違いを返す
    関数

    Parameters
    ----------
    cfg: Any
        config (data.shapes)
    tensors: dict
        分割の名前から, 名前を付けたデータ
    stopped: bool
        式を計算できずに止まるか

    Returns
    ----------
    lines: list[str]
        違いと直し方の文 (同じなら空)
    """
    lines = []
    for name, shape in cfg.data.shapes.items():
        before, now = (" x ".join(map(str, sizes)) for sizes in (
            shape, tensors["train"][name].shape[1:]
        ))
        if before != now:
            lines.append(
                f"{name} の 1 件の形が、書き出したときの {before} から {now} に"
                "変わっています。モデルの大きさは、前の形から決めたままです。"
            )
    if lines and not stopped:
        lines.append(
            "式は計算できるので、このまま学習します。ただし、[0:8] のように番"
            "号で選ぶ所があれば、前の形のときと違う所を選びます。それでよけれ"
            "ば、直さなくて構いません。"
        )
    if lines:
        lines.append(
            ("" if stopped else "直すなら、") +
            "models の中の定義を消してから、次のように直して書き出し直してくだ"
            "さい。問題の設定で、モデルの行に今の大きさを数で書きます。入れる"
            "データを替えたときは、数を書く代わりに、データを入れ直します。"
        )

    return lines
'''

# 複素数を受け取るモデルに, 実数も渡せるようにする関数
COMPLEX_PART = '''

def as_complex(network: torch.nn.Module, args: tuple, kwargs: dict) -> tuple:
    """
    モデルが複素数で受け取るものに渡した実数を, 虚部が 0 の複素数にする関数

    Parameters
    ----------
    network: torch.nn.Module
        モデル (waves に, 受け取るものの名前から, 複素数で受け取るか)
    args: tuple
        渡す値
    kwargs: dict
        名前を付けて渡す値

    Returns
    ----------
    given: tuple
        種類をそろえた args と kwargs
    """
    waves = network.waves
    given = (tuple(value.to(torch.complex64) if wave else value
                   for value, wave in zip(args, waves.values())),
             {name: value.to(torch.complex64) if waves[name] else value
              for name, value in kwargs.items()})

    return given
'''

# 学習した重みを読む関数
WEIGHTS_PART = '''

def load_weights(network: torch.nn.Module, name: str, place: Path) -> None:
    """
    前に学習した重みを, モデルに入れる関数

    Parameters
    ----------
    network: torch.nn.Module
        モデル
    name: str
        モデルの名前
    place: Path
        重みのファイル (この学習のスクリプトの実験の final_model.pt か, モデ
        ル 1 つの重み)

    Returns
    ----------
    None
    """
    if not place.is_file():
        stop(f"モデル {name} の重み {place} がありません。", [
            "config の networks の weights に、重みのファイルの場所を書いてくだ"
            "さい。"
        ])
    weights = torch.load(place, map_location="cpu", weights_only=True)
    weights = weights.get("model", weights)
    head = f"networks.{name}."
    own = {key.removeprefix(head): value for key, value in weights.items()
           if key.startswith(head)}
    try:
        network.load_state_dict(own or weights)
    except RuntimeError as error:
        stop(f"モデル {name} の形が、重み {place} と合いません。",
             [str(error)])
'''

# 守る条件を破った量と, 結果の確認に使う値を表示する関数
RESULT_PART = Template('''

def digits(value: Optional[float]) -> str:
    """
    表の値を, 表示する文字にする関数

    Parameters
    ----------
    value: Optional[float]
        評価の表の値 (計算できなかった値は None)

    Returns
    ----------
    text: str
        4 桁までの数
    """
    text = "計算できない" if value is None else f"{value:.4g}"

    return text


def show_results(experiment: Experiment, cfg: Any) -> None:
    """
    ${shown}と, 結果の確認に使う値を表示する関数

    $reason

    Parameters
    ----------
    experiment: Experiment
        学習を終えた実験
    cfg: Any
        config

    Returns
    ----------
    None
    """
    tables = {item["name"]: item["rows"]
              for item in load_evaluations(experiment.run_dir)}
$lines
    for name in cfg.compose.get("measures") or {}:
        row = tables["measures"][0]
        known = f"{name}_known"
$measure
    for line in lines:
        experiment.logger.info(line)
        print(line)
''')

# 確認に使う値の行 (比べる相手のある課題と, 計算だけの課題)
RIVAL_MEASURE = '''\
        lines.append(
            f"確認に使う値 {name}: {digits(row[name])} (比べる相手 "
            f"{digits(row[f'{name}_baseline'])}"
            + (f"、既知の値 {digits(row[known])})" if known in row else ")")
        )'''
PLAIN_MEASURE = '''\
        lines.append(
            f"確認に使う値 {name}: {digits(row[name])}"
            + (f" (既知の値 {digits(row[known])})" if known in row else "")
        )'''

# 端末に出す理由と, 出す行 (守る条件がある課題, 式を形から探す課題, 計算だけの課
# 題)
LIMIT_REASON = '''\
値が小さくなっても, 条件を破ったままの答えは使えない. 結果の画面を開く前
    に気付けるように, 端末と記録の両方に出す'''
LAW_REASON = '''\
結果に使う式は 1 つだけ. 誤差が同じくらいの短い式に気付けるように, 端末と記
    録の両方に並べる'''
SPREAD_REASON = '''\
乱数を使う計算の値は, 乱数を変えると変わる. 1 回の値だけを見て決めないよう
    に, 端末と記録の両方に出す'''
SPREAD_LINES = '''\
    lines = [
        f"乱数を変えて {row['count']} 回計算した {row['name']}: "
        f"{digits(row['lowest'])} から {digits(row['highest'])} "
        f"(平均 {digits(row['mean'])})" for row in tables["calculated"]
        if row.get("count")
    ]'''
LIMIT_LINES = '''\
    lines = [
        f"守る条件 {row['name']}: 最も大きく破った量 {digits(row['worst'])} "
        "(0 に近いほど守れている)"
        for row in tables["terms"] if row["kind"] == "満たす"
    ]'''
LAW_LINES = '''\
    lines = ["長さごとに一番良かった式 (誤差は、0 なら全ての行に合い、1 ならいつ"
             "も平均を答えるのと同じ):"]
    lines += [
        f"{'*' if row['chosen'] else ' '} 長さ {row['size']}: {row['formula']} "
        f"(誤差 {digits(row['error'])})" for row in tables["laws"]
    ]
    lines.append("* の式を結果に使いました。誤差が同じくらいなら、短い式も選べ"
                 "ます。")'''

# グラフ 1 枚ごとに求める値の数を決める行. つなげた頂点や辺の値と一緒に渡すと,
# 行の数からは枚数が分からない
GRAPH_COUNT_LINES = '''\
    # 「件ごと」(each) に求める値は, グラフの枚数だけ用意する
    count = info["splits"]["train"]["graphs"]
    for name, item in cfg.compose.unknowns.items():
        if item.get("each"):
            OmegaConf.update(cfg, f"compose.unknowns.{name}", {
                "each": False, "shape": [count, *(item.get("shape") or [])]
            }, force_add=True)'''

# 形が変わっても計算できたときに, 学習の前と, 結果の後に伝える行
NOTICE_LINES = Template('''
    # データの形が, モデルの大きさを決めたときから変わっていれば伝える
    changed = changed_shapes(cfg, $tensors, False)
    for line in changed:
        experiment.logger.warning(line)
        print(line)
''')
REPEAT_LINES = '''    for line in changed:
        print(line)
'''

# 学習の後に使う値ごとの推論パッケージを作る関数と, 呼ぶ行
BUNDLES_PART = Template('''

def make_inference(cfg: Any, experiment: Experiment) -> None:
    """
    学習の後に使う値ごとの推論パッケージを, 実験の中の inference/ に作る関数

    Parameters
    ----------
    cfg: Any
        config
    experiment: Experiment
        学習を終えた実験

    Returns
    ----------
    None
    """
    run_dir = Path(experiment.run_dir)
    try:
        rows = make_formula_bundles(
            run_dir / "inference", run_dir$dataset
        )
    except Exception as error:
        # 推論パッケージを作れなくても, 終わった学習の結果は使える
        lines = ["新しいデータで使う推論パッケージを作れませんでした "
                 f"({type(error).__name__}): {error}"]
    else:
        lines = [
            f"学習の後に使う値「{row['name']}」: " + (
                row["reason"] or "推論の段階で使えます。"
            ) for row in rows
        ]
    for line in lines:
        experiment.logger.info(line)
        print(line)
''')
BUNDLES_LINE = "    make_inference(cfg, experiment)\n"

# どの値も推論パッケージにならない課題で, 理由を書く定数と, 学習の終わりに出す行
UNBUNDLED_PART = Template('''
# 推論の段階で使えない値と, その理由
UNBUNDLED = $lines
''')
UNBUNDLED_LINES = '''    experiment.logger.info(UNBUNDLED)
    print(UNBUNDLED)
'''

# README の「結果のどこを見るか」に書く, 推論パッケージの行
BUNDLES_RESULT = (
    "- `inference/`: 学習の後に使う値ごとの推論パッケージ. 推論の段階で, 同じ式"
    "を新しいデータ, 座標, 乱数から計算できる. 作れなかった値の理由は, 中の `for"
    "mulas.json` と, 終わりに端末に出る文にある"
)

# README に書く, どの値も推論パッケージにならない課題の行
UNBUNDLED_RESULT = (
    "- `inference/`: 作られない. 理由は, 学習の終わりに端末に出る文にある"
)

# 学習の流れ
MAIN = Template('''

def main() -> None:
    """
    問題に書いた$work, 結果を実験に残す関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # config$read_note
    cfg, diff = load_project_config(str(PROJECT_DIR))
$read
    # 出力先を作る前に, 全ての式を, 学習と同じ件数で 1 回計算して確認
    definition = OmegaConf.to_container(cfg.compose, resolve=True)
    errors = definition_errors(definition$given, cfg=cfg)
    if errors:$advice
        stop("式に、直す所があります。configs/default/train.yaml の compose を直"
             "してください。", errors)

    # 何の実験か
    experiment = start_experiment(cfg, diff, str(PROJECT_DIR))
    write_task(experiment, $task)
    experiment.logger.info(f"問題: {PROBLEM_NAME}. 作るもの: {PREDICT}")
$noticed$before
    # $saved
    train_composition(cfg, experiment$given$named$heard)
$result
    # 実験だけで見直せるように, 問題の設定${copy_note}のコピー
    run_dir = Path(experiment.run_dir)
    shutil.copy(PROJECT_DIR / "problem.yaml", run_dir / "problem.yaml")
$copy$bundles    print(f"保存先: {run_dir}")


if __name__ == "__main__":
    main()
''')

# config の基準 (ML-Found のプロジェクトの形)
CONFIG = Template('''# ML-Found が使う設定 (ML-Quest が問題から書き出した雛形)
$requires
experiment:
  name: $experiment
  # 乱数の種. 種で結果が変わる課題では, 変えて何回か試す
  seed: 0
$device
${optimizer}trainer:
  # $length
${making}  epochs: $epochs
$trainer
# 書いた式. 問題の設定の画面と同じ書き方で直せる. known は比べる既知の値
$weighing$compose$sizes$networks$data$language$hints''')

# README に書く, 比べる値がとても小さい条件の書き方
SMALL_LINE = (
    "  - 比べる値がとても小さい条件 (`… >= 0.0003` など) は, 破った量も小さい"
    "ので, 重みを 10 倍や 100 倍にしても守られにくい. 両辺を比べる値で割り, "
    "`… / 0.0003 >= 1` と書く"
)

# config に書く, 式の重みの説明. 順に, = の条件どうしの重みを学習の前に決める課
# 題, 条件の強さを学習しながら決める課題, ほかの課題
BALANCED_WEIGHING = (
    "# = の条件には weight を書いていないので, 条件どうしの重みは, 学習の前に"
    "自動で\n# 決まる. 自分で決めるときは, その条件に weight: 10 のように書く"
    "\n"
)
HELD_WEIGHING = (
    "# 守る条件の強さは, weight を書かなければ, 学習しながら, 守れていない分だ"
    "け自動で\n# 上がる. 自分で決めるときは, その条件に weight: 10 のように書"
    "く\n"
)
PLAIN_WEIGHING = (
    "# 式の重みを変えるときは, その式に weight: 10 のように書く (書いていない"
    "式は 1)\n"
)

# モデルと求める値を一緒に学習する課題の config に足す説明
OWN_RATE = (
    "# unknown_lr は, 求める値だけの学習率. モデルは optimizer の学習率で動く\n"
)
EACH_RATE = (
    "# 1 件ごとに求める値は, 件を小分けに渡すとき, 分けた数に合わせた学習率に自"
    "動で上がる\n"
)

# 範囲全体の図にする使う値のある課題の config に足す, 並べた値の説明
SPREAD_NOTE = (
    f"# values の「{SPREAD}_」で始まる値は, uses の値を範囲の全ての点で計算する"
    "ために足\n# したもので, 1 件ごとに, 座標やデータの値を点の数だけ並べてある."
    " 学習では計算\n# しない\n"
)

# 始めの値を何通りも試せる課題の config に足す, 試す数の説明の始め
STARTS_LINE = "# starts は, 始めの値を試す数. "

# 学習率の決め方 (試しながら探す課題では使わない)
OPTIMIZER = Template('''optimizer:
  name: Adam
  params:
${note}    lr: $lr
$betas
scheduler:
  name: CosineAnnealingLR
  params:
    T_max: auto

$guide''')

# Adam が勾配の大きさを覚える長さ (forgets_fast の課題だけ)
BETAS_LINES = '''\
    # 2 つ目は, 勾配の大きさを覚える長さ (0.99 は約 100 回分). Adam の初めの値の
    # 0.999 (約 1,000 回分) だと, 大きな勾配が 1 度来た後に, 歩幅が長い間小さく
    # なる. 値がいつまでも揺れるなら, 0.999 に戻す
    betas: [0.9, 0.99]
'''

# 値だけを直接求める課題の学習を, 途中で終える決まり. 多くの課題では, 決めた長さ
# の 1〜3 割で答えが変わらなくなる
STOP_LINES = '''\
  # 30 エポック続けて良くならなければ, 途中で終わる. 終わったエポックと, 答えに
  # 使った最も良いエポックは, 学習の終わりに端末の「Early Stopping」の行に出る
  early_stopping:
    use: true
    patience: 30
'''

# 式の値を計算する点の数と, 1 エポックの更新の回数
SIZES = {
    "points": f"  # 範囲から 1 回に引く点の数\n  points: {POINTS}\n",
    "steps": f"  # 1 エポックの更新の回数\n  steps: {STEPS}\n",
}

# 学習するモデルが点ごとに丸ごと計算する 1 件が大きいときの, 点の数の注釈と画面の文
FEWER_POINTS = Template(
    "  # モデル $model が丸ごと計算する 1 件が大きいので, 範囲から 1 回に引く点の数"
    "を少\n  # なくしてある. check_points は, 検証とテストで使う点の数\n"
    "  points: $count\n  check_points: $checks\n"
)
POINTS_STEP = Template(
    "モデル $model が丸ごと計算する 1 件が大きいので、範囲から 1 回に引く点の数は、"
    "学習では $count 点、検証とテストでは $checks 点にしてあります。それでもメモリが足"
    "りなければ、学習を起動する画面の「調整する」で compose の points と check_point"
    "s を減らしてください。"
)

# 計算だけの課題で, 1 回の計算に使う点の数
DRAWN_POINTS = (
    "  # 範囲から引く点の数. 増やすと, 乱数による値の幅が狭くなる\n"
    "  check_points: 20000\n"
)

# 試しながら探す課題の, 進み具合を記録する回数と, 試す回数の変え方. 試す回数
# は, 書かなければ ML-Found が求める値の数から決める. search: true を書いた課題で
# は, search を 2 度書かないように, その行を消してもらう
SEARCH_EPOCHS = 50
SEARCH_SIZE = Template('''  # 試す回数は, 求める値の数から自動で決まる.
  # 増やすなら, $change次の 2 行の # を外す
  # search:
  #   budget: 1000000
''')
SEARCH_BUDGET = (
    "  # 試す回数は search の budget. 増やすほど良い答えが見つかりやすく, 時間は"
    "回数に比例\n  # して延びる\n"
)


def file_name(name: str, taken: list[str]) -> str:
    """
    モデルの名前から, 定義のファイルの名前を決める関数

    Parameters
    ----------
    name: str
        モデルの名前
    taken: list[str]
        ほかのモデルが使っている場所

    Returns
    ----------
    text: str
        models の中のファイルの場所 (プロジェクトのディレクトリから. F と f
        のように, 大文字と小文字だけが違う名前は番号を付けて分ける. 同じ
        ファイルとして扱う OS があるため)
    """
    plain = re.sub(r"[^\w-]+", "_", name)
    used = {place.lower() for place in taken}
    text, number = f"models/{plain}.yaml", 2
    while text.lower() in used:
        text, number = f"models/{plain}_{number}.yaml", number + 1

    return text


def network_rows(problem: dict, reading: Reading) -> dict[str, dict]:
    """
    モデルごとの, config の networks に書く形を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定
    reading: Reading
        読んだ行 (直す所の無いもの)

    Returns
    ----------
    rows: dict[str, dict]
        モデルの名前から, spec (定義の場所), inputs と outputs (名前から
        shape, kind, low, high, cycles, complex, data), width, depth,
        weights か, copies (同じ形にする相手). data はデータの名前で, 学習の
        コードが, 形を実際のデータの 1 件と同じにする. formula は, 公開のモデ
        ルの特徴から計算する式で, 学習のコードが計算して同じ形にする. 既製のモ
        デルは spec と pretrained だけ (言語モデル以外では reads と gives, 画像
        の特徴を取り出すモデルでは side, 層の番号を書いたモデルでは layer, 画
        像の大きさを自分で合わせるなら resize も) で, LoRA を切って呼ぶだけのモ
        デルの行は無い
    """
    data = read_shapes(problem, reading)
    shapes = Shapes(reading, data)
    rows: dict[str, dict] = {}
    for name, network in reading.networks.items():
        if "copies" in network:
            rows[name] = {"copies": follow_path(reading, name)[-1]}
            continue
        if "of" in network:
            continue
        taken = [other["spec"] for other in rows.values() if "spec" in other]
        row: dict[str, Any] = {"spec": file_name(name, taken)}
        if "pretrained" in network:
            rows[name] = {**row, "pretrained": network["pretrained"]}
            if "reads" in network:
                rows[name].update({
                    "reads": network["reads"],
                    **({"side": image_side(network["pretrained"]),
                        **({"resize": True} if name in own_sides(reading)
                           else {})}
                       if network["reads"] == IMAGE and "part" not in network
                       else {}),
                    **({"layer": network["layer"]} if "layer" in network
                       else {}),
                    "gives": PARTS[network["part"]][1] if "part" in network
                    else "summary" if network.get("whole") or (
                        network["reads"] == TEXT
                    ) else "features"
                })
            continue
        for part in ("inputs", "outputs"):
            row[part] = {}
            for key, port in network[part].items():
                # データの中身と同じ形にする所には, 書いた数だけを残す (デー
                # タの分析の手順で変わった形を, 学習のコードが埋める)
                source = port.get("data", port.get("like", port.get("source")))
                held = source in data and (
                    data[source] != [1] or "data" in port
                )
                shape = port.get("shape") if held else shapes.item(port)
                row[part][key] = {
                    **({} if shape is None else {"shape": shape}),
                    # 書いた種類があれば, 下の行で上書きする
                    **({"kind": port["axes"]} if "axes" in port else {}),
                    **{item: port[item]
                       for item in ("kind", "low", "high", "cycles", "complex")
                       if item in port},
                    **({"data": source} if held else {}),
                    **({"formula": port["formula"]} if "formula" in port
                       else {})
                }
        row.update({key: network[key] for key in
                    ("width", "depth", "weights")
                    if key in network})
        marks = {key: network[key] for key in ("periodic", "near")
                 if key in network}
        if marks:
            mark_grids(row, marks)
        rows[name] = row
    mark_clouds(
        {name: row for name, row in rows.items()
         if not {"periodic", "near"} & {*reading.networks[name]}},
        shapes, cloud_names(content_kind_of(problem), data_traits(problem))
    )

    # 特徴から形を決めるモデルは, その式が使うモデルの後に組み立てる
    uses = {
        name: used_names(parse_formula(
            port["formula"], reading.models, True
        ), shapes.book) & set(rows)
        for name, row in rows.items() for part in ("inputs", "outputs")
        for port in row.get(part, {}).values() if "formula" in port
    }
    rows = feeding_first(rows, uses)

    return rows


def mark_grids(row: dict, marks: dict[str, Any]) -> None:
    """
    端がつながるモデルと, 近くのマスだけを見るモデルの形に, その印と種類を書き足
    す関数

    Parameters
    ----------
    row: dict
        モデル 1 つの config の形 (足す先)
    marks: dict[str, Any]
        受け取るものに書く印 (端がつながるなら periodic, 見る広さは near)

    Returns
    ----------
    None
    """
    for part in ("inputs", "outputs"):
        for port in row[part].values():
            if part == "inputs":
                port.update(marks)

            # データの形にする所の種類は, 学習のコードが形を見て埋める
            axes = len(port.get("shape") or ())
            if axes > 1:
                port.setdefault("kind", PERIODIC_KINDS.get(axes, "grid"))


def compose_reason(problem: dict) -> Optional[tuple[str, str]]:
    """
    式は読めても, 学習のコードをまだ書き出せない理由を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (役割が「式で組み立てる」)

    Returns
    ----------
    reason: Optional[tuple[str, str]]
        直すために変える問いの識別子と, エラーメッセージ (書き出せるなら
        None)
    """
    reading = read_composed(problem)
    unread = not reading.faults and content_kind_of(problem) == "graph" and (
        used_data(problem, reading)
    ) and "count" not in data_traits(problem).get(OWNER, {})
    reason = (
        "data.source",
        "グラフの枚数と、頂点と辺の列が、まだ分かりません。データを入れ直してくだ"
        "さい。"
    ) if unread else None

    return reason


def compose_libraries(problem: dict) -> list[str]:
    """
    学習に要るライブラリの, 機能の名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    libraries: list[str]
        ML-Found の登録簿の名前 (MODEL_LIBRARY はいつも入る)
    """
    # モデルの無い課題でも, 式の計算に ML-ModelControl を使う
    reading = read_composed(problem)
    libraries = [name for name, used in (
        (DATA_LIBRARY, used_data(problem, reading)),
        (MODEL_LIBRARY, True),
        (LANGUAGE_LIBRARY, ready_names(reading) or any(
            "part" not in reading.networks[name]
            for name in public_names(reading)
        )),
        (LATENT_LIBRARY, any("part" in network
                             for network in reading.networks.values())),
        (LORA_LIBRARY, any(model.get("lora")
                           for model in reading.models.values())),
        (INFERENCE_LIBRARY, bundled_uses(problem, reading) or
         writing_names(reading))
    ) if used]

    return libraries


def compose_script(problem: dict, literal: Callable) -> str:
    """
    問題の設定から, 書いた式で学習するスクリプトを作る関数

    Parameters
    ----------
    problem: dict
        問題の設定
    literal: Callable
        値を Python の式にする関数 (skeleton.literal)

    Returns
    ----------
    script: str
        train.py の中身
    """
    reading = read_composed(problem)
    rows, names = network_rows(problem, reading), used_data(problem, reading)
    kind = content_kind_of(problem)
    table, graph = kind not in CONTENT_NAMES, kind == "graph"
    single = is_single_graph(problem)
    marked = single and bool(part_settings(data_traits(problem), names))
    lettered = bool(letter_materials(problem, reading, names))

    # 写真などの前後の行の値は, 元の値を読んでから学習のコードが引く
    near = {} if table else used_rows(reading, names)
    read = source_names(near, names)
    paired = bool(paired_names(problem, read)) or lettered
    split = bool(names) and not takes_all_rows(problem, reading)
    own = [row for row in rows.values() if "inputs" in row]
    public, texts = public_names(reading), bool(reading.sequences)
    picked = any("layer" in row for row in rows.values())
    ready, writers = ready_names(reading) or public, writing_names(reading)

    # 音のモデルに渡す音の周波数は, 音のデータの手順からしか分からない
    heard = kind == SOUND or SOUND in mixed_files(problem, read).values()
    sounded = bool(public_names(reading, SOUND)) and heard and names
    ports = [port for row in own for part in ("inputs", "outputs")
             for port in row[part].values()]
    fed = any("formula" in port for port in ports)
    filled = fed or any("data" in port for port in ports)
    special = any("complex" in port for row in own
                  for port in row["inputs"].values())
    weights = any("weights" in row for row in own)
    shown = bool(reading.measures) or bool(split_terms(reading)[1])
    bundled = bool(bundled_uses(problem, reading))
    told = [] if bundled else unbundled_lines(problem, reading)
    types = ["Any"] * bool(names or rows or shown or bundled) + (
        ["Optional"] * (shown or has_fronts(reading))
    )

    # 頭
    talks = has_talks(reading)
    makers = ["add_language_bundle"] * bool(writers) + (
        ["make_formula_bundles"] * bundled
    )
    modules = [
        *([f"from ml_eda import Dataset, {'conversations, ' * talks}"
           "load_dataset"] if names else []),
        *([f"from ml_inference import {', '.join(makers)}"] if makers
          else []),
        *(["from ml_modelcontrol import (\n    build_model, default_spec, "
           f"dump_spec, {'load_spec, ' if ready else ''}"
           f"{'pretrained_info, ' if public else ''}validate\n)"] if own
          else ["from ml_modelcontrol import (\n    build_model, dump_spec, "
                f"load_spec, {'pretrained_info, ' if public else ''}"
                "validate\n)"] if ready
          else ["from ml_modelcontrol import build_model, dump_spec, validate"]
          if rows else [])
    ]
    # 1 件の中身を, ファイルに置いた配列で書き出すデータ
    stored = bool(names) and not (texts or table or graph) or (
        table and lettered
    )
    found = [
        *(["Experiment"] if shown or bundled or writers else []),
        *(["load_evaluations"] if shown else []),
        "load_project_config",
        *(["save_evaluation"] if texts or public else []),
        "start_experiment", "write_task"
    ]
    parts = [HEAD.substitute(
        typing=f"\nfrom typing import {', '.join(types)}" if types else "",
        torch=("\nimport torch" if modules else "") + (
            "\nfrom transformers import AutoTokenizer" if texts else ""
        ),
        numpy="import numpy as np\n" if stored else "",
        modules="".join(f"{line}\n" for line in modules),
        found="\n    ".join(textwrap.wrap(", ".join(found), 75)),
        composed=(
            "(\n    definition_errors, sample_value, train_composition\n)"
            if fed else "definition_errors, train_composition"
        ),
        talks="\nfrom ml_found.compose.conversations import (\n"
              "    NUMBER_FAULTS, number_conversations\n)" if talks else "",
        does="計算する" if reading.calculated else "学習する",
        changed="式" if reading.calculated else "式, 重み, 学習率",
        name=literal(str(problem.get("name", ""))),
        predict=literal(str(active_value(problem, f"{PART}.what") or "")),
        told=UNBUNDLED_PART.substitute(lines=literal("\n".join(told)))
        if told else ""
    )]
    if names:
        if graph and split and lacks_valid(problem):
            parts.append(PICKED_GRAPHS)
        parts.append(DATA_PART.substitute(
            tensors="分割の名前から, 名前を付けたデータ" if split
            else "名前から, 全ての行のデータ",
            collect=(
                split_lines(problem, reading) if split
                else ONE_GRAPH + ONE_MARKS * marked if single
                else ALL_GRAPHS if graph else NEAR_ALL if near else ALL_ROWS
            ),
            values=text_values(reading) if texts
            else column_values(reading, lettered) if table
            else ONE_VALUES if single else GRAPH_VALUES if graph
            else (BESIDE_VALUES.substitute(place=beside_name(problem))
                  if beside_columns(problem, read)
                  else material_values(problem, read) if paired
                  else CONTENT_VALUES) + OPEN_VALUES
            + NEAR_VALUES * bool(near)
        ))
    if marked:
        parts.append(MARKS_PART)
    roomy = batch_room(problem, reading) is not None
    if roomy:
        limit = limited_batch(problem, reading, True)
        parts.append(ROOM_PART.substitute(
            most=limit.count if limit else usual_batch(problem, reading),
            kept=KEPT_ITEMS,
            least=EPOCH_LIMITS[0], longest=EPOCH_LIMITS[1]
        ))
    parts.append(names_part(reading))
    # 学習の後に使う音を聞けるように, 音のデータの周波数を渡す
    rated = ""
    if heard and names and reading.uses:
        rated = "cfg, {tensors}" if kind == SOUND else "cfg"
        parts.append(RATES_PART if kind == SOUND else PARTNER_RATES_PART)
    if texts:
        parts.append(number_part(reading))

    # モデルの定義と組み立て
    if special:
        parts.append(COMPLEX_PART)
    if ready:
        parts.append(READY_PART.substitute(
            title=BY_ID[COMPOSE_KEYS["names"]]["title"]
        ))
    if public:
        parts.append(TERMS_PART.substitute(
            title=BY_ID[COMPOSE_KEYS["names"]]["title"]
        ))
    if picked:
        parts.append(LAYER_PART.substitute(
            title=BY_ID[COMPOSE_KEYS["names"]]["title"]
        ))
    if sounded:
        parts.append(SOUND_PART if kind == SOUND else (
            SOUND_PART.replace(OWN_STEPS, PARTNER_STEPS)
        ))
    if own:
        parts += [fed_part(bool(names), picked)] if fed else []
        fill = FILL_LINES
        if any({"periodic", "near"} & set(port) for row in own
               for port in row.get("inputs", {}).values()):
            fill = fill.replace(SHAPE_LINE, SHAPE_LINE + PERIODIC_LINES)
        if graph:
            # グラフの値は, 選んでから使う入れ物
            fill = fill.replace("[data]\n", "[data][:]\n")
        elif near:
            fill = fill.replace(COMPLEX_LINE, NEAR_FIRST + COMPLEX_LINE)
        parts.append(WRITER_PART.substitute(
            argument=(", tensors: dict" if filled and names else "") + (
                ", cfg: Any, networks: dict" if fed else ""
            ),
            document=(
                "\n    tensors: dict\n        分割の名前から, 名前を付けたデー"
                "タ (形を埋める)" if filled and names else ""
            ) + (
                "\n    cfg: Any\n        config (compose. 特徴から計算する値の"
                "形を決める)\n    networks: dict\n        先に組み立てたモデル"
                if fed else ""
            ),
            fill="" if not filled else fed_lines(fill, bool(names)) if fed
            else fill
        ))
    if weights:
        parts.append(WEIGHTS_PART)
    if rows:
        after = (
            "\n        waves = {key: bool(port.get(\"complex\"))"
            "\n                 for key, port in shape[\"inputs\"].items()}"
            "\n        if any(waves.values()):"
            "\n            networks[name].waves = waves"
            "\n            networks[name].register_forward_pre_hook(\n"
            "                as_complex, with_kwargs=True\n            )"
        ) if special else ""
        after += (
            "\n        if \"weights\" in row:"
            "\n            load_weights(networks[name], name,"
            "\n                         PROJECT_DIR / row[\"weights\"])"
        ) if weights else ""
        after += WHOLE_LINES if any(
            not reading.models[name].get("lora")
            for name in learned_names(reading)
        ) else ""
        given = ", tensors" if filled and names else ""
        written = f"write_spec(shape{given}{', cfg, networks' if fed else ''})"
        written = f"{written}, spec" if not ready else (
            "\n                ready_spec(shape, PROJECT_DIR)"
            " if \"pretrained\" in shape\n"
            f"                else {written}, spec\n            "
        ) if own else "ready_spec(shape, PROJECT_DIR), spec"
        parts.append(MODEL_PART.substitute(
            data_argument=", tensors: dict" if given else "",
            data_document="\n    tensors: dict\n        分割の名前から, 名前を"
                          "付けたデータ" if given else "",
            written=written, after=after,
            rate="    rate = sound_rate(cfg)\n" if sounded else "",
            fitted=(
                "        if shape.get(\"reads\") == \"audio\":\n"
                "            set_rate(spec, rate)\n"
            ) if sounded else "",
            built="build_model(spec)" if not ready else (
                "build_ready(name, shape, spec)" + (
                    " if (\n            \"pretrained\" in shape\n        ) "
                    "else build_model(spec)" if own else ""
                )
            )
        ))

    # 学習の流れ
    guided = has_numbers_rate(problem, reading)
    if guided:
        parts.append(RATE_PART)
    if reading.measured:
        parts.append(SHAPES_PART)
    if shown:
        parts.append(RESULT_PART.substitute(
            lines=LAW_LINES if reading.law else SPREAD_LINES
            if reading.calculated else LIMIT_LINES,
            shown="長さごとに一番良かった式" if reading.law
            else "乱数を変えて計算した値の幅" if reading.calculated
            else "守る条件を破った量",
            reason=LAW_REASON if reading.law else SPREAD_REASON
            if reading.calculated else LIMIT_REASON,
            measure=PLAIN_MEASURE if reading.calculated else RIVAL_MEASURE
        ))
    if bundled:
        parts.append(BUNDLES_PART.substitute(
            dataset=", PROJECT_DIR / cfg.data.dataset" if names else ""
        ))
    parts += [writer_part(reading, bundled), main_text(
        rows, names, split, filled, shown,
        BUNDLES_LINE * bundled + UNBUNDLED_LINES * bool(told) +
        writer_line(reading, bundled), reading, rated, roomy, guided
    )]
    script = "".join(parts)

    return script


def column_values(reading: Reading, lettered: bool = False) -> str:
    """
    表の列を取り出す関数を作る関数

    式を形から探す課題では, 差分で速さや加速度を求めると, 単精度の丸めが何万倍に
    もなって式のずれに混ざるので, 倍精度のまま読む

    Parameters
    ----------
    reading: Reading
        読んだ行
    lettered: bool = False
        文のモデルに渡す列も取り出すか

    Returns
    ----------
    text: str
        split_values の関数
    """
    text = COLUMN_VALUES if reading.law is None else COLUMN_VALUES.replace(
        '"float32"', '"float64"'
    )
    if lettered:
        for old, new in LETTER_LINES:
            text = text.replace(old, new)
        text += OPEN_VALUES

    return text


def material_values(problem: dict, names: list[str]) -> str:
    """
    1 件ごとの中身と, 組にした配列を取り出す関数を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定
    names: list[str]
        式で使うデータの名前

    Returns
    ----------
    text: str
        split_values の関数 (式で正解の配列を使えば, 正解も取り出す)
    """
    text = MATERIAL_VALUES
    if any(is_target_array(problem, name) for name in names):
        for old, new in TRUTH_LINES:
            text = text.replace(old, new)

    return text


def main_text(
    rows: dict, names: list[str], split: bool, filled: bool, shown: bool,
    bundles: str, reading: Reading, rated: str, roomy: bool, guided: bool
) -> str:
    """
    学習のスクリプトの main の関数を作る関数

    Parameters
    ----------
    rows: dict
        config の networks
    names: list[str]
        式が使うデータの名前
    split: bool
        データを分割して使うか (しなければ, 全ての行を毎回渡す)
    filled: bool
        モデルの形をデータから埋めるか
    shown: bool
        学習の終わりに表示する値 (守る条件か, 結果の確認に使う値) があるか
    bundles: str
        推論パッケージを作るか, 作れない理由を表示する行
    reading: Reading
        読んだ行
    rated: str
        音のデータのサンプリング周波数を調べる関数に渡すもの ({tensors} の所に分割ご
        とのデータが入る. 音を使わなければ空)
    roomy: bool
        1 件の大きさを見て, 1 回に渡す件数を決め直すか
    guided: bool
        組み立てたモデルを見て, 学習率を決め直すか

    Returns
    ----------
    text: str
        main の関数と, 呼ぶ行
    """
    read = ["    torch.manual_seed(int(cfg.experiment.seed))"] if rows else []
    if names:
        read.append("    tensors, info = read_data(cfg)")
    if roomy:
        read.append("    fit_batch(cfg, diff, tensors)")
    if names and not split and reading.unknowns and reading.graph and (
        not is_one_network(reading.graph)
    ):
        read.append(GRAPH_COUNT_LINES)
    # 分割しないデータは, 全ての行を学習用とみなしてモデルの形を決める
    sized = "tensors" if split else "{\"train\": tensors}"
    if rows:
        read.append(f"    networks = make_networks("
                    f"cfg{f', {sized}' if filled and names else ''})")
    if guided:
        read.append(RATE_STEP)
    before = RATE_NOTE * guided
    result = "    show_results(experiment, cfg)\n" * shown
    public = public_names(reading)
    if public:
        before += TERMS_LINES
        read.append("    terms = read_terms("
                    f"cfg, {json.dumps(public, ensure_ascii=False)})")
    if reading.sequences:
        written = partial(json.dumps, ensure_ascii=False)
        ready, learned = ready_names(reading), learned_names(reading)
        if learned and "scored" in next(iter(reading.sequences.values())):
            # 会話の設定は, 番号の並びにする前の会話から決める
            read.append(GIVEN_LINES)
        read.append(NUMBER_LINES.substitute(ready="networks" if (
            len(ready) == len(rows)
        ) else f"{{name: networks[name] for name in {written(ready)}}}"))
        before += BEFORE_LINES.substitute(learned=written(learned))
        fixed = fixed_names(reading)
        if fixed:
            before += FIXED_LINES.substitute(fixed=written(fixed))
        result += AFTER_LINES.substitute(fixed="fixed" if fixed else "{}")
    task = "{\"what\": PREDICT or None}" if not names else (
        "{\n        \"what\": PREDICT or None,\n"
        "        \"dataset\": {\n"
        "            \"path\": str(PROJECT_DIR / cfg.data.dataset),\n"
        "            \"name\": info.get(\"name\"),\n"
        "            \"format_version\": info.get(\"format_version\")\n"
        "        }\n    }"
    )
    copy = "" if not rows else (
        "    for row in cfg.networks.values():\n"
        "        if \"spec\" in row:\n"
        "            place = run_dir / row.spec\n"
        "            place.parent.mkdir(parents=True, exist_ok=True)\n"
        "            shutil.copy(PROJECT_DIR / row.spec, place)\n"
    )
    hint = (
        "            \"受け取るものや出すものの形を変えたときは、models の中の定義"
        "を消すと、\"\n            \"次の学習で書き直します。\"\n"
    )
    # データの形が変わっていれば, 定義を消すだけでは直らないので, 直し方は 1 つ
    # だけを伝える
    advice = "" if not any("inputs" in row for row in rows.values()) else (
        f"\n        errors += changed_shapes(cfg, {sized}, True) or [\n{hint}"
        "        ]" if reading.measured else
        f"\n        errors.append(\n{hint}        )"
    )
    if any("layer" in row for row in rows.values()):
        advice = "\n        stop_layers(cfg, errors)" + advice
    noted = [word for word, used in (("データ", names), ("モデル", rows))
             if used]

    # 分割しない課題のデータは, 分割ごとの件でなく, 毎回渡す全ての行
    given = ", ".join([
        *(["networks"] if rows else []),
        *([] if not names else ["given=tensors"] if not split
          else ["tensors"] if rows else ["tensors=tensors"])
    ])
    if rated:
        before += f"    rates = sample_rates({rated.format(tensors=sized)})\n"
    text = MAIN.substitute(
        read_note="".join(f", {word}" for word in noted),
        read="".join(f"{line}\n" for line in read),
        given=f", {given}" if given else "",
        named=names_argument(reading, split), advice=advice, task=task,
        heard=",\n                      sample_rates=rates" if rated else "",
        noticed=NOTICE_LINES.substitute(tensors=sized) if reading.measured
        else "", before=before,
        result=result + (REPEAT_LINES if reading.measured else ""),
        copy_note="とモデルの定義" if rows else "", copy=copy,
        bundles=bundles,
        work="計算を行い" if reading.calculated else "式で学習し",
        saved="計算と結果の保存 (確認に使う値, 学習の後に使う値の図と表)"
        if reading.calculated else
        "学習と結果の保存 (比べる相手, 式ごとの値, 確認に使う値, 求めた値, 図)"
    )

    return text


class ConfigDumper(yaml.SafeDumper):
    # 数の並びを 1 行に書く (範囲と形を, [0, 1] のように読めるように)
    pass


def write_list(dumper: ConfigDumper, value: list) -> yaml.Node:
    """
    並びを 1 行の YAML にする関数

    Parameters
    ----------
    dumper: ConfigDumper
        YAML を書くもの
    value: list
        並び

    Returns
    ----------
    node: yaml.Node
        YAML の並び
    """
    node = dumper.represent_sequence("tag:yaml.org,2002:seq", value,
                                     flow_style=True)

    return node


ConfigDumper.add_representer(list, write_list)
ConfigDumper.add_representer(tuple, write_list)


def compose_yaml(title: str, part: Any) -> str:
    """
    config の節 1 つを, YAML の文にする関数

    Parameters
    ----------
    title: str
        節の名前
    part: Any
        節の中身

    Returns
    ----------
    text: str
        YAML の文 (式は 1 行のまま)
    """
    text = yaml.dump({title: part}, Dumper=ConfigDumper, allow_unicode=True,
                     sort_keys=False, width=float("inf"))

    return text


def split_lines(problem: dict, reading: Reading) -> str:
    """
    データセットから, 分割ごとのデータを取り出す行を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定
    reading: Reading
        読んだ行

    Returns
    ----------
    lines: str
        read_data の途中の行 (データに書いてある分け方に検証用が無いか, 回ごとに
        分けると検証用が無くなることがあれば, 学習用の一部を検証用にする行も)
    """
    graph, texts = content_kind_of(problem) == "graph", bool(reading.sequences)
    if content_kind_of(problem) in CONTENT_NAMES and reading.rows:
        run = run_column(reading.rows, file_columns(problem), True)
        lines = HELD_CHECK + NEAR_HELD_SPLITS.substitute(
            run=json.dumps(run, ensure_ascii=False), ratio=HELD_RATIO
        ) if lacks_valid(problem) else SPLIT_CHECK + NEAR_SPLITS
        return lines
    held = lacks_valid(problem) or bool(reading.rows)
    if graph:
        lines = (GRAPH_HELD_CHECK if held else GRAPH_CHECK) + GRAPH_ROWS
    else:
        lines = (HELD_CHECK if held else SPLIT_CHECK) + SPLIT_ROWS.substitute(
            texts=", text_uses(cfg)" if texts else ""
        )
    if held and texts:
        name = json.dumps(asked_name(reading, data_traits(problem)),
                          ensure_ascii=False)
        talk = asked_talk(reading) is not None
        lines += HELD_TEXTS.substitute(
            ratio=HELD_RATIO,
            asked=TALK_STARTS.substitute(name=name) if talk
            else f"whole[{name}]",
            same="初めの user の発言までが同じ会話は" if talk else
            "同じ問いの行は", kind="会話の始まり" if talk else "問い"
        )
    elif held:
        lines += HELD_ROWS.substitute(
            ratio=HELD_RATIO,
            count='dataset.info["splits"]["train"]["graphs"]' if graph
            else 'len(dataset.frames["train"])',
            picked="Picked(value, rows)" if graph else "value[rows]"
        )

    return lines


def lacks_valid(problem: dict) -> bool:
    """
    データに書いてある分け方に, 検証用が無いかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    lacking: bool
        無いか (分け方が書いていなければ False. 検証用の割合を決めて分ける)
    """
    given = written_split(problem)
    lacking = bool(given) and "valid" not in given["counts"]

    return lacking


def dividing_text(problem: dict) -> str:
    """
    データの分析の段階での, 分け方の選び方を伝える文を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (学習するモデルのあるもの)

    Returns
    ----------
    text: str
        画面の文
    """
    given = written_split(problem)
    text = "検証用の分割を必ず作ってください。" if not given else (
        f"分割は、列「{given['column']}」に書いてある分け方のとおりにしてくだ"
        "さい。"
    )
    if lacks_valid(problem):
        text += (
            "検証用が無いので、学習のコードが、学習用の "
            f"{HELD_RATIO:.0%} を検証用に使います。"
        )

    return text


def train_count(problem: dict, rows: Optional[int]) -> int:
    """
    学習用のデータの件数の目安を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    rows: Optional[int]
        入れたデータの件数 (分からなければ None)

    Returns
    ----------
    count: int
        件数 (データに分け方が書いてあれば, その学習用の件数)
    """
    given = written_split(problem)
    count = (given["counts"]["train"] if given
             else math.ceil((rows or 1000) * TRAIN_RATIO))

    return count


def epoch_count(
    count: int, updates: int = UPDATES, batch: int = BATCH_SIZE,
    limits: tuple[int, int] = EPOCH_LIMITS
) -> int:
    """
    データを使う学習の, エポック数を件数から決める関数

    Parameters
    ----------
    count: int
        学習用のデータの件数
    updates: int = UPDATES
        更新の回数の目安
    batch: int = BATCH_SIZE
        1 回の更新に使う件数
    limits: tuple[int, int] = EPOCH_LIMITS
        エポック数の下と上

    Returns
    ----------
    epochs: int
        更新の回数が updates ほどになるエポック数
    """
    batches = math.ceil(count / batch)
    least, most = limits
    epochs = min(max(math.ceil(updates / batches), least), most)

    return epochs


def forgets_fast(reading: Reading) -> bool:
    """
    Adam が勾配の大きさを覚える長さを, 短くする課題かを返す関数

    初めの長さのままだと, 大きな勾配が 1 度来た後に歩幅が長い間小さくなり, 値が
    下がりきらないうちに学習が終わる. 次の課題では変えない

    - 値だけを直接求める課題と, 試しながら探す課題
    - 式ごとに動かすものを分けた課題. 2 つのモデルを競わせる課題では, 良くならな
      かった
    - モデルの出す選びやすさで手を引き (pick), その良し悪しで学ぶ課題. たまにし
      か来ない報酬では, 覚えた良い手を手放すことが増えた
    - 既製の言語モデルを使う課題と, 公開のモデルを調整する課題 (公開のモデルの特
      徴を使うだけの課題では短くする)

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)

    Returns
    ----------
    fast: bool
        短くするなら True
    """
    book = Book(reading.models, reading.values, reading.loops)
    special = (
        is_searched(reading) or reading.law is not None
        or ready_names(reading) or tunes_public(reading)
        or any("moves" in item for item in reading.terms.values())
        or any("pick" in used_names(
            parse_formula(item["formula"], reading.models), book
        ) for item in reading.terms.values())
    )
    fast = has_learner(reading) and not special

    return fast


def has_numbers_rate(problem: dict, reading: Reading) -> bool:
    """
    モデルの学習率を, 数の並びだけを扱うモデルの値にする課題かを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    reading: Reading
        読んだ行 (直す所の無いもの)

    Returns
    ----------
    numbers: bool
        学習率を numbers_guide の値にして, 学習のコードがモデルに合わせて下げる
        なら True
    """
    numbers = learns_numbers(
        reading, network_rows(problem, reading),
        read_shapes(problem, reading), content_kind_of(problem)
    )

    return numbers


def is_long(reading: Reading) -> bool:
    """
    乱数から新しいものを作るので, 長く学習する課題かを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    long: bool
        更新の回数を MAKING_UPDATES にするなら True. 公開のモデルを調整する課題は,
        初めから形になるので含めない
    """
    long = makes_new(reading) and not (
        ready_names(reading) or tunes_public(reading)
    )

    return long


def usual_batch(problem: dict, reading: Reading) -> int:
    """
    モデルの計算が軽いときの, 1 回に渡す件数を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    reading: Reading
        読んだ行

    Returns
    ----------
    count: int
        件数
    """
    count = TUNED_BATCH if tunes_public(reading) else (
        GRAPH_BATCH_SIZE if content_kind_of(problem) == "graph"
        else BATCH_SIZE
    )

    return count


def limited_batch(
    problem: dict, reading: Reading, fixed: bool = False
) -> Optional[Limit]:
    """
    モデルの計算がメモリを多く使うので, 少なくした 1 回の件数を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    reading: Reading
        読んだ行
    fixed: bool = False
        公開のモデルの計算と, 大きさを数で書いたモデルの計算だけを見るか (1 件のデー
        タがどんなに小さくても超えない件数になる)

    Returns
    ----------
    limit: Optional[Limit]
        件数と, そう決めたモデル. ほかの課題と同じでよいか, 1 件ずつ渡さない課題
        なら None
    """
    if not data_traits(problem) or takes_all_rows(problem, reading) or (
        ready_names(reading)
    ):
        return None
    usual = usual_batch(problem, reading)
    limits = [batch_limit(reading, data_traits(problem), usual),
              amount_limit(problem, reading, usual, fixed)]
    limit = min((item for item in limits if item is not None), default=None)

    return limit


def batch_room(problem: dict, reading: Reading) -> Optional[dict[str, int]]:
    """
    学習の始めに, データの大きさから件数を決め直すときの, 量の上限を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    reading: Reading
        読んだ行

    Returns
    ----------
    rooms: Optional[dict[str, int]]
        amount_room の結果 (件数を決めて変えない, 言語モデルの課題では None)
    """
    rooms = None if ready_names(reading) else amount_room(problem, reading)

    return rooms


def compose_text(
    problem: dict, experiment: str, requires: str, count: Optional[int] = None
) -> str:
    """
    config の基準を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定
    experiment: str
        実験の名前
    requires: str
        一番上の requires の行 (skeleton.requires_text)
    count: Optional[int] = None
        入れたデータの件数 (分からなければ None)

    Returns
    ----------
    text: str
        configs/default/train.yaml の中身
    """
    reading = read_composed(problem)
    rows, names = network_rows(problem, reading), used_data(problem, reading)
    batched = bool(names) and not takes_all_rows(problem, reading)
    kind = content_kind_of(problem)

    # 点と更新の回数は, 使うものだけ
    law = reading.law is not None
    searched = is_searched(reading) or law
    fewer = point_counts(problem, reading)
    texts = SIZES if not fewer else {
        **SIZES, "points": FEWER_POINTS.substitute(fewer._asdict())
    }
    sizes = "".join(text for name, text in texts.items() if (
        reading.places if name == "points" else not (batched or searched)
    ))
    if searched and not law:
        search = search_config(reading)
        sizes += SEARCH_BUDGET if isinstance(search, dict) else (
            SEARCH_SIZE.substitute(change="search: true を消して, " if search
                                   else "")
        )
    if reading.calculated:
        sizes = DRAWN_POINTS if reading.places else ""

    # 画像などを読まないモデルは小さく, CPU の方が速い
    large = any(len(port.get("shape", [0, 0])) > 1 for row in rows.values()
                for part in ("inputs", "outputs")
                for port in row.get(part, {}).values())
    ready, public = bool(ready_names(reading)), bool(public_names(reading))
    tuned = tunes_public(reading)
    limit = limited_batch(problem, reading)
    size = limit.count if limit else usual_batch(problem, reading)
    networks = "" if not rows else (
        "\n# モデルごとの, 受け取るものと出すものの形. spec の場所に定義が無ければ,"
        "\n# 学習するときにこの形から書く. 後から変えるときは, 定義を直すか, ここを"
        "直してから\n# 定義を消す\n" + (
            "# 既製のモデルは, pretrained に書いた名前の重みを読む\n"
            if ready else ""
        ) + (PUBLIC_NOTE if public else "") + (FED_NOTE if any(
            "formula" in port for row in rows.values()
            for part in ("inputs", "outputs")
            for port in row.get(part, {}).values()
        ) else "") + compose_yaml("networks", rows)
    )
    marks = part_settings(data_traits(problem), names) if (
        is_single_graph(problem)
    ) else []
    near = {} if kind not in CONTENT_NAMES else used_rows(reading, names)
    read = source_names(near, names)
    lined = bool(reading.graph) and bool(bundled_uses(problem, reading))
    data = "" if not names else (
        "\n# データの分析の段階が書き出したデータセット. names は, 式で使う名前か"
        "ら, データの\n# 中の名前" + (
            " (列)" if kind not in CONTENT_NAMES
            else " (頂点と辺とグラフの値)" if kind == "graph"
            else f" (x は 1 件の中身, {beside_name(problem)}. の後ろは表の列)"
            if beside_columns(problem, read)
            else " (x は 1 件の中身, ほかは組にした配列か文の列)"
            if paired_names(problem, read) or reading.encoded
            else " (x は 1 件の中身, y は正解)"
        ) + ("" if not near else (
            ".\n# of と rows のある名前は, 同じ回の前後の行の値 (of は元の値, "
            "rows は並べる行が\n# どの件かの列). place は, 行がどの件かの列"
        )) + (
            ".\n# tables は, 名前が何の表の 1 行ごとの値か (番号は, 指す表の名"
            "前も points_to に)" if lined else ""
        ) + "\n"
        + compose_yaml("data", {
            "dataset": COMPOSE_DATASET,
            **({"batch_size": LANGUAGE_BATCH if ready
                else size}
               if batched and not law else {}),
            "names": data_names(problem, written_order(
                reading, read_shapes(problem, reading), names
            )),
            **({"tables": row_tables(data_traits(problem), names)}
               if lined else {}),
            **({"place": place_column(problem)} if near else {}),
            **({"parts": marks} if marks else {})
        })
        + ("" if not reading.measured else (
            "  # networks の大きさを決めた, 入れたデータの 1 件の形. 書き出したデ"
            "ータセットと\n  # 違うために式を計算できなければ, 学習の始めに伝える"
            "\n" + textwrap.indent(
                compose_yaml("shapes", reading.measured), "  "
            )
        ))
    )
    making, last = is_long(reading), keeps_last(problem, reading)
    if limit:
        told = (WHOLE_BATCH if limit.whole else BATCH_LINES).substitute(
            model=limit.model
        ) + (
            FEW_LINES.substitute(ways=limit.ways.replace("、", ", "))
            if limit.count <= FEW else ""
        )
        data = data.replace("  batch_size:", told + "  batch_size:")
    rooms = batch_room(problem, reading)
    if rooms is not None:
        data = data.replace("  names:", ROOM_LINE.substitute(
            room=textwrap.indent(
                compose_yaml("batch_room", rooms), "  "
            ).rstrip("\n")
        ) + "  names:", 1)
        light = amount_room(problem, reading, QUICK)
        if light:
            data = data.replace("  names:", LIGHT_LINE.substitute(
                kept=KEPT_ITEMS, light=textwrap.indent(
                    compose_yaml("batch_light", light), "  "
                ).rstrip("\n")
            ) + "  names:", 1)
    updates = MAKING_UPDATES if making else (
        UPDATES if rows else SEARCH_UPDATES
    )
    given = count is not None or written_split(problem)
    count = train_count(problem, count)
    known = count if names and given else None
    epochs = SEARCH_EPOCHS if searched else updates // STEPS
    if batched and not law:
        epochs = epoch_count(
            count, LANGUAGE_UPDATES, LANGUAGE_BATCH * GATHERED, LANGUAGE_EPOCHS
        ) if ready else epoch_count(
            count, TUNED_UPDATES, size, TUNED_EPOCHS
        ) if tuned else epoch_count(
            count, MAKING_UPDATES if making else UPDATES, size
        )
    guided = has_numbers_rate(problem, reading)
    note, guide = rate_lines(known, bool(names)) if guided else ("", "")
    text = CONFIG.substitute(
        requires=requires, experiment=json.dumps(experiment,
                                                 ensure_ascii=False),
        device="" if large or ready or public or (
            active_value(problem, "ml.gpu")
        ) else (
            "  # 小さな計算は CPU の方が速い (GPU を使うなら cuda か mps)\n"
            "  device: cpu\n"
        ),
        optimizer="" if searched or (
            reading.calculated
        ) else OPTIMIZER.substitute(
            lr=language_rate(reading) if ready or tuned
            else numbers_guide(known).rate if guided
            else MODEL_RATE if rows else FOUND_RATE,
            betas=BETAS_LINES if forgets_fast(reading) else "",
            note=note, guide=guide
        ),
        epochs=1 if reading.calculated else epochs,
        length="学ぶものが無いので, 書いた計算を 1 回だけ行う"
        if reading.calculated else
        "進み具合を記録する回数. 変えても, 試す式の数は変わらない" if law
        else "学習の長さ (学習用のデータを 1 回使い切るまでが 1 エポック)"
        if batched
        else "進み具合を記録する回数. 変えても, 試す回数は変わらない" if searched
        else "学習の長さ (更新の回数は epochs × compose.steps)",
        making="" if not making else (
            MAKING_LINES + (MOST_LINE if batched else "")
        ),
        weighing=weighing_text(reading, names) + (
            rate_text(reading) if has_own_rate(reading)
            else STARTS_LINE + f"{starts_time(reading)}\n"
            if can_restart(reading) else ""
        ) + (SPREAD_NOTE if reading.spread else ""),
        compose=compose_yaml("compose", compose_config(
            reading, can_restart(reading)
        )),
        sizes=sizes, networks=networks, data=data,
        trainer=(LAST_LINES if last else "") + (
            TRAINER_LINES if ready else TUNED_LINES if tuned
            else STOP_LINES if can_stop_early(reading, batched) else ""
        ),
        language=language_config(reading),
        hints=MAKING_HINTS.substitute(
            most=MOST_EPOCHS if batched else "",
            last=f"\\\n      {LAST_HINT}" if last else ""
        ) if making else LAST_HINTS.substitute(
            last=LAST_HINT
        ) if last else ""
    )

    return text


def data_names(problem: dict, names: list[str]) -> dict[str, Any]:
    """
    式で使うデータの名前から, データの中の名前を引く表を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定
    names: list[str]
        式で使うデータの名前

    Returns
    ----------
    places: dict[str, Any]
        表なら列の名前 (何行かの値を並べた名前では, 列の並び), 1 件の中身で学ぶデ
        ータなら x (中身) か y (正解. 組にした配列に y があれば target) か, 組に
        した配列と文の列の材料の名前か, beside_name と「.」の後ろに付けた, 一緒
        に置いた表の列の名前 (何列かをまとめた名前では, その並び). 1 件の中身で
        学ぶデータの, 前後の行の値に付けた名前では, of (元の値の, データの中の名
        前) と rows (並べる行がどの件かの列の並び). グラフなら, 書き出した値の名
        前
    """
    letters = letter_materials(problem, read_composed(problem), names)
    if content_kind_of(problem) == "graph":
        # 学習用などの印は, 学習のコードが data.parts から作る
        traits = data_traits(problem)
        places = {name: traits.get(name, {}).get("array", name)
                  for name in names if "part" not in traits.get(name, {})}
    elif content_kind_of(problem) in CONTENT_NAMES:
        near = used_rows(read_composed(problem), names)
        read = source_names(near, names)
        paired = paired_names(problem, read) | {
            name: placed[0] if len(placed) == 1 else placed
            for name, columns in beside_columns(problem, read).items()
            for placed in [[f"{beside_name(problem)}.{column}"
                            for column in columns]]
        } | {name: item["name"] for name, item in letters.items()}
        # 組にした配列に y という名前のものがあれば, 正解は target
        given = paired_names(problem, list(data_traits(problem))).values()
        truth = TARGET_NAME if "y" in given else "y"
        places = {name: paired.get(name, truth if name == TARGET_NAME else "x")
                  for name in read}
        place = place_column(problem)
        places = {name: places[name] if name not in near else {
            "of": places[near[name]["data"]],
            "rows": offset_columns(place, near[name]["offsets"])
        } for name in names}
    else:
        columns, reading = data_columns(problem), read_composed(problem)
        made = row_places(used_rows(reading, names), columns)
        places = {
            name: letters[name]["name"] if name in letters
            else made.get(name, columns.get(name)) for name in names
        }

    return places


def compose_readme(problem: dict) -> str:
    """
    書いた式から組み立てたプロジェクトの README を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    text: str
        Markdown の文書
    """
    # 大きい写真を縮めるか細かい格子を粗くする課題では, その後の大きさで決めたモデル
    # と件数を伝える
    shrunk = fitted_problem(problem)
    reading = read_composed(shrunk)
    rows, names = network_rows(shrunk, reading), used_data(shrunk, reading)
    lines = [f"# {problem.get('name', '')}", "",
             "ML-Quest で問題 (`problem.yaml`) から書き出した, ML-Found の学習"
             "のプロジェクト. 雛形は使わず, 問題に書いた式から学習のコードを組"
             "み立てた.", "", "## 課題から行動まで", ""]
    lines += [f"- {sentence}" for sentence in describe(problem)]

    # 書いた行をそのまま
    titles = dict(zip(FIELDS, ("式で使うもの", "小さくするものと, 守る条件",
                               "結果の確認に使う値", "学習の後に使う値")))
    lines += ["", "## 書いた式", ""]
    for field, title in titles.items():
        written = active_value(problem, COMPOSE_KEYS[field])
        if isinstance(written, str) and written.strip():
            lines += [f"{title}:", "", "```text",
                      *written.strip().splitlines(), "```", ""]

    lines += ["## 次にすること", "", *step_lines(problem)]
    whole = bool(names) and takes_all_rows(problem, reading)
    tell = calculated_results if reading.calculated else result_lines
    bundles = BUNDLES_RESULT if bundled_uses(problem, reading) else (
        UNBUNDLED_RESULT if unbundled_lines(problem, reading) else ""
    )
    sounded = content_kind_of(problem) == SOUND or (
        SOUND in mixed_files(problem, source_names(rows, names)).values()
    )
    lines += ["", "## 結果のどこを見るか", "",
              *tell(reading, whole, bundles, sounded)]
    lines += merge_lines(reading)
    lines += ["", "## 直すときに変える所", "",
              *change_lines(reading, rows, names, bool(names) and not whole,
                            has_numbers_rate(shrunk, reading)),
              *([LAST_CHANGE] if keeps_last(shrunk, reading) else [])]
    limit = limited_batch(shrunk, reading)
    if limit and limit.count <= FEW:
        lines.append(
            f"- 1 回に渡す件数: `data.batch_size`. {FEW_NOTE}. "
            f"{limit.ways.replace('、', ', ')}と, 件数を増やせる"
        )
    text = "\n".join(lines) + "\n"

    return text


def compose_steps(problem: dict) -> list[dict]:
    """
    書き出した後にすることを, 順に返す関数

    README と画面 (skeleton.next_steps) が同じ手順を伝えるように, どちらもこ
    の並びから作る

    Parameters
    ----------
    problem: dict
        問題の設定 (式に直す所の無いもの)

    Returns
    ----------
    steps: list[dict]
        手順ごとの stage (後ろの段階. stage_needs のキー), text (画面の文.
        ファイルの名前とコマンドは ` で囲む), optional (しなくても次に進めるか)
    """
    # 大きい写真を縮めるか細かい格子を粗くする課題では, その後の大きさで決めたモデル
    # と件数を伝える
    shrunk = fitted_problem(problem)
    reading = read_composed(shrunk)
    rows, names = network_rows(shrunk, reading), used_data(shrunk, reading)
    divides = not takes_all_rows(problem, reading)
    steps = []
    if names and content_kind_of(problem) == "graph":
        steps.append({"stage": "data", "optional": False,
                      "text": graph_step(problem, divides)})
    elif names:
        # 画像や音声と組にしたものと, データの形から決めたモデルの大きさ
        read = source_names({} if content_kind_of(problem) is None
                            else reading.rows, names)
        added = materials_text(problem, read)
        numbered = numbers_text(problem, reading, names)
        mixed, fit = mixed_files(problem, read), item_fit(problem)
        fitted = fitted_items(problem)
        fitting = ("" if fit is None else items_text(problem, fit)) + (
            fitting_text(
                reading, [name for name in read if name not in mixed],
                paired_files(problem, read), fit is not None
            )
        ) + partners_text(fitted, reading, read) + photos_text(fitted) + (
            grids_text(problem)
        )
        tokens = tokens_text(reading, names)
        moved = movable_shapes(problem, reading)
        sizes = "、".join(f"`{name}` は {size_text(shape)}"
                         for name, shape in moved.items())
        sized = (
            f"モデルの大きさは、入れたデータの 1 件の形 ({sizes}) から決めてあり"
            f"ます。{RESIZE_HINT}"
        ) if sizes else ""
        divided = dividing_text(problem) if divides else (
            "表の行を組ごとにまとめるか、決まった順に使う式があるので、分割も並"
            "べ替えもしないでください。"
        )
        split = divided + language_split(
            reading, bool(written_split(problem))
        ) if reading.sequences else (
            f"{divided}見つける式は、ここで書き出した値の式になります。元の単位"
            "のまま使うなら、「標準化」の手順は足さないでください。"
            if reading.law and divides else
            "ほかの行の値も使う式なので、分割も並べ替えもしないでください。見つ"
            "ける式は、ここで書き出した値の式になります。元の単位のまま使うなら"
            "、「標準化」の手順は足さないでください。" if reading.law else
            f"{divided}式は、ここで書き出した値で計算します。モデルの出力の目標"
            "にする値が 0 から大きく離れているなら、「標準化」の手順を足してくだ"
            "さい。" if rows else
            "全ての行を元の順のまま使うので、分割も並べ替えもしないでください。"
            "式は、ここで書き出した値で計算します。" if reading.calculated else
            "全ての行を使って答えを決めるので、分割しないでください。式は、ここ"
            "で書き出した値で計算します。"
        )
        steps.append({
            "stage": "data", "optional": False,
            "text": "入れたデータを、書き出したプロジェクトの "
                    f"`{COMPOSE_DATASET}` に書き出してください。タスクは"
                    f"「{TASK_NAMES['none']}」にしてください。目的変数は要りま"
                    f"せん。{added}{numbered}{fitting}{tokens}{split}{sized}"
        })
    # 既製のモデルだけなら, モデルの段階ですることは無い
    kept = kept_text(reading)
    if any("spec" in row and "pretrained" not in row for row in rows.values()):
        steps.append({"stage": "model", "optional": True,
                      "text": kept + model_step(rows)})
        kept = ""
    limits = split_terms(reading)[1]
    limit = limited_batch(shrunk, reading)
    fewer = point_counts(shrunk, reading)
    points = "" if not fewer else POINTS_STEP.substitute(fewer._asdict())
    steps.append({
        "stage": "train", "optional": False,
        "text": f"{kept}学習・評価の段階で学習を始めてください (端末なら、書き"
                "出したプロジェクトで `python train.py` を実行します)。学習を"
                "始める前に全ての式を 1 回計算し、直す所があれば、その式の名前"
                "と直し方を示して止まります。終わったら、同じ段階で結果を見てく"
                "ださい。" + (
                    CALCULATED_STEP if reading.calculated else
                    LAW_STEP if reading.law else
                    "守る条件があるので、最も大きく破った量を先に確認してくださ"
                    "い。" if limits else ""
                ) + (MAKING_STEP.substitute(
                    most=MOST_EPOCHS if names and divides else ""
                ) if is_long(reading) else "") + (
                    "" if not limit else (
                        WHOLE_STEP if limit.whole else BATCH_STEP
                    ).substitute(
                        model=limit.model, count=limit.count,
                        change=FEWER_CHANGE if limit.count > 1
                        else SMALLER_CHANGE.substitute(ways=limit.ways)
                    )
                ) + points
    })
    usable = bundled_uses(problem, reading)
    if usable:
        # 求めた値も答えの問題は, 推論の画面に答えの表も並ぶ
        solved = reading.unknowns and not reading.models
        steps.append({
            "stage": "infer", "optional": False,
            "text": f"{'計算' if reading.calculated else '学習'}が終わると、"
                    f"学習の後に使う値 ({'、'.join(usable)}) ごとに、推論パッ"
                    "ケージができます。推論の段階で開くと、同じ式で計算し直せます。渡"
                    "すもの (新しいデータ、測った値、座標、作る件数) は、推論パ"
                    "ッケージの画面で確認してください。" + (
                        "グラフの値を使うものには、新しいグラフの頂点の表と辺の表"
                        "を、学習に使った表と同じ列の名前で渡します。"
                        if reading.graph else ""
                    ) + (
                        "求めた値そのものは、推論の段階の「答え」の表で受け取れ"
                        "ます。" if solved else ""
                    )
        })

    writers = writing_names(reading)
    if writers:
        steps.append({
            "stage": "infer", "optional": False,
            "text": f"学習が終わると、調整した言語モデル ({'、'.join(writers)}) "
                    "の推論パッケージができます。推論の段階で開いて、新しい文か、"
                    "文の列のある表を渡すと、学習したとおりに続きの文 (問いへの"
                    "答えなど) を書きます。"
        })

    return steps


def numbers_text(problem: dict, reading: Reading, names: list[str]) -> str:
    """
    式で使う文字の列を, 種類ごとの番号に直すことを伝える文を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定
    reading: Reading
        読んだ行
    names: list[str]
        式で使うデータの名前

    Returns
    ----------
    text: str
        画面の文 (文字の列を使わなければ空)
    """
    traits = data_traits(problem)
    text = "".join(
        f"文字の列 `{traits[name]['column']}` は、「ラベルエンコード」の手順で、"
        f"種類ごとの番号 ({kinds_text(reading.kinds[name])}) に直してください。"
        for name in source_names(reading.rows, names) if name in reading.kinds
    )

    return text


def graph_step(problem: dict, divides: bool) -> str:
    """
    グラフのデータで, データの分析の段階ですることの文を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (グラフのデータのもの)
    divides: bool
        データを分けるか (分けなければ, 全てのグラフを使って答えを決める)

    Returns
    ----------
    text: str
        画面の文
    """
    single = is_single_graph(problem)
    unit = "グラフが 1 枚だけなので、1 件にするものは「分けない」にし" if (
        single
    ) else "グラフの 1 枚を 1 件にし"
    split = "" if single else (
        dividing_text(problem) if divides else
        "全てのグラフを使って答えを決めるので、分け方は「全て学習用」にしてくだ"
        "さい。"
    )
    text = (
        f"入れたデータを、書き出したプロジェクトの `{COMPOSE_DATASET}` に書き出し"
        f"てください。{unit}、式で使う列だけを書き出します。"
        f"{split}式は、ここで書き出した値で計算します。グラフのデータでは、「標"
        "準化」などの手順をまだ使えません。値が 0 から大きく離れているなら、式の"
        "中で「x / 1000」のように割ってください。"
    )

    return text


def model_step(rows: dict[str, dict]) -> str:
    """
    モデルの作成・選定の段階ですることの文を作る関数

    書き出した時点で定義があるモデルと, 初めて学習するときに書くモデルを分け
    て伝える. 定義の無いモデルも, 学習の前に新しく作って保存できる. 問題を選
    ぶと開くのは, 問題の設定に記録した, 初めに書いたモデルの定義だけ

    Parameters
    ----------
    rows: dict[str, dict]
        config の networks (既製でない, 定義を持つモデルが 1 つ以上)

    Returns
    ----------
    text: str
        画面の文
    """
    # 特徴を取り出す公開のモデルの扱いは, 別の文 (kept_text) で伝える
    loaded = "、".join(f"`{row['spec']}`" for row in rows.values()
                      if "pretrained" in row and "reads" not in row)
    own = [row for row in rows.values()
           if "spec" in row and "pretrained" not in row]
    ready, later = (
        "、".join(f"`{row['spec']}`" for row in own
                 if waits_training(row) == waits)
        for waits in (False, True)
    )
    first, *others = own
    names = "、".join(f"`{Path(row['spec']).stem}`" for row in others)
    waits = waits_training(first)
    text = "".join([
        f"既製のモデル ({loaded}) は、既製の重みを読んで学習します。"
        if loaded else "",
        f"何もしなければ、標準の定義 ({ready}) で学習します。定義のファイルが無"
        "ければ、初めて学習するときに自動で書きます。" if ready else "",
        f"標準の定義 ({later}) は、初めて学習するときに自動で書きます。"
        if later else "",
        "層の数や幅を変えるなら、モデルの作成・選定の段階でこの問題を選んでく"
        "ださい。", "学習した後なら、" if waits else "",
        f"定義 (`{first['spec']}`) が開くので、直してから「学習のプロジェクトに"
        "保存」で同じ場所に保存してください。",
        "学習の前に変えるなら、新しい定義を作り、同じように保存してください。"
        if waits else "",
        f"ほかのモデル ({names}) を変えるなら、新しい定義を作り、保存するとき"
        "に「models/ の下の名前」に"
        + ("、変えるモデルの名前を" if len(others) > 1 else f" {names} と")
        + "書いてください。" if others else "",
        "定義のファイルを直接直しても構いません。" if ready else ""
    ])

    return text


def waits_training(row: dict) -> bool:
    """
    モデルの定義を, 書き出すときでなく初めて学習するときに書くかを返す関数

    Parameters
    ----------
    row: dict
        config の networks の 1 行 (network_rows)

    Returns
    ----------
    waits: bool
        形がデータで決まるなら True
    """
    waits = any(
        {"data", "formula"} & set(port) for part in ("inputs", "outputs")
        for port in row.get(part, {}).values()
    )

    return waits


def step_lines(problem: dict) -> list[str]:
    """
    README の「次にすること」の行を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    lines: list[str]
        番号を付けた行
    """
    lines, none = [], f"「{TASK_NAMES['none']}」"
    for index, step in enumerate(compose_steps(problem), 1):
        stage, library = STEP_STAGES[step["stage"]]
        note = ". 任意" if step["optional"] else ""
        # README は文書の句読点にして, レシピに書く名前も添える
        text = step["text"].replace("、", ", ").replace("。", ". ").strip()
        text = text.replace(none, f"{none} (`task: none`) ")
        lines.append(f"{index}. **{stage}** ({library}{note}): {text}")

    return lines


def is_search(reading: Reading) -> bool:
    """
    結果を, 無作為に試した解と比べる課題かを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    search: bool
        求める値だけを, 1 つの合計で決める課題か. モデルか座標がある課題と,
        式ごとに動かすものを分けた課題では, 学習する前の状態と比べる
    """
    search = bool(reading.unknowns) and not (
        reading.networks or reading.places
        or any("moves" in term for term in reading.terms.values())
    )

    return search


def result_lines(
    reading: Reading, whole: bool, bundles: str, sounded: bool = False
) -> list[str]:
    """
    README の「結果のどこを見るか」の行を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    whole: bool
        データを使い, 分割しないか
    bundles: str
        推論パッケージの行 (書くことが無ければ空)
    sounded: bool = False
        音のデータを使うか

    Returns
    ----------
    lines: list[str]
        箇条書きの行
    """
    rival = LAW_RIVAL if reading.law else (
        TRIAL_RIVAL if is_search(reading) else START_RIVAL
    )
    single = is_one_network(reading.graph)
    lines = ["結果は `outputs/<実験の名前>/<日付>/<時刻>/` に残り, 学習・評価の"
             "段階の画面で見られる. どの値にも, 比べる相手 "
             f"({rival}) の値を並べる.", "",
             "- `terms`: 式ごとの値" + (
                 ". 守る条件は, 破った量の 2 乗の平均と, 最も大きく破った量 ("
                 "`worst`). 0 に近いほど守れている. 条件を破ったままの答えは使"
                 "えないので, 学習の終わりに端末に出る「最も大きく破った量」を"
                 "先に確かめる" if split_terms(reading)[1] and (
                     reading.law is None
                 ) else ""
             )]
    if reading.law:
        lines += law_results(reading.law)
    if reading.measures:
        lines.append("- `measures`: 結果の確認に使う値. 既知の値を書いた行は, "
                     "その値 (`_known`) も並ぶ. " + (
                         "" if reading.law else
                         "課題が解けたかは, まずここを見る. "
                     ) + "比べる相手との良し悪しが分かるのは, 「小さいほど"
                     "良い」か「大きいほど良い」と書いた値だけ")
    if any(PROGRESS in formula_names(parse_formula(
        text, reading.models, mixed=True
    )) for text in formula_texts(reading)):
        lines.append(f"- `{PROGRESS}` を使う式: 残る値は, `{PROGRESS}` を 1 と"
                     "して計算したもの. 学習の途中に端末に出る学習用の値は, そ"
                     f"の時点の `{PROGRESS}` で計算するので, 比べられない")
    if reading.uses:
        shown = ", ".join(f"`{name}`" for name in reading.uses)
        rows = "全ての頂点と辺" if single else (
            "全ての行" if whole else "テスト用のデータ"
        )
        lines.append(f"- 学習の後に使う値 ({shown}): 「見本」の `use_1` から順"
                     f"に, {rows}で計算した画像, 線の図, 表が並ぶ. 図は始め"
                     f"の 4 件まで, {listed_text(reading)}" + (
                         ". 立体は, 斜め上から見た図と, CAD や 3D プリンターの"
                         "ソフトで開ける STL のファイル (名前の最後が `_stl`)"
                         if any("surface" in item
                                for item in reading.uses.values()) else ""
                     ) + (
                         ". 平面の形は, 輪郭の図と, CAD で開ける DXF (図面) のフ"
                         "ァイル (名前の最後が `_dxf`). 図面は座標の 1 を 1 mm "
                         "とみなしている"
                         if any("outline" in item
                                for item in reading.uses.values()) else ""
                     ) + (
                         ". 道は, 縦横の比をそろえた道の形の図でも残る (名前に "
                         "`_path` が付く). 丸が始めの点, 四角が終わりの点"
                         if any("path" in item
                                for item in reading.uses.values()) else ""
                     ) + sound_text(reading, sounded))
    if bundles:
        lines.append(bundles)
    labeled = any(key in item for item in reading.unknowns.values()
                  for key in ("rows", "columns", "names"))
    if reading.unknowns:
        numbered = any(searched_kind(item) in ("order", "choice")
                       for item in reading.unknowns.values())
        lines.append("- `solution`: 求めた値 (全ての値は `solution.json`)" + (
            ". 順番と選択の値は, 0 から数えた番号" + (
                ". 名前を付けたものは, 横に名前が並ぶ" if any(
                    "names" in item for item in reading.unknowns.values()
                ) else ""
            ) if numbered else ""
        ))
        if labeled:
            lines.append("- `solution_<名前>`: 行, 列, 番号が指すもののどれかに"
                         "名前を付けた求める値の表. 「見本」から CSV を保存でき"
                         "る")
    if starts_count(reading) > 1:
        lines.append("- `starts`: 始めの値の違う "
                     f"{starts_count(reading):,} 通りが, それぞれ着いた答えの値"
                     " (`total` は小さくする式の合計, `worst` は守る条件を最も"
                     "大きく破った量). `chosen` の行の答えを残した")
    if is_searched(reading):
        lines.append("- `search`: 試した回数 (`tried`), 小さくする式の合計 (`c"
                     "ost`), 守る条件を破った量 (`broken`). 残るのは試した中で"
                     "最も良い答えで, 最良とは限らない")
    called = {name for text in formula_texts(reading) for name in
              formula_names(parse_formula(text, reading.models, mixed=True))}
    held = [mark for marks in mark_groups(reading.graph).values()
            for part, mark in marks.items()
            if part != "train" and mark in called]
    if held:
        shown = ", ".join(f"`{mark}`" for mark in held)
        lines.append(f"- 確認に使う値のうち {shown} を使うもの: 学習に使ってい"
                     "ない答えで測った良さ. ほかの値は, 学習に使った答えにも合"
                     "わせて計算するので, 良く見えることがある")
    elif single:
        lines.append("- 1 枚のグラフの全ての頂点と辺を使って求めた値なので, ほ"
                     "かのグラフにも合うかは, この結果からは分からない")
    elif whole:
        lines.append("- データの全ての行を使って求めた値なので, 使っていない行"
                     "にも合うかは, この結果からは分からない")
    if reading.places and reading.models:
        lines.append("- `field_<モデルの名前>_<列の番号>`: 座標だけを受け取るモ"
                     "デルが学んだ値の図")
    if reading.loops:
        lines.append("- `path_<名前>`: 繰り返しで進めた量の, 回数ごとの値の曲線")

    # 図のファイルの名前は, 小文字にそろえても重ならない英数字だけなので, ほ
    # かの名前は番号に替わる
    numbered = [names for names in (
        reading.states, reading.models if reading.places else (),
        reading.unknowns if labeled else ()
    ) if len({name.lower() for name in names if name.isascii()}) < len(names)]
    if numbered:
        lines.append("- 日本語の名前と, 大文字と小文字だけが違う名前の図は, "
                     "`path_2` や `field_1_0` のように名前を番号に替えて保存"
                     "する. 元の名前は, 図の説明と列の名前に残る")
    lines += public_results(reading)
    if reading.sequences:
        lines += language_results(reading)
        return lines
    if reading.law:
        return lines

    lines += ["", "結果が良すぎるときは, 守る条件の書き忘れを疑う (例: 腕が 1 歩"
              "で障害物を飛び越えていて, ぶつからないことになっている)."]

    return lines


def calculated_results(
    reading: Reading, whole: bool, bundles: str, sounded: bool = False
) -> list[str]:
    """
    README の「結果のどこを見るか」の行を, 計算だけの課題で作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    whole: bool
        データを使うか
    bundles: str
        推論パッケージの行 (書くことが無ければ空)
    sounded: bool = False
        音のデータを使うか

    Returns
    ----------
    lines: list[str]
        箇条書きの行
    """
    lines = ["結果は `outputs/<実験の名前>/<日付>/<時刻>/` に残り, 学習・評価の"
             "段階の画面で見られる. 学ぶものが無いので, 学習の曲線と比べる相手は"
             "無い.", ""]
    if reading.measures:
        lines += [
            "- `measures`: 結果の確認に使う値. 既知の値を書いた行は, その値 (`"
            "_known`) も並ぶ",
            "- `calculated`: 書いた式と値. 乱数を使う計算では, 乱数を変えて 5 回"
            "計算した値の, 最も小さい値 (`lowest`), 最も大きい値 (`highest`), "
            "平均 (`mean`) も並ぶ"
        ]
    if reading.uses:
        shown = ", ".join(f"`{name}`" for name in reading.uses)
        lines.append(f"- 学習の後に使う値 ({shown}): 「見本」の `use_1` から順"
                     "に, 計算した画像, 線の図, 表が並ぶ"
                     + sound_text(reading, sounded))
    if bundles:
        lines.append(bundles)
    if reading.loops:
        lines.append("- `path_<名前>`: 繰り返しで進めた量の, 回数ごとの値の曲線")
    if whole:
        lines.append("- 入れたデータは, 分割せずに, 全ての行を元の順のまま渡す")

    return lines


def split_terms(reading: Reading) -> tuple[list[str], list[str]]:
    """
    式の名前を, 小さくする式と守る条件に分ける関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    goals: list[str]
        小さくする式
    limits: list[str]
        守る条件 (=, <=, >= のある式)
    """
    limits = [name for name, item in reading.terms.items()
              if relation_of(parse_formula(item["formula"], reading.models))]
    goals = [name for name in reading.terms if name not in limits]

    return goals, limits


def is_direct(reading: Reading) -> bool:
    """
    条件を守らせる強さを, ML-Found が自動で決める課題かを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    direct: bool
        モデルも座標も使わず, 値だけを求める課題か. 入れたデータは毎回全ての行
        を使うので, 条件が学習の間に変わらない. ほかの課題では, 書いた重みがそ
        のまま強さになる
    """
    direct = bool(reading.unknowns) and not (
        reading.networks or reading.places
    )

    return direct


def can_restart(reading: Reading) -> bool:
    """
    始めの値を何通りも試せる課題かを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    able: bool
        求める値だけで決まり, ML-Found が starts を受け取る課題か
    """
    able = bool(reading.unknowns) and not starts_fault(
        reading.unknowns, reading.models, reading.terms, reading.best,
        bool(reading.stepped or reading.tries)
    )

    return able


def direct_lines(reading: Reading) -> list[str]:
    """
    README の, 値だけを求める課題の重みの決め方の行を作る関数

    Parameters
    ----------
    reading: Reading
        守る条件のある, 読んだ行

    Returns
    ----------
    lines: list[str]
        箇条書きの行. 条件の重みを上げると, 残りの式が小さくなるのが遅くなる
        ので, 学習の長さと始めの値を試す数を先に変えるように書く
    """
    goals, _ = split_terms(reading)
    restart = can_restart(reading)
    more = "始めの値を試す数を増やす (増やし方は下)"
    lines = [
        "- 重み: `terms` の `weight`. 条件を守らせる強さは, 式と値の大きさを学"
        "習の前に測って自動で決める. 条件に `weight` は書かない. 大きな重みを"
        "書くと, 残りの式が十分に小さくならないことがある",
        *(["  - 小さくする式が 2 つ以上あるので, どれを優先するかは, その式ど"
           "うしの重みの比で決める"] if len(goals) > 1 else []),
        "  - 「最も大きく破った量」が, 許せる大きさを超えている: まず "
        "`trainer.epochs` を 3 倍にする. " + (
            f"まだ超えていれば, {more}. " if restart else ""
        ) + "それでも超えるなら, 条件どうしが同時に守れるかを見直す",
        *([f"  - 条件は守れているのに, 確認に使う値が良くない: {more}"]
          if goals and restart else []),
        "  - 比べる値がとても小さい条件 (`… >= 0.0003` など) も, そのまま書い"
        "てよい. 破った量も小さく出るので, 守れたかは `terms` の "
        "`worst_share` (比べる値の大きさに対する割合) で見る"
    ]

    return lines


def held_lines(reading: Reading, names: list[str]) -> list[str]:
    """
    README の, 条件の強さを学習しながら決める課題の, 重みの行を作る関数

    Parameters
    ----------
    reading: Reading
        小さくする式と守る条件を一緒に書いた, 読んだ行
    names: list[str]
        式が使うデータの名前

    Returns
    ----------
    lines: list[str]
        箇条書きの行. 自動で上がらない条件は, その課題にありえるものだけを書く
    """
    goals, _ = split_terms(reading)
    plain = [
        *(["1 件ごとにデータと等しくする条件 (測った値に合わせる式とみなす)"]
          if names else []),
        *(["互いに相手が動かすものを使う式の条件 (競わせるモデルなど)"]
          if any("moves" in item for item in reading.terms.values()) else [])
    ]
    lines = [
        "- 重み: 条件を守らせる強さは, `weight` を書かなければ, 学習しなが"
        "ら, 守れていない分だけ自動で上がる. どの条件の強さを自動で決めたかは,"
        " 学習のログと, 式ごとの結果 (`terms`) の説明に出る. `weight` を書いた"
        "条件は, 書いた重みのまま学習する",
        *([f"  - 自動では上がらない条件: {', '.join(plain)}"]
          if plain else []),
        *(["  - 小さくする式が 2 つ以上あるので, どれを優先するかは, その式ど"
           "うしの `weight` の比で決める"] if len(goals) > 1 else []),
        "  - 「最も大きく破った量」が, 許せる大きさを超えている: 条件に "
        "`weight` を書いていれば消し, `trainer.epochs` を 3 倍にする. それでも"
        "超える条件" + ("と, 自動では上がらない条件" if plain else "") + "には, "
        "`weight: 10` のように書き, 守れるまで 10 倍ずつ大きくする",
        "  - 条件は守れているのに, 確認に使う値が良くない: `trainer.epochs` を"
        " 3 倍にする",
        "  - 比べる値がとても小さい条件 (`… >= 0.0003` など) も, そのまま書い"
        "てよい. 破った量も小さく出るので, 守れたかは `terms` の "
        "`worst_share` (比べる値の大きさに対する割合) で見る"
    ]

    return lines


def weighing_text(reading: Reading, names: list[str]) -> str:
    """
    config に書く, 式の重みの説明を選ぶ関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    names: list[str]
        式が使うデータの名前

    Returns
    ----------
    text: str
        コメントの行
    """
    if is_held(reading) and not is_direct(reading):
        text = HELD_WEIGHING
    elif balanced_names(reading):
        text = BALANCED_WEIGHING
    else:
        text = PLAIN_WEIGHING

    return text


def rate_text(reading: Reading) -> str:
    """
    config に書く, 求める値だけの学習率の説明を作る関数

    Parameters
    ----------
    reading: Reading
        モデルと求める値を一緒に学習する, 読んだ行

    Returns
    ----------
    text: str
        コメントの行
    """
    each = any(item.get("each") for item in reading.unknowns.values())
    text = OWN_RATE + (EACH_RATE if each else "")

    return text


def balanced_lines(reading: Reading) -> list[str]:
    """
    README の, 条件どうしの重みを自動で決められる課題の, 重みの行を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    lines: list[str]
        箇条書きの行. 小さくする式との強さと, 不等式の重みは自動で決まらないの
        で, 使う課題にだけ決め方を書く
    """
    goals, limits = split_terms(reading)
    unequal = len(limits) > len(balanced_names(reading, written=True))
    lines = [
        "- 重み: = の条件どうしの重みは, 学習の前に自動で決まる. 決めた重みは,"
        " 学習のログと, 式ごとの結果 (`terms`) の説明に出る. どれか 1 つでも ="
        " の条件に `weight` を書くと, 自動では決まらない (書かない重みは 1)"
        if balanced_names(reading) else
        "- 重み: = の条件に `weight` を書いたので, 書いた重みで学習する. 条件"
        "が守れないか, 確認に使う値が良くなければ, まず = の条件の `weight` を"
        "全て消す. 消すと, 条件どうしの重みは学習の前に自動で決まる",
        "  - 「最も大きく破った量」が, 許せる大きさを超えている: " + (
            "小さくする式の `weight` を 1/10 にする. 守れるようになるまで続け"
            "る (小さくする式との強さは, 自動では決まらない)" if goals
            else "`trainer.epochs` を 3 倍にする"
        ),
        "  - 条件は守れているのに, 確認に使う値が良くない: `trainer.epochs` を"
        " 3 倍にする",
        *(["  - `<=` と `>=` の条件の重みは, 自動では決まらない. 守れなければ,"
           " その条件の `weight` を 10 倍にする", SMALL_LINE]
          if unequal else [])
    ]

    return lines


def weight_lines(reading: Reading, names: list[str]) -> list[str]:
    """
    README の, 式の重みの決め方の行を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    names: list[str]
        式が使うデータの名前

    Returns
    ----------
    lines: list[str]
        箇条書きの行. 小さくする式と守る条件のどちらを上げるかを, 学習の終わ
        りに出る値から選べるように書く
    """
    goals, limits = split_terms(reading)
    if is_searched(reading):
        # 試しながら探す課題では, 条件を守った答えを重みに関わらず先に選ぶ
        lines = ["- 重み: `terms` の `weight`. 小さくする式が 2 つ以上あるとき"
                 "に, どちらを優先するかを決める. 守る条件は, 重みに関わらず先"
                 "に守る"]
    elif limits and is_direct(reading):
        lines = direct_lines(reading)
    elif is_held(reading):
        lines = held_lines(reading, names)
    elif balanced_names(reading, written=True):
        lines = balanced_lines(reading)
    elif limits:
        lines = [
            "- 重み: `terms` の `weight`. 学習の終わりに端末に出る値を見て決め"
            "る",
            "  - 「最も大きく破った量」が, 許せる大きさを超えている: その条件"
            "の重みを 10 倍にする",
            *(["  - 条件は守れているのに, 確認に使う値が良くない: 小さくする式"
               "の重みを 10 倍にする. 値が変わらなくなるまで続ける. 条件の重み"
               "だけを上げると, 条件を守った所で止まる課題がある"]
              if goals else []),
            SMALL_LINE,
            *(["  - 上下する回数を書いた課題で, 条件は守れているのに, 確認に使う"
               "値が良くない: 始めや端の値を決める条件の重みを 10 倍にする. 値"
               "が良くならなくなるまで続ける. 何度も上下するモデルでは, 微分を"
               "含む式の値が大きく, ほかの条件が後回しになりやすい"]
              if reading.cycles else [])
        ]
    else:
        lines = ["- 重み: `terms` の `weight`. 小さくならない式があれば, その重"
                 "みを 10 倍にする"]

    return lines


def change_lines(
    reading: Reading, rows: dict, names: list[str], batched: bool,
    guided: bool
) -> list[str]:
    """
    README の「直すときに変える所」の行を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    rows: dict
        config の networks
    names: list[str]
        式が使うデータの名前
    batched: bool
        データを小分けに渡すか
    guided: bool
        組み立てたモデルを見て, 学習のコードが学習率を決め直すか

    Returns
    ----------
    lines: list[str]
        箇条書きの行
    """
    if reading.calculated:
        lines = [
            "変えるのは `configs/default/train.yaml`. 式を大きく変えるなら, 問題"
            "の設定で直して書き出し直す.", "",
            "- 式: `compose` の `measures` と `uses`, 途中の量は `values`",
            *(["- 範囲から引く点の数: `compose.check_points`. 値の幅が広いなら増"
               "やす"] if reading.places else [])
        ]
        return lines
    lines = ["変えるのは `configs/default/train.yaml`. 式を大きく変えるなら, 問"
             "題の設定で直して書き出し直す.", "",
             "- 式: `compose` の `terms` の `formula`",
             *([] if reading.law else weight_lines(reading, names))]
    if reading.law:
        lines += law_changes(reading.law)
    elif is_searched(reading):
        lines += [
            "- 試す回数: `compose` の `search` の `budget`. 条件を守れていない"
            "か, 無作為に試した答えより良くならなければ, `search` の表の `trie"
            "d` の 10 倍にする. 増やしても値が変わらなければ, 最良に近い",
            "- 乱数の種: `experiment.seed`. 種を変えて値が変わるなら, まだ最良"
            "には届いていない"
        ]
    else:
        lines += [
            "- 学習の長さ: `trainer.epochs`. 値がまだ下がっているなら増やす. 早"
            "く結果を見たいなら減らす",
            *(["  - 30 エポック続けて良くならなければ, 途中で終わる. 終わったエ"
               "ポックと, 答えに使った最も良いエポックは, 学習の終わりに端末の"
               "「Early Stopping」の行に出る. 最後まで続けるなら, `trainer.earl"
               "y_stopping.use` を false にする"]
              if can_stop_early(reading, batched) else []),
            "- 学習率: `optimizer.params.lr`. 値が途中で跳ねるなら小さく, ほと"
            "んど動かないなら大きくする" + (
                ". 求める値の学習率は別に, `compose` の `unknown_lr` で決める"
                if has_own_rate(reading) else RATE_CHANGE if guided else ""
            ),
            *(["- 勾配の大きさを覚える長さ: `optimizer.params.betas` の 2 つ目"
               ". 値がいつまでも揺れるなら, Adam の初めの値の 0.999 に戻す"]
              if forgets_fast(reading) else [])
        ]
    if reading.places:
        lines.append("- 範囲から引く点の数: `compose.points`. 細かい変化を捉え"
                     "られないなら増やす")
    fixed = [name for name in reading.places if name not in reading.cycles]
    if fixed and any(port.get("kind") == "coordinate" for row in rows.values()
                     for port in row.get("inputs", {}).values()):
        lines += [
            "- 値が上下する回数: 波や細かい模様のように, 座標の範囲の中で値が何"
            "度も上下するなら, およその回数を書く (山と谷の 1 組で 1 回). 書か"
            "ないと, 2 回以上上下する値はほとんど学べず, 学習を長くしても誤差が"
            "下がらない",
            f"  - 書く所は, 問題の設定の座標の行 (`{fixed[0]}: 0..1, 20 回上下`"
            " の形). 書き出し直さずに試すなら, `networks` のモデルが受け取る "
            f"`{fixed[0]}` に `cycles: 20` を足し, `models/` の定義を消す"
        ]
    lines += public_changes(reading)
    if reading.sequences:
        lines += language_changes(reading)
    if any("inputs" in row for row in rows.values()):
        lines.append("- モデルの形: `models/` の定義 (場所は `networks` の "
                     "`spec`). 定義を消し, `networks` の `width` と `depth` を"
                     "足すか変えると, 次の学習で定義を書き直す")
    waves = [name for name, row in rows.items() if any(
        "complex" in port for port in row.get("inputs", {}).values()
    )]
    if waves:
        lines.append(f"- 複素数: モデル {', '.join(waves)} は複素数のまま計算す"
                     "る. 学習に 3〜4 倍の時間がかかり, 課題によっては誤差も大"
                     "きくなる. 実部 `real(…)` と虚部 `imag(…)` を分けて渡す形"
                     "でも学習し, 確認に使う値を比べる")
    if reading.uses:
        # 1 件ごとに範囲の全ての点を計算する形の細かさは, 式の中の点の数で決まる
        items = [*reading.uses.values()]
        each = [item for item in items if item["formula"] in reading.ranged]
        placed = [item for item in items
                  if item not in each and "cell" not in item]
        lines.append("- 学習の後に使う値: `compose` の `uses`. 変えても, 学習の"
                     "結果は変わらない" + (
                         ". 立体の細かい所が消えたら, `surface` に軸 1 つを分け"
                         "る数 (true は 128, 最大 256) を書く"
                         if any("surface" in item for item in placed) else ""
                     ) + (
                         ". 輪郭の線が粗ければ, `outline` に軸 1 つを分ける数 ("
                         "true は 512, 最大 2048) を書く"
                         if any("outline" in item for item in placed) else ""
                     ) + (
                         ". 1 件ごとの立体と輪郭の細かさは, 式の中の点の数で決ま"
                         "る. 変えるときは, 名前の後の「細かさ」を書き直して, 課題"
                         "から作り直す"
                         if any(form_of(item) for item in each) else ""
                     ) + (
                         ". 配列から受け取る立体と輪郭の大きさは, `cell` に書い"
                         "た 1 マスの大きさで決まる. 物があるとみなす値は, 式の"
                         "数を変える"
                         if any("cell" in item for item in items) else ""
                     ))
    if reading.unknowns and not is_searched(reading):
        lines.append("- 始めの値: `experiment.seed`. 結果が始めの値で変わる課題"
                     "では, いくつか試して最も良いものを使う")
    if can_restart(reading):
        lines += restart_lines(reading)

    return lines


def starts_time(reading: Reading) -> str:
    """
    始めの値を試す数を増やすと, 学習の時間が何倍になるかの文を作る関数

    ML-Found は始めの値の違う組をまとめて計算し, できない式だけを 1 組ずつ計算
    する. 式の中で微分 d(…) を使う課題は, いつも 1 組ずつになる

    Parameters
    ----------
    reading: Reading
        始めの値を何通りも試せる, 読んだ行

    Returns
    ----------
    text: str
        config のコメントと README に書く文
    """
    sloped = any(
        isinstance(node, ast.Call) and node.func.id == "d"
        for text in formula_texts(reading)
        for node in ast.walk(parse_formula(text, reading.models, mixed=True))
    )
    text = f"{USUAL_STARTS} 通りにすると, 学習の時間は" + (
        f" {USUAL_STARTS} 倍ほどになる (試す数に比例して延びる)" if sloped
        else "多くの課題で 2〜5 倍になる. 計算の重い課題では, 10 倍を超えることも"
        "ある"
    )

    return text


def restart_lines(reading: Reading) -> list[str]:
    """
    README の, 始めの値を何通りも試す方法の行を作る関数

    Parameters
    ----------
    reading: Reading
        始めの値を何通りも試せる, 読んだ行

    Returns
    ----------
    lines: list[str]
        箇条書きの行. もう書いてあれば, 数を増やすかの決め方を書く
    """
    count, told = starts_count(reading), (
        "書き出し直さずに試すなら, `compose` の `starts` を "
    )
    if count == 1:
        name = next(name for name, item in reading.unknowns.items()
                    if not is_settled(item))
        lines = [
            "- 始めの値を試す数: 始め方で答えが変わる課題では, 問題の設定の「"
            f"{name}」の行に「, {starts_example()}」と書き足して書き出し直す. "
            f"始めの値の違う {USUAL_STARTS} 通りを同時に解いて, 最も良い答えを"
            f"残す. {told}{USUAL_STARTS} にする"
        ]
    else:
        more = more_starts(count)
        lines = [
            f"- 始めの値を試す数: 今は {count:,} 通りで, " + (
                "これより増やせない" if more == count else
                "結果の `starts` の表で, 残した答え (`chosen`) と同じ良さの行が"
                "ほかにほとんど無ければ増やす. 問題の設定の「"
                f"{next(iter(reading.starts))}」の行を「{starts_example(more)}"
                f"」に直して書き出し直す. {told}{more} にする"
            )
        ]
    lines.append(f"  - {starts_time(reading)}")

    return lines


def compose_files(
    problem: dict, experiment: str, requires: str, literal: Callable,
    count: Optional[int] = None
) -> dict[str, str]:
    """
    書き出すプロジェクトの, ファイルの中身を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定
    experiment: str
        実験の名前
    requires: str
        config の一番上の requires の行 (skeleton.requires_text)
    literal: Callable
        値を Python の式にする関数 (skeleton.literal)
    count: Optional[int] = None
        入れたデータの件数 (分からなければ None)

    Returns
    ----------
    files: dict[str, str]
        README.md, configs/default/train.yaml, train.py の中身
    """
    shrunk = fitted_problem(problem)
    files = {
        "README.md": compose_readme(problem),
        "configs/default/train.yaml": compose_text(shrunk, experiment,
                                                   requires, count),
        "train.py": compose_script(shrunk, literal)
    }

    return files


def write_models(problem: dict, path: Path) -> list[str]:
    """
    モデルごとの定義を, 書き出すプロジェクトに書く関数

    学習のスクリプトも, 定義が無ければ同じ形から書く. ここで書くのは, 学習す
    る前にモデルの作成の段階で開けるようにするため. 書かないのは, 同じ場所に
    定義が既にあるとき (手で直した定義を消さない. 既製のモデルの名前だけは新
    しくする), 形がデータで決まるとき, ML-ModelControl が入っていないとき

    Parameters
    ----------
    problem: dict
        問題の設定
    path: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    written: list[str]
        書いた定義の場所 (プロジェクトのディレクトリから)
    """
    shrunk = fitted_problem(problem)
    rows = network_rows(shrunk, read_composed(shrunk))
    written = [row["spec"] for row in rows.values()
               if "pretrained" in row and (path / row["spec"]).is_file()
               and rename_ready(path / row["spec"], row, path)]
    try:
        from ml_modelcontrol import default_spec, dump_spec
    except ImportError:
        return written
    for row in rows.values():
        if "copies" in row or waits_training(row) or (
            (path / row["spec"]).exists()
        ):
            continue
        if "pretrained" in row:
            dump_spec(ready_spec(row, path), path / row["spec"])
            written.append(row["spec"])
            continue
        settings = {key: row[key] for key in ("width", "depth") if key in row}
        dump_spec(default_spec(row["inputs"], row["outputs"], **settings),
                  path / row["spec"])
        written.append(row["spec"])

    return written
