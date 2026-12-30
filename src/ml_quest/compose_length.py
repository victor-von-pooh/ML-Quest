# 役割「式で組み立てる」の課題の, 学習の長さ (1 回に渡す件数, エポック数, 更新の回数)
# を, データの件数と作るものから決める部分. 学習の設定と, かかる時間を伝える画面の文
# が, 同じ数を使う
import math
from typing import NamedTuple, Optional

from ml_quest.compose_batch import Limit, batch_limit
from ml_quest.compose_language import ready_names
from ml_quest.compose_language_skeleton import (
    GATHERED, LANGUAGE_BATCH, LANGUAGE_EPOCHS, LANGUAGE_UPDATES
)
from ml_quest.compose_lines import Reading
from ml_quest.compose_making import makes_new
from ml_quest.compose_photos import amount_limit
from ml_quest.compose_public_skeleton import (
    TUNED_BATCH, TUNED_EPOCHS, TUNED_UPDATES, tunes_public
)
from ml_quest.compose_role import data_traits, takes_all_rows, written_split
from ml_quest.problem import content_kind_of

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
# るときの学習用の割合, エポック数の下と上 (件数が多くても何度かは見せ, 少なくても
# 終わらなくならないように)
BATCH_SIZE = 64
GRAPH_BATCH_SIZE = 16
TRAIN_RATIO = 0.7
EPOCH_LIMITS = (20, 1000)


class Length(NamedTuple):
    # エポック数, 1 回に渡す件数, 学習が終わるまでの更新の回数
    epochs: int
    batch: int
    updates: int


def learning_length(
    problem: dict, reading: Reading, rows: Optional[int]
) -> Length:
    """
    データを何件かずつ渡す学習の, 長さを決める関数

    Parameters
    ----------
    problem: dict
        問題の設定 (下書きで写真を縮めるか格子を粗くする課題では, その後の大きさに
        したもの)
    reading: Reading
        読んだ行 (直す所の無いもの)
    rows: Optional[int]
        入れたデータの件数 (分からなければ None)

    Returns
    ----------
    length: Length
        エポック数と, 1 回に渡す件数と, 更新の回数
    """
    limit = limited_batch(problem, reading)
    batch = limit.count if limit else usual_batch(problem, reading)
    updates, limits = MAKING_UPDATES if is_long(reading) else UPDATES, (
        EPOCH_LIMITS
    )
    if ready_names(reading):
        updates, limits = LANGUAGE_UPDATES, LANGUAGE_EPOCHS
        batch = LANGUAGE_BATCH * GATHERED
    elif tunes_public(reading):
        updates, limits = TUNED_UPDATES, TUNED_EPOCHS
    count = train_count(problem, rows)
    epochs = epoch_count(count, updates, batch, limits)
    length = Length(epochs, batch, epochs * math.ceil(count / batch))

    return length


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
