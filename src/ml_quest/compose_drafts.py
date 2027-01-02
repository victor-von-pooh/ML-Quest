# 役割「式で組み立てる」の 4 つの欄に入れる式の例. 言語モデルの調整の例
# (compose_language_drafts), 方策を決める課題の例 (compose_motion_drafts), 次の時
# 刻の場を予測する課題の例 (compose_field_drafts), 1 件に 2 種類以上の配列を使う課題
# の例 (compose_set_drafts), 画像などと一緒に置いた表の列を求める課題の例
# (compose_beside_drafts), 写真から 3D の形を作る課題の例 (compose_cloud_drafts), 点
# ごとの値を求める課題の例 (compose_value_drafts) を同じ形で扱う. 問いの答えから決める
# ので, 問題の設定のモジュールを読まない
#
# データに合わせる例の測る値には, 差 0 や正解率 1 を最良の値として書かない. 実際のデータ
# では届かないので, 良くなった実験にも「届いていない」と伝えてしまうため
from typing import Mapping, Optional, Union

from ml_quest.compose_beside_drafts import (
    BESIDE_KIND, Beside, beside_draft
)
from ml_quest.compose_cloud_drafts import CLOUD_KIND, Clouds, cloud_draft
from ml_quest.compose_field_drafts import FIELD_KIND, Runs, field_draft
from ml_quest.compose_language_drafts import (
    Words, draft_of, drafted_kind
)
from ml_quest.compose_motion_drafts import (
    Columns, Pictures, motion_drafts
)
from ml_quest.compose_pair_drafts import PAIR_KIND, Pairs, pair_draft
from ml_quest.compose_set_drafts import SETS_KIND, Sets, set_draft
from ml_quest.compose_value_drafts import (
    VALUES_KIND, Values, values_draft
)


def example_of(
    kind: Optional[str], talks: Optional[Mapping[str, bool]] = None,
    columns: Union[Columns, Pictures, None] = None,
    runs: Optional[Runs] = None, sets: Optional[Sets] = None,
    beside: Optional[Beside] = None, clouds: Optional[Clouds] = None,
    values: Optional[Values] = None, words: Optional[Words] = None,
    pairs: Optional[Pairs] = None
) -> dict[str, str]:
    """
    例の名前から, 欄に入れる中身を返す関数

    kind のほかの引数は, その形のデータを使う例だけが読む

    Parameters
    ----------
    kind: Optional[str]
        例の名前
    talks: Optional[Mapping[str, bool]] = None
        データの, 会話の入った列の式で使う名前から, 途中からの会話だけが入って
        いるか
    columns: Union[Columns, Pictures, None] = None
        ロボットの実演の記録の列
    runs: Optional[Runs] = None
        計算ごとに並べた配列の名前
    sets: Optional[Sets] = None
        1 件にそろえた配列の名前と形
    beside: Optional[Beside] = None
        1 件の中身と一緒に置いた表の列の名前
    clouds: Optional[Clouds] = None
        写真と, 組にした点群の名前
    values: Optional[Values] = None
        点群と, 点ごとの値の名前と形
    words: Optional[Words] = None
        言語モデルに渡す文の列と, モデルの名前
    pairs: Optional[Pairs] = None
        組にした画像か音声の名前と形

    Returns
    ----------
    example: dict[str, str]
        欄の名前から例. 例の無い欄は入れず, 名前が無ければ空
    """
    if kind is None:
        return {}
    if kind == FIELD_KIND and runs is not None:
        return field_draft(runs)
    if kind == SETS_KIND and sets is not None:
        return set_draft(sets)
    if kind == BESIDE_KIND and beside is not None:
        return beside_draft(beside)
    if kind == CLOUD_KIND and clouds is not None:
        return cloud_draft(clouds)
    if kind == VALUES_KIND and values is not None:
        return values_draft(values)
    if kind == PAIR_KIND and pairs is not None:
        return pair_draft(pairs)
    drafts = motion_drafts(columns)
    example = dict(drafts[kind]) if kind in drafts else draft_of(
        kind, talks, words)

    return example


def placed_kind(
    fields: Mapping[str, Optional[str]],
    talks: Optional[Mapping[str, bool]] = None,
    columns: Union[Columns, Pictures, None] = None,
    runs: Optional[Runs] = None, sets: Optional[Sets] = None,
    beside: Optional[Beside] = None, clouds: Optional[Clouds] = None,
    values: Optional[Values] = None, words: Optional[Words] = None,
    pairs: Optional[Pairs] = None
) -> Optional[str]:
    """
    欄の今の中身が, 手を入れていない例かを返す関数

    Parameters
    ----------
    fields: Mapping[str, Optional[str]]
        欄の名前 (compose_lines の FIELDS) から, 今の答え
    talks: Optional[Mapping[str, bool]] = None
        データの, 会話の入った列の式で使う名前から, 途中からの会話だけが入って
        いるか
    columns: Union[Columns, Pictures, None] = None
        ロボットの実演の記録の列
    runs: Optional[Runs] = None
        計算ごとに並べた配列の名前
    sets: Optional[Sets] = None
        1 件にそろえた配列の名前と形
    beside: Optional[Beside] = None
        1 件の中身と一緒に置いた表の列の名前
    clouds: Optional[Clouds] = None
        写真と, 組にした点群の名前
    values: Optional[Values] = None
        点群と, 点ごとの値の名前と形
    words: Optional[Words] = None
        言語モデルに渡す文の列と, モデルの名前
    pairs: Optional[Pairs] = None
        組にした画像か音声の名前と形

    Returns
    ----------
    kind: Optional[str]
        例の名前 (例にある欄が 1 つでも違えば None)
    """
    written = {name: str(text or "").strip() for name, text in fields.items()}
    if runs is not None and written == field_draft(runs):
        return FIELD_KIND
    if sets is not None and written == set_draft(sets):
        return SETS_KIND
    if beside is not None and written == beside_draft(beside):
        return BESIDE_KIND
    if clouds is not None and written == cloud_draft(clouds):
        return CLOUD_KIND
    if values is not None and written == values_draft(values):
        return VALUES_KIND
    if pairs is not None and written == pair_draft(pairs):
        return PAIR_KIND
    kind = next((kind for kind, draft in motion_drafts(columns).items()
                 if written == draft), None)
    if kind is None:
        # 言語モデルの調整の例には, 調べたい値の欄が無い
        kind = drafted_kind({name: text for name, text in written.items()
                             if name != "uses"}, talks, words)

    return kind
