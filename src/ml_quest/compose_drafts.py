# 役割「式で組み立てる」の 4 つの欄に入れる式の例. 言語モデルの調整の例
# (compose_language_drafts) と, 動き方を決める課題の例 (compose_motion_drafts) を
# 同じ形で扱う. 問いの答えから決めるので, 問題の設定のモジュールを読まない
from typing import Mapping, Optional, Union

from ml_quest.compose_language_drafts import draft_of, drafted_kind
from ml_quest.compose_motion_drafts import (
    Columns, Pictures, motion_drafts
)


def example_of(
    kind: Optional[str], talks: Optional[Mapping[str, bool]] = None,
    columns: Union[Columns, Pictures, None] = None
) -> dict[str, str]:
    """
    例の名前から, 欄に入れる中身を返す関数

    Parameters
    ----------
    kind: Optional[str]
        例の名前 (無ければ None)
    talks: Optional[Mapping[str, bool]] = None
        データの, 会話の入った列の式で使う名前から, 途中からの会話だけが入って
        いるか (言語モデルの調整の例だけが使う)
    columns: Union[Columns, Pictures, None] = None
        ロボットの実演の記録の列 (動き方を決める課題の例だけが使う)

    Returns
    ----------
    example: dict[str, str]
        欄の名前から, 例 (例の無い欄は入れない. 名前が無ければ空)
    """
    if kind is None:
        return {}
    drafts = motion_drafts(columns)
    example = dict(drafts[kind]) if kind in drafts else draft_of(kind, talks)

    return example


def placed_kind(
    fields: Mapping[str, Optional[str]],
    talks: Optional[Mapping[str, bool]] = None,
    columns: Union[Columns, Pictures, None] = None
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

    Returns
    ----------
    kind: Optional[str]
        例の名前 (例にある欄が 1 つでも違えば None)
    """
    written = {name: str(text or "").strip() for name, text in fields.items()}
    kind = next((kind for kind, draft in motion_drafts(columns).items()
                 if written == draft), None)
    if kind is None:
        # 言語モデルの調整の例には, 調べたい値の欄が無い
        kind = drafted_kind({name: text for name, text in written.items()
                             if name != "uses"}, talks)

    return kind
