# 入れたデータに書いてある, 学習用, 検証用, テスト用の分け方. 論文の結果と比べら
# れるように, 役割「式で組み立てる」のレシピの下書きは, 無作為に分けずにこの分け
# 方を使う. 全ての行を見るので, データを入れたときに 1 度だけ調べ, 問題の設定の
# data.split に残す
from collections import Counter
from typing import Any, Mapping, Optional

# 分割の名前と, 画面に出す名前 (数える順)
SPLIT_TITLES = {"train": "学習用", "valid": "検証用", "test": "テスト用"}


def given_split(data: Any, names: Mapping[str, str]) -> Optional[dict]:
    """
    読んだデータに書いてある分け方を返す関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data
    names: Mapping[str, str]
        分け方の列に書ける値から, 分割の名前 (ML-EDA の GIVEN_SPLITS)

    Returns
    ----------
    split: Optional[dict]
        column (分け方の列), counts (分割の名前から件数), 分け方の無い件があれ
        ば lacking (True). 書いていないか, 分け方の列が 2 つ以上あってどれを使
        うか決められなければ None
    """
    # 写真とカメラの位置のファイルに書いてある分け方は, ML-EDA が列にする
    written = ((data.source or {}).get("cameras") or {}).get("split_column")
    columns = [written] if written else [str(name) for name in data.frame]
    found = [item for name in columns
             if (item := column_split(data.frame, name, names))]
    split = found[0] if len(found) == 1 else None

    return split


def column_split(
    frame: Any, column: str, names: Mapping[str, str]
) -> Optional[dict]:
    """
    列の値が全て分割の名前なら, 分け方としてまとめる関数

    Parameters
    ----------
    frame: Any
        データの表
    column: str
        列の名前
    names: Mapping[str, str]
        分け方の列に書ける値から, 分割の名前

    Returns
    ----------
    split: Optional[dict]
        given_split の形 (分割の名前でない値があるか, 学習用のほかに検証用もテ
        スト用も無ければ None)
    """
    # 大きな表の全ての列を数えないように, 初めの値で見分ける
    first = frame[column].first_valid_index() if column in frame else None
    if first is None:
        return None
    value = frame[column].loc[first]
    if not isinstance(value, str) or value.strip().lower() not in names:
        return None
    counts: Counter = Counter()
    for value, count in frame[column].value_counts().items():
        counts[names.get(str(value).strip().lower(), "")] += int(count)
    if counts[""] or not counts["train"] or len(+counts) < 2:
        return None
    split: dict[str, Any] = {"column": column, "counts": {
        name: counts[name] for name in SPLIT_TITLES if counts[name]
    }}
    if frame[column].isna().any():
        split["lacking"] = True

    return split
