# 入れたデータの 1 件の形. 役割「式で組み立てる」の式で, データを見れば分かる数
# を書かなくてよいように, データを入れたときに問題の設定の data.shapes に残す.
# 画像の一覧の表は件数が多いと読むのに時間がかかるので, 式を直すたびには読まない
from typing import Any, Optional

from ml_quest.compose_names import CONTENT_NAMES, TARGET_NAME, usable_name

# 1 件の形の軸を持つ, ML-EDA の表の列 (並びは, 学習のコードに届く軸の順)
SIZE_COLUMNS = {
    "image": ("channels", "height", "width"), "audio": ("channels", "frames"),
    "pointcloud": ("points",),
}

# 列に無い, 決まった大きさの軸 (点群の 1 点は x, y, z)
FIXED_SIZES = {"pointcloud": (3,)}

# 複素数の配列の, ML-EDA の配列の説明の dtype の値 (実数の配列の説明には
# dtype が無い)
COMPLEX_DTYPE = "complex64"


def content_shapes(data: Any) -> Optional[dict[str, dict]]:
    """
    読んだデータの, 式で使う名前ごとの 1 件の形を返す関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data

    Returns
    ----------
    shapes: Optional[dict[str, dict]]
        式で使う名前から, shape (1 件の形), uneven (件ごとに違うときだけ. 多い
        順に 2 つまでの形), complex (複素数なら True), 画像や音声と組にした配列
        では, さらに material (データセットの中の名前), column (場所を持つ列),
        lacking (配列の無い件があれば True). 形の分からないものは空の辞書.
        表と文では None (表の列はどれも 1 つの値, 文の長さは語彙の手順で決まる)
    """
    source, name = data.source or {}, CONTENT_NAMES.get(data.kind)
    shapes: dict[str, dict] = {}
    if data.kind == "array":
        sides = source.get("arrays") or {}
        for label, side in ((name, sides.get("input")),
                            (TARGET_NAME, sides.get("target"))):
            if side:
                shapes[label] = array_trait(side)
    elif data.kind in SIZE_COLUMNS:
        shapes[name] = table_trait(data)

    # 画像や音声の 1 件ごとに組にした配列
    for item in source.get("paired_arrays") or []:
        shapes[usable_name(item["name"], shapes)] = {
            **array_trait(item), "material": item["name"],
            "column": item["column"],
            **({"lacking": True} if item.get("missing")
               or item.get("unreadable") else {})
        }

    return shapes or None


def array_trait(side: dict) -> dict:
    """
    ML-EDA の配列の説明から, 1 件の形の記録を作る関数

    Parameters
    ----------
    side: dict
        入力か正解の配列か, 組にした配列の説明 (shape と, あれば dtype,
        形の違う件の数 odd)

    Returns
    ----------
    trait: dict
        shape か uneven と, 複素数なら complex
    """
    shape = [int(size) for size in side["shape"]]
    trait: dict = {"uneven": [shape]} if side.get("odd") else {"shape": shape}
    if side.get("dtype") == COMPLEX_DTYPE:
        trait["complex"] = True

    return trait


def table_trait(data: Any) -> dict:
    """
    画像, 音声, 点群の一覧の表から, 1 件の形の記録を作る関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data

    Returns
    ----------
    trait: dict
        全ての件が同じなら shape, 違えば uneven (列が無いか, 読めた件が無ければ
        空)
    """
    columns = list(SIZE_COLUMNS[data.kind])
    if not set(columns) <= set(data.frame.columns):
        return {}

    # 読めなかった件は, 列が欠けている
    counts = data.frame[columns].dropna().value_counts()
    found = [[*(int(size) for size in row), *FIXED_SIZES.get(data.kind, ())]
             for row in counts.index[:2]]
    trait: dict = {}
    if found:
        trait = {"uneven": found} if len(found) > 1 else {"shape": found[0]}

    return trait
