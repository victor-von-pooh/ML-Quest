# 役割「式で組み立てる」の欄を書くときに, 画面が表にして出すもの (式に書ける名前
# と, 関数の一覧). 書いた行と, 式を読むところの表から作り, 別の一覧は持たない
import re

from ml_quest.compose_names import (
    ACTION, FILE_WORDS, FRAME_WORDS, STACKED_PLACE, STATE, graph_names,
    kinds_text, length_text, listed_names, located_text, point_text,
    renamed_data
)
from ml_quest.compose_numbers import is_formula
from ml_quest.compose_role import (
    data_columns, data_shapes, data_traits, is_target_array, paired_names,
    read_composed, read_shapes
)
from ml_quest.compose_rows import clock_text
from ml_quest.compose_shapes import REDUCED, SAME_SIZE
from ml_quest.compose_uses import use_samples
from ml_quest.formula_syntax import FUNCTIONS
from ml_quest.problem import applies, content_kind_of, demonstrations_of
from ml_quest.questions import BY_ID, SOUGHT_COLUMN

# 1 件の中身で学ぶデータの種類から, 名前の意味
CONTENT_TEXTS = {"image": "データの画像", "text": "データの文",
                 "audio": "データの音声", "pointcloud": "データの点群",
                 "array": "データの配列"}

# 引数の数の下限から, 説明に式として読める例が無い関数の, 括弧の中
ARGUMENTS = {1: "x", 2: "a, b", 3: "a, b, c"}

# 1 つの軸に沿って計算し, 軸を書かなければ最後の軸を使う関数
ALONG = (*SAME_SIZE, "diff", "roll")


def few_text(trait: dict) -> str:
    """
    少しの件にしか無い配列や値を, 式で使うとどうなるかの文を返す関数

    Parameters
    ----------
    trait: dict
        content_shapes の記録

    Returns
    ----------
    text: str
        前の文に続ける文 (半分以上の件にあれば空)
    """
    if not trait.get("few"):
        return ""
    count, total = trait["few"]
    text = (f"。{total:,} 件のうち {count:,} 件にしか無いので、式で使うと、残りの"
            "件は学習に使いません")

    return text


def known_names(problem: dict) -> list[dict]:
    """
    小さくするもの, 守る条件, 確認に使う値, 学習の後に使う値の式に書ける名前を
    返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    known: list[dict]
        名前ごとの name と text. 「式で使うもの」に書いた名前では, 書いた行 (直
        す所のある行は除く). 入れたデータの名前では, データの何か
    """
    reading = read_composed(problem)
    given, columns = data_shapes(problem), data_columns(problem)
    kind = content_kind_of(problem)
    paired = paired_names(problem, list(given))
    traits = data_traits(problem)
    renamed = renamed_data(traits)
    recorded = bool(demonstrations_of(problem))
    joined = applies(problem, BY_ID[SOUGHT_COLUMN])
    known = [{"name": name, "text": reading.lines["names", name][1]}
             for name in (*reading.defined, *reading.rows)
             if name not in reading.spread]
    if kind == "graph":
        # 1 つずつ, 頂点と辺とグラフのどれごとの値かが違う
        texts = graph_names(traits) if given and traits else {}
        known += [{"name": name, "text": text} for name, text in texts.items()
                  if name not in reading.defined]
        given = {}
    letters = [name for name, trait in traits.items()
               if trait.get("text") and name not in given]
    for name in [*given, *letters]:
        if name in reading.defined:
            continue
        if is_target_array(problem, name):
            chosen = traits.get(name, {}).get("origin")
            text = "正解の配列" + (f"「{chosen}」" if chosen else "")
        elif recorded and {"camera", "beside"} & {*traits.get(name, {})}:
            text = recorded_text(problem, traits[name])
        elif name in paired:
            # 写真と一緒に入れたカメラの位置など. 名前を替えたら元の名前も.
            # 画像どうしや音声どうしの組では, どちらがどれか分かるように, フォル
            # ダの名前をいつも出す
            trait = traits[name]
            origin = trait["column"] if "kind" in trait else renamed.get(name)
            text = (f"{CONTENT_TEXTS[kind]}と組にした"
                    f"{FILE_WORDS.get(trait.get('kind'), '配列')}"
                    + (f"「{origin}」" if origin else "")
                    + (f"。{point_text(trait)}" if "along" in trait
                       and trait.get("shape") else "") + few_text(trait))
        elif traits.get(name, {}).get("classes"):
            written = traits[name].get("written")
            text = CONTENT_TEXTS[kind] + (
                "を入れたフォルダの名前" if written is None
                else "と一緒に置いた表の列" + (
                    f"「{written}」" if written != name else ""
                )
            ) + " (クラス)"
        elif traits.get(name, {}).get("framed"):
            text = FRAME_WORDS[traits[name]["column"]]
        elif traits.get(name, {}).get("lengths"):
            text = length_text(traits[name]["lengths"])
        elif traits.get(name, {}).get("beside"):
            origin = traits[name]["column"]
            packed = traits[name].get("packed")
            place = (
                f"同じ{'フォルダ' if packed == STACKED_PLACE else 'ファイル'}に"
                "入れた、1 件に 1 つの値"
            ) if packed else "一緒に置いた表の列"
            # ML-EDA は, 写真の幅などと同じ名前の列の後ろに _ を付けて読む
            text = f"{CONTENT_TEXTS[kind]}と{place}" + (
                f"「{origin}」" if origin.rstrip("_") != name else ""
            )
            text += few_text(traits[name]) + (
                "。件の番号に見えるので、式の例には入れません"
                if traits[name].get("serial") and (packed or joined) else ""
            )
        elif kind in CONTENT_TEXTS:
            # 1 件に集めた画像や配列では, どれを先頭にしたかが分かるように
            trait = traits.get(name, {})
            folder = trait.get("folder") or trait.get("origin")
            text = CONTENT_TEXTS[kind] + (f"「{folder}」" if folder else "")
        else:
            column = columns.get(name) or traits[name]["column"]
            text = "データの列" + (f"「{column}」" if column != name else "")
        if name in reading.kinds:
            text += f"。種類ごとの番号で、{kinds_text(reading.kinds[name])}"
        if traits.get(name, {}).get("files"):
            text += f"。{located_text(traits[name])}"
        elif name in letters:
            text += f"。文なので、公開の文のモデルに渡す (例: T({name}))"
        elif traits.get(name, {}).get("text"):
            text += (f"。文字の列なので、公開の文のモデルに渡すか (例: T({name})"
                     ")、データの分析で数に直して使う")
        known.append({"name": name, "text": text})

    # 日時の列は, 式に書けない文字の列でも, 前後の行を区切るのに使える. どの順で読
    # むか (日が先か, 月が先か) は, 値の例で見せる
    for name, trait in traits.items():
        if name in reading.defined or not trait.get("clock") or (
            clock_text(name, trait)
        ):
            continue
        told = "「{}」を {} と読みます。".format(*trait["clock"]["example"])
        told += f"前後の行を並べるときの「, {name} で区切る」に書けます"
        item = next((item for item in known if item["name"] == name), None)
        if item is None:
            text = f"{CONTENT_TEXTS[kind]}と一緒に入れた日時。{told}"
            known.append({"name": name, "text": text})
        else:
            item["text"] += f"。{told}"

    return known


def recorded_text(problem: dict, trait: dict) -> str:
    """
    カメラのあるロボットの実演の記録で, 名前が何の値かを伝える文を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定
    trait: dict
        名前の記録 (content_shapes の結果)

    Returns
    ----------
    text: str
        画面の文
    """
    action = demonstrations_of(problem)["action"]
    names, steps = action["names"], action["steps"]
    if "camera" in trait:
        text = f"記録のカメラ「{trait['camera']}」の" + (
            "深度 (測った距離。単位はメートル)" if trait.get("depth")
            else "画像"
        )
    elif trait.get("group") == STATE:
        text = f"記録の状態 ({listed_names(trait['columns'])} の順)"
    elif trait.get("group") == ACTION and steps > 1:
        text = (f"その時刻から {steps} 歩分の操作。1 歩分は {len(names)} 個 ("
                f"{listed_names(names)} の順) で、1 歩目の全て、2 歩目の全て、の"
                "順に並ぶ")
    elif trait.get("group") == ACTION:
        text = f"その時刻の操作 ({listed_names(names)} の順)"
    else:
        text = f"記録の列「{trait['column']}」"

    return text


def own_samples(problem: dict) -> list[dict]:
    """
    書いた式で使っているモデルから, 学習の後に使う値の書き方の候補を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    samples: list[dict]
        候補ごとの write (そのまま写せる行) と means (画面の文). ほかの欄に直す
        所が残る間は空
    """
    reading = read_composed(problem)
    broken = any(fault.field != "uses" for fault in reading.faults)
    samples = [] if broken else use_samples(
        reading, read_shapes(problem, reading), data_traits(problem)
    )

    return samples


def formula_functions() -> list[dict]:
    """
    式に使える関数の一覧を, 画面が表にできる形で返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    rows: list[dict]
        関数ごとの name, write (式として読める書き方の例), means (意味の画面
        の文)
    """
    rows = []
    for name, item in FUNCTIONS.items():
        options, means = item["options"] or (), item["label"]
        write = f"{name}({ARGUMENTS[item['args'][0]]})"

        # 「書き方は sum_at と同じ」の関数は, その関数の例の名前を替える
        same = re.search(r"書き方は (\w+) と同じ", means)
        shown = same.group(1) if same else name
        found = re.search(rf"\b{shown}(\([^()]*\))", FUNCTIONS[shown]["label"])
        if found and is_formula(found.group(0)):
            write = f"{name}{found.group(1)}"

            # 書き方だけを伝える文は, write と同じになるので除く
            means = re.sub(
                rf"。{name}\([^()]*\)(?: のように書く)?$", "", means
            )
        if "dim" in options and name in REDUCED:
            write = re.sub(r"(, (keep)?dim=[^,()]+)*\)$", ", dim=1)", write)
            head, mark, rest = means.partition("。")
            means = f"{head}。dim=1 を付けると、件ごとに計算する{mark}{rest}"
        elif "dim" in options and name in ALONG:
            means += "。dim で軸を選べる (書かなければ最後の軸)"
        rows.append({"name": name, "write": write, "means": means})

    return rows
