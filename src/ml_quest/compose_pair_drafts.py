# 同じ名前のファイルをフォルダに分けて置いたデータから, 画像を変換するモデルと, 混ざっ
# た音を分けるモデルを作る課題の, 役割「式で組み立てる」の欄に入れる式の例
import re
from typing import NamedTuple, Optional

from ml_quest.compose_language_drafts import word_parts
from ml_quest.compose_names import free_name
from ml_quest.compose_set_drafts import MODEL_NAMES, VALUE_NAMES

# 例の名前
PAIR_KIND = "pair"

# 組の場所を表に書いたとき, 件の側の場所を書く列 (ML-EDA の決まり)
MAIN_COLUMN = "file_name"

# 求めたい画像, 入力の画像, 混ざった音のフォルダによく使われる名前. 英語は言葉の 1 つに
# あればよく, WHOLE は名前の全てが同じときだけ (high_iso は雑音の多い側,
# after_compression は画質の落ちた側)
GOAL_WORDS = ("target", "targets", "output", "outputs", "gt", "truth",
              "groundtruth", "clean", "clear", "sharp", "hr", "hq", "denoised",
              "deblurred", "enhanced", "restored", "colorized", "retouched")
GIVEN_WORDS = ("input", "inputs", "noisy", "noise", "blur", "blurred",
               "blurry", "degraded", "corrupted", "masked", "hazy", "rainy",
               "lr", "lq")
WHOLE_GOALS = ("after", "high", "high_res", "highres", "high_resolution",
               "high_quality", "正解", "出力", "目標", "後", "変換後", "変換先", "復元後",
               "修復後", "補正後", "除去後", "処理後", "高解像度", "きれい", "きれいな")
WHOLE_GIVENS = ("before", "low", "low_res", "lowres", "low_resolution",
                "low_quality", "source", "src", "入力", "前", "変換前", "変換元",
                "復元前", "修復前", "補正前", "除去前", "処理前", "低解像度", "劣化", "ぼけ",
                "雑音あり", "ノイズあり")
MIXED_WORDS = ("mix", "mixture", "mixed")
WHOLE_MIXED = ("混ざった", "混合", "混ぜた", "ミックス")

# 相手が何であっても, モデルに渡す側と分かる名前
INPUT_NAMES = ("input", "inputs", "入力", "変換元")

# 名前の終わりの, 読み飛ばす言葉
PLAIN_WORDS = re.compile(
    "(?:の?(?:画像|写真|音声|音源|音|データ|フォルダ|ファイル)"
    "|_(?:file_name|file|path|images?|img|photos?))$")


class Pairs(NamedTuple):
    """
    組にしたファイルの, 式の例に入れる名前と形

    Attributes
    ----------
    kind: str
        ファイルの種類 (image か audio)
    inputs: tuple[str, ...]
        モデルに渡すものの, 式で使う名前
    goals: tuple[str, ...]
        求めたいものの, 式で使う名前
    names: tuple[str, ...]
        式で使えるデータの名前の全て
    near: bool
        初めの入力と求めたいものが, 同じ形で中身も似ているか
    """
    kind: str
    inputs: tuple[str, ...]
    goals: tuple[str, ...]
    names: tuple[str, ...]
    near: bool


def is_called(
    name: str, words: tuple[str, ...], whole: tuple[str, ...]
) -> bool:
    """
    フォルダの名前が, よく使われる名前かを返す関数

    Parameters
    ----------
    name: str
        フォルダの名前
    words: tuple[str, ...]
        名前の中にあればよい言葉
    whole: tuple[str, ...]
        名前の全てと比べる言葉

    Returns
    ----------
    called: bool
        よく使われる名前か
    """
    parts = word_parts(name)
    called = any(word in parts for word in words) or (
        PLAIN_WORDS.sub("", "_".join(parts)) in whole)

    return called


def guessed_file(kind: str, labels: list[str]) -> Optional[str]:
    """
    求めたい画像か, 混ざった音のフォルダを, 名前から決める関数

    Parameters
    ----------
    kind: str
        ファイルの種類 (image か audio)
    labels: list[str]
        フォルダの名前

    Returns
    ----------
    label: Optional[str]
        そのフォルダ (取り違えると逆を学ぶので, 名前から 1 つに決まらなければ None)
    """
    if kind == "image":
        given = [label for label in labels
                 if is_called(label, GIVEN_WORDS, WHOLE_GIVENS)]
        found = [label for label in labels if label not in given
                 and is_called(label, GOAL_WORDS, WHOLE_GOALS)]
        if not found and len(labels) == 2 and any(
            is_called(label, (), INPUT_NAMES) for label in given
        ):
            found = [label for label in labels if label not in given]
    else:
        found = [label for label in labels
                 if is_called(label, MIXED_WORDS, WHOLE_MIXED)]
    label = found[0] if len(found) == 1 and len(labels) > 1 else None

    return label


def pair_draft(pairs: Pairs) -> dict[str, str]:
    """
    組にしたファイルから, 求めたいファイルを作る式の例を返す関数

    Parameters
    ----------
    pairs: Pairs
        名前と形

    Returns
    ----------
    draft: dict[str, str]
        欄の名前 (compose_lines の FIELDS) から, 例
    """
    model, value = [free_name(names, pairs.names)
                    for names in (MODEL_NAMES, VALUE_NAMES)]
    draft = (picture_draft if pairs.kind == "image" else sound_draft)(
        pairs, model, value)

    return draft


def picture_draft(pairs: Pairs, model: str, value: str) -> dict[str, str]:
    """
    画像を変換する式の例を作る関数

    Parameters
    ----------
    pairs: Pairs
        名前と形
    model: str
        モデルの名前
    value: str
        予測した画像の名前

    Returns
    ----------
    draft: dict[str, str]
        欄の名前から, 例
    """
    goal, first = pairs.goals[0], pairs.inputs[0]
    given = ", ".join(pairs.inputs)

    # 似た画像に直す課題では, 入力との差だけを学習 (少ない件数で良くなるため)
    made = f"{first} + {model}({given})" if pairs.near else f"{model}({given})"
    difference = f"mean(abs({value} - {goal}))"
    measures = [f"画素の差の平均 (小さいほど良い、最良 0): {difference}",
                f"PSNR (大きいほど良い): {psnr(value, goal)}"]
    if pairs.near:
        measures += [
            f"入力をそのまま答えたときの画素の差の平均: mean(abs({first} - {goal}))",
            f"入力をそのまま答えたときの PSNR: {psnr(first, goal)}"]
    draft = {
        "names": "\n".join([
            f"# 入れたデータに合わせてあります。{model} は {'、'.join(pairs.inputs)} "
            f"から {goal} を求めるモデルです",
            f"{model}: モデル {given} -> {goal} と同じ", f"{value} = {made}"]),
        "terms": f"差: {difference}", "measures": "\n".join(measures),
        "uses": f"変換した画像: {value}"
    }

    return draft


def psnr(value: str, goal: str) -> str:
    """
    画素の値が 0 から 1 の画像の, PSNR の式を作る関数

    Parameters
    ----------
    value: str
        比べる画像の名前
    goal: str
        正解の画像の名前

    Returns
    ----------
    text: str
        式 (単位は dB)
    """
    text = f"-10 * log(mean(({value} - {goal})^2)) / log(10)"

    return text


def sound_draft(pairs: Pairs, model: str, value: str) -> dict[str, str]:
    """
    混ざった音を分ける式の例を作る関数

    取り出す音ごとに 1 つのモデルを使う. 1 つのモデルで全てを出すと, 音の長さを式に数で
    書くことになり, 読み込みの設定で長さを変えたときに合わなくなる

    Parameters
    ----------
    pairs: Pairs
        名前と形
    model: str
        モデルの名前の頭
    value: str
        取り出した音の名前の頭

    Returns
    ----------
    draft: dict[str, str]
        欄の名前から, 例
    """
    mixed, count = pairs.inputs[0], len(pairs.goals)
    models, values = ([free_name([f"{head}{place + 1}"], pairs.names)
                       for place in range(count)] for head in (model, value))
    gaps = [f"mean(abs({found} - {goal}))"
            for found, goal in zip(values, pairs.goals)]
    plain = [f"mean(abs({mixed} - {goal}))" for goal in pairs.goals]
    draft = {
        "names": "\n".join([
            f"# 入れたデータに合わせてあります。{'、'.join(models)} は {mixed} から "
            f"{'、'.join(pairs.goals)} を取り出すモデルです",
            *(f"{name}: モデル {mixed} -> {goal} と同じ"
              for name, goal in zip(models, pairs.goals)),
            *(f"{found} = {name}({mixed})"
              for found, name in zip(values, models))]),
        "terms": "\n".join(f"{goal} との差: {gap}"
                           for goal, gap in zip(pairs.goals, gaps)),
        "measures": "\n".join([
            "波形の差の平均 (小さいほど良い、最良 0): "
            f"({' + '.join(gaps)}) / {count}",
            "混ざった音をそのまま答えたときの波形の差の平均: "
            f"({' + '.join(plain)}) / {count}"]),
        "uses": "\n".join(f"{goal} の音: {found}"
                          for goal, found in zip(pairs.goals, values))
    }

    return draft
