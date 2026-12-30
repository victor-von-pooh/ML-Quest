# 長い録音を, 決まった秒数の区間に分けて読むかどうかの決定. 式で組み立てる課題では, モ
# デルが 1 件の音を丸ごと計算するので, 何分もある録音は 1 件でもメモリに入らない. 分け
# て読むと, 長さの違う録音も, 同じ大きさの件としてそのまま学べる
from typing import Any, Optional

from ml_quest.compose_batch import FEW
from ml_quest.compose_names import CONTENT_NAMES
from ml_quest.compose_photos import AMOUNTS, learned_ports, model_amounts
from ml_quest.compose_public import SOUND, public_names
from ml_quest.compose_role import (
    data_traits, is_composed, read_composed, read_shapes
)
from ml_quest.compose_shapes import Shapes
from ml_quest.folder_pairs import pairs_record
from ml_quest.problem import applies, get_value
from ml_quest.questions import BY_ID, PART

# 録音を分ける長さの設定の名前と, 画面の名前 (ML-EDA の OPTION_NAMES の写し. 同じこと
# をテストで確かめる)
SECONDS_OPTION, SECONDS_NAME = "split_seconds", "録音を分ける長さ (秒)"

# 分ける長さの候補 (秒. 長い順) と, 1 件のサンプルの数の上限. 学習するモデルに 1 回で
# 4 件以上渡せる長さにする
WAYS, PART_SAMPLES = (8, 4, 2, 1, 0.5, 0.25), 100_000

# これより長い録音は, 1 件ずつ渡してもメモリに入らないことがあるので分ける
WHOLE_SAMPLES = AMOUNTS[1, True]

# 1 件が長い音のときの, データの分析と書き出しの手順の文. 短くするやり方は, もう分け
# ているかで変わる
LONG_NOTE = (
    "音が 1 件で {count:,} サンプルと長く、モデルが丸ごと計算するので、学習に多くの"
    "メモリと時間が要ります。{over}{way}式に長さを数で書いているなら、変えた後の長さ"
    "に合わせてください。1 回に渡す件数は、学習の始めに、音の長さに合わせて自動で変"
    "わります。"
)
LONG_OVER = "1 件ずつ渡しても、メモリが足りないことがあります。"
WHOLE_WAY = (
    f"短い音で学べる課題なら、読み込みの設定「{SECONDS_NAME}」に秒数を入れて、短い区"
    "間に分けてください。初めの所だけで足りる課題なら、1 件ごとの前処理に「長さの統"
    "一」を足しても短くできます (はみ出した音は使いません)。"
)

# 長さのそろわない音では, 「長さの統一」がもう下書きに入っている
FITTED_PLACE = ("1 件ごとの前処理に「長さの統一」を足しても短くできます",
                "「長さの統一」の秒数を小さくしても短くできます")
PARTS_WAY = (
    "今は {seconds:g} 秒ずつの区間に分けています。もっと短い音で学べる課題なら、読み"
    f"込みの設定「{SECONDS_NAME}」の秒数を小さくしてください。"
)

# ML-EDA が, 分けた録音に足す列 (録音の場所, 区間の番号, 同じ正解の音を使う録音のまと
# まり)
FILE_COLUMN, PART_COLUMN, GROUP_COLUMN = "file", "frame", "sound_group"

# これより録音が少ないと, 録音ごとには学習用と検証用に分けられない. 時刻の後ろを検証
# 用にする (ML-EDA の下書きと同じ)
FEW_RECORDINGS = 3


def sounds_record(
    problem: dict, data: Any, shapes: Optional[dict], options: dict
) -> Optional[dict]:
    """
    長い録音のデータを, 区間に分けて読むかを決める関数

    録音 1 本に 1 つの値を付けたデータでは, 分けたどの区間にも同じ値が付くので, 初め
    からは分けない

    Parameters
    ----------
    problem: dict
        問題の設定
    data: Any
        分けずに読んだ ML-EDA の Data
    shapes: Optional[dict]
        式で使える名前から, 形と種類の記録
    options: dict
        読み方の設定

    Returns
    ----------
    record: Optional[dict]
        seconds (分ける長さ. 秒), longest (一番長い録音の秒), files (録音の数),
        labels (録音ごとの値の列), split (分けて読むか). 音声でないか, 長い録音が無
        いか, 周波数がそろっていないか, 設定で選んでいれば None
    """
    if data.kind != "audio" or SECONDS_OPTION in options:
        return None
    heard = data.frame[data.frame["error"].isna()]
    rates = heard["sample_rate"].dropna().unique()
    if len(rates) != 1 or heard["frames"].max() <= WHOLE_SAMPLES:
        return None
    seconds = next((way for way in WAYS if way * rates[0] <= PART_SAMPLES),
                   WAYS[-1])
    # 音声と, 組の音声のほかは, どれも録音 1 本に付けた値 (フォルダの名前も含む)
    labels = [trait.get("column", name)
              for name, trait in (shapes or {}).items()
              if name != CONTENT_NAMES["audio"] and "material" not in trait]
    record = {
        "seconds": seconds, "longest": float(heard["duration"].max()),
        "files": len(heard), "labels": labels
    }
    record["split"] = wants_parts(problem, record)

    return record


def wants_parts(problem: dict, record: dict) -> bool:
    """
    今の答えでは, 長い録音を区間に分けて読むかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    record: dict
        sounds_record の記録

    Returns
    ----------
    wanted: bool
        分けて読むか
    """
    wanted = is_composed(problem) and not record["labels"]

    return wanted


def saved_sounds(problem: dict) -> Optional[dict]:
    """
    データを読んだときの, 長い録音の記録を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    record: Optional[dict]
        sounds_record の記録 (無いか, 手で崩してあれば None)
    """
    reading = get_value(problem, "data.reading")
    record = reading.get("sounds") if isinstance(reading, dict) else None
    whole = isinstance(record, dict) and isinstance(
        record.get("labels"), list
    ) and all(isinstance(record.get(key), (int, float))
              for key in ("seconds", "longest", "files"))
    record = record if whole else None

    return record


def sounds_changed(problem: dict) -> Optional[str]:
    """
    録音を区間に分けるかどうかが, データを読んだときの答えから変わったかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    key: Optional[str]
        変えた答えの問いの識別子 (役割. 読み直しが要らなければ None. 機械学習を使わな
        いと答えていれば, 役割の問いが無いので None)
    """
    record, role = saved_sounds(problem), f"{PART}.role"
    if record is None or not applies(problem, BY_ID[role]):
        return None
    changed = bool(record.get("split")) != wants_parts(problem, record)
    key = role if changed else None

    return key


def recording_scenes(data: Any) -> Optional[dict]:
    """
    区間に分けた録音の, 学習用と検証用に分けるときのまとまりを返す関数

    同じ録音の区間はよく似ているので, 区間ごとに分けると評価が実際より良く出る

    Parameters
    ----------
    data: Any
        ML-EDA の Data

    Returns
    ----------
    scenes: Optional[dict]
        まとめる列 column と, その数 count. まとまりが少なければ, column の代わりに
        time (区間の番号の列. 時刻の後ろを検証用にする). 分けていなければ None
    """
    if not (data.source or {}).get("sound_split"):
        return None
    column = GROUP_COLUMN if GROUP_COLUMN in data.frame else FILE_COLUMN
    count = int(data.frame[column].nunique())
    scenes = {**({"time": PART_COLUMN} if count < FEW_RECORDINGS else
                 {"column": column}), "count": count}

    return scenes


def sounds_note(problem: dict, count: int) -> str:
    """
    長い録音を区間に分けて読んだことか, 分けられることを伝える文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    count: int
        読んだ件の数

    Returns
    ----------
    text: str
        画面の文 (式で組み立てる課題でないか, 長い録音が無ければ空. 組にも見えるフォ
        ルダを 1 つずつ読んだときは, 組にするかを先に決めてもらうので空)
    """
    record, pairs = saved_sounds(problem), pairs_record(problem)
    if record is None or not is_composed(problem) or (
        pairs is not None and not pairs["paired"]
    ):
        return ""
    where = f"データの分析の段階の、読み込みの設定「{SECONDS_NAME}」"
    longest = length_text(record["longest"])
    if record.get("split"):
        text = (
            f"録音が最長 {longest}と長く、そのままでは 1 件でもメモリが足りなくなる"
            f"ので、{record['seconds']:g} 秒ずつの区間に分けて読みました。録音 "
            f"{record['files']:,} 本が {count:,} 件になります。答えが音なら、学習し"
            "たモデルに新しい録音を渡したときに、録音と同じ長さの 1 本で受け取れます"
            f"。区間の長さは、{where}で変えられます。"
        )
        return text
    names = "、".join(f"「{name}」" for name in record["labels"])
    text = (
        f"録音が最長 {longest}と長いので、1 件でもメモリが足りなくなることがありま"
        f"す。録音 1 本ごとの値の列{names}があるので、区間に分けずに読みました。分け"
        "ると、1 本の録音のどの区間にも同じ値が付きます。それでも学べる課題なら、"
        f"{where}に秒数を入れてください。"
    )

    return text


def sounds_text(problem: dict) -> str:
    """
    長い音をモデルが丸ごと計算することを伝える文を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (式に直す所の無いもの)

    Returns
    ----------
    text: str
        画面の文 (1 回に渡す件数が FEW 件までになる長さの音の課題でなければ空. 自動で
        分けた区間は, メモリに入る長さにしてあるので空)
    """
    record, reading = saved_sounds(problem), read_composed(problem)
    if record is not None and record.get("split"):
        return ""
    ports = learned_ports(reading, Shapes(
        reading, read_shapes(problem, reading)
    ))
    amounts = model_amounts(ports)
    count, room = max((
        (port.shape[1], amounts[port.model][1]) for port in ports
        if port.shape and len(port.shape) == 2
    ), default=(1, FEW + 1))
    if room // count > FEW or public_names(reading, SOUND):
        return ""
    seconds = (get_value(problem, "data.options") or {}).get(SECONDS_OPTION)
    text = LONG_NOTE.format(
        count=count, over=LONG_OVER if count > room else "",
        way=WHOLE_WAY if seconds in (None, "") else PARTS_WAY.format(
            seconds=float(seconds)
        )
    )
    if "fitted" in data_traits(problem).get(CONTENT_NAMES[SOUND], {}):
        text = text.replace(*FITTED_PLACE)

    return text


def length_text(seconds: float) -> str:
    """
    録音の長さを, 画面の文にする関数

    Parameters
    ----------
    seconds: float
        秒

    Returns
    ----------
    text: str
        2 分より短ければ秒, 長ければ分 (後ろに空白を付けない)
    """
    text = f"{seconds:,.0f} 秒" if seconds < 120 else (
        f"{seconds / 60:,.0f} 分"
    )

    return text
