# 式で組み立てた課題で, 学習の間に 1 度も動かなかった求める値を伝える文. ML-Found
# の評価の表 unmoved を読む. 動かなかった値は始めの値のまま結果に並び, 求めた値と見
# 分けられない. 学習を長くしても動かないので, 先に直す所を画面で書いた形で伝える
from typing import Any, NamedTuple, Optional

# 評価の表の列 (初めの 3 つは文字)
UNMOVED_COLUMNS = ("name", "part", "reason", "led", "begun", "start", "works")

# 動かなかった理由 (ML-Found が表に書く値). 学習に使う件に出てこないか, 式で使って
# いない, もう満たしている条件にしか使っていない, 始めの値が近くでは一番良い, ちょ
# うど始めの値の所だけ勾配が 0, 始めの値のまわりで勾配が 0, 式の値は変わるのにどこ
# でも勾配が 0, どの値でも式の値が同じ, 勾配はあるのに動かなかった. ほかの値は, 理
# 由が分からないものとして読む
UNUSED, MET, BEST, POINT, CUT, FLAT, IDLE, PULLED = (
    "unused", "met", "best", "point", "cut", "flat", "idle", "pulled"
)

# 始めの値のまわりで勾配が 0 でも, 試したほかの値で良くならなかった理由. 同じ良さの値
# があって 1 つに決まらないか, 試した値では悪くなるだけだったか
FREE, LEAST = "free", "least"

# 始めの値を変えれば動く理由と, 始めの値のままで構わない理由
STARTED = (POINT, CUT)
HARMLESS = (UNUSED, MET, BEST, FREE, LEAST)

UNMOVED_TITLE = "学習で 1 度も動かなかった値があります"

# 名前を並べる数の上限
MOST_NAMES = 3

# 書いた始めの値と, 例に出す始めの値の有効数字の桁数. 書いた値は, 書いたとおりに出す
WRITTEN, SHOWN = 15, 3

# 理由ごとの, 動かなかったことの後に続く文. 始めの値を変えれば動く理由では, この後
# に直し方の文が付く
REASONS = {
    POINT: "ちょうど始めの値の所で、勾配が 0 になっています (0 どうしを掛けている"
           "所などで起きます)。",
    CUT: "始めの値のまわりで、勾配が 0 になっています (relu や max で 0 に切れてい"
         "る所や、sigmoid や softmax が 0 か 1 に張り付いている所などで起きます)。",
    FLAT: "大小の比べ、四捨五入、番号を選ぶ計算にだけ使う値は、勾配がいつも 0 なの"
          "で、学習では動きません。",
    IDLE: "範囲の中のほかの値を試しても、式の値は変わりませんでした。0 を掛けて消し"
          "ている所や、min や max でいつも選ばれない所が無いか、式を確認してくださ"
          "い。",
    PULLED: "学習率が小さ過ぎないかと、exp や sigmoid に大きな値を渡していないかを"
            "確認してください。"
}
UNKNOWN_REASON = (
    "理由は分かりませんでした。relu や max で 0 に切れていないかと、式でその値を使"
    "っているかを確認してください。"
)


class Unmoved(NamedTuple):
    # 動かなかった値. part は動かなかった要素 (空なら全て), led はほかの動かなかった
    # 値を直すと動くか, begun は始めの値を書いたか, start は書いた始めの値, works は
    # その値から始めれば動くことを確かめた値 (数が無ければ None)
    name: str
    part: str
    reason: str
    led: bool
    begun: bool
    start: Optional[float]
    works: Optional[float]

    @property
    def called(self) -> str:
        """
        文に書く呼び方を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        text: str
            例: 「「係数」の鉄、氷」「「a」の番号 3 」 (数で始まるか終われば空白を付け
            る)
        """
        if not self.part:
            return f"「{self.name}」"
        before, after = (" " if side.isascii() else ""
                         for side in (self.part[0], self.part[-1]))
        text = f"「{self.name}」の{before}{self.part}{after}"

        return text

    @property
    def blocked(self) -> bool:
        """
        学習を長くしても動かず, 直す所がある値かを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        blocked: bool
            直す所があれば True. データに出てこない値などは, 始めの値のままでも, ほ
            かの値の答えを妨げないので False. 一部の要素だけが式の値に関わらないの
            も, 格子の四隅などで普通に起きるので False
        """
        blocked = self.reason not in HARMLESS and not (
            self.reason == IDLE and self.part
        )

        return blocked


def unmoved_of(table: Any) -> list[Unmoved]:
    """
    評価の表から, 動かなかった値を読む関数

    Parameters
    ----------
    table: Any
        動かなかった値の表 (無ければ None)

    Returns
    ----------
    found: list[Unmoved]
        表の順の値 (表が無いか, 形が違えば空)
    """
    rows = getattr(table, "rows", None)
    if not isinstance(rows, list) or not all(
        isinstance(row, dict) and set(UNMOVED_COLUMNS) <= set(row)
        and all(isinstance(row[key], str) for key in UNMOVED_COLUMNS[:3])
        for row in rows
    ):
        return []
    found = [Unmoved(
        row["name"], row["part"], row["reason"], row["led"] is True,
        row["begun"] is True, *(
            float(row[key]) if isinstance(row[key], (int, float))
            and not isinstance(row[key], bool) else None
            for key in ("start", "works")
        )
    ) for row in rows]

    return found


def blocked_texts(found: list[Unmoved]) -> list[str]:
    """
    直す所のある動かなかった値と, 理由と直し方の文を並べる関数

    Parameters
    ----------
    found: list[Unmoved]
        動かなかった値

    Returns
    ----------
    texts: list[str]
        文. 理由ごとにまとめ, ほかの値を直すと動く値は最後に書く (無ければ空)
    """
    blocked = [item for item in found if item.blocked]
    firsts = [item for item in blocked if not item.led]
    texts = []
    for reason in dict.fromkeys(item.reason for item in firsts):
        same = [item for item in firsts if item.reason == reason]
        texts += [
            f"求める値{called(same)}は、学習の間に 1 度も動かず、始めの値のままで"
            "す。", REASONS.get(reason, UNKNOWN_REASON)
        ]
        if reason in STARTED:
            texts.append(start_text(same))
        elif reason == FLAT:
            texts.append(search_text(same[0]))
    led = [item for item in blocked if item.led]
    if led:
        fixed = [item for item in firsts if item.reason in STARTED]
        texts.append(f"{called(led)}も動いていませんが、{called(fixed)}が動けば"
                     "動きます。")

    return texts


def start_text(same: list[Unmoved]) -> str:
    """
    始めの値の直し方の文を作る関数

    Parameters
    ----------
    same: list[Unmoved]
        始めの値を変えれば動く, 同じ理由の値 (1 つ以上)

    Returns
    ----------
    text: str
        文. 動くことを確かめた値があれば, 書く行の例を出す. 値ごとに違えば, 掛け算の
        片方は正の数, もう片方は負の数のように組で確かめた値なので, それぞれ書く
    """
    # 例にする値. 書いた始めの値を 1 つの数で読めたものを先に選ぶ
    lead = next((item for item in same if item.start is not None), same[0])
    each = "それぞれ、" if len(same) > 1 else ""
    written = "書いた始めの値" if lead.start is None else (
        f"「{lead.name}: 求める …, 始め {plain(lead.start, WRITTEN)}」の始めの値"
    )
    works = [] if lead.works is None else [
        (item.name, plain(item.works, SHOWN)) for item in same
        if item.works is not None
    ][:MOST_NAMES]
    if len({work for _, work in works}) == 1:
        works = [(lead.name, plain(lead.works, SHOWN))]
    moved = "、".join(
        f"「始め {work}」" if len(works) == 1 else f"「{name}」は「始め {work}」"
        for name, work in works
    )
    if not lead.begun:
        rows = "".join(f"「{name}: 求める …, 始め {work}」"
                       for name, work in works)
        example = f"{rows}のように、" if works else ""
        way = f"{example}動く所の始めの値を書き足すか、動く所だけに範囲を狭めて"
    elif lead.reason == POINT:
        example = f"{moved}のように" if works else ""
        way = f"{written}を消すか、{example}少しずらして"
    else:
        example = f"{moved}のような、" if works else ""
        way = f"{written}を、{example}動く所の値に変えて"
    text = f"{each}{way}、学習し直してください。" + (
        "0 に切れない式にする方法もあります。" if lead.reason == CUT else ""
    )

    return text


def search_text(item: Unmoved) -> str:
    """
    勾配を使わずに探す書き方の文を作る関数

    Parameters
    ----------
    item: Unmoved
        勾配がいつも 0 の値

    Returns
    ----------
    text: str
        文
    """
    instead = "" if item.start is None else (
        f"「始め {plain(item.start, WRITTEN)}」の代わりに"
    )
    text = (
        f"求める値だけの課題なら、{instead}「{item.name}: 求める …, 試しながら探"
        "す」と書くと、勾配を使わずに探せます。"
    )

    return text


def quiet_texts(found: list[Unmoved]) -> list[str]:
    """
    直さなくても, ほかの値の答えは変わらない動かなかった値の文を並べる関数

    Parameters
    ----------
    found: list[Unmoved]
        動かなかった値

    Returns
    ----------
    texts: list[str]
        文 (無ければ空)
    """
    unused = [item for item in found
              if item.reason == UNUSED or item.reason == IDLE and item.part]
    met = [item for item in found if item.reason == MET]
    best = [item for item in found if item.reason == BEST]
    free = [item for item in found if item.reason == FREE]
    least = [item for item in found if item.reason == LEAST]
    texts = [f"求める値{called(unused)}は、学習に使うデータに出てこないか、式の値に"
             "関わらないので、始めの値のままです。求めた値としては使えません。"
             ] if unused else []
    if met:
        texts.append(f"求める値{called(met)}は、始めの値のままで条件を守れているの"
                     "で、動いていません。")
    if best:
        texts.append(f"求める値{called(best)}は、始めの値から少し動かすと式の値が悪"
                     "くなるので、動いていません。")
    if free:
        texts.append(f"求める値{called(free)}は、始めの値のまま動いていません。ほか"
                     "の値に変えても、小さくする値が変わらない所があるので、1 つに決"
                     "まりません。今の値は、求めた値としては使えません。値そのものが"
                     "要るときは、その値が効くデータか、条件を足してください。")
    if least:
        texts.append(f"求める値{called(least)}は、始めの値のまま動いていません。ほか"
                     "の値をいくつか試しましたが、今より良くならなかったので、今の値"
                     "のままで構いません。")

    return texts


def called(items: list[Unmoved]) -> str:
    """
    動かなかった値の呼び方を並べる関数

    Parameters
    ----------
    items: list[Unmoved]
        動かなかった値

    Returns
    ----------
    text: str
        上限の数までの呼び方と, 超えたときは全体の数
    """
    shown = items[:MOST_NAMES]
    mark = "と" if any(item.part for item in shown) else ""
    text = mark.join(item.called for item in shown)
    if len(items) > MOST_NAMES:
        text += f"など {len(items):,} {'つ' if len(items) < 10 else '個'}"

    return text


def plain(value: float, digits: int) -> str:
    """
    数を, 求める値の行に書ける形にする関数

    Parameters
    ----------
    value: float
        数
    digits: int
        有効数字の桁数

    Returns
    ----------
    text: str
        数. 桁区切りは, 行の区切りと取り違えるので入れない
    """
    text = f"{value:.{digits}g}"
    if "e+" in text:
        text = f"{float(text):.0f}"

    return text
