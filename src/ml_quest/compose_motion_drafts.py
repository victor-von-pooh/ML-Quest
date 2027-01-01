# 役割「式で組み立てる」の 4 つの欄に入れる, 方策を決める課題の式の例. 課題の
# 形の答え (入力データと手がかり) に合う例を選び, 使う人は列の名前と数だけを書き替え
# る. 列の決まっていないデータの例は, 回 (続けて動かした 1 回の番号), 位置, 速
# さ, 力, 報酬の列がある表から始める. 写真を見て動く例は, 写真のフォルダに, 写真
# ごとの角度と操作の表を置いたデータから始める. ロボットの実演の記録では, 例を記
# 録の列に合わせる. 問いの答えから決めるので, 問題の設定のモジュールを読まない
from typing import Mapping, NamedTuple, Optional, Sequence, Union

from ml_quest.compose_names import SHOWN_KINDS, kinds_text

# 例の先頭の行 (# で始まる行は読み飛ばす)
FIRST = "# 列の名前と数を、自分のものに書き替えてください"
FITTED = "# 入れた記録の列に合わせてあります"

# まとめて出す操作と, 続けて動かして確かめる行の数
AHEAD = 10

# 続けて記録した表の, 1 行の状態と, その次の行の状態
STATE = "今 = cat(位置, 速さ, dim=1)"
AFTER = "次の位置, 次の速さ: 位置, 速さ の次の行, 回 ごと"

# 実演をまねる例で, 先の行の操作と前の行の写真に足す書き方. 書かないと, 実演の最後
# と始めの数行が学習に入らず, 終わり方と動かし始め方を学べない. 動きの法則を学ぶ例
# には足さない (最後は動かないという間違った動きを学ぶため)
HELD = ", 足りない行は端の値"

# 今の行までの何行かを続けて並べた値の, 名前の先頭の語
NEAR = "直近の"

# 深度から作ってモデルに渡す, 近い所ほど大きい値の名前の, 終わりの語と, それより近い
# 所を同じとみなす距離 (メートル). 距離のまま渡すと, 物の形より, 遠い所の違いが大きい
NEARNESS, CLOSEST = "の近さ", 0.1

# 次の行の写真の, 名前の先頭の語
NEXT = "次の"

# 記録から学ぶ動きのモデル (今の状態と操作から, 次の行までの変化を当てる)
WORLD = "動きの学習 (W だけ): 100 * mse(W(今, 力), 変化)"
CHANGE = "変化 = cat(次の位置 - 位置, 次の速さ - 速さ, dim=1)"
DRIFT = "次の状態のずれ (小さいほど良い、最良 0): sqrt(mse(W(今, 力), 変化))"

# 続けて動かしたずれと比べる値. 学習する前のモデルは大きく外れるので, それと比べる
# だけでは実際より良く見える
STILL = f"動かないとしたときの {AHEAD} 行先のずれ: sqrt(mse(今, 着いた先))"

# カメラの画像から取り出す特徴の数
FEATURES = 32

# 動きのモデルの中で, 記録したそれぞれの状態から続けて動かした結果
STOPPED = "止まれた割合 (大きいほど良い、最良 1): mean(norm(動き[-1], dim=1) < 0.1)"


class Columns(NamedTuple):
    """
    続けて動かした記録の, 式の例に入れる列

    Attributes
    ----------
    states: tuple[str, ...]
        状態の列の, 式で使う名前
    actions: tuple[str, ...]
        操作の列の, 式で使う名前
    run: str
        続けて動かした 1 回ごとの番号の列の, 式で使う名前
    sizes: Mapping[str, tuple[float, float]]
        状態と操作と報酬の列の名前から, 値の中心と幅
    reward: Optional[str] = None
        報酬の列の, 式で使う名前 (記録に無ければ None)
    success: Optional[str] = None
        成功した行にだけ 1 が付く列の, 式で使う名前 (記録に無いか, 数の報酬があ
        れば None)
    task: Optional[str] = None
        作業の文の列の, 式で使う名前 (作業を区別しない記録では None)
    tasks: tuple[str, ...] = ()
        作業の文. 並びの順が, 種類ごとの番号
    past: int = 0
        まねるモデルに渡す, 前の状態の行の数 (0 は今の状態だけ)
    """
    states: tuple[str, ...]
    actions: tuple[str, ...]
    run: str
    sizes: Mapping[str, tuple[float, float]]
    reward: Optional[str] = None
    success: Optional[str] = None
    task: Optional[str] = None
    tasks: tuple[str, ...] = ()
    past: int = 0


class Pictures(NamedTuple):
    """
    カメラのある実演の記録の, 式の例に入れる名前と数

    Attributes
    ----------
    images: tuple[str, ...]
        カメラの画像の, 式で使う名前
    state: Optional[str]
        状態の列をまとめた名前 (記録に状態が無ければ None)
    action: str
        何歩分かの操作の列をまとめた名前
    steps: int
        まとめた歩数
    sizes: Mapping[str, Sequence[tuple[float, float]]]
        状態と操作の名前から, 列ごとの値の中心と幅 (操作は 1 歩分)
    run: str = "episode"
        1 回の実演ごとの番号の列の, 式で使う名前
    task: Optional[str] = None
        作業の文の列の, 式で使う名前 (作業を区別しない記録では None)
    frames: int = 1
        まねるモデルに渡す, 続けて撮った写真の枚数 (1 は今の写真だけ)
    still: Optional[int] = None
        今の状態のまま動かないことを表す列が, 状態の何列目から始まるか (操作と比
        べられる列が無い記録では None)
    goals: tuple[str, ...] = ()
        目標の写真の, 式で使う名前 (付けていない記録では空)
    past: int = 0
        まねるモデルに渡す, 前の状態の行の数 (0 は今の状態だけ)
    depths: tuple[str, ...] = ()
        images と goals のうち, 測った距離で使う深度の, 式で使う名前
    """
    images: tuple[str, ...]
    state: Optional[str]
    action: str
    steps: int
    sizes: Mapping[str, Sequence[tuple[float, float]]]
    run: str = "episode"
    task: Optional[str] = None
    frames: int = 1
    still: Optional[int] = None
    goals: tuple[str, ...] = ()
    past: int = 0
    depths: tuple[str, ...] = ()


# カメラのある記録に合わせた例を入れる, 課題の種類 (form.motion_kind の値) と, その
# 例の種類. 写真を入力データに選んでいなくても, カメラのある記録なら写真も使う例にする
PICTURED = {"pictures": "pictures", "imitation": "pictures", "world": "world"}


# 操作が次に向かう場所の記録で, 今の状態をそのまま答えたときの差の名前
STILL_NAME = "今の状態のまま動かないと答えたときの差"

# 前の状態を使って答えているかを見る, 確かめる値の名前
SAME_NAME = "前の状態を今と同じにして渡したときの差"


def pictured(
    made: str, images: Sequence[str], truth: str, still: Optional[str] = None
) -> dict[str, str]:
    """
    写真を見て実演をまねる式の, 小さくするものと確かめる値を作る関数

    Parameters
    ----------
    made: str
        モデルが出す操作の式
    images: Sequence[str]
        モデルに渡す画像の名前
    truth: str
        実演の操作の名前
    still: Optional[str] = None
        動かないことを表す操作の式 (実演の操作と比べられなければ None)

    Returns
    ----------
    fields: dict[str, str]
        欄の名前 terms と measures から, 書く行
    """
    # 写真を見ずに答えたときの差. 状態だけで操作がほとんど決まる記録では, 写真を
    # 使わなくても, 平均の操作よりずっと良く見える
    given = made.removeprefix("P(").removesuffix(")").split(", ")
    blind = ", ".join(
        f"0 * {name} + mean({name}, dim=0, keepdim=True)" if name in images
        else name for name in given
    )
    measures = [
        f"実演の操作との差 (小さいほど良い、最良 0): sqrt(mse({made}, {truth}))",
        "いつも平均の操作を答えたときの差: "
        f"sqrt(mean(({truth} - mean({truth}, dim=0, keepdim=True))^2))",
        *([] if still is None else [
            f"{STILL_NAME}: sqrt(mean(({truth} - {still})^2))"
        ]),
        f"どの件にも平均の写真を渡したときの差: sqrt(mse(P({blind}), {truth}))"
    ]
    fields = {"terms": f"実演のまね: mse({made}, {truth})",
              "measures": "\n".join(measures)}

    return fields


# 例の名前 (form.motion_kind の値) から, 4 つの欄の例
MOTION_DRAFTS: dict[str, dict[str, str]] = {
    # 操作と報酬の付いた記録. 記録に無い操作の良さは当てにならないので, 記録した
    # 操作のうち, 今の動かし方より良いものほど強くまねる (advantage-weighted
    # actor-critic). 重みの exp は大きくなりすぎるので, 上限を付ける
    "rewards": {
        "names": f"""{FIRST}
{AFTER}
{STATE}
次の今 = cat(次の位置, 次の速さ, dim=1)
P: モデル 2 -> 1
Q: モデル 2, 1 -> 1
遅いQ: モデル 2, 1 -> 1, Q を 0.05 で追う
得 = stop(Q(今, 力) - Q(今, P(今)))
重み = exp(min(3 * 得 / mean(abs(得)), 4))""",
        "terms": "価値 (Q だけ): mse(Q(今, 力), 0.1 * 報酬 + 0.95 * 遅いQ("
        "次の今, P(次の今)))\n動かし方 (P だけ): mean(重み * (P(今) - 力)^2)",
        "measures": "記録より良くなる見込み (大きいほど良い): mean(Q(今, P(今))"
        " - Q(今, 力))\n記録した操作との差 (小さいほど良い): sqrt(mse(P(今), "
        "力))",
        "uses": "操作 (力 と並べる): P(今)"
    },
    # 番号で選んだ行動と報酬の付いた記録. 記録に少ない行動の価値を低く見積もる
    # 項も足す (conservative Q-learning)
    "choices": {
        "names": f"""{FIRST}
{AFTER}
{STATE}
次の今 = cat(次の位置, 次の速さ, dim=1)
Q: モデル 2 -> 3
遅いQ: モデル 2 -> 3, Q を 0.05 で追う
番号: reshape([0, 1, 2], 1, 3)
選んだ価値 = sum(Q(今) * (行動 == 番号), dim=1, keepdim=True)
先の価値 = max(遅いQ(次の今), dim=1, keepdim=True)""",
        "terms": "価値: mse(選んだ価値, 0.1 * 報酬 + 0.95 * 先の価値)\n"
        "控えめ: mean(logsumexp(Q(今), dim=1, keepdim=True) - 選んだ価値"
        ")",
        "measures": "記録より良くなる見込み (大きいほど良い): mean(max(Q(今), "
        "dim=1, keepdim=True) - 選んだ価値)\n記録と同じ行動を選んだ割合: "
        "mean(argmax(Q(今), dim=1) == 行動[:, 0])",
        "uses": "選ぶ行動 (行動 と並べる): argmax(Q(今), dim=1)"
    },
    # 操作の付いた記録と, 式で書ける費用. 動きのモデルの中で動かし方を学ぶ. 進め
    # る回数が少ないと, 止まるまでの先を見ないので, 動かし方が弱くなる
    "model": {
        "names": f"""{FIRST}
{AFTER}
{STATE}
{CHANGE}
W: モデル 2, 1 -> 2
P: モデル 2 -> 1
動き: 50 回, 始め 今, 次 動き + W(動き, P(動き))""",
        "terms": f"{WORLD}\n"
        "動かし方 (P だけ): mean(動き^2) + mean(P(動き)^2)",
        "measures": f"{DRIFT}\n{STOPPED}",
        "uses": "操作 (力 と並べる): P(今)"
    },
    # 操作の付いた記録. 動きのモデル (世界モデル) だけを学び, 記録した操作で 10
    # 行分を続けて進めて確かめる
    "world": {
        "names": f"""{FIRST}
{AFTER}
先の力: 力 の 0..9 行先, 回 ごと
着いた位置, 着いた速さ: 位置, 速さ の 10 行先, 回 ごと
{STATE}
{CHANGE}
着いた先 = cat(着いた位置, 着いた速さ, dim=1)
W: モデル 2, 1 -> 2
進めた: 10 回, 始め 今, 次 進めた + W(進めた, reshape(先の力[:, step], -1, 1))""",
        "terms": WORLD,
        "measures": "10 行先の状態のずれ (小さいほど良い、最良 0): sqrt(mse(進"
        f"めた[-1], 着いた先))\n{STILL}\n{DRIFT}",
        "uses": "10 行先の状態: 進めた[-1]"
    },
    # 人の実演. 10 行分の操作をまとめて出し, 動きのモデルの中で動かして確かめる
    "imitation": {
        "names": f"""{FIRST}
{AFTER}
先の力: 力 の 0..9 行先, 回 ごと{HELD}
{STATE}
{CHANGE}
W: モデル 2, 1 -> 2
P: モデル 2 -> 10
動き: 50 回, 始め 今, 次 動き + W(動き, P(動き)[:, :1])""",
        "terms": f"{WORLD}\n実演のまね (P だけ): mse(P(今), 先の力)",
        "measures": f"{STOPPED}\n{DRIFT}\n実演との差 (小さいほど良い、最良 0"
        "): sqrt(mse(P(今), 先の力))",
        "uses": "次の 10 行分の操作: P(今)"
    },
    # 写真と, そのときの状態を見て, 人の実演をまねる. 前後の行の値は使わない
    "pictures": {
        "names": f"""{FIRST}
今 = cat(肩の角度, 肘の角度, dim=1)
操作 = cat(肩の操作, 肘の操作, dim=1)
P: モデル image, 今 -> 2""",
        **pictured("P(image, 今)", ("image",), "操作"),
        "uses": "動かす操作 (操作 と並べる): P(image, 今)"
    },
    # 学習済みの動きのモデル. 重みを変えずに, その中で目標に着く操作の並びを求め
    # る (model predictive control の 1 回分). 中心と幅は, 記録の値を割ってから学
    # んだモデル (fitted_drafts の例) にも, 同じ割り方で渡すため
    "plan": {
        "names": """# 重みの場所、始めの状態、目標、操作の数と範囲を、自分のものに書き替えてください
W: モデル 2, 1 -> 2, 固定, 重み outputs/final_model.pt
状態の中心: [0, 0]
状態の幅: [1, 1]
操作の中心: [0]
操作の幅: [1]
始めの状態 = ([[0.8, -0.5]] - 状態の中心) / 状態の幅
目標 = ([0, 0] - 状態の中心) / 状態の幅
操作: 求める 60 x 1 x 1, -3..3, 始め 0
動き: 60 回, 始め 始めの状態, 次 動き + W(動き, 操作[step])""",
        "terms": "目標に着く (最後の状態): mean((動き[-1] - 目標)^2)\n操作の大きさ: "
        "0.01 * mean(操作^2)",
        "measures": "着いた先と目標のずれ (小さいほど良い、最良 0): "
        "norm(動き[-1] - 目標)",
        "uses": "操作の並び: 操作[:, 0] * 操作の幅 + 操作の中心\n"
        "予想した動き: 動き[:, 0] * 状態の幅 + 状態の中心"
    },
    # 記録の無い, 障害物を避ける道
    "path": {
        "names": "# 障害物の場所、点の数、範囲を、自分のものに書き替えてくださ"
        "い\n障害物: [[1, 0.1], [2, -0.1], [3, 0.1]]\n道: 求める 20 x 2, "
        "-1..5",
        "terms": """道のり: sum(diff(道, dim=0)^2)
初め: 道[0] = [0, 0]
着く: 道[-1] = [4, 0]
避ける: dist(between(道, 10), 障害物) >= 0.3
歩幅: norm(diff(道, dim=0), dim=1) <= 0.5""",
        "measures": "障害物までの近さ (大きいほど良い): min(dist(between(道, "
        "100), 障害物))",
        "uses": "進み方: 道"
    },
}


def motion_drafts(
    columns: Union[Columns, Pictures, None] = None
) -> dict[str, dict[str, str]]:
    """
    方策を決める課題の式の例を, 入れた記録の列に合わせて返す関数

    Parameters
    ----------
    columns: Union[Columns, Pictures, None] = None
        記録の列か, カメラのある記録の名前 (列の決まっていないデータか, データ
        を入れる前なら None)

    Returns
    ----------
    drafts: dict[str, dict[str, str]]
        例の名前 (form.motion_kind の値) から, 欄の名前ごとの例
    """
    if isinstance(columns, Pictures):
        made = {"pictures": picture_draft(columns),
                "world": picture_world(columns)}
        fitted = {kind: made[name] for kind, name in PICTURED.items()}
    else:
        fitted = {} if columns is None else fitted_drafts(columns)
    drafts = {**MOTION_DRAFTS, **fitted}

    return drafts


def picture_draft(pictures: Pictures) -> dict[str, str]:
    """
    入れたカメラのある記録に合わせた, 写真を見て動く式の例を作る関数

    Parameters
    ----------
    pictures: Pictures
        記録の名前と数

    Returns
    ----------
    draft: dict[str, str]
        欄の名前ごとの例
    """
    state, action, steps = pictures.state, pictures.action, pictures.steps
    count = len(pictures.sizes[action])
    seen = (*seen_images(pictures), *pictures.goals)
    images = given_images(pictures, seen)
    given = [*images]
    lines = [FITTED, *frame_lines(pictures), *past_lines(pictures),
             *nearness_lines(pictures, seen)]
    if state:
        lines += listed_lines("状態の", pictures.sizes[state])
    lines += listed_lines("操作の", pictures.sizes[action])
    if state and pictures.past:
        # 続けて記録した状態は, 行の順に 1 本に並んでいる
        rows, size = pictures.past + 1, len(pictures.sizes[state])
        given.append("今まで")
        lines += [f"直近 = (reshape({NEAR}{state}, -1, {rows}, {size}) - 状態の中"
                  "心) / 状態の幅", f"今まで = reshape(直近, -1, {rows * size})"]
    elif state:
        given.append("今")
        lines.append(f"今 = ({state} - 状態の中心) / 状態の幅")

    # 作業を渡さないと, 作業がいくつもある記録では, その平均の動きを学ぶ
    given += [pictures.task] if pictures.task else []
    chunk = f"reshape({action}, -1, {steps}, {count})" if steps > 1 else action
    size = f"{steps} x {count}" if steps > 1 else count
    lines += [f"先の操作 = ({chunk} - 操作の中心) / 操作の幅",
              f"P: モデル {', '.join(given)} -> {size}"]

    # 使う値は元の大きさに戻す. 続けて動かすときに使うのは, 初めの 1 歩から
    made, back = f"P({', '.join(given)})", "操作の幅 + 操作の中心"
    uses = f"動かす操作 ({action} と並べる): {made} * {back}"
    if steps > 1:
        uses = (f"動かす操作 ({action}[:, :{count}] と並べる): {made}[:, 0] * "
                f"{back}\n次の {steps} 歩分の操作: {made} * {back}")
    draft = {"names": "\n".join(lines),
             **pictured(made, images, "先の操作", still_action(pictures)),
             "uses": uses}

    return draft


def still_action(pictures: Pictures) -> Optional[str]:
    """
    今の状態のまま動かないことを表す, 操作の式を作る関数

    Parameters
    ----------
    pictures: Pictures
        記録の名前と数

    Returns
    ----------
    still: Optional[str]
        例の「先の操作」と引き算できる式 (状態と操作を比べられない記録では
        None)
    """
    start, now = pictures.still, pictures.state
    if start is None or now is None:
        return None
    count = len(pictures.sizes[pictures.action])
    if count < len(pictures.sizes[now]):
        now = f"{now}[:, {start}:{start + count}]"

    # まとめて出す歩の, どの歩の操作とも比べる
    if pictures.steps > 1:
        now = f"reshape({now}, -1, 1, {count})"
    still = f"({now} - 操作の中心) / 操作の幅"

    return still


def seen_images(pictures: Pictures) -> tuple[str, ...]:
    """
    まねるモデルに渡す画像の名前を返す関数

    Parameters
    ----------
    pictures: Pictures
        記録の名前と数

    Returns
    ----------
    names: tuple[str, ...]
        カメラごとの名前 (2 枚以上を渡すなら, frame_lines が付ける名前)
    """
    names = pictures.images if pictures.frames == 1 else tuple(
        f"{NEAR}{name}" for name in pictures.images
    )

    return names


def is_depth_image(pictures: Pictures, name: str) -> bool:
    """
    画像の名前が, 測った距離で使う深度かを返す関数

    Parameters
    ----------
    pictures: Pictures
        記録の名前と数
    name: str
        カメラの画像の名前か, 前後の行の画像に付けた名前

    Returns
    ----------
    depth: bool
        深度なら True
    """
    depth = name.removeprefix(NEAR).removeprefix(NEXT) in pictures.depths

    return depth


def given_images(
    pictures: Pictures, names: Sequence[str]
) -> tuple[str, ...]:
    """
    モデルに渡す値の名前を返す関数

    Parameters
    ----------
    pictures: Pictures
        記録の名前と数
    names: Sequence[str]
        画像の名前

    Returns
    ----------
    given: tuple[str, ...]
        写真ならそのままの名前, 深度なら, nearness_lines が付ける名前
    """
    given = tuple(
        f"{name}{NEARNESS}" if is_depth_image(pictures, name) else name
        for name in names
    )

    return given


def nearness_lines(pictures: Pictures, names: Sequence[str]) -> list[str]:
    """
    深度を, 近い所ほど大きい値に直して, 名前を付ける行を作る関数

    Parameters
    ----------
    pictures: Pictures
        記録の名前と数
    names: Sequence[str]
        画像の名前

    Returns
    ----------
    lines: list[str]
        深度ごとの行 (深度が無ければ空). 測れた画素が 1 つも無い画像の 0 は, 一番近
        い所と間違えないように 0 のまま残す
    """
    lines = [f"{given} = where({name} > 0, 1 / max({name}, {CLOSEST}), 0)"
             for given, name in zip(given_images(pictures, names), names)
             if given != name]

    return lines


def frame_lines(pictures: Pictures) -> list[str]:
    """
    続けて撮った写真をカメラごとに並べて, 名前を付ける行を作る関数

    Parameters
    ----------
    pictures: Pictures
        記録の名前と数

    Returns
    ----------
    lines: list[str]
        カメラごとの行 (今の写真だけを渡すなら空)
    """
    lines = [] if pictures.frames == 1 else [
        moved_line([made], [name], f" {pictures.frames - 1}..0 行前",
                   pictures.run) + HELD
        for made, name in zip(seen_images(pictures), pictures.images)
    ]

    return lines


def past_lines(columns: Union[Columns, Pictures]) -> list[str]:
    """
    前の状態と今の状態を続けて並べて, 名前を付ける行を作る関数

    Parameters
    ----------
    columns: Union[Columns, Pictures]
        記録の列か, カメラのある記録の名前

    Returns
    ----------
    lines: list[str]
        行 (今の状態だけを渡すか, 状態の無い記録なら空)
    """
    states = columns.states if isinstance(columns, Columns) else tuple(
        filter(None, [columns.state])
    )
    lines = [moved_line(
        [f"{NEAR}{name}" for name in states], states,
        f" {columns.past}..0 行前", columns.run
    ) + HELD] if columns.past and states else []

    return lines


def recalled_draft(columns: Columns) -> dict[str, str]:
    """
    前の状態も見て, 実演の操作をまねる式の例を作る関数

    動きのモデルは, 今の状態だけから次の状態を当てる. その中で続けて動かしても, 当
    たった瞬間の力のような値は再現できないので, 動きのモデルは使わない

    Parameters
    ----------
    columns: Columns
        記録の列 (past が 1 以上)

    Returns
    ----------
    draft: dict[str, str]
        欄の名前ごとの例
    """
    states, actions, run = columns[:3]
    width, count = (columns.past + 1) * len(states), len(actions)
    ahead = [f"先の{name}" for name in actions]
    known = f", {columns.task}" if columns.task else ""
    names = "\n".join((
        FITTED, *past_lines(columns),
        moved_line(ahead, actions, f" 0..{AHEAD - 1} 行先", run) + HELD,
        *spread_lines("状態の", states, columns.sizes),
        *spread_lines("操作の", actions, columns.sizes),
        f"直近 = {scaled([f'{NEAR}{name}' for name in states], '状態の', 2)}",
        f"今まで = reshape(直近, -1, {width})",
        f"先の操作 = {scaled(ahead, '操作の', 2)}",
        f"P: モデル 今まで{known} -> {AHEAD * count}"
    ))
    made, same = (
        f"reshape(P({given}{known}), -1, {AHEAD}, {count})" for given in (
            "今まで", f"reshape(0 * 直近 + 直近[:, -1:], -1, {width})"
        )
    )
    back = "操作の幅 + 操作の中心"
    draft = {
        "names": names, "terms": f"実演のまね: mse({made}, 先の操作)",
        "measures": "実演の操作との差 (小さいほど良い、最良 0): "
        f"sqrt(mse({made}, 先の操作))\nいつも平均の操作を答えたときの差: "
        "sqrt(mean((先の操作 - mean(先の操作, dim=0, keepdim=True))^2))\n"
        f"{SAME_NAME}: sqrt(mse({same}, 先の操作))",
        "uses": f"動かす操作 ({', '.join(actions)} と並べる): {made}[:, 0] * "
        f"{back}\n次の {AHEAD} 行分の操作: {made} * {back}"
    }

    return draft


def picture_world(pictures: Pictures) -> dict[str, str]:
    """
    入れたカメラのある記録に合わせた, 動きのモデル (世界モデル) の例を作る関数

    今の写真と状態と操作から, 次の時刻の状態と, 次の写真の特徴を当てる. 写真の画素
    は当てない. 特徴がどの写真でも同じ値になると, 当てるのが簡単になるだけなので,
    特徴を写真ごとに散らばらせる式も足す (JEPA と VICReg の形). 続いた写真はよく似
    ているので, 状態も特徴も, 今からの変化を当てる. 特徴をそのまま当てると, 次も今
    と同じと答えるのとほとんど変わらない所で学習が止まりやすい

    Parameters
    ----------
    pictures: Pictures
        記録の名前と数

    Returns
    ----------
    draft: dict[str, str]
        欄の名前ごとの例
    """
    state, action, run = pictures.state, pictures.action, pictures.run
    count, seen = len(pictures.sizes[action]), pictures.images
    later = [f"{NEXT}{name}" for name in seen]
    images, after = (given_images(pictures, names) for names in (seen, later))
    given, lines = ["特徴", "操作"], [FITTED]
    if state:
        given.insert(1, "今")
        lines += listed_lines("状態の", pictures.sizes[state])
    lines += listed_lines("操作の", pictures.sizes[action])
    lines += [moved_line([made], [name], "次の行", run)
              for made, name in zip(later, seen)]
    lines += nearness_lines(pictures, [*seen, *later])
    if state:
        lines += [moved_line(["次の状態"], [state], "次の行", run),
                  f"今 = ({state} - 状態の中心) / 状態の幅",
                  "変化 = (次の状態 - 状態の中心) / 状態の幅 - 今"]
    first = action if pictures.steps == 1 else f"{action}[:, :{count}]"
    lines += [
        f"操作 = ({first} - 操作の中心) / 操作の幅",
        f"E: モデル {', '.join(images)} -> {FEATURES}",
        f"特徴 = E({', '.join(images)})", f"次の特徴 = E({', '.join(after)})",
        f"W: モデル {', '.join(given)} -> {FEATURES}",
        f"予測 = 特徴 + W({', '.join(given)})",
        "ずれ = 特徴 - mean(特徴, dim=0, keepdim=True)",
        f"重なり = mean(reshape(ずれ, -1, {FEATURES}, 1) * reshape(ずれ, -1, 1, "
        f"{FEATURES}), dim=0)"
    ]
    terms = [
        "次の特徴の予測: mse(予測, stop(次の特徴))",
        "特徴の散らばり: mean(relu(1 - std(特徴, dim=0)))",
        "特徴の重なり: 0.04 * (sum(重なり^2) - sum(mean(ずれ^2, dim=0)^2)) / "
        f"{FEATURES}"
    ]
    measures = [
        "次の特徴との差 (小さいほど良い、最良 0): sqrt(mse(予測, 次の特徴))",
        "次も今と同じと答えたときの特徴の差: sqrt(mse(特徴, 次の特徴))",
        "写真ごとの特徴の散らばり: mean(std(特徴, dim=0))"
    ]
    uses = ["次の写真の特徴: 予測", "今の写真の特徴: 特徴"]
    if state:
        size = len(pictures.sizes[state])
        lines.append(f"S: モデル {', '.join(given)} -> {size}")
        moved = f"S({', '.join(given)})"
        terms.insert(0, f"次の状態の予測: mse({moved}, 変化) / mean(変化^2)")
        measures[:0] = [
            "次の状態のずれ (小さいほど良い、最良 0、最良の時点を選ぶ): "
            f"sqrt(mse({moved}, 変化))",
            "動かないとしたときの次の状態のずれ: sqrt(mean(変化^2))"
        ]
        uses.insert(0, f"次の時刻の状態 (次の状態 と並べる): (今 + {moved}) * 状"
                    "態の幅 + 状態の中心")
    draft = {"names": "\n".join(lines), "terms": "\n".join(terms),
             "measures": "\n".join(measures), "uses": "\n".join(uses)}

    return draft


def fitted_drafts(columns: Columns) -> dict[str, dict[str, str]]:
    """
    入れた記録の列に合わせた, 式の例を作る関数

    状態と操作は, 記録の値の中心を引き, 幅で割ってからモデルに渡す. 角度の度や
    画像の画素のように値の大きい列があると, 学習が進まないため

    Parameters
    ----------
    columns: Columns
        記録の列

    Returns
    ----------
    drafts: dict[str, dict[str, str]]
        例の名前から, 欄の名前ごとの例 (番号で選ぶ行動と, 記録の無い課題の例は
        入れない)
    """
    states, actions, run = columns[:3]
    size, count = len(states), len(actions)
    after, ends = ([f"{head}{name}" for name in states]
                   for head in ("次の", "着いた"))
    ahead = [f"先の{name}" for name in actions]

    # どの例にも要る行. 値の中心と幅は, 記録から決まった数を書く
    start = "\n".join((
        FITTED, moved_line(after, states, "次の行", run),
        *spread_lines("状態の", states, columns.sizes),
        *spread_lines("操作の", actions, columns.sizes),
        f"今 = {scaled(states, '状態の')}", f"次の今 = {scaled(after, '状態の')}",
        "変化 = 次の今 - 今", f"操作 = {scaled(actions, '操作の')}"
    ))

    # 作業がいくつもある記録では, 動かし方と良さに, 作業も渡す. 渡さないと, 作業の
    # 平均の動きを学ぶ
    known = f", {columns.task}" if columns.task else ""
    policy, critic = (f"今{known}", f"今, 操作{known}") if known else (
        f"{size}", f"{size}, {count}"
    )
    move = f"P(今{known})"

    # 着いてほしい状態と, 報酬
    goal = f"目標 = ([{', '.join('0' * size)}] - 状態の中心) / 状態の幅"
    rated, value = rated_lines(
        columns, goals_line(columns) if goals_apart(columns) else goal
    )

    # 何行も先まで続けて動かす例に要る行. まねる例では, 実演が終わった後は, 終わり
    # の場所にいるとみなす
    longer = {kind: "\n".join((
        start, moved_line(ends, states, f" {AHEAD} 行先", run) + edge,
        moved_line(ahead, actions, f" 0..{AHEAD - 1} 行先", run) + edge,
        f"着いた先 = {scaled(ends, '状態の')}",
        f"先の操作 = {scaled(ahead, '操作の', 2)}"
    )) for kind, edge in (("world", ""), ("imitation", HELD))}
    model = f"W: モデル {size}, {count} -> {size}"
    world = "動きの学習 (W だけ): mse(W(今, 操作), 変化) / mean(変化^2)"
    drift = ("次の状態のずれ (小さいほど良い、最良 0): "
             "sqrt(mse(W(今, 操作), 変化))")
    given = f"動かす操作 ({', '.join(actions)} と並べる): "
    back = "操作の幅 + 操作の中心"
    chunk = f"reshape({move}, -1, {AHEAD}, {count})"

    drafts = {
        "rewards": {
            "names": f"""{start}
{rated}
P: モデル {policy} -> {count}
Q: モデル {critic} -> 1
遅いQ: モデル {critic} -> 1, Q を 0.05 で追う
得 = stop(Q(今, 操作{known}) - Q(今, {move}{known}))
重み = exp(min(3 * 得 / mean(abs(得)), 4))""",
            "terms": f"価値 (Q だけ): mse(Q(今, 操作{known}), {value})\n動かし方"
            f" (P だけ): mean(重み * ({move} - 操作)^2)",
            "measures": "記録より良くなる見込み (大きいほど良い): mean(Q(今, "
            f"{move}{known}) - Q(今, 操作{known}))\n記録した操作との差 (小さい"
            f"ほど良い): sqrt(mse({move}, 操作))",
            "uses": f"{given}{move} * {back}"
        },
        "model": {
            "names": f"""{start}
{goal}
{model}
P: モデル {size} -> {count}
動き: 50 回, 始め 今, 次 動き + W(動き, P(動き))""",
            "terms": f"{world}\n動かし方 (P だけ): mean((動き - 目標)^2) + 0.1 "
            "* mean(P(動き)^2)",
            "measures": f"{drift}\n着いた先と目標のずれ (小さいほど良い、最良 "
            "0): sqrt(mean((動き[-1] - 目標)^2))",
            "uses": f"{given}P(今) * {back}"
        },
        "world": {
            "names": f"""{longer["world"]}
{model}
進めた: {AHEAD} 回, 始め 今, 次 進めた + W(進めた, 先の操作[:, step])""",
            "terms": world,
            "measures": f"{AHEAD} 行先の状態のずれ (小さいほど良い、最良 0): "
            f"sqrt(mse(進めた[-1], 着いた先))\n{STILL}\n{drift}",
            "uses": f"{AHEAD} 行先の状態 ({', '.join(ends)} と並べる): 進めた[-1]"
            " * 状態の幅 + 状態の中心"
        },
        "imitation": {
            "names": f"""{longer["imitation"]}
{model}
P: モデル {policy} -> {AHEAD * count}
動き: {AHEAD} 回, 始め 今, 次 動き + W(動き, P(動き{known})[:, :{count}])""",
            "terms": f"{world}\n実演のまね (P だけ): mse({chunk}, 先の操作)",
            "measures": f"続けて {AHEAD} 行動かしたときの実演とのずれ (小さいほ"
            f"ど良い、最良 0): sqrt(mse(動き[-1], 着いた先))\n{STILL}\n{drift}"
            "\n実演の操作との差 (小さいほど良い、最良 0): "
            f"sqrt(mse({chunk}, 先の操作))",
            "uses": f"{given}{move}[:, :{count}] * {back}\n次の {AHEAD} 行分の操"
            f"作: {chunk} * {back}"
        }
    }
    if columns.past:
        drafts["imitation"] = recalled_draft(columns)

    return drafts


def goals_apart(columns: Columns) -> bool:
    """
    報酬から学ぶ例で, 着いてほしい状態を作業ごとに書く行を入れるかを返す関数

    Parameters
    ----------
    columns: Columns
        記録の列

    Returns
    ----------
    apart: bool
        作業ごとに書く行を入れるか (報酬か成功の列があれば, 目標は書かない. 作
        業の種類が多く, 番号の全てを画面に出せなければ, 目標は 1 つにする)
    """
    few = columns.task is not None and len(columns.tasks) <= SHOWN_KINDS
    apart = few and columns.reward is columns.success is None

    return apart


def goals_line(columns: Columns) -> str:
    """
    着いてほしい状態を, 作業ごとに書く行を作る関数

    Parameters
    ----------
    columns: Columns
        記録の列 (goals_apart が True のもの)

    Returns
    ----------
    goals: str
        番号の順の一覧と, その行の作業の目標を引く行. 作業の文の改行は空白にする
    """
    size = len(columns.states)
    state = f"[{', '.join('0' * size)}]"
    texts = kinds_text([" ".join(text.split()) for text in columns.tasks])
    goals = (
        "# 行き先には、着いてほしい状態を、作業の番号の順に書きます "
        f"({texts})\n行き先: [{', '.join([state] * len(columns.tasks))}]\n"
        f"目標 = (reshape(行き先[{columns.task}], -1, {size}) - 状態の中心) / 状"
        "態の幅"
    )

    return goals


def rated_lines(columns: Columns, goal: str) -> tuple[str, str]:
    """
    報酬を決める行と, その先の見込みまで足した式を作る関数

    Parameters
    ----------
    columns: Columns
        記録の列
    goal: str
        着いてほしい状態を書く行

    Returns
    ----------
    rated: str
        報酬を決める行
    value: str
        今の報酬に, 次の行からの良さの見込みを足した式
    """
    known = f", {columns.task}" if columns.task else ""
    later = f"遅いQ(次の今, P(次の今{known}){known})"
    if columns.reward is not None:
        rated = "\n".join((
            *spread_lines("報酬の", [columns.reward], columns.sizes),
            f"報酬 = {scaled([columns.reward], '報酬の')}"
        ))
        value = f"0.1 * 報酬 + 0.95 * {later}"
    elif columns.success is not None:
        # 成功した行で 1 回が終わる記録では, その行に次の行が無いので学習に使え
        # ない. 1 つ前の行で, 次の行の印を使う
        rated = moved_line(["次の成功"], [columns.success], "次の行",
                           columns.run)
        value = f"次の成功 + 0.95 * (1 - 次の成功) * {later}"
    else:
        # 報酬の列が無い記録では, 着いてほしい状態までのずれから計算する
        rated = f"{goal}\n報酬 = -mean((次の今 - 目標)^2, dim=1, keepdim=True)"
        value = f"0.1 * 報酬 + 0.95 * {later}"

    return rated, value


def moved_line(
    names: Sequence[str], columns: Sequence[str], rows: str, run: str
) -> str:
    """
    前後の行の値に名前を付ける行を作る関数

    Parameters
    ----------
    names: Sequence[str]
        付ける名前
    columns: Sequence[str]
        値を取る列
    rows: str
        どの行か (「次の行」や「 0..9 行先」. 数で始まるときは空白を先に置く)
    run: str
        続けて動かした 1 回ごとの番号の列

    Returns
    ----------
    line: str
        行
    """
    line = f"{', '.join(names)}: {', '.join(columns)} の{rows}, {run} ごと"

    return line


def listed_lines(
    head: str, sizes: Sequence[tuple[float, float]]
) -> list[str]:
    """
    まとめた列の, 値の中心と幅に名前を付ける行を作る関数

    Parameters
    ----------
    head: str
        付ける名前の先頭の語
    sizes: Sequence[tuple[float, float]]
        列ごとの, 値の中心と幅

    Returns
    ----------
    lines: list[str]
        中心の行と, 幅の行
    """
    names = [str(number) for number in range(len(sizes))]
    lines = spread_lines(head, names, dict(zip(names, sizes)))

    return lines


def spread_lines(
    head: str, names: Sequence[str], sizes: Mapping[str, tuple[float, float]]
) -> list[str]:
    """
    列ごとの値の中心と幅に, 名前を付ける行を作る関数

    Parameters
    ----------
    head: str
        付ける名前の先頭の語
    names: Sequence[str]
        列の名前
    sizes: Mapping[str, tuple[float, float]]
        列の名前から, 値の中心と幅

    Returns
    ----------
    lines: list[str]
        中心の行と, 幅の行
    """
    lines = [
        f"{head}{word}: [{', '.join(f'{sizes[name][k]:g}' for name in names)}]"
        for k, word in enumerate(("中心", "幅"))
    ]

    return lines


def scaled(names: Sequence[str], head: str, dim: int = 1) -> str:
    """
    列を並べ, 中心を引いて幅で割る式を作る関数

    Parameters
    ----------
    names: Sequence[str]
        並べる値の名前
    head: str
        中心と幅の名前の先頭の語
    dim: int = 1
        並べる軸 (2 なら, 何行分も続いた値を並べる)

    Returns
    ----------
    text: str
        式
    """
    joined = ", ".join(names)
    if dim == 2:
        text = f"stack({joined}, dim=2)"
    elif len(names) > 1:
        text = f"cat({joined}, dim=1)"
    else:
        text = joined

    return f"({text} - {head}中心) / {head}幅"
