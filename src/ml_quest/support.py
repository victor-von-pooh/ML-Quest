# 課題の形の答えから, 学習のコードを書き出せるか, 書き出せないなら何が足り
# ないかを答える. 段に分ければ学べるかどうかも答える. データは読まず, 答えと
# テンプレートの表 (form.py の TEMPLATES) だけで決める. 答えを, 事実と違うものに変え
# るようには勧めない
from itertools import combinations
from typing import Optional, Sequence, Union

from ml_quest.compose_clouds import CLOUD
from ml_quest.compose_depths import depth_sentences
from ml_quest.compose_drafts import placed_kind
from ml_quest.compose_lines import FIELDS
from ml_quest.compose_motion_drafts import (
    FEATURES, HELD, PICTURED, SAME_NAME, STILL_NAME, Columns, Pictures,
    frame_lines, given_images, goals_apart, past_lines, seen_images
)
from ml_quest.compose_names import MAX_NAMES
from ml_quest.form import (
    AXES, COMPOSE, CONTENT_MATERIALS, DECIDING, FORM_NAMES, GIVEN, OWN, SHORT,
    SHORT_STEP, SOLVED, SOLVED_KEEPS, TEMPLATES, WIDER_TEMPLATES,
    WRITTEN_SHAPES, answer_names, derived_values, distance, exact_templates,
    is_exact, is_near, joined_values, known_values, language_kind,
    makes_solid, matched_values, missed_axes, missing_needs, motion_kind,
    needs_sentences, own_words, role_label, role_rows, uncovered, unused_text,
    values_points, with_derived
)
from ml_quest.materials import added_materials
from ml_quest.names import OUTPUT_NAMES, ROLE_NAMES
from ml_quest.parts import must_join, require_single
from ml_quest.place_kinds import MOST_KINDS
from ml_quest.problem import (
    KEEPS_KEY, active_value, chosen_steps, cloud_names, content_kind_of,
    count_values, demonstrations_of, follows_demonstrations, form_answers,
    get_value, holds_graphs, is_answered, moving_draft, picks_behavior,
    point_goals, point_values, read_goal, recorded_columns, steps_fault,
    talk_names, value_names, worded_draft
)
from ml_quest.questions import (
    AHEAD_TITLE, BY_ID, FRAMES_TITLE, GOAL_TITLE, PART, PAST_TITLE,
    POINT_GOALS_TITLE, TOGETHER
)
from ml_quest.verdict import spaced

# 実演をまねる課題で, データを入れる前に伝える入れ方
RECORDED_HINT = (
    "ロボットの実演の記録を LeRobot の形のフォルダで入れると、正解にする"
    "行動、学習に使う列、レシピに足す入力データ、実演ごとの分割が自動で決まります。"
)

# テンプレートの役割の問いの識別子
ROLE_KEY = f"{PART}.role"

# 答えを見る部品 (values と, 使わない答えを並べる順)
SEEN_AXES = (*AXES, "traits")

# 段に分けたときに, その段で使うものだけを答える部品. 入力データと条件は, どの段
# でも同じとみなす (どの段のものかは, 答えだけでは分からないため)
STAGE_AXES = ("keeps", "clues")

# 最後の段にしか置けないテンプレートの型. 発注の数や値段を選ぶ決まり (損得と制約の
# 答え) が要り, その答えは最後の段だけが持つため. 何かを決める課題では, 効果の
# 見積もりにも, 効果の上位から配る決まりが要る
LAST_ONLY = ("demand", "price")
LAST_TO_DECIDE = ("uplift",)

# 段の分け方を選ぶときに, 途中で残すテンプレートの組の数の上限
MOST_PLANS = 200

# ほかの出すものの形にも答える出力の形. 分布を学ぶテンプレートは 0.5 の分位点を点の
# 予測として出すので, 値と点数にも答える. クラスを学ぶテンプレートはクラスごとの確率
# も出すので, 点数にも答える. 先の値の並びには答えない (分布のテンプレートの正解の
# 列は 1 つだけのため)
ALSO_ANSWERED = {"distribution": ("value", "score"), "class": ("score",)}

# テンプレートが受け持つ条件のうち, 出力の形によっては付かないもの (座標は正解の列が
# 2 つ以上で, 不確かさの幅を測らない)
LOST_TRAITS = {"position": ("uncertainty",)}

# 文を出すテンプレートが中身だけを読む入力データ (表と一緒に選んでも, 表の列は学習に使わ
# ない. テキストは表の 1 列にあることがあるので, 表と一緒に選べる)
READ_ALONE = ("image", "wave")

# テンプレートの型と出力の形から, テンプレートが学ぶことの短い名前 (役割の名前と同じに
# なるものは入れない)
LEARNED_NAMES = {
    ("column", "class"): "クラスの予測",
    ("column", "value"): "値の予測",
    ("column", "distribution"): "分布の予測",
    ("column", "position"): "座標の予測",
    ("anomaly", "value"): "異常の検知",
    ("demand", "distribution"): "需要の予測",
    ("items", "region"): "領域の予測",
    ("items", "shape"): "点群の予測",
    ("assembly", "text"): "文の予測",
    ("assembly", "segments"): "時間の区間の予測",
    ("assembly", "audio"): "雑音の除去",
    ("assembly", "array"): "数値の配列の予測",
    ("generate", "image"): "画像の生成",
    ("table", "table"): "表の生成",
    ("uplift", "effect"): "行動の効果の見積もり",
    ("price", "effect"): "値段の効果の見積もり",
    ("policy", "effect"): "強化学習",
}

# 出すものの形の選択肢が指すもののうち, テンプレートが出せないもの (選択肢の言葉より
# テンプレートの出力のほうが狭いときに伝える)
LIMITS = {
    ("column", "position"): "出せるのは 1 件ごとに決まった数の座標だけで、数の"
    "変わるバウンディングボックスは出せません。",
    ("items", "shape"): "出せる 3D の形は点群だけです。",
    ("generate", "image"): "作れるのは画像だけで、動画は作れません。",
    ("table", "table"): "作れるのは表のデータだけです。",
    ("demand", "distribution"): "学べるのは、商品ごと、日ごとの販売数から当てる"
    "需要だけです。",
    ("price", "effect"): "学べるのは、値段をいくつか試した記録から見積もる、値段"
    "ごとの売れ行きだけです。",
}

# 入力データのうち, テンプレートが読めないもの. 環境の観測や撮影の中の写真のように, 答え
# からは読めないと分からない入力データがあるので, 合うと答えるときにも伝える
UNREAD = {
    ("policy", "effect"): "観測に使えるのは数値の並びだけで、画像や点群はまだ"
    "使えません。",
    ("items", "shape"): "学習に使うのは深度とカメラの位置だけで、写真の色や模様は"
    "使いません。",
}

# 決まった書き方の文として学ぶ形 (form.py の WRITTEN_SHAPES) ごとの, 書き方の
# 例と, 学習の結果からは分からないこと. 学習の結果は正解の文との文字の違いで
# 数えるので, 数字が 1 文字だけ違い, 穴の位置がずれた図面も良い値になる.
# 2 つ以上の形を並べても, 何が動くのかが分かるように, 主語を省かない
WRITTEN_FORMS = {
    "drawing": ("SVG や CAD のプログラムのような",
                "図面として開けるか、寸法が合うか"),
    "program": ("Python のコードや LaTeX の式のような",
                "プログラムが動くか、式の答えが合うか"),
    "graph": ("頂点と辺を並べた JSON のような",
              "JSON として読めるか、つながりが合うか"),
    "plan": ("行うことを順に並べた箇条書きや JSON のような",
             "手順を実行できるか、制約を守るか"),
}

# 成果物のうち, 学習のコードが作るモデルを使って自分で求めるもの (テンプレートの
# 表の derived) ごとの, モデルの使い方の文. 学習したモデルか出力が, そのまま
# 成果物になることがある 3 つは, そうでないときだけの文にする
DERIVED_STEPS = {
    "solution": "{model}の出力がそのまま「{name}」にならないときは、出力を"
    "使って自分で求めてください。",
    "scene": "{model}の出力がそのまま「{name}」にならないときは、出力を使って"
    "自分で求めてください。",
    "system": "「{name}」は、{model}を部品に使って自分で組み立ててください。",
    "foundation": "「{name}」がデータセットやベンチマークなどのときは、"
    "{model}を使って自分で用意してください。",
}

# 部品ごとの, テンプレートの説明に使う言い方 (続ける形と, テンプレートにかかる形. 並べる順)
PHRASES = {
    "materials": ("を受け取り", "を受け取る"),
    "clues": ("を手がかりに学び", "を手がかりに学ぶ"),
    "shapes": ("を出し", "を出す"),
    "keeps": ("を残し", "を残す"),
}

# 学ばないことを表す手がかりの値
UNLEARNED = {"clues": "unlearned"}

# 始点にできるテンプレートも無いときの, 結論の書き出し. テンプレートが無いことから書くと, 学習
# のコードを書き出せないと受け取られるため, 式で書けることを先に伝える
NO_TEMPLATE = (f"良し悪しを数の式で書けるなら、「{ROLE_NAMES[COMPOSE]}」で学習の"
               "コードを書き出せます。この課題に使えるテンプレートは、まだありません。")

# 入力データの問いで選んでいなくても, 入れたデータから入力データが分かるときの, 結論の頭
GRAPH_REASON = "入れたデータは、頂点と辺のグラフです。"

# テンプレートが合わない所で, 先に勧めること. どの分野の課題でも, 学習のコードまで進
# めるようにするため
COMPOSE_STEP = (f"「{ROLE_NAMES[COMPOSE]}」を選ぶと、使うものと式を書くだけで"
                "学習のコードを書き出せます。")

# 「式で組み立てる」と「合うテンプレートは無い」の選び分け. 何を式で書けばよいかが分か
# るように, 例を添える
CHOOSE_COMPOSE = ("良し悪しを数の式で書けるなら (例: 元の入力と作り直した出力の差"
                  "を小さくする、方程式を満たす)、"
                  f"「{ROLE_NAMES[COMPOSE]}」を選びます。")

# 学ばずに解か方策を決める課題で, 先に勧めること. 最適化や方程式を解く人は,
# 「学ばない」を選ぶことがある
SOLVE_STEP = (f"良さや条件を式で書けるなら、「{ROLE_NAMES[COMPOSE]}」を選ぶと、使う"
              "ものと式を書くだけで、解くためのコードを書き出せます。")

# 文を出すテンプレートが合う課題で, 続きを書く形の言語モデルを調整したい人に伝えること
LANGUAGE_STEP = (
    "このテンプレートで使うのは、読む側と書く側に分かれたモデル (T5 や MarianMT など) で"
    "す。GPT や Llama のように続きを書く形の言語モデルを調整するなら、"
    f"「{ROLE_NAMES[COMPOSE]}」を選ぶと、式の例が入ります。"
)

# 続きを書く形の言語モデルの調整で, 入れた例の説明 (form.language_kind の値か
# ら)
LANGUAGE_DRAFTS = {
    "answers": "正解の答えを書かせる式",
    "preference": "選ばれた答えと選ばれなかった答えの組から学ぶ DPO の式",
    "distill": "教師のモデルのトークンごとの確率をまねる式",
    "texts": "文の続きを当てる式",
}

# 方策を決める課題で, 入れた例の説明と, 式だけで書いた課題の結論の文
# (form.motion_kind の値から)
MOTION_DRAFTS = {
    "rewards": ("操作の良さ (先までの報酬の見込み) と、それが良くなる操作を、記録"
                "だけから学ぶ式", "報酬の付いた記録だけから動かし方を学ぶ課題"),
    "choices": ("行動ごとの良さ (先までの報酬の見込み) を記録だけから学び、一番良"
                "い行動を選ぶ式", "報酬の付いた記録だけから行動の選び方を学ぶ課"
                "題"),
    "model": ("記録から動きのモデルを学び、その中で続けて動かしながら、動かし方"
              "を学ぶ式", "動きのモデルの中で動かし方を学ぶ課題"),
    "imitation": ("実演をまねる動かし方と、動きのモデルを学び、その中で続けて動"
                  "かして確かめる式", "実演をまねて動かし方を学ぶ課題"),
    "pictures": ("写真とそのときの状態を見て、実演の操作をまねる式",
                 "写真を見て実演をまねる課題"),
    "world": ("操作の付いた記録から、動きのモデル (世界モデル) を学ぶ式", "動きの"
              "モデルを学ぶ課題"),
    "plan": ("学習済みの動きのモデルの中で、目標に着く操作の並びを求める式",
             "動きのモデルで操作を計画する課題"),
    "path": ("障害物を避けて進む道を求める式", "動きを式で解く課題"),
}

# 実演をまねる例で, 前の状態も渡すときの説明 (動きのモデルは学ばない)
RECALLED = "その時刻までの何行かの状態を見て、実演の操作をまねる式"

# そのうち, 報酬の列から学ぶもの
RATED = ("rewards", "choices")

# 実演をまねるテンプレートが合う課題で, 続けて動かした結果も見たい人に伝えること
IMITATION_STEP = (
    "まねた動かし方で続けて動かした結果も見たいなら、"
    f"「{ROLE_NAMES[COMPOSE]}」を選ぶと、同じ記録から動きのモデルも学び、その"
    "中で動かして確かめる式の例が入ります。"
)

# 写真も見て実演をまねるテンプレートが合う課題で, モデルを自分で組まない人に伝えること
PICTURE_STEP = (
    "テンプレートでは、写真と状態の両方を受け取るモデルを、モデルの作成の段階で組みます"
    f"。組まずに進めるなら、「{ROLE_NAMES[COMPOSE]}」を選ぶと、モデルの定義も自"
    "動で決まる式の例が入ります。"
)

# 画像から 3D の形を作る課題で, 撮影が無くても学べる道と, 要るデータの置き方
SOLID_STEP = (
    "カメラの位置と深度が無くても、画像ごとに正解の点群があるなら、"
    f"「{ROLE_NAMES[COMPOSE]}」を選びます。画像から点群を作る式の例が入ります。"
)
SOLID_PLACE = (
    "画像と点群を同じ名前 (001.png と 001.ply など) で 1 つのフォルダに置いて入れ"
    "ると、画像から点群を作る式の例が入ります。点の数は、件ごとに違っても構いません"
    "。"
)
SOLID_DRAFT = (
    "画像から点群を作る式の例を、入れたデータに合わせて入れました。学習したモデル"
    "に新しい画像を渡すと、点の位置 (x, y, z) の並びが返ります。"
)

# 点群の点ごとの値かクラスを求める課題で, 例の入る道と, 要るデータの置き方
VALUES_STEP = (
    "点群の 1 点ずつに、正解の値かクラスの番号があるなら、"
    f"「{ROLE_NAMES[COMPOSE]}」を選びます。点ごとの値を求める式の例が入ります。"
)
VALUES_PLACE = (
    "点群と、点と同じ順に並べた値の配列を同じ名前 (001.ply と 001.npy など) で 1 "
    "つのフォルダに置いて入れると、点ごとの値を求める式の例が入ります。点の数は、件"
    "ごとに違っても構いません。メッシュは、頂点を点群にして置きます。クラスは、0 か"
    "ら始まる番号にします。"
)
VALUES_ASK = (
    f"「{POINT_GOALS_TITLE}」に答えると、点ごとの値を求める式の例が入ります。"
)
VALUES_KINDS = (
    f"入れた値は 0 から {MOST_KINDS - 1} までの整数ではないので、点ごとのクラスを"
    "求める式の例は入れていません。クラスを番号にした配列を入れてください。"
)
VALUES_DRAFT = (
    "点ごとの値を求める式の例を、入れたデータに合わせて入れました。学習したモデルに"
    "新しい点群を (入力に使う値があれば一緒に) 渡すと、点ごとの値が返ります。"
)

# 式でも書けない課題で, 形だけを残す案内
OWN_STEP = ("人が見たり聞いたりして決めるしかないなら、"
            f"「{ROLE_NAMES[OWN]}」を選びます。")

# 近いテンプレートが, 答えの一部を使わないときの, 結論の書き出し
NOT_WHOLE = "答えの全てに合うテンプレートはまだありませんが、"


def single_rows(row: dict) -> list[dict]:
    """
    テンプレートの行を, 学ぶ出力 1 つごとの行に分ける関数

    書き出す学習のコードが学ぶ出力は 1 つなので, 1 つの行にある形でも, 別の
    出力になるもの (クラスと連続値など) は同時に使えない

    Parameters
    ----------
    row: dict
        テンプレートの行 (TEMPLATES の 1 つ)

    Returns
    ----------
    rows: list[dict]
        shapes をその出力が答える形だけにして, 出力の形 output と, 元の
        行の形から出力の形への表 outputs を足した行の並び. 入力データは学習の
        コードが読むものだけに, 条件はその出力に付くものだけにする
    """
    # 画像や音声から文を出すときは, 表の列を読まない
    materials = row["materials"]
    if row["kind"] == "text" and any(name in materials
                                     for name in READ_ALONE):
        materials = tuple(name for name in materials if name != "table")

    # 出力ごとに, その出力が答える形
    rows = []
    for output in dict.fromkeys(row["shapes"].values()):
        also = ALSO_ANSWERED.get(output, ())
        shapes = tuple(shape for shape, value in row["shapes"].items()
                       if value == output or shape in also)
        traits = tuple(trait for trait in row["traits"]
                       if trait not in LOST_TRAITS.get(output, ()))
        rows.append({**row, "materials": materials, "shapes": shapes,
                     "traits": traits, "output": output,
                     "outputs": row["shapes"]})

    return rows


# 学ぶ出力 1 つごとに分けた, テンプレートの表
SINGLE_ROWS = tuple(single for row in TEMPLATES for single in single_rows(row))
WIDER_ROWS = tuple(single for row in WIDER_TEMPLATES
                   for single in single_rows(row))


def asked_rows(answers: dict, table: Sequence[dict]) -> list[dict]:
    """
    テンプレートの表から, 部品の答えに近く, 選んだ形を学ぶ行を選ぶ関数

    Parameters
    ----------
    answers: dict
        部品の名前 (AXES と traits) から答え
    table: Sequence[dict]
        学ぶ出力 1 つごとのテンプレートの行

    Returns
    ----------
    rows: list[dict]
        学習のコードの始点にできるテンプレートの行 (table の順)
    """
    # 値だけを答えた課題に, 値も出せる分布のテンプレートは並べない
    shapes = known_values("shapes", answers.get("shapes"))
    rows = [row for row in table if is_near(row, answers)
            and any(row["outputs"].get(shape) == row["output"]
                    for shape in shapes)]

    return rows


def near_rows(answers: dict) -> list[dict]:
    """
    部品の答えに近いテンプレートを, 学ぶ出力ごとに返す関数

    Parameters
    ----------
    answers: dict
        部品の名前 (AXES と traits) から答え

    Returns
    ----------
    rows: list[dict]
        学習のコードの始点にできるテンプレートの行 (SINGLE_ROWS の順. 成果物
        だけが違うテンプレートが使えるときは, その行を先頭に足す)
    """
    rows = asked_rows(answers, with_derived(answers, SINGLE_ROWS, WIDER_ROWS))

    return rows


def splitting_rows(answers: dict) -> list[dict]:
    """
    段に分けるときに, 1 つの段に使えるテンプレートを返す関数

    Parameters
    ----------
    answers: dict
        部品の名前から答え (1 つの段では学べないもの)

    Returns
    ----------
    rows: list[dict]
        入力データと条件の全てと, 成果物と手がかりの 1 つ以上を使い, 要る
        ものもそろうテンプレートの行. 成果物だけが違っても使える行を含む
    """
    wider = [row for row in WIDER_ROWS if derived_values(row, answers)]
    rows = [row for row in asked_rows(answers, [*SINGLE_ROWS, *wider])
            if not missed_axes(row, answers)
            and not missing_needs(row, answers)
            and not {"materials", "traits"} & set(uncovered(row, answers))]

    return rows


def is_picked(row: dict, shape: str, answers: dict) -> bool:
    """
    1 つの形だけを出す段で, そのテンプレートを使うかを返す関数

    Parameters
    ----------
    row: dict
        テンプレートの行 (splitting_rows の結果の 1 つ)
    shape: str
        出すものの形
    answers: dict
        部品の名前から答え

    Returns
    ----------
    picked: bool
        その形を学ぶテンプレートか. 成果物だけが違うテンプレートは, 段の答え (その
        テンプレートが使う成果物と手がかり) に, 成果物まで合うテンプレートが
        無いときだけ
    """
    picked = shape in row["shapes"]
    if picked and derived_values(row, answers):
        alone = {**answers, "shapes": [shape], **{
            axis: matched_values(row, axis, answers.get(axis))
            for axis in STAGE_AXES
        }}
        picked = not any(is_exact(one, alone) for one in SINGLE_ROWS)

    return picked


def nearest_rows(
    answers: dict, role: object = None, autonomous: object = None
) -> list[dict]:
    """
    部品の答えに一番近いテンプレートを返す関数

    Parameters
    ----------
    answers: dict
        部品の名前 (AXES と traits) から答え
    role: object = None
        選んだ役割 (選ぶ前は None)
    autonomous: object = None
        続けて自分で行動を選ぶか (方策か) の答え (答える前は None)

    Returns
    ----------
    rows: list[dict]
        distance が最も小さいテンプレートの行 (SINGLE_ROWS の順. 同じなら 1 つに
        絞らず全て. 始点にできるテンプレートが無ければ空). 答えの全てを使って
        学べるテンプレートが無ければ, 選んだ役割のテンプレートの中から
    """
    near = near_rows(answers)
    if not any(is_exact(row, answers) for row in near):
        near = role_rows(role, autonomous, near) or near
    costs = [distance(row, answers) for row in near]
    rows = [row for row, cost in zip(near, costs) if cost == min(costs)]

    return rows


def absent_values(answers: dict) -> dict[str, list[str]]:
    """
    部品の答えのうち, 使うテンプレートが 1 つも無いものを返す関数

    Parameters
    ----------
    answers: dict
        部品の名前から答え

    Returns
    ----------
    absent: dict[str, list[str]]
        部品の名前から値の並び (自分の言葉の答えは判定できないので除く.
        無い部品は入れない)
    """
    absent = {}
    for axis in SEEN_AXES:
        values = [value for value in known_values(axis, answers.get(axis))
                  if not any(value in row[axis]
                             for row in (*SINGLE_ROWS, *WIDER_ROWS))]
        if values:
            absent[axis] = values

    return absent


def own_values(answers: dict) -> dict[str, list[str]]:
    """
    部品の答えのうち, 自分の言葉で書いたものを返す関数

    Parameters
    ----------
    answers: dict
        部品の名前から答え

    Returns
    ----------
    own: dict[str, list[str]]
        部品の名前から自分の言葉の並び (無い部品は入れない)
    """
    words = {axis: own_words(axis, answers.get(axis)) for axis in SEEN_AXES}
    own = {axis: values for axis, values in words.items() if values}

    return own


def answered(axis: str, answers: dict) -> list[str]:
    """
    部品に答えた値を, 重ねずに返す関数

    Parameters
    ----------
    axis: str
        部品の名前
    answers: dict
        部品の名前から答え

    Returns
    ----------
    values: list[str]
        選択肢の値と, 自分の言葉の並び (選択肢の値が先)
    """
    answer = answers.get(axis)
    values = list(dict.fromkeys(known_values(axis, answer)
                                + own_words(axis, answer)))

    return values


def ends_chain(row: dict, joined: bool) -> bool:
    """
    最後の段にしか置けないテンプレートかを返す関数

    Parameters
    ----------
    row: dict
        テンプレートの行
    joined: bool
        前の段の出力を, 後ろの段で必ず使う課題か (must_join の結果)

    Returns
    ----------
    ends: bool
        学習のコードに, 損得と制約から行動を選ぶ決まりが要るテンプレートか. その
        答えは最後の段だけが持つので, 途中の段では書き出せない
    """
    ends = row["skeleton"] in LAST_ONLY or (
        joined and row["skeleton"] in LAST_TO_DECIDE
    )

    return ends


def unused_pairs(
    answers: dict, rows: list[dict]
) -> list[tuple[str, str]]:
    """
    段ごとに分けられる答えのうち, どの段のテンプレートも使わないものを返す関数

    Parameters
    ----------
    answers: dict
        部品の名前から答え
    rows: list[dict]
        段ごとのテンプレートの行

    Returns
    ----------
    pairs: list[tuple[str, str]]
        部品の名前 (STAGE_AXES) と値の組の並び
    """
    pairs = [(axis, value) for axis in STAGE_AXES
             for value in answered(axis, answers)
             if not any(value in row[axis] for row in rows)]

    return pairs


def stage_facts(row: dict, answers: dict, joined: bool) -> dict:
    """
    テンプレートの選び方を比べるのに要ることを, テンプレート 1 つごとに求める関数

    Parameters
    ----------
    row: dict
        テンプレートの行
    answers: dict
        部品の名前から答え
    joined: bool
        前の段の出力を, 後ろの段で必ず使う課題か

    Returns
    ----------
    facts: dict
        left (段ごとに分けられる答えのうち, 使わないもの), derived (成果物だけが違うテンプレートか), last
        (最後の段にしか置けないか)
    """
    facts = {"left": frozenset(unused_pairs(answers, [row])),
             "derived": bool(derived_values(row, answers)),
             "last": ends_chain(row, joined)}

    return facts


def plan_cost(
    plan: dict[str, dict], facts: dict[int, dict]
) -> tuple[int, int, bool, int, int]:
    """
    テンプレートの選び方の, 良くない度合いを返す関数

    Parameters
    ----------
    plan: dict[str, dict]
        出すものの形から, 選んだテンプレートの行
    facts: dict[int, dict]
        テンプレートの行の id から, stage_facts の結果

    Returns
    ----------
    cost: tuple[int, int, bool, int, int]
        どの段も使わない答えの数, テンプレートの数, 成果物だけが違うテンプレートが
        あるか, そのときに段ごとに選び直す答えの数, 最後の段にしか置けない
        テンプレートの数 (小さいほど良い. 前の数から比べる)
    """
    used = [facts[key] for key in {id(row) for row in plan.values()}]
    lefts = [item["left"] for item in used]
    derived = any(item["derived"] for item in used)
    cost = (len(shared_left(lefts)), len(used), derived,
            sum(map(len, lefts)) if derived else 0,
            sum(item["last"] for item in used))

    return cost


def shared_left(lefts: list[frozenset]) -> frozenset:
    """
    どのテンプレートも使わない答えを返す関数

    Parameters
    ----------
    lefts: list[frozenset]
        テンプレートごとの, 使わない答え

    Returns
    ----------
    left: frozenset
        全てのテンプレートに共通するもの (テンプレートが無ければ空)
    """
    left = lefts[0].intersection(*lefts[1:]) if lefts else frozenset()

    return left


def fewest_rows(
    answers: dict, options: dict[str, list[dict]], joined: bool
) -> dict[str, dict]:
    """
    出すものの形ごとのテンプレートを, 段の数が最も少なくなるように選ぶ関数

    最後の段にしか置けないテンプレートは, 1 つまでにする

    Parameters
    ----------
    answers: dict
        部品の名前から答え
    options: dict[str, list[dict]]
        出すものの形から, 選べるテンプレートの行の並び
    joined: bool
        前の段の出力を, 後ろの段で必ず使う課題か

    Returns
    ----------
    chosen: dict[str, dict]
        出すものの形からテンプレートの行 (選べるテンプレートが無い形は入れない). どの段も
        使わない答えが少ないことを, テンプレートの数より先に見る. 同じ数なら, 成果物まで合うテンプレートだけの選び方が先
    """
    # 選べるテンプレートが少ない形から 1 つずつ足し, 使うテンプレートの組が同じものは 1 つ
    # だけ残す. 選んだテンプレートで学べる形には, まだ使っていない答えを使うテンプレートだけ
    # を足してみる
    facts = {id(row): stage_facts(row, answers, joined)
             for rows in options.values() for row in rows}
    plans: list[dict[str, dict]] = [{}]
    for shape, rows in sorted(options.items(), key=lambda item: len(item[1])):
        grown: dict[frozenset, dict[str, dict]] = {}
        for plan in plans:
            taken = list(plan.values())
            left = shared_left([facts[id(row)]["left"] for row in taken])
            same = [row for row in taken if shape in row["shapes"]]
            for row in same[:1] + [row for row in rows if not same
                                   or left - facts[id(row)]["left"]]:
                used = frozenset(id(one) for one in (*taken, row))
                if sum(facts[key]["last"] for key in used) < 2:
                    grown.setdefault(used, {**plan, shape: row})

        # 組が多すぎるときは, 良いものだけを残す. 選んだ後で答えの全てを
        # 使うかを見るので, 落としても, 学べない組を学べるとは答えない
        plans = list(grown.values()) or plans
        if len(plans) > MOST_PLANS:
            plans = sorted(plans, key=lambda plan: plan_cost(
                plan, facts
            ))[:MOST_PLANS]
    chosen = min(plans, key=lambda plan: plan_cost(plan, facts))

    return chosen


def split_stages(answers: dict, joined: bool) -> list[dict]:
    """
    出すものの形を, 別々に学ぶ段に分ける関数

    Parameters
    ----------
    answers: dict
        部品の名前から答え (ほかの問いの答えから分かるものは, 分けた後の
        段に引き継がれないので除いたもの)
    joined: bool
        前の段の出力を, 後ろの段で必ず使う課題か

    Returns
    ----------
    stages: list[dict]
        shapes (その段で出す形), row (始点にするテンプレートの行. 無ければ None),
        ready (その段の形だけを選び, 成果物と手がかりのうちその段で
        使うものを答えれば, 答えの全てに合うテンプレートがあるか), last (最後の段に
        しか置けないか) の並び (形を選んだ順. 最後の段にしか置けない段は
        最後). 次のときは空. 1. 1 つのテンプレートが答えの全てを使う. 2. 分けても
        学べる段が無い. 3. 最後にしか置けない段が 2 つ以上になる. 4. 学べ
        ない段が無いのに, どの段も使わない答えが残る
    """
    near = near_rows(answers)
    if any(not uncovered(row, answers) for row in near):
        return []

    # 形ごとの, 1 つの段に使えるテンプレート
    rows = splitting_rows(answers)
    shapes = answered("shapes", answers)
    options = {shape: [row for row in rows if is_picked(row, shape, answers)]
               for shape in shapes}
    rest = [shape for shape in shapes if not options[shape]]
    chosen = fewest_rows(answers, options, joined)

    # 学べない段が無いのに使われない答えがあれば, 分けても答えの全ては使え
    # ない
    if not chosen or len(chosen) + len(rest) < len(shapes) or (
        not rest and unused_pairs(answers, list(chosen.values()))
    ):
        return []

    # 学べない形も, 1 つの近いテンプレートから始められるものは同じ段に
    ends = any(ends_chain(row, joined) for row in chosen.values())
    starts = fewest_rows(answers, {shape: [
        row for row in nearest_rows({**answers, "shapes": [shape]})
        if not (ends and ends_chain(row, joined))
    ] for shape in rest}, joined)
    stages: list[dict] = []
    for shape in shapes:
        row = chosen.get(shape, starts.get(shape))
        same = [stage for stage in stages
                if row is not None and stage["row"] is row]
        if same:
            same[0]["shapes"].append(shape)
        else:
            stages.append({
                "shapes": [shape], "row": row, "ready": shape in chosen,
                "last": row is not None and ends_chain(row, joined)
            })
    stages.sort(key=lambda stage: stage["last"])

    return stages


def parted_axes(answers: dict, stages: list[dict]) -> list[str]:
    """
    段によって使うものが違うので, 段ごとに選び直す部品を返す関数

    Parameters
    ----------
    answers: dict
        部品の名前から答え
    stages: list[dict]
        段の並び (split_stages の結果)

    Returns
    ----------
    axes: list[str]
        部品の名前 (STAGE_AXES) の並び (どの学べる段も答えの全てを使う
        部品は入れない)
    """
    left = [uncovered(stage["row"], answers) for stage in stages
            if stage["ready"]]
    axes = [axis for axis in STAGE_AXES if any(axis in item for item in left)]

    return axes


def used_values(stage: dict, axis: str, answers: dict) -> list[str]:
    """
    段のテンプレートが使う答えを, 重ねずに返す関数

    Parameters
    ----------
    stage: dict
        段 (split_stages の結果の 1 つ)
    axis: str
        部品の名前
    answers: dict
        部品の名前から答え

    Returns
    ----------
    values: list[str]
        選択肢の値の並び (始点にできるテンプレートが無い段は空)
    """
    values = [] if stage["row"] is None else list(dict.fromkeys(
        matched_values(stage["row"], axis, answers.get(axis))
    ))

    return values


def stage_items(answers: dict, stages: list[dict]) -> list[dict]:
    """
    段の分け方を, 画面の言葉と一緒に返す関数

    Parameters
    ----------
    answers: dict
        部品の名前から答え
    stages: list[dict]
        段の並び (split_stages の結果)

    Returns
    ----------
    items: list[dict]
        shapes, labels, role, role_name, ready と, その段で選ぶ成果物
        keeps と手がかり clues (value と label の並び) の並び. 始点にできる
        テンプレートが無い段の role と role_name は None. keeps と clues は, 段ごとに
        選び直す部品があるときだけ
    """
    items = []
    parted = parted_axes(answers, stages)
    for stage in stages:
        row = stage["row"]
        role = None if row is None else row["role"]
        name = None if row is None else role_label(role, [row])
        item = {"shapes": stage["shapes"],
                "labels": answer_names("shapes", stage["shapes"]),
                "role": role, "role_name": name, "ready": stage["ready"]}
        for axis in STAGE_AXES:
            values = used_values(stage, axis, answers) if parted else []
            item[axis] = [
                {"value": value, "label": label}
                for value, label in zip(values, answer_names(axis, values))
            ]
        items.append(item)

    return items


def value_state(
    axis: str, value: str, answers: dict, rows: list[dict], absent: dict,
    own: dict
) -> str:
    """
    答えた値の 1 つが, 今の候補のテンプレートで使えるかを返す関数

    Parameters
    ----------
    axis: str
        部品の名前
    value: str
        答えた値か自分の言葉
    answers: dict
        部品の名前から答え
    rows: list[dict]
        候補のテンプレートの行 (nearest_rows の結果)
    absent: dict
        使うテンプレートが無い値 (absent_values の結果)
    own: dict
        自分の言葉の答え (own_values の結果)

    Returns
    ----------
    state: str
        used (候補の全てが使う), apart (使うテンプレートはあるが, ほかの答えとの
        組み合わせではまだ使えない), absent (使うテンプレートが無い), own_words
        (自分の言葉なので判定できない)
    """
    # 候補によって使ったり使わなかったりする値は, 一緒には使えない
    if value in own.get(axis, []):
        state = "own_words"
    elif value in absent.get(axis, []):
        state = "absent"
    elif rows and all(value in matched_values(row, axis, answers.get(axis))
                      for row in rows):
        state = "used"
    else:
        state = "apart"

    return state


def answered_values(answers: dict, rows: list[dict]) -> list[dict]:
    """
    答えた値の 1 つずつが使えるかを, 画面の言葉と一緒に返す関数

    Parameters
    ----------
    answers: dict
        部品の名前から答え
    rows: list[dict]
        候補のテンプレートの行

    Returns
    ----------
    values: list[dict]
        axis, axis_name, value, label, state の並び (部品の順)
    """
    # 手で書いたファイルの同じ値の重なりは 1 つに
    absent, own = absent_values(answers), own_values(answers)
    values = []
    for axis in SEEN_AXES:
        answer = answers.get(axis)
        found = known_values(axis, answer) + own_words(axis, answer)
        for value in dict.fromkeys(found):
            values.append({
                "axis": axis, "axis_name": FORM_NAMES[axis], "value": value,
                "label": answer_names(axis, [value])[0],
                "state": value_state(axis, value, answers, rows, absent,
                                     own)
            })

    return values


def role_names(rows: list[dict]) -> dict[str, str]:
    """
    候補のテンプレートの役割から, 画面の名前を引く辞書を作る関数

    Parameters
    ----------
    rows: list[dict]
        候補のテンプレートの行

    Returns
    ----------
    names: dict[str, str]
        役割の値から名前 (方策のテンプレートだけなら「強化学習」)
    """
    names = {role: role_label(role, [row for row in rows
                                     if row["role"] == role])
             for role in dict.fromkeys(row["role"] for row in rows)}

    return names


def template_items(answers: dict, rows: list[dict]) -> list[dict]:
    """
    候補のテンプレートを, 使わない答えと一緒に返す関数

    Parameters
    ----------
    answers: dict
        部品の名前から答え
    rows: list[dict]
        候補のテンプレートの行

    Returns
    ----------
    items: list[dict]
        role, role_name, kind, unused の並び (同じ中身は 1 つ)
    """
    items = []
    names = role_names(rows)
    for row in rows:
        item = {"role": row["role"], "role_name": names[row["role"]],
                "kind": row["kind"], "unused": uncovered(row, answers)}
        if item not in items:
            items.append(item)

    return items


def needed_values(answers: dict, rows: list[dict]) -> list[dict]:
    """
    候補のテンプレートに要るのに, 答えに無いものを返す関数

    Parameters
    ----------
    answers: dict
        部品の名前から答え
    rows: list[dict]
        候補のテンプレートの行

    Returns
    ----------
    needs: list[dict]
        axis, axis_name, value, label の並び
    """
    needs = []
    for row in rows:
        for axis, values in missing_needs(row, answers).items():
            for value in values:
                item = {"axis": axis, "axis_name": FORM_NAMES[axis],
                        "value": value,
                        "label": answer_names(axis, [value])[0]}
                if item not in needs:
                    needs.append(item)

    return needs


def clashing_axes(answers: dict) -> list[str]:
    """
    それぞれを使うテンプレートはあるのに, 一緒に使うテンプレートが無い部品を返す関数

    Parameters
    ----------
    answers: dict
        部品の名前から答え (使うテンプレートが無い値は除いたもの)

    Returns
    ----------
    axes: list[str]
        一番少ない数の部品の組 (PHRASES の順. 全てを一緒に使うテンプレートが
        あれば空)
    """
    # 選んだ値を 1 つは使うかで見る. 同じ数の組の中では, 入力と出力の組を
    # 先に, 成果物を含む組を後に見る
    asked = [axis for axis in ("shapes", "materials", "clues", "keeps")
             if known_values(axis, answers.get(axis))]
    for size in range(2, len(asked) + 1):
        for picked in sorted(combinations(range(len(asked)), size),
                             key=reversed_order):
            axes = [asked[index] for index in picked]
            if not any(
                all(matched_values(row, axis, answers[axis])
                    for axis in axes)
                for row in (*SINGLE_ROWS, *WIDER_ROWS)
            ):
                found = [axis for axis in PHRASES if axis in axes]
                return found

    return []


def reversed_order(picked: tuple[int, ...]) -> tuple[int, ...]:
    """
    番号の組を, 大きい番号が小さい順に並べるための鍵を返す関数

    Parameters
    ----------
    picked: tuple[int, ...]
        小さい順の番号の組

    Returns
    ----------
    key: tuple[int, ...]
        逆の順の番号の組
    """
    key = picked[::-1]

    return key


def quoted_names(axis: str, values: list[str], joint: str) -> str:
    """
    部品の値を, 「」で囲んだ画面の言葉でつなぐ関数

    Parameters
    ----------
    axis: str
        部品の名前
    values: list[str]
        値の並び
    joint: str
        間に入れる文字

    Returns
    ----------
    text: str
        「画像」と「テキスト」の形の文字
    """
    text = joint.join(f"「{name}」" for name in answer_names(axis, values))

    return text


def described_template(answers: dict, axes: list[str]) -> str:
    """
    部品の答えから, それを一緒に使うテンプレートの説明を作る関数

    Parameters
    ----------
    answers: dict
        部品の名前から答え
    axes: list[str]
        説明に入れる部品

    Returns
    ----------
    text: str
        「画像」を受け取り、「位置ごとの値」を出すテンプレート, の形の文字
    """
    # 「学ばない」は, 学ぶ手がかりとしては並べない. それだけを選んだときは
    # 「学ばずに」
    pieces = []
    for axis in axes:
        kept = [value for value in known_values(axis, answers[axis])
                if value != UNLEARNED.get(axis)]
        phrase = PHRASES[axis][axis == axes[-1]]
        pieces.append(quoted_names(axis, kept, "と") + phrase if kept
                      else ("学ばずに", "学ばずに答える")[axis == axes[-1]])
    text = "、".join(pieces) + "テンプレート"

    return text


def template_names(rows: list[dict], joint: str) -> str:
    """
    候補のテンプレートの名前を, 役割ごとにまとめて返す関数

    Parameters
    ----------
    rows: list[dict]
        候補のテンプレートの行
    joint: str
        役割の間に入れる文字

    Returns
    ----------
    text: str
        「予測する」のテンプレート (クラスの予測、値の予測), の形の文字 (後ろに助詞を
        置けるように, 括弧で終われば空白を足す)
    """
    # 役割から, テンプレートが学ぶことの名前の並び (役割の名前と同じ名前は重ねない)
    roles = role_names(rows)
    learned: dict[str, list[str]] = {}
    for row in rows:
        role = roles[row["role"]]
        names = learned.setdefault(role, [])
        name = LEARNED_NAMES.get((row["skeleton"], row["output"]))
        if name not in (None, role, *names):
            names.append(name)
    text = joint.join(
        spaced(f"「{role}」のテンプレート"
               + (f" ({'、'.join(names)})" if names else ""))
        for role, names in learned.items()
    )

    return text


def is_untrained(problem: dict, answers: dict, rows: list[dict]) -> bool:
    """
    学ばない課題なので, 学習のコードが要らないかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)
    answers: dict
        部品の名前から答え
    rows: list[dict]
        候補のテンプレートの行

    Returns
    ----------
    untrained: bool
        次の 2 つがそろうか. 1. 手がかりが「学ばない」だけ. 2. 近いテンプレートが
        無い, または自分で「合うテンプレートは無い」を選んでいる
    """
    # 作り方の「事前の学習をしないで使う」では決めない. 1 件ごとの最適化も
    # 含み, 誤差を下げるコードが要ることがあるため
    untrained = answers["clues"] == [UNLEARNED["clues"]] and (
        not rows or active_value(problem, ROLE_KEY) == OWN
    )

    return untrained


def is_solvable(answers: dict) -> bool:
    """
    学ばずに, 良さや条件の式を解いて決めることもある課題かを返す関数

    Parameters
    ----------
    answers: dict
        部品の名前から答え

    Returns
    ----------
    solvable: bool
        解か方策を残し, 手がかりに, 目的の式, 数式, 「学ばない」のどれかを
        選んだか (実演だけをまねる課題には勧めない)
    """
    clues = {UNLEARNED["clues"], "formula", "reward"}
    solvable = bool(
        set(SOLVED_KEEPS) & set(known_values("keeps", answers["keeps"]))
        and clues & set(known_values("clues", answers["clues"]))
    )

    return solvable


def needed_text(needs: list[dict]) -> str:
    """
    テンプレートに要るのに答えに無いものを, 画面の言葉で並べる関数

    Parameters
    ----------
    needs: list[dict]
        needed_values の結果

    Returns
    ----------
    text: str
        入力データの「環境やシミュレータ」, の形の文字
    """
    grouped: dict[str, list[str]] = {}
    for item in needs:
        grouped.setdefault(item["axis"], []).append(item["value"])
    text = unused_text(grouped)

    return text


def supply_text(needs: list[dict], answers: dict) -> str:
    """
    テンプレートに要るのに足りないものを, どうそろえるかの文を作る関数

    Parameters
    ----------
    needs: list[dict]
        needed_values の結果
    answers: dict
        部品の名前から答え (SHORT に, 入れたデータに足りないもの)

    Returns
    ----------
    text: str
        答えに足すものと, 入れ直すデータの文
    """
    # 入れたデータに足りないものは, 答えに足しても学べない
    short = answers.get(SHORT, {})
    added = [item for item in needs
             if item["value"] not in short.get(item["axis"], {})]
    text = (f"{needed_text(added)}が実際にあるなら、答えに足してください。"
            if added else "")
    if len(added) < len(needs):
        text += SHORT_STEP

    return text


def ready_sentences(answers: dict, rows: list[dict]) -> list[str]:
    """
    答えの全てを使うテンプレートがあるときの, 結論の文を作る関数

    Parameters
    ----------
    answers: dict
        部品の名前から答え
    rows: list[dict]
        答えの全てを使うテンプレートの行

    Returns
    ----------
    sentences: list[str]
        画面の文の並び (大事な順)
    """
    # 結論と, 自分で求めるものと, 学習のコードが読まないもの
    steps = derived_sentences(answers, rows)
    names = template_names(rows, "と")
    sentences = [f"{names}で、学習のコードを書き出せます。" if steps else
                 f"{names}が、答えの全てに合います。", *steps,
                 *written_sentences(known_values("shapes", answers["shapes"]),
                                    rows),
                 *text_only_sentences(answers, rows)]
    if language_kind(answers) and all(row["kind"] == "text" for row in rows):
        sentences.append(LANGUAGE_STEP)
    if motion_kind(answers) == "imitation":
        sentences.append(IMITATION_STEP)
    elif motion_kind(answers) == "pictures":
        sentences.append(PICTURE_STEP)

    # 別々のもの (形の違う 2 つの配列など) も一度に学べるとは受け取られない
    # ように
    shapes = known_values("shapes", answers["shapes"])
    if len(shapes) > 1:
        sentences.append("学習のコードが学ぶ出力は 1 つだけなので、"
                         f"{quoted_names('shapes', shapes, 'と')}に一度に"
                         "答えられるのは、同じ 1 つのことを別の形で表すとき"
                         "だけです。")

    # テンプレートが出せないものと, 読めない入力データと, 必ず伝える注意
    sentences += [*limit_sentences(rows), *limit_sentences(rows, UNREAD),
                  *caution_sentences(rows)]

    return sentences


def derived_steps(values: list[str], model: str) -> str:
    """
    学習のコードが作るモデルを使って, 成果物を自分で求めるように伝える
    文を作る関数

    Parameters
    ----------
    values: list[str]
        自分で求める, 成果物 (derived_values の結果)
    model: str
        モデルの呼び方

    Returns
    ----------
    text: str
        成果物ごとの文をつないだもの (無ければ空の文字)
    """
    text = "".join(
        DERIVED_STEPS[value].format(name=name, model=model)
        for value, name in zip(values, answer_names("keeps", values))
    )

    return text


def derived_sentences(answers: dict, rows: list[dict]) -> list[str]:
    """
    成果物だけが違うテンプレートを使うときの, 必ず知らせる注意を作る関数

    Parameters
    ----------
    answers: dict
        部品の名前から答え
    rows: list[dict]
        答えの全てを使うテンプレートの行

    Returns
    ----------
    sentences: list[str]
        学習のコードが作るモデルと, それを使って自分ですることの, 1 続きの
        文 (学習のコードだけで残せるなら空)
    """
    # 候補によって違うときは, どれかのテンプレートで自分で求めるもの
    values = [value for value in answered("keeps", answers)
              if any(value in derived_values(row, answers) for row in rows)]
    shapes = quoted_names("shapes", answered("shapes", answers), "と")
    sentences = [f"学習のコードが作るのは、{shapes}を出すモデルです。"
                 + derived_steps(values, "そのモデル")] if values else []

    return sentences


def written_sentences(
    shapes: list[str], rows: list[dict], clues: Optional[list[str]] = None
) -> list[str]:
    """
    図面やプログラムなどを文として学ぶときの, 正解の用意のしかたと, 学習の
    結果からは分からないことの文を作る関数

    Parameters
    ----------
    shapes: list[str]
        出すものの形の値の並び
    rows: list[dict]
        候補のテンプレートの行
    clues: Optional[list[str]] = None
        手がかりの値の並び. 正解 (labels) が無ければ, 正解の文が要ることを
        先に伝える (None なら見ない)

    Returns
    ----------
    sentences: list[str]
        画面の文 (文を出すテンプレートに, WRITTEN_SHAPES の形を渡すときだけ. 他は空)
    """
    # 文章だけを出す課題には出さない
    written = [shape for shape in shapes if shape in WRITTEN_SHAPES]
    if not written or any(row["output"] != "text" for row in rows):
        return []

    # 形ごとの書き方の例と, 出てきた文で確認すること
    forms = "".join(
        f"「{name}」は、{WRITTEN_FORMS[shape][0]}、決まった書き方の文として"
        "学びます。"
        for shape, name in zip(written, answer_names("shapes", written))
    )
    checks = "、".join(WRITTEN_FORMS[shape][1] for shape in written)
    sentences = [
        f"{forms}正解の列には、その文を入れておいてください。",
        "学習の結果に出るのは、正解の文との文字や単語の違いです。"
        f"{checks}は、出てきた文で別に確認してください。",
    ]
    if clues is not None and "labels" not in clues:
        sentences.insert(0, "このテンプレートで始めるなら、正解の文が要ります。")

    return sentences


def text_only_sentences(answers: dict, rows: list[dict]) -> list[str]:
    """
    表の中の文だけを学ぶときに, 使わない列の文を作る関数

    Parameters
    ----------
    answers: dict
        部品の名前から答え
    rows: list[dict]
        候補のテンプレートの行

    Returns
    ----------
    sentences: list[str]
        画面の文 (文を出すテンプレートに, 表を渡すときだけ. 他は空)
    """
    # 数値だけの表は使えないので, 表だけを選んだときにも伝える
    materials = known_values("materials", answers["materials"])
    alone = all(row["kind"] == "text" for row in rows) and (
        "table" in materials
    )
    sentences = ["学習に使うのは文の列だけで、表のほかの列は使いません。"
                 ] if alone else []

    return sentences


def joined_sentences(
    problem: dict, answers: dict, rows: list[dict]
) -> list[str]:
    """
    種類の違う入力データを一緒に使うときに, することを伝える文を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)
    answers: dict
        部品の名前から答え
    rows: list[dict]
        候補のテンプレートの行

    Returns
    ----------
    sentences: list[str]
        画面の文 (読み込んだデータだけで足りるテンプレートがあるか, レシピにもう
        入力データを足していれば空)
    """
    # 読み込むデータは分からないことがあるので, どれを足すかは決めない
    joined = [] if added_materials(problem) else [
        joined_values(row, answers) for row in rows
    ]
    sentences = [
        f"{unused_text({'materials': joined[0]})}は、一緒に使えます。データの"
        "分析で、読み込んだデータのほかの入力データをレシピに足してください。"
    ] if joined and all(joined) else []

    return sentences


def limit_sentences(rows: list[dict], limited: dict = LIMITS) -> list[str]:
    """
    選択肢の言葉よりテンプレートのできることのほうが狭いときに, できないことの文を
    作る関数

    Parameters
    ----------
    rows: list[dict]
        候補のテンプレートの行
    limited: dict = LIMITS
        テンプレートの型と出力の形から文 (LIMITS か UNREAD)

    Returns
    ----------
    sentences: list[str]
        画面の文 (狭くないか, 候補によって違うなら空)
    """
    limits = {limited.get((row["skeleton"], row["output"])) for row in rows}
    limit = limits.pop() if len(limits) == 1 else None
    sentences = [] if limit is None else [limit]

    return sentences


def caution_sentences(rows: list[dict]) -> list[str]:
    """
    テンプレートを使うときに必ず伝える注意の文を返す関数

    Parameters
    ----------
    rows: list[dict]
        候補のテンプレートの行

    Returns
    ----------
    sentences: list[str]
        画面の文 (テンプレートの表の caution. 無いか, 候補によって違うなら空)
    """
    cautions = {row.get("caution") for row in rows}
    caution = cautions.pop() if len(cautions) == 1 else None
    sentences = [] if caution is None else [caution]

    return sentences


def rival_values(axis: str, answers: dict, rows: list[dict]) -> list[str]:
    """
    1 つずつなら使えるのに, 全てを一緒には使えない値を返す関数

    Parameters
    ----------
    axis: str
        部品の名前
    answers: dict
        部品の名前から答え
    rows: list[dict]
        候補のテンプレートの行 (nearest_rows の結果)

    Returns
    ----------
    values: list[str]
        どれかのテンプレートが使う値の並び (候補の全てが使う値だけか, 1 つだけなら
        空. 候補のテンプレートに要るものは, ほかの値と一緒に使うので, 含めば空)
    """
    # 出すものの形は, 候補に入らなかったテンプレートが学ぶ形も含む. ほかの部品は,
    # 1 つだけにしたときにほかの答えが使えなくなることがあるので, 候補だけ
    seen = near_rows(answers) if axis == "shapes" else rows
    used = {value for row in seen
            for value in matched_values(row, axis, answers.get(axis))}
    values = [value for value in known_values(axis, answers.get(axis))
              if value in used]
    needed = {value for row in rows
              for value in row.get("needs", {}).get(axis, ())}
    if len(values) < 2 or needed & set(values) or all(
        set(values) <= set(matched_values(row, axis, answers.get(axis)))
        for row in rows
    ):
        values = []

    return values


def rival_sentence(axis: str, values: list[str]) -> str:
    """
    1 つずつなら使えるのに, 全てを一緒には使えない値を伝える文を作る関数

    Parameters
    ----------
    axis: str
        部品の名前
    values: list[str]
        値の並び (rival_values の結果. 2 つ以上)

    Returns
    ----------
    sentence: str
        画面の文
    """
    # 3 つ以上では, そのうちの幾つかを一緒に使えるテンプレートもある
    names, pair = unused_text({axis: values}), len(values) == 2
    if axis == "shapes":
        sentence = (f"学習のコードが学ぶ出力は 1 つだけなので、{names}の"
                    "うち、一度に学べるのは"
                    + ("どちらか 1 つだけです。" if pair else "一部だけです。"))
    elif pair:
        sentence = (f"{names}は、どちらか 1 つだけなら使えます。一緒に使う"
                    "ことは、まだできません。")
    else:
        sentence = f"{names}のうち、一緒に使えるのは一部だけです。"

    return sentence


def partial_sentences(answers: dict, rows: list[dict]) -> list[str]:
    """
    近いテンプレートはあるが, 使わない答えか足りないものがあるときの, 結論の文を作る
    関数

    Parameters
    ----------
    answers: dict
        部品の名前から答え
    rows: list[dict]
        候補のテンプレートの行

    Returns
    ----------
    sentences: list[str]
        画面の文の並び. 始点にできるテンプレートと足りないもの, 使うテンプレートが無い答え,
        一度には学べない形, 組み合わせてはまだ使えない答え, 判定できない答えの
        順
    """
    # 使わない答えが自分の言葉だけのときは, 合わないとは言い切らない.
    # 「学ばない」は, 使えないのではなく, 学習のコードが要らない
    absent, own = absent_values(answers), own_values(answers)
    unlearned = answers["clues"] == [UNLEARNED["clues"]]
    names = template_names(rows, "か")
    facts = needs_sentences(missing_needs(rows[0], answers), answers)
    if facts:
        sentences = [f"一番近いのは{names}ですが、{facts.pop(0)}"]
    elif any(uncovered(row, answers) == own for row in rows):
        sentences = [f"{names}から始められます。"]
    else:
        sentences = [
            NOT_WHOLE + ("学習するなら、" if unlearned else "")
            + f"{names}から始められます。"
        ]
    sentences += facts
    if absent:
        sentences.append(absent_sentence(absent))

    # 1 つずつなら使える値は, 組み合わせて使えない値と分ける
    rivals = {axis: rival_values(axis, answers, rows)
              for axis in ("shapes", "materials", "clues", "keeps")}
    sentences += [rival_sentence(axis, values)
                  for axis, values in rivals.items() if values]
    apart: dict[str, list[str]] = {}
    for item in answered_values(answers, rows):
        if item["state"] == "apart" and not (
            item["value"] in rivals.get(item["axis"], [])
            or item["axis"] == "clues" and unlearned
        ):
            apart.setdefault(item["axis"], []).append(item["value"])
    if apart:
        sentences.append(f"{unused_text(apart)}を使うテンプレートはありますが、この"
                         "組み合わせではまだ使えません。")
    # 撮影が無くて学べないときに, 撮影の中の写真の使い方までは伝えない
    if any("materials" in uncovered(row, answers) for row in rows) and (
        "capture" not in missing_needs(rows[0], answers).get("materials", [])
    ):
        sentences += limit_sentences(rows, UNREAD)
    if unlearned:
        sentences.append("学ばずに答えを求めるなら、学習のコードは要りませ"
                         "ん。")
    if own:
        sentences.append(own_sentence(own))
    sentences += written_sentences(
        known_values("shapes", answers.get("shapes")), rows,
        known_values("clues", answers["clues"])
    )
    sentences += limit_sentences(rows) + caution_sentences(rows)

    return sentences


def solid_sentences(problem: dict) -> list[str]:
    """
    画像から 3D の形を作る課題で, 式の例を入れたことか, 要るデータの置き方の文を作る
    関数

    Parameters
    ----------
    problem: dict
        問題の設定 (役割が「式で組み立てる」)

    Returns
    ----------
    sentences: list[str]
        文 (例に手を入れた後か, ほかの置き方のデータを入れた後なら空)
    """
    fields = {name: get_value(problem, f"{PART}.compose.{name}")
              for name in FIELDS}
    clouds = cloud_names(problem)
    if clouds is not None and placed_kind(fields, clouds=clouds) is not None:
        sentences = [SOLID_DRAFT]
    elif not is_answered(get_value(problem, "data.source")):
        sentences = [SOLID_PLACE]
    else:
        sentences = []

    return sentences


def value_sentences(problem: dict) -> list[str]:
    """
    点ごとの値かクラスを求める課題で, 式の例を入れたことか, 例が入るまでに要ることの
    文を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (役割が「式で組み立てる」)

    Returns
    ----------
    sentences: list[str]
        文 (自分で式を書いたか, ほかの種類のデータを入れた後なら空)
    """
    fields = {name: get_value(problem, f"{PART}.compose.{name}")
              for name in FIELDS}
    values, held = value_names(problem), point_values(problem)
    if values is not None:
        drafted = placed_kind(fields, values=values) is not None
        sentences = [VALUES_DRAFT] if drafted else []
    elif any(fields.values()):
        sentences = []
    elif held:
        sentences = [VALUES_KINDS if point_goals(problem) else VALUES_ASK]
    elif not is_answered(get_value(problem, "data.source")) or (
        content_kind_of(problem) == CLOUD
    ):
        sentences = [VALUES_PLACE]
    else:
        sentences = []

    return sentences


def language_guides(problem: dict, answers: dict) -> list[str]:
    """
    続きを書く形の言語モデルを調整する課題で, 式の例のどこを直すかと, ほかの
    進め方の文を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (役割が「式で組み立てる」)
    answers: dict
        部品の名前から答え (language_kind が値を返すもの)

    Returns
    ----------
    sentences: list[str]
        次にできることの文の並び
    """
    # 例に手を入れた後は, 例の話をしない
    kind = language_kind(answers)
    fields = {name: get_value(problem, f"{PART}.compose.{name}")
              for name in ("names", "terms", "measures")}
    talks = talk_names(problem)
    drafted = placed_kind(fields, talks) is not None
    sentences = [] if not drafted else [
        f"{LANGUAGE_DRAFTS[kind]}の例を"
        f"{'、データの会話の列に合わせて' if talks else ''}入れました。"
        f"「{BY_ID[f'{PART}.compose.names']['title']}」で、列の名前とモデルの"
        "名前を、自分のものに書き替えてください。"
    ]
    if drafted and not talks and kind in ("answers", "preference"):
        sentences.append(
            "何往復もある会話 (user と assistant の発言の並び) の列があるデータ"
            "を入れると、会話のまま学ぶ例に替わります。"
        )
    if kind == "distill" and not talks:
        sentences.append(
            "表には、問いの列のほかに、答えの列も要ります。教師の確率は、その答え"
            "の文に沿って、トークンごとに比べます。"
        )
    if kind == "distill":
        sentences.append(
            "教師のモデルではなく、検査の合否や採点を手がかりにするなら、良い"
            f"答えと悪い答えの組を作り、「{BY_ID[f'{PART}.clues']['title']}」で"
            f"「{answer_names('clues', ['human'])[0]}」を選ぶと、組から学ぶ式の"
            "例に替わります。正解の文を用意できるなら、"
            f"「{answer_names('clues', ['labels'])[0]}」を選んでください。"
        )
    if kind == "answers":
        sentences.append(
            "翻訳や要約のように、読む側と書く側に分かれたモデル (T5 や "
            f"MarianMT など) を使うなら、「{BY_ID[ROLE_KEY]['title']}」で"
            f"「{ROLE_NAMES['predict']}」を選んでください。"
        )
    sentences.append("残りの問いに答えると、学習のコードを書き出せます。")

    return sentences


def placed_sentences(
    kind: str, columns: Union[Columns, Pictures, None]
) -> list[str]:
    """
    方策を決める課題で欄に入れた式の例と, 例のどこを直すかの文を作る関数

    Parameters
    ----------
    kind: str
        例の名前 (form.motion_kind の値)
    columns: Union[Columns, Pictures, None]
        例を合わせた記録の列 (合わせていなければ None)

    Returns
    ----------
    sentences: list[str]
        文の並び
    """
    names, terms = (BY_ID[f"{PART}.compose.{name}"]["title"]
                    for name in ("names", "terms"))
    text = MOTION_DRAFTS[kind][0]
    if isinstance(columns, Pictures) and kind == "world":
        seen, target = ("写真と状態", "状態と、次の写真の特徴") if (
            columns.state
        ) else ("写真", "写真の特徴")
        sentences = [
            f"{text}の例を、入れた記録のカメラと操作{'と状態' * bool(columns.state)}"
            f"に合わせて入れました。今の{seen}と操作から、次の時刻の{target}を当て"
            f"ます。特徴は、モデル E が写真から取り出す {FEATURES} 個の数です。写真"
            "の画素は当てません。"
        ]
    elif isinstance(columns, Pictures):
        sentences = [
            f"{text}の例を、入れた記録のカメラと状態と操作に合わせて入れました。"
            "確認に使う差は、操作のばらつきを 1 とした大きさです。"
        ]
    elif columns is not None:
        rated = columns.reward or columns.success
        text = RECALLED if kind == "imitation" and columns.past else text
        sentences = [
            f"{text}の例を、入れた記録の状態と操作の列に合わせて入れました。確"
            "認に使うずれと差は、記録の値のばらつきを 1 とした大きさです。"
        ]
        if kind == "rewards" and columns.reward:
            sentences.append(f"報酬には、記録の {rated} の列を使います。")
        elif kind == "rewards" and columns.success:
            sentences.append(
                f"記録の {rated} の列を、成功した行にだけ付く報酬として使います"
                "。"
            )
        elif kind == "rewards":
            sentences.append(
                "記録に報酬の列が無いので、報酬は、次の状態が「目標」に近いほど"
                "大きい値を計算して使います。"
            )
        if kind == "imitation" and columns.past:
            sentences.append(
                "「実演の操作との差」は、「いつも平均の操作を答えたときの差」と比"
                "べてください。それより小さくならなければ、実演の回数を増やしてく"
                f"ださい。「{SAME_NAME}」とほとんど同じなら、前の状態を使わずに答"
                "えています。"
            )
        elif kind == "imitation":
            sentences.append(
                "「続けて 10 行動かしたときの実演とのずれ」は、「動かないとした"
                "ときの 10 行先のずれ」と比べてください。学習の前のモデルは大き"
                "く外れるので、それと比べるだけでは実際より良く見えます。"
            )
        if kind == "rewards" and goals_apart(columns):
            sentences.append(
                f"「{names}」の「行き先」には、作業ごとの着いてほしい状態を、作業"
                "の番号の順に書いてください。1 つの状態は、状態の列の順に書きます"
                "。"
            )
        elif kind == "model" or kind == "rewards" and not rated:
            sentences.append(
                f"「{names}」の「目標」には、着いてほしい状態を、状態の列の順に"
                "書いてください。" + (
                    "目標は、全ての作業で同じです。作業ごとに違うなら、成功した"
                    "行にだけ 1 が付く列のある記録を入れてください。"
                ) * (kind == "rewards" and columns.task is not None)
            )
    elif kind == "plan":
        sentences = [
            f"{text}の例を入れました。「{names}」で、動きのモデルの学習の結果に"
            "ある final_model.pt の場所、始めの状態、目標、操作の数と範囲を、自"
            "分のものに書き直してください。「W: モデル」の後の数は、学習した課"
            "題の式と同じにします。",
            "動きのモデルを学んだ課題の式に「状態の中心」「状態の幅」「操作の中"
            "心」「操作の幅」の行があれば、その値を写してください。始めの状態と"
            "目標は元の大きさで書けます。操作の範囲は、幅で割った後の大きさで書"
            "きます。"
        ]
    elif kind == "path":
        sentences = [
            f"{text}の例を入れました。「{names}」と「{terms}」で、障害物の場所、"
            "始めと終わりの場所、離す距離を、自分のものに書き直してください。"
        ]
    elif kind == "pictures":
        sentences = [
            f"{text}の例を入れました。「{names}」で、角度と操作の列の名前と、「P:"
            " モデル」の最後の数 (操作の数) を、自分のものに書き直してください。"
            "値が数十や数百になる列は、1 ほどの大きさになるように割ります。"
        ]
    else:
        sentences = [
            f"{text}の例を入れました。「{names}」で、列の名前と、モデルが受け取"
            "る数と出す数を、自分のものに書き直してください。値が数十や数百に"
            "なる列は、1 ほどの大きさになるように割ってからモデルに渡します。"
        ]

    return sentences


def motion_guides(problem: dict, answers: dict) -> list[str]:
    """
    方策を決める課題で, 式の例のどこを直すかと, 例のままでは分からないことと,
    ほかの進め方の文を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (役割が「式で組み立てる」)
    answers: dict
        部品の名前から答え (motion_kind が値を返すもの)

    Returns
    ----------
    sentences: list[str]
        次にできることの文の並び
    """
    kind = motion_kind(answers)
    clues = BY_ID[f"{PART}.clues"]["title"]
    columns = None if kind in SOLVED else recorded_columns(problem)
    filmed = columns if isinstance(columns, Pictures) else None
    if filmed:
        # カメラのある記録には, まねる例と動きのモデルの例だけを合わせる
        columns = filmed if kind in PICTURED else None
        kind = PICTURED.get(kind, kind)
    elif kind in ("choices", "pictures"):
        # カメラの無い記録には, 写真を見る例を合わせられない
        columns = None
    drafted = placed_kind({
        name: get_value(problem, f"{PART}.compose.{name}") for name in FIELDS
    }, columns=columns) is not None

    # 例に手を入れた後は, 例の話をしない
    sentences = placed_sentences(kind, columns) if drafted else []
    sentences += depth_sentences(problem) if filmed else []
    if drafted and columns is not None and kind not in ("model", "world"):
        sentences += task_sentences(problem, columns.task)
    if kind == "path":
        sentences.append(
            "ロボットの腕なら、関節の角度を求める値にして、そこから手先や肘の位"
            "置を計算します。"
        )
    elif kind == "plan":
        sentences.append(
            "動きのモデルは、続けて進めるほどずれがたまり、記録に無い状態では当"
            "てになりません。実際に動かすときは、初めの 10 回分ほどだけ操作し、"
            "動いた後の状態を「始めの状態」に、残りの回数を「操作」と「動き」に"
            "書いて、計画し直してください。平面を動く装置で試すと、40 回分を 1 "
            "度に計画したときは目標から 100 mm ほどずれ、10 回ごとに計画し直す"
            "と 10 から 17 mm になりました。"
        )
    elif kind == "pictures":
        sentences += [
            *frame_sentences(problem, columns, drafted),
            *goal_sentences(problem, columns, drafted),
            *past_sentences(problem, columns, drafted)
        ] if columns else unfilmed_sentences(problem)
        sentences += picture_guides(problem, columns is not None)
    elif filmed and kind == "world":
        sentences += filmed_guides(filmed)
    elif filmed:
        known = "、".join(filter(None, (filmed.state, filmed.action)))
        sentences.append(
            "カメラのある記録に合わせた例は、まだありません。例の列の名前を、入れ"
            f"た記録の名前 ({known}) に書き直してください。1 回の実演ごとの番号は "
            f"{filmed.run} です。次の時刻の写真は「次の写真: {filmed.images[0]} の"
            f"次の行, {filmed.run} ごと」と書くと使えます。"
        )
    elif columns is None:
        sentences.append(
            "表は、1 行が 1 つの時刻の記録です。続けて動かした 1 回ごとの番号と"
            f"、状態と操作{'と報酬' if kind in RATED else ''}の列が要ります。"
        )
    elif kind == "imitation":
        sentences += past_sentences(problem, columns, drafted)
    if kind in RATED:
        sentences += [
            "確認に使う値は記録だけから計算した見込みなので、動かしたときに成功"
            "するかは分かりません。実機かシミュレータで動かして確認してください"
            "。",
            "試しながら学べる環境があるなら、"
            f"「{BY_ID[f'{PART}.materials']['title']}」で「"
            f"{answer_names('materials', ['environment'])[0]}」も選ぶと、"
            f"「{LEARNED_NAMES['policy', 'effect']}」のテンプレートで学べます。"
        ]
    elif kind == "world" and not filmed:
        sentences.append(
            "動きのモデルは、続けて進めるほどずれがたまります。「10 行先の状態の"
            "ずれ」が「動かないとしたときの 10 行先のずれ」よりどれだけ小さいか"
            "で、10 行先まで使えるかを確認してください。学習の前のモデルは大き"
            "く外れるので、それと比べるだけでは実際より良く見えます。記録に無い"
            "状態では、当てになりません。"
        )
        chosen = "、".join(
            f"「{BY_ID[f'{PART}.{axis}']['title']}」で「"
            f"{answer_names(axis, [value])[0]}」"
            for axis, value in (
                ("keeps", "solution"), ("materials", "model"),
                ("shapes", "motion")
            )
        )
        sentences.append(
            f"学習したモデルで操作の並びを計画するには、別の課題を作り、{chosen}"
            "を選びます。その式の例が入ります。"
        )
    elif kind == "imitation" and columns is not None and columns.past:
        sentences.append(
            "差が小さくても、続けて動かしたときに成功するかは分かりません。実機か"
            "シミュレータで動かして確認してください。"
        )
    elif kind not in (*SOLVED, "pictures", "world"):
        sentences.append(
            "動きのモデルの中では、記録したそれぞれの状態から続けて動かします。"
            "記録に無い状態では当てにならないので、うまくいった動かし方も、実機"
            "かシミュレータで確認してください。"
        )
    if kind == "rewards" and columns is None:
        sentences.append(
            "成功した行にだけ報酬 1 が付く記録なら、報酬の行を「次の報酬: 報酬"
            " の次の行, 回 ごと」で取り出し、「0.1 * 報酬 + 0.95 * 遅いQ(…)」"
            "を「次の報酬 + 0.95 * (1 - 次の報酬) * 遅いQ(…)」と書き直してく"
            "ださい。"
        )
    if kind == "rewards":
        sentences.append(
            f"良さを位置や操作の式で書けるなら、「{clues}」で「"
            f"{answer_names('clues', ['self'])[0]}」も選ぶと、動きのモデルを記録"
            "から学び、その中で動かし方を学ぶ例に替わります。"
        )
    sentences.append("残りの問いに答えると、学習のコードを書き出せます。")

    return sentences


def unfilmed_sentences(problem: dict) -> list[str]:
    """
    写真を見て実演をまねる課題に, 使える写真の無い記録を入れたことと, 直し方の文を
    作る関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    sentences: list[str]
        画面の文 (実演の記録を入れていないか, カメラのある記録なら空)
    """
    record = demonstrations_of(problem)
    sentences = [
        "入れた記録には、モデルに渡せる写真も深度もありません。深度のカメラの動画は"
        "、記録に距離の範囲 (video.depth_min など) が書いてあるときだけ使えます。写"
        "真も見て動くなら、カラーか深度のカメラの画像がある記録を入れてください。写"
        "真を使わないなら、「"
        f"{BY_ID[f'{PART}.materials']['title']}」の答えを「"
        f"{answer_names('materials', ['trajectory'])[0]}」だけにしてください。入れ"
        "た記録の状態から操作を決める式の例に替わります。"
    ] if record and not record.get("cameras") else []

    return sentences


def frame_sentences(
    problem: dict, pictures: Pictures, drafted: bool
) -> list[str]:
    """
    写真を見て実演をまねる課題で, モデルに渡す写真の枚数と, その選び方の文を作る関
    数

    Parameters
    ----------
    problem: dict
        問題の設定
    pictures: Pictures
        記録の名前と数
    drafted: bool
        欄の中身が, 入れた例のままか

    Returns
    ----------
    sentences: list[str]
        画面の文 (自分で書き替えた式で, 枚数に答えていなければ空)
    """
    count, lines = pictures.frames, frame_lines(pictures)
    names = str(get_value(problem, f"{PART}.compose.names") or "")
    written = {line.strip() for line in names.splitlines()}

    # 端の値を繰り返すことを書いていない式 (例に足す前に入れたもの) は, 動かし始め
    # を計算できない
    held = drafted or set(lines) <= written
    bare = {line.removesuffix(HELD) for line in lines}
    if count == 1:
        sentences = [
            "モデルに渡す写真は、その時刻の 1 枚です。写真に動いているものが写る"
            f"なら、「{FRAMES_TITLE}」に 2 以上の数を答えてください。1 枚では、動"
            "く向きと速さが分かりません。"
        ] if drafted else []
    elif held or bare <= {line.removesuffix(HELD) for line in written}:
        sentences = [
            f"モデルに、続けて撮った {count} 枚の写真を渡します。学習した後に使う"
            f"ときも、前の {count - 1} 枚の写真を一緒に渡してください。" + (
                "動かし始めは、始めの写真が前から続いていたとみなして、その写真だ"
                "けで計算します。学習でも、実演の始めを同じように扱います。"
                if held else
                f"どの実演でも、初めの {count - 1} 行は前の写真が足りないので、学"
                "習に使いません。動かし始めの写真だけでは計算できません。計算でき"
                f"るようにするなら、「{'」「'.join(sorted(bare))}」の後に「{HELD}"
                "」を書き足し、書き出し直して、学習し直してください。"
            )
        ]
    else:
        sentences = [
            f"「{FRAMES_TITLE}」に {count} と答えましたが、式は自分で書き替えたも"
            "のなので、変えていません。前の写真も渡すなら、「"
            f"{BY_ID[f'{PART}.compose.names']['title']}」に「{'」「'.join(lines)}"
            f"」の行を足し、モデルに渡す {'、'.join(pictures.images)} を "
            f"{'、'.join(seen_images(pictures))} に書き替えてください。"
        ]

    return sentences


def goal_sentences(
    problem: dict, pictures: Pictures, drafted: bool
) -> list[str]:
    """
    写真を見て実演をまねる課題で, 目標の写真の選び方と, 使うときに渡す写真の文を作
    る関数

    Parameters
    ----------
    problem: dict
        問題の設定
    pictures: Pictures
        記録の名前と数
    drafted: bool
        欄の中身が, 入れた例のままか

    Returns
    ----------
    sentences: list[str]
        画面の文 (自分で書き替えた式で, カメラを選んでいなければ空)
    """
    names = str(get_value(problem, f"{PART}.compose.names") or "")
    if not pictures.goals:
        sentences = [
            "モデルは、今の写真と状態だけから操作を決めます。同じ見た目の物のどれ"
            f"へ運ぶかが毎回違うなど、それだけでは目標が分からない作業なら、「"
            f"{GOAL_TITLE}」に答えてください。"
        ] if drafted else []
        return sentences
    [goal] = pictures.goals
    sentences = [
        f"{goal} は、{read_goal(problem)} で撮った、1 回の実演の最後の写真です。"
        + (
            "目標の写真としてモデルに渡します。学習した後に使うときは、今の写真と"
            "一緒に、ロボットが目標の動作を終えた姿の写真を渡してください。"
            if goal in names else
            "式は自分で書き替えたものなので、変えていません。目標の写真も渡すな"
            f"ら、モデルに渡す写真の後に {goal} を書き足してください。"
        ),
        "最後が成功で終わっていない実演があると、間違った目標を学びます。その実演"
        "は、記録から外してください。"
    ]

    return sentences


def past_sentences(
    problem: dict, columns: Union[Columns, Pictures], drafted: bool
) -> list[str]:
    """
    実演をまねる課題で, モデルに渡す前の状態の選び方と, 動かすときの使い方の文を作
    る関数

    Parameters
    ----------
    problem: dict
        問題の設定
    columns: Union[Columns, Pictures]
        記録の列か, カメラのある記録の名前と数
    drafted: bool
        欄の中身が, 入れた例のままか

    Returns
    ----------
    sentences: list[str]
        画面の文 (状態の無い記録か, 自分で書き替えた式で, 行の数に答えていなけ
        れば空)
    """
    names = str(get_value(problem, f"{PART}.compose.names") or "")
    written = {line.strip() for line in names.splitlines()}
    lines, count = past_lines(columns), columns.past
    steps = 1
    if isinstance(columns, Pictures):
        # 読み直す前でも, 答えた歩数に合わせる
        steps = chosen_steps(problem) or columns.steps
    if isinstance(columns, Pictures) and columns.state is None:
        sentences = []
    elif not count:
        # まとめて動かすときは, 渡しても良くならなかったので勧めない
        sentences = [
            "モデルに渡す状態は、その時刻のものだけです。物に当たった瞬間だけ出る"
            "力のように、すぐに消える値の後で動きを変える作業で、操作を 1 行ごと"
            f"に計算し直すなら、「{PAST_TITLE}」に行の数を答えてください。"
        ] if drafted and steps == 1 else []
    elif drafted or set(lines) <= written:
        sentences = [
            f"モデルに、その時刻の状態と、前の {count} 行の状態を渡します。学習し"
            f"た後に使うときも、前の {count} 行を一緒に渡してください。動かし始め"
            "は、始めの状態が前から続いていたとみなして計算します。",
            "動かすときは、操作を 1 行ごとに計算し直してください。押しながらなぞ"
            "って穴に入れる課題で試すと、前の 5 行を渡して 1 行ごとに計算したとき"
            "だけ、成功が増えました。5 行分をまとめて動かすと、渡しても良くなりま"
            "せんでした。" + (
                f"{steps} 歩分をまとめて動かすなら、「{PAST_TITLE}」の答えを空に"
                "してください。" if steps > 1 else ""
            )
        ]
    else:
        sentences = [
            f"「{PAST_TITLE}」に {count} と答えましたが、式は自分で書き替えたもの"
            f"なので、変えていません。前の状態も渡すなら、「"
            f"{BY_ID[f'{PART}.compose.names']['title']}」に「{lines[0]}」の行を足"
            "し、モデルに渡してください。"
        ]

    return sentences


def picture_guides(problem: dict, fitted: bool) -> list[str]:
    """
    写真を見て実演をまねる課題の, データの入れ方と確かめ方の文を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定
    fitted: bool
        例を, 入れた記録に合わせたか

    Returns
    ----------
    sentences: list[str]
        画面の文の並び
    """
    measures = str(get_value(problem, f"{PART}.compose.measures") or "")
    sentences = recorded_steps(problem) if fitted else [
        "データは、カメラのあるロボットの実演の記録 (LeRobot の形のフォルダ) か、"
        "写真のフォルダに、写真ごとの状態と操作を書いた表 (metadata.csv) を置いた"
        "ものです。1 本の実演の写真は隣どうしがよく似ているので、表に実演の番号の"
        f"列も入れて、「{BY_ID[TOGETHER]['title']}」で選んでください。"
    ]
    sentences += [
        "「実演の操作との差」は、「いつも平均の操作を答えたときの差」と比べてくだ"
        "さい。それより小さくならなければ、実演の回数を増やしてください。「どの件"
        "にも平均の写真を渡したときの差」とほとんど同じなら、写真を使わずに答えて"
        "います。",
        *([
            f"「{STILL_NAME}」は、今の状態をそのまま操作として答えたときの差で"
            "す。「実演の操作との差」がそれより小さくならなければ、平均の操作より"
            "良くても、方策を学べていません。"
        ] if STILL_NAME in measures else []),
        "差が小さくても、続けて動かしたときに成功するかは分かりません。実機かシミ"
        "ュレータで動かして確認してください。"
    ]

    return sentences


def task_sentences(problem: dict, task: Optional[str]) -> list[str]:
    """
    作業がいくつもある実演の記録で, 入れた例が作業を区別するかを伝える文を作る関
    数

    Parameters
    ----------
    problem: dict
        問題の設定 (実演の記録を入れたもの)
    task: Optional[str]
        例で使う, 作業の文の列の名前 (区別しなければ None)

    Returns
    ----------
    sentences: list[str]
        画面の文 (作業が 1 種類なら空)
    """
    record = demonstrations_of(problem)
    count = record.get("tasks", 0)

    # 役割を後から選ぶと, データを読み直すまで, 作業に番号が付いていない
    reading = get_value(problem, "data.reading") or {}
    if task:
        sentences = [
            f"記録には {count:,} 種類の作業があるので、作業の文の列 {task} もモデ"
            "ルに渡し、作業ごとに違う操作を学びます。学習した後に使うときも、同じ"
            "文を渡してください。学習に無い文の作業はできません。"
        ]
    elif count > 1 and reading.get("kinds") is not False:
        sentences = [
            f"記録には {count:,} 種類の作業の文がありますが、この例は作業を区別し"
            "ません。同じ場面で作業ごとに違う操作をした記録では、その平均の操作を"
            f"学びます。種類が {MAX_NAMES:,} より多いか、同じ文の実演がほとんど無"
            "い記録では、文から作業の違いを学べないためです。1 つの作業の実演だけ"
            "を入れるか、同じ作業の文をそろえてから入れ直してください。"
        ]
    else:
        sentences = []

    return sentences


def filmed_guides(pictures: Pictures) -> list[str]:
    """
    カメラのある記録から動きのモデルを学ぶ課題の, 確かめ方と, ほかの当て方の文を
    作る関数

    Parameters
    ----------
    pictures: Pictures
        記録の名前と数

    Returns
    ----------
    sentences: list[str]
        画面の文の並び
    """
    [image, *_] = given_images(pictures, pictures.images)
    count = len(pictures.sizes[pictures.action])
    sentences = [
        "「次の状態のずれ」は、「動かないとしたときの次の状態のずれ」と比べてくだ"
        "さい。それより小さくならなければ、動きを学べていません。"
    ] if pictures.state else []
    sentences += [
        "「次の特徴との差」は、「次も今と同じと答えたときの特徴の差」と比べてくだ"
        "さい。「写真ごとの特徴の散らばり」が 0 に近いときは、どの写真からも同じ特"
        "徴を取り出しているので、差が小さくても次の写真を当てたことになりません。",
        "動きのモデルは、続けて進めるほどずれがたまり、記録に無い状態では当てにな"
        "りません。",
        "前と後の写真から、間の操作を当てることもできます。「"
        f"{BY_ID[f'{PART}.compose.names']['title']}」に「G: モデル {image}, 次の"
        f"{image} -> {count}」の行を足し、「mse(G({image}, 次の{image}), 操作)」"
        "を小さくします。学習した後に使うときも、1 件につき前と後の 2 枚の写真が"
        "要ります。"
    ]

    return sentences


def missing_sentences(answers: dict) -> list[str]:
    """
    始点にできるテンプレートも無いときの, 結論の文を作る関数

    Parameters
    ----------
    answers: dict
        部品の名前から答え

    Returns
    ----------
    sentences: list[str]
        画面の文の並び. 使うテンプレートが無い答え, 一緒に使うテンプレートが無い組み合わせ,
        判定できない答えの順
    """
    # 使うテンプレートが無い値を除いて, 一緒に使うテンプレートが無い部品の組
    absent, own = absent_values(answers), own_values(answers)
    usable = {axis: [value for value in known_values(axis, answers.get(axis))
                     if value not in absent.get(axis, [])]
              for axis in PHRASES}
    axes = clashing_axes(usable)

    # 自分の言葉の答えだけが理由なら, 無いとは言い切らない
    sentences = []
    if absent or axes:
        sentences.append(NO_TEMPLATE)
    if absent:
        sentences.append(absent_sentence(absent))
    if axes and absent:
        sentences.append(f"{described_template(usable, axes)}も、まだありま"
                         "せん。")
    elif axes:
        sentences += [
            f"足りないのは、{described_template(usable, axes)}です。",
            "選択肢から選んだ答えには、1 つずつなら、使えるテンプレートがあります。"
            if own else
            "1 つずつなら、どの答えにも、使えるテンプレートがあります。"
        ]
    if own:
        sentences.append(own_sentence(own))

    # 手で書いたファイルの, 文字でない値だけの答え
    broken = unread_axes(answers)
    if broken and not (absent or axes):
        sentences.append(f"{'と'.join(broken)}の答えを読めないので、使える"
                         "テンプレートがあるかを判定できません。")

    return sentences


def unread_axes(answers: dict) -> list[str]:
    """
    選択肢の値も自分の言葉も入っていない部品を, 画面の言葉で返す関数

    Parameters
    ----------
    answers: dict
        部品の名前から答え

    Returns
    ----------
    names: list[str]
        手で書いたファイルに, 文字でない値だけが入っている部品の短い名前
    """
    names = [FORM_NAMES[axis] for axis in SEEN_AXES
             if answers.get(axis) and not answered(axis, answers)]

    return names


def absent_sentence(absent: dict) -> str:
    """
    使うテンプレートが 1 つも無い答えを伝える文を作る関数

    Parameters
    ----------
    absent: dict
        使うテンプレートが無い値 (absent_values の結果. 空でないもの)

    Returns
    ----------
    sentence: str
        画面の文
    """
    # 2 つ以上のときは, 全てに対応する 1 つのテンプレートが無いとは読めないように
    names = unused_text(absent)
    sentence = (f"{names}に対応するテンプレートは、まだ 1 つもありません。"
                if count_values(absent) == 1 else
                f"{names}は、どれも対応するテンプレートがまだありません。")

    return sentence


def own_sentence(own: dict) -> str:
    """
    自分の言葉の答えは判定できないことを伝える文を作る関数

    Parameters
    ----------
    own: dict
        自分の言葉の答え (own_values の結果. 空でないもの)

    Returns
    ----------
    sentence: str
        画面の文
    """
    sentence = (f"{unused_text(own)}は自分の言葉の答えなので、対応するテンプレートが"
                "あるかを判定できません。")

    return sentence


def ahead_hint(given: bool) -> str:
    """
    1 度に出す行動が 1 歩分のときに伝える, まとめて出す方法の文を返す関数

    Parameters
    ----------
    given: bool
        実演の記録を入れたか

    Returns
    ----------
    sentence: str
        画面の文
    """
    when = "" if given else "実演の記録を入れた後に、"
    sentence = (
        "1 度に出す行動は、答えなければ 1 歩分です。何歩分かをまとめて出すなら、"
        f"{when}「{AHEAD_TITLE}」に歩数を答えてください。まとめて出すと、動きが"
        "滑らかにつながりやすくなります。長いほど良いとは限らないので、動かした"
        "ときの成功率で比べてください。"
    )

    return sentence


def recorded_steps(problem: dict) -> list[str]:
    """
    実演をまねる課題の, 記録の入れ方と, まとめて出す歩数の選び方の文を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    sentences: list[str]
        画面の文の並び (2 歩以上をまとめて出す記録か, 実演の記録でないデータ
        を入れていれば空. 歩数の答えとデータが違えば, その理由だけ)
    """
    action = demonstrations_of(problem).get("action") or {}
    fault = steps_fault(problem)
    if not get_value(problem, "data.source"):
        sentences = [RECORDED_HINT, ahead_hint(False)]
    elif fault:
        sentences = [fault]
    else:
        single = action.get("steps") == 1 and chosen_steps(problem) == 1
        sentences = [ahead_hint(True)] if single else []

    return sentences


def next_sentences(
    problem: dict, status: str, answers: dict, rows: list[dict],
    needs: list[dict], stages: list[dict]
) -> list[str]:
    """
    次にできることの文を作る関数

    答えを, 事実と違うものに変えるようには勧めない

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)
    status: str
        テンプレートがあるか (form_support の status)
    answers: dict
        部品の名前から答え
    rows: list[dict]
        候補のテンプレートの行
    needs: list[dict]
        テンプレートに要るのに, 答えに無いもの
    stages: list[dict]
        段の並び (split_stages の結果. 段に分けないなら空)

    Returns
    ----------
    sentences: list[str]
        画面の文の並び
    """
    role = active_value(problem, ROLE_KEY)
    title = BY_ID[ROLE_KEY]["title"]
    picked = role in [row["role"] for row in rows]
    own = own_values(answers)
    sentences = []

    # 足りないものは, 実際にあるときだけ足す答え
    if needs and not stages:
        sentences.append(supply_text(needs, answers))
    if own:
        sentences.append("自分の言葉の答えに当てはまる選択肢があれば、それも"
                         "選んでください。無ければ、そのままで構いません。")
    if stages:
        sentences += stage_steps(problem, answers, stages, needs)
    elif status == "ready":
        sentences += output_choice(problem, answers, rows)
        if follows_demonstrations(problem):
            sentences += recorded_steps(problem)
        # 部品を組み立てるテンプレートは, 入れたデータの中身を見て書き出す
        needed = any(row["skeleton"] == "assembly" for row in rows)
        sentences.append(("データを入れて、" if needed else "")
                         + "残りの問いに答えると、学習のコードを書き出せま"
                         "す。" if picked else
                         f"「{title}」で、使うテンプレートを選んでください。")
    elif status == "partial":
        if not picked and not needs:
            sentences.append(f"近いテンプレートから始めるなら、「{title}」でテンプレートを"
                             "選んでください。")
        if all(uncovered(row, answers) for row in rows):
            sentences.append(
                "書き出した学習のコードが自分の言葉の答えに合うかを確認し、"
                "合わない所は自分で直してください。"
                if any(uncovered(row, answers) == own for row in rows) else
                "テンプレートが使わない答えの分は、書き出した学習のコードを自分で"
                "直してください。"
            )
        if answers["clues"] == [UNLEARNED["clues"]]:
            sentences += [f"学ばずに答えを求めるなら、「{ROLE_NAMES[OWN]}」を"
                          "選ぶと、書いた形をそのまま残せます。"
                          ] if role != OWN else []
        else:
            sentences.append("答えの全てに合わせて学ぶ場合、" + CHOOSE_COMPOSE)
            sentences += [OWN_STEP] if role != OWN else []
    elif status == "missing":
        # 自分の言葉の答えだけが理由なら, テンプレートが無いとは言い切らない
        unsure = missing_sentences(answers)[:1] != [NO_TEMPLATE]
        broken = unread_axes(answers)
        if broken:
            sentences.append(f"{'と'.join(broken)}を選び直してください。")
        guide = f"「{title}」では、" if role is None else ""
        sentences += [
            ("当てはまる選択肢が無ければ、" if unsure else "")
            + guide + CHOOSE_COMPOSE,
            OWN_STEP if role != OWN else
            "式で書けないなら、学習のコードを自分で用意してください。"
            "残りの問いに答えると、書いた形を要約の文で残せます。"
        ]
    else:
        if is_solvable(answers) and role != OWN:
            sentences.append(OWN_STEP)
        sentences.append("残りの問いに答えると、書いた形を要約の文で残せま"
                         "す。")
    # 学ばずに解く道は, テンプレートが合うときも, 学ばない課題でも伝える
    if is_solvable(answers) and not any(
        step in sentence for sentence in sentences
        for step in (COMPOSE_STEP, CHOOSE_COMPOSE)
    ):
        sentences.insert(len(sentences) if status == "ready" else 0,
                         SOLVE_STEP)
    if status not in ("ready", "untrained") and active_value(
        problem, f"{PART}.builds"
    ) == ["ready"]:
        sentences.append("学習済みのモデルをそのまま使うなら、学習のコードは要り"
                         "ません。")

    return sentences


def stages_text(stages: list[dict]) -> str:
    """
    段を, 出すものの形で呼ぶ文字にする関数

    Parameters
    ----------
    stages: list[dict]
        段の並び (split_stages の結果)

    Returns
    ----------
    text: str
        「クラス」を出す段と「連続値」「分布」を出す段, の形の文字 (3 つ
        以上は「、」でつなぐ)
    """
    text = ("と" if len(stages) == 2 else "、").join(
        f"{quoted_names('shapes', stage['shapes'], '')}を出す段"
        for stage in stages
    )

    return text


def split_reasons(answers: dict, stages: list[dict]) -> list[str]:
    """
    1 つの段ではなく, 段に分けて学ぶ理由の文を作る関数

    Parameters
    ----------
    answers: dict
        部品の名前から答え
    stages: list[dict]
        学べる段の並び

    Returns
    ----------
    sentences: list[str]
        画面の文 (学べる段が 1 つなら空)
    """
    # 全ての形を一度に学べるテンプレートがあれば, それが使わない答えが理由 (要る
    # ものが答えに無いテンプレートは, 使えるように読めるので挙げない)
    learned = [shape for stage in stages for shape in stage["shapes"]]
    whole = [row for row in near_rows(answers)
             if set(learned) <= set(row["shapes"])
             and not missed_axes(row, answers)
             and not missing_needs(row, answers)]
    if len(stages) < 2:
        sentences = []
    elif whole:
        # モデルを使って自分で求めれば残せるものは, 分ける理由ではない
        nearest = min(whole, key=lambda row: distance(row, answers))
        rest = {axis: [value for value in values if axis != "keeps"
                       or value not in nearest.get("derived", ())]
                for axis, values in uncovered(nearest, answers).items()
                if axis != "shapes"}
        left = unused_text({axis: values for axis, values in rest.items()
                            if values})
        sentences = [f"{unused_text({'shapes': learned})}を一度に学ぶテンプレートは"
                     f"ありますが、そのテンプレートでは、{left}が使えません。"]
    else:
        sentences = [rival_sentence("shapes", learned)]

    return sentences


def premise_sentences(answers: dict, stages: list[dict]) -> list[str]:
    """
    段ごとに, 学べると答えるときの条件の文を作る関数

    Parameters
    ----------
    answers: dict
        部品の名前から答え
    stages: list[dict]
        学べる段の並び

    Returns
    ----------
    sentences: list[str]
        画面の文の並び (成果物と手がかりの答えの全てを使う段は
        入れない)
    """
    sentences = []
    for stage in stages:
        left = uncovered(stage["row"], answers)
        terms = [f"{FORM_NAMES[axis]}が" + quoted_names(
            axis, used_values(stage, axis, answers), "か"
        ) for axis in STAGE_AXES if axis in left]
        if terms:
            sentences.append(f"{stages_text([stage])}は、{'で、'.join(terms)}"
                             "のときに学習できます。")

    return sentences


def apart_sentences(answers: dict, apart: dict[str, list[str]]) -> list[str]:
    """
    段に分けてもまだ使えない答えを, 理由と一緒に伝える文を作る関数

    Parameters
    ----------
    answers: dict
        部品の名前から答え
    apart: dict[str, list[str]]
        使うテンプレートはあるのに, どの学べる段も使わない値 (部品の名前から値の
        並び)

    Returns
    ----------
    sentences: list[str]
        画面の文の並び
    """
    # 条件のほかは合うテンプレートがある形は, そのテンプレートが受け持たない条件が理由
    plain = {**answers, "traits": None}
    reasons: dict[tuple[str, ...], list[str]] = {}
    for shape in apart.get("shapes", []):
        fits = [row for row in SINGLE_ROWS if shape in row["shapes"]
                and not missed_axes(row, plain)
                and not missing_needs(row, plain)
                and "materials" not in uncovered(row, plain)]
        traits = tuple(trait for trait in answered("traits", answers)
                       if fits and not any(trait in row["traits"]
                                           for row in fits))
        reasons.setdefault(traits, []).append(shape)
    sentences = [
        f"{quoted_names('shapes', shapes, '')}を出すテンプレートはありますが、"
        + (f"{unused_text({'traits': list(traits)})}と一緒には、"
           if traits else f"{other_answers('shapes', answers)}と組み合わせて"
           "は、")
        + "まだ使えません。" for traits, shapes in reasons.items()
    ]
    sentences += [
        f"{unused_text({axis: values})}を使うテンプレートはありますが、"
        f"{other_answers(axis, answers)}と組み合わせては、まだ使えません。"
        for axis, values in apart.items() if axis != "shapes"
    ]

    return sentences


def other_answers(axis: str, answers: dict) -> str:
    """
    1 つの部品のほかに答えた部品を, 画面の言葉で並べる関数

    Parameters
    ----------
    axis: str
        除く部品の名前
    answers: dict
        部品の名前から答え

    Returns
    ----------
    text: str
        ほかの答え (入力データ、手がかり), の形の文字
    """
    names = [FORM_NAMES[other] for other in SEEN_AXES
             if other != axis and answered(other, answers)]
    text = f"ほかの答え ({'、'.join(names)}) "

    return text


def stage_limits(answers: dict, stages: list[dict]) -> list[str]:
    """
    学べる段のテンプレートが, 出せないものと読めないものの文を作る関数

    Parameters
    ----------
    answers: dict
        部品の名前から答え
    stages: list[dict]
        学べる段の並び

    Returns
    ----------
    sentences: list[str]
        画面の文の並び (どの段のことかを頭に付ける)
    """
    sentences = []
    for stage in stages:
        rows, name = [stage["row"]], stages_text([stage])
        if len(stage["shapes"]) > 1:
            sentences.append(f"{name}のモデルが、{len(stage['shapes'])} つの"
                             "形に一度に答えられるのは、同じ 1 つのことを別の"
                             "形で表すときだけです。")
        sentences += [f"{name}では、{limit}" for limit in (
            *written_sentences(stage["shapes"], rows),
            *text_only_sentences(answers, rows), *limit_sentences(rows),
            *limit_sentences(rows, UNREAD), *caution_sentences(rows)
        )]

    return sentences


def stage_sentences(
    answers: dict, stages: list[dict], values: list[dict]
) -> list[str]:
    """
    段に分ければ学べる形があるときの, 結論の文を作る関数

    段の順番は答えだけでは分からないので, 分け方だけを伝える

    Parameters
    ----------
    answers: dict
        部品の名前から答え
    stages: list[dict]
        段の並び (split_stages の結果)
    values: list[dict]
        答えた値の 1 つずつが, どれかの段で使えるか (answered_values の結果)

    Returns
    ----------
    sentences: list[str]
        画面の文の並び. 学べる段とその条件, 段に分ける理由, どの段も使わ
        ない答えとその理由, 別々に学ぶことの注意, テンプレートが出せないものの順
    """
    # 分ければ学べるという結論が先. 理由を先にすると, 学べない課題と読み
    # 違えやすいため
    ready = [stage for stage in stages if stage["ready"]]
    premises = premise_sentences(answers, ready)
    whole = len(ready) == len(stages)
    target = f"{stages_text(ready)}" + (
        f"の {len(ready)} つ" if len(ready) > 2 else ""
    )
    sentences = [
        f"課題を{target if whole else '段'}に"
        + ("分け、次の条件がそろえば、" if premises else "分ければ、")
        + ("どの段のモデルも" if whole else f"{stages_text(ready)}のモデルは")
        + "、今あるテンプレートで学習できます。",
        *premises
    ]

    # 分ける理由を伝えるのは, 学べる段が 2 つ以上あるときだけ
    sentences += split_reasons(answers, ready)

    # どの段の学習のコードだけでも残せないものは, 自分ですることを
    rows = [stage["row"] for stage in ready]
    kept = {value for row in rows for value in row["keeps"]
            if value not in row.get("derived", ())}
    derived = [value for value in answered("keeps", answers)
               if value not in kept
               and any(value in row["keeps"] for row in rows)]
    if derived:
        sentences.append(derived_steps(derived, "段のモデル"))

    # どの段も使わない答えは, 理由ごとに. 要るものが足りないテンプレートだけが使う
    # 答えは, 何が足りないかを後で伝える
    lacking = lacking_stages(answers, stages)
    left: dict[str, dict[str, list[str]]] = {}
    for item in values:
        if not any(item["value"] in stage["row"][item["axis"]]
                   for stage in lacking):
            left.setdefault(item["state"], {}).setdefault(
                item["axis"], []
            ).append(item["value"])
    if "absent" in left:
        sentences.append(absent_sentence(left["absent"]))
    sentences += apart_sentences(answers, left.get("apart", {}))
    for stage in lacking:
        facts = needs_sentences(missing_needs(stage["row"], answers), answers)
        sentences += [
            f"{stages_text([stage])}に一番近いのは"
            f"{template_names([stage['row']], 'か')}ですが、{facts[0]}",
            *facts[1:]
        ]
    if "own_words" in left:
        sentences.append(own_sentence(left["own_words"]))
    sentences.append("段ごとに別々のモデルを学習するので、段の出力どうしが"
                     "食い違うことがあります。")
    sentences += stage_limits(answers, ready)

    return sentences


def lacking_stages(answers: dict, stages: list[dict]) -> list[dict]:
    """
    近いテンプレートに要るものが, 答えに足りない段を返す関数

    Parameters
    ----------
    answers: dict
        部品の名前から答え
    stages: list[dict]
        段の並び (split_stages の結果)

    Returns
    ----------
    lacking: list[dict]
        学べない段のうち, 始点にするテンプレートに要るもの (環境など) が答えに
        無いもの
    """
    lacking = [stage for stage in stages if stage["row"] is not None
               and missing_needs(stage["row"], answers)]

    return lacking


def stage_steps(
    problem: dict, answers: dict, stages: list[dict], needs: list[dict]
) -> list[str]:
    """
    段に分ければ学べる形があるときの, 次にできることの文を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)
    answers: dict
        部品の名前から答え
    stages: list[dict]
        段の並び (split_stages の結果)
    needs: list[dict]
        学べない段の近いテンプレートに要るのに, 答えに無いもの

    Returns
    ----------
    sentences: list[str]
        画面の文の並び
    """
    # 段によって使うものが違う部品だけ, 段ごとに何を選ぶか
    ready = [stage for stage in stages if stage["ready"]]
    sentences = ["「段を足す」で段を足し、段ごとに、その段で出すものの形だけを"
                 "選んでください。"]
    for axis in parted_axes(answers, stages):
        picks = "、".join(
            f"{stages_text([stage])}では"
            + quoted_names(axis, used_values(stage, axis, answers), "か")
            for stage in ready
        )
        sentences.append(f"{FORM_NAMES[axis]}は、{picks}を選んでください。")

    # 段の並べ方と, 段のつなぎ
    last = [stage for stage in stages if stage["last"]]
    if last:
        sentences.append(f"{stages_text(last)}は、最後に置いてください。")
    if must_join(problem):
        kind = get_value(problem, "issue.kind")
        sentences.append(
            ("何かを決める課題なので、" if kind == "decide" else
             "出力を使って何かを決める課題なら、")
            + "後ろの段では、前の段の出力を入力に使う必要があります。"
        )

    # 学べない段は, 始点にできるテンプレートがあるかで分ける
    lacking = lacking_stages(answers, stages)
    near = [stage for stage in stages if stage["row"] is not None
            and not stage["ready"] and stage not in lacking]
    alone = [stage for stage in stages if stage["row"] is None]
    if lacking:
        sentences.append(f"{stages_text(lacking)}では、"
                         f"{supply_text(needs, answers)}無ければ、"
                         + COMPOSE_STEP)
    if near:
        sentences.append(f"{stages_text(near)}では、近いテンプレートを選び、書き出した"
                         "学習のコードを自分で直してください。")
    if alone:
        sentences.append(f"{stages_text(alone)}では、{COMPOSE_STEP}")
    sentences.append("段に分けずに 1 つのモデルで全てを学習するなら、"
                     f"「{BY_ID[ROLE_KEY]['title']}」で{COMPOSE_STEP}")

    return sentences


def output_choice(
    problem: dict, answers: dict, rows: list[dict]
) -> list[str]:
    """
    出すものの形の全てに答える出力の形を選ぶように伝える文を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)
    answers: dict
        部品の名前から答え
    rows: list[dict]
        答えの全てを使うテンプレートの行

    Returns
    ----------
    sentences: list[str]
        画面の文 (選ぶ余地が無いか, もう選んでいれば空)
    """
    # 出すものの形ごとに出力の形が違うとき (値と分布など) だけ
    outputs = {row["output"] for row in rows}
    others = {row["outputs"][shape] for row in rows
              for shape in known_values("shapes", answers["shapes"])
              } - outputs
    key = f"{PART}.output"
    if len(outputs) != 1 or not others or (
        get_value(problem, key) in list(outputs)
    ):
        return []
    name = OUTPUT_NAMES[outputs.pop()]
    sentences = [f"「{BY_ID[key]['title']}」では、「{name}」を選んでくださ"
                 "い。"]

    return sentences


def unlearned_answers(problem: dict) -> dict[str, list[str]]:
    """
    選んだテンプレートと出力の形が使わない答えを返す関数

    1 つのテンプレートが受ける答えでも, 出力の形を 1 つ選ぶと使わなくなるものがある
    ため

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    left: dict[str, list[str]]
        部品の名前から, 使わない答えの並び (役割か出力の形にまだ答えて
        いないか, テンプレートの表に無い組なら空)
    """
    names = ("role", "target.kind", "output")
    role, kind, output = (active_value(problem, f"{PART}.{name}")
                          for name in names)
    answers = form_answers(problem)

    # 成果物だけが違うテンプレートは, 出力の形を選んだために学ばない形のほかは
    # 全て使うときだけ
    table = [row for row in WIDER_ROWS
             if set(uncovered(row, answers)) <= {"shapes"}] if any(
        derived_values(row, answers) for row in exact_templates(answers)
    ) else []
    rows = [row for row in (*table, *SINGLE_ROWS)
            if (row["role"], row["output"]) == (role, output)
            and row["kind"] in (None, kind)]

    # 入れたデータの中身が決まっていれば, それを読むテンプレート. 選んだ入力データと違う
    # とき (表の中の文を, 入力データの「表」と答えたときなど) は絞らない
    contents = CONTENT_MATERIALS.get(content_kind_of(problem), ())
    materials = known_values("materials", answers["materials"])
    if set(contents) & set(materials):
        rows = [row for row in rows
                if set(contents) & set(row["materials"])] or rows

    # 使わない答えが最も少ないテンプレート. 1 つに決まらなければ, どれも使わない
    # ものだけ
    lefts = [uncovered(row, answers) for row in rows]
    least = [left for left in lefts
             if count_values(left) == min(map(count_values, lefts))]
    left = {}
    for axis in SEEN_AXES:
        values = [value for value in least[0].get(axis, [])
                  if all(value in item.get(axis, []) for item in least)
                  ] if least else []
        if values:
            left[axis] = values

    return left


def form_support(problem: dict) -> Optional[dict]:
    """
    課題の形の答えから, 学習のコードを書き出せるか, 書き出せないなら何が足り
    ないかと, 段に分ければ学べるかを返す関数

    データは読まず, 答えだけで決める

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, part_problem で段を取り出した問題)

    Returns
    ----------
    support: Optional[dict]
        次の項目を持つ辞書 (機械学習を使わない問題と, 成果物,
        出すものの形, 手がかりの 3 つに答えていない問題は None. グラフのデータ
        では, 合うテンプレートが無いことが先に決まるので, 答えていなくても返す).
        status: ready (答えの全てを使い, 要るものもそろうテンプレートがある. 成果物だけが違っても,
        テンプレートが作るモデルを使って自分で求められる
        ときを含む. 自分ですることは notes が伝える),
        stages (1 つの段では学べないが, 段に分ければ全ての形を学べる),
        some_stages (段に分ければ一部の形だけ学べる), partial (近いテンプレートは
        あるが, 使わない答えか足りないものがある), untrained (学ばない課題
        なので, 学習のコードは要らない), missing (始点にできるテンプレートも無い).
        templates: 一番近いテンプレートの並び (role, role_name, kind と, 使わない
        答え unused. 1 つに決まらなければ全て. 段に分けるなら空).
        values: 答えた値の 1 つずつ (axis, axis_name, value, label と,
        使えるか state. state は value_state を参照. 段に分けるなら, 学べる
        段のどれかが使う値を used にする).
        needs: テンプレートに要るのに答えに無いもの (axis, axis_name, value,
        label. 段に分けるなら, 学べない段の近いテンプレートに要るもの).
        stages: 段の分け方. 段に分けないなら空. 出す形 shapes と画面の
        名前 labels, 始点にするテンプレートの role と role_name (無ければ None),
        ready (その段だけの問題にして, 下の keeps と clues を答えれば, 答え
        の全てに合うテンプレートがあるか), その段で選ぶ成果物 keeps と手
        がかり clues (value と label の並び. どの段も同じ答えのままでよけ
        れば空). 最後の段にしか置けない段は最後に並べる.
        text: 結論の文. next: 次にできることの文の並び (式で組み立てると
        決めた課題では, どちらもテンプレートに触れない).
        notes: 合うテンプレートを使うときに必ず知らせる注意の文の並び (学習のコー
        ドが作るモデルを使って自分で求めるもの, テンプレートが出せないもの, 読め
        ない入力データ, 一緒に使う入力データの足し方, 選ぶ出力の形, テンプレートを使わずに式で
        解く道. ready でなければ空)

    Raises
    ----------
    ValueError
        段に分けた問題をそのまま渡した場合
    """
    # 役割から補った成果物は, 使う人の答えではないので待つ. 観測
    # から動作を決める役割と強化学習だけは, 方策を残すと答えたのと同じ扱い
    require_single(problem, "テンプレートに合うかの判定")
    role = active_value(problem, ROLE_KEY)
    graph = holds_graphs(problem)
    if get_value(problem, "ml.use") is not True or not graph and (
        not picks_behavior(problem)
        and not is_answered(get_value(problem, KEEPS_KEY))
    ):
        return None
    answers = form_answers(problem)
    if not graph and not all(
        known_values(axis, answers[axis]) or own_words(axis, answers[axis])
        for axis in DECIDING
    ):
        return None

    # 一番近いテンプレート (グラフのデータを読むテンプレートは無い). 段に分けるなら, 学べる段の
    # テンプレート (ほかの問いの答えから分かるものは, 分けた後の段に引き継がれない)
    rows = [] if graph else nearest_rows(
        answers, role, active_value(problem, f"{PART}.autonomous")
    )
    untrained = is_untrained(problem, answers, rows)
    solvable = is_solvable(answers)
    exact = any(is_exact(row, answers) for row in rows)
    asked = {axis: value for axis, value in answers.items() if axis != GIVEN}
    stages = [] if untrained or exact or graph else split_stages(
        asked, must_join(problem)
    )
    if untrained:
        rows = []
    elif stages:
        answers = asked
        rows = [stage["row"] for stage in stages if stage["ready"]]

    # 段に分けるなら, 足りないものは近いテンプレートの段の分. どれかの段が使う値は
    # 使える
    needs = needed_values(answers, [
        stage["row"] for stage in lacking_stages(answers, stages)
    ] if stages else rows)
    values = answered_values(answers, [
        {axis: {value for row in rows for value in matched_values(
            row, axis, answers.get(axis)
        )} for axis in SEEN_AXES}
    ] if stages else rows)

    # 結論
    if untrained:
        status = "untrained"
        sentences = [
            f"良さや条件を式で書けるなら、「{ROLE_NAMES[COMPOSE]}」で、解くため"
            "のコードを書き出せます。決まった手順や探索で答えを求めるなら、学習"
            "のコードは要りません。"
        ] if solvable else [
            "学ばない課題なので、学習のコードは要りません。",
            "学習済みのモデルをそのまま使うか、決まった手順や探索で、答えを求め"
            "てください。"
        ]
    elif exact:
        status = "ready"
        sentences = ready_sentences(answers, rows)
    elif stages:
        status = "stages" if len(rows) == len(stages) else "some_stages"
        sentences = stage_sentences(answers, stages, values)
    elif rows:
        status = "partial"
        sentences = partial_sentences(answers, rows)
    else:
        status = "missing"
        sentences = [
            *([GRAPH_REASON] if graph else []), *missing_sentences(answers)
        ]
    joined = joined_sentences(problem, answers, rows)
    sentences += joined
    notes = [*derived_sentences(answers, rows), *limit_sentences(rows),
             *limit_sentences(rows, UNREAD), *caution_sentences(rows),
             *joined,
             *output_choice(problem, answers, rows),
             *([SOLVE_STEP] if solvable else []),
             *(step for step in (LANGUAGE_STEP, IMITATION_STEP,
                                 PICTURE_STEP)
               if step in sentences)
             ] if status == "ready" else []

    # 式で組み立てると決めた後は, テンプレートに足りないものは伝えない
    guides = next_sentences(problem, status, answers, rows, needs, stages)
    if role == COMPOSE and worded_draft(problem) is not None:
        # テンプレートが合っても使わないので, 合うとは言わない (画面は, 合うときには案
        # 内を出さない)
        status, needs, notes = "partial", [], []
        sentences = ["続きを書く形の言語モデル (GPT や Llama の形) の調整とし"
                     "て、書いた式から学習のコードを組み立てます。"]
        guides = language_guides(problem, answers)
    elif role == COMPOSE and moving_draft(problem) is not None:
        status, needs, notes = "partial", [], []
        sentences = [f"{MOTION_DRAFTS[moving_draft(problem)][1]}として、書いた"
                     "式から学習のコードを組み立てます。"]
        guides = motion_guides(problem, answers)
    elif role == COMPOSE:
        needs = []
        sentences = ["テンプレートを使わずに、書いた式から学習のコードを組み立てます"
                     "。"]
        guides = [*(solid_sentences(problem) if makes_solid(answers) else []),
                  *(value_sentences(problem) if values_points(answers)
                    else []),
                  "残りの問いに答えると、学習のコードを書き出せます。"]
    elif status != "ready" and makes_solid(answers) and SHORT not in answers:
        # 深度の足りない撮影を入れたときは, 撮影の入れ直しだけを勧める
        guides = [SOLID_STEP, *guides]
    elif status != "ready" and values_points(answers):
        guides = [VALUES_STEP, *guides]
    support = {
        "status": status,
        "templates": [] if stages else template_items(answers, rows),
        "values": values, "needs": needs,
        "stages": stage_items(answers, stages),
        "text": "".join(sentences), "next": guides, "notes": notes
    }

    return support
