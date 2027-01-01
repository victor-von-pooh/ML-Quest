"""
1 件に入力データを 2 つ以上持つデータセット (画像と表の列, 画像と文など) の課題で,
学習のスクリプトを入力データの組に合わせる部分

入力データが 1 つのデータセットの学習のスクリプトは, ここを通らず 1 文字も変わらない
"""
import re
from typing import Any, Optional

from ml_quest.compose_role import is_composed
from ml_quest.demonstrations import drafted_recipe
from ml_quest.form import (
    COLUMN_MATERIALS, CONTENT_MATERIALS, joined_values, uncovered
)
from ml_quest.parts import require_single
from ml_quest.problem import (
    active_value, answer_version, content_kind_of, count_values,
    form_answers, get_value, reading_rows
)
from ml_quest.questions import BASED_METHODS, PART

# モデルの入力と入力データの対応 (入力データが 1 つの INPUT_ROWS と feed の代わり)
FEED = '''

# モデルの入力と, 使う入力データの対応 (入力の名前, 入力データの順番, 入力データの中の行. 行は
# 学習済みのモデルの tokenizer で番号にした文だけで, 他は None. main がデータセット
# から決める)
INPUT_PLACES: list[tuple[str, int, Optional[int]]] = []


def feed(model: nn.Module, x: Any) -> torch.Tensor:
    """
    データセットの入力データの組を, モデルの入力に名前で渡す関数

    Parameters
    ----------
    model: nn.Module
        モデル
    x: Any
        入力データごとの配列の並び (dataset.yaml の materials の順. 件数が先頭)

    Returns
    ----------
    output: torch.Tensor
        モデルの出力
    """
    output = model(**{
        name: x[place] if row is None else x[place][:, row]
        for name, place, row in INPUT_PLACES
    })

    return output


def split_materials(x: Any, size: int) -> list:
    """
    入力データの組を, 同じ行のまま size 件ずつに分ける関数

    Parameters
    ----------
    x: Any
        入力データごとの配列の並び
    size: int
        1 度に渡す件数

    Returns
    ----------
    parts: list
        入力データの組の並び
    """
    parts = list(zip(*(value.split(size) for value in x)))

    return parts


def material_shapes(names: list[str], x: Any) -> str:
    """
    入力データごとの 1 件の形を, train.log に書く文にする関数

    Parameters
    ----------
    names: list[str]
        入力データの名前 (dataset.yaml の materials の順)
    x: Any
        入力データごとの配列の並び

    Returns
    ----------
    text: str
        名前と 1 件の形の並び (x (3, 8, 8), columns (4,) の形)
    """
    text = ", ".join(f"{name} {tuple(value.shape[1:])}"
                     for name, value in zip(names, x))

    return text
'''

# main の, モデルの入力と入力データの対応を決める行
PLACES = '''    # モデルの入力と入力データの対応 (定義の入力の名前は, model_inputs の名前と同じに
    # する)
    names = [item["name"] for item in dataset.info.get("materials") or []]
    if not names:
        print(f"{path} は 1 件に入力データが 1 つだけのデータセットです. README の"
              "「次にすること」の 1 で, 入力データを足したレシピで書き出し直して"
              "ください")
        sys.exit(1)
    INPUT_PLACES[:] = [
        (item["name"], names.index(item["material"]), item.get("row"))
        for item in model_inputs(path)["inputs"]
    ]
    given = set(load_spec(spec)["inputs"])
    if given != {name for name, _, _ in INPUT_PLACES}:
        print(f"{spec} の入力の名前 {sorted(given)} が, データセットの入力データの"
              f"名前 {sorted(name for name, _, _ in INPUT_PLACES)} と合いま"
              "せん. README の「次にすること」の 2 で, 名前をそろえてください")
        sys.exit(1)
'''

# 入力データが 1 つのスクリプトの部品と, 入力データの組を扱う部品 (書き換える前の部品が
# スクリプトに無ければ, その部品は使われていないので何もしない)
SEVERAL = [
    ("        x, y = batch\n", "        *x, y = batch\n"),
    ("TensorDataset(x_train, (y_train - center) / scale), cfg.data",
     "TensorDataset(*x_train, (y_train - center) / scale),\n        cfg.data"),
    ("TensorDataset(x_train, ", "TensorDataset(*x_train, "),
    ("TensorDataset(x_valid, ", "TensorDataset(*x_valid, "),
    ("min(len(x_valid), UNCERTAINTY_ROWS)",
     "min(len(x_valid[0]), UNCERTAINTY_ROWS)"),
    ("""feed(model, x_valid[:rows]).squeeze(-1)
                            * scale""", """feed(
            model, [value[:rows] for value in x_valid]
        ).squeeze(-1) * scale"""),
    ("feed(model.eval(), x_train[:2])",
     "feed(model.eval(), [value[:2] for value in x_train])"),
    # 学習する所を, 計算に使う所だけにするための件
    ("feed(model, x_train[:2])",
     "feed(model, [value[:2] for value in x_train])"),
    ("model(dataset.tensors(split)[0][keep])", """feed(
                model, [value[keep] for value in dataset.tensors(split)[0]]
            )"""),
    ("sum(len(x) for x in splits.values())",
     "sum(len(x[0]) for x in splits.values())"),
    ("for chunk in x.split(batch_size):",
     "for chunk in split_materials(x, batch_size):"),
    ("parts = [feed(head, chunk.to(device)).cpu() for chunk in chunks]",
     """parts = [
            feed(head, [value.to(device) for value in chunk]).cpu()
            for chunk in chunks
        ]"""),
    ("feed(head, chunk.to(device))",
     "feed(head, [value.to(device) for value in chunk])"),
    ("== chunk.shape[:1]", "== chunk[0].shape[:1]"),
    ("x.split(batch_size) if x.shape[0] else (x,)",
     "split_materials(x, batch_size) if x[0].shape[0] else (x,)"),
    # 頭だけ学習したモデルに渡すデータ (入力データの配列の後ろに正解)
    ("(x_train, y_train), (x_valid, y_valid))",
     "(*x_train, y_train), (*x_valid, y_valid))"),
    ('{"train": train[0], "valid": valid[0]}',
     '{"train": train[:-1], "valid": valid[:-1]}'),
    # 0.5 の分位点を返すモデル (入力データは名前で渡るので, 名前のまま中へ)
    ("def forward(self, *inputs: torch.Tensor)",
     "def forward(self, **inputs: torch.Tensor)"),
    ("""        *inputs: torch.Tensor
            モデルの入力 (feed が分けたもの. 多くは特徴量 1 つ)
""", """        **inputs: torch.Tensor
            名前を付けたモデルの入力 (feed が入力データの組から作ったもの)
"""),
    ("self.model(*inputs)", "self.model(**inputs)"),
    # 学習済みのモデルの手順と定義の入力は, 並びの順でなく名前で組にする
    ("""    for index, item in enumerate(model_inputs(path)["inputs"]):
""", """    names = [str(name) for name in load_spec(spec).get("inputs") or {}]
    for item in model_inputs(path)["inputs"]:
        index = (names.index(item["name"]) if item["name"] in names
                 else len(names))
"""),
    # 足した入力データの手順も, transformers のバージョンを比べる
    ("""    for step in (dataset.recipe or {}).get("item_steps") or []:
""", """    recipe = dataset.recipe or {}
    parts = [recipe, *(recipe.get("materials") or [])]
    for step in [step for part in parts
                 for step in part.get("item_steps") or []]:
"""),
    # 行のそろえは表だけを作り直す (元のデータの何行目かを知るのに, 画像や
    # 文の中身は要らない)
    ("""                       {**dataset.recipe, "steps": steps})
""", """                       {**dataset.recipe, "steps": steps},
                       read_items=False)
"""),
]

# 学習の前に train.log に書く, 使う表の列と入力データごとの 1 件の形 (入力データが 1 つの
# INPUTS_LOG の代わり. names は PLACES が決めた入力データの名前)
MATERIALS_LOG = ('学習に使う表の列: "\n        f"{dataset.features}. '
                 '入力データごとの 1 件の形: "\n        '
                 'f"{material_shapes(names, x_train)}')

# 書き換えの後に残っていてはいけない, 配列が 1 つのつもりの書き方
SINGLE = ("INPUT_ROWS", " x, y = batch", "(x_train,", "(x_valid,",
          "x_train.shape", "x_train[:", "x_valid[:", "len(x_valid)",
          "x.split(", "x.shape", "chunk.shape", "len(x) for",
          "tensors(split)[0][", "train[0], ", "(*inputs)",
          "enumerate(model_inputs(",
          '(dataset.recipe or {}).get("item_steps")',
          '{**dataset.recipe, "steps": steps})')

# 値やクラスを当てる課題でないのに入力データを足したレシピのときの, 書き出せない
# 理由 (部品を組んで作る学習のスクリプトは, 入力データが 1 つのデータセットだけ)
REFUSED = (
    "1 件に入力データを 2 つ以上使う学習のコードは、値かクラスを当てる問題だけで"
    "書き出せます。データの分析で、足した入力データを外したレシピにしてください。"
)

# README に書く, 足した入力データの種類ごとの説明 (列の名前を後ろに付ける)
MATERIAL_TEXTS = {"table": "表の列", "text": "文の列",
                  "image": "画像の場所の列"}

# README に書く, モデルの入力の中身 (先頭の入力データは入れたデータの種類. None は
# 表)
INPUT_TEXTS = {None: "表の列", "table": "表の列", "image": "画像", "text": "文",
               "audio": "音声", "pointcloud": "点群", "array": "数値の配列"}

# 前に書き出した学習のコードが, 今の問題の設定に合わなくなった理由
OUTDATED_ANSWERS = "answers"
OUTDATED_MATERIALS = "materials"


def added_materials(problem: dict) -> list[Any]:
    """
    レシピの, 1 件に足した入力データを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    found: list[Any]
        反映したレシピの materials (無ければ空. 反映する前の, 実演をまねる
        課題では, 下書きのもの)
    """
    recipe = get_value(problem, "data.recipe") or drafted_recipe(problem)
    found = recipe.get("materials") if isinstance(recipe, dict) else None
    found = list(found) if isinstance(found, list) else []

    return found


def outdated_code(written: dict, problem: dict) -> Optional[str]:
    """
    前に書き出した学習のコードが, 今の問題の設定に合わなくなった理由を返す関数

    コードは答えと, 入力データを足したかどうかで変わる. 足した入力データの列や名前を変えて
    も, 同じコードで学習できる. 答えのバージョン (answer_version) はデータの分
    析で決めるレシピを含まないので, 入力データは別に比べる

    Parameters
    ----------
    written: dict
        書き出したときの問題の設定 (学習のプロジェクトの problem.yaml)
    problem: dict
        今の問題の設定 (段に分けた問題では, 書き出した段だけのもの)

    Returns
    ----------
    reason: Optional[str]
        答えが変わっていれば OUTDATED_ANSWERS, 答えは同じで入力データの有る無しが違
        えば OUTDATED_MATERIALS, 書き出し直さなくてよければ None. 式で組み立てる
        問題は, 使う入力データが式の答えで決まるので, 答えだけを比べる

    Raises
    ----------
    ValueError
        段が 2 つ以上の問題をそのまま渡した場合
    """
    # レシピは段ごとなので, 段が 1 つのものだけを比べる
    for item in (written, problem):
        require_single(item, "書き出した学習のコードとの比較")
    if answer_version(written) != answer_version(problem):
        return OUTDATED_ANSWERS
    if is_composed(problem):
        return None
    before, now = bool(added_materials(written)), bool(
        added_materials(problem)
    )
    reason = OUTDATED_MATERIALS if before != now else None

    return reason


def waiting_materials(problem: dict, role: Any) -> list[str]:
    """
    一緒に使うと答えた入力データのうち, まだレシピに足していないものを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    role: Any
        役割の値

    Returns
    ----------
    waiting: list[str]
        入力データの答えの値の並び (データを入れる前は, 一緒に使う入力データの全て. 入力データを
        一緒に使わない課題か, 全て足したレシピなら空)
    """
    # 使わない答えが最も少ないテンプレートのうち, 足す入力データが最も少ないもの
    answers = form_answers(problem)
    rows = reading_rows(problem, role)
    costs = [count_values(uncovered(row, answers)) for row in rows]
    joined = [joined_values(row, answers) for row, cost in zip(rows, costs)
              if cost == min(costs)]
    waiting = min(joined, key=len, default=[])
    content = content_kind_of(problem)
    if content is None and get_value(problem, "data.loader") is None:
        return waiting

    # 読み込んだデータと, レシピに足した入力データは済み
    taken = {*CONTENT_MATERIALS.get(content, COLUMN_MATERIALS)}
    for item in added_materials(problem):
        kind = item.get("kind") if isinstance(item, dict) else None
        taken |= {*COLUMN_MATERIALS} if kind == "table" else {kind}
    waiting = [value for value in waiting if value not in taken]

    return waiting


def image_columns(problem: dict) -> list[str]:
    """
    足した入力データのうち, 画像のファイルの場所を書いた列を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    columns: list[str]
        列の名前 (画像を足していなければ空)
    """
    columns = [item["column"] for item in added_materials(problem)
               if item.get("kind") == "image"
               and isinstance(item.get("column"), str)]

    return columns


def material_lines(problem: dict) -> list[str]:
    """
    README のデータの分析に足す, 1 件に足した入力データの行を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    lines: list[str]
        行 (入力データを足していなければ空)
    """
    parts = []
    for item in added_materials(problem):
        columns = item.get("columns") or [item.get("column")]
        names = ", ".join(f"`{name}`" for name in columns)
        kind = MATERIAL_TEXTS.get(item.get("kind"), "列")
        parts.append(f"`{item.get('name')}` ({kind} {names})")
    lines = [
        "    - 1 件に足す入力データ (レシピの `materials`): " + ", ".join(parts)
        + ". ここに書いた列も学習に使う"
    ] if parts else []

    return lines


def size_text(size: int) -> str:
    """
    ファイルの大きさを, 読みやすい単位の文にする関数

    Parameters
    ----------
    size: int
        大きさ (バイト)

    Returns
    ----------
    text: str
        1,000 バイトごとの単位 (B, KB, MB, GB) の文
    """
    value, unit = float(size), "B"
    for larger in ("KB", "MB", "GB"):
        if value < 1000:
            break
        value, unit = value / 1000, larger
    text = f"{value:,.0f} {unit}" if unit == "B" else f"{value:,.1f} {unit}"

    return text


def image_lines(images: Optional[dict]) -> list[str]:
    """
    README のデータの分析に足す, 画像のファイルのコピーの行を作る関数

    Parameters
    ----------
    images: Optional[dict]
        data.image_files の結果 (コピーする画像が無い課題は None)

    Returns
    ----------
    lines: list[str]
        行 (無ければ空)
    """
    if images is None:
        return []
    columns = ", ".join(f"`{name}`" for name in images["columns"])
    lines = []
    if images["files"]:
        lines.append(
            f"    - 列 {columns} に場所を書いた画像も, 表と同じ位置関係で "
            f"`data` にコピーした ({len(images['files']):,} 件, 合計 "
            f"{size_text(images['size'])})"
        )
    if images["missing"]:
        lines.append(
            f"    - 列 {columns} に場所を書いた画像のうち "
            f"{len(images['missing']):,} 件は, 表のファイルのあるフォルダの"
            "中に見つからず, コピーしていない "
            f"(`{images['missing'][0]}` など). このままだとデータセットを書き"
            "出せない. 列には, 表のファイルのあるフォルダから見た場所を書く"
        )

    return lines


def input_lines(problem: dict) -> list[str]:
    """
    README のモデルの作成・選定に足す, 入力の名前の行を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    lines: list[str]
        行 (入力データを足していなければ空)
    """
    added = added_materials(problem)
    if not added:
        return []

    # 入力の名前と中身
    kinds = [("x", content_kind_of(problem)),
             *((item.get("name"), item.get("kind")) for item in added)]
    names = ", ".join(f"`{name}` ({INPUT_TEXTS.get(kind, kind)})"
                      for name, kind in kinds)
    lines = [
        f"    - 入力は入力データごとに 1 つで, 名前は {names}. train.py は名前で"
        "渡すので, 定義に書く順は問わない",
        "    - 学習済みのモデルの前処理か tokenizer をかけた入力データは, 入力の名前が"
        "変わる. `model_inputs` の `inputs` の `name` を見て, 定義の入力に"
        "同じ名前を付ける. tokenizer の文は `input_ids` と `attention_mask` "
        "の 2 つになる. 名前が重なるときは, `x_input_ids` のように入力データの"
        "名前が前に付く"
    ]

    # 文の埋め込みの大きさ (先頭の入力データが文なら, 入力の形の案内にある)
    if any(item.get("kind") == "text" for item in added):
        lines.append(
            "    - 足した文は語の番号で入る. 埋め込み (`nn.Embedding`) の数 "
            "`num_embeddings` は, `model_inputs` の `inputs` の `vocabulary` "
            "にする"
        )
    if active_value(problem, f"{PART}.method") in BASED_METHODS:
        lines.append(
            "    - 同梱の例は入力が 1 つなので, 開いた後に残りの入力データの入力を"
            "足し, 出力の手前で 1 つにつなぐ"
        )

    return lines


def single_forms(script: str) -> list[str]:
    """
    学習のスクリプトに残っている, 配列が 1 つのつもりの書き方を返す関数

    Parameters
    ----------
    script: str
        学習のスクリプト

    Returns
    ----------
    found: list[str]
        残っている書き方 (SINGLE の中のもの. index.split の中の x.split の
        ように, 別の名前の後ろに当たるものは除く)
    """
    found = [
        text for text in SINGLE
        if re.search((r"\b" if text[0].isalpha() else "") + re.escape(text),
                     script)
    ]

    return found


def several_materials(script: str, feed: str) -> str:
    """
    入力データが 1 つの学習のスクリプトを, 入力データの組を受け取るスクリプトにする関数

    Parameters
    ----------
    script: str
        入力データが 1 つの学習のスクリプト
    feed: str
        スクリプトに入っている, 配列をモデルの入力に分ける部品 (FEED)

    Returns
    ----------
    script: str
        入力データの組を受け取るスクリプト

    Raises
    ----------
    ValueError
        配列が 1 つのつもりの書き方が残る場合 (書き換えの表に無い部品が
        増えたときに, 学習の途中で止まるスクリプトを書き出さないため)
    """
    script = script.replace(feed, FEED)
    start = script.index("    # 1 件の配列の行をモデルの入力に分けるか")
    end = script.index('    if "valid" not in dataset.frames:', start)
    script = script[:start] + PLACES + script[end:]
    for single, several in SEVERAL:
        script = script.replace(single, several)
    if "load_spec" not in script[:script.index("PROJECT_DIR")]:
        script = script.replace(
            "from ml_modelcontrol import build_model, validate",
            "from ml_modelcontrol import build_model, load_spec, validate"
        )
    if single_forms(script):
        raise ValueError(
            "1 件に入力データを 2 つ以上使う学習のコードを、この問題の設定ではまだ"
            "書き出せません。データの分析で、足した入力データを外したレシピにして"
            "ください。"
        )

    return script
