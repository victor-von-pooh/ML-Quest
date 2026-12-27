"""
1 件に材料を 2 つ以上持つデータセット (画像と表の列, 画像と文など) の課題で,
学習のスクリプトを材料の組に合わせる部分

材料が 1 つのデータセットの学習のスクリプトは, ここを通らず 1 文字も変わらない
"""
import re
from typing import Any

from ml_quest.problem import get_value

# モデルの入力と材料の対応 (材料が 1 つの INPUT_ROWS と feed の代わり)
FEED = '''

# モデルの入力と, 使う材料の対応 (入力の名前, 材料の順番, 材料の中の行. 行は
# 既製のモデルの tokenizer で番号にした文だけで, 他は None. main がデータセット
# から決める)
INPUT_PLACES: list[tuple[str, int, Optional[int]]] = []


def feed(model: nn.Module, x: Any) -> torch.Tensor:
    """
    データセットの材料の組を, モデルの入力に名前で渡す関数

    Parameters
    ----------
    model: nn.Module
        モデル
    x: Any
        材料ごとの配列の並び (dataset.yaml の materials の順. 件数が先頭)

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
    材料の組を, 同じ行のまま size 件ずつに分ける関数

    Parameters
    ----------
    x: Any
        材料ごとの配列の並び
    size: int
        1 度に渡す件数

    Returns
    ----------
    parts: list
        材料の組の並び
    """
    parts = list(zip(*(value.split(size) for value in x)))

    return parts
'''

# main の, モデルの入力と材料の対応を決める行
PLACES = '''    # モデルの入力と材料の対応 (定義の入力の名前は, model_inputs の名前と同じに
    # する)
    names = [item["name"] for item in dataset.info.get("materials") or []]
    if not names:
        print(f"{path} は 1 件に材料が 1 つだけのデータセットです. README の"
              "「次にすること」の 1 で, 材料を足したレシピで書き出し直して"
              "ください")
        sys.exit(1)
    INPUT_PLACES[:] = [
        (item["name"], names.index(item["material"]), item.get("row"))
        for item in model_inputs(path)["inputs"]
    ]
    given = set(load_spec(spec)["inputs"])
    if given != {name for name, _, _ in INPUT_PLACES}:
        print(f"{spec} の入力の名前 {sorted(given)} が, データセットの材料の"
              f"名前 {sorted(name for name, _, _ in INPUT_PLACES)} と合いま"
              "せん. README の「次にすること」の 2 で, 名前をそろえてください")
        sys.exit(1)
'''

# 材料が 1 つのスクリプトの部品と, 材料の組を扱う部品 (書き換える前の部品が
# スクリプトに無ければ, その部品は使われていないので何もしない)
SEVERAL = [
    ("        x, y = batch\n", "        *x, y = batch\n"),
    ("TensorDataset(x_train, (y_train - center) / scale), cfg.data",
     "TensorDataset(*x_train, (y_train - center) / scale),\n        cfg.data"),
    ("TensorDataset(x_train, ", "TensorDataset(*x_train, "),
    ("TensorDataset(x_valid, ", "TensorDataset(*x_valid, "),
    ('f"{tuple(x_train.shape[1:])}',
     'f"{[tuple(value.shape[1:]) for value in x_train]}'),
    ("min(len(x_valid), UNCERTAINTY_ROWS)",
     "min(len(x_valid[0]), UNCERTAINTY_ROWS)"),
    ("""feed(model, x_valid[:rows]).squeeze(-1)
                            * scale""", """feed(
            model, [value[:rows] for value in x_valid]
        ).squeeze(-1) * scale"""),
    ("feed(model.eval(), x_train[:2])",
     "feed(model.eval(), [value[:2] for value in x_train])"),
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
    # 頭だけ学習したモデルに渡すデータ (材料の配列の後ろに正解)
    ("(x_train, y_train), (x_valid, y_valid))",
     "(*x_train, y_train), (*x_valid, y_valid))"),
    ('{"train": train[0], "valid": valid[0]}',
     '{"train": train[:-1], "valid": valid[:-1]}'),
    # 0.5 の分位点を返すモデル (材料は名前で渡るので, 名前のまま中へ)
    ("def forward(self, *inputs: torch.Tensor)",
     "def forward(self, **inputs: torch.Tensor)"),
    ("""        *inputs: torch.Tensor
            モデルの入力 (feed が分けたもの. 多くは特徴量 1 つ)
""", """        **inputs: torch.Tensor
            名前を付けたモデルの入力 (feed が材料の組から作ったもの)
"""),
    ("self.model(*inputs)", "self.model(**inputs)"),
    # 既製のモデルの手順と定義の入力は, 並びの順でなく名前で組にする
    ("""    for index, item in enumerate(model_inputs(path)["inputs"]):
""", """    names = [str(name) for name in load_spec(spec).get("inputs") or {}]
    for item in model_inputs(path)["inputs"]:
        index = (names.index(item["name"]) if item["name"] in names
                 else len(names))
"""),
    # 足した材料の手順も, transformers のバージョンを比べる
    ("""    for step in (dataset.recipe or {}).get("item_steps") or []:
""", """    recipe = dataset.recipe or {}
    parts = [recipe, *(recipe.get("materials") or [])]
    for step in [step for part in parts
                 for step in part.get("item_steps") or []]:
"""),
]

# 書き換えの後に残っていてはいけない, 配列が 1 つのつもりの書き方
SINGLE = ("INPUT_ROWS", " x, y = batch", "(x_train,", "(x_valid,",
          "x_train.shape", "x_train[:", "x_valid[:", "len(x_valid)",
          "x.split(", "x.shape", "chunk.shape", "len(x) for",
          "tensors(split)[0][", "train[0], ", "(*inputs)",
          "enumerate(model_inputs(",
          '(dataset.recipe or {}).get("item_steps")')

# 値やクラスを当てる課題でないのに材料を足したレシピのときの, 書き出せない
# 理由 (部品を組んで作る学習のスクリプトは, 材料が 1 つのデータセットだけ)
REFUSED = (
    "1 件に材料を 2 つ以上使う学習のコードは、値かクラスを当てる問題だけで"
    "書き出せます。データの分析で、足した材料を外したレシピにしてください。"
)

# README に書く, 足した材料の種類ごとの説明 (列の名前を後ろに付ける)
MATERIAL_TEXTS = {"table": "表の列", "text": "文の列",
                  "image": "画像の場所の列"}


def added_materials(problem: dict) -> list[Any]:
    """
    反映したレシピの, 1 件に足した材料を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    found: list[Any]
        レシピの materials (無ければ空)
    """
    recipe = get_value(problem, "data.recipe")
    found = recipe.get("materials") if isinstance(recipe, dict) else None
    found = list(found) if isinstance(found, list) else []

    return found


def material_lines(problem: dict) -> list[str]:
    """
    README のデータの分析に足す, 1 件に足した材料の行を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    lines: list[str]
        行 (材料を足していなければ空)
    """
    parts = []
    for item in added_materials(problem):
        columns = item.get("columns") or [item.get("column")]
        names = ", ".join(f"`{name}`" for name in columns)
        kind = MATERIAL_TEXTS.get(item.get("kind"), "列")
        parts.append(f"`{item.get('name')}` ({kind} {names})")
    lines = [
        "    - 1 件に足す材料 (レシピの `materials`): " + ", ".join(parts)
        + ". ここに書いた列も学習に使う"
    ] if parts else []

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
        行 (材料を足していなければ空)
    """
    names = [f"`{item.get('name')}`" for item in added_materials(problem)]
    lines = [
        "    - 入力は材料ごとに 1 つで, 名前は `x` (読み込んだデータの中身), "
        + ", ".join(names) + ". train.py は名前で渡すので, 定義に書く順は問わ"
        "ない. 既製のモデルの前処理をかけた材料は, `model_inputs` の "
        "`inputs` の `name` に合わせる (tokenizer の文は `input_ids` と "
        "`attention_mask` の 2 つ)"
    ] if names else []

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
    材料が 1 つの学習のスクリプトを, 材料の組を受け取るスクリプトにする関数

    Parameters
    ----------
    script: str
        材料が 1 つの学習のスクリプト
    feed: str
        スクリプトに入っている, 配列をモデルの入力に分ける部品 (FEED)

    Returns
    ----------
    script: str
        材料の組を受け取るスクリプト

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
    left = single_forms(script)
    if left:
        raise ValueError(
            "1 件に材料を 2 つ以上使う学習のコードを、この問題の設定ではまだ"
            f"書き出せません (材料が 1 つの書き方が残る所: {left})。"
        )

    return script
