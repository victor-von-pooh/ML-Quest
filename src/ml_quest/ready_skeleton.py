import json
import re
from string import Template
from typing import Callable, Optional

from ml_quest.handoff import describe
from ml_quest.problem import active_value
from ml_quest.questions import OUTPUTS, PART, TARGET_KINDS

# 推論パッケージ作りの設定とスクリプトの場所 (プロジェクトのディレクトリから)
READY_CONFIG = "configs/default/bundle.yaml"
READY_SCRIPT = "bundle.py"

# 推論パッケージを作るディレクトリの既定 (プロジェクトのディレクトリから)
READY_BUNDLE = "outputs/inference"

# 推論パッケージ作りの設定を読む関数 (既製の埋め込みの群分けの骨組みも同じ文を
# 書き出す)
READY_SETTINGS = '''
def read_config(path: Path) -> dict:
    """
    推論パッケージの作成の設定を読む関数

    Parameters
    ----------
    path: Path
        設定のファイル (configs/default/bundle.yaml)

    Returns
    ----------
    config: dict
        設定 (読めなければ理由を示して止まる)
    """
    # YAML の辞書だけ
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        print(f"{path} を読めません ({error})")
        sys.exit(1)
    if not isinstance(config, dict):
        print(f"{path} は辞書の形にしてください")
        sys.exit(1)

    return config


def ready_values(config: dict) -> dict:
    """
    config の ready から, 推論パッケージの作成に渡す値を取り出す関数

    Parameters
    ----------
    config: dict
        推論パッケージの作成の設定

    Returns
    ----------
    ready: dict
        library, model, weights (空でない文字) と sha256 (文字か None).
        足りなければ直す所を示して止まる
    """
    # 名前は空でない文字, hash は空なら比べない
    raw = config.get("ready")
    raw = raw if isinstance(raw, dict) else {}
    missing = [key for key in READY_KEYS
               if not isinstance(raw.get(key), str) or not raw[key].strip()]
    if missing:
        print(f"config の ready の {', '.join(missing)} を書いてください "
              "(問題の既製のモデルの答え)")
        sys.exit(1)
    ready = {key: raw[key].strip() for key in READY_KEYS}
    sha256 = raw.get("sha256")
    if sha256 is not None and not isinstance(sha256, str):
        print("config の ready.sha256 は 16 進の文字か null にしてください")
        sys.exit(1)
    ready["sha256"] = (sha256.strip().lower() or None) if sha256 else None

    return ready


def bundle_settings(config: dict) -> tuple[Path, Optional[str], bool]:
    """
    config の bundle から, 推論パッケージを作る場所, 名前, 置き換えるかを読む関数

    Parameters
    ----------
    config: dict
        推論パッケージの作成の設定

    Returns
    ----------
    settings: tuple[Path, Optional[str], bool]
        推論パッケージのディレクトリ (プロジェクトのディレクトリから), 名前 (None
        はディレクトリの名前), 前に作った推論パッケージを置き換えるか
    """
    # 場所の既定は outputs/inference
    raw = config.get("bundle")
    raw = raw if isinstance(raw, dict) else {}
    place = raw.get("path") or "outputs/inference"
    name = raw.get("name") if isinstance(raw.get("name"), str) else None
    settings = (PROJECT_DIR / str(place), name or None,
                raw.get("overwrite") is True)

    return settings
'''

# 推論パッケージを作るスクリプト. 学習はせず, config の ready の値を ML-Inference の
# make_ready_bundle に渡す. 答えの文字は JSON の文字列で埋め込み
READY_SCRIPT_TEXT = '''"""
問題の設定 (problem.yaml) から ML-Quest が書き出した, 既製のモデルの
推論パッケージを作るスクリプト

学習はしない. config の ready の値 (出どころ, モデルの名前, 重みの名前と
hash) を ML-Inference の make_ready_bundle に渡し, 推論パッケージを作る
"""
import importlib
from pathlib import Path
import sys
from typing import Any, Callable, Optional

import yaml

# このプロジェクトのディレクトリと, 推論パッケージの作成の設定の場所
PROJECT_DIR = Path(__file__).resolve().parent
CONFIG = PROJECT_DIR / $config

# 問題の名前と, 何を出すか
PROBLEM_NAME = $name
PREDICT = $predict

# 推論パッケージの作成に渡す, 必要な名前 (config の ready. sha256 は任意)
READY_KEYS = ("library", "model", "weights")

# ML-Inference と, torchvision の重みを読む ML-ModelControl の入れ方
# (既製のモデルの推論パッケージは ML-Inference の推論パッケージのバージョン 6 から)
INSTALL = (
    "pip install \\"ml-inference @ git+https://github.com/victor-von-pooh/"
    "ML-Inference.git\\" \\"ml-modelcontrol[torchvision] @ git+https://"
    "github.com/victor-von-pooh/ML-ModelControl.git\\""
)

''' + READY_SETTINGS + '''

def load_maker() -> Callable:
    """
    ML-Inference の make_ready_bundle を読み込む関数

    Parameters
    ----------
    None

    Returns
    ----------
    maker: Callable
        make_ready_bundle (無ければ入れ方を示して止まる)
    """
    # 入っていないか, 既製のモデルの推論パッケージを作れない古い ML-Inference
    try:
        module = importlib.import_module("ml_inference")
    except ImportError as error:
        print(f"ML-Inference を読み込めません ({error}). 入れてから動かして"
              f"ください:\\n{INSTALL}")
        sys.exit(1)
    maker = getattr(module, "make_ready_bundle", None)
    if maker is None:
        print("この ML-Inference は既製のモデルの推論パッケージ (make_ready_bundle) を"
              f"作れません. 新しくしてください:\\n{INSTALL}")
        sys.exit(1)

    return maker


def report(info: dict, place: Path, pinned: Optional[str]) -> None:
    """
    作った推論パッケージの, 種類の数, 重みの hash, 注意を表示する関数

    Parameters
    ----------
    info: dict
        make_ready_bundle が返した inference.yaml の中身
    place: Path
        推論パッケージのディレクトリ
    pinned: Optional[str]
        config に決めておいた hash (無ければ None)

    Returns
    ----------
    None
    """
    # 種類の名前の数と重みの hash (決めていなければ書き込む案内)
    output = info.get("output") or {}
    classes = output.get("classes") or []
    records = (info.get("model") or {}).get("pretrained") or [{}]
    sha256 = records[0].get("sha256")
    ready = info.get("ready") or {}
    print(f"問題: {PROBLEM_NAME}. 推論パッケージを作りました: {place}")
    if PREDICT:
        print(f"出すもの: {PREDICT}")
    print(f"既製のモデル: {ready.get('library')} の {ready.get('model')} "
          f"(重み {ready.get('weights')}). 種類の数: {len(classes)}")
    if sha256:
        print(f"重みの hash (SHA-256): {sha256}")
    if sha256 and not pinned:
        print("この hash を config の ready.sha256 (と問題の重みの "
              "hash) に書くと, 次から違う重みでは作りません")
    for note in info.get("notes") or []:
        print(f"注意: {note}")


def main() -> None:
    """
    config の値で, 学習しない既製のモデルの推論パッケージを作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 設定と, 推論パッケージの作成に渡す値
    config = read_config(CONFIG)
    ready = ready_values(config)
    place, name, overwrite = bundle_settings(config)
    conclusion: Any = config.get("conclusion")
    if conclusion is not None and not isinstance(conclusion, dict):
        print("config の conclusion は辞書か null にしてください")
        sys.exit(1)

    # ML-Inference の推論パッケージづくり (重みは推論パッケージにコピーせず, 使うときに出どころ
    # から読む. 初回は取りに行く)
    maker = load_maker()
    try:
        info = maker(
            place, ready["model"], ready["weights"],
            library=ready["library"], sha256=ready["sha256"], name=name,
            conclusion=conclusion, overwrite=overwrite
        )
    except (FileExistsError, ValueError) as error:
        print(f"推論パッケージを作れません: {error}")
        sys.exit(1)

    # 作った推論パッケージの要約
    report(info, place, ready["sha256"])


if __name__ == "__main__":
    main()
'''

# 推論パッケージ作りの設定
READY_CONFIG_TEXT = Template('''# 既製のモデルの推論パッケージの作成の設定 (ML-Quest が問題から書き出した
# 雛形). bundle.py が読み, ML-Inference の make_ready_bundle に渡す.
# 学習はしない

# 推論パッケージの作成に渡す値 (問題の既製のモデルの答え)
ready:
  # 出どころ (ML-Inference の READY_LIBRARIES の名前)
  library: $library
  # 出どころでのモデルの名前
  model: $model
  # 重みの名前 (バージョン. 名前ごとに重みが決まる). DEFAULT は作るときの出どころの
  # 既定の重みを使い, 推論パッケージにはそのバージョンの名前を残す (既定が変わると別の重みに
  # なるので, 決まった重みを使うならバージョンまで書く)
  weights: $weights
  # 決めておいた重みの hash (SHA-256). 読んだ重みと違えば作らない. null は
  # 比べずに作り, 求めた hash を表示する
  sha256: $sha256

bundle:
  # 推論パッケージを作るディレクトリ (プロジェクトのディレクトリから)
  path: $path
  # 推論パッケージの名前 (null はディレクトリの名前)
  name: $name
  # 前に作った推論パッケージを置き換えるか
  overwrite: false

# 結論の決め方の既定値 (ML-Inference の結論. 例: {min_confidence: 0.6}.
# null は既定のまま)
conclusion: null
''')


def ready_reason(problem: dict) -> Optional[tuple[str, str]]:
    """
    既製のモデルの骨組みを書き出せない理由を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 作り方が既製のモデルをそのまま)

    Returns
    ----------
    reason: Optional[tuple[str, str]]
        直すために変える問いの識別子と, エラーメッセージ
        (予測でない, 正解の種類が表の列でない, 出力の形が
        クラスでない. 書き出せるなら None)
    """
    # 今の推論パッケージ作り (ML-Inference) は画像の分類だけ
    role = active_value(problem, f"{PART}.role")
    kind = active_value(problem, f"{PART}.target.kind")
    output = active_value(problem, f"{PART}.output")
    key = ""
    message = None
    if role != "predict":
        key = f"{PART}.method"
        message = ("既製のモデルをそのまま使う雛形は役割が予測する, "
                   "まとめるかランキングの場合だけです (作り方を学習するものに"
                   "するか, 役割を予測する, まとめるか並べるにして"
                   "ください)")
    elif kind not in (None, "column"):
        key = f"{PART}.target.kind"
        message = ("既製のモデルをそのまま使う雛形は正解の種類が"
                   f"{label_of(TARGET_KINDS, 'column')}の場合だけです (今は"
                   f"{label_of(TARGET_KINDS, kind)}. 今は画像の分類だけ). "
                   "正解の種類を表の列にしてください")
    elif output not in (None, "class"):
        key = f"{PART}.output"
        message = ("既製のモデルをそのまま使う雛形は出力の形が"
                   f"{label_of(OUTPUTS, 'class')}の場合だけです (今は"
                   f"{label_of(OUTPUTS, output)}. 今は画像の分類だけ). "
                   "出力の形を「クラス」にしてください")
    reason = None if message is None else (key, message)

    return reason


def label_of(choices: list[dict], value: Optional[str]) -> str:
    """
    選択肢の値を「」付きの短い呼び方にする関数

    Parameters
    ----------
    choices: list[dict]
        選択肢
    value: Optional[str]
        値

    Returns
    ----------
    text: str
        「呼び方」(選択肢に無ければ値のまま)
    """
    # 説明の括弧の前まで
    label = next((item["label"] for item in choices
                  if item["value"] == value), str(value))
    text = f"「{label.split(' (')[0]}」"

    return text


def ready_name(stages: dict, name: Optional[str]) -> str:
    """
    推論パッケージの名前を決める関数

    Parameters
    ----------
    stages: dict
        受け渡し (inference.ready に推論パッケージ作りに渡す値)
    name: Optional[str]
        指定した名前

    Returns
    ----------
    text: str
        文字と数字と _ と - だけの名前 (省略するとモデルと重みの名前から)
    """
    # 区切りや空白などのディレクトリに使いにくい文字の _ への置き換え
    ready = stages["inference"]["ready"]
    raw = name or f"{ready['model']}_{ready['weights']}"
    text = re.sub(r"[^\w-]+", "_", raw).strip("_") or "ready"

    return text


def ready_config(stages: dict, name: Optional[str]) -> str:
    """
    既製のモデルの推論パッケージ作りの設定を作る関数

    Parameters
    ----------
    stages: dict
        受け渡し (inference.ready に推論パッケージ作りに渡す値)
    name: Optional[str]
        推論パッケージの名前 (省略するとモデルと重みの名前から)

    Returns
    ----------
    text: str
        configs/default/bundle.yaml の中身
    """
    # 文字は JSON の文字列 (YAML としても読める), 無い値は null
    ready = stages["inference"]["ready"]
    text = READY_CONFIG_TEXT.substitute(
        **{key: yaml_value(ready[key])
           for key in ("library", "model", "weights", "sha256")},
        path=yaml_value(READY_BUNDLE),
        name=yaml_value(ready_name(stages, name)),
    )

    return text


def yaml_value(value: Optional[str]) -> str:
    """
    文字を YAML の値にする関数

    Parameters
    ----------
    value: Optional[str]
        文字 (無ければ None)

    Returns
    ----------
    text: str
        JSON の文字列 (None は null)
    """
    # 引用符で囲み, 数や真偽値に読まれないように
    text = "null" if value is None else json.dumps(value, ensure_ascii=False)

    return text


def ready_script(problem: dict, literal: Callable) -> str:
    """
    問題の設定から, 既製のモデルの推論パッケージを作るスクリプトを作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)
    literal: Callable
        値を Python の式にする関数 (skeleton.literal)

    Returns
    ----------
    script: str
        bundle.py の中身
    """
    # 頭の値 (問題の名前と何を出すか)
    script = Template(READY_SCRIPT_TEXT).substitute(
        config=literal(READY_CONFIG),
        name=literal(str(problem.get("name", ""))),
        predict=literal(str(active_value(problem, f"{PART}.what") or "")),
    )

    return script


def ready_readme(problem: dict, stages: dict, raw: Optional[str]) -> str:
    """
    既製のモデルのプロジェクトの README を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)
    stages: dict
        受け渡し
    raw: Optional[str]
        写した入れたデータの場所 (プロジェクトのディレクトリから. 入れて
        いなければ None)

    Returns
    ----------
    text: str
        Markdown の文書
    """
    # 筋道の要約
    ready = stages["inference"]["ready"]
    lines = [f"# {problem.get('name', '')}", "",
             "ML-Quest で問題 (`problem.yaml`) から書き出した, 既製の"
             "モデルをそのまま使う雛形 (学習しない. ML-Inference の"
             "推論パッケージを作る).", "", "## 課題から行動まで", ""]
    lines += [f"- {sentence}" for sentence in describe(problem)]

    # 1 から 2. 推論パッケージ作りと推論
    pinned = (f"決めておいた hash (`{ready['sha256'][:12]}…`) と読んだ重み"
              "が違えば作らない" if ready["sha256"] else
              "hash を決めていないので比べずに作り, 求めた hash を表示する. "
              "それを config の `ready.sha256` と問題の重みの hash に"
              "書くと, 次から同じ重みに固定できる")
    lines += [
        "", "## 次にすること", "",
        "データの分析, モデルの作成・選定, 学習・評価の段階は通らない. 推論パッケージを作る環境"
        "には ML-Inference と, torchvision の重みを読む ML-ModelControl の"
        "追加の依存 (`ml-modelcontrol[torchvision]`) を入れる.", "",
        "1. **推論パッケージの作成** (ML-Inference): `python bundle.py`. config "
        f"(`{READY_CONFIG}`) の `ready` の値 (出どころ `{ready['library']}`, "
        f"モデル `{ready['model']}`, 重み `{ready['weights']}`) を "
        "`make_ready_bundle` に渡し, `bundle.path` (`" + READY_BUNDLE
        + "`) に推論パッケージ (バージョン 6) を作る. 重みは推論パッケージにコピーせず, 使うときに"
        "出どころから読む (初回は取りに行き, PyTorch の保存場所 "
        "`torch.hub.get_dir()` の `checkpoints` に置く. ネットワークを使え"
        f"ない場所では, そこに重みのファイルを置く). {pinned}. 種類の名前"
        "の表と前処理は重みの説明から読む",
        "2. **推論** (ML-Inference): 作った推論パッケージを推論の段階で"
        "登録し, 画像のファイルかフォルダを渡すと, 種類の名前と確信の"
        "異常スコアが返る"
        + (f" (入れたデータはこのフォルダの `{raw}` にコピーした)" if raw
           else "")
        + ". 推論パッケージを作るときに重みのライセンスの注意が出たら, 使ってよいか"
        "を確かめる. 比べる正解が無いので, 当たり具合は確認方法 (9 の節) "
        "で別に確かめる",
        "", "問題の既製のモデルの答えを変えたら, 書き出し直すか "
        "config を手で直す.", "",
    ]
    text = "\n".join(lines)

    return text
