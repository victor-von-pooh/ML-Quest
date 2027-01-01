# 役割「式で組み立てる」で, 特徴を取り出す公開のモデル (画像, 音, 文) を使うときの,
# 書き出すコードと文の部分. 公開のモデルの利用条件を学習の前に確かめて結果に残
# し, 特徴を受け取るモデルの大きさは, 特徴を計算してみて決める. 音のモデルには,
# データセットの音のサンプリング周波数を伝える
from string import Template
from typing import Any

from ml_quest.compose_lines import Reading
from ml_quest.compose_public import kept_text, public_names

# LoRA で公開のモデルも学習するときの, 1 回に渡す件数と更新の回数の目安と, エポ
# ック数の下と上. 固定するなら特徴は 1 回計算するだけなので, ほかの課題と同じ
TUNED_BATCH = 16
TUNED_UPDATES = 1000
TUNED_EPOCHS = (3, 100)

# LoRA で学習するときに, config の学習の節に足す行
TUNED_LINES = '''\
  # 学習した重みだけを保存 (公開のモデルの重みは入れない)
  checkpoint:
    trainable_only: true
    final_trainable_only: true
'''

# config の networks の前に書く説明
PUBLIC_NOTE = (
    "# 公開のモデルは, pretrained に書いた名前の重みを読む. reads は読むもの\n"
    "# (image は画像, audio は音, text は文, latent は潜在表現), gives は出すもの"
    "\n"
    "# (summary は 1 件に 1 本の特徴, features は画像の位置か音の刻みごとの\n"
    "# 特徴), side は画像の高さと幅, layer は特徴を取り出す層の番号 (無ければ\n"
    "# 最後の層). resize が true なら, 違う大きさの画像も, モデルの中で side に合\n"
    "# わせてから読む\n"
)
FED_NOTE = (
    "# formula は, その式の値と同じ形にする所. 公開のモデルの特徴の数で決まるの"
    "で, 学習の\n# 始めに計算して決める. kind は軸の並び (series は 刻みか位置 "
    "x 特徴, wave は\n# 特徴 x 刻みか位置)\n"
)

# 公開のモデルの利用条件を調べる関数
TERMS_PART = Template('''

def read_terms(cfg: Any, names: list) -> list:
    """
    言語モデルでない公開のモデルの, 利用条件を調べる関数

    条件が書かれていないモデルと, 申請の要るモデルは, 作ったものを使えるかが
    分からないので, 学習を始める前に終える. ネットワークにつながらずに読めない
    ときは, その注意を残して続ける

    Parameters
    ----------
    cfg: Any
        config (networks)
    names: list
        公開のモデルの名前

    Returns
    ----------
    rows: list
        モデルごとの, 名前, モデル, バージョン, ライセンス, 注意 (定義を直し
        て, 公開の重みを読まなくしたモデルは除く)
    """
    rows = []
    for name in names:
        row = cfg.networks[name]
        unit, sample = {
            "image": ("hf.ImageFeatures", "facebook/dinov2-small"),
            "audio": ("hf.AudioFeatures", "ntu-spml/distilhubert"),
            "text": ("hf.TextFeatures", "sentence-transformers/"
                     "paraphrase-multilingual-MiniLM-L12-v2"),
            "latent": ("hf.LatentEncoder", "madebyollin/taesd")
        }["latent" if row.gives == "latent" else row.reads]
        info = pretrained_info(
            unit, ready_params(load_spec(PROJECT_DIR / row.spec))
        )
        if info is None:
            continue
        if info["unknown_reason"] in ("not_written", "gated"):
            stop(f"モデル {name}「{info['model']}」は使えません。", [
                info["message"],
                f"{sample} のような、利用条件の分かる別のモデルを、"
                f"問題の設定の「$title」の {name} の行に書いて、"
                "同じ場所に書き出し直してください。"
            ])
        rows.append({
            "名前": name, "モデル": info["model"],
            "バージョン": info["pinned_revision"] or info["revision"] or "",
            "ライセンス": info["license"] or "不明",
            "注意": info["message"] if info["alert"] else "商用で使えます。"
        })

    return rows


def save_terms(experiment: Any, rows: list) -> None:
    """
    使った公開のモデルの利用条件を, 記録と表に残す関数

    Parameters
    ----------
    experiment: Any
        実験
    rows: list
        モデルごとの利用条件 (read_terms)

    Returns
    ----------
    None
    """
    for row in rows:
        text = f"公開のモデル {row['名前']} ({row['モデル']}): {row['注意']}"
        experiment.logger.info(text)
        print(text)
    if rows:
        save_evaluation(
            experiment, "public_models", rows, "train",
            title="使った公開のモデル",
            description="公開のモデルの名前と、利用の条件。"
        )
''')

# main の中で, 学習の前に利用条件を残す行
TERMS_LINES = '''
    # 使う公開のモデルの利用条件
    save_terms(experiment, terms)
'''


# 書いた番号の層を使えないときに, 直す行を伝える関数. 書ける番号の範囲は, モデル
# を 1 回計算して決まるので, 式を 1 回計算したときのエラーの文から取り出す
LAYER_PART = Template('''

def stop_layers(cfg: Any, errors: list) -> None:
    """
    公開のモデルの, 書いた番号の層を使えないときに, 直す行を伝えて終える関数

    Parameters
    ----------
    cfg: Any
        config (networks)
    errors: list
        式を 1 回計算したときの, エラーの文

    Returns
    ----------
    None
    """
    mark = "LayerError "
    found = next((text for text in errors if mark in text), None)
    if found is None:
        return
    rows = {name: row.layer for name, row in cfg.networks.items()
            if "layer" in row}
    used = [name for name in rows if f"{name}(" in found] or list(rows)
    stop("公開のモデルの、書いた番号の層を使えません。", [
        found.split(mark, 1)[1], "問題の設定の「$title」の "
        + "、".join(f"{name} の行の「, 層 {rows[name]}」" for name in used)
        + "を直して、同じ場所に書き出し直してください。"
    ])
''')

# 公開のモデルの特徴から計算する値を, 学習の前に求める関数
FED_PART = Template('''

def fed_values(cfg: Any, formula: str, networks: dict$argument) -> Any:
    """
    公開のモデルの特徴から計算する値を, 始めの 2 件で求める関数

    Parameters
    ----------
    cfg: Any
        config (compose)
    formula: str
        値の式
    networks: dict
        先に組み立てたモデル$document

    Returns
    ----------
    values: Any
        始めの 2 件の値 (計算できなければ, 直す所を表示して終える)
    """
    try:
        values = sample_value(cfg.compose, formula, networks$given)
    except ValueError as error:$layers
        stop("公開のモデルの特徴を計算できません。", [str(error)])

    return values
''')


def fed_lines(fill: str, data: bool) -> str:
    """
    モデルの形をデータから埋める行を, 式の値からも決める行にする関数

    Parameters
    ----------
    fill: str
        データから形を埋める行 (compose_skeleton.FILL_LINES)
    data: bool
        データを使う課題か

    Returns
    ----------
    lines: str
        公開のモデルの特徴から計算した値は, 始めの 2 件で計算して形を決める行.
        2 件だけでは値の範囲は分からないので, 範囲は書かない
    """
    lines = fill
    for old, new in (
        ("            if \"data\" not in port:\n",
         "            fed = \"formula\" in port\n"
         "            if not fed and \"data\" not in port:\n"),
        ("            data = port.pop(\"data\")\n",
         "            data = port.pop(\"formula\" if fed else \"data\")\n"),
        ("            values = tensors[",
         "            values = fed_values(\n"
         "                cfg, data, networks, tensors\n"
         "            ) if fed else tensors["),
        ("port[\"shape\"] == [1] and (\n",
         "port[\"shape\"] == [1] and not fed and (\n")
    ) if data else (
        ("            if \"data\" not in port:\n",
         "            if \"formula\" not in port:\n"),
        ("            data = port.pop(\"data\")\n",
         "            data = port.pop(\"formula\")\n"),
        ("            values = tensors[\"train\"][data]\n",
         "            values = fed_values(cfg, data, networks)\n")
    ):
        lines = lines.replace(old, new)

    return lines


def fed_part(data: bool, picked: bool) -> str:
    """
    公開のモデルの特徴から計算する値を求める関数の, 書き出すコードを返す関数

    Parameters
    ----------
    data: bool
        データを使う課題か
    picked: bool
        層の番号を書いた公開のモデルがあるか

    Returns
    ----------
    part: str
        fed_values の定義
    """
    part = FED_PART.substitute(
        argument=", tensors: dict" if data else "",
        document="\n    tensors: dict\n        分割の名前から, 名前を付けたデー"
                 "タ" if data else "",
        given=", tensors" if data else "",
        layers="\n        stop_layers(cfg, [str(error)])" if picked else ""
    )

    return part


# 音のモデルに, データセットの音のサンプリング周波数を伝える関数. 画像を件とし, 音声
# を相手にした組では, 周波数をそろえる手順は入力データの側にある
OWN_STEPS = 'recipe.get("item_steps") or []\n'
PARTNER_STEPS = """[
        step for item in recipe.get("materials") or []
        if item.kind == "audio" for step in item.get("item_steps") or []
    ]
"""
SOUND_PART = '''

def sound_rate(cfg: Any) -> int:
    """
    データセットの音のサンプリング周波数を, データの分析の手順から読む関数

    Parameters
    ----------
    cfg: Any
        config (data.dataset)

    Returns
    ----------
    rate: int
        1 秒の標本の数 (分からなければ, 直す所を表示して終える)
    """
    recipe = OmegaConf.load(PROJECT_DIR / cfg.data.dataset / "recipe.yaml")
    steps = recipe.get("item_steps") or []
    rates = [step.rate for step in steps if step.op == "resample"]
    if not rates:
        stop("音のサンプリング周波数が分かりません。", [
            "公開の音のモデルは、学習したときと違う周波数の音を渡しても、止まら"
            "ずに違う特徴を返します。データの分析で「リサンプリング」を足し、モ"
            "デルが学習した周波数 (多くは 16,000 Hz) にそろえて、書き出し直して"
            "ください。"
        ])
    rate = int(rates[-1])

    return rate


def set_rate(spec: Path, rate: int) -> None:
    """
    音のモデルの定義の周波数を, データセットの音に合わせる関数

    Parameters
    ----------
    spec: Path
        定義の場所 (違えば書き替える)
    rate: int
        1 秒の標本の数

    Returns
    ----------
    None
    """
    definition = load_spec(spec)
    params = ready_params(definition)
    if params.get("sampling_rate", rate) != rate:
        params["sampling_rate"] = rate
        dump_spec(definition, spec)
'''


def public_results(reading: Reading) -> list[str]:
    """
    README の「結果のどこを見るか」の, 特徴を取り出す公開のモデルの行を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    lines: list[str]
        箇条書きの行 (公開のモデルが無ければ空)
    """
    lines = [] if not public_names(reading) else [
        "- `public_models`: 使った公開のモデルの, 名前, バージョン, ライセンス"
        ". 作ったものを配るか商用で使う前に, 注意の列を読む"
    ]

    return lines


def public_changes(reading: Reading) -> list[str]:
    """
    README の「直すときに変える所」の, 特徴を取り出す公開のモデルの行を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    lines: list[str]
        箇条書きの行 (公開のモデルが無ければ空)
    """
    if not public_names(reading):
        return []
    text = kept_text(reading).replace("、", ", ").replace("。", ". ").strip()
    lines = [f"- 公開のモデル: {text}"]
    if any(reading.models[name].get("lora") for name in public_names(reading)):
        lines.append(
            "- LoRA の大きさ: `compose.models` の `lora`. 大きいほど多くを変え"
            "られる. メモリが足りなければ `data.batch_size` を減らす"
        )

    return lines


def tunes_public(reading: Reading) -> bool:
    """
    特徴を取り出す公開のモデルも学習するかを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    tunes: bool
        LoRA を足した画像か音のモデルがあれば True
    """
    tunes = any(reading.models[name].get("lora")
                for name in public_names(reading))

    return tunes


def feeding_first(rows: dict[str, dict], uses: dict[str, set]) -> dict:
    """
    config の networks の行を, 組み立てる順に並べる関数

    Parameters
    ----------
    rows: dict[str, dict]
        モデルの名前から, 形
    uses: dict[str, set]
        モデルの名前から, 形を決める式が使うモデルの名前

    Returns
    ----------
    ordered: dict[str, dict]
        公開のモデルが先で, 形を決める式が使うモデルの後ろに並べた行 (形を決め
        る式の無い課題では, 書いた順のまま)
    """
    if not any(uses.values()):
        return rows
    left: dict[str, Any] = dict(sorted(
        rows.items(), key=lambda item: "pretrained" not in item[1]
    ))
    ordered: dict[str, dict] = {}
    while left:
        # 互いに形を決め合う行 (どれも先に組み立てられない) は, 書いた順のまま
        # にして, 学習のコードが理由を伝える
        name = next((name for name in left
                     if not uses.get(name, set()) & (set(left) - {name})),
                    next(iter(left)))
        ordered[name] = left.pop(name)

    return ordered
