from pathlib import Path
import sys
from typing import Any

import pytest
import yaml

from ml_quest import (
    answer, attach_data, example_problem, make_project, recipe_from,
    record_project
)

# 問題, 保存する小さなモデル, スクリプトの読み込み, 学習の呼び方は
# 他のテストと同じ
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_assembly import load_script  # noqa: E402
from test_assembly_content import (  # noqa: E402
    method_inputs, save_spec, shapes_pair
)
from test_based_skeleton import run_train  # noqa: E402
from test_based_text import (  # noqa: E402
    LENGTH, floors_problem, save_tiny_bert
)
from test_content_skeleton import TRAINING, content_problem  # noqa: E402
from test_examples_train import SHAPES, write_shapes  # noqa: E402

# 役割の場所
PART = "ml.parts.0"

# 小さなモデルの隠れ層の大きさと層の数
HIDDEN, LAYERS = 16, 3

# 画像の 1 辺
IMAGE = 16

# 音声の周波数と長さ (秒)
RATE, SECONDS = 16000, 0.5

# 選んだ層の特徴を出す部品
FEATURES = {"text": "hf.TextFeatures", "image": "hf.ImageFeatures",
            "audio": "hf.AudioFeatures"}

# モデルの中の層の並びの名前
STACKS = {"text": "encoder.layer", "image": "encoder.layer",
          "audio": "encoder.layers"}


def save_layers(root: Path, transformers: Any, kind: str) -> Path:
    """
    層が 3 つの小さなモデルを手元に保存する関数 (ネットワークを使わないため.
    学習済みの重みの代わり)

    Parameters
    ----------
    root: Path
        保存する場所の親
    transformers: Any
        transformers のモジュール
    kind: str
        データの種類 (text, image か audio)

    Returns
    ----------
    path: Path
        保存したディレクトリ (モデルの名前に使う)
    """
    sizes = {"hidden_size": HIDDEN, "num_hidden_layers": LAYERS,
             "num_attention_heads": 2, "intermediate_size": 32}
    if kind == "text":
        # tokenizer と語の数は, 文のテンプレートのテストのモデルから
        path = save_tiny_bert(root, transformers)
        words = transformers.AutoConfig.from_pretrained(path).vocab_size
        body = transformers.BertModel(transformers.BertConfig(
            vocab_size=words, max_position_embeddings=LENGTH * 2, **sizes
        ))
    elif kind == "image":
        path = root / "tiny-dinov2"
        body = transformers.Dinov2Model(transformers.Dinov2Config(
            hidden_size=HIDDEN, num_hidden_layers=LAYERS,
            num_attention_heads=2, mlp_ratio=2, image_size=IMAGE,
            patch_size=8
        ))
        transformers.BitImageProcessor(
            size={"shortest_edge": IMAGE},
            crop_size={"height": IMAGE, "width": IMAGE}
        ).save_pretrained(path)
    else:
        path = root / "tiny-hubert"
        body = transformers.HubertModel(transformers.HubertConfig(
            conv_dim=(8, 8), conv_stride=(5, 2), conv_kernel=(10, 3),
            num_conv_pos_embeddings=4, num_conv_pos_embedding_groups=2,
            **sizes
        ))
        transformers.Wav2Vec2FeatureExtractor().save_pretrained(path)
    body.save_pretrained(path)

    return path


def layer_problem(root: Path, kind: str) -> dict:
    """
    学習済みのモデルの一部を微調整する分類の問題を, データの種類ごとに作る関数

    Parameters
    ----------
    root: Path
        データとコピーを置く場所
    kind: str
        データの種類

    Returns
    ----------
    problem: dict
        データを入れた問題の設定
    """
    if kind == "text":
        problem = floors_problem(root)
    elif kind == "audio":
        problem = content_problem("audio", root)
    else:
        problem = attach_data(example_problem(SHAPES),
                              str(write_shapes(root)),
                              copy_to=str(root / "copies"))
    problem = answer(problem, f"{PART}.method", "partial")

    return problem


def item_steps(kind: str, saved: Path) -> list[dict]:
    """
    選んだ層の特徴を出す部品に渡す, レシピの 1 件ごとの手順を返す関数

    Parameters
    ----------
    kind: str
        データの種類
    saved: Path
        保存したモデルのディレクトリ

    Returns
    ----------
    steps: list[dict]
        手順
    """
    steps: dict[str, list[dict]] = {
        "text": [{"op": "pretrained_tokenizer", "model": str(saved),
                  "length": LENGTH}],
        "image": [{"op": "rgb"},
                  {"op": "resize", "height": IMAGE, "width": IMAGE}],
        "audio": [{"op": "resample", "rate": RATE},
                  {"op": "mix_channels", "channels": 1},
                  {"op": "fix_length", "seconds": SECONDS}],
    }

    return steps[kind]


def layer_spec(kind: str, saved: Path, inputs: dict, layer: int) -> dict:
    """
    選んだ層の特徴の後ろに頭を置いたモデルの定義を返す関数

    Parameters
    ----------
    kind: str
        データの種類
    saved: Path
        保存したモデルのディレクトリ
    inputs: dict
        ML-EDA の model_inputs の値
    layer: int
        層の番号 (0 は最初の層に入る前)

    Returns
    ----------
    spec: dict
        モデルの定義
    """
    # 文は, 番号とマスクを重ねる部品 (op.Stack) を通して渡す
    names = [item["name"] for item in inputs["inputs"]]
    params: dict = {"model_name": str(saved), "layer": layer}
    params.update({"audio": {"sampling_rate": RATE},
                   "image": {"resize": True}}.get(kind, {}))
    nodes: dict = {
        "backbone": {"unit": FEATURES[kind], "params": params,
                     "inputs": names[0], "eval_mode": True},
        "norm": {"unit": "nn.BatchNorm1d", "inputs": "backbone:summary",
                 "params": {"num_features": HIDDEN}},
        "head": {"unit": "nn.Linear", "inputs": "norm",
                 "params": {"in_features": HIDDEN,
                            "out_features": inputs["outputs"]}},
    }
    if kind == "text":
        nodes["stacked"] = {"unit": "op.Stack", "params": {"dim": 1},
                            "inputs": {"xs": names}}
        nodes["backbone"]["inputs"] = "stacked"
    spec = {
        "format_version": 2, "name": f"layer_{kind}",
        "inputs": {
            item["name"]: {
                "shape": [2, *item["shape"][1:]],
                **({"dtype": "int64"} if kind == "text" else {})
            } for item in inputs["inputs"]
        },
        "nodes": nodes, "outputs": {"logits": "head"},
    }

    return spec


@pytest.mark.parametrize("kind", ["text", "image", "audio"])
def test_partial_trains_chosen_layer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """
    途中の層の特徴から組んだモデルの一部を微調整すると, 選んだ層だけが
    学習で変わり, 最初の層に入る前 (0) を選ぶと, 学習の前に直し方を伝えて
    止まることを確かめる関数 (PyTorch, transformers, 段階のライブラリが
    無ければ飛ばす. ネットワークを使わない)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え
    kind: str
        データの種類

    Returns
    ----------
    None
    """
    # Hugging Face に取りに行かない設定 (学習のプロセスにも渡る)
    for name in TRAINING:
        pytest.importorskip(name)
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    modelcontrol = pytest.importorskip("ml_modelcontrol")
    eda = pytest.importorskip("ml_eda")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    saved = save_layers(tmp_path, transformers, kind)

    # 問題の設定とデータの分析の段階
    problem = layer_problem(tmp_path, kind)
    project = tmp_path / "project"
    make_project(problem, project)
    start = recipe_from(problem)
    recipe, load = start["recipe"], start["load"]
    recipe["item_steps"] = item_steps(kind, saved)
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    place = Path(record_project(problem, project)["project"]["dataset"])
    eda.export_dataset(data, recipe, place)
    inputs = eda.model_inputs(place)

    # 3 つの層のうち 2 番目の層の後の特徴から組み, 1 エポックだけ学習
    path = project / "models" / "model.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    spec = layer_spec(kind, saved, inputs, 2)
    if kind == "image":
        # 最初の層に入る前の特徴だけを使う, 2 つ目の本体
        body = spec["nodes"]["backbone"]
        spec["nodes"]["still"] = {**body, "params": {**body["params"],
                                                     "layer": 0}}
        spec["nodes"]["both"] = {"unit": "op.Add", "inputs": {
            "xs": ["backbone:summary", "still:summary"]
        }}
        spec["nodes"]["norm"]["inputs"] = "both"
    modelcontrol.dump_spec(spec, path)
    done = run_train(project, "trainer.epochs=1")
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    runs = sorted((project / "outputs").glob("*/*/*/final_model.pt"))
    assert len(runs) == 1
    inside = "nodes.backbone.body.model"
    prefix = f"{inside}.{STACKS[kind]}"
    log = (runs[0].parent / "train.log").read_text(encoding="utf-8")
    assert f"学習する所: {prefix}.1\n" in log
    assert "調べられませんでした" not in log
    assert ("ノード still には" in log) == (kind == "image")

    # 学習で変わったのは, 選んだ層だけ
    final = torch.load(runs[0], weights_only=True)
    body = transformers.AutoModel.from_pretrained(saved)
    changed = {
        ".".join(key.split(".")[:3]) for key, value in body.named_parameters()
        if not torch.equal(final[f"{inside}.{key}"], value)
    }
    assert changed == {f"{STACKS[kind]}.1"}

    # 最初の層に入る前からは, 学習できる層が無いので, 学習の前に止まる
    modelcontrol.dump_spec(layer_spec(kind, saved, inputs, 0), path)
    stopped = run_train(project, "trainer.epochs=1")
    assert stopped.returncode == 1
    assert "(backbone) は, 出力の計算に使っていないので" in stopped.stdout
    assert "1 以上にする" in stopped.stdout

    # 選んだ層より後ろの名前を書いても止まる
    modelcontrol.dump_spec(layer_spec(kind, saved, inputs, 1), path)
    stopped = run_train(project, "trainer.epochs=1",
                        f"model.trainable=[{prefix}.2]")
    assert stopped.returncode == 1
    assert f"({prefix}.2) は" in stopped.stdout
    assert sorted(
        (project / "outputs").glob("*/*/*/final_model.pt")
    ) == runs


def test_assembly_trains_chosen_layer(
    tmp_path: Path, capsys: pytest.CaptureFixture,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    部品の組のテンプレートでも, 途中の層から組んだモデルでは選んだ層だけを学習
    する所にし, 最初の層に入る前 (0) では直し方を伝えて止まることを確かめる
    関数 (PyTorch, transformers, 段階のライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    capsys: pytest.CaptureFixture
        画面に出した文を受け取るもの
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    transformers = pytest.importorskip("transformers")
    from ml_modelcontrol import build_model

    saved = save_layers(tmp_path, transformers, "image")
    _, project, _ = shapes_pair(tmp_path, "partial")
    script = load_script(project, "assembly_chosen_layer")
    dataset, cfg, experiment, state = method_inputs(
        script, project, tmp_path / "run"
    )
    shape = list(dataset.tensors("train")[0].shape)
    inputs = {"outputs": 2, "inputs": [{"name": "x", "shape": shape}]}
    path = project / "models" / "model.yaml"

    # 2 番目の層の後から組むと, 学習するのは 2 番目の層と頭
    save_spec(layer_spec("image", saved, inputs, 2), project)
    model = build_model(path, seed=0)
    noted: list[str] = []
    monkeypatch.setattr(experiment.logger, "warning", noted.append)
    script.apply_method(model, path, None, cfg, experiment, dataset, state)
    assert not any("調べられませんでした" in note for note in noted)
    learned = {".".join(key.split(".")[:7]) for key, value
               in model.named_parameters() if value.requires_grad}
    assert learned == {
        "nodes.backbone.body.model.encoder.layer.1",
        "nodes.norm.weight", "nodes.norm.bias",
        "nodes.head.weight", "nodes.head.bias"
    }

    # 使う所を調べられなければ, 理由を残して, 最後の層を学習する所にする
    with monkeypatch.context() as patch:
        patch.setattr(script, "forward", lambda *values: 1 / 0)
        patch.setattr(script, "before_rival", lambda *values: [])
        patch.setattr(script, "head_added", lambda *values: [])
        model = build_model(path, seed=0)
        script.apply_method(model, path, None, cfg, experiment, dataset,
                            state)
    assert any("ZeroDivisionError" in note for note in noted)
    learned = {".".join(key.split(".")[:7]) for key, value
               in model.named_parameters() if value.requires_grad}
    assert "nodes.backbone.body.model.encoder.layer.2" in learned

    # 最初の層に入る前からは, 学習できる層が無い
    save_spec(layer_spec("image", saved, inputs, 0), project)
    with pytest.raises(SystemExit) as stopped:
        script.apply_method(build_model(path, seed=0), path, None, cfg,
                            experiment, dataset, state)
    assert stopped.value.code == 1
    assert "出力の計算に使っていないので" in capsys.readouterr().out


def test_stacked_inputs_reach_backbone(tmp_path: Path) -> None:
    """
    番号とマスクを 1 つに重ねる部品 (op.Stack) を通したモデルでも, 文を番号に
    した tokenizer と学習済みの重みの名前が違えば止まり, 重みを持つノードの
    後ろまではたどらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    project = tmp_path / "project"
    make_project(layer_problem(tmp_path, "text"), project)
    script = load_script(project, "column_stacked_inputs")
    inputs = {"outputs": 2, "inputs": [
        {"name": name, "shape": [None, LENGTH], "tokenizer": {
            "model": "some/tokenizer", "revision": None
        }} for name in ("input_ids", "attention_mask")
    ]}
    script.model_inputs = lambda place: inputs
    path = project / "models" / "model.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)

    # 定義では, 重ねる部品を使う側より後ろに書いてある
    for model, stops in (("some/model", True), ("some/tokenizer", False)):
        spec = layer_spec("text", Path(model), inputs, 2)
        assert list(spec["nodes"])[-1] == "stacked"
        path.write_text(yaml.safe_dump(spec, sort_keys=False),
                        encoding="utf-8")
        problem = script.recipe_problems(path, project / "data",
                                         script.based_nodes(path))
        assert (problem is not None) == stops
        if stops:
            assert "pretrained_tokenizer のモデル" in problem
            assert "backbone" in problem

    # つながるノードは, 重みの無い部品の後ろまで. 画像などでは直につながる
    # ものだけ (部品で値を直して, 別のモデルに渡すことがあるため)
    nodes = spec["nodes"]
    assert script.linked_nodes(nodes, "input_ids", True) == [
        "backbone", "stacked"
    ]
    assert script.linked_nodes(nodes, "input_ids") == ["stacked"]
    assert script.linked_nodes(nodes, "backbone", True) == ["norm"]
    assert script.linked_nodes(nodes, "missing", True) == []
    for item in inputs["inputs"]:
        item["image_processor"] = {**item.pop("tokenizer"),
                                   "model": "other/model"}
    assert script.recipe_problems(path, project / "data",
                                  script.based_nodes(path)) is None


def test_used_names_keep_state(tmp_path: Path) -> None:
    """
    計算に使うパラメータを調べても, 学習するかの印, 学習の形, 統計と乱数の
    状態が変わらず, 使わない部分だけが外れることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    torch = pytest.importorskip("torch")
    project = tmp_path / "project"
    make_project(layer_problem(tmp_path, "audio"), project)
    script = load_script(project, "column_used_names")

    class Middle(torch.nn.Module):
        """
        3 つの層のうち 2 つ目までと, 後ろの正規化を使うモデル
        """

        def __init__(self) -> None:
            super(Middle, self).__init__()
            self.nodes = torch.nn.ModuleDict({"backbone": torch.nn.Module()})
            body = self.nodes["backbone"]
            body.layers = torch.nn.ModuleList(
                torch.nn.Linear(4, 4) for _ in range(3)
            )
            body.norm = torch.nn.BatchNorm1d(4)
            body.extra = torch.nn.Linear(4, 4)
            body.count = torch.nn.Parameter(torch.zeros(2, dtype=torch.long),
                                            requires_grad=False)
            body.turn = torch.nn.Parameter(torch.ones(4, dtype=torch.cfloat),
                                           requires_grad=False)
            self.nodes["fixed"] = torch.nn.Linear(4, 4).requires_grad_(False)
            self.nodes["head"] = torch.nn.Linear(4, 4)

        def forward(self, x: Any) -> Any:
            body = self.nodes["backbone"]
            x = torch.nn.functional.dropout(x, 0.5, self.training)
            x = self.nodes["fixed"](x + 0 * torch.rand_like(x))
            assert not x.requires_grad
            x = body.layers[1](body.layers[0](x)) * body.turn
            return {"logits": body.norm(x.real), "lengths": torch.ones(8),
                    "parts": (self.nodes["head"](x.abs()), None)}

    model = Middle()
    body = model.nodes["backbone"]
    body.layers[0].requires_grad_(False)
    body.extra.eval()
    before = {
        "grad": {key: value.requires_grad
                 for key, value in model.named_parameters()},
        "mode": {key: value.training for key, value in model.named_modules()},
        "state": {key: value.clone()
                  for key, value in model.state_dict().items()},
        "seed": torch.get_rng_state(),
    }
    x = torch.randn(8, 4, generator=torch.Generator())
    used = script.used_names(model, ["backbone"], lambda: model(x))
    assert {name.rsplit(".", 1)[0] for name in used} == {
        "nodes.backbone.layers.0", "nodes.backbone.layers.1",
        "nodes.backbone.norm", "nodes.backbone", "nodes.head"
    }
    assert "nodes.backbone.turn" in used
    assert before["grad"] == {key: value.requires_grad
                              for key, value in model.named_parameters()}
    assert before["mode"] == {key: value.training
                              for key, value in model.named_modules()}
    assert all(torch.equal(value, model.state_dict()[key])
               for key, value in before["state"].items())
    assert torch.equal(before["seed"], torch.get_rng_state())
    assert all(value.grad is None for value in model.parameters())

    # 使う中で最後の層と, 並びより後ろの子のうち使うものだけ. 調べて
    # いなければ, 今までどおり最後の層と後ろの子の全て
    assert script.open_names(model, ["backbone"], used) == [
        "nodes.backbone.layers.1", "nodes.backbone.norm"
    ]
    assert script.open_names(model, ["backbone"]) == [
        "nodes.backbone.layers.2", "nodes.backbone.norm",
        "nodes.backbone.extra"
    ]

    # 最後の層まで使うなら, 使わない後ろの子 (pooler など) も今までどおり
    whole = used | {"nodes.backbone.layers.2.weight"}
    assert script.open_names(model, ["backbone"], whole) == (
        script.open_names(model, ["backbone"])
    )

    # 層の並びの無いモデルでは, 最後の 2 つの子を 1 つも使わないときだけ,
    # 使う中の最後の 2 つ
    plain = torch.nn.Module()
    plain.nodes = torch.nn.ModuleDict({"backbone": torch.nn.ModuleDict({
        name: torch.nn.Linear(2, 2) for name in ("a", "b", "c", "d", "e")
    })})
    for uses, opens in (("abc", "bc"), ("abcd", "de"), ("a", "a"),
                        ("abcde", "de")):
        parts = {f"nodes.backbone.{name}.weight" for name in uses}
        assert script.open_names(plain, ["backbone"], parts) == [
            f"nodes.backbone.{name}" for name in opens
        ]

    # 名前の初めが同じだけの, 別の層 (1 と 10) は取り違えない
    assert not script.is_used("body.1", {"body.10.weight", "body.1x"})
    assert script.is_used("body.1", {"body.1.weight"})
    assert script.is_used("body.weight", {"body.weight"})

    # 学習する名前を config に書いたときも, 使わないものだけなら idle
    for names, idle in ((["nodes.backbone.extra"], True),
                        (["nodes.backbone.layers.2"], True),
                        (["nodes.backbone.layers"], False),
                        (["nodes.backbone.extra", "nodes.backbone.norm"],
                         False)):
        result = script.set_trainable(model, ["backbone"], names, "partial",
                                      lambda: model(x))
        assert result["idle"] is idle and result["unmatched"] == []
        assert result["notes"] == []
    result = script.set_trainable(model, ["backbone"], [], "head",
                                  lambda: model(x))
    assert result["idle"] is False

    # 頭の名前だけを書いたときは, 計算に使わない所を選んだとはみなさない
    result = script.set_trainable(model, ["backbone"], ["nodes.fixed"],
                                  "partial", lambda: model(x))
    assert result["idle"] is False


def test_unchecked_model_still_trains(tmp_path: Path) -> None:
    """
    計算に使う所を調べられないモデルでは, 止めずに今までどおりの所を学習し,
    理由を残すことと, 学習できる層の無い本体の名前を残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    torch = pytest.importorskip("torch")
    project = tmp_path / "project"
    make_project(layer_problem(tmp_path, "audio"), project)
    script = load_script(project, "column_unchecked_model")
    model = torch.nn.Module()
    model.nodes = torch.nn.ModuleDict()
    for name in ("deep", "none"):
        model.nodes[name] = torch.nn.Module()
        model.nodes[name].layers = torch.nn.ModuleList(
            torch.nn.Linear(4, 4) for _ in range(3)
        )
        model.nodes[name].start = torch.nn.Linear(4, 4)
    nodes, x = model.nodes, torch.ones(2, 4)

    def refuse() -> None:
        """
        学ぶ値で変えた入力を受け取れない部品の代わりに, 例外を出す関数

        Parameters
        ----------
        None

        Returns
        ----------
        None

        Raises
        ----------
        ValueError
            いつも
        """
        raise ValueError("受け取れません")

    result = script.set_trainable(model, ["deep"], [], "partial", refuse)
    assert result["opened"] == ["nodes.deep.layers.2", "nodes.deep.start"]
    assert result["idle"] is False and result["trainable"] > 0
    assert len(result["notes"]) == 1
    assert "ValueError: 受け取れません" in result["notes"][0]

    # 片方の本体は, 層に入る前の値だけを使う
    result = script.set_trainable(
        model, ["deep", "none"], [], "partial",
        lambda: nodes["deep"].layers[0](nodes["deep"].start(x))
        + nodes["none"].start(x)
    )
    assert result["opened"] == ["nodes.deep.layers.0", "nodes.deep.start"]
    assert result["idle"] is False
    assert len(result["notes"]) == 1 and "ノード none には" in result["notes"][0]


def test_frozen_sound_filter_before_backbone(tmp_path: Path) -> None:
    """
    重みを止めた部品 (train: false) を通した音を, 学ぶ値で変えた音は受け取れ
    ない音声の部品に渡すモデルでも, 選んだ層を学習する所にすることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from ml_modelcontrol import build_model

    project = tmp_path / "project"
    make_project(layer_problem(tmp_path, "audio"), project)
    script = load_script(project, "column_sound_filter")
    count = int(RATE * SECONDS)
    spec = layer_spec("audio", save_layers(tmp_path, transformers, "audio"),
                      {"outputs": 2, "inputs": [
                          {"name": "x", "shape": [None, 1, count]}
                      ]}, 2)
    spec["nodes"]["filter"] = {
        "unit": "nn.Conv1d", "inputs": "x", "train": False,
        "params": {"in_channels": 1, "out_channels": 1, "kernel_size": 1}
    }
    spec["nodes"]["backbone"]["inputs"] = "filter"
    save_spec(spec, project)
    path = project / "models" / "model.yaml"
    model = build_model(path, seed=0)
    result = script.set_trainable(
        model, script.based_nodes(path), [], "partial",
        lambda: model(torch.rand(2, 1, count) * 0.5)
    )
    assert result["opened"] == [
        f"nodes.backbone.body.model.{STACKS['audio']}.1"
    ]
    assert result["notes"] == []
    assert not model.nodes["filter"].weight.requires_grad
