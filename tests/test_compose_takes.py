"""
役割「式で組み立てる」の, 学習の後に使う値で, 途中の名前に測った値を渡す書き方の
読み取り, 直す所, 書いていない課題への案内を確認するテスト
"""

from typing import Optional

import pytest

from ml_quest.compose import compose_config, read_compose
from ml_quest.compose_lines import Reading
from ml_quest.compose_uses import use_kinds, use_samples

# 向きから受ける電波を作る課題, 少ない測定から信号を戻す課題, 隠した画像を戻す
# 課題, 腕の先の位置から角度を出す課題, 動きの記録からばねの強さを出す課題, 重な
# った音から声を取り出す課題, 毎回作る乱数を測った値から当てる課題, 残りの成分を引
# いて戻す課題, モデルに渡す値を定義の行だけに書いた課題, 答えをもう 1 度モデルに
# 渡す課題, 崩した強さを当てて式で元に戻す課題, 足した雑音を当てて引く課題の, 式で
# 使うもの, 小さくするもの, データの形, 使う値, 案内する行
GUESSED = {
    "waves": ("向き: -60..60\n受信機: [[0, 1, 2, 3]]\n"
              "届く波 = exp(1j * sin(向き * pi / 180) * 受信機)\n"
              "波 = 届く波 + 0.1 * noise(向き * 受信機)\n"
              "特徴 = cat(real(波), imag(波), dim=1)\nA: モデル 特徴 -> 1",
              "差: mean((A(特徴) - 向き / 60)^2)", None,
              "推定した向き: 60 * A(特徴)",
              "推定した向き (波 を渡す): 60 * A(特徴)"),
    "sense": ("B: normal(16, 64)\n測定 = 信号 @ transpose(B)\n"
              "G: モデル 測定 -> 64", "差: mse(G(測定), 信号)", {"信号": [64]},
              "戻した信号 (信号 と並べる): G(測定)",
              "戻した信号 (測定 を渡す、信号 と並べる): G(測定)"),
    "hidden": ("印 = uniform_noise(image) > 0.5\n隠した = image * 印\n"
               "G: モデル 画像 1 x 8 x 8, 画像 1 x 8 x 8 -> 画像 1 x 8 x 8",
               "差: mse(G(隠した, 印), image)", {"image": [1, 8, 8]},
               "戻した画像: G(隠した, 印)",
               "戻した画像 (隠した, 印 を渡す): G(隠した, 印)"),
    "arm": ("a, b: 0..1.5\n先 = cat(cos(a) + cos(a + b), sin(a) + sin(a + b), "
            "dim=1)\nA: モデル 先 -> 2",
            "差: mse(A(先), cat(a, b, dim=1))", None, "角度: A(先)",
            "角度 (先 を渡す): A(先)"),
    "spring": ("k: 0.5..3\nv: 40 回, 始め 0 * k, 次 v - 0.1 * k * x\n"
               "x: 40 回, 始め 1 + 0 * k, 次 x + 0.1 * v\n"
               "動き = transpose(x[:, :, 0])\nA: モデル 41 -> 1",
               "差: mse(A(動き), k)", None, "強さ: A(動き)",
               "強さ (動き を渡す): A(動き)"),
    "voices": ("重なった音 = 声 + 曲\nG: モデル 波形 1 x 64 -> 波形 1 x 64",
               "差: mse(G(重なった音), 声)", {"声": [1, 64], "曲": [1, 64]},
               "分けた声: G(重なった音)",
               "分けた声 (重なった音 を渡す): G(重なった音)"),
    "drawn": ("R: normal(8, 3)\n元 = uniform(256, 3)\n"
              "見た = sin(元 @ transpose(R)) + 0.1 * normal(256, 8)\n"
              "A: モデル 見た -> 3", "差: mse(A(見た), 元)", None,
              "元の値: A(見た)", "元の値 (見た を渡す): A(見た)"),
    "residual": ("受け = 信号 + 0.1 * noise(信号)\nG: モデル 受け -> 64\n"
                 "戻し = 受け - G(受け)", "差: mse(戻し, 信号)",
                 {"信号": [64]}, "戻した信号: 戻し",
                 "戻した信号 (受け を渡す): 戻し"),
    "named": ("B: normal(16, 64)\n測定 = 信号 @ transpose(B)\n"
              "G: モデル 測定 -> 64", "差: mse(G, 信号)", {"信号": [64]},
              "戻した信号: G", "戻した信号 (測定 を渡す): G"),
    "twice": ("B: normal(64, 64)\n測定 = 信号 @ transpose(B)\n"
              "G: モデル 測定 -> 64", "差: mse(G(G(測定)), 信号)",
              {"信号": [64]}, "戻した信号: G(G(測定))",
              "戻した信号 (測定 を渡す): G(G(測定))"),
    "strength": ("強さ = uniform_noise(信号[:, :1])\n"
                 "崩した = 信号 * (1 + 強さ)\nA: モデル 崩した -> 1\n"
                 "戻した = 崩した / (1 + A)", "差: mse(A, 強さ)",
                 {"信号": [64]}, "元の信号: 戻した",
                 "元の信号 (崩した を渡す): 戻した"),
    "noise": ("雑音 = 0.1 * noise(信号)\n測定 = 信号 + 雑音\n"
              "G: モデル 測定 -> 64", "差: mse(G, 雑音)", {"信号": [64]},
              "戻した信号: 測定 - G", "戻した信号 (測定 を渡す): 測定 - G")
}

# 新しいデータか座標から計算すればよく, 測った値を渡す所の無い課題
PLAIN = {
    # 縮めて戻す
    "squeeze": ("E: モデル 画像 1 x 8 x 8 -> 4\nG: モデル 4 -> 画像 1 x 8 x 8\n"
                "z = E(image)", "差: mse(G(z), image)", {"image": [1, 8, 8]},
                "戻した画像: G(z)"),
    # 座標から値を出す
    "curve": ("x: -1..1\n特徴 = cat(sin(x), cos(x), dim=1)\n"
              "f: モデル 特徴 -> 1", "差: mse(f(特徴), sin(3 * x))", None,
              "値: f(特徴)"),
    # 表の列から別の列を出す
    "table": ("寄せた = (x - 3) / 2\nf: モデル 1 -> 1",
              "差: mse(f(寄せた), y)", {"x": [1], "y": [1]}, "予測: f(寄せた)"),
    # 混ぜた雑音を当てて, 雑音から作る
    "flow": ("s = uniform(256, 1)\n雑音 = noise(点)\n"
             "混ぜた = (1 - s) * 点 + s * 雑音\nM: モデル 混ぜた, s -> 2",
             "差: mse(M(混ぜた, s), 雑音 - 点)", {"点": [2]},
             "向かう先: M(混ぜた, s)"),
    # 写真を撮った向きから, 光線の上の点の色を出す
    "views": ("光線 = rays(image, camera_pose, camera_intrinsics)\n"
              "点 = 光線[0] + (1 + uniform(1, 1, 1)) * 光線[1]\n"
              "F: モデル 3 -> 3\n色 = F(点)", "差: mse(色, 光線[2])",
              {"image": [3, 8, 8], "camera_pose": [3, 4],
               "camera_intrinsics": [4]}, "描いた色: 色"),
    # 1 つの数を伸び縮みさせただけの座標を渡す
    "scaled": ("a: 0..1.5\n寄せた = a / 1.5\nA: モデル 寄せた -> 1",
               "差: mse(A(寄せた), a)", None, "値: A(寄せた)")
}


def read(name: str, uses: Optional[str] = None) -> Reading:
    """
    課題の行と, 学習の後に使う値の行を読む関数

    Parameters
    ----------
    name: str
        課題の名前 (GUESSED か PLAIN の鍵)
    uses: Optional[str] = None
        学習の後に使う値の行 (無ければ課題のもの)

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    names, terms, data, use, *_ = {**GUESSED, **PLAIN}[name]
    reading = read_compose(names, terms, data=data, uses=uses or use)

    return reading


@pytest.mark.parametrize(("title", "item"), [
    ("波 を渡す", {"takes": {"波": None}}),
    ("波を渡す", {"takes": {"波": None}}),
    ("測った 波 を渡す", {"takes": {"波": None}}),
    ("波 に測った値を渡す", {"takes": {"波": None}}),
    ("波 を渡す、向き と並べる", {"takes": {"波": None}, "beside": ["向き"]}),
    ("向き と並べる, 波 を渡す", {"takes": {"波": None}, "beside": ["向き"]}),
    ("波 を渡す、向き と並べる、音 8 kHz",
     {"takes": {"波": None}, "beside": ["向き"], "sound": 8000})
])
def test_names_are_read(title: str, item: dict) -> None:
    """
    渡す名前を, 並べる値の前にも後にも書ける. 渡す値は推論の段階で計算できる

    Parameters
    ----------
    title: str
        使う値の名前の後の, 括弧の中
    item: dict
        読んだ中身
    """
    reading = read("waves", f"推定した向き ({title}): 60 * A(特徴)")
    assert [fault.sentence for fault in reading.faults] == []
    assert reading.notes == []
    assert reading.uses == {"推定した向き": {"formula": "60 * A(特徴)", **item}}
    assert use_kinds(reading, {}) == {"推定した向き": "data"}
    config = compose_config(reading)["uses"]["推定した向き"]
    assert config["takes"] == {"波": None}


def test_route_is_written_with_names() -> None:
    """
    道の形の図でも残す印と, 測った値を渡す名前を一緒に書ける. 「道」という名前の
    値を渡す行では, 印とみなさない
    """
    formula = "cat(A(特徴), A(特徴), dim=1)"
    for note in ("波 を渡す、道", "道、波 を渡す"):
        reading = read("waves", f"通った道 ({note}): {formula}")
        assert reading.faults == []
        assert reading.uses["通った道"]["takes"] == {"波": None}
        assert reading.uses["通った道"]["path"]
    reading = read("waves", f"通った道 (道): {formula}")
    assert [fault.example for fault in reading.notes] == [
        f"通った道 (波 を渡す、道): {formula}"
    ]
    named = [text.replace("波", "道") for text in GUESSED["waves"][:2]]
    reading = read_compose(*named, uses="推定 (道 を渡す): A(特徴)")
    assert reading.faults == []
    assert reading.uses["推定"] == {
        "formula": "A(特徴)", "takes": {"道": None}
    }


def test_two_names_are_joined_by_and() -> None:
    """
    2 つの名前は「と」でも並べられる. 測った値を渡す書き方でない括弧は, 名前のま
    ま残す
    """
    reading = read("hidden", "戻した画像 (隠したと印を渡す): G(隠した, 印)")
    assert reading.faults == []
    assert reading.uses["戻した画像"]["takes"] == {"隠した": None, "印": None}
    reading = read("squeeze", "次の工程 (人に渡す): G(z)")
    assert "次の工程 (人に渡す)" in reading.uses


@pytest.mark.parametrize("name", GUESSED)
def test_missing_names_are_told(name: str) -> None:
    """
    式で作った値から元の量を当てる課題では, 測った値を渡す行を案内し, 書き方の候
    補も同じ名前を渡す. 案内の行を写すと, 推論の段階で計算でき, 案内は消える

    Parameters
    ----------
    name: str
        課題の名前
    """
    data, fixed = GUESSED[name][2] or {}, GUESSED[name][-1]
    reading = read(name)
    assert [fault.sentence for fault in reading.faults] == []
    note, = [note for note in reading.notes if note.field == "uses"]
    assert note.example == fixed

    copied = read(name, fixed)
    assert [fault.sentence for fault in copied.faults] == []
    assert copied.notes == []
    assert set(use_kinds(copied, data).values()) == {"data"}
    names = [*next(iter(copied.uses.values()))["takes"]]
    samples = [sample["write"] for sample in use_samples(reading, data)]
    handed = [f"({', '.join(names)} を渡す" in sample or sample.startswith("元の ")
              for sample in samples]
    assert handed[:1] == [True] and all(handed)
    assert not samples[0].startswith("元の ")
    written = read(name, "\n".join(samples))
    assert [fault.sentence for fault in written.faults] == []
    assert [note.sentence for note in written.notes
            if note.field == "uses"] == []


def test_remade_photo_is_told() -> None:
    """
    乱数で崩した写真から計算する値には, 渡すのが元の写真になることと, 崩れた写真を
    渡す行を伝える. 書いたままで構わないこともあるので, 止めずに確認を求める
    """
    names = ("濃さ = 0.5 * uniform_noise(image[:, :1, :1, :1])\n"
             "かすんだ写真 = image * (1 - 濃さ) + 濃さ\n"
             "E: モデル 画像 3 x 8 x 8 -> 1\n"
             "当てた濃さ = reshape(E(かすんだ写真), -1, 1, 1, 1)\n"
             "戻した写真 = (かすんだ写真 - 当てた濃さ) / (1 - 当てた濃さ)")
    given = {"data": {"image": [3, 8, 8]},
             "traits": {"image": {"kind": "image"}}}
    terms = "差: mse(当てた濃さ, 濃さ)"
    reading = read_compose(names, terms, uses="直した写真: 戻した写真", **given)
    assert reading.faults == []
    note, = [note for note in reading.notes if note.field == "uses"]
    assert note.message == (
        "このままでは、学習の後に使うときも image を渡すことになり、かすんだ写真 は"
        "乱数を引き直して計算した値になります。手元にある かすんだ写真 を渡して答え"
        "を知りたいなら、渡す名前を書いてください。配列で渡すなら「かすんだ写真 を"
        "渡す」とだけ書きます。"
    )
    fixed = "直した写真 (かすんだ写真 を画像のファイルで渡す): 戻した写真"
    assert note.example == fixed

    # 写した行と, 乱数を使わない所だけから計算する行には出ない
    for line in (fixed, "見積もり: E(image)", "暗い写真: E(image / 2)"):
        reading = read_compose(names, terms, uses=line, **given)
        assert reading.faults == []
        assert [note for note in reading.notes if note.field == "uses"] == []


# 分類の水増し, 途中の量に分けた水増し, モデルの行に崩した値を書いた水増し, 2 通り
# に崩した画像を近づける課題, 崩す前と後の答えをそろえる課題の, 式で使うもの, 小さ
# くするもの, 学習の後に使う値の式, 崩さない画像をそのまま使う式
VARIED = {
    "labels": ("C: モデル 画像 1 x 8 x 8 -> 3", "差: ce(C(崩した), label)",
               "argmax(C(崩した), dim=1)", "argmax(C(image), dim=1)"),
    "steps": ("C: モデル 画像 1 x 8 x 8 -> 3\n点数 = C(崩した)\n"
              "番号 = argmax(点数, dim=1)", "差: ce(点数, label)", "番号",
              "argmax(C(image), dim=1)"),
    "named": ("C: モデル 崩した -> 3", "差: ce(C, label)", "argmax(C, dim=1)",
              "argmax(C(image), dim=1)"),
    "pairs": ("別の = image * (1 + uniform_noise(image[:, :1, :1, :1]))\n"
              "C: モデル 画像 1 x 8 x 8 -> 4", "差: nce(C(崩した), C(別の))",
              "C(崩した)", "C(image)"),
    "alike": ("C: モデル 画像 1 x 8 x 8 -> 4", "差: mse(C(崩した), C(image))",
              "C(崩した)", "C(image)")
}


def read_varied(name: str, line: str) -> Reading:
    """
    画像を乱数で少し変えて学ぶ課題を読む関数

    Parameters
    ----------
    name: str
        課題の名前 (VARIED の鍵)
    line: str
        学習の後に使う値の行

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    rows, terms, *_ = VARIED[name]
    reading = read_compose(
        f"崩した = image + 0.1 * noise(image)\n{rows}", terms,
        data={"image": [1, 8, 8], "label": [1]},
        traits={"image": {"kind": "image"}}, uses=line
    )

    return reading


@pytest.mark.parametrize("name", VARIED)
def test_plain_photo_is_told_first(name: str) -> None:
    """
    崩しても答えが変わらない課題では, 崩さない写真をそのまま使う行を例に出し, 崩し
    た写真を渡す行も伝える. 候補も同じ順に並べ, どの行も, 写すと案内が消える

    Parameters
    ----------
    name: str
        課題の名前
    """
    *_, formula, plain = VARIED[name]
    reading = read_varied(name, f"答え: {formula}")
    assert reading.faults == []
    note, = [note for note in reading.notes if note.field == "uses"]
    assert note.example == f"答え: {plain}"
    handed = f"答え (崩した を画像のファイルで渡す): {formula}"
    assert f"を渡して答えを知りたいなら「{handed}」と書きます。" in note.message
    samples = [sample["write"] for sample in use_samples(
        reading, {"image": [1, 8, 8], "label": [1]},
        {"image": {"kind": "image"}}
    )]
    assert samples[0].startswith("元の image での C の値")
    assert "崩した を画像のファイルで渡す" in samples[1]
    for line in (note.example, handed, *samples):
        copied = read_varied(name, line)
        assert copied.faults == []
        assert [note for note in copied.notes if note.field == "uses"] == []


def test_plain_way_comes_second_when_restoring() -> None:
    """
    崩したものを戻す課題では, 崩した値を渡す行を例に出し, データをそのまま使う行は
    文の中で伝える. 小さく縮めて崩したときは, そのまま使う行を伝えない
    """
    note, = [note for note in read("noise").notes if note.field == "uses"]
    assert ("乱数を使わず、信号 をそのまま渡して計算するなら「戻した信号: 信号 - "
            "G(信号)」と書きます。") in note.message
    assert "(測定 を渡す)" in note.example
    reading = read_compose(
        "小 = image[:, :, ::2, ::2]\n崩した = 小 + 0.1 * noise(小)\n"
        "C: モデル 崩した -> 3", "差: ce(C, label)", uses="答え: C",
        data={"image": [1, 8, 8], "label": [1]}
    )
    note, = [note for note in reading.notes if note.field == "uses"]
    assert "そのまま渡して" not in note.message
    assert note.example == "答え (崩した を渡す): C"


@pytest.mark.parametrize("name", PLAIN)
def test_other_tasks_are_not_told(name: str) -> None:
    """
    渡すものがデータか座標そのものの課題と, 雑音から作る課題では案内しない

    Parameters
    ----------
    name: str
        課題の名前
    """
    reading = read(name)
    assert [fault.sentence for fault in reading.faults] == []
    assert [note for note in reading.notes if note.field == "uses"] == []
    samples = use_samples(reading, PLAIN[name][2] or {})
    assert samples and "を渡す" not in str(samples)


@pytest.mark.parametrize(("following", "term"), [
    ("D(r, 1 - step / 40)", "D"),
    ("D(D(r, 1 - step / 40), 0 * t)", "D(D(x, t), 0 * t)")
], ids=["once", "again"])
def test_generation_is_not_told(following: str, term: str) -> None:
    """
    混ぜる前の画像を当てるモデルで, 雑音から画像を作る値には案内しない. モデルを
    呼ぶときに別の値を渡せば, 定義の行に書いた, 混ぜた画像は要らない

    Parameters
    ----------
    following: str
        繰り返しの中の, モデルの呼び方
    term: str
        小さくするものの中の, モデルの呼び方
    """
    reading = read_compose(
        "t = uniform(256, 1)\nw = reshape(t, -1, 1, 1, 1)\n"
        "x = (1 - w) * image + w * noise(image)\n"
        "D: モデル x, t -> image と同じ\nr: 40 回, 始め noise(image), "
        f"次 r - (r - {following}) / (40 - step)",
        f"元の絵: mean(({term} - image)^2)", data={"image": [1, 8, 8]},
        uses="作った絵: r[-1]"
    )
    assert [fault.sentence for fault in reading.faults] == []
    assert reading.notes == []


def test_called_value_is_told() -> None:
    """
    定義の行と違う値を渡してモデルを呼ぶ課題では, 呼ぶときに渡した値だけを案内する
    """
    names, terms, data, *_ = GUESSED["named"]
    reading = read_compose(
        f"{names}\n粗い = floor(測定)", f"{terms} + mse(G(粗い), 信号)",
        data=data, uses="戻した信号: G(粗い)"
    )
    assert [fault.sentence for fault in reading.faults] == []
    note, = reading.notes
    assert note.example == "戻した信号 (粗い を渡す): G(粗い)"


@pytest.mark.parametrize(("name", "line", "part", "fixed"), [
    # 固定の表は件ごとに変わらない
    ("waves", "結果 (受信機 を渡す): A(特徴)", "には、測った値を渡せません", ""),
    ("waves", "結果 (波, 届く波 を渡す): A(特徴)", "計算に使わないので",
     "結果 (波 を渡す): A(特徴)"),
    # 式で使っている名前を付けても, 直した行に渡す名前が残る
    ("waves", "向き (波 を渡す): A(特徴)", "式で使っている名前と同じ",
     "向きの見本 (波 を渡す): A(特徴)"),
    ("waves", "結果 (音 8 kHz、届く波 を渡す): A(特徴)", "もう一度雑音を足します",
     "結果 (波 を渡す、音 8000 Hz): A(特徴)"),
    # 渡した後に, もう一度雑音を足す
    ("waves", "結果 (届く波 を渡す): A(特徴)", "波 の式がもう一度雑音を足します",
     "結果 (波 を渡す): A(特徴)"),
    ("waves", "結果 (波 + 1 を渡す): A(特徴)", "式は渡せないので", ""),
    ("waves", "結果 (波 を渡す、立体): A(特徴)", "並べて見せる値と、音か道", ""),
    # 測るときに決まっている印も要る
    ("hidden", "結果 (隠した を渡す): G(隠した, 印)", "計算には 印 も要ります",
     "結果 (隠した, 印 を渡す): G(隠した, 印)"),
    ("sense", "結果 (測定 を渡す): G(測定) - 信号", "計算には 信号 も要ります",
     "結果 (測定, 信号 を渡す): G(測定) - 信号"),
    # 時刻が先頭に並ぶ, 繰り返しの値
    ("spring", "結果 (x を渡す): A(動き)", "einsum('abc->bac', x)", "")
])
def test_wrong_names_are_told(
    name: str, line: str, part: str, fixed: str
) -> None:
    """
    渡せない名前には理由を伝え, 直した行があれば, 写すと読めるようになる

    Parameters
    ----------
    name: str
        課題の名前
    line: str
        学習の後に使う値の行
    part: str
        伝える文の一部
    fixed: str
        直した行の例 (無ければ空)
    """
    fault, = read(name, line).faults
    assert fault.field == "uses" and part in fault.sentence
    assert fault.example == fixed
    if fixed:
        assert read(name, fixed).faults == []


# 縮み方の強さを当てて, 繰り返しで元の大きさに戻す課題. 繰り返しの始めの値に,
# 渡さない image が残っている
SHRUNK = ("強さ = 0.4 * uniform_noise(image[:, :1, :1, :1])\n"
          "縮んだ = image / (1 + 強さ)\n"
          "E: モデル 画像 1 x 8 x 8 -> 1\n"
          "当てた = reshape(E(縮んだ), -1, 1, 1, 1)\n"
          "戻す途中: 3 回, 始め 0 * image, 次 縮んだ + 当てた * 戻す途中\n"
          "戻した = 戻す途中[-1]")


def shrunk(
    names: str, formula: str = "戻した", takes: str = "縮んだ"
) -> Reading:
    """
    縮んだ画像だけを渡して元に戻す課題を読む関数

    Parameters
    ----------
    names: str
        式で使うもの
    formula: str = "戻した"
        学習の後に使う値の式
    takes: str = "縮んだ"
        学習の後に渡す名前

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    reading = read_compose(names, "差: mse(当てた, 強さ)",
                           data={"image": [1, 8, 8]},
                           uses=f"戻した画像 ({takes} を渡す): {formula}")

    return reading


@pytest.mark.parametrize(("names", "formula", "place"), [
    # 途中の量
    (f"{SHRUNK}\nずれ = 戻した - image", "ずれ",
     "image は、「式で使うもの」の 5 行目 (戻す途中) と 7 行目 (ずれ) で使って"
     "います。"),
    # 繰り返しの次の値
    (SHRUNK.replace("次 縮んだ", "次 image"), "戻した",
     "image は、「式で使うもの」の 5 行目 (戻す途中) で使っています。"),
    # 4 つ以上の行
    (f"{SHRUNK}\n甲 = 戻した - image\n乙 = 甲 * image\n丙 = 乙 + image", "丙",
     "5 行目 (戻す途中) と 7 行目 (甲) と 8 行目 (乙) などで使っています。"),
    # モデルに渡す値
    ("縮んだ = image / 2\nG: モデル 縮んだ, image -> image と同じ\n当てた = G\n"
     "強さ = image", "G",
     "image は、「式で使うもの」の 2 行目 (G) で使っています。"),
    # 渡す値を書いて呼んだモデルの行は, 書いた値を使わない
    ("E: モデル image -> image と同じ\n縮んだ = image / 2\n当てた = E(縮んだ)\n"
     "強さ = image\n戻した = 当てた + image", "戻した",
     "image は、「式で使うもの」の 5 行目 (戻した) で使っています。"),
    # 渡す値を書いた呼び出しと, 書かない使い方の両方がある
    ("E: モデル image -> image と同じ\n縮んだ = image / 2\n当てた = E(縮んだ)\n"
     "強さ = image\n戻した = 当てた + E", "戻した",
     "image は、「式で使うもの」の 1 行目 (E) で使っています。"),
    # 括弧に書いた値の先はたどる
    ("E: モデル image -> image と同じ\n縮んだ = image / 2\n白 = 縮んだ + image\n"
     "当てた = E(白)\n強さ = image", "当てた",
     "image は、「式で使うもの」の 3 行目 (白) で使っています。")
])
def test_rows_of_needed_name_are_told(
    names: str, formula: str, place: str
) -> None:
    """
    渡した値のほかにも要る名前は, どの行で使っているかを伝える

    Parameters
    ----------
    names: str
        式で使うもの
    formula: str
        学習の後に使う値の式
    place: str
        使っている行を伝える文
    """
    fault, = shrunk(names, formula).faults
    assert "計算には image も要ります" in fault.sentence
    assert place in fault.sentence
    assert "image も測った値として一緒に渡すか" in fault.sentence


def test_name_in_use_line_has_no_place() -> None:
    """
    学習の後に使う値の式に直に書いた名前には, ほかの行を挙げない
    """
    fault, = read("waves", "向き (波 を渡す): A(特徴) - 向き").faults
    assert "行目 (" not in fault.sentence


def test_name_only_for_size_is_told() -> None:
    """
    大きさをそろえるためだけに使っている名前は, 渡す値に替えられることを伝え, 替
    えると直す所が無くなる
    """
    fault, = shrunk(SHRUNK).faults
    assert ("image は、「式で使うもの」の 5 行目 (戻す途中) で使っています。"
            "image は大きさをそろえるためだけに使っているので、その行の image を "
            "縮んだ に替えると、縮んだ だけで計算できます。") in fault.sentence
    assert fault.example == ""
    assert shrunk(SHRUNK.replace("0 * image", "0 * 縮んだ")).faults == []


@pytest.mark.parametrize(("given", "call", "takes"), [
    ("image", "E(縮んだ)", "縮んだ"),
    ("image, 強さ", "E(縮んだ, 強さ)", "縮んだ, 強さ"),
    ("image, 強さ", "E(縮んだ, 強さ)", "強さ, 縮んだ")
])
def test_called_model_takes_the_written_value(
    given: str, call: str, takes: str
) -> None:
    """
    モデルの行に image と書いても, 縮んだ を渡して呼べば image は使わない. 雑音を
    取るモデルのように書いた課題でも, 渡す値に替えられることを伝える

    Parameters
    ----------
    given: str
        モデルの行に書いた, 受け取るもの
    call: str
        モデルの呼び出し
    takes: str
        学習の後に渡す名前
    """
    names = ("強さ = 0.4 * uniform_noise(image[:, :1, :1, :1])\n"
             "縮んだ = image / (1 + 強さ)\n"
             f"E: モデル {given} -> image と同じ\n底 = image * 0\n"
             f"当てた = {call}\n戻した = 縮んだ + 当てた + 底")
    fault, = shrunk(names, takes=takes).faults
    shown = takes.replace(", ", "、")
    assert (f"{shown} を渡しても、計算には image も要ります。image は、「式で使うも"
            "の」の 4 行目 (底) で使っています。image は大きさをそろえるためだけに"
            "使っているので、その行の image を 縮んだ に替えると、"
            f"{shown} だけで計算できます。") in fault.sentence
    assert shrunk(
        names.replace("image * 0", "縮んだ * 0"), takes=takes
    ).faults == []


@pytest.mark.parametrize("names", [
    # 値も使っている
    f"{SHRUNK}\nずれ = 戻した - image",
    # 渡す値を求めるのにも使う行
    "白 = 0 * image + 1\n" + SHRUNK.replace(
        "縮んだ = image", "縮んだ = 白 * image"
    ).replace("始め 0 * image", "始め 白"),
    # 大きさの違う値
    SHRUNK.replace("縮んだ = image / (1 + 強さ)",
                   "縮んだ = image[:, :, ::2, ::2] / (1 + 強さ)")
    .replace("画像 1 x 8 x 8 -> 1", "画像 1 x 4 x 4 -> 1")
    .replace("次 縮んだ", "次 縮んだ[:, :, :1, :1]")
])
def test_needed_value_is_not_swapped(names: str) -> None:
    """
    値も使う名前, 渡す値を求めるのにも使う行, 大きさの違う値では, 渡す値に替えると
    は伝えない

    Parameters
    ----------
    names: str
        式で使うもの
    """
    formula = "ずれ" if "ずれ" in names else "戻した"
    fault, = shrunk(names, formula).faults
    assert "計算には image も要ります" in fault.sentence
    assert "替えると" not in fault.sentence


@pytest.mark.parametrize(("line", "message", "example"), [
    # データの列を渡す行は, 渡さなくても同じことができる
    ("結果 (x を渡す): 予測", "「を渡す」を書かなくても、新しいデータに使えます。",
     "結果: 予測"),
    ("結果 (x を渡す、y[:, 0] と並べる): 予測", "新しい x から計算できます。",
     "結果 (y[:, 0] と並べる): 予測"),
    # 途中で計算する値の代わりに, 測った値は渡せない
    ("結果 (予測 を渡す): 予測", "予測 に測った値を渡せません。", "結果: 予測"),
    # 渡さない行に直しても, 新しいデータでは変わらない値
    ("係数 (x を渡す): a", "測った値を渡して計算できません。", ""),
    ("平均 (x を渡す): mean(予測)", "測った値を渡して計算できません。", "")
])
def test_task_without_model_takes_nothing(
    line: str, message: str, example: str
) -> None:
    """
    学習するモデルの無い課題では, 測った値を渡せないことを伝える. 渡さない行に直せば
    新しいデータに使えるときは, その行と, 使うデータの名前を出す

    Parameters
    ----------
    line: str
        使う値の行
    message: str
        伝える文の一部
    example: str
        直した行 (無ければ空)
    """
    task = ("a: 求める 3\n予測 = x @ a", "差: mean((予測 - y[:, 0])^2)")
    data = {"x": [3], "y": [1]}
    fault, = read_compose(*task, data=data, uses=line).faults
    assert message in fault.message and fault.example == example
    assert "「を渡す」を消" in fault.message
    assert ("新しい x から計算できます。" in fault.message) is bool(example)
    if example:
        fixed = read_compose(*task, data=data, uses=example)
        assert fixed.faults == fixed.unfit == []
        assert use_kinds(fixed, data) == {"結果": "data"}


def test_sound_is_taken_without_the_mark() -> None:
    """
    音として聞く決まりは, 測った値を渡さない行に直しても残す
    """
    shape = {"audio": [1, 64], "rec": [1, 64]}
    fault, = read_compose(
        "h: 求める 64\n響いた音 = real(ifft(8 * fft(audio) * fft(h)))",
        "差: mse(響いた音, rec)", data=shape,
        uses="響きを付けた音 (audio を渡す、音 16000 Hz): 響いた音"
    ).faults
    assert fault.example == "響きを付けた音 (音 16000 Hz): 響いた音"


def test_shared_draws_are_told() -> None:
    """
    渡す値を作るときに引いた乱数を, 渡した後の計算でも使うなら, 一緒に渡す行を案
    内する
    """
    names, terms, data, *_ = GUESSED["hidden"]
    names = names.replace("uniform_noise(image)", "uniform(256, 1, 8, 8)")
    reading = read_compose(names, terms, data=data,
                           uses="結果 (隠した を渡す): G(隠した, 印)")
    assert reading.faults == []
    note, = [note for note in reading.notes if note.field == "uses"]
    assert "引き直すと、渡した値と合わなくなります" in note.sentence
    assert note.example == "結果 (隠した, 印 を渡す): G(隠した, 印)"


# 左右に別の楽器を録った音を重ねて分ける課題, 写真を白黒にして色を戻す課題, 2 つの
# 音を重ねて分ける課題の, 式で使うもの, 小さくするもの, データの形, データを入れた
# ときの記録
FILED = {
    "sound": ("重ねた = sum(audio, dim=1, keepdim=True)\n"
              "低い = audio[:, 0:1]\n短い = audio[:, 0:1, ::2]\n"
              "G: モデル 波形 1 x 64 -> 波形 1 x 64", "差: mse(G(重ねた), 低い)",
              {"audio": [2, 64]}, {"audio": {}}),
    "photo": ("白黒 = mean(image, dim=1, keepdim=True)\n波 = fft2(image)\n"
              "G: モデル 画像 1 x 8 x 8 -> 画像 3 x 8 x 8",
              "差: mse(G(白黒), image)", {"image": [3, 8, 8]}, {"image": {}}),
    "pair": ("重ねた = 声 + 曲\nG: モデル 波形 1 x 64 -> 波形 1 x 64",
             "差: mse(G(重ねた), 声)", {"曲": [1, 64], "声": [1, 64]},
             {"曲": {"kind": "audio"}, "声": {"kind": "audio"}})
}


def filed(name: str, uses: str) -> Reading:
    """
    写真か音を入れた課題を読む関数

    Parameters
    ----------
    name: str
        課題の名前 (FILED の鍵)
    uses: str
        学習の後に使う値の行

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    names, terms, data, traits = FILED[name]
    reading = read_compose(names, terms, data=data, traits=traits, uses=uses)

    return reading


@pytest.mark.parametrize(("name", "title", "takes"), [
    ("sound", "重ねた を音のファイルで渡す", {"重ねた": "audio"}),
    ("sound", "重ねた を WAV で渡す、低い と並べる", {"重ねた": "audio"}),
    ("sound", "低い と並べる、重ねた を音で渡す", {"重ねた": "audio"}),
    ("sound", "重ねた を渡す", {"重ねた": None}),
    ("photo", "白黒 を画像のファイルで渡す", {"白黒": "image"}),
    ("photo", "白黒 を写真で渡す", {"白黒": "image"}),
    # 2 つのデータのどちらでも読めるなら, 値を作るのに使った順の初めのもの
    ("pair", "重ねた を音のファイルで渡す", {"重ねた": "曲"}),
    ("pair", "重ねた を 声 と同じ読み方で渡す", {"重ねた": "声"})
])
def test_files_are_read_like_data(name: str, title: str, takes: dict) -> None:
    """
    写真か音のファイルで渡す値には, 読み方を借りるデータの名前が入る

    Parameters
    ----------
    name: str
        課題の名前
    title: str
        使う値の名前の後の, 括弧の中
    takes: dict
        ML-Found に渡す名前の組
    """
    call = f"G({'白黒' if name == 'photo' else '重ねた'})"
    reading = filed(name, f"結果 ({title}): {call}")
    assert [fault.sentence for fault in reading.faults] == []
    assert reading.notes == []
    config = compose_config(reading)["uses"]["結果"]
    assert config["takes"] == takes and "lent" not in config


@pytest.mark.parametrize(("name", "use", "fixed"), [
    ("sound", "結果: G(重ねた)", "結果 (重ねた を音のファイルで渡す): G(重ねた)"),
    ("photo", "結果: G(白黒)", "結果 (白黒 を画像のファイルで渡す): G(白黒)")
])
def test_files_are_recommended(name: str, use: str, fixed: str) -> None:
    """
    写真か音のデータと同じ読み方で渡せる値は, 案内も候補もファイルで渡す行にする

    Parameters
    ----------
    name: str
        課題の名前
    use: str
        渡す名前を書いていない行
    fixed: str
        案内する行
    """
    reading = filed(name, use)
    note, = [note for note in reading.notes if note.field == "uses"]
    assert note.example == fixed
    assert "配列で渡すなら" in note.sentence
    assert filed(name, fixed).notes == []
    samples = use_samples(reading, *FILED[name][2:])
    assert "のファイルで渡す" in samples[-1]["write"]
    assert filed(name, samples[-1]["write"]).faults == []


@pytest.mark.parametrize(("name", "line", "part", "fixed"), [
    ("sound", "結果 (重ねた を画像で渡す): G(重ねた)", "画像のデータが無い",
     "結果 (重ねた を渡す): G(重ねた)"),
    ("sound", "結果 (重ねた を 低い と同じ読み方で渡す): G(重ねた)",
     "「低い」は写真や音のデータの名前ではない",
     "結果 (重ねた を渡す): G(重ねた)"),
    ("sound", "結果 (短い を音で渡す): 2 * 短い", "短い は 1 x 32",
     "結果 (短い を渡す): 2 * 短い"),
    ("photo", "結果 (波 を画像で渡す): abs(波)", "波 は複素数なので",
     "結果 (波 を渡す): abs(波)"),
    ("pair", "結果 (重ねた, 声 を音で渡す): G(重ねた) - 声",
     "ファイルで渡せる値は 1 つだけ",
     "結果 (重ねた, 声 を渡す): G(重ねた) - 声")
])
def test_unreadable_files_are_told(
    name: str, line: str, part: str, fixed: str
) -> None:
    """
    ファイルでは渡せない値には, 理由と, 配列で渡す行を伝える

    Parameters
    ----------
    name: str
        課題の名前
    line: str
        学習の後に使う値の行
    part: str
        伝える文の一部
    fixed: str
        配列か表で渡す行
    """
    fault, = filed(name, line).faults
    assert fault.field == "uses" and part in fault.sentence
    assert fault.example == fixed and filed(name, fixed).faults == []
