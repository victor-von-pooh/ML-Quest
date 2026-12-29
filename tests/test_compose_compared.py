# 学習の後に使う値の中で, 渡した件どうしを比べている計算を画面の問いで断り, 組にし
# た 2 つを比べる式か, 比べる前の値に書き直す行を出すことを確かめるテスト
import pytest

from ml_quest.compose import Reading, read_compose

# 2 つの表の, 組になる行の特徴を近づける課題
VALUES = {
    "za": "P(h) / norm(P(h), dim=1, keepdim=True)",
    "zb": "Q(g) / norm(Q(g), dim=1, keepdim=True)",
    "S": "za @ transpose(zb) / 0.1"
}
NAMES = "\n".join(["P: モデル h -> 8", "Q: モデル g -> 8", *(
    f"{name} = {text}" for name, text in VALUES.items()
)])
TERM = "mean(logsumexp(S, dim=1) - sum(za * zb, dim=1) / 0.1)"
DATA = {"h": [6], "g": [5], "重さ": [1]}

# 使う値の式と, 直した式 (1 行に書けなければ空)
COMPARED = [
    ("S", "sum(za * zb, dim=1) / 0.1"),
    ("exp(-dist(za, zb)^2 / 2)", "exp(-norm(za - zb, dim=1)^2 / 2)"),
    ("einsum('id,jd->ij', za, zb)", "sum(za * zb, dim=1)"),
    # 相手の間で選ぶか割合にする計算は, 1 件では相手がいないので外す
    ("softmax(S, dim=1)", "sum(za * zb, dim=1) / 0.1"),
    ("argsort(-S, dim=1)", "sum(za * zb, dim=1) / 0.1"),
    ("S[:, 0]", "sum(za * zb, dim=1) / 0.1"),
    # 符号は, 並べる向きを決めているだけの argsort のほかでは残す
    ("max(-S, dim=1)", "-(sum(za * zb, dim=1) / 0.1)"),
    ("-max(-S, dim=1)", "sum(za * zb, dim=1) / 0.1"),
    ("softmax(-dist(za, zb), dim=1)", "-norm(za - zb, dim=1)"),
    ("softmax(-dist(za, zb) / 0.1, dim=1)", "-norm(za - zb, dim=1) / 0.1"),
    # 同じ値どうしを比べる式は, 比べる前の値にする
    ("za @ transpose(za)", "za"), ("dist(重さ)", "重さ"),
    ("S * (重さ > 0)", ""), ("S + transpose(S)", "")
]

# 件の間で並べ替えるか, 足し合わせるか, 決まった件を選ぶ式
MIXED = ["argsort(P(h), dim=0)", "softmax(za[:, 0])", "cumsum(za, dim=0)",
         "za - roll(za, 1, dim=0)", "za @ (transpose(za) @ zb)",
         "za - za[:1]", "za - za[0]", "za[2:5]", "za[1:]"]

# 1 件だけでも同じ答えになる式
ALONE = ["sum(S * eye(件数), dim=1)", "sort(za, dim=1)", "softmax(za)",
         "za[:, 0]", "za[:, :1]", "za[:8]", "za - roll(za, 1, dim=1)"]


def used(formula: str, more: str = "") -> Reading:
    """
    学習の後に使う値に式を書いた課題を読む関数

    Parameters
    ----------
    formula: str
        使う値の式
    more: str = ""
        並べて見せる値の式

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    title = f"近さ ({more} と並べる)" if more else "近さ"
    reading = read_compose(NAMES, f"近づける: {TERM}", "",
                           uses=f"{title}: {formula}", data=DATA)

    return reading


@pytest.mark.parametrize(("formula", "fixed"), COMPARED)
def test_compared_rows_are_told(formula: str, fixed: str) -> None:
    """
    件どうしを比べる値は断り, 直した行を出す. 直した行なら, 直す所が無くなる
    """
    fault, = used(formula).faults
    assert "渡した全ての件どうしを比べる値なので、1 件だけを渡す" in (
        fault.message
    )
    assert fault.example == (f"近さ: {fixed}" if fixed else "")
    if fixed:
        again = used(fixed)
        assert again.faults == [] and again.notes == []
    else:
        assert "比べる前の「za」と「zb」を、使う値の行に 1 つずつ" in (
            fault.message
        )


def test_compared_value_beside_is_told() -> None:
    """
    並べて見せる値が件どうしを比べていても, 書き出す前に伝える
    """
    fault, = used("za", "S").faults
    assert "「za @ transpose(zb)」は、渡した全ての件どうし" in fault.message
    assert fault.example == ""


@pytest.mark.parametrize("formula", MIXED)
def test_mixed_rows_are_told(formula: str) -> None:
    """
    件の間で並べ替える計算や, 決まった件を引く計算は, 外すように伝える
    """
    fault, = used(formula).faults
    assert "ほかの件の値も使って計算するので、1 件だけを渡す推論の段階では" in (
        fault.message
    )


@pytest.mark.parametrize("formula", ALONE)
def test_rows_calculated_alone_are_free(formula: str) -> None:
    """
    1 件の中だけの計算は断らない
    """
    assert used(formula).faults == []


def test_told_formulas_are_stopped_by_training() -> None:
    """
    断る式は, 学習の始めに止まる式と同じ. 直した式と断らない式なら, 学習を始めら
    れる
    """
    found = pytest.importorskip("ml_found.compose")
    torch = pytest.importorskip("torch")
    draws = torch.Generator().manual_seed(0)
    tensors = {split: {
        name: torch.randn(count, *shape, generator=draws)
        for name, shape in DATA.items()
    } for split, count in (("train", 12), ("valid", 6), ("test", 6))}

    # 始めの重みによっては, 一番近い相手が自分自身になって止まらない式がある (種が
    # 0 のときなど) ので, どの式も止まる重みにする
    torch.manual_seed(1)
    nets = {"P": torch.nn.Linear(6, 8), "Q": torch.nn.Linear(5, 8)}

    def stopped(formula: str) -> bool:
        errors = found.definition_errors({
            "models": {"P": {}, "Q": {}}, "values": VALUES,
            "terms": {"近づける": {"formula": TERM}},
            "uses": {"近さ": {"formula": formula, "beside": []}}
        }, nets, tensors=tensors)

        return bool(errors)

    refused = [*MIXED, *(formula for formula, _ in COMPARED)]
    allowed = [*ALONE, *(fixed for _, fixed in COMPARED if fixed)]
    assert [text for text in refused if not stopped(text)] == []
    assert [text for text in allowed if stopped(text)] == []
