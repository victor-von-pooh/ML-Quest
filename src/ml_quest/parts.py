import copy
from typing import Any, Optional, Union

from ml_quest.form import COMPOSE, OWN
from ml_quest.questions import KINDS_WITHOUT_DECISION

# 段が 2 つ以上の問題で, 段の中に置く項目 (段が 1 つなら上に置く)
PART_SECTIONS = ("data", "information", "project")

# 問題の設定の中の, テーマの問いと評価の写しの場所 (theme.py が読み書きする)
THEME_KEY = "theme"

# 帰着の 6 項目の場所 (reduction.py が読み書きする)
REDUCTION_KEY = "reduction"

# 2 つ以上の段がある問題で, 取り出した段の値で上書きしない場所 (ml は中の
# 項目ごとに戻す)
WHOLE_KEYS = ("ml", THEME_KEY, REDUCTION_KEY)

# 最後の段でない段の取り出しで除く, 最終の答えだけに要る項目
FINAL_ONLY = ("current", "basis")

# 最後でない段の比べる相手を書く, 段の中の項目 (取り出すと action.current)
PART_CURRENT = "current"

# 段のつなぎを書く, 段の中の項目 (前の段の出力の列をこの段の列に入れる from
# と, 表の列に限らずほかの段から受け取るもの uses)
PART_LINKS = ("from", "uses")

# 段の名前の無い段に付ける名前の形
DEFAULT_NAME = "{number} 段目"

# 表の列を入力にする予測の, 正解の種類 (ほかの種類のテンプレートは, 画像や文などの
# 中身を入力にする)
COLUMN_INPUT_KINDS = ("column", "anomaly", "demand")


def parts_of(problem: Any) -> list:
    """
    役割の並び (段) を返す関数

    Parameters
    ----------
    problem: Any
        問題の設定

    Returns
    ----------
    parts: list
        ml.parts (並びでなければ空の並び)
    """
    # 手で崩した値は空
    ml = problem.get("ml") if isinstance(problem, dict) else None
    parts = ml.get("parts") if isinstance(ml, dict) else None
    parts = parts if isinstance(parts, list) else []

    return parts


def is_chained(problem: Any) -> bool:
    """
    段が 2 つ以上の問題かを返す関数

    Parameters
    ----------
    problem: Any
        問題の設定

    Returns
    ----------
    chained: bool
        役割の並びが 2 つ以上なら True
    """
    # 並びの数だけを見る (形は確認が見る)
    chained = len(parts_of(problem)) > 1

    return chained


def part_name(problem: Any, index: int) -> str:
    """
    段の名前を返す関数

    Parameters
    ----------
    problem: Any
        問題の設定
    index: int
        段の番号

    Returns
    ----------
    name: str
        段の名前 (無ければ「1 段目」などの名前)
    """
    # 文字でない名前は番号から
    part = parts_of(problem)[index]
    value = part.get("id") if isinstance(part, dict) else None
    name = (value.strip() if isinstance(value, str) and value.strip()
            else DEFAULT_NAME.format(number=index + 1))

    return name


def part_index(problem: Any, part: Union[str, int]) -> int:
    """
    段の名前か番号から, 段の番号を返す関数

    Parameters
    ----------
    problem: Any
        問題の設定
    part: Union[str, int]
        段の名前か番号

    Returns
    ----------
    index: int
        段の番号

    Raises
    ----------
    ValueError
        その段が無い場合
    """
    # 番号は並びの中, 名前は前後の空白を除いて同じもの
    count = len(parts_of(problem))
    if isinstance(part, int) and not isinstance(part, bool):
        if 0 <= part < count:
            return part
        raise ValueError(f"{part} 番の段はありません。")
    names = [part_name(problem, index) for index in range(count)]
    name = part.strip() if isinstance(part, str) else part
    if name not in names:
        raise ValueError(f"「{part}」という段はありません。")
    index = names.index(name)

    return index


def is_final(problem: Any, index: int) -> bool:
    """
    最後の段かを返す関数

    Parameters
    ----------
    problem: Any
        問題の設定
    index: int
        段の番号

    Returns
    ----------
    final: bool
        並びの最後なら True
    """
    # 最終の答えは最後の段から決める
    final = index == len(parts_of(problem)) - 1

    return final


def part_problem(problem: dict, part: Union[str, int]) -> dict:
    """
    1 つの段だけを持つ問題の設定を返す関数

    段の中の data, information, project を上へ出し, つなぎを除く.
    最後の段でなければ意思決定を「意思決定しない」にし, 段の比べる相手
    (current) を action.current に置く. 元は変えない

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3)
    part: Union[str, int]
        段の名前か番号

    Returns
    ----------
    projected: dict
        段が 1 つの問題の設定 (段が 1 つの問題はコピー)

    Raises
    ----------
    ValueError
        その段が無い場合
    """
    # 段が 1 つの問題はコピー (役割がまだ無ければ 0 番だけを受け付ける)
    if not parts_of(problem) and part == 0:
        projected = copy.deepcopy(problem)
        return projected
    index = part_index(problem, part)
    if not is_chained(problem):
        projected = copy.deepcopy(problem)
        return projected

    # 段の答えを 1 つ目に, 段の中の項目を上へ
    projected = copy.deepcopy(problem)
    chosen = copy.deepcopy(parts_of(problem)[index])
    if not isinstance(chosen, dict):
        chosen = {}
    for key in PART_LINKS:
        chosen.pop(key, None)
    current = chosen.pop(PART_CURRENT, None)
    for key in PART_SECTIONS:
        projected.pop(key, None)
        if key in chosen:
            projected[key] = chosen.pop(key)
    projected["ml"]["parts"] = [chosen]

    # 前の段からつないだ列はこの段の予測の時点で分かる列 (推論では前の段の
    # 予測を受け取る). 画面で選び直させないように, ここで足す
    linked = linked_columns(problem, index)
    information = projected.setdefault("information", {}) if linked else None
    if isinstance(information, dict):
        given = information.get("known")
        known = list(given) if isinstance(given, list) else []
        information["known"] = known + [name for name in linked
                                        if name not in known]

    # 最終の答えの段の名前は除き, 最後の段でなければ意思決定しない (比べる
    # 相手は段の答え)
    action = projected.get("action")
    if not is_final(problem, index) and current is not None and not (
        isinstance(action, dict)
    ):
        action = projected["action"] = {}
    if isinstance(action, dict):
        action.pop("part", None)
        if not is_final(problem, index):
            action["decision"] = {"type": "none"}
            for key in FINAL_ONLY:
                action.pop(key, None)
            if current is not None:
                action["current"] = current
    guard = (projected.get("issue") or {}).get("guard") if isinstance(
        projected.get("issue"), dict
    ) else None
    if isinstance(guard, dict) and not is_final(problem, index):
        guard.pop("counted", None)

    # テーマの評価は最終の答えを測るものなので, 途中の段には渡さない
    if not is_final(problem, index):
        projected.pop(THEME_KEY, None)

    return projected


def merge_part(
    problem: dict, part: Union[str, int], projected: dict
) -> dict:
    """
    part_problem で取り出した段を, 元の問題の設定に戻す関数

    最後でない段では, action.current を段の比べる相手 (current) に戻す.
    元は変えない

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3)
    part: Union[str, int]
        段の名前か番号
    projected: dict
        取り出して答えや反映をした, 段が 1 つの問題の設定

    Returns
    ----------
    merged: dict
        戻した問題の設定 (段が 1 つの問題は projected のコピー)

    Raises
    ----------
    ValueError
        その段が無い場合
    """
    # 段が 1 つの問題はそのまま
    # (テーマの写しは段の答えでないので, 元の問題のものを残す)
    index = part_index(problem, part)
    if not is_chained(problem):
        merged = copy.deepcopy(projected)
        merged.pop(THEME_KEY, None)
        if THEME_KEY in problem:
            merged[THEME_KEY] = copy.deepcopy(problem[THEME_KEY])
        return merged

    # 段の答えと段の中の項目 (つなぎと段の名前は元のまま)
    merged = copy.deepcopy(problem)
    original = parts_of(problem)[index]
    chosen = copy.deepcopy(parts_of(projected)[0]) if parts_of(
        projected
    ) else {}
    for key in ("id", *PART_LINKS):
        chosen.pop(key, None)
        if isinstance(original, dict) and key in original:
            chosen[key] = copy.deepcopy(original[key])
    for key in PART_SECTIONS:
        if key in projected:
            chosen[key] = copy.deepcopy(projected[key])
    drop_linked_known(chosen, original, linked_columns(problem, index))
    # 段の比べる相手は最後でない段なら action.current から (最後の段は元の
    # まま. 確認が通知する)
    chosen.pop(PART_CURRENT, None)
    if is_final(problem, index):
        source = original
    else:
        source = projected.get("action")
    current = source.get(PART_CURRENT) if isinstance(source, dict) else None
    if current is not None:
        chosen[PART_CURRENT] = copy.deepcopy(current)
    ordered = {key: chosen[key] for key in ("id", *PART_LINKS)
               if key in chosen}
    merged["ml"]["parts"][index] = {**ordered, **chosen}

    # 課題に 1 つの答えは最後の段からだけ (最終の答えの段の名前は元のまま)
    if is_final(problem, index):
        for key, value in projected.items():
            if key in PART_SECTIONS or key in WHOLE_KEYS:
                continue
            merged[key] = copy.deepcopy(value)
        for key in [key for key in merged if key not in projected
                    and key not in PART_SECTIONS
                    and key not in WHOLE_KEYS]:
            merged.pop(key)
        for key, value in projected.get("ml", {}).items():
            if key != "parts":
                merged["ml"][key] = copy.deepcopy(value)
        for key in [key for key in merged["ml"]
                    if key != "parts" and key not in projected.get("ml", {})]:
            merged["ml"].pop(key)
        stage = get_part(problem)
        if stage is not None:
            merged.setdefault("action", {})["part"] = stage

    return merged


def is_own_part(problem: Any, index: int) -> bool:
    """
    段のテンプレートが「合うテンプレートは無い」かを返す関数

    Parameters
    ----------
    problem: Any
        問題の設定
    index: int
        段の番号

    Returns
    ----------
    own: bool
        合うテンプレートが無いと答えた段か
    """
    # 段の中の役割の答え
    part = parts_of(problem)[index]
    own = isinstance(part, dict) and part.get("role") == OWN

    return own


def lacks_columns(problem: Any, index: int) -> bool:
    """
    後ろの段へ渡せる出力の列を持たないと決まった段かを返す関数

    Parameters
    ----------
    problem: Any
        問題の設定
    index: int
        段の番号

    Returns
    ----------
    lacks: bool
        合うテンプレートが無いと答えたか, 表の列の予測でないテンプレート (画像の生成,
        効果の見積もりなど) に決めた段か. テンプレートか正解の種類をまだ決めて
        いない段は偽
    """
    # 正解の種類で分かれるのは予測だけ
    part = parts_of(problem)[index]
    role = part.get("role") if isinstance(part, dict) else None
    target = part.get("target") if isinstance(part, dict) else None
    kind = target.get("kind") if isinstance(target, dict) else None
    lacks = bool(role) and (role != "predict" or kind not in (None, "column"))

    return lacks


def takes_no_columns(problem: Any, index: int) -> bool:
    """
    表の列を入力にしないテンプレートに決めた段かを返す関数

    Parameters
    ----------
    problem: Any
        問題の設定
    index: int
        段の番号

    Returns
    ----------
    lacks: bool
        生成か行動のテンプレートか, 式で組み立てる段か, 自分で行動を選ぶ方策を学ぶ
        段か, 正解が画像や文などの予測のテンプレートに決めた段か. 前の段の出力の列
        を入れる所が無い
    """
    # 正解の種類で分かれるのは予測だけ. 方策は環境とのやり取りで学び, 表の列は
    # 読まない
    part = parts_of(problem)[index]
    role = part.get("role") if isinstance(part, dict) else None
    target = part.get("target") if isinstance(part, dict) else None
    kind = target.get("kind") if isinstance(target, dict) else None
    lacks = (
        role in ("generate", "act", COMPOSE)
        or (role == "effect" and part.get("autonomous") is True)
        or (role == "predict" and kind not in (None, *COLUMN_INPUT_KINDS))
    )

    return lacks


def passes_any(problem: Any) -> bool:
    """
    段の間で, 表の列に限らず何でも渡せる問題かを返す関数

    Parameters
    ----------
    problem: Any
        問題の設定

    Returns
    ----------
    passes: bool
        合うテンプレートの無い段があるか, 後ろに段があるのに出力の列を持たない段が
        あるか, 前に段があるのに表の列を入力にしない段があるか, ほかの段から
        受け取るもの (uses) を書いた段があるか
    """
    # 表の列を予測する段だけをつないだ問題は, 学習のスクリプトが読む列の
    # つなぎだけ
    parts = parts_of(problem)
    passes = any(
        is_own_part(problem, index)
        or (index < len(parts) - 1 and lacks_columns(problem, index))
        or (index > 0 and takes_no_columns(problem, index))
        or (isinstance(parts[index], dict) and bool(parts[index].get("uses")))
        for index in range(len(parts))
    )

    return passes


def must_join(problem: Any) -> bool:
    """
    前の段の出力を, 後ろの段で必ず使う課題かを返す関数

    Parameters
    ----------
    problem: Any
        問題の設定

    Returns
    ----------
    joined: bool
        出力を使って何かを決める課題か, 課題の種類を答えていない問題か (段が
        切れると, 決めることに届かない). 作る課題と知る課題では, 段ごとに
        別の出力を並べて学んでよい
    """
    issue = problem.get("issue") if isinstance(problem, dict) else None
    kind = issue.get("kind") if isinstance(issue, dict) else None
    joined = kind not in KINDS_WITHOUT_DECISION

    return joined


def is_undecided_part(problem: Any, index: int) -> bool:
    """
    テンプレートをまだ決めていない段かを返す関数

    Parameters
    ----------
    problem: Any
        問題の設定
    index: int
        段の番号

    Returns
    ----------
    undecided: bool
        役割の答えが空か
    """
    part = parts_of(problem)[index]
    undecided = isinstance(part, dict) and not part.get("role")

    return undecided


def links_of(problem: Any, index: int, name: str) -> list[dict]:
    """
    段のつなぎの答えのうち, 読めるものを返す関数

    Parameters
    ----------
    problem: Any
        問題の設定
    index: int
        段の番号
    name: str
        つなぎの種類 (from か uses)

    Returns
    ----------
    links: list[dict]
        辞書の並び (答えが無いか, 手で崩れて並びでなければ空). 合うテンプレートの
        無い段と, 表の列を入力にしないテンプレートの段は, 前の段の出力を入れる列が
        無いので, その段の from は残っていても除く. 出力の列を持たない段を
        指す from も除く (列を予測するテンプレートに戻せば読む)
    """
    # 読まない答えも消さずに残し, テンプレートを選び直せば戻る形
    part = parts_of(problem)[index]
    given = part.get(name) if isinstance(part, dict) else None
    if not isinstance(given, list) or (
        name == "from" and (
            is_own_part(problem, index) or takes_no_columns(problem, index)
        )
    ):
        return []
    links = [link for link in given if isinstance(link, dict)]
    if name == "from":
        lacking = [part_name(problem, other)
                   for other in range(len(parts_of(problem)))
                   if lacks_columns(problem, other)]
        links = [link for link in links
                 if str(link.get("part")).strip() not in lacking]

    return links


def links_columns(problem: Any, index: int) -> bool:
    """
    段で, 前の段の出力の列とのつなぎ (from) を問うかを返す関数

    Parameters
    ----------
    problem: Any
        問題の設定
    index: int
        段の番号

    Returns
    ----------
    linked: bool
        つなぎを問うなら真. 対象は 2 段目からの, 表の列を入力にするテンプレートの
        段と, テンプレートをまだ決めていない段. 何でも渡せる問題と, この段か後ろの
        段のテンプレートをまだ決めていないときは, 前の段に出力の列があるか, つなぎの
        答えが残っている段に限る
    """
    # テンプレートの無い段と, 列を入力にしないテンプレートの段は列でなく受け取るもの
    # (uses) で答える
    if (
        index == 0 or is_own_part(problem, index)
        or takes_no_columns(problem, index)
    ):
        return False

    # 前の段を替えて合わなくなったつなぎは, 直せるように問い続ける. つなげる列が
    # 無いのに必須で問うと, テンプレートを決める前の段で止まる
    linked = bool(link_choices(problem, index)
                  or links_of(problem, index, "from")) or not (
        passes_any(problem)
        or any(is_undecided_part(problem, later)
               for later in range(index, len(parts_of(problem))))
    )

    return linked


def linked_columns(problem: Any, index: int) -> list[str]:
    """
    段のつなぎで, 前の段の出力を入れるこの段の列を返す関数

    この段で予測する列と, この段の使える列 (答えてあれば) に無い列は除く
    (どちらも確認がつなぎの error にする). 1 段目のつなぎは見ない (前の段が
    無いので, 確認が error にする)

    Parameters
    ----------
    problem: Any
        問題の設定
    index: int
        段の番号

    Returns
    ----------
    columns: list[str]
        入力の列 (前後の空白を除き, 重ならない. つなぎが無ければ空)
    """
    # 手で崩したつなぎと列の名前は除く
    part = parts_of(problem)[index]
    links = links_of(problem, index, "from") if index else []
    information = part.get("information") if isinstance(part, dict) else None
    given = (information.get("columns") if isinstance(information, dict)
             else None)
    usable = given if isinstance(given, list) and given else None
    own = part_outputs(problem, index)
    columns: list[str] = []
    for link in links:
        name = link.get("column")
        if not isinstance(name, str) or not name.strip():
            continue
        name = name.strip()
        if name in own or name in columns or (
            usable is not None and name not in usable
        ):
            continue
        columns.append(name)

    return columns


def drop_linked_known(chosen: dict, original: Any, linked: list[str]) -> None:
    """
    part_problem が分かる列に足したつなぎの列を, 戻す段の答えから除く関数

    元の段の分かる列に初めからあった列は残す (つなぎを消した後も, ユーザーが
    選んだ答えとして残るように). chosen を書き換える

    Parameters
    ----------
    chosen: dict
        戻す段の答え
    original: Any
        元の段の答え
    linked: list[str]
        つなぎの列 (linked_columns)

    Returns
    ----------
    None
    """
    # つなぎが無いか, 分かる列が並びでなければそのまま
    information = chosen.get("information")
    if not linked or not isinstance(information, dict) or not isinstance(
        information.get("known"), list
    ):
        return
    before = original.get("information") if isinstance(
        original, dict
    ) else None
    had = isinstance(before, dict) and "known" in before
    kept = before.get("known") if had and isinstance(before, dict) else None
    kept = kept if isinstance(kept, list) else []
    known = [name for name in information["known"]
             if name not in linked or name in kept]

    # 元に無かった項目は空になれば作らない
    if known or had:
        information["known"] = known
    else:
        information.pop("known")
    if not information and not (isinstance(original, dict)
                                and "information" in original):
        chosen.pop("information")


def get_part(problem: dict) -> Optional[Any]:
    """
    最終の答えを決める段の名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    name: Optional[Any]
        action.part (無ければ None)
    """
    # 手で崩した値もそのまま (確認が見る)
    action = problem.get("action")
    name = action.get("part") if isinstance(action, dict) else None

    return name


def add_part(problem: dict, name: str) -> dict:
    """
    最後に段を足した問題の設定を返す関数

    段が 1 つから 2 つになるときは, 上の data, information, project を
    1 段目の中へ移す. 元は変えない

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3. 機械学習の役割が 1 つ以上ある)
    name: str
        足す段の名前

    Returns
    ----------
    updated: dict
        段を足した問題の設定

    Raises
    ----------
    ValueError
        名前が空か, 既にある名前の場合と, 役割がまだ無い場合
    """
    # 名前の確認 (空白は名前を替えるときと同じくそろえる)
    name = " ".join(name.split()) if isinstance(name, str) else ""
    if not name:
        raise ValueError("段の名前を書いてください。")
    count = len(parts_of(problem))
    if count == 0:
        raise ValueError(
            "「何が手元に残れば、次に進めますか」に答えてから段を足してくだ"
            "さい。"
        )
    if name in [part_name(problem, index) for index in range(count)]:
        raise ValueError(f"「{name}」という段は既にあります。")

    # 1 つから 2 つになるなら上の項目を 1 段目へ, 名前の無い段に名前
    updated = copy.deepcopy(problem)
    parts = updated["ml"]["parts"]
    if count == 1:
        first = parts[0] if isinstance(parts[0], dict) else {}
        for key in PART_SECTIONS:
            if key in updated:
                first[key] = updated.pop(key)
        parts[0] = first
    for index, part in enumerate(parts):
        if isinstance(part, dict) and not (
            isinstance(part.get("id"), str) and part["id"].strip()
        ):
            parts[index] = {"id": part_name(problem, index), **{
                key: value for key, value in part.items() if key != "id"
            }}
    parts.append({"id": name})

    return updated


def remove_part(problem: dict, part: Union[str, int]) -> dict:
    """
    段を消した問題の設定を返す関数

    消した段を指すつなぎも消す. 最後になった段の比べる相手 (current) は,
    action.current が空ならそこへ移し, 空でなければ消す. 段が 1 つに戻る
    ときは, 段の中の data, information, project を上へ戻し, action.part と
    つなぎを消す. 元は変えない

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3)
    part: Union[str, int]
        段の名前か番号

    Returns
    ----------
    updated: dict
        段を消した問題の設定

    Raises
    ----------
    ValueError
        その段が無い場合と, 段が 1 つしか無い場合
    """
    # 1 つしか無い段は消さない (機械学習を使わないなら ml.use で答える)
    index = part_index(problem, part)
    if not is_chained(problem):
        raise ValueError("段が 1 つしか無いので消せません。")
    name = part_name(problem, index)
    updated = copy.deepcopy(problem)
    parts = updated["ml"]["parts"]
    parts.pop(index)

    # 消した段を指すつなぎと, 最終の答えの段の名前
    for item in parts:
        for key in PART_LINKS:
            links = item.get(key) if isinstance(item, dict) else None
            if not isinstance(links, list):
                continue
            kept = [link for link in links if not (
                isinstance(link, dict) and link.get("part") == name
            )]
            if kept:
                item[key] = kept
            else:
                item.pop(key)
    action = updated.get("action")
    if isinstance(action, dict) and action.get("part") == name:
        action.pop("part")

    # 最後になった段の比べる相手は, 今のやり方が空ならそこへ (最後の段の比べ
    # る相手は action.current に書く)
    last = parts[-1]
    current = last.pop(PART_CURRENT, None) if isinstance(last, dict) else None
    if current is not None and not (
        isinstance(action, dict) and action.get("current") is not None
    ):
        if not isinstance(action, dict):
            action = updated["action"] = {}
        action["current"] = current

    # 1 つに戻るなら段の中の項目を上へ
    if len(parts) == 1 and isinstance(parts[0], dict):
        for key in PART_SECTIONS:
            if key in parts[0]:
                updated[key] = parts[0].pop(key)
        for key in PART_LINKS:
            parts[0].pop(key, None)
        if parts[0].get("id") == DEFAULT_NAME.format(number=1):
            parts[0].pop("id")
        if isinstance(action, dict):
            action.pop("part", None)

    return updated


def require_single(problem: Any, purpose: str) -> None:
    """
    段が 2 つ以上の問題なら止める関数

    Parameters
    ----------
    problem: Any
        問題の設定
    purpose: str
        何をしようとしたか (エラーの文に使う)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        段が 2 つ以上の場合 (黙って 1 段目だけを読まないように)
    """
    # 段ごとに取り出してから渡す
    if is_chained(problem):
        raise ValueError(
            f"この問題は段に分けてあります。{purpose}は段ごとにするので、"
            "part_problem で段を選んでから渡してください。"
        )


def part_key(index: int, key: str) -> str:
    """
    段が 1 つの問題での項目の場所を, 段に分けた問題での場所にする関数

    Parameters
    ----------
    index: int
        段の番号
    key: str
        段が 1 つの問題での場所 (ml.parts.0.task, information.known など)

    Returns
    ----------
    moved: str
        段の場所 (ml.parts.<番号>.task, ml.parts.<番号>.information.known.
        段の項目でなければそのまま)
    """
    # 役割の答えと, 段の中に置く項目
    moved = key
    if key == "ml.parts.0" or key.startswith("ml.parts.0."):
        moved = f"ml.parts.{index}{key[len('ml.parts.0'):]}"
    elif key.split(".")[0] in PART_SECTIONS:
        moved = f"ml.parts.{index}.{key}"

    return moved


def chained_key(problem: Any, index: int, key: str) -> str:
    """
    段を取り出した問題での項目の場所を, 段に分けた問題での場所にする関数

    part_key に加えて, 最後でない段の action.current を段の比べる相手に
    する

    Parameters
    ----------
    problem: Any
        段に分けた問題の設定
    index: int
        段の番号
    key: str
        part_problem で取り出した問題での場所

    Returns
    ----------
    moved: str
        段に分けた問題での場所 (最後でない段の action.current は
        ml.parts.<番号>.current)
    """
    # 最後でない段の今のやり方は段の比べる相手 (最後の段は課題に 1 つ)
    if key == "action.current" and not is_final(problem, index):
        moved = f"ml.parts.{index}.{PART_CURRENT}"
        return moved
    moved = part_key(index, key)

    return moved


def local_key(key: str) -> tuple[Optional[int], str]:
    """
    段に分けた問題での項目の場所を, 段の番号と段の中の場所に分ける関数

    Parameters
    ----------
    key: str
        段に分けた問題での場所

    Returns
    ----------
    index: Optional[int]
        段の番号 (段の項目でなければ None)
    local: str
        段が 1 つの問題での場所 (段の比べる相手は action.current. 段の
        項目でなければそのまま)
    """
    # ml.parts.<番号>.<残り>. 残りが段の中に置く項目なら上へ, 段の比べる
    # 相手なら取り出した段の action.current
    pieces = key.split(".")
    if len(pieces) < 3 or pieces[:2] != ["ml", "parts"] or not (
        pieces[2].isdigit()
    ):
        return None, key
    index = int(pieces[2])
    rest = pieces[3:]
    if rest and rest[0] in PART_SECTIONS:
        local = ".".join(rest)
    elif rest == [PART_CURRENT]:
        local = "action.current"
    else:
        local = ".".join(["ml", "parts", "0", *rest])

    return index, local


def part_outputs(problem: Any, index: int) -> list[str]:
    """
    段の出力の列を返す関数

    Parameters
    ----------
    problem: Any
        問題の設定
    index: int
        段の番号

    Returns
    ----------
    outputs: list[str]
        目的変数とまとめて予測する列 (target.column と target.extra.
        文字でない値は除く). 出力の列を持たない段は前に選んだテンプレートの答え
        が残っていても空
    """
    # 列の名前の決まる出力 (列の予測) だけ
    if lacks_columns(problem, index):
        return []
    part = parts_of(problem)[index]
    target = part.get("target") if isinstance(part, dict) else None
    target = target if isinstance(target, dict) else {}
    extra = target.get("extra")
    names = [target.get("column"),
             *(extra if isinstance(extra, list) else [])]
    outputs = []
    for name in names:
        if isinstance(name, str) and name.strip() and name not in outputs:
            outputs.append(name)

    return outputs


def link_choices(problem: Any, index: int) -> list[dict]:
    """
    段のつなぎに選べる, 前の段の出力の列を返す関数

    Parameters
    ----------
    problem: Any
        問題の設定
    index: int
        段の番号

    Returns
    ----------
    choices: list[dict]
        前の段の名前 part と出力の列 output の並び (段の順)
    """
    # 前の段ごとの出力の列
    choices = [{"part": part_name(problem, earlier), "output": output}
               for earlier in range(index)
               for output in part_outputs(problem, earlier)]

    return choices
