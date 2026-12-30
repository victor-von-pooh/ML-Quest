# 役割「式で組み立てる」の, 読んだ行の突き合わせ. 式に出てくる名前, モデルの
# 呼び方, 学ぶものと小さくするもののつながりを確かめ, 直した行の例を作る.
# 画面が書いた行をその場で確かめるので, PyTorch を読まない
import ast
import itertools
import re
from collections import Counter
from dataclasses import replace
from typing import Iterable, Mapping, Optional

from ml_quest.compose_begin import (
    begins_from_data, begun_names, given_reason
)
from ml_quest.compose_blurs import check_widths
from ml_quest.compose_chosen import chosen_message
from ml_quest.compose_clouds import note_clouds
from ml_quest.compose_columns import is_unclear_axis, unclear_mark
from ml_quest.compose_complex import check_complex
from ml_quest.compose_counts import (
    alike_message, counted_message, counting, later_names
)
from ml_quest.compose_fields import note_fields
from ml_quest.compose_files import file_text
from ml_quest.compose_fit import (
    crossed_lines, empty_slices, misfits, outer_rows
)
from ml_quest.compose_follow import follow_fault, follow_misfits
from ml_quest.compose_fourier import fourier_notes
from ml_quest.compose_gaps import check_gaps
from ml_quest.compose_hints import (
    LIST_CALL, USABLE, bracket_hint, function_hint, kind_hint, misused_text,
    symbol_hint
)
from ml_quest.compose_intent import check_intent
from ml_quest.compose_language import (
    is_language, is_ready, language_message, moving_note, settle_untuned,
    text_faults
)
from ml_quest.compose_laws import check_given, check_law, law_message
from ml_quest.compose_lines import (
    FIELDS, Fault, Reading, is_language_row, split_outside, way_word
)
from ml_quest.compose_masks import spelled_masks
from ml_quest.compose_moments import (
    choice_note, growing_limits, moment_faults, moment_note, steady_limits
)
from ml_quest.compose_moved import tell_moved
from ml_quest.compose_names import (
    CONTENT_NAMES, LINK_NAMES, NODE_COUNT, is_one_network, plain_name,
    renamed_data, size_text
)
from ml_quest.compose_near import check_near, note_whole
from ml_quest.compose_order import note_ordered
from ml_quest.compose_places import place_faults
from ml_quest.compose_public import (
    feature_kind, fitting_message, is_public, public_message, settle_ready
)
from ml_quest.compose_repair import (
    label_places, like_written, moves_with, repaired, short_message,
    spelled_pointed, spelled_sides, split_rows, sure_line, titled
)
from ml_quest.compose_rows import misused_class
from ml_quest.compose_same_calls import paired_message, repeated_message
from ml_quest.compose_scales import note_scales
from ml_quest.compose_search import (
    check_searched, check_stepped, note_many, note_named_rows
)
from ml_quest.compose_settled import (
    moving_reason, settle_rows, unread_rows
)
from ml_quest.compose_shapes import (
    OUTSIDE, Shapes, called_from, calls_of, fill_ports, followed,
    item_shape, model_example, opened, passed_places, passed_trees,
    read_data, resized_port, size_mismatch
)
from ml_quest.compose_sized import amount_message, count_message
from ml_quest.compose_slopes import check_slopes
from ml_quest.compose_spread import spread_note
from ml_quest.compose_squares import note_squares
from ml_quest.compose_starts import starts_faults
from ml_quest.compose_unclear import unclear_message
from ml_quest.compose_uneven_rows import uneven_rows
from ml_quest.formula_book import PROGRESS, STEP, Book
from ml_quest.formula_syntax import (
    FormulaError, List, clean_text, formula_error, formula_names, near_names,
    parse_formula, relation_of
)
from ml_quest.graph_parts import check_answers

# データの名前から, 件ごとに形が違うことの言い方と, そろえるデータの分析の手順
# (手順の名前の定義元は ML-EDA)
UNEVEN_PARTS = {
    CONTENT_NAMES["image"]: ("画像の大きさがそろっていない", ("画像のリサイズ",)),
    CONTENT_NAMES["audio"]: ("音声の長さがそろっていない", ("長さの統一",)),
    CONTENT_NAMES["pointcloud"]: ("点の数がそろっていない", ("点の数の統一",)),
}

# チャンネルの数だけが違う画像と音声
UNEVEN_CHANNELS = {
    CONTENT_NAMES["image"]: ("色の形式が違う画像が混ざっている",
                             ("RGB への変換", "グレースケール化")),
    CONTENT_NAMES["audio"]: ("チャンネルの数が違う音声が混ざっている",
                             ("チャンネル数の統一",)),
}

# 画像と音声のチャンネルの数を, データの分析の手順で変えた後の数. ほかの数に合う
# だけの式は, 軸を取り違えている
CHANNELS = (1, 2, 3)

# 値を直接求めるだけの課題の始めの値に, 決まっている値のほかに使えるもの
EARLY_VALUES = "と、入れたデータと、それだけから計算する値"


class Checker:
    def __init__(
        self, reading: Reading, data: Mapping[str, Optional[list]],
        traits: Mapping[str, Mapping],
        levels: Optional[Mapping[str, int]] = None
    ):
        # 読んだ行と, データの名前から 1 件の形と, 0 から離れた値の数の列の名前
        # から大体の平均を保存
        self.reading = reading
        self.data = dict(data)
        self.levels = levels

        # 式には書けない元のフォルダか列の名前から, 式で使う名前を保存. グラフの
        # 頂点と辺の両方にある列には名前が 2 つあり, どちらのつもりかを決められ
        # ないので, 直した例には使わない
        self.origins = {name: plain_name(origin) for name, origin
                        in renamed_data(traits).items()}
        counts = Counter(self.origins.values())
        self.renamed = {origin: name for name, origin in self.origins.items()
                        if counts[origin] == 1}

        # データの名前から, 入れたときの記録と, 一緒に置いた表の, 式では使えない文字
        # の列を保存
        self.traits = dict(traits)
        self.words = [name for name, trait in traits.items()
                      if trait.get("text")]

        # そのうち, 種類が多すぎて番号の付かないクラスの名前
        self.classes = [name for name in self.words
                        if traits[name].get("classes")]

        # 式で使える名前と, そのうち d と at で使える名前 (モデルのほか) を保存
        self.names = [*self.data, *reading.defined, *sorted(reading.broken)]
        self.models = [
            *reading.models,
            *(name for name in reading.broken if name not in reading.defined)
        ]
        still = (*reading.models, *reading.outputs, *reading.texts)
        self.moving = [name for name in self.names if name not in still]

        # 名前と, たどっている途中の繰り返しから, 値の見え方. 同じ途中の量を何度も使
        # う式でも, 1 つの名前は 1 度だけたどる
        self.views: dict[tuple[str, ...], str] = {}

    def settled_message(self, text: str, begins: bool = False) -> str:
        """
        学習の前に 1 回だけ計算する式の, 直す所を確かめる関数

        Parameters
        ----------
        text: str
            決まっている値か, 始めの値か, 既知の値の式
        begins: bool = False
            求める値の始めの値の式か (値を直接求めるだけの課題では, データと, デー
            タから計算する途中の量も使える)

        Returns
        ----------
        message: str
            直す所の文 (無ければ空)
        """
        columns = [
            *self.data, *self.reading.rows, *begun_names(self.reading)
        ] if begins and begins_from_data(self.reading) else []
        usable = [*self.reading.constants, *sorted(self.reading.broken),
                  *unread_rows(self.reading), *columns]
        message = (
            chosen_message(self, spelled_masks(self, text))
            or unclear_message(self, text)
            or formula_error(text, usable, mixed=True)
        )
        if message is None:
            return ""
        try:
            names = formula_names(parse_formula(
                text, self.models, mixed=True
            ))
        except FormulaError:
            return message
        moving = next((name for name in names
                       if name in (*self.names, PROGRESS)
                       and name not in usable), None)
        if moving is not None:
            message = (
                f"{moving} は、学習の間に変わる値です。ここで使えるのは、決まっ"
                f"ている値{EARLY_VALUES if columns else ''}だけです。"
            )

        return message

    def formula_message(
        self, text: str, looped: bool = False, mixed: bool = True
    ) -> str:
        """
        1 つの式の直す所を, 計算の前に確かめる関数

        Parameters
        ----------
        text: str
            式
        looped: bool = False
            繰り返しの中で計算する式か (今の回数の step を使える)
        mixed: bool = True
            条件を 0 か 1 の値として計算に混ぜてよいか

        Returns
        ----------
        message: str
            直す所の文 (無ければ空)
        """
        refused = (chosen_message(self, spelled_masks(self, text), looped)
                   or unclear_message(self, text, looped)
                   or paired_message(self, text)
                   or counted_message(self, text)
                   or alike_message(self, text))
        if refused:
            return refused
        names = [*self.names, PROGRESS, *([STEP] if looped else [])]
        message = formula_error(text, names, self.moving, self.models, mixed)
        if message is None:
            message = self.call_message(
                parse_formula(text, self.models, mixed)
            )
        elif message.startswith(f"{STEP} という名前"):
            message = (
                f"{STEP} (繰り返しの今の回数) は、繰り返しと途中の量の式だけで"
                "使えます。"
            )
        else:
            message = self.explained(text, message, looped)
        message = message.replace(f"、{PROGRESS}。",
                                  f"、{PROGRESS} (学習の進み具合)。")

        return message

    def explained(self, text: str, message: str, looped: bool) -> str:
        """
        式を読めなかった理由を, 直し方の分かる文にする関数

        Parameters
        ----------
        text: str
            式
        message: str
            式の読み取りの文
        looped: bool
            繰り返しの中で計算する式か

        Returns
        ----------
        explained: str
            画面に出す文 (言い換えられなければ, 元の文)
        """
        repeated = repeated_message(self, text) or amount_message(self, text)
        if repeated:
            return repeated
        word = message.split(" ")[0]
        state = next((name for name in self.reading.states if re.search(
            rf"(?<!\w){name}\s*(?:\(|(?:の\s*)?(?:最後|最終|終わり))|"
            rf"(?:最後|最終)の?\s*{name}(?!\w)", text
        )), None)
        place = next((name for name in self.reading.places
                      if moves_with(self, word, name)), None)
        if state is not None:
            hint = (
                f"{state} は、繰り返しで進める値です。最後の時刻の値は {state}"
                f"[-1]、始めの値は {state}[0] と書きます。"
            )
        elif spelled_sides(self, text) != text:
            hint = ("行と列の名前は、結果の表の見出しです。式では、0 から数え"
                    "た番号で書いてください。")
        elif spelled_pointed(self, text) != text:
            hint = ("番号が指すものの名前は、結果の表に並べる言葉です。式では、0"
                    " から数えた番号で書いてください。")
        elif unclear_mark(self, text):
            value = unclear_mark(self, text)
            name = value if value.isidentifier() else f"({value})"
            hint = (
                f"{value} を 1 次元の配列と見るか、件数 x 1 の表と見るかで、軸を"
                "足した後の形が変わります。1 件に 1 つの数なら "
                f"{name}[:, None, 0] のように列も選んで書き、いくつかの列を並べ"
                "た表なら cat(x, y, dim=1) で作ってください。"
            )
        elif is_unclear_axis(self, text):
            hint = (
                "1 件に 1 つの数では、dim=-1 が、件の並ぶ軸か、1 件の中の軸かが"
                "決まりません。全ての件に沿って計算するなら dim=0、1 件ごとに計算"
                "するなら dim=1 と書いてください。"
            )
        elif "という関数は使えません" in message and (
            word in self.reading.values and place is not None
        ):
            hint = (
                f"{word} は、計算して作る値です。{place} が 0 の所の値は at("
                f"{word}, {place}=0)、掛け算は {word} * (…) と書きます。"
            )
        elif "という関数は使えません" in message:
            # array([1, 2]) の array は, 掛ける変数ではなく, 並びを作る関数
            listed = re.search(rf"{LIST_CALL}.*", text)
            hint = function_hint(message) or symbol_hint(
                listed.group() if listed and listed.group().startswith(word)
                else word
            ) or (
                f"{message}モデルを呼ぶなら、使える名前: "
                f"{'、'.join(self.models)}。"
                if self.models and "近い名前" not in message
                and word not in self.names else ""
            )
        elif message.startswith(f"{word} という名前がありません"):
            # 数式で決まった意味を持つ 1 文字と, 番号の付いた名前
            usual = re.fullmatch(r"[eijknT]|\w+_[ijkn]|[Ee]pochs?", word)
            hint = symbol_hint(text) if usual else ""
            labeled = next((
                (name, key) for name, item in self.reading.unknowns.items()
                for key in ("rows", "columns")
                if word in label_places(item.get(key, []))
            ), None)
            told = count_message(self, text, looped)
            if told:
                return told
            if word in self.classes:
                return misused_class(word)
            if self.traits.get(word, {}).get("files"):
                return file_text(word, self.traits)
            if word in self.words:
                return misused_text(word)
            if word in self.origins.values():
                hint = self.renamed_text(word)
            elif labeled:
                name, key = labeled
                item = self.reading.unknowns[name]
                before = 0 if key == "rows" else (
                    len(item["shape"]) - 1 + int(item.get("each", False))
                )
                hint = (
                    f"{name} の{'行' if key == 'rows' else '列'}に付けた名前は"
                    f"、結果の表の見出しです。式では、{name}["
                    f"{':, ' * before}0] のように、0 から数えた番号で値を選び"
                    "ます。"
                )
            elif looped and len(word) == 1:
                hint = f"今の回数は {STEP} (0 から) と書きます。"
            elif re.search(rf"\[\s*{re.escape(word)}\s*\]", text) and (
                word in ("end", "last", "最後", "最終", "終わり")
            ):
                hint = "最後の値は [-1] で選びます。"
            hint = f"{word} という名前がありません。{hint}" if hint else ""
        elif message.startswith(f"式「{clean_text(text)}」を読めません"):
            hint = "この書き方は読めません。" + (
                bracket_hint(text) or symbol_hint(text) or USABLE
            )
        elif "の書き方は使えません" in message:
            hint = symbol_hint(text) if (
                len(split_outside(text, ",")) == 1
            ) else "2 つの式は、行を分けて、1 つずつ名前を付けてください。"
            hint = f"この書き方は読めません。{hint}" if hint else ""
        elif "dim= には整数を" in message and re.search(
            r"dim\s*=\s*[\[(]", text
        ):
            hint = ("dim= に書ける軸は 1 つです。いくつもの軸をまとめるときは、"
                    "1 つずつまとめるか、reshape で 1 つの軸にしてからまとめて"
                    "ください。")
        else:
            hint = ""
        explained = hint or message

        return explained

    def renamed_text(self, name: str) -> str:
        """
        元のフォルダか列の名前を書いたときの, 式での名前の文を作る関数

        Parameters
        ----------
        name: str
            書いた名前

        Returns
        ----------
        text: str
            文 (名前が替わった配列でなければ空)
        """
        usable = " か ".join(key for key, origin in self.origins.items()
                            if origin == name)
        text = (
            f"入れたデータの「{name}」は、式では {usable} と書きます。"
        ) if usable else ""

        return text

    def call_message(self, tree: ast.expr) -> str:
        """
        モデルの呼び方と, 微分する名前の直す所を返す関数

        Parameters
        ----------
        tree: ast.expr
            式の構文木

        Returns
        ----------
        message: str
            直す所の文 (無ければ空)
        """
        networks = self.reading.networks
        message = language_message(self.reading, tree, self.data) or (
            public_message(self.reading, tree, self.data)
            or law_message(self.reading, tree, self.names)
        )
        if message:
            return message
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fixed = [] if node.func.id != "d" else [
                item.id for item in node.args[1:]
                if isinstance(item, ast.Name)
                and item.id in self.reading.constants
            ]
            if fixed:
                value = self.reading.constants[fixed[0]]
                limits = isinstance(value, list) and len(value) == 2
                message = (
                    f"{fixed[0]} は決まっている値なので、微分できません。" + (
                        f"範囲なら、「{fixed[0]}: {value[0]:g}..{value[1]:g}」と"
                        "書いてください。" if limits and all(
                            isinstance(item, (int, float)) for item in value
                        ) else f"学習で求める値なら、「{fixed[0]}: 求める」と書"
                        "いてください。"
                    )
                )
                return message
            if node.func.id not in networks:
                continue
            name, count = node.func.id, len(node.args)
            wanted = len(
                followed(self.reading, name).get("inputs") or {}
            )
            if wanted and count != wanted:
                # u([x, t]) のように, 渡す値を 1 つに並べた書き方
                listed = node.args[0] if count == 1 else None
                given = ast.unparse(listed)[1:-1].replace("**", "^") if (
                    isinstance(listed, List) and len(listed.args) == wanted
                ) else ""
                message = (
                    f"モデル {name} に渡す値の数が合いません ({count} つ)。"
                    f"受け取るのは {wanted} つです。"
                ) + (
                    f"[ ] で囲まずに、{name}({given}) と書いてください。"
                    if given else ""
                )
                return message
        for name in formula_names(tree):
            owner = self.reading.outputs.get(name, name)
            model = self.reading.models.get(owner)
            if model is not None and is_language(self.reading, owner):
                text = next(iter(self.reading.sequences), "qa")
                message = (
                    f"既製のモデル {name} には、{name}({text}, {text}_mask) の"
                    "ように、読ませる文を括弧の中に書いてください。"
                )
                return message
            if model is not None and not model.get("inputs"):
                message = (
                    f"モデル {owner} は大きさだけで決めているので、括弧なしの "
                    f"{name} は使えません。{owner}(…) のように、渡す値を括弧の"
                    "中に書いてください。"
                )
                return message

        return ""


def movable_parts(
    names: Iterable[str], traits: Mapping[str, Mapping]
) -> dict[str, str]:
    """
    データの分析の手順で 1 件の形を変えられるデータを返す関数

    件と種類の違う組の相手 (写真の件の音声など) は, 名前は自由でも, 件と同じように形
    を変えられる. 件と同じ種類の相手は, 形がそろわないときだけ, 件と一緒にそろえる.
    点ごとの値は, 点群の点の数を変えると, 同じ点の値だけになる

    Parameters
    ----------
    names: Iterable[str]
        データの名前
    traits: Mapping[str, Mapping]
        データの名前から, データを入れたときの形の記録

    Returns
    ----------
    parts: dict[str, str]
        名前から, UNEVEN_PARTS のキー
    """
    parts = {}
    for name in names:
        trait = traits.get(name) or {}
        part = CONTENT_NAMES[trait["kind"]] if "main_kind" in trait or (
            "kind" in trait and "shape" in trait
            and {"uneven", "fitted"} & {*trait}
        ) else CONTENT_NAMES["pointcloud"] if "along" in trait else name
        if part in UNEVEN_PARTS:
            parts[name] = part

    return parts


def stuck_lines(
    reading: Reading, data: Mapping[str, Optional[list]],
    parts: Mapping[str, str]
) -> set[tuple[str, int]]:
    """
    データの分析の手順で形をどう変えても, 大きさの合わない行を集める関数

    軸の数が足りない式などは, 画像をリサイズしても直らない

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)
    parts: Mapping[str, str]
        movable_parts の結果

    Returns
    ----------
    lines: set[tuple[str, int]]
        欄の名前と行の番号
    """
    lines: Optional[set[tuple[str, int]]] = None
    for forms in itertools.product(*(
        moved_shapes(parts.get(name), shape) for name, shape in data.items()
    )):
        shapes = Shapes(reading, dict(zip(data, forms)))
        found = {(fault.field, fault.line)
                 for fault in follow_misfits(shapes) or misfits(shapes)}
        lines = found if lines is None else lines & found
        if not lines:
            break

    return lines or set()


def moved_shapes(
    part: Optional[str], shape: Optional[list]
) -> list[Optional[list]]:
    """
    データの分析の手順で変えられる, 1 件の形を並べる関数

    Parameters
    ----------
    part: Optional[str]
        UNEVEN_PARTS のキー (手順で形を変えられないデータなら None)
    shape: Optional[list]
        今の 1 件の形 (決まっていなければ None)

    Returns
    ----------
    shapes: list[Optional[list]]
        形の候補. どの大きさにもできる軸は None (変えられないデータなら, 今の形
        だけ)
    """
    if part is None or not shape or shape == [1]:
        return [shape]
    if part not in UNEVEN_CHANNELS:
        return [[None, *shape[1:]]]
    shapes = [[count, *[None] * (len(shape) - 1)]
              for count in sorted({shape[0], *CHANNELS})]

    return shapes


def check_reading(
    reading: Reading, data: Mapping[str, Optional[list]],
    traits: Mapping[str, Mapping]
) -> None:
    """
    読んだ行を突き合わせ, 直す所を足す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所を faults に足す)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)
    traits: Mapping[str, Mapping]
        画像や配列の名前から, データを入れたときの形の記録

    Returns
    ----------
    None
    """
    settle_rows(reading)
    checker = Checker(reading, data, traits)
    parts = movable_parts(data, traits)
    check_data(reading, data)
    check_constants(checker)
    for name, message in (*settle_ready(reading, data),
                          *text_faults(reading, data),
                          *settle_untuned(reading)):
        add_fault(reading, "names", name, message)
    check_values(checker)
    check_models(checker)
    check_formulas(checker)
    if reading.law is None:
        check_searched(reading)
        note_named_rows(reading)
        note_many(reading)
    elif not reading.faults:
        check_law(reading)
    if not reading.faults:
        check_learned(reading)
        check_each(reading, data)
    if not reading.faults:
        check_sizes(reading, data, traits)
    if not reading.faults:
        check_complex(Shapes(reading, data), traits)
    if not reading.faults:
        check_given(Shapes(reading, data), traits)
    if not reading.faults:
        check_slopes(Shapes(reading, data))
    if not reading.faults:
        check_periodic(Shapes(reading, data))
        check_near(Shapes(reading, data))
    if not reading.faults:
        check_cycles(reading)
        note_fields(Shapes(reading, data))
        note_whole(Shapes(reading, data))
        note_ordered(Shapes(reading, data))
        check_intent(Shapes(reading, data))
        note_scales(Shapes(reading, data), traits)
    if not reading.faults:
        check_gaps(Shapes(reading, data, OUTSIDE))

    if not reading.faults:
        reading.faults += place_faults(reading, data)

    # 画像や音声の形は, データの分析の手順で変えられる. 変わらない大きさだけで
    # 分かる食い違いは直す所, 今の形と合わないだけの所は知らせる所
    if not reading.faults:
        settled = Shapes(reading, opened(data, parts))
        reading.faults += follow_misfits(settled) or misfits(
            settled, Shapes(reading, data)
        )
    if not reading.faults:
        check_stepped(reading)
    if not reading.faults:
        check_widths(Shapes(reading, data))
    if not reading.faults:
        for fault in starts_faults(reading):
            add_fault(reading, "names", *fault)
    if not (reading.faults or reading.unfit):
        today = Shapes(reading, data)
        found = follow_misfits(today) or misfits(today)
        stuck = {*stuck_lines(reading, data, parts),
                 *crossed_lines(today)} if found else set()
        for fault in found:
            (reading.faults if (fault.field, fault.line) in stuck
             else reading.unfit).append(fault)
    if not (reading.faults or reading.unfit):
        reading.faults += uneven_rows(Shapes(reading, data))
    if (reading.graph or reading.marked) and not reading.faults:
        check_moments(Shapes(reading, data))
    if not reading.faults:
        shapes = Shapes(reading, data)
        reading.notes += filter(None, [
            choice_note(shapes), spread_note(shapes),
            *note_clouds(reading, data, traits),
            *fourier_notes(reading, data)
        ])

    # 直す所のある式には, 確認を求める文を出さない. 直す前の式から作った文なの
    # で, そのとおりに書くと別の間違いになることがある
    unfit = {(fault.field, fault.line) for fault in reading.unfit}
    reading.notes = [] if reading.faults else [
        note for note in reading.notes if (note.field, note.line) not in unfit
    ]
    if not reading.faults:
        note_moving(reading)
        note_squares(reading, Shapes(reading, data).book)
    name_kinds(checker)
    reading.faults.sort(key=fault_place)
    tell_moved(reading, traits)


def check_moments(shapes: Shapes) -> None:
    """
    学習の途中のどの時点の結果を残すかについて, 直す所と確認を求める所を足す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ (直す所の無い行のもの)

    Returns
    ----------
    None
    """
    reading = shapes.reading
    used = {
        (part, name): used_names(parse_formula(
            item["formula"], reading.models, True
        ), shapes.book) for part in ("terms", "measures")
        for name, item in getattr(reading, part).items()
    }
    steady = steady_limits(reading, used, shapes.data)
    for fault in moment_faults(reading, steady):
        add_fault(reading, "measures", *fault)
    if reading.faults:
        return
    message = moment_note(growing_limits(shapes, used))
    if reading.marked and message:
        number, shown = reading.lines["measures", reading.best]
        reading.notes.append(Fault("measures", number, shown, message))
    if reading.graph:
        check_answers(reading, used, steady)


def check_periodic(shapes: Shapes) -> None:
    """
    端がつながるモデルの, 受け取るものと出すものが, 同じ大きさの実数の格子かを
    確かめる関数

    大きさがまだ分からないものは確かめない. 近くのマスだけを見るモデルは, 使え
    る形が違うので compose_near で確かめる

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ (直す所の無い行のもの)

    Returns
    ----------
    None
    """
    reading = shapes.reading
    for name, network in reading.networks.items():
        if not network.get("periodic") or "inputs" not in network or (
            "near" in network
        ):
            continue
        ports = [*network["inputs"].values(), *network["outputs"].values()]
        found = [
            shapes.data.get(port["data"]) if "data" in port
            else shapes.item(port) for port in ports
        ]
        sizes = [item for item in found
                 if item is not None and None not in item]
        grids = [item[1:] for item in sizes]
        message = ""
        if any(port.get("complex") for port in ports):
            message = (
                f"モデル {name} は端がつながるので、複素数は使えません。実部と"
                "虚部を分けて、実数で渡してください。"
            )
        elif any(len(item) < 2 for item in sizes):
            message = (
                f"モデル {name} は端がつながるので、受け取るものと出すものは、"
                "チャンネルと格子が並ぶ大きさ (1 x 64、3 x 32 x 32) にしてくだ"
                "さい。"
            )
        elif any(grid != grids[0] for grid in grids):
            message = (
                f"モデル {name} は端がつながるので、受け取るものと出すものの格"
                "子の大きさをそろえてください (今は "
                + "、".join(size_text(item) for item in sizes) + ")。"
            )
        elif any(min(grid) < 4 for grid in grids):
            message = (
                f"モデル {name} は端がつながるので、格子の大きさは、どの軸も "
                "4 以上にしてください。"
            )
        if message:
            add_fault(reading, "names", name, message)


def note_moving(reading: Reading) -> None:
    """
    手本にする既製のモデルまで学習で変わる式に, 確認を求める文を足す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)

    Returns
    ----------
    None
    """
    for name, item in reading.terms.items():
        message = moving_note(
            reading, parse_formula(item["formula"], reading.models)
        )
        if message:
            number, shown = reading.lines["terms", name]
            reading.notes.append(Fault("terms", number, shown, message))


def name_kinds(checker: Checker) -> None:
    """
    まだ書けない種類の行で, 直す所の文を, 種類の案内に替える関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの

    Returns
    ----------
    None
    """
    reading = checker.reading
    faults, hinted = [], set()
    for fault in reading.faults:
        hint = "" if fault.field != "names" or not fault.line or (
            is_language_row(fault.text)
        ) else kind_hint(fault.text, checker.names)
        if not hint:
            faults.append(fault)
        elif fault.line not in hinted:
            hinted.add(fault.line)
            faults.append(Fault(fault.field, fault.line, fault.text, hint))
    reading.faults[:] = faults


def fault_place(fault: Fault) -> tuple[int, int]:
    """
    直す所を, 欄と行の順に並べるための値を返す関数

    Parameters
    ----------
    fault: Fault
        直す所

    Returns
    ----------
    place: tuple[int, int]
        欄の順と行の番号
    """
    place = (FIELDS.index(fault.field), fault.line)

    return place


def add_fault(
    reading: Reading, place: str, name: str, message: str, example: str = "",
    sure: str = ""
) -> None:
    """
    名前を書いた行に, 直す所を 1 つ足す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    place: str
        欄の名前
    name: str
        名前 (欄に無ければ, 欄の全体)
    message: str
        何が合わないかの文
    example: str = ""
        直した行の例
    sure: str = ""
        ほかに読み方の無い行の, 直した行

    Returns
    ----------
    None
    """
    number, shown = reading.lines.get((place, name), (0, ""))
    reading.faults.append(
        Fault(place, number, shown, message, example, sure)
    )


def check_data(
    reading: Reading, data: Mapping[str, Optional[list]]
) -> None:
    """
    データの名前と同じ名前を付けていないかを確かめる関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前

    Returns
    ----------
    None
    """
    for name in reading.defined:
        if name not in data:
            continue
        model = reading.outputs.get(name)
        place = ("names", model)
        if model is not None and len(
            reading.models[model]["outputs"]
        ) == 1 and place in reading.lines:
            # 出すものが 1 つなら, 名前は無くてよい
            number, shown = reading.lines[place]
            reading.faults.append(Fault(
                "names", number, shown,
                f"{name} は、入れたデータの名前なので、出すものの名前には使えま"
                "せん。出すものが 1 つなら、大きさだけを書きます。",
                re.sub(rf"(->\s*){re.escape(name)}[\s:=は]*", r"\1", shown,
                       count=1)
            ))
        else:
            add_fault(
                reading, "names", name,
                f"{name} は、入れたデータの名前です。書かなくても式で使えます。"
                "別のものなら、名前を替えてください。"
            )


def check_constants(checker: Checker) -> None:
    """
    学習の前に 1 回だけ計算する式 (決まっている値, 求める値の始めの値, 既知の
    値) を確かめる関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの

    Returns
    ----------
    None
    """
    reading = checker.reading
    written = [
        *(("names", name, "", text)
          for name, text in reading.constants.items()),
        *(("names", name, "始めの値", item.get("start"))
          for name, item in reading.unknowns.items()),
        *(("measures", name, "最良の値", item.get("known"))
          for name, item in reading.measures.items())
    ]
    told = set()
    for place, name, label, text in written:
        message = checker.settled_message(text, label == "始めの値") if (
            isinstance(text, str)
        ) else ""
        if not message:
            continue
        row, reason, example = moving_reason(
            reading, text, f"{name} の{label}"
        ) if label else ("", "", "")
        if row in told:
            continue
        if row:
            # 直すのは, 始めの値を書いた行でなく, 使った途中の量の行
            told.add(row)
            add_fault(reading, "names", row, reason, example)
        elif label:
            if not reason:
                reason, example = given_reason(reading, name, text,
                                               checker.data, label)
            add_fault(reading, place, name,
                      f"{label}の式: {reason or message}", example)
        else:
            # 毎回変わる値を使う式は, 途中の量の書き間違い
            moved = not checker.formula_message(text)
            add_fault(
                reading, place, name, message
                + ("毎回計算する量は、「=」で書いてください。" if moved
                   else ""), f"{name} = {text}" if moved else ""
            )


def check_values(checker: Checker) -> None:
    """
    途中の量と繰り返しの式を確かめる関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの

    Returns
    ----------
    None
    """
    reading = checker.reading

    # 途中の量は, 繰り返しの中で使うことがあるので step も使える
    written = {
        **{name: [("", text)] for name, text in reading.values.items()},
        **{name: [("始めの値", item["start"]), ("次の値", item["next"])]
           for name, item in reading.states.items()}
    }
    later, named = later_names(reading), checker
    for name, parts in written.items():
        # 使う値だけのための行では, 作る数を「件数」で書ける
        checker = counting(named) if name in later else named
        for label, text in parts:
            looped = label != "始めの値"
            message = checker.formula_message(text, looped)
            if message:
                shown = reading.lines[("names", name)][1]
                fixed = like_written(repaired(checker, text, looped), shown)
                message = short_message(message, fixed)
                add_fault(
                    reading, "names", name,
                    (f"{label}の式: " if label else "") + message,
                    f"{name} = {fixed}" if fixed and not label
                    else shown.replace(text, fixed) if fixed
                    and text in shown else "",
                    sure_line(checker, ("names", name), text, looped)
                )


def check_models(checker: Checker) -> None:
    """
    モデルが受け取るものと, 追いかける相手と, 同じ形にする相手を確かめる
    関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの

    Returns
    ----------
    None
    """
    reading = checker.reading
    for name, network in reading.networks.items():
        leader = reading.models[name].get("follows")
        if leader is not None and (
            leader == name or leader not in checker.models
        ):
            others = [item for item in reading.models if item != name]
            add_fault(
                reading, "names", name,
                f"追いかける相手のモデル {leader} がありません。" + (
                    f"使えるモデル: {'、'.join(others)}。" if others else ""
                )
            )
        elif leader in reading.networks:
            message, example = follow_fault(reading, name)
            if message:
                add_fault(reading, "names", name, message, example)
        sources = [
            item.get("source") or item.get("like")
            for part in ("inputs", "outputs")
            for item in network.get(part, {}).values()
        ]
        for source in dict.fromkeys(sources):
            if source is None:
                continue
            if source in checker.names and source not in reading.models:
                continue
            if checker.traits.get(source, {}).get("files"):
                add_fault(reading, "names", name,
                          file_text(source, checker.traits))
                continue
            renamed = checker.renamed_text(source)
            if renamed:
                # 同じ行のほかの名前も直した例
                example = "" if source not in checker.renamed else re.sub(
                    r"\w+", lambda found: checker.renamed.get(
                        found[0], found[0]
                    ) if found[0] not in checker.names else found[0],
                    reading.lines["names", name][1]
                )
                add_fault(
                    reading, "names", name,
                    f"{source} という名前がありません。{renamed}", example
                )
                continue
            near = near_names(source, checker.names)
            usable = near or [item for item in checker.names
                              if item not in reading.models]
            add_fault(
                reading, "names", name,
                f"{source} という名前がありません。" + (
                    f"{'近い' if near else '使える'}名前: "
                    f"{'、'.join(usable)}。" if usable else ""
                ) + "名前の代わりに「16」や「3 x 64 x 64」のように大きさだけを書"
                f"くと、{name}(…) の形で、どの値でも渡せます。"
            )


def check_formulas(checker: Checker) -> None:
    """
    小さくするものと, 守る条件と, 確認に使う値の式を確かめる関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの

    Returns
    ----------
    None
    """
    reading = checker.reading
    for place in ("terms", "measures"):
        for name, item in getattr(reading, place).items():
            mixed, text = place == "measures", item["formula"]
            message = checker.formula_message(text, mixed=mixed)
            if not message:
                continue
            weight = item.get("weight", 1)
            rows = [] if mixed else split_rows(checker, text)
            if rows:
                message = "条件は、1 行に 1 つずつ書いてください。"
            else:
                shown = reading.lines[(place, name)][1]
                fixed = like_written(repaired(checker, text, mixed=mixed),
                                     shown)
                message = short_message(message, fixed)
                rows = [fixed] if fixed else []
            whole = [
                titled(reading, place, name, f"{weight} * ({row})"
                       if weight != 1 else row, count)
                for count, row in enumerate(rows, 1)
            ]
            example = "".join(whole) if len(whole) < 2 else (
                "と".join(f"「{row}」" for row in whole)
                + f"の {len(whole)} 行"
            )
            add_fault(reading, place, name, message, example, sure_line(
                checker, (place, name), text, mixed=mixed
            ))

    # 大きくしたいと書いたのに, 小さくする式
    for name, item in reading.terms.items():
        way, wanted = way_word(name, item["formula"])
        if way != "higher" or checker.formula_message(
            item["formula"], mixed=False
        ) or item["formula"].startswith("-"):
            continue
        tree = parse_formula(item["formula"], reading.models)
        if relation_of(tree) is None:
            weight, whole = item.get("weight", 1), item["formula"]
            if isinstance(tree, ast.BinOp):
                whole = f"({whole})"
            if weight != 1:
                whole = f"{weight} * {whole}"
            # 向きを逆にした式にもう 1 つ - を付けると, 元の向きに戻る
            turned = any(isinstance(node, (ast.Sub, ast.USub))
                         for node in ast.walk(tree))
            add_fault(
                reading, "terms", name,
                "この欄に書いた式は、小さくします。大きくしたいものは、式の前に "
                "- を付けてください。" + (
                    "既に - を付けて向きを逆にしてあるなら、名前から"
                    f"「{wanted}」を外してください。" if turned else ""
                ),
                "" if turned else titled(
                    reading, "terms", name, "-" + like_written(
                        whole, reading.lines[("terms", name)][1]
                    )
                )
            )


def check_learned(reading: Reading) -> None:
    """
    学ぶものと小さくするものが, つながっているかを確かめる関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (式はどれも読めたもの)

    Returns
    ----------
    None
    """
    # 途中の量が自分自身に戻らないこと
    trees = {name: parse_formula(item["formula"], reading.models)
             for name, item in reading.terms.items()}
    settled = {name: text for name, text in reading.constants.items()
               if isinstance(text, str)}
    book = Book(reading.models, {**settled, **reading.values}, reading.loops,
                trees.values())
    for name in [*book.rows, *book.owners]:
        try:
            book.reach(name)
        except FormulaError as error:
            add_fault(reading, "names", name, str(error))
            return

    # 学ぶもの (計算だけの課題には無い)
    learned = [
        *(name for name, item in reading.models.items()
          if not any(item.get(key) for key in ("frozen", "follows", "of"))),
        *reading.unknowns
    ]
    if not learned and not reading.calculated:
        ready = next((f"{name}: 既製のモデル {network['pretrained']}, LoRA 8"
                      for name, network in reading.networks.items()
                      if "pretrained" in network), None)
        reading.faults.append(Fault(
            "names", 0, "", "学ぶものがありません。" + (
                "" if reading.models else "計算した値を見るだけなら、" + (
                    "「小さくするものと、守る条件」を空にして、"
                    if reading.terms else ""
                ) + "「結果の確認に使う値」に式を書いてください。学習するなら、"
            ) + "求める値か、学ぶモデルを 1 つ以上書いてください。",
            ready or "p: 求める 8 x 2, -3..3"
        ))
        return

    # 繰り返しの外では, 今の回数が決まらない
    outer = outer_rows(book, [*trees.values(), *(
        parse_formula(item["formula"], reading.models, mixed=True)
        for item in reading.measures.values()
    )])
    wrong = next((name for name in outer
                  if STEP in formula_names(book.rows[name])), None)
    if wrong is not None:
        add_fault(
            reading, "names", wrong,
            f"{STEP} は、繰り返しの今の回数です。{wrong} は繰り返しの外の式でも"
            "使っているので、値が決まりません。学習の進み具合は、"
            f"{PROGRESS} (0 から 1) と書きます。"
        )
        return

    # どの式にも出てこない, 学ばないモデル (固定したものと調整の前のもの)
    called = set().union(*(
        used_names(tree, book) for tree in (*trees.values(), *(
            parse_formula(item["formula"], reading.models, mixed=True)
            for item in reading.measures.values()
        ))
    )) | after_names(reading, book)
    leaders = {item.get("follows") for item in reading.models.values()}
    for name in reading.models:
        if name not in {*called, *learned, *leaders}:
            add_fault(
                reading, "names", name,
                f"{name} を使う式がありません。式の中で使うか、使わないなら、こ"
                "の行を消してください。"
            )

    # 小さくするもの 1 つずつが使う, 学ぶもの
    found: set[str] = set()
    for name, tree in trees.items():
        moves = reading.terms[name].get("moves") or learned
        used = [item for item in used_names(tree, book) if item in moves]
        found.update(used)
        if not used:
            add_fault(
                reading, "terms", name,
                f"この式は、学ぶもの ({'、'.join(moves)}) を使っていないので、"
                "学習で小さくできません。"
            )
    if not trees:
        return
    for name in learned:
        if name not in found and not reading.faults:
            add_fault(
                reading, "names", name,
                f"{name} を使う式が、「小さくするものと、守る条件」にありませ"
                "ん。使わないなら、この行を消してください。"
            )


def check_each(
    reading: Reading, data: Mapping[str, Optional[list]]
) -> None:
    """
    件の数だけ求める値があるときに, 件の数を決めるデータがあるかを確かめる関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (式はどれも読めたもの)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形

    Returns
    ----------
    None
    """
    names = [name for name, item in reading.unknowns.items()
             if item.get("each")]
    if names and is_one_network(reading.graph):
        form = [reading.graph[NODE_COUNT].get("count", "頂点の数"),
                *(reading.unknowns[names[0]].get("shape") or [1])]
        add_fault(
            reading, "names", names[0],
            "グラフが 1 枚だけなので、「件ごと」では 1 つしか求めません。頂点ごと"
            f"に求めるなら、「{names[0]}: 求める {size_text(form)}」のように、頂"
            "点の数を書いてください。"
        )
        return
    if not names or read_data(reading, data):
        return
    add_fault(
        reading, "names", names[0],
        "「件ごと」は、データの件の数だけ求める印です。" + (
            "どの式もデータを使っていない" if data else "データが無い"
        ) + "ので、件の数が決まりません。「件ごと」の代わりに、求める数を書いて"
        "ください。" + ("" if data else "データを入れるときは、このまま使えます。")
    )


def check_sizes(
    reading: Reading, data: Mapping[str, Optional[list]],
    traits: Mapping[str, Mapping]
) -> None:
    """
    モデルが受け取るものの大きさを式から埋め, 決められない所を足す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの. networks に大きさを埋め, 今のデータの形
        から決めたら, その形を measured に残す)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)
    traits: Mapping[str, Mapping]
        画像や配列の名前から, データを入れたときの形の記録

    Returns
    ----------
    None
    """
    # 配列には, 形を変えるデータの分析の手順が無い. ただし, 入れるデータを替え
    # ると変わるので, モデルの大きさを決めた形としては残す
    shapes, settled, fixed = (Shapes(reading, sizes) for sizes in (
        data, opened(data, movable_parts(data, traits)), opened(data, data)
    ))
    for name, network in reading.networks.items():
        if is_public(reading, name):
            # 今の形と合わないだけの所は, レシピの下書きがそろえる
            message = fitting_message(settled, name)
            if message:
                add_fault(reading, "names", name, message)
        if "copies" in network or is_ready(reading, name):
            continue
        counts = {len(node.args) for node in calls_of(reading, name)
                  if node.args}
        if len(counts) > 1:
            add_fault(
                reading, "names", name,
                f"モデル {name} に渡す値の数が、式によって違います ("
                f"{'、'.join(map(str, sorted(counts)))} つ)。そろえてください。"
            )
            continue
        message = number_message(reading, name, traits)
        if message:
            add_fault(reading, "names", name, message)
            continue
        measured = fill_ports(shapes, fixed, name)
        message, example = size_mismatch(settled, name)
        if message:
            add_fault(reading, "names", name, message, example)
            continue

        # データをそのまま渡す所の形と, 公開のモデルの特徴から計算した値の形は,
        # 学習のコードが埋める. データから計算した途中の量の形は埋められないの
        # で, 今のデータの形から決める
        fill_fed(shapes, name)
        unsized = {key: port for key, port in network["inputs"].items()
                   if not {"shape", "formula"} & set(port)
                   and port.get("data", port.get("source")) not in data}
        copied = {key: port["like"] for key, port in network["outputs"].items()
                  if "like" in port and "formula" not in port
                  and port["like"] not in data}
        lost = {key: like for key, like in copied.items()
                if item_shape(shapes.named(like)) is None}
        if unsized or lost or not network["inputs"]:
            wanted = " と ".join(dict.fromkeys([
                *(port["source"] for port in unsized.values()
                  if "source" in port), *lost.values()
            ])) or "渡す値"

            # 選んだ所が空で大きさが決まらないなら, 選び方を伝える. 形を変えて
            # 合わせるなら, 変えた後の大きさは今は分からないので数で書く
            emptied = empty_slices(settled) or [
                replace(fault, message=(
                    f"{fault.message}データの分析で形を変えて合わせるなら、モ"
                    f"デル {name} の行に、変えた後の {wanted} の大きさを数で書"
                    "いてください。"
                )) for fault in empty_slices(shapes)
            ]
            if emptied:
                reading.faults += emptied
                break

            # 例には, 件ごとに違う形のうち, 最も多いものから決まる大きさ
            guess = Shapes(reading, {
                item: shape or next(iter(traits.get(item, {})
                                         .get("uneven", [])), None)
                for item, shape in data.items()
            })
            causes = unknown_causes(reading, name, data, traits, wanted)
            add_fault(reading, "names", name,
                      *unsized_message(guess, name, unsized, lost, causes))
            continue
        message, example = size_mismatch(shapes, name)
        if not message:
            message, example = counted_mismatch(shapes, name, traits)
        if message:
            number, shown = reading.lines[("names", name)]
            reading.unfit.append(
                Fault("names", number, shown, message, example)
            )
        measured += [ast.Name(id=like) for like in copied.values()
                     if item_shape(fixed.named(like)) is None]
        for tree in measured:
            reading.measured.update({
                item: data[item] for item in used_names(tree, shapes.book)
                if data.get(item) not in (None, [], [1])
            })


def counted_mismatch(
    shapes: Shapes, name: str, traits: Mapping[str, Mapping]
) -> tuple[str, str]:
    """
    下書きの手順でそろえるデータから計算した値の大きさが, モデルの行に書いた数と違
    うことを伝える関数

    データそのものは, 書いた数にそろえる手順がレシピの下書きに入る. 計算した値は, デ
    ータを下書きの形にそろえた後の大きさに決まり, 書いた数に合わないことがある

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ (今のデータの形)
    name: str
        モデルの名前
    traits: Mapping[str, Mapping]
        データの名前から, データを入れたときの形の記録

    Returns
    ----------
    fault: tuple[str, str]
        何が合わないかの文と, 直した行の例 (合っているか, 分からなければ空)
    """
    reading = shapes.reading
    ports = reading.networks[name]["inputs"]
    partners = {item for item, trait in traits.items()
                if {"main_kind", "fitted"} & {*trait}}
    for (key, port), given in zip(ports.items(), passed_trees(reading, name)):
        written = port.get("shape") or []
        for tree in given:
            shape = item_shape(called_from(shapes, name, tree).tree(tree))
            value = ast.unparse(tree)
            if len(written) < 2 or shape is None or value in partners or (
                partners.isdisjoint(used_names(tree, shapes.book))
            ):
                continue

            # 1 だけの軸は, 書かなくても合う
            if [size for size in shape if size > 1] != (
                [size for size in written if size > 1]
            ):
                message = (
                    f"モデル {name} が受け取る大きさは {size_text(written)} と"
                    f"書いてありますが、渡している値 {value} の 1 件の大きさは "
                    f"{size_text(shape)} です。"
                )
                right = {**ports, key: resized_port(port, shape)}
                return message, model_example(reading, name, right)

    return "", ""


def fill_fed(shapes: Shapes, name: str) -> None:
    """
    公開のモデルの特徴から計算した値を受け取るか, それと同じ形を出すモデルに,
    その値の式を残す関数

    特徴の数はモデルごとに違い, 読んでみるまで分からない. 学習のコードが, 先に
    公開のモデルを読んでこの式を計算し, 残りのモデルの形を決める

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    name: str
        モデルの名前 (networks の受け取るものと出すものに formula を足す. 刻み
        か位置ごとの特徴なら, 軸の並びの印 axes も足す)

    Returns
    ----------
    None
    """
    reading = shapes.reading
    network = reading.networks[name]
    ports = [
        *zip(network["inputs"].values(), passed_trees(reading, name)),
        *((port, [ast.Name(id=port["like"])])
          for port in network["outputs"].values() if "like" in port)
    ]
    for port, trees in ports:
        fed = [ast.unparse(tree) for tree in trees if any(
            is_public(reading, item) for item in used_names(tree, shapes.book)
            if item in reading.models
        )]
        if fed and "shape" not in port:
            port["formula"] = config_formula(fed[0])

        # 近くのマスだけを見るモデルは, 特徴を先に並べた値だけを読む
        kinds = {feature_kind(shapes, tree) for tree in trees}
        if len(kinds) == 1 and "" not in kinds and not (
            {"near", "periodic"} & set(network)
        ):
            port["axes"] = kinds.pop()


def check_cycles(reading: Reading) -> None:
    """
    書いた上下する回数を, どのモデルも使わない座標を, 確認を求める所に足す関数

    回数は, 座標をそのまま受け取るモデルの形だけを変える. 計算してから渡す座標
    (u(2 * x) など) や, モデルを使わない式では何も変わらない

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの. notes に足す)

    Returns
    ----------
    None
    """
    used = {
        place for name, network in reading.networks.items()
        if "inputs" in network
        for port, trees in zip(network["inputs"].values(),
                               passed_trees(reading, name))
        if "cycles" in port
        for place in passed_places(port.get("source"), trees)
    }
    for name in reading.cycles:
        if name not in used:
            number, shown = reading.lines[("names", name)]
            reading.notes.append(Fault(
                "names", number, shown,
                f"{name} の上下する回数は使われません。回数が効くのは、「u: モデ"
                f"ル {name} -> 1」のように、{name} をそのまま受け取るモデルだけ"
                "です。"
            ))


def number_message(
    reading: Reading, name: str, traits: Mapping[str, Mapping]
) -> str:
    """
    グラフのデータの番号か, 種類ごとの番号を, モデルにそのまま渡すか, モデルから
    そのまま出していることを伝える関数

    番号の大きさには意味が無いので, 小数にして渡しても学べない

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        モデルの名前
    traits: Mapping[str, Mapping]
        データの名前から, データを入れたときの記録

    Returns
    ----------
    message: str
        直す所の文 (無ければ空)
    """
    numbers = {item for item, trait in traits.items()
               if trait.get("shape") == []} | {*reading.kinds}
    given = [tree.id for trees in passed_trees(reading, name)
             for tree in trees if isinstance(tree, ast.Name)]
    wanted = [port.get("like")
              for port in reading.networks[name]["outputs"].values()]
    passed = next((item for item in given if item in numbers), None)
    copied = next((item for item in wanted if item in numbers), None)
    kinds = traits.get(passed or copied, {}).get("kinds") or len(
        reading.kinds.get(passed or copied, [])
    )
    message = ""
    if passed is not None:
        message = (
            f"{passed} は番号なので、モデル {name} にはそのまま渡せません。"
        ) + (
            f"「{passed}の印 = one_hot({passed}, {kinds})」の行を足し、"
            f"{passed} の代わりに {passed}の印 を渡してください。" if kinds
            else f"{picked_example(passed, traits)}番号で選んだ値を渡してくださ"
            "い。"
        )
    elif copied is not None:
        message = (
            f"{copied} は番号なので、モデル {name} からそのままは出せません。"
        ) + (
            f"「{copied} と同じ」を種類の数の {kinds} に替え、小さくする式を"
            f"「ce({name}(…), {copied})」の形にしてください。" if kinds
            else "出すものの大きさは、「と同じ」でなく数で書いてください。"
        )

    return message


def picked_example(name: str, traits: Mapping[str, Mapping]) -> str:
    """
    番号で値を選ぶ書き方の例を作る関数

    Parameters
    ----------
    name: str
        番号の名前
    traits: Mapping[str, Mapping]
        データの名前から, データを入れたときの記録

    Returns
    ----------
    example: str
        例: 「高さ[始点] のように、」 (番号が指す頂点かグラフの値が無ければ空)
    """
    target = traits[name].get("points_to")
    held = next((item for item, trait in traits.items()
                 if trait["per"] == target and trait["shape"]
                 and item not in LINK_NAMES), None)
    example = f"{held}[{name}] のように、" if held else ""

    return example


def unknown_causes(
    reading: Reading, name: str, data: Mapping[str, Optional[list]],
    traits: Mapping[str, Mapping], wanted: str
) -> list[str]:
    """
    モデルの大きさが決まらない原因になったデータと, 直し方の文を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        モデルの名前
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)
    traits: Mapping[str, Mapping]
        画像や配列の名前から, データを入れたときの形の記録
    wanted: str
        大きさを数で書く値の名前

    Returns
    ----------
    causes: list[str]
        文 (モデルに渡す値と, 出すものの相手が使うデータの, 形が決まらない
        もの 1 つずつ. 無ければ空)
    """
    book = Shapes(reading, data).book
    trees = [tree for given in passed_trees(reading, name) for tree in given]
    trees += [ast.Name(id=port["like"])
              for port in reading.networks[name]["outputs"].values()
              if "like" in port]
    used = {item for tree in trees for item in used_names(tree, book)}
    causes = [uneven_text(item, traits.get(item), wanted)
              for item, shape in data.items()
              if item in used and shape is None
              and item != CONTENT_NAMES["text"]]

    return causes


def uneven_text(name: str, trait: Optional[Mapping], wanted: str) -> str:
    """
    データの 1 件の形が決まらない理由と, 直し方の文を作る関数

    Parameters
    ----------
    name: str
        データの名前
    trait: Optional[Mapping]
        データを入れたときの形の記録 (無ければ None)
    wanted: str
        モデルの行に, 大きさを数で書く値の名前

    Returns
    ----------
    text: str
        件ごとに形が違うのか, 形が分からないのかと, 直し方
    """
    found = (trait or {}).get("uneven")
    if not found:
        text = (f"{name} の 1 件の形が、まだ分かりません。データを入れ直すと、形"
                f"を読み込みます。入れ直さないなら、モデルの行に、{wanted} の大"
                "きさを数で書いてください。")
        return text
    shown = " と ".join(size_text(shape) for shape in found)
    if trait.get("kind"):
        text = partner_text(name, trait, wanted)
        return text
    if name not in UNEVEN_PARTS or len(found) < 2:
        text = (f"配列 {name} の形が件ごとに違うので、1 件の形が決まりません (最"
                f"も多い形は {shown})。形をそろえて保存し、データを入れ直してく"
                "ださい。")
        return text
    parts = UNEVEN_CHANNELS if name in UNEVEN_CHANNELS and (
        found[0][1:] == found[1][1:]
    ) else UNEVEN_PARTS
    reason, steps = parts[name]
    text = (f"{reason}ので、{name} の 1 件の形が決まりません (例: {shown})。デー"
            f"タの分析で「{'」か「'.join(steps)}」の手順を足してそろえ、モデル"
            f"の行には、そろえた後の {wanted} の大きさを数で書いてください。")

    return text


def partner_text(name: str, trait: Mapping, wanted: str) -> str:
    """
    組の相手の画像か音声の形が決まらない理由と, 直し方の文を作る関数

    Parameters
    ----------
    name: str
        データの名前
    trait: Mapping
        データを入れたときの形の記録 (kind と uneven のあるもの)
    wanted: str
        モデルの行に, 大きさを数で書く値の名前

    Returns
    ----------
    text: str
        文 (件と種類の違う相手は, レシピの下書きがそろえるので, ここには来ない)
    """
    part = CONTENT_NAMES[trait["kind"]]
    noun = "画像の大きさか色の形式" if part == CONTENT_NAMES["image"] else (
        "音声の長さかチャンネルの数"
    )
    step = UNEVEN_PARTS[part][1][0]
    text = (
        f"組にした{noun}がそろっていないので、{name} の 1 件の形が決まりません ("
        f"最も多い形は {size_text(trait['uneven'][0])})。データの分析で「{step}」"
        f"などの手順を足してそろえ、モデルの行には、そろえた後の {wanted} の大きさ"
        "を数で書いてください。"
    )

    return text


def unsized_message(
    guess: Shapes, name: str, unsized: Mapping[str, Mapping],
    copied: Mapping[str, str], causes: list[str]
) -> tuple[str, str]:
    """
    受け取るものと出すものの大きさが決まらないときの, 文と例を作る関数

    Parameters
    ----------
    guess: Shapes
        名前ごとの大きさ (件ごとに形の違うデータは, 最も多い形とみなしたもの)
    name: str
        モデルの名前
    unsized: Mapping[str, Mapping]
        受け取るもののうち, 大きさの決まらないもの
    copied: Mapping[str, str]
        出すもののうち, 同じ形にする相手の大きさが決まらないものから, 相手の
        名前
    causes: list[str]
        形の決まらないデータと, 直し方の文 (unknown_causes)

    Returns
    ----------
    message: str
        直す所の文
    example: str
        直した行の例
    """
    reading = guess.reading
    inputs = reading.networks[name]["inputs"]
    source = next((port["source"] for port in unsized.values()
                   if "source" in port), next(iter(copied.values()), None))
    message = (
        (f"{source} " if source else f"モデル {name} に渡す値")
        + "の大きさを、式から決められませんでした。" + "".join(causes)
    )
    if not causes:
        if unsized or not inputs:
            message += "渡す値の列の数を書いてください。"
        if copied:
            message += "出すものの大きさは、「と同じ」でなく数で書いてください。"
        message += "画像なら 3 x 64 x 64 のように書きます。"
    trees = dict(zip(inputs, passed_trees(reading, name)))
    filled = {
        key: {"shape": shown_shape(guess.tree(trees[key][0])), **port}
        if key in unsized else port for key, port in inputs.items()
    } or {"in1": {"shape": [16]}}
    example = model_example(reading, name, filled)
    for leader in copied.values():
        example = re.sub(
            rf"(?:は\s*)?(?<!\w){leader}\s*と同じ(?:形|大きさ)?",
            size_text(shown_shape(guess.named(leader))), example
        )

    return message, example


def shown_shape(sizes: Optional[list]) -> list[int]:
    """
    大きさを数で書く例に出す, 1 件の形を返す関数

    Parameters
    ----------
    sizes: Optional[list]
        値の大きさ (分からなければ None)

    Returns
    ----------
    shape: list[int]
        1 件の形. 決まらなければ, 列の数だけでも分かっていればその数, 分からな
        ければ 16
    """
    last = sizes[-1] if sizes and len(sizes) > 1 else None
    shape = item_shape(sizes) or [last if isinstance(last, int) else 16]

    return shape


def after_names(reading: Reading, book: Book) -> set[str]:
    """
    学習の後に使う値の計算に要る, 全ての名前を集める関数

    潜在表現を画像に戻すモデルのように, 学習の後にだけ使うモデルもある

    Parameters
    ----------
    reading: Reading
        読んだ行
    book: Book
        途中の量と繰り返しの式

    Returns
    ----------
    names: set[str]
        名前 (読めない式があれば, 全てのモデルを使うとみなす. その式の直す所は
        compose_uses.check_uses が伝える)
    """
    names: set[str] = set()
    for item in reading.uses.values():
        for text in (item["formula"], *item.get("beside", [])):
            try:
                tree = parse_formula(text, reading.models, mixed=True)
            except FormulaError:
                return set(reading.models)
            names |= used_names(tree, book)

    return names


def used_names(tree: ast.expr, book: Book) -> set[str]:
    """
    式の計算に要る全ての名前を, 途中の量をたどって集める関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木
    book: Book
        途中の量と繰り返しの式

    Returns
    ----------
    names: set[str]
        名前 (関数の形で呼んだモデルも含む)
    """
    names: set[str] = set()
    trees = [tree]
    while trees:
        node = trees.pop()
        found = set(called_names(node))
        for name in formula_names(node):
            found |= book.reach(name)
        for name in found - names:
            loop = book.owners.get(name)
            trees += [book.rows[name]] if name in book.rows else (
                [*loop.starts.values(), *loop.nexts.values()]
                if loop is not None else []
            )
        names |= found

    return names


def called_names(tree: ast.expr) -> list[str]:
    """
    関数の形で呼んだ名前を返す関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木

    Returns
    ----------
    names: list[str]
        関数かモデルの名前
    """
    names = [node.func.id for node in ast.walk(tree)
             if isinstance(node, ast.Call)]

    return names


def config_formula(text: str) -> str:
    """
    書いた式を, config に書く形にする関数

    Parameters
    ----------
    text: str
        式

    Returns
    ----------
    formula: str
        記号をそろえた式 (条件の = は ==, べき乗の ^ は **)
    """
    formula = clean_text(text)

    return formula
