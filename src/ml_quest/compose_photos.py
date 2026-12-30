# 役割「式で組み立てる」の課題で, 学習するモデルが大きい写真か長い音か立体を丸ごと受
# け取るか出すときに, メモリが足りるようにする部分. データの分析の手順の下書きで写真を
# 縮め, 1 回に渡す件数を 1 件の大きさから決める
import ast
import math
from string import Template
from typing import Iterable, Iterator, Mapping, NamedTuple, Optional

from ml_quest.compose_batch import LATENT_PART, SMALLER, Limit
from ml_quest.compose_draws import Draws
from ml_quest.compose_lines import Reading
from ml_quest.compose_making import calls_in
from ml_quest.compose_names import CONTENT_NAMES
from ml_quest.compose_public import IMAGE, SOUND, public_names
from ml_quest.compose_role import (
    data_traits, read_composed, read_shapes, takes_all_rows, used_data
)
from ml_quest.compose_rows import source_names
from ml_quest.compose_shapes import Shapes, formula_texts, use_texts
from ml_quest.compose_takes import SHAPED
from ml_quest.folder_pairs import mixed_files, paired_files
from ml_quest.formula_syntax import constant_number, parse_formula
from ml_quest.problem import content_kind_of, demonstrations_of

# 下書きで縮めた後の長い辺と, 縮めた後の辺をそろえる倍数 (モデルが 3 回まで半分にで
# きる). 短い辺が SHORT_SIDE より小さくなる, 細長い画像は縮めない
LONG_SIDE, SIDE_STEP, SHORT_SIDE = 256, 8, 64

# 学習するモデルに 1 回に通す量の上限. 空間の軸の数と, 位置の軸のある値も出すモデルか
# ごとに, 1 件の軸の長さをかけた数と件数の積で書く. 初めの形のモデルを 3 GB のメモリ
# で学習できる量にする. 写真から同じ大きさの画像を出すモデルは, 256 x 192 の 8 件なら
# 学習の全体で 2.5 GB で, 16 件では 3 GB を超えることがあった. 写真から数だけを出すモ
# デルは, 途中で小さくなるので軽く, 256 x 192 の 64 件と 1,024 x 768 の 4 件の計算が
# 0.6 GB だった. 音から同じ長さの音を出すモデルの計算は, 44,100 サンプルの 10 件で
# 1.4 GB, 16 件で 2.0 GB, 32 件では 3 GB を超えた. 音から数だけを出すモデルは, 441,000
# サンプルの 16 件で 1.3 GB だった. 立体を出すモデルは, 細かいまま学べるように, 4 GB
# までにする. 一辺が 64 の 2 件が 3.6 GB, 48 の 2 件が 2.2 GB, 32 の 4 件と 16 の 32 件
# が 2.0 GB で, 96 の立体を 2 つ受け取ると 1 件でも 4 GB を超えた. 立体から数だけを出
# すモデルは, 64 の 16 件が 2.1 GB, 128 の 1 件が 2.8 GB で, 128 の 2 件では 3 GB を超
# えた. 測っていない軸の数では, 件数を減らさない
AMOUNTS = {
    (1, True): 10 * 44_100, (1, False): 16 * 441_000,
    (2, True): 768 * 512, (2, False): 8 * 1024 * 768,
    (3, True): 2 * 64 ** 3, (3, False): 8 * 64 ** 3
}

# メモリに収まっても, 計算に時間がかかるので, 1 回に渡す量をここまでにするもの. 更新
# の回数は件数を増やしても減らないので, 件数を増やした分だけ学習が長くなる. 立体を出
# すモデルの更新 1 回は, 一辺が 32 の 4 件で 0.12 秒, 16 件で 0.44 秒だった. 大きい立
# 体でも, KEPT_ITEMS 件は渡す
QUICK = {(3, True): 4 * 32 ** 3}
KEPT_ITEMS = 2

# 範囲から 1 回に引く点の数の, 学習での値と, 検証とテストでの値 (書かないときに
# ML-Found が使う値)
POINTS, CHECK_POINTS = 512, 2000

# 点ごとに画像などを作るモデルに, 検証とテストで 1 回に通す量の上限が, 学習での上限の
# 何倍か. 検証とテストでは, 途中の値を残さない. 立体では, 計算に使う場所が途中の値よ
# り大きくなる PC があるので, 学習と同じ数にする (24 x 24 x 24 の 9 点で 1.7 GB だった)
CHECK_TIMES = {1: 4, 2: 4, 3: 1}

# 書き出しの手順で大きさが変わったときに, 1 回に渡す件数を決め直す, 音の長さと立体の一
# 番長い辺の下限 (写真では LONG_SIDE)
LONG_WAVE, VOLUME_SIDE = 4096, 16

# 位置の軸が無いので, 大きさから件数を決めない種類
PLACELESS = ("vector", "coordinate", "series", "points")

# 縮めた写真と粗くした格子でも同じ意味になる計算. 番号で選ぶ式, 位置を並べる式, 画素の
# 数で幅を決めるぼかしなどは, 大きさが変わると別の計算になる. 隣との差 (diff) は, 写真
# だけで使ってよい (格子では, 割る間隔も変わる)
STEADY = frozenset((
    "mean", "sum", "max", "min", "var", "std", "norm", "count", "abs", "sqrt",
    "exp", "log", "sin", "cos", "tan", "tanh", "sigmoid", "relu", "softplus",
    "softmax", "log_softmax", "cdf", "sign", "clip", "where", "cat", "stack",
    "real", "imag", "conj", "angle", "complex", "polar", "mse", "mae", "huber",
    "bce", "kl", "logp", "gauss_kl", "nce", "cosine", "stop", "noise",
    "uniform_noise"
))

# 大きい写真のそろえ方を伝える, データの分析と書き出しの手順の文
SHRUNK_NOTE = (
    "写真が {before} と大きいので、書き出しの手順の下書きに、「画像のリサイズ」で "
    "{after} に縮める手順を入れてあります。{results}細かい所を見分ける課題なら、「画"
    "像のリサイズ」の幅と高さを大きくするか、手順を外してください。写真の大きさを変え"
    "ると、1 回に渡す件数も、学習の始めに自動で変わります。"
)

# 音声と組にした写真では, 手順が「書き出す材料」に入り, 数だけを変えられる
SHRUNK_PLACES = (
    ("書き出しの手順の下書きに", "データの分析の「書き出す材料」の下書きに"),
    ("大きくするか、手順を外してください", "大きくしてください")
)
SHRUNK_RESULT = "{names}も、この大きさになります。"
LARGE_NOTE = (
    "写真が {before} と大きく、モデルが丸ごと計算するので、学習に多くのメモリと時間"
    "が要ります。細かい所を見分けなくてよい課題なら、「画像のリサイズ」の手順を足し"
    "て、写真を小さくしてください。式に画素の番号や数を書いているなら、変えた後の大"
    "きさに合わせてください。1 回に渡す件数は、学習の始めに、写真の大きさに合わせて"
    "自動で変わります。"
)

# 大きさのそろわない写真では, 「画像のリサイズ」がもう下書きに入っている
FITTED_PLACE = ("「画像のリサイズ」の手順を足して、写真を小さくしてください",
                "「画像のリサイズ」の幅と高さを小さくしてください")

# config の data に足す, 1 回に渡す量の上限
ROOM_LINE = Template(
    "  # 1 件の画素の数 (音ではサンプルの数, 立体では点の数) と, 1 回に渡す件数をか"
    "けた\n  # 数の, データごとの上限. データの分析で 1 件の大きさを変えると, この数"
    "に収まる\n  # ように, 学習の始めに batch_size を決め直す\n$room\n"
)
LIGHT_LINE = Template(
    "  # メモリに収まっても, 立体の計算には時間がかかるので, 1 回に渡すのはこの数まで"
    "に\n  # する (大きい立体でも $kept 件は渡す). 更新の回数は, 件数を増やしても減ら"
    "ない\n$light\n"
)

# データセットを読んだ後で, 1 回に渡す件数を決め直す関数. 前処理は config を書き出し
# た後に変えられるので, 学習のコードが実際の大きさを見る. エポック数は, 更新の回数が
# 大きく変わらないように, 書き出すときと同じ下と上の間で決め直す
ROOM_PART = Template('''

def fit_batch(cfg: Any, diff: dict, tensors: dict) -> None:
    """
    1 件の大きさが config を書いたときと違えば, 1 回に渡す件数を決め直す関数

    更新の回数が変わりすぎないように, エポック数も変える. 学習を始めるときに変えた
    値は, そのまま使う

    Parameters
    ----------
    cfg: Any
        config (data.batch_size と trainer.epochs を書き替える)
    diff: dict
        config の基準から変えた値 (決め直した値を書き足す)
    tensors: dict
        分割の名前から, 名前を付けたデータ

    Returns
    ----------
    None
    """
    # 渡せる件数が一番少ないデータに合わせる. 数で書いた大きさの値を計算するモデルは,
    # データを小さくしても軽くならないので, そのモデルに渡せる件数も超えない
    usual, epochs = int(cfg.data.batch_size), int(cfg.trainer.epochs)
    rooms, light = cfg.data.batch_room, cfg.data.get("batch_light") or {}
    counts = []
    for name in rooms:
        shape = tensors["train"][name].shape
        size = shape[2:].numel()
        count = int(rooms[name]) // size
        if name in light:
            count = min(count, max(int(light[name]) // size, $kept))
        counts.append((count, tuple(shape)))
    count, shape = min(counts)
    count = min(max(count, 1), $most)
    if count == usual or "data.batch_size" in diff:
        return
    changed = {"data.batch_size": (usual, count)}
    if "trainer.epochs" not in diff:
        before, after = (-(-shape[0] // size) for size in (usual, count))
        changed["trainer.epochs"] = (
            epochs, min(max(-(-epochs * before // after), $least), $longest)
        )
    changed = {key: pair for key, pair in changed.items()
               if pair[0] != pair[1]}
    for key, (old, new) in changed.items():
        OmegaConf.update(cfg, key, new)
        diff[key] = {"default": old, "experiment": new}
    titles = {"data.batch_size": "1 回に渡す件数 (バッチサイズ)",
              "trainer.epochs": "エポック数"}
    told = ", ".join(f"{titles[key]}を {old} から {new} に"
                     for key, (old, new) in changed.items())
    print(f"1 件の大きさが {' x '.join(map(str, shape[2:]))} なので, メモリが足りる"
          f"ように, {told}変えました. 自分で決めるときは, 学習を起動する画面の「調"
          "整する」で変えてください.")
''')


class Port(NamedTuple):
    # 学習するモデルの名前と, 受け取るものか出すもの 1 つの, 1 件の形 (分からなければ
    # None), その形をデータから決めるなら, データの名前 (数で決まっていれば None), 出
    # すものか
    model: str
    shape: Optional[list]
    data: Optional[str]
    made: bool


class PointCounts(NamedTuple):
    # 範囲から 1 回に引く点の数の, 学習での値と, 検証とテストでの値, そう決めたモデル
    count: int
    checks: int
    model: str


def learned_ports(reading: Reading, shapes: Shapes) -> list[Port]:
    """
    学習するモデルが位置の軸のある値を受け取るか出す所を, 全て返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    shapes: Shapes
        名前ごとの大きさ

    Returns
    ----------
    ports: list[Port]
        受け取るものと出すもの (数の並び, 座標, 点の集まりは入らない)
    """
    ports = []
    for name, network in reading.networks.items():
        for part, port in [(part, port) for part in ("inputs", "outputs")
                           for port in network.get(part, {}).values()]:
            source = port.get("data", port.get("like", port.get("source")))
            if "formula" in port or port.get("kind") in PLACELESS:
                continue
            held = "shape" not in port and source in shapes.data
            ports.append(Port(
                name, shapes.data[source] if held else shapes.item(port),
                source if held else None, part == "outputs"
            ))

    return ports


def model_amounts(
    ports: list[Port], table: Mapping[tuple[int, bool], int] = AMOUNTS
) -> dict[str, dict[int, int]]:
    """
    学習するモデルごとに, 1 回に通す量の上限を返す関数

    Parameters
    ----------
    ports: list[Port]
        learned_ports の結果
    table: Mapping[tuple[int, bool], int] = AMOUNTS
        空間の軸の数と, 位置の軸のある値も出すモデルかから, 量の上限

    Returns
    ----------
    amounts: dict[str, dict[int, int]]
        モデルの名前から, 空間の軸の数ごとの table の値
    """
    # 2 つの軸の形は, 後ろが長いときだけ, 音のように位置の軸のある値とみなす (16 個
    # の時刻の 2 つの数などは, 途中で小さくなるモデルが出す)
    made = {
        1: {port.model for port in ports if port.made and (
            port.shape is None or len(port.shape) > 2
            or len(port.shape) == 2 and port.shape[0] <= port.shape[1]
        )},
        2: {port.model for port in ports
            if port.made and (port.shape is None or len(port.shape) > 2)}
    }
    made[3] = made[2]
    amounts = {
        port.model: {axes: amount for (axes, gives), amount in table.items()
                     if gives == (port.model in made[axes])}
        for port in ports
    }

    return amounts


def sizing_data(
    problem: dict, reading: Reading, ports: list[Port]
) -> list[list[str]]:
    """
    学習するモデルが受け取るものと出すものごとに, 大きさを決めるデータの名前を返す関数

    ノイズを足した写真のように, データから計算した値は, データを小さくすると一緒に小
    さくなる. 数で書いた大きさは変わらない. 見分けるために, データを大きくした問題を
    読み直す

    Parameters
    ----------
    problem: dict
        問題の設定
    reading: Reading
        読んだ行 (直す所の無いもの)
    ports: list[Port]
        learned_ports の結果

    Returns
    ----------
    names: list[list[str]]
        ports の並びの, 位置の軸の長さが同じデータの名前 (データを大きくしても変わら
        ないものと, 同じ長さのデータが無いものでは空)
    """
    names = [[] if port.data is None else [port.data] for port in ports]
    shapes = read_shapes(problem, reading)
    for name in used_data(problem, reading):
        sides = (shapes.get(name) or [])[1:]
        alike = [port.data is None and (port.shape or [])[1:] == sides
                 for port in ports]
        if not sides or not any(alike):
            continue
        larger = resized_problem(problem, source_names(reading.rows, [name]),
                                 [2 * side for side in sides])
        fresh = read_composed(larger)
        others = learned_ports(fresh, Shapes(
            fresh, read_shapes(larger, fresh)
        ))
        for found, same, port, other in zip(names, alike, ports, others):
            if same and other.shape != port.shape:
                found.append(name)

    return names


def amount_limit(
    problem: dict, reading: Reading, usual: int, fixed: bool = False
) -> Optional[Limit]:
    """
    学習するモデルが丸ごと計算する 1 件の大きさから, 1 回に渡す件数を決める関数

    Parameters
    ----------
    problem: dict
        問題の設定 (下書きで写真を縮める課題では, shrunk_problem の結果)
    reading: Reading
        読んだ行 (直す所の無いもの)
    usual: int
        ほかの課題の件数
    fixed: bool = False
        データの大きさを変えても変わらないものだけを見るか

    Returns
    ----------
    limit: Optional[Limit]
        件数と, そう決めたモデル (usual のままでよければ None)
    """
    ways = {IMAGE: SMALLER[LATENT_PART], SOUND: SMALLER[SOUND]}.get(
        content_kind_of(problem)
    )
    ports = learned_ports(reading, Shapes(
        reading, read_shapes(problem, reading)
    ))
    amounts, quick = model_amounts(ports), model_amounts(ports, QUICK)
    if fixed:
        ports = [port for port, names in zip(
            ports, sizing_data(problem, reading, ports)
        ) if not names]
    limit = smallest_limit(ports, amounts, quick, usual, ways)

    return limit


def smallest_limit(
    ports: list[Port], amounts: dict[str, dict[int, int]],
    quick: dict[str, dict[int, int]], usual: int, ways: Optional[str] = None
) -> Optional[Limit]:
    """
    モデルが受け取るものと出すものの大きさから, 1 回に計算する数を決める関数

    Parameters
    ----------
    ports: list[Port]
        大きさを見る, 受け取るものと出すもの
    amounts: dict[str, dict[int, int]]
        model_amounts の結果
    quick: dict[str, dict[int, int]]
        QUICK を渡した model_amounts の結果
    usual: int
        モデルの計算が軽いときの数
    ways: Optional[str] = None
        数を増やす方法 (None なら, モデルを小さくする)

    Returns
    ----------
    limit: Optional[Limit]
        一番少ない数と, そう決めたモデル (usual のままでよければ None)
    """
    limits = []
    for port in ports:
        axes = (port.shape or [])[1:]
        amount, size = amounts[port.model].get(len(axes)), math.prod(axes)
        if amount is not None:
            light = quick[port.model].get(len(axes), amount)
            count = min(amount // size, max(light // size, KEPT_ITEMS))
            limits.append(Limit(
                max(count, 1), port.model,
                ways or f"モデル {port.model} を小さくする", True
            ))
    limit = min(limits, default=None)
    if limit is not None and limit.count >= usual:
        limit = None

    return limit


def point_counts(problem: dict, reading: Reading) -> Optional[PointCounts]:
    """
    範囲の座標から計算した値を渡すモデルの大きさから, 1 回に引く点の数を決める関数

    点 1 つごとに画像や立体を作るモデルは, 件ごとに作るモデルと同じだけメモリを使う.
    点ごとに数だけを答えるモデル (方程式を満たす場など) では減らさない

    Parameters
    ----------
    problem: dict
        問題の設定
    reading: Reading
        読んだ行 (直す所の無いもの)

    Returns
    ----------
    counts: Optional[PointCounts]
        点の数と, そう決めたモデル (どちらの数も減らさなくてよければ None)
    """
    shapes = read_shapes(problem, reading)
    ports = learned_ports(reading, Shapes(reading, shapes))
    if not reading.places or not ports:
        return None
    draws, places = Draws(reading, shapes), {*reading.places}
    trees = [parse_formula(item["formula"], reading.models, mixed=True)
             for item in (*reading.terms.values(),
                          *reading.measures.values())]
    called = {
        call.model for call in calls_in(draws, trees)
        if any(draws.used(value) & places for value in call.inputs)
    }
    amounts, quick = model_amounts(ports), model_amounts(ports, QUICK)
    ports = [port for port in ports if port.model in called]
    learned = smallest_limit(ports, amounts, quick, POINTS)
    checked = smallest_limit(ports, {
        model: {axes: amount * CHECK_TIMES[axes]
                for axes, amount in rooms.items()}
        for model, rooms in amounts.items()
    }, quick, CHECK_POINTS)
    counts = None if learned is None and checked is None else PointCounts(
        POINTS if learned is None else learned.count,
        CHECK_POINTS if checked is None else checked.count,
        (learned or checked).model
    )

    return counts


def amount_room(
    problem: dict, reading: Reading,
    table: Mapping[tuple[int, bool], int] = AMOUNTS
) -> Optional[dict[str, int]]:
    """
    データの大きさが変わっても 1 回に渡す件数を決め直せるように, 学習のコードに渡す
    量の上限を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (下書きで写真を縮める課題では, shrunk_problem の結果)
    reading: Reading
        読んだ行 (直す所の無いもの)
    table: Mapping[tuple[int, bool], int] = AMOUNTS
        空間の軸の数と, 位置の軸のある値も出すモデルかから, 量の上限

    Returns
    ----------
    rooms: Optional[dict[str, int]]
        データの名前から, その大きさの値を計算するモデルの上限の, 一番小さいもの. モデ
        ルが写真か音か立体を丸ごと計算し, その写真の長い辺が LONG_SIDE 以上か, 音の
        長さが LONG_WAVE 以上か, 立体の長い辺が VOLUME_SIDE 以上か, 大きさがそろって
        いないときだけ (ほかの課題では None)
    """
    traits = data_traits(problem)
    if not traits or takes_all_rows(problem, reading):
        return None
    ports, varied = learned_ports(reading, Shapes(
        reading, read_shapes(problem, reading)
    )), False
    amounts, rooms = model_amounts(ports, table), {}
    least = {1: LONG_WAVE, 2: LONG_SIDE, 3: VOLUME_SIDE}
    for port, name in [
        (port, name) for port, names in zip(
            ports, sizing_data(problem, reading, ports)
        ) for name in names
    ]:
        uneven = traits.get(name, {}).get("uneven") or []
        axes = max((shape[1:] for shape in [port.shape, *uneven] if shape),
                   key=math.prod, default=[])
        amount = amounts[port.model].get(len(axes))
        if amount is not None:
            rooms[name] = min(amount, rooms.get(name, amount))
            varied = varied or port.shape is None or (
                max(axes) >= least[len(axes)]
            )

    return rooms if varied else None


def shrinking_step(problem: dict) -> Optional[dict]:
    """
    大きい写真を縮める, データの分析の手順を返す関数

    縮めると別の計算になる式のある課題と, 大きさを数で書いた課題では縮めない

    Parameters
    ----------
    problem: dict
        問題の設定 (式に直す所の無いもの)

    Returns
    ----------
    step: Optional[dict]
        「画像のリサイズ」の手順 (縦と横の比は変えない. 縮めなければ None)
    """
    reading = read_composed(problem)
    sides = large_sides(problem, reading)
    if sides is None or public_names(reading, IMAGE) or (
        demonstrations_of(problem)
    ):
        return None
    size = small_sides(sides)
    if min(size) < SHORT_SIDE:
        return None

    # 件の側の手順は, 組にした画像にも同じ値でかかる. 組にした配列にはかからない
    shapes = Shapes(reading, read_shapes(problem, reading))
    names = picture_names(problem, reading)
    pictures = [(shapes.data.get(name) or [])[1:] for name in names]
    fixed = [
        *(shapes.data.get(name) for name in used_data(problem, reading)
          if name not in (*names, *reading.rows)),
        *(item.get("shape") for item in reading.unknowns.values())
    ]
    step = None
    if all(is_shrinkable(picture, sides, size) for picture in pictures) and (
        not any(has_sides(shape, pictures) for shape in fixed)
    ) and not enlarges(learned_ports(reading, shapes)) and (
        is_steady(reading, shapes, pictures)
    ) and fits_after(problem, names, [
        picture for picture in pictures if picture != size
    ], size):
        step = {"op": "resize", "width": size[1], "height": size[0]}

    return step


def small_sides(sides: list[int]) -> list[int]:
    """
    大きい写真の長い辺を LONG_SIDE にした, 高さと幅を返す関数

    Parameters
    ----------
    sides: list[int]
        高さと幅

    Returns
    ----------
    size: list[int]
        縮めた高さと幅 (SIDE_STEP の倍数)
    """
    rate = LONG_SIDE / max(sides)
    size = [max(round(side * rate / SIDE_STEP), 1) * SIDE_STEP
            for side in sides]

    return size


def is_shrinkable(
    picture: list[int], sides: list[int], size: list[int]
) -> bool:
    """
    画像を, 広げたり形をゆがめたりせずに, 縮めた後の大きさにできるかを返す関数

    写真より粗い深度の画像との組では, 写真を深度の大きさまで縮めてよい

    Parameters
    ----------
    picture: list[int]
        画像の高さと幅 (大きさがそろっていなければ空)
    sides: list[int]
        一番大きい写真の高さと幅
    size: list[int]
        縮めた後の高さと幅

    Returns
    ----------
    able: bool
        できるなら True
    """
    able = len(picture) == 2 and all(
        side >= small for side, small in zip(picture, size)
    ) and abs(picture[0] / picture[1] * sides[1] / sides[0] - 1) < 0.02

    return able


def enlarges(ports: list[Port]) -> bool:
    """
    受け取る画像より大きい画像を出すモデルがあるかを返す関数

    粗い写真から細かい写真を作る課題では, 同じ大きさに縮めると課題が無くなる

    Parameters
    ----------
    ports: list[Port]
        learned_ports の結果

    Returns
    ----------
    larger: bool
        あれば True (画像を受け取らずに画像を出すモデルは数えない)
    """
    pixels: dict[tuple[str, bool], int] = {}
    for port in ports:
        if port.shape and len(port.shape) == 3:
            key = (port.model, port.made)
            pixels[key] = max(pixels.get(key, 0), math.prod(port.shape[1:]))
    larger = any(made and count > pixels.get((model, False), count)
                 for (model, made), count in pixels.items())

    return larger


def picture_names(problem: dict, reading: Reading) -> list[str]:
    """
    式で使うデータのうち, 一緒に大きさをそろえる画像の名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    reading: Reading
        読んだ行

    Returns
    ----------
    names: list[str]
        件の側の画像と, 組にした画像の名前 (前後の行の画像を使うなら, 元の画像).
        件が音声なら, 相手の画像の名前
    """
    used = source_names(reading.rows, used_data(problem, reading))
    if content_kind_of(problem) == IMAGE:
        paired = paired_files(problem, used)
        names = [name for name in used
                 if name == CONTENT_NAMES[IMAGE] or name in paired]
    else:
        names = [name for name, kind in mixed_files(problem, used).items()
                 if kind == IMAGE]

    return names


def resized_problem(problem: dict, names: list[str], size: list[int]) -> dict:
    """
    画像の大きさを変えた後の, 問題の設定を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定
    names: list[str]
        大きさを変える画像の名前
    size: list[int]
        変えた後の高さと幅

    Returns
    ----------
    changed: dict
        1 件の形の記録だけを変えた問題の設定 (元の辞書は変えない)
    """
    shapes = dict(problem["data"]["shapes"])
    for name in names:
        shapes[name] = {**shapes[name],
                        "shape": [shapes[name]["shape"][0], *size]}
    changed = {**problem, "data": {**problem["data"], "shapes": shapes}}

    return changed


def fits_after(
    problem: dict, names: list[str], before: list[list[int]], size: list[int]
) -> bool:
    """
    写真を縮めた後も, 式とモデルの大きさが合うかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    names: list[str]
        縮める画像の名前
    before: list[list[int]]
        画像ごとの, 元の高さと幅
    size: list[int]
        縮めた後の高さと幅

    Returns
    ----------
    fits: bool
        直す所が無く, 元の大きさを数で書いたモデルも無ければ True
    """
    changed = resized_problem(problem, names, size)
    reading = read_composed(changed)
    ports = learned_ports(reading, Shapes(
        reading, read_shapes(changed, reading)
    ))
    fits = not (reading.faults or reading.unfit) and not any(
        has_sides(port.shape, before) for port in ports
    )

    return fits


def shrunk_problem(problem: dict) -> dict:
    """
    下書きで写真を縮める課題なら, 縮めた後の大きさにした問題の設定を返す関数

    学習のコードと config は, 縮めた写真に合わせて書き出す

    Parameters
    ----------
    problem: dict
        問題の設定 (式に直す所の無いもの)

    Returns
    ----------
    shrunk: dict
        問題の設定 (縮めなければ, 渡したもの)
    """
    step, shrunk = shrinking_step(problem), problem
    if step:
        shrunk = resized_problem(
            problem, picture_names(problem, read_composed(problem)),
            [step["height"], step["width"]]
        )

    return shrunk


def large_sides(problem: dict, reading: Reading) -> Optional[list[int]]:
    """
    学習するモデルが丸ごと計算する大きい写真の, 高さと幅を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    reading: Reading
        読んだ行 (直す所の無いもの)

    Returns
    ----------
    sides: Optional[list[int]]
        高さと幅 (写真の課題でないか, 長い辺が LONG_SIDE までなら None)
    """
    pictures = picture_names(problem, reading)
    if content_kind_of(problem) != IMAGE and not pictures:
        return None
    ports = learned_ports(reading, Shapes(
        reading, read_shapes(problem, reading)
    ))
    if mixed_files(problem, used_data(problem, reading)):
        # 音から計算した, 周波数と時刻の表などを, 写真と取り違えない
        ports = [port for port, names in zip(
            ports, sizing_data(problem, reading, ports)
        ) if {*names} & {*pictures}]
    sides = max((port.shape[1:] for port in ports
                 if port.shape and len(port.shape) == 3),
                key=math.prod, default=None)
    if sides is not None and max(sides) <= LONG_SIDE:
        sides = None

    return sides


def has_sides(shape: Optional[list], pictures: list[list[int]]) -> bool:
    """
    形の終わりの軸が, 画像か格子のどれかの大きさと同じかを返す関数

    Parameters
    ----------
    shape: Optional[list]
        形
    pictures: list[list[int]]
        画像ごとの高さと幅か, 格子の軸ごとの点の数

    Returns
    ----------
    same: bool
        同じなら True
    """
    sizes = list(shape or [])
    same = any(sizes[-len(picture):] == picture for picture in pictures)

    return same


def is_steady(
    reading: Reading, shapes: Shapes, pictures: list[list[int]]
) -> bool:
    """
    写真を縮めても, 全ての式が同じ意味の計算になるかを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    shapes: Shapes
        名前ごとの大きさ
    pictures: list[list[int]]
        画像ごとの高さと幅

    Returns
    ----------
    steady: bool
        どの式も is_tied でなければ True
    """
    steady = not any(
        is_tied(text, shapes, pictures, (*STEADY, "diff"))
        for text in (*formula_texts(reading), *use_texts(reading))
    )

    return steady


def is_tied(
    text: str, shapes: Shapes, pictures: list[list[int]],
    steady: Iterable[str] = STEADY
) -> bool:
    """
    写真を縮めるか格子を粗くすると, 別の意味になる計算が式にあるかを返す関数

    Parameters
    ----------
    text: str
        式
    shapes: Shapes
        名前ごとの大きさ
    pictures: list[list[int]]
        画像ごとの高さと幅か, 格子の軸ごとの点の数
    steady: Iterable[str] = STEADY
        大きさが変わっても同じ意味になる関数

    Returns
    ----------
    tied: bool
        写真か格子と同じ大きさの値を, モデルと steady の関数と四則と, チャンネルを選
        ぶ添字のほかに渡すなら True
    """
    reading, tied = shapes.reading, False
    draws = Draws(reading, {})
    data = {name for name, shape in shapes.data.items()
            if has_sides(shape, pictures)}
    for node in valued_nodes(
        parse_formula(text, reading.models, mixed=True)
    ):
        given = []
        if isinstance(node, ast.Subscript):
            given = [] if picks_channels(node, shapes, pictures) else (
                [node.value]
            )
        elif isinstance(node, ast.BinOp) and (
            isinstance(node.op, ast.MatMult)
        ):
            given = [node.left, node.right]
        elif isinstance(node, ast.Call) and (
            node.func.id not in (*steady, *reading.models)
        ):
            given = [*node.args, *(item.value for item in node.keywords)]
        for part in given:
            size = shapes.tree(part)
            # 大きさが分からない値は, 写真か格子から計算したかで見分ける
            tied = tied or bool(
                data & draws.used(part) if size is None
                else has_sides(size, pictures)
            )

    return tied


def valued_nodes(tree: ast.AST) -> Iterator[ast.AST]:
    """
    値が結果に効く部品だけを, 式の構文木からたどる関数

    乱数を引く関数に渡した値と, 0 を掛けた値は, 大きさの見本にしか使わない. 1 回に渡
    す件数だけの乱数や 1 の列 (uniform(件数, 1), ones(件数, 1) など) は, 式を読むとき
    に, データの角の値を見本にした, この形に直してある

    Parameters
    ----------
    tree: ast.AST
        式の構文木

    Yields
    ----------
    node: ast.AST
        部品 (大きさの見本の中は含めない)
    """
    rest = [tree]
    while rest:
        node = rest.pop()
        yield node
        sampled = isinstance(node, ast.Call) and node.func.id in SHAPED
        emptied = isinstance(node, ast.BinOp) and (
            isinstance(node.op, ast.Mult)
        ) and 0 in (constant_number(node.left), constant_number(node.right))
        if not sampled and not emptied:
            rest += ast.iter_child_nodes(node)


def picks_channels(
    node: ast.Subscript, shapes: Shapes, pictures: list[list[int]]
) -> bool:
    """
    件とチャンネルだけを選び, 位置の軸はそのまま残す添字かを返す関数

    Parameters
    ----------
    node: ast.Subscript
        添字の構文木. 例: array[:, 0], array[:, 0:3, :, :]
    shapes: Shapes
        名前ごとの大きさ
    pictures: list[list[int]]
        画像ごとの高さと幅か, 格子の軸ごとの点の数

    Returns
    ----------
    picked: bool
        そうなら True (元の大きさが分からなければ False)
    """
    sizes, index = shapes.tree(node.value), node.slice
    places = next((len(picture) for picture in pictures
                   if has_sides(sizes, [picture])), None)
    if places is None:
        return False
    parts = index.elts if isinstance(index, ast.Tuple) else [index]
    picked = all(
        isinstance(part, ast.Slice) or constant_number(part) is not None
        for part in parts
    ) and all(
        isinstance(part, ast.Slice)
        and part.lower is part.upper is part.step is None
        for part in parts[len(sizes) - places:]
    )

    return picked


def photos_text(problem: dict) -> str:
    """
    大きい写真のそろえ方を伝える文を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (式に直す所の無いもの)

    Returns
    ----------
    text: str
        画面の文 (大きい写真をモデルが丸ごと計算する課題でなければ空)
    """
    reading, text = read_composed(problem), ""
    sides = large_sides(problem, reading)
    step = shrinking_step(problem)
    if step:
        ports = learned_ports(reading, Shapes(
            reading, read_shapes(problem, reading)
        ))
        files = paired_files(problem, used_data(problem, reading))
        names = [word for word, found in (
            ("組にした画像", files), ("モデルが出す画像", [
                port for port in ports
                if port.made and len(port.shape or []) == 3
            ])
        ) if found]
        text = SHRUNK_NOTE.format(
            before=sides_text(sides),
            after=sides_text([step["height"], step["width"]]),
            results=SHRUNK_RESULT.format(names="も、".join(names))
            if names else ""
        )
        if content_kind_of(problem) != IMAGE:
            for before, after in SHRUNK_PLACES:
                text = text.replace(before, after)
    elif sides and not public_names(reading, IMAGE) and (
        not demonstrations_of(problem)
    ):
        text = LARGE_NOTE.format(before=sides_text(sides))
        traits = data_traits(problem)
        if any("fitted" in traits[name]
               for name in picture_names(problem, reading)):
            text = text.replace(*FITTED_PLACE)

    return text


def sides_text(sides: list[int]) -> str:
    """
    高さと幅を, 画面に出す文字にする関数

    Parameters
    ----------
    sides: list[int]
        高さと幅

    Returns
    ----------
    text: str
        幅 x 高さ (「画像のリサイズ」の欄と同じ順)
    """
    text = " x ".join(f"{side:,}" for side in reversed(sides))

    return text
