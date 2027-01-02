# 式で使うモデルの定義 (models/*.yaml) を, 自動で書いたものか手で直したものかを見分ける
# 印を付けて書く. 下の関数は, 書き出す学習のコードにもそのまま入れる
import hashlib
import inspect
import json
import os
from pathlib import Path

# 自動で書いた定義の 1 行目の印. 続きに, 2 行目からの中身と, 書くのに使った行の
# sha256 を書く. 手で直すと中身と合わなくなるので, 手で直した定義と見分けられる
AUTO_MARK = "# 自動で書いた定義 (手で直すと, 大きさを変えても残る): "


def row_source(row: dict) -> str:
    """
    config の networks の行の sha256 を返す関数

    Parameters
    ----------
    row: dict
        networks の行 (定義の場所と, モデルが受け取るものと出すものの形, 幅など)

    Returns
    ----------
    source: str
        sha256 (項目の順が違うだけなら同じ)
    """
    text = json.dumps(row, sort_keys=True)

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def mark_line(body: str, source: str) -> str:
    """
    自動で書いた定義の 1 行目を返す関数

    Parameters
    ----------
    body: str
        2 行目からの中身
    source: str
        書くのに使った行の sha256 (row_source)

    Returns
    ----------
    line: str
        1 行目 (改行は付けない)
    """
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()

    return f"{AUTO_MARK}{digest} {source}"


def save_auto(body: str, source: str, place: Path) -> str:
    """
    自動で書いた定義を, 印を付けて保存する関数

    Parameters
    ----------
    body: str
        定義の中身 (dump_spec の値)
    source: str
        書くのに使った行の sha256 (row_source)
    place: Path
        定義の場所

    Returns
    ----------
    text: str
        保存した中身 (印の行も含む)
    """
    # 同時に動く別の学習が, 書きかけの中身を読まないように, 別の名前で書いてから替える
    text = f"{mark_line(body, source)}\n{body}"
    place.parent.mkdir(parents=True, exist_ok=True)
    part = place.with_name(f"{place.name}.{os.getpid()}.tmp")
    part.write_text(text, encoding="utf-8")
    part.replace(place)

    return text


def is_auto(text: str) -> bool:
    """
    定義が, 自動で書いたまま手で直していないものかを返す関数

    Parameters
    ----------
    text: str
        定義のファイルの中身 (印の行も含む)

    Returns
    ----------
    auto: bool
        1 行目の印が, 続きの中身と合えば True (印の無い定義は False)
    """
    mark, _, body = text.partition("\n")

    return mark.startswith(mark_line(body, ""))


def is_outdated(text: str, source: str) -> bool:
    """
    自動で書いた定義が, 今の行と違う行から書いたものかを返す関数

    Parameters
    ----------
    text: str
        定義のファイルの中身 (印の行も含む)
    source: str
        今の行の sha256 (row_source)

    Returns
    ----------
    outdated: bool
        違えば True (手で直した定義と, 印の無い定義は残すので False)
    """
    mark, _, body = text.partition("\n")

    return is_auto(text) and mark != mark_line(body, source)


def definition_part(own: bool) -> str:
    """
    学習のコードに入れる, 印と関数を返す関数

    Parameters
    ----------
    own: bool
        学習済みのものでない, 自分で組み立てるモデルがあるか

    Returns
    ----------
    text: str
        学習のコードの一部
    """
    parts = [row_source, mark_line, save_auto]
    text = (
        "\n\n# 自動で書いた定義の 1 行目の印 (続きに, 2 行目からの中身と, 書くのに使"
        f"った行の sha256)\nAUTO_MARK = \"{AUTO_MARK}\"\n"
    )
    if own:
        parts += [is_auto, is_outdated]
        text += (
            "\n# この学習が使った定義の中身 (定義の場所から). 学習の間にファイルが書き"
            "替わっても,\n# 実験にはこの学習が使ったものを残す\nUSED_SPECS: dict[str,"
            " str] = {}\n"
        )
    text += "".join(f"\n\n{inspect.getsource(part)}" for part in parts)

    return text
