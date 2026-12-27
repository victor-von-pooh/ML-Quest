"""
データを開けなかったエラーを, 画面に出す日本語の理由と直し方に変える
モジュール
"""
import os
from pathlib import Path
import shutil
from typing import Optional

# コピーできなかったファイルのうち, 文に名前を出す数 (残りは「など」)
SHOWN_FILES = 3

# 権限が無いときの直し方 (ML-EDA の場所の確認と同じ文)
GRANT = "権限を付けてから、選び直してください。"


def open_reason(
    error: Exception, location: Path, target: Optional[Path] = None
) -> str:
    """
    データを開けなかった理由と直し方の文を返す関数

    OS のエラーの文は英語で, ファイルの場所も長いまま入る. 何をすれば直るかが
    分からないので, よく起きる 3 つ (場所が無い, 権限が無い, ファイルと
    フォルダの取り違え) を日本語にする

    Parameters
    ----------
    error: Exception
        起きたエラー
    location: Path
        選んだデータの場所
    target: Optional[Path] = None
        コピー先のディレクトリ (コピーしなければ None)

    Returns
    ----------
    reason: str
        理由と直し方 (OS のエラーでなければ, エラーの文のまま)
    """
    # ML-EDA が日本語で書いたエラー (errno が無い) は, 選んだ場所が在れば
    # そのまま
    if isinstance(error, shutil.Error):
        reason = copy_reason(error, location)
        return reason
    found = os.path.exists(location)
    if not isinstance(error, OSError) or (error.errno is None and found):
        reason = str(error)
        return reason

    # エラーの起きた場所. コピー先なら, 選び直しても直らないので分ける
    place = (Path(os.fsdecode(error.filename))
             if isinstance(error.filename, (str, bytes)) else location)
    if target is not None and place.is_relative_to(target):
        reason = (f"コピー先の {target.name} に書き込めません。コピー先の権限と"
                  "空きを確認してください。")
        return reason
    if isinstance(error, PermissionError):
        reason = locked_reason(closed_place(place))
        return reason
    if isinstance(error, IsADirectoryError):
        reason = (f"{place.name} はファイルではなくフォルダです。中のファイルを"
                  "選び直してください。")
        return reason
    if isinstance(error, (FileNotFoundError, NotADirectoryError)):
        reason = missing_reason(place)
        return reason
    detail = error.strerror or str(error)
    reason = (f"{place.name} を読む途中でエラーが起きました ({detail})。別の場所"
              "にコピーしてから、選び直してください。")

    return reason


def missing_reason(place: Path) -> str:
    """
    見つからない場所の, 理由と直し方の文を返す関数

    Parameters
    ----------
    place: Path
        見つからなかった場所

    Returns
    ----------
    reason: str
        理由と直し方
    """
    # 途中がファイルなら, フォルダと取り違えた場所
    file = next((item for item in (place, *place.parents)
                 if os.path.isfile(item)), None)
    if file is not None:
        reason = (f"{file.name} はフォルダではなくファイルです。{file.name} を"
                  "選び直してください。")
        return reason
    reason = (f"{place.name} が見つかりません。移したか名前を変えた場合は、今の"
              "場所を選び直してください。")

    return reason


def closed_place(place: Path) -> Path:
    """
    権限の無い場所を, 上のフォルダからたどって返す関数

    フォルダを開けないと, 中のファイルのエラーになる. 権限を付ける相手は
    そのフォルダなので, 名前を取り違えないため

    Parameters
    ----------
    place: Path
        エラーの起きた場所

    Returns
    ----------
    closed: Path
        権限の無いフォルダかファイル (見分けられなければ place)
    """
    # 途中のフォルダは中に入る権限, その場所は読む権限
    closed = next((folder for folder in reversed(place.parents)
                   if not os.access(folder, os.X_OK)), place)

    return closed


def locked_reason(place: Path) -> str:
    """
    権限の無い場所の, 理由と直し方の文を返す関数

    Parameters
    ----------
    place: Path
        権限の無いフォルダかファイル

    Returns
    ----------
    reason: str
        理由と直し方 (言い方は ML-EDA の場所の確認にそろえる)
    """
    # フォルダは, 開けないのが中のファイルであることも伝える
    inside = "中を" if os.path.isdir(place) else ""
    reason = f"{place.name} は、読み出しの権限が無くて{inside}読めません。{GRANT}"

    return reason


def copy_reason(error: shutil.Error, location: Path) -> str:
    """
    フォルダのコピーで写せなかったファイルについて, 理由と直し方の文を返す
    関数

    shutil.copytree は写せなかった全てのファイルの (元, 先, 理由) を並べた
    エラーを出し, そのまま文にすると Python の並びになるため

    Parameters
    ----------
    error: shutil.Error
        コピーのエラー
    location: Path
        選んだデータの場所

    Returns
    ----------
    reason: str
        理由と直し方
    """
    # 読めないファイルがあれば権限の文に, 無ければ (リンクの先が無いなど)
    # 写せなかったファイルの名前だけ
    rows = error.args[0] if isinstance(error.args[0], list) else []
    failed = [Path(row[0]) for row in rows]
    closed = [file for file in failed
              if os.path.exists(file) and not os.access(file, os.R_OK)]
    names = sorted({relative_name(file, location)
                    for file in closed or failed})
    shown = "、".join(names[:SHOWN_FILES])
    more = " など" if len(names) > SHOWN_FILES else ""
    if closed:
        reason = (f"{location.name} には、読み出しの権限が無くて読めないファイル"
                  f"が {len(names)} 個あります ({shown}{more})。{GRANT}")
        return reason
    reason = (f"{location.name} には、コピーできないファイルが {len(names)} 個"
              f"あります ({shown}{more})。開けるかを確認してから、選び直して"
              "ください。")

    return reason


def relative_name(file: Path, location: Path) -> str:
    """
    選んだフォルダから見たファイルの名前を返す関数

    Parameters
    ----------
    file: Path
        ファイル
    location: Path
        選んだフォルダ

    Returns
    ----------
    name: str
        フォルダからの相対の場所 (フォルダの外なら, ファイルの名前)
    """
    # 長い絶対の場所は出さない
    name = (file.relative_to(location).as_posix()
            if file.is_relative_to(location) else file.name)

    return name
