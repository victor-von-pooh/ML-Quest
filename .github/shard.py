"""
CI の学習のテストを, 同時に回すジョブに分けるスクリプト

何番目のジョブかと, ジョブの数を渡すと, そのジョブで回すテストのファイルを 1 行
に 1 つ出す. 大きいファイルから順に, 合計の大きさが一番小さいジョブへ配る.
大きさを時間の目安にして, かかる時間の表は持たない (テストを足すたびに直すこと
になるため). ファイルごとに分けるのは, module の範囲の fixture を何度も作らな
いようにするため
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent

# pytest が既定で集めるファイルの名前
PATTERNS = ("test_*.py", "*_test.py")


def shard_files(index: int, count: int, root: Path = ROOT) -> list[str]:
    """
    ジョブ 1 つで回すテストのファイルを返す関数

    Parameters
    ----------
    index: int
        何番目のジョブか (0 から)
    count: int
        ジョブの数
    root: Path = ROOT
        リポジトリの場所

    Returns
    ----------
    files: list[str]
        root からの相対パス

    Raises
    ----------
    ValueError
        番号がジョブの数に合わないか, 回すファイルが無いとき (pytest にファイル
        を渡さないと全てのテストを回すため)
    """
    if not 0 <= index < count:
        raise ValueError(f"ジョブの番号が {count} 個の中に無い: {index}")
    found = sorted({
        path.relative_to(root).as_posix()
        for pattern in PATTERNS
        for path in (root / "tests").rglob(pattern)
    })
    shards: list[list[str]] = [[] for _ in range(count)]
    loads = [0] * count
    sizes = {name: (root / name).stat().st_size for name in found}
    for name in sorted(found, key=lambda name: (-sizes[name], name)):
        lightest = loads.index(min(loads))
        shards[lightest].append(name)

        # 空のファイルも, 同じジョブに偏らないように 1 と数える
        loads[lightest] += sizes[name] or 1
    files = sorted(shards[index])
    if not files:
        raise ValueError(f"{index} 番目のジョブに回すテストが無い")

    return files


if __name__ == "__main__":
    print("\n".join(shard_files(int(sys.argv[1]), int(sys.argv[2]))))
