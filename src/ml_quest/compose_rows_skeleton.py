# 役割「式で組み立てる」の学習のコードのうち, 写真や音のある記録で, 前後の行の値を
# 引く所. 同じ写真を何度も書き出さずに, 行がどの写真のものかの列から行の番号を引
# き, 学習では 1 回に使う件の写真だけを読む
from string import Template

# 分割ごとに取り出す行
NEAR_SPLITS = '''\
    names = dict(cfg.data.names)
    tensors = {split: near_values(dataset, split, names, cfg.data.place)
               for split in ("train", "valid", "test")
               if split in dataset.frames}
'''

# 検証用の無い分け方が書いてあるデータで, 学習用の回の一部を検証用にする行. 1 件
# ずつ分けると, 学習に使う件の次の写真が, 検証用の件の写真になる
NEAR_HELD_SPLITS = Template('''\
    names, place = dict(cfg.data.names), cfg.data.place
    tensors = {split: near_values(dataset, split, names, place)
               for split in ("train", "valid", "test")
               if split in dataset.frames}

    # 元の分け方には検証用が無い. テスト用は最後の確認に残し, 学習用の回から分ける
    if "valid" not in tensors:
        runs = dataset.frames["train"][$run]
        kinds = runs.unique()
        if len(kinds) < 2:
            stop("学習用の記録が 1 回分だけなので、検証用に分けられません。", [
                "2 回以上の記録を入れて、書き出し直してください。"
            ])
        order = torch.randperm(
            len(kinds), generator=torch.Generator().manual_seed(0)
        )
        count = max(1, round(len(kinds) * $ratio))
        held = runs.isin(kinds[order[:count].numpy()]).to_numpy()
        tensors["valid"], tensors["train"] = (
            near_values(dataset, "train", names, place, rows)
            for rows in (held, ~held)
        )
        print(f"検証用の分割が無いので, 学習用の {len(kinds):,} 回のうち "
              f"{count:,} 回を検証用に使います.")
''')

# 全ての行を取り出す行
NEAR_ALL = '''\
    names = dict(cfg.data.names)
    # 全ての行が 1 つの答えを決めるので, 分割があっても合わせて使う
    splits = [near_values(dataset, split, names, cfg.data.place)
              for split in dataset.frames]
    tensors = {name: torch.cat([values[name][:] for values in splits])
               for name in names}
'''

# モデルの形を埋める所で, 複素数かを見る行と, その前に入れる行
COMPLEX_LINE = '            if port.get("complex"):\n'
NEAR_FIRST = '''\
            # 写真や音は全てを読むと重いので, 値は初めの 1 件だけを見る
            if isinstance(values, Picked):
                values = values[:1]
'''

# 前後の行の値を引く入れ物と関数
NEAR_VALUES = '''\


class Picked:
    def __init__(self, values: torch.Tensor, rows: torch.Tensor):
        # 全ての行の値と, 件ごとに並べる行の番号 (件数, 並べる行の数) を保存. 形は,
        # ほかのデータと同じに扱えるように, tensor と同じ型にする
        self.values, self.rows = values, rows
        self.shape = torch.Size((
            len(rows), rows.shape[1] * values.shape[1], *values.shape[2:]
        ))

    def __len__(self) -> int:
        """
        件数を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        count: int
            件数
        """
        return len(self.rows)

    def __getitem__(self, index: Any) -> torch.Tensor:
        """
        選んだ件の値だけをファイルから読む関数

        Parameters
        ----------
        index: Any
            件の番号の並びか範囲

        Returns
        ----------
        picked: torch.Tensor
            選んだ件の値. 並べる行は, 1 件の最初の軸でつなぐ
        """
        rows = self.rows[index]
        picked = self.values[rows].flatten(rows.dim() - 1, rows.dim())

        return picked


def near_values(
    dataset: Dataset, split: str, names: dict, place: str, chosen: Any = None
) -> dict:
    """
    分割 1 つの, 式で使う値を, 同じ回の前後の行の値も引いて取り出す関数

    前後の行が同じ回に無い件 (次の行を使うなら, 回の最後の件), その行を除いた件
    と, その行が別の分割にある件は使わない

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット
    split: str
        分割の名前
    names: dict
        式の名前から, データの中の名前. 前後の行の値を並べた名前では, of (元の値
        の, データの中の名前) と rows (並べる行がどの件かの列の並び)
    place: str
        行がどの件かの列
    chosen: Any = None
        分割の行のうち, 使う行の印 (None なら全て)

    Returns
    ----------
    values: dict
        式の名前から, (件数, 1 件の形) の値
    """
    frame = dataset.frames[split]
    lists = {name: [place] if isinstance(part, str) or "rows" not in part
             else list(part["rows"]) for name, part in names.items()}
    columns = list(dict.fromkeys(sum(lists.values(), [place])))
    missing = [column for column in columns if column not in frame]
    if missing:
        stop("データセットに、前後の行がどの件かの列がありません。", [
            f"データの分析で、列 {column} を作る「前後の行の値を並べる」の手順"
            "を元に戻して、書き出してください。" for column in missing
        ])

    # 並べる行の番号. 見つからない行は -1
    numbers = {value: row for row, value in enumerate(frame[place])}
    found = {column: torch.tensor([
        numbers.get(value, -1) for value in frame[column]
    ]) for column in columns}
    used = torch.ones(len(frame), dtype=torch.bool) if chosen is None else (
        torch.from_numpy(chosen)
    )
    whole = torch.stack([*found.values()]).amin(dim=0) >= 0
    kept, lost = used & whole, int((used & ~whole).sum())
    if lost:
        print(f"{split}: {int(used.sum()):,} 件のうち, 前後の行が同じ回に無い "
              f"{lost:,} 件を除きます.")
    if not kept.any():
        stop(f"データセット ({split}) に、使える件が残りません。", [
            "1 回の記録が、並べる行の数より長いかを確認してください。"
        ])

    # 表の列は小さいので先に並べ, 写真や音は, 使うときに 1 回分だけを読む
    values = split_values(dataset, split, {
        name: part if isinstance(part, str) or "rows" not in part
        else part["of"] for name, part in names.items()
    })
    values = {name: Picked(value, torch.stack(
        [found[column] for column in lists[name]], dim=1
    )[kept]) for name, value in values.items()}
    values = {name: value[:] if len(value.shape) == 2 else value
              for name, value in values.items()}

    return values
'''
