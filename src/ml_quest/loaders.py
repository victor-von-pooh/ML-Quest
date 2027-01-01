# 書き出す学習のスクリプトが学習用の DataLoader を作る関数と, その関数を
# スクリプトに足す部分 (作り方を 1 か所にまとめ, 全てのテンプレートで同じにする.
# ML-Quest は torch に依らないので, 関数は書き出す文として持つ)

# 書き出すスクリプトに足す, 学習用の DataLoader を作る関数の文
TRAIN_LOADER = '''def make_train_loader(
    dataset: object, batch_size: int, **options: object
) -> DataLoader:
    """
    学習用の分割の, 行を混ぜる DataLoader を作る関数

    件数をバッチの大きさで割った余りが 1 のときだけ, 最後のバッチを捨てる.
    BatchNorm1d などは学習の状態で 1 件のバッチを受けると止まるため. 余りが
    他の数のときは捨てない (データを無駄にしないため)

    Parameters
    ----------
    dataset: object
        学習用の分割の Dataset
    batch_size: int
        バッチの大きさ
    **options: object
        DataLoader に渡す他の引数 (乱数生成器の generator など)

    Returns
    ----------
    loader: DataLoader
        行を混ぜる DataLoader
    """
    size = int(batch_size)
    rows = len(dataset)
    drop = rows > size and rows % size == 1
    loader = DataLoader(dataset, batch_size=size, shuffle=True,
                        drop_last=drop, **options)

    return loader
'''


def add_train_loader(script: str) -> str:
    """
    書き出す学習のスクリプトに, 学習用の DataLoader を作る関数を足す関数

    Parameters
    ----------
    script: str
        学習のスクリプト (main の関数を 1 つ持つ)

    Returns
    ----------
    found: str
        main の関数の前に make_train_loader を足したスクリプト. 使って
        いないか, 既にあればそのまま
    """
    if ("def make_train_loader(" in script
            or "make_train_loader(" not in script):
        return script
    head, mark, tail = script.partition("\ndef main(")
    if not mark:
        raise ValueError("学習のスクリプトに main の関数がありません")
    found = f"{head.rstrip()}\n\n\n{TRAIN_LOADER}\n\ndef main({tail}"

    return found
