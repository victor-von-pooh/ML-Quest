import json
import math
from pathlib import Path
from string import Template
import textwrap
from typing import Any, Callable, Optional

from ml_quest import environment_copy
from ml_quest.check import GUARD_NAMES, env_id_of, guard_numbers
from ml_quest.handoff import describe, limits_text
from ml_quest.problem import active_value
from ml_quest.questions import FALLBACK_NAMES, FALLBACKS, PART

# 学習のスクリプトが読み込む機能の, ML-Found の登録簿の名前 (Gymnasium と,
# 方策の頭を定義から組み立てる ml_modelcontrol)
POLICY_LIBRARIES = ["rl", "modelcontrol"]

# 骨組みの方策の行動の空間 (ML-Found の RolloutLoader と方策パッケージが扱える
# もの. 番号で選ぶ行動と連続の行動)
SPACES = ("Discrete", "Box")

# 監視する指標の README の説明 (その他の指標は reward に置き換える)
MONITOR_NAMES = {
    "valid/reward": "評価のエピソードの報酬の和の平均. 大きいほど良い",
    "valid/loss": "評価のエピソードの報酬の和の平均の符号を反転した値. "
                  "小さいほど良い",
}

# 方策のモデル (定義から組み立てた方策の頭と, 価値の関数)
POLICY_MODEL = '''"""
方策のモデル (ML-Quest が問題の設定から書き出したテンプレート)

方策の頭 (観測から行動のスコアか平均) は ML-ModelControl の定義 (config の
model.spec) から train.py が組み立てて渡す. このモデルは学習だけに使う価値の
関数と, 連続の行動の対数の標準偏差を足す. 方策パッケージには方策の頭の重みと
定義だけをコピーする. 目印 (TODO) の所を書き足す
"""
from typing import Optional

import torch
from torch import nn


class PolicyNet(nn.Module):
    def __init__(
        self, actor: nn.Module, obs_dim: int, hidden_dim: int,
        action_dim: int, continuous: bool
    ):
        # 親クラスのコンストラクタを呼び出す
        super(PolicyNet, self).__init__()

        # 方策の頭 (定義から組み立てたモデル), 観測の次元数, 隠れ層の次元数,
        # 行動の数 (連続の行動は要素の数), 連続の行動かを保存
        self.actor = actor
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.action_dim = action_dim
        self.continuous = continuous

        # TODO: 課題に合う大きさと形に直す. 今は価値の関数を隠れ層 2 つの
        # 全結合 (方策の頭とは重みを分ける)
        self.fc1 = nn.Linear(self.obs_dim, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.critic = nn.Linear(self.hidden_dim, 1)
        self.tanh = nn.Tanh()

        # 連続の行動の, 観測によらない対数の標準偏差 (ML-Found の決まり)
        if self.continuous:
            self.log_std = nn.Parameter(torch.zeros(self.action_dim))

    @property
    def action_scale(self) -> Optional[torch.Tensor]:
        """
        行動の範囲の半分の幅を返す関数 (ML-Found が標準偏差に掛ける)

        Returns
        ----------
        scale: Optional[torch.Tensor]
            行動の要素ごとの幅. 方策の頭の定義の最後が, 行動の範囲に広げる
            部品 (op.ToRange) でなければ None
        """
        scale = self.range_value("action_scale")

        return scale

    @property
    def action_center(self) -> Optional[torch.Tensor]:
        """
        行動の範囲の真ん中を返す関数 (学習の始めに, 広げる範囲を伝えるため)

        Returns
        ----------
        center: Optional[torch.Tensor]
            行動の要素ごとの真ん中 (action_scale と同じときに None)
        """
        center = self.range_value("action_center")

        return center

    def range_value(self, name: str) -> Optional[torch.Tensor]:
        """
        方策の頭の定義の最後の部品が持つ, 行動の範囲の値を返す関数

        Parameters
        ----------
        name: str
            値の名前 (action_scale か action_center)

        Returns
        ----------
        value: Optional[torch.Tensor]
            値 (最後の部品が持たなければ None)
        """
        # 平均を広げる幅と食い違わないように, 環境でなく部品から読む. 出力を
        # 2 つ以上持つ部品の名前は, 「部品.出力」の形
        last = next(iter(self.actor.outputs.values())).split(".")[0]
        value = getattr(self.actor.nodes[last], name, None)

        return value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        順伝播を行う関数 (書き出した方策もこの出力だけを使う)

        Parameters
        ----------
        x: torch.Tensor
            (バッチ, 観測の次元数) の観測

        Returns
        ----------
        output: torch.Tensor
            (バッチ, 行動の数) の行動ごとのスコアか, 連続の行動の平均
        """
        # 方策の頭
        output = self.actor(x)

        return output

    def value(self, x: torch.Tensor) -> torch.Tensor:
        """
        状態の価値を求める関数 (ActorCriticStep が使う)

        Parameters
        ----------
        x: torch.Tensor
            (バッチ, 観測の次元数) の観測

        Returns
        ----------
        values: torch.Tensor
            (バッチ, 1) の状態の価値
        """
        # 全結合と活性化を 2 段と, 価値の頭
        hidden = self.tanh(self.fc2(self.tanh(self.fc1(x))))
        values = self.critic(hidden)

        return values
'''

# 自作の環境のテンプレート (環境の登録名を答えていない場合)
POLICY_ENV = Template('''"""
自作の環境のテンプレート (ML-Quest が問題の設定から書き出したテンプレート)

問題の設定で Gymnasium の環境の登録名を答えていないので, train.py はこの
ProjectEnv で方策を学ぶ. 今の中身は見本 (台の上の点を 0 に寄せる) で, 課題とは
関係が無い. 目印 (TODO) の所を, この課題の環境 (自作のシミュレータ, 実機との
つなぎ) に書き換える. step に見本の速さの式が残っていると, train.py は学習を
始めない. 観測と行動の空間の大きさは, config の guards に書いた範囲の要素の
数に合わせた. 連続の行動の空間には, 答えた行動の範囲を書いた (学習ではこの
範囲の中の行動だけを試す). 実機につなぐ場合は, 外れたときの損に気を付ける
(学習は環境で行動を試す)
"""
from typing import Any, Optional

import gymnasium
from gymnasium import spaces
import numpy as np

# 安全の違反を知らせる info の名前 (問題の設定の答え. 学習と評価で違反の
# 数を数える)
SAFETY_KEY = $safety_key

# エピソードが成功したかを知らせる info の名前 (config の success_key と同じ
# 名前にする)
SUCCESS_KEY = $success_key

# 観測の要素の数 (問題の設定の止める条件の要素の数. 答えに無ければ 2)
OBS_DIM = $obs_dim


class ProjectEnv(gymnasium.Env):
    def __init__(self, max_steps: int = 100):
        # 親クラスのコンストラクタを呼び出す
        super(ProjectEnv, self).__init__()

        # 1 エピソードのステップ数の上限を保存
        self.max_steps = max_steps

        # TODO: 課題の観測と行動の空間に直す. 今は観測が (位置, 速さ) と
        # 残りの 0, 行動が$action_note
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = $action_space

        # 今の位置と速さとステップ数
        self.position = 0.0
        self.velocity = 0.0
        self.steps = 0

    def observe(self) -> np.ndarray:
        """
        今の状態から観測を作る関数

        Parameters
        ----------
        None

        Returns
        ----------
        observation: np.ndarray
            (OBS_DIM,) の観測 (初めの 2 つが位置と速さ, 残りは 0)
        """
        # TODO: 課題の観測に直す
        observation = np.zeros(OBS_DIM, dtype=np.float32)
        values = [self.position, self.velocity][:OBS_DIM]
        observation[:len(values)] = values

        return observation

    def push(self, action: Any) -> float:
        """
        行動を, 押す向きと強さ (-1 から 1) にする関数

        Parameters
        ----------
        action: Any
            行動の番号か, 連続の行動の値

        Returns
        ----------
        force: float
            押す向きと強さ (番号は真ん中の番号からの差, 連続の行動は要素の
            平均)
        """
        # TODO: 課題の行動の意味に直す
        if isinstance(self.action_space, spaces.Discrete):
            middle = (int(self.action_space.n) - 1) / 2
            force = (int(action) - middle) / middle
            return force
        force = float(np.clip(np.mean(action), -1.0, 1.0))

        return force

    def succeeded(self) -> Optional[bool]:
        """
        今の状態で, 目的を果たしたかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        success: Optional[bool]
            果たしたか (決めていなければ None)
        """
        # TODO: 荷物を置けたら True のように, この課題で成功とみなす条件を
        # 書く. エピソードの最後の歩の値で成功の回数を数え, 前の方策と
        # 比べるのに使う. None のままなら, 報酬の和の平均で比べる
        success = None

        return success

    def reset(
        self, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> tuple[np.ndarray, dict]:
        """
        エピソードの初めの観測を返す関数

        Parameters
        ----------
        seed: Optional[int] = None
            環境の乱数の種 (学習では最初のエピソードだけ, 評価では毎回
            渡される)
        options: Optional[dict] = None
            使わない (Gymnasium の決まり)

        Returns
        ----------
        result: tuple[np.ndarray, dict]
            初めの観測と info
        """
        # 種は親クラスが np_random に (ML-Found は学習の再開でこの乱数を
        # 戻す). TODO: 課題の初めの状態に直す. 乱数は np_random だけを使う
        # (同じ種なら同じ状態から始まり, 2 つの方策を同じ条件で比べられる)
        super(ProjectEnv, self).reset(seed=seed)
        self.position = float(self.np_random.uniform(-1.0, 1.0))
        self.velocity = 0.0
        self.steps = 0
        result = (self.observe(), {})

        return result

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict]:
        """
        行動を 1 歩進める関数

        Parameters
        ----------
        action: Any
            行動の番号か, 連続の行動の値

        Returns
        ----------
        result: tuple[np.ndarray, float, bool, bool, dict]
            観測, 報酬, 終了 (台から落ちた), 打ち切り (ステップ数の上限), info
            (安全の違反と成功の信号)
        """
        # TODO: 課題の動きと報酬に直す (下の速さの式が残っている間は, 見本と
        # みなして学習を始めない). 今は押した向きに速さが変わり, 台の
        # 上にいる歩は中心に近いほど大きい正の報酬 (0.5 から 1), 台 (位置の
        # 絶対値 2) から落ちたら大きな負の報酬で終える (早く落ちると得に
        # ならず, 中心に寄せて長く留まるのが学ばれる)
        $sample_motion
        self.position = self.position + self.velocity
        self.steps += 1
        terminated = abs(self.position) > 2.0
        reward = -10.0 if terminated else 1.0 - 0.25 * abs(self.position)
        truncated = self.steps >= self.max_steps

        # 台の端に近い (位置の絶対値 1.5 より外) 歩を安全の違反として知らせる
        info = {SAFETY_KEY: 1.0 if abs(self.position) > 1.5 else 0.0}

        # 成功の条件を決めていれば, 成功したかも知らせる
        success = self.succeeded()
        if success is not None:
            info[SUCCESS_KEY] = bool(success)
        result = (self.observe(), reward, terminated, truncated, info)

        return result
''')

# 学習のスクリプトの頭 (読み込みと, 問題の設定から決まる既定値). 答えの
# 文字は JSON の文字列で埋め込み
POLICY_HEAD = '''"""
問題の設定 (problem.yaml) から ML-Quest が書き出した学習のスクリプト

Gymnasium の形の環境で, 観測から行動を続けて選ぶ方策を学び, 問題の設定の
安全上の制約と一緒に書き出して, 安全上の制約を当てたまま環境で確かめるテンプレートなので, 目印
(TODO) の所を書き足す
"""
import ast
import inspect
import json
from pathlib import Path
import shutil
import sys
import textwrap
from typing import Any, Optional

from environment_copy import (
    ReadFiles, add_late_files, copy_environment, copy_notice
)
from ml_found import (
    Experiment, MissingRequirementError, Trainer, load_project_config,
    require, save_evaluation, start_experiment, write_task
)
import yaml

# 環境が読むファイルの記録 (後で実験にコピーする). model.py が env.py を読み
# 込むことがあるので, モデルを読み込む前から記録する (model.py は環境のファイル
# ではないので除く)
READ = ReadFiles()
with READ:
    from model import PolicyNet
READ.forget("model")

# このプロジェクトのディレクトリ (ML-Found のプロジェクト)
PROJECT_DIR = Path(__file__).resolve().parent

# 問題の名前と, 方策が出すもの
PROBLEM_NAME = $name
PREDICT = $predict

# task.yaml の作り方 (問題の設定の答え)
METHOD = $method

# 方策を使ってよいかと安全上の制約の範囲を決める人 (問題の設定の答え)
APPROVER = $approver

# 問題の安全上の制約の答えの文 (行動の範囲と止める条件. config の guards
# の値の元)
ACTION_LIMITS = $action_limits
STOP = $stop

# 問題の外れたときの動きと決めた行動の答え (書き出す動きと違えば通知)
FALLBACK = $fallback
FALLBACK_ACTION = $fallback_action

# 外れたときの動きの画面の名前 (通知に使う)
FALLBACK_NAMES = $fallback_names

# 安全上の制約の結果の種類 (ML-Found の evaluate_policy の列) と, 行動を返さずに
# エピソードを終える結果
STATUSES = ("ok", "clipped", "fallback", "stop", "handover")
STOP_STATUSES = ("stop", "handover")

# ガードレール指標の表の列ごとの向き
GUARDED_BETTER = {"fallback": "lower", "stop": "lower", "handover": "lower"}

# 途中で止めたエピソードがあるときに, 評価の表の説明に足す文
STOPPED_NOTE = ("安全上の制約で途中で止めたエピソードの報酬は、終わりまで動かした"
                "ものとは比べられない。")

# 学習の方法の名前
ALGORITHMS = ("auto", "reinforce", "actor_critic")

# 方策パッケージにコピーするモデルの定義のファイルの名前 (metadata.model.spec)
POLICY_SPEC = "model.yaml"

# 行動の範囲の端とみなす値の上限 (端が無い代わりに, float32 の一番大きい値を
# 書く環境がある. op.ToRange に書ける一番大きい数と同じ)
LARGEST = 3.4e38

# 安全上の制約の数が無いことの通知
NO_LIMITS = ("config の guards に行動の範囲も止める条件も数で書いていない"
             "ので、外れたときの動きは観測やモデルの出力が読めないときだけ"
             "です。問題の安全上の制約 (ACTION_LIMITS と STOP) の数を "
             "guards に書いてください。")

# 見本の環境 (env.py の ProjectEnv) の速さの式. step に残っていれば, まだ
# この課題の環境に書き換えていない印
SAMPLE_MOTION = (
    "$sample_motion"
)

# 見本の環境のまま試すときの出力先. 課題の結果と混ざらないように, 結果を読む
# 段階が見る outputs とは別の場所
TRIAL_DIR = "trial_outputs"

# 学習に使った環境のコピーを置く, 実験の中のディレクトリ
ENVIRONMENT_DIR = "environment"

# 環境をコピーできなかったことの通知
COPY_FAILED = ("環境のファイルを実験にコピーできませんでした ({error})。学習は"
               "続けます。この後で環境を書き換えると、この方策を学習したとき"
               "と同じ環境で動かせなくなります。")
NOTHING_COPIED = ("環境 ({name}) を書いたファイルを、実験にコピーできません"
                  "でした。この後で環境を書き換えると、この方策を学習した"
                  "ときと同じ環境で動かせなくなります。")

# 自作の環境 (env:ProjectEnv) を書いたファイル
OWN_ENVIRONMENT = {"env.py", "env/__init__.py"}

# 見本の環境のままなので, 学習を始めないことの通知
SAMPLE_STOP = (
    "学習を始めませんでした。env.py の step に、見本の速さの式 "
    "(self.velocity = 0.9 * self.velocity + …) が残っているからです。見本は"
    "台の上の点を真ん中に寄せるだけの動きなので、学習しても、この課題の方策"
    "にはなりません。\\n"
    "次のどちらかをしてから、もう一度学習してください。\\n"
    "- env.py の ProjectEnv を、この課題の環境に書き換える (step の速さの式も"
    "、この課題の動きに替える)\\n"
    "- Gymnasium に登録した環境を使うなら、config の env.id に登録名を書く\\n"
    "学習のコードが動くかだけを試すなら、python train.py env.try_sample=true "
    f"を実行してください。結果は {TRIAL_DIR} に残し、方策パッケージは作りま"
    "せん。"
)

# 見本の環境で試した学習の記録に残す文
SAMPLE_NOTE = ("見本の環境で、学習のコードが動くかを試した記録です。この課題の"
               "結果ではありません。")

# 決めた行動が番号でも値でもないときの直し方の通知
FALLBACK_FIX = ("決めた行動の番号 (連続の行動なら値の並び) を config の "
                "guards.fallback_action に書き、guards.fallback を action "
                "にすると、答えのとおりになります。")

# 決めた行動が空で, 番号で選ぶ行動のときの直し方の通知
FALLBACK_BLANK_FIX = ("決めた行動の番号を config の guards.fallback_action "
                      "に書くと、答えのとおりになります。")
'''

# 環境, 守り, 学習の流れ
POLICY_MAIN = '''

def make_environment(cfg: Any) -> Any:
    """
    config の環境を作る関数

    Parameters
    ----------
    cfg: Any
        config (env.id に Gymnasium の環境の登録名. null なら env.py の
        ProjectEnv)

    Returns
    ----------
    env: Any
        Gymnasium の形の環境
    """
    # 追加の依存 rl が必要な関数なので, 確認の後に関数の中で読み込み
    from ml_found.rl import make_env

    # 登録名があれば Gymnasium から, 無ければ自作の環境
    if cfg.env.id:
        env = make_env(cfg.env.id)
        return env
    from env import ProjectEnv
    env = ProjectEnv()

    return env


def environment_name(cfg: Any) -> str:
    """
    記録に残す環境の名前を返す関数

    Parameters
    ----------
    cfg: Any
        config (env.id)

    Returns
    ----------
    name: str
        Gymnasium の環境の登録名か, 自作の環境の env:ProjectEnv
    """
    # 自作の環境は Gymnasium の entry_point の書き方 (登録名ではない)
    name = cfg.env.id or "env:ProjectEnv"

    return name


def step_code(kind: type) -> Optional[ast.FunctionDef]:
    """
    環境のクラスに書いた step のコードを読む関数

    Parameters
    ----------
    kind: type
        step を書いたクラス

    Returns
    ----------
    code: Optional[ast.FunctionDef]
        step の構文木 (コードを読めなければ None)
    """
    try:
        source = inspect.getsource(vars(kind)["step"])
        code = ast.parse(textwrap.dedent(source)).body[0]
    except (OSError, SyntaxError, TypeError):
        return None

    # def で書いた step だけ
    code = code if isinstance(code, ast.FunctionDef) else None

    return code


def keeps_sample(code: ast.FunctionDef) -> bool:
    """
    step に見本の速さの式が残っているかを返す関数

    Parameters
    ----------
    code: ast.FunctionDef
        step の構文木

    Returns
    ----------
    kept: bool
        step を動かすと必ず通る所に, 見本の式があるか (コメントと文字の中の
        式, return より後の式, if などの中の式は数えない)
    """
    # 空白と改行と括弧の違いを除いた比較
    motion = ast.dump(ast.parse(SAMPLE_MOTION).body[0].value)
    kept = False
    for line in code.body:
        if isinstance(line, ast.Return):
            break
        if isinstance(line, (ast.Assign, ast.AnnAssign)) and line.value:
            kept = kept or ast.dump(line.value) == motion

    return kept


def calls_parent(code: ast.FunctionDef) -> bool:
    """
    step の中で, 親クラスの step を呼んでいるかを返す関数

    Parameters
    ----------
    code: ast.FunctionDef
        step の構文木

    Returns
    ----------
    called: bool
        super().step があるか
    """
    called = any(isinstance(node, ast.Attribute) and node.attr == "step"
                 and ast.unparse(node.value).startswith("super(")
                 for node in ast.walk(code))

    return called


def is_sample(env: Any) -> bool:
    """
    環境の動きが, env.py に書き出した見本のままかを返す関数

    Parameters
    ----------
    env: Any
        環境

    Returns
    ----------
    sample: bool
        step に見本の速さの式が残っているか (見本を継承して super().step を
        呼ぶ step なら, 見本の step も見る. コードを読めない step は, 見本で
        はないとみなす)
    """
    # 包んだ環境は中の環境. 親クラスの step は, 呼んでいるときだけ
    sample = False
    for kind in type(getattr(env, "unwrapped", env)).__mro__:
        if "step" not in vars(kind):
            continue
        code = step_code(kind)
        sample = code is not None and keeps_sample(code)
        if sample or code is None or not calls_parent(code):
            break

    return sample


def space_kind(env: Any) -> str:
    """
    行動の空間の種類を返す関数

    Parameters
    ----------
    env: Any
        環境

    Returns
    ----------
    kind: str
        Discrete (番号で選ぶ行動) か Box (連続の行動)

    Raises
    ----------
    ValueError
        他の空間の場合 (ML-Found の強化学習の action_kind と同じく, 形が ()
        で 0 から始まる Discrete と, PolicyNet が扱える 1 次元の Box だけ)
    """
    # 空間のクラスの名前, 形, 番号の始まり
    space = env.action_space
    kind = type(space).__name__
    shape = tuple(getattr(space, "shape", None) or ())
    if kind == "Discrete" and shape == () and int(
        getattr(space, "start", 0)
    ) == 0:
        return kind
    if kind == "Box" and len(shape) == 1:
        return kind
    raise ValueError(
        f"行動の空間 {space!r} は扱えません (0 から始まる Discrete か, 1 次元"
        " の Box にしてください. 形が () の Box は (1,) に)"
    )


def model_args(env: Any, cfg: Any) -> dict:
    """
    観測と行動の空間から, 方策のモデルの引数を決める関数

    Parameters
    ----------
    env: Any
        環境
    cfg: Any
        config (model.hidden_dim)

    Returns
    ----------
    args: dict
        PolicyNet の引数 (方策の頭を除く. 既定の定義の大きさにも使う)

    Raises
    ----------
    ValueError
        行動の空間が Discrete か Box でない場合と, 観測の空間が 1 次元の
        Box でない場合 (PolicyNet は観測を要素の並びとして受け取る)
    """
    # 観測は 1 次元の Box だけ (Discrete などは要素の数が無い)
    observation = env.observation_space
    kind = type(observation).__name__
    if kind != "Box" or len(getattr(observation, "shape", None) or ()) != 1:
        raise ValueError(
            f"観測の空間 {observation!r} は扱えません (1 次元の Box にして"
            "ください. Gymnasium の FlattenObservation などで平らにできます)"
        )

    # 番号で選ぶ行動は行動の数, 連続の行動は要素の数
    continuous = space_kind(env) == "Box"
    action_dim = (int(env.action_space.shape[0]) if continuous
                  else int(env.action_space.n))
    args = {"obs_dim": int(env.observation_space.shape[0]),
            "hidden_dim": int(cfg.model.hidden_dim),
            "action_dim": action_dim, "continuous": continuous}

    return args


def action_range(env: Any, guards: dict) -> Optional[dict[str, list]]:
    """
    連続の行動を広げる範囲を決める関数

    環境の行動の空間の端を使い, 環境に端が無い所だけ, 安全上の制約の範囲を使う

    Parameters
    ----------
    env: Any
        環境
    guards: dict
        build_guards の安全上の制約

    Returns
    ----------
    limits: Optional[dict[str, list]]
        low と high の, 行動の要素ごとの端 (どちらにも端が無ければ None).
        番号で選ぶ行動なら None
    """
    if space_kind(env) != "Box":
        return None
    # float32 の 0.08 が 0.07999999821186066 にならないように, 文字から数にする
    limits = {}
    for side in ("low", "high"):
        ends = getattr(env.action_space, side)
        given = guards[f"action_{side}"] or [None] * len(ends)
        limits[side] = [
            float(str(end)) if abs(float(end)) < LARGEST else limit
            for end, limit in zip(ends, given)
        ]

    return limits


def model_ranges(
    model: PolicyNet, size: int
) -> Optional[list[tuple[float, float]]]:
    """
    モデルが行動を広げる範囲を, 定義の部品から読む関数

    Parameters
    ----------
    model: PolicyNet
        方策のモデル
    size: int
        行動の要素の数

    Returns
    ----------
    ranges: Optional[list[tuple[float, float]]]
        行動の要素ごとの下限と上限 (広げる部品が無い定義なら None)
    """
    # 自分で足した部品は, 幅だけを持つことがある
    if model.action_scale is None or model.action_center is None:
        return None
    widths = model.action_scale.expand(size).tolist()
    centers = model.action_center.expand(size).tolist()
    ranges = [(center - width, center + width)
              for center, width in zip(centers, widths)]

    return ranges


def same_range(
    one: tuple[float, float], other: tuple[float, float]
) -> bool:
    """
    2 つの範囲が同じかを返す関数 (float32 にしたときの丸めは違いとみなさない)

    Parameters
    ----------
    one: tuple[float, float]
        下限と上限
    other: tuple[float, float]
        比べる下限と上限

    Returns
    ----------
    same: bool
        同じか
    """
    error = 1e-5 * max(abs(end) for end in (*one, *other))
    same = all(abs(a - b) <= error for a, b in zip(one, other))

    return same


def ranges_text(
    ranges: dict[int, tuple[float, float]], size: int, particle: str
) -> str:
    """
    行動の範囲を文にする関数

    Parameters
    ----------
    ranges: dict[int, tuple[float, float]]
        行動の要素の番号ごとの下限と上限
    size: int
        行動の要素の数
    particle: str
        要素の番号の後ろの助詞

    Returns
    ----------
    text: str
        全ての要素が同じ範囲なら「0〜100」, 違えば「要素 0, 1 は -50〜50、要素 2
        は 0〜0.08」の形の文 (「は」は particle)
    """
    # 0 を足すのは, -0 と書かないため
    groups = {}
    for index, (low, high) in ranges.items():
        words = f"{low + 0.0:.6g}〜{high + 0.0:.6g}"
        groups.setdefault(words, []).append(str(index))
    if len(groups) == 1 and len(ranges) == size:
        return next(iter(groups))
    text = "、".join(f"要素 {', '.join(items)} {particle} {words}"
                    for words, items in groups.items())

    return text


def widened_text(
    limits: Optional[dict[str, list]],
    ranges: Optional[list[tuple[float, float]]]
) -> Optional[str]:
    """
    行動をどの範囲に広げて学習するかを伝える文を作る関数

    Parameters
    ----------
    limits: Optional[dict[str, list]]
        action_range の範囲
    ranges: Optional[list[tuple[float, float]]]
        model_ranges の範囲

    Returns
    ----------
    text: Optional[str]
        文 (広げる要素が無ければ None)
    """
    if limits is None or ranges is None:
        return None
    # 端が無いので広げていない要素は, range_notices が伝える
    ends = list(zip(limits["low"], limits["high"]))
    widened = {
        index: pair for index, pair in enumerate(ranges)
        if None not in ends[index] or not same_range(pair, (-1.0, 1.0))
    }
    if not widened:
        return None
    words = ranges_text(widened, len(ranges), "を")
    if words.startswith("要素"):
        text = f"行動の{words} に広げて学習します (要素の番号は 0 から)。"
    else:
        text = f"行動を {words} に広げて学習します。"

    return text


def range_notices(
    cfg: Any, guards: dict, limits: Optional[dict[str, list]],
    ranges: Optional[list[tuple[float, float]]]
) -> list[str]:
    """
    行動の範囲で, ユーザーが思う範囲と学習の範囲が違うかもしれない所を伝える
    文を作る関数 (範囲を狭めただけの人もいるので, 学習は止めない)

    Parameters
    ----------
    cfg: Any
        config (env.id, model.spec)
    guards: dict
        build_guards の安全上の制約
    limits: Optional[dict[str, list]]
        action_range の範囲
    ranges: Optional[list[tuple[float, float]]]
        model_ranges の範囲

    Returns
    ----------
    notices: list[str]
        文 (伝えることが無ければ空)
    """
    if limits is None:
        return []
    ends = list(zip(limits["low"], limits["high"]))
    size = len(ends)
    known = {index: pair for index, pair in enumerate(ends)
             if None not in pair}
    model = ranges or [(-1.0, 1.0)] * size
    space = (f"環境 {cfg.env.id} の action_space" if cfg.env.id
             else "env.py の action_space")
    spec = f"定義のファイル ({cfg.model.spec})"
    redo = (f"{spec} を消すか、その中の op.ToRange の low と high を直してか"
            "ら" if ranges else f"{spec} を消してから")
    notices = []

    # 前に書いた定義の範囲が, 今の環境と安全上の制約の範囲と違う
    old = {index: pair for index, pair in known.items()
           if not same_range(pair, model[index])}
    if old:
        now = (f"今の {space} と config の guards から読んだ範囲 ("
               f"{ranges_text(old, size, 'は')})")
        notices.append(
            f"行動を広げる範囲は、{spec} に書いてあるものを使います。{now} とは"
            f"違います。今の範囲に広げるなら、{redo}、学習し直してください。"
            if ranges else
            f"{spec} に、行動を範囲に広げる部品 (op.ToRange) がありません。{now}"
            f" に広げるなら、{redo}、学習し直してください。範囲に合わせて自分で"
            "作った定義なら、このままで構いません。"
        )

    # config の guards だけを変えた (広げる範囲は環境の空間が先)
    given = [guards[side] or [None] * size
             for side in ("action_low", "action_high")]
    guarded = {
        index: tuple(end if limit is None else limit
                     for limit, end in zip(pair, ends[index]))
        for index, pair in enumerate(zip(*given))
    }
    moved = {index: pair for index, pair in known.items()
             if not same_range(pair, guarded[index])}
    if moved:
        asked = {index: guarded[index] for index in moved}
        notices.append(
            f"config の guards の範囲 ({ranges_text(asked, size, 'は')}) は、"
            f"{space} の範囲 ({ranges_text(moved, size, 'は')}) と違います。"
            "学習では action_space の範囲の行動を試し、書き出した方策は guards "
            "の範囲に収めた行動を返します。安全のために guards を狭くしただけな"
            "ら、このままで構いません。学習で試す範囲も変えるなら、guards だけで"
            f"なく {space} も直し、{redo}、学習し直してください。"
        )

    # どこにも端が無いので, 広げていない
    items = [str(index) for index, pair in enumerate(model)
             if index not in known and same_range(pair, (-1.0, 1.0))]
    if items:
        notices.append(
            f"行動の要素 {', '.join(items)} (0 から数える) は、環境にも安全上の"
            "制約にも下限か上限が無いので、行動の範囲に広げません。学習は 0 の"
            "前後 (標準偏差 1) の行動から始まります。使う範囲が分かっていれば、"
            "config の guards の action_low と action_high に書いてください。そ"
            f"のあと {spec} を消して学習し直すと、その範囲から始まります。"
        )

    return notices


def results_dirs(cfg: Any) -> list[Path]:
    """
    実験の結果を置くディレクトリを返す関数

    Parameters
    ----------
    cfg: Any
        config (experiment.output_dir)

    Returns
    ----------
    places: list[Path]
        ディレクトリ (環境のコピーに, 前の実験の結果を混ぜないため)
    """
    places = [PROJECT_DIR / name
              for name in (cfg.experiment.output_dir, "outputs", TRIAL_DIR)]

    return places


def read_environment(cfg: Any) -> None:
    """
    環境が読むファイルを調べるために, 環境を 1 度だけ作って初めの状態にする
    関数

    学習に使う環境で試すと, 初めの状態に戻す回数が 1 回増えて, 回をまたいで
    状態を持つ環境では学習の始まりがずれるので, 別に作る

    Parameters
    ----------
    cfg: Any
        config (env, experiment.seed)

    Returns
    ----------
    None
    """
    # 環境のエラーは, 学習に使う環境を作るときか学習で同じものが出る
    try:
        with READ:
            env = make_environment(cfg)
            READ.add_classes(env)
            env.reset(seed=cfg.experiment.seed)
            env.close()
    except Exception:
        return


def keep_environment(
    experiment: Experiment, cfg: Any
) -> Optional[dict]:
    """
    学習に使う環境のファイルを, 学習の前に実験にコピーする関数

    Parameters
    ----------
    experiment: Experiment
        実験 (environment/ にコピーと一覧を置く)
    cfg: Any
        config (env, experiment, success_key)

    Returns
    ----------
    record: Optional[dict]
        コピーの一覧 (コピーできなければ None)
    """
    # コピーに失敗しても学習は止めない (どんなエラーでも知らせて続ける)
    place = Path(experiment.run_dir) / ENVIRONMENT_DIR
    try:
        record = copy_environment(PROJECT_DIR, place, READ, {
            "env_id": cfg.env.id or None,
            "entry_point": None if cfg.env.id else environment_name(cfg),
            "max_episode_steps": cfg.env.max_episode_steps,
            "success_key": cfg.success_key, "copied_late": False,
        }, results_dirs(cfg))
    except Exception as error:
        shutil.rmtree(place, ignore_errors=True)
        tell(experiment, COPY_FAILED.format(error=error))
        return None

    # コピーしたものと, しなかったもの
    names = {item["path"] for item in record["files"]}
    if names:
        experiment.logger.info(
            f"学習に使う環境のコピー: {ENVIRONMENT_DIR}/ (ファイル "
            f"{len(names)} 個)"
        )
    if not cfg.env.id and not OWN_ENVIRONMENT & names:
        tell(experiment, NOTHING_COPIED.format(name=environment_name(cfg)))
    tell(experiment, copy_notice(record["left_out"]))

    return record


def keep_late_files(experiment: Experiment, cfg: Any, record: dict) -> None:
    """
    環境が学習の途中で初めて読んだファイルを, 実験のコピーに足す関数

    Parameters
    ----------
    experiment: Experiment
        実験
    cfg: Any
        config (experiment.output_dir)
    record: dict
        学習の前のコピーの一覧

    Returns
    ----------
    None
    """
    # 学習は終わっているので, 失敗しても方策パッケージは作る
    try:
        told = add_late_files(Path(experiment.run_dir) / ENVIRONMENT_DIR,
                              record, READ, results_dirs(cfg))
    except Exception as error:
        tell(experiment, COPY_FAILED.format(error=error))
        return
    tell(experiment, copy_notice(told))


def tell(experiment: Experiment, notice: Optional[str]) -> None:
    """
    通知を, 記録と画面の両方に出す関数

    Parameters
    ----------
    experiment: Experiment
        実験 (train.log に記録)
    notice: Optional[str]
        通知の文 (空か None なら何もしない)

    Returns
    ----------
    None
    """
    if notice:
        experiment.logger.warning(notice)
        print(notice)


def default_definition(
    args: dict, limits: Optional[dict[str, list]]
) -> dict:
    """
    観測と行動の空間から, 方策の頭の既定の定義を作る関数

    Parameters
    ----------
    args: dict
        PolicyNet の引数 (obs_dim, hidden_dim, action_dim)
    limits: Optional[dict[str, list]]
        連続の行動を広げる範囲 (action_range)

    Returns
    ----------
    definition: dict
        ML-ModelControl の形のモデルの定義 (観測の 1 つの入力から, 全結合
        と活性化を 2 段と, 行動ごとのスコアか平均の 1 つの出力)
    """
    # 大きさは観測と行動の空間と config の model.hidden_dim から
    obs_dim = args["obs_dim"]
    hidden = args["hidden_dim"]
    action_dim = args["action_dim"]
    definition = {
        "format_version": 1,
        "name": "policy",
        "description": "観測から行動ごとのスコアか連続の行動の平均",
        "inputs": {"observation": {"shape": [1, obs_dim]}},
        "nodes": {
            "fc1": {"unit": "nn.Linear",
                    "params": {"in_features": obs_dim,
                               "out_features": hidden},
                    "inputs": "observation"},
            "act1": {"unit": "nn.Tanh", "inputs": "fc1"},
            "fc2": {"unit": "nn.Linear",
                    "params": {"in_features": hidden,
                               "out_features": hidden},
                    "inputs": "act1"},
            "act2": {"unit": "nn.Tanh", "inputs": "fc2"},
            "head": {"unit": "nn.Linear",
                     "params": {"in_features": hidden,
                                "out_features": action_dim},
                     "inputs": "act2"},
        },
        "outputs": {"action": "head"},
    }

    # 連続の行動は, 最後に -1 から 1 ほどの値を元の単位の範囲に広げる. 範囲が
    # 違うままでは, 試す行動が範囲の端か一部だけになり, 報酬が良くならない.
    # 端の無い要素と, 上と下の端が同じ要素は広げない
    ends = [
        pair if None not in pair and pair[0] < pair[1] else (None, None)
        for pair in zip(*limits.values())
    ] if limits else []
    if set(ends) - {(None, None), (-1.0, 1.0)}:
        low, high = map(list, zip(*ends))
        definition["nodes"]["range"] = {
            "unit": "op.ToRange", "params": {"low": low, "high": high},
            "inputs": "head"
        }
        definition["outputs"] = {"action": "range"}

    return definition


def definition_errors(spec: Path, args: dict) -> list[str]:
    """
    方策の頭の定義のエラーを, 実験の出力先を作る前に確かめる関数

    Parameters
    ----------
    spec: Path
        config の model.spec の, プロジェクトの定義
    args: dict
        PolicyNet の引数 (観測の次元数と行動の数)

    Returns
    ----------
    errors: list[str]
        エラーメッセージ (無ければ空)
    """
    # 追加の依存 modelcontrol が必要なので, 関数の中で読み込み
    import torch
    from ml_modelcontrol import build_model, load_spec, validate

    # 読めない定義もエラーとして返る (例外にならない)
    errors = [issue["message"] for issue in validate(spec)
              if issue["severity"] == "error"]
    if errors:
        return errors

    # 方策パッケージの読む側の決まり (観測の入力と行動の出力を 1 つずつ)
    definition = load_spec(spec)
    if len(definition["inputs"]) != 1 or len(definition["outputs"]) != 1:
        errors.append("入力 (観測) と出力 (行動) を 1 つずつにしてください")
        return errors

    # 観測の 1 件の組から, 行動の数の出力が出るか
    model = build_model(spec, seed=0, load_weights=False).eval()
    try:
        with torch.no_grad():
            output = model(torch.zeros(1, args["obs_dim"]))
    except Exception as error:
        errors.append(f"観測 (要素 {args['obs_dim']}) を入れられません "
                      f"({type(error).__name__}: {error}). 定義の入力の形"
                      f"を (1, {args['obs_dim']}) にし, 最初の層が要素 "
                      f"{args['obs_dim']} つを受け取るようにしてください")
        return errors
    if tuple(output.shape) != (1, args["action_dim"]):
        errors.append(f"出力の形 {tuple(output.shape)} が (バッチ, 行動の"
                      f"数 {args['action_dim']}) と違います")

    return errors


def policy_definition(
    cfg: Any, args: dict, limits: Optional[dict[str, list]],
    trial: bool = False
) -> Optional[Path]:
    """
    方策の頭の定義を確かめ, 無ければ既定の定義を書く関数

    Parameters
    ----------
    cfg: Any
        config (model.spec に定義の場所. プロジェクトのディレクトリから)
    args: dict
        PolicyNet の引数
    limits: Optional[dict[str, list]]
        連続の行動を広げる範囲 (action_range)
    trial: bool = False
        見本の環境で試すか (既定の定義は試した結果の出力先に書く)

    Returns
    ----------
    spec: Optional[Path]
        プロジェクトの定義 (エラーがあれば通知して None)
    """
    # 場所が空なら案内. 無ければ観測と行動の空間から既定の定義を書く
    # (ML-CreateArchitecture で開いて直せる)
    if not cfg.model.spec:
        print("config の model.spec に定義の場所を書いてください (既定は "
              "models/policy.yaml)")
        return None
    # 見本の環境に合わせた定義は, プロジェクトとは別の場所 (残すと, 観測の数の
    # 違う環境に書き換えた後の学習が止まるため)
    spec = PROJECT_DIR / cfg.model.spec
    written = not spec.exists()
    if written and trial:
        spec = PROJECT_DIR / TRIAL_DIR / spec.name
    if written:
        spec.parent.mkdir(parents=True, exist_ok=True)
        text = yaml.safe_dump(default_definition(args, limits),
                              allow_unicode=True, sort_keys=False)
        spec.write_text(text, encoding="utf-8")
        print(f"{spec} に観測と行動の空間から既定の定義を書きました")
    errors = definition_errors(spec, args)
    if errors:
        print(f"{spec} の定義にエラーがあります. README の「次にすること」"
              "の 3 のとおり, モデルの作成・選定の段階で開いて直してください "
              "(ファイルを消すと次の学習で既定の定義を書き直します)")
        for message in errors:
            print(f"- {message}")
        return None

    return spec


def model_file(
    spec: Path, experiment: Experiment
) -> tuple[Path, Optional[Path]]:
    """
    方策の頭を組み立てる定義のファイルと, 定義の中の相対の参照 (外部の
    重みなど) の起点を返す関数

    Parameters
    ----------
    spec: Path
        config の model.spec の, プロジェクトの定義
    experiment: Experiment
        実験 (ML-Found が実験にコピーした定義の場所 model_spec_path と, コピーした
        元の定義 model_spec_source)

    Returns
    ----------
    path: Path
        ML-Found が実験にコピーした定義 (学習を始めたときの定義). コピーできなければ
        プロジェクトの定義
    base_dir: Optional[Path]
        相対の参照の起点 (コピーなら元の定義のディレクトリ. プロジェクトの
        定義なら None で, 定義のディレクトリ)
    """
    # コピーの相対の参照は元の定義の場所から (コピーの隣には重みが無い)
    if experiment.model_spec_path is not None:
        path = Path(experiment.model_spec_path)
        base_dir = Path(experiment.model_spec_source).parent
        return path, base_dir

    # コピーが無ければ理由を通知して, プロジェクトの定義
    experiment.logger.warning(
        "モデルの定義を実験にコピーできなかったので, 学習のプロジェクトの定義から"
        "組み立てます (理由は source.yaml の model_spec の status)"
    )
    path = spec
    base_dir = None

    return path, base_dir


def algorithm_of(env: Any, cfg: Any) -> str:
    """
    学習の方法を決める関数

    Parameters
    ----------
    env: Any
        環境
    cfg: Any
        config (algorithm. auto なら空間から)

    Returns
    ----------
    algorithm: str
        reinforce か actor_critic (auto は番号で選ぶ行動なら reinforce,
        連続の行動なら actor_critic)
    """
    # 連続の行動は価値の関数で利得を見積もる方が安定しやすい
    algorithm = str(cfg.algorithm)
    if algorithm == "auto":
        algorithm = ("actor_critic" if space_kind(env) == "Box"
                     else "reinforce")
    if algorithm not in ("reinforce", "actor_critic"):
        raise ValueError(
            f"algorithm の {algorithm} は知らない方法です (auto, reinforce, "
            "actor_critic)"
        )

    return algorithm


def make_step(algorithm: str, cfg: Any) -> Any:
    """
    学習の方法の step を作る関数

    Parameters
    ----------
    algorithm: str
        reinforce か actor_critic
    cfg: Any
        config (loss の係数)

    Returns
    ----------
    step: Any
        ML-Found の ReinforceStep か ActorCriticStep
    """
    # 追加の依存 rl が必要なので, 関数の中で読み込み
    from ml_found.rl import ActorCriticStep, ReinforceStep

    if algorithm == "actor_critic":
        step = ActorCriticStep(
            value_coef=cfg.loss.value_coef,
            entropy_coef=cfg.loss.entropy_coef,
            gae_lambda=cfg.loss.gae_lambda
        )
        return step
    step = ReinforceStep(entropy_coef=cfg.loss.entropy_coef)

    return step


def optional_list(value: Any) -> Optional[list]:
    """
    config の並びを, 安全上の制約に渡す並びにする関数

    Parameters
    ----------
    value: Any
        config の値 (null か並び)

    Returns
    ----------
    items: Optional[list]
        並び (null なら None. 要素の null は制限なし)
    """
    # OmegaConf の並びを Python の並びに
    items = None if value is None else list(value)

    return items


def build_guards(env: Any, cfg: Any) -> dict:
    """
    config の安全上の制約から, 方策パッケージに書く安全上の制約を作る関数

    Parameters
    ----------
    env: Any
        環境 (観測と行動の空間)
    cfg: Any
        config (guards)

    Returns
    ----------
    guards: dict
        ML-Found の make_guards の安全上の制約
    """
    # 追加の依存 rl が必要なので, 関数の中で読み込み
    from ml_found.rl import make_guards

    # 番号で選ぶ行動の決めた行動が空なら, どの番号か決められないので
    # 止める (連続の行動は ML-Found のとおり 0 の行動)
    setting = cfg.guards
    action = setting.fallback_action
    fallback = setting.fallback
    if fallback == "action" and action is None and (
        space_kind(env) == "Discrete"
    ):
        fallback = "stop"
    guards = make_guards(
        env.observation_space, env.action_space,
        action_low=optional_list(setting.action_low),
        action_high=optional_list(setting.action_high),
        allowed_actions=optional_list(setting.allowed_actions),
        observation_low=optional_list(setting.observation_low),
        observation_high=optional_list(setting.observation_high),
        fallback=fallback,
        fallback_action=(list(action) if hasattr(action, "__len__")
                         else action)
    )

    return guards


def fallback_notice(guards: dict) -> Optional[str]:
    """
    書き出す外れたときの動きが問題の答えと違うときの通知を作る関数

    Parameters
    ----------
    guards: dict
        make_guards の安全上の制約

    Returns
    ----------
    notice: Optional[str]
        通知の文 (答えのとおりなら None)
    """
    # 答えのとおりなら通知しない
    kind = guards["fallback"]["kind"]
    if kind == FALLBACK:
        return None

    # 答えが決めた行動なら, 答えの文と直し方を添える (決めた行動が空なら
    # 番号を書くだけで足りる)
    answer = FALLBACK_NAMES.get(FALLBACK, FALLBACK) + (
        f" ({FALLBACK_ACTION})" if FALLBACK_ACTION else ""
    )
    notice = (f"外れたときの動きを「{FALLBACK_NAMES.get(kind, kind)}」で"
              f"書き出しました。問題の設定の答えは「{answer}」です。")
    if FALLBACK == "action":
        notice += FALLBACK_FIX if FALLBACK_ACTION else FALLBACK_BLANK_FIX

    return notice


def guards_numbered(guards: dict) -> bool:
    """
    安全上の制約に数の範囲が 1 つでもあるかを返す関数

    Parameters
    ----------
    guards: dict
        make_guards の安全上の制約

    Returns
    ----------
    numbered: bool
        行動の範囲か止める条件の要素に, null でない値があるか
    """
    # 範囲の項目の要素のどれかが数
    keys = ("action_low", "action_high", "allowed_actions",
            "observation_low", "observation_high")
    numbered = any(value is not None for key in keys
                   for value in (guards.get(key) or []))

    return numbered


def describe_guards(guards: dict) -> str:
    """
    安全上の制約を 1 行の文にする関数 (評価の表と train.log のため)

    Parameters
    ----------
    guards: dict
        make_guards の安全上の制約

    Returns
    ----------
    text: str
        安全上の制約の項目と値 (JSON の書き方. 制限なしは null)
    """
    # 外れたときの動きと, 他の項目
    fallback = guards["fallback"]
    items = [f"{key} {json.dumps(value)}" for key, value in guards.items()
             if key != "fallback"]
    items.append(f"fallback {fallback['kind']}"
                 + (f" ({fallback['action']})"
                    if fallback["kind"] == "action" else ""))
    text = ", ".join(items)

    return text


def summarize(rows: list[dict]) -> dict:
    """
    evaluate_policy のエピソードごとの行を, 1 つの要約にする関数

    Parameters
    ----------
    rows: list[dict]
        evaluate_policy の行

    Returns
    ----------
    summary: dict
        stopped (stop か handover で止めたエピソードの数), finished (止めずに
        終えた数), reward (止めずに終えたエピソードの報酬の和の平均. 無ければ
        None), steps (ステップ数の合計), 安全上の制約の結果ごとの数の合計
    """
    # 途中で止めると減点も受けずに終わり, 動かないほど良く見えるので, 報酬は
    # 止めずに終えたエピソードだけの平均
    rewards = [row["reward"] for row in rows
               if row["end"] not in STOP_STATUSES]
    summary = {
        "stopped": len(rows) - len(rewards), "finished": len(rewards),
        "reward": sum(rewards) / len(rewards) if rewards else None,
        "steps": sum(row["length"] for row in rows),
    }
    for status in STATUSES:
        summary[status] = sum(row[status] for row in rows)

    return summary


def evaluate_guards(
    model: Any, env: Any, cfg: Any, experiment: Experiment, spec: Path,
    guards: dict, metadata: dict
) -> list[dict]:
    """
    方策を安全上の制約と一緒に書き出し, 読み込み直して安全上の制約を当てたまま環境で動かす
    関数

    Parameters
    ----------
    model: Any
        学習した後の方策
    env: Any
        安全上の制約を付けた評価の環境 (観測と行動の空間もここから)
    cfg: Any
        config (evaluation)
    experiment: Experiment
        実験 (policy/ に書き出し, train.log に記録)
    spec: Path
        方策の頭を組み立てた定義 (方策パッケージにコピーし, 読み込み直しに使う)
    guards: dict
        安全上の制約
    metadata: dict
        方策パッケージの metadata

    Returns
    ----------
    rows: list[dict]
        エピソードごとの evaluate_policy の行 (guards の文を足す)
    """
    # 追加の依存 rl が必要なので, 関数の中で読み込み
    from ml_found.rl import evaluate_policy, export_policy, load_policy
    from ml_modelcontrol import build_model

    # 実験の中の policy/ に方策の頭 (重みの名前が定義から組み立てたモデル
    # と同じ) を書き出し, 定義をコピーする. コピーした定義から組み立てた新しいモデル
    # に読み込み直して (重みは方策パッケージから) 安全上の制約を当てたエピソードを動かす
    place = Path(experiment.run_dir) / "policy"
    export_policy(place, model.actor, env.observation_space,
                  env.action_space, guards, metadata=metadata)
    shutil.copy(spec, place / POLICY_SPEC)
    policy = load_policy(
        place, build_model(place / POLICY_SPEC, seed=0, load_weights=False)
    )
    episodes = evaluate_policy(
        policy, env, episodes=cfg.evaluation.guarded_episodes,
        seed=cfg.evaluation.guarded_seed,
        max_steps=cfg.env.max_episode_steps
    )
    text = describe_guards(guards)
    rows = [{"guards": text, **row} for row in episodes]
    summary = summarize(episodes)
    reward = (
        f"止めずに終えた {summary['finished']} エピソードの報酬の和の平均 "
        f"{summary['reward']:.2f}" if summary["finished"]
        else "全て途中で止めたので, 報酬の平均は出せない"
    )
    message = (
        f"安全上の制約を付けた評価: 途中で止めたエピソード {summary['stopped']} / "
        f"{len(rows)}, {reward}, ステップ数 {summary['steps']}, "
        + ", ".join(f"{status} {summary[status]}" for status in STATUSES)
    )
    experiment.logger.info(message)
    print(message)

    return rows


def main() -> None:
    """
    環境で方策を学び, 安全上の制約と一緒に書き出して安全上の制約付きで確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # config. 学習の方法の名前の確認
    cfg, diff = load_project_config(str(PROJECT_DIR))
    if str(cfg.algorithm) not in ALGORITHMS:
        print(f"config の algorithm の {cfg.algorithm} は知らない方法です "
              f"({', '.join(ALGORITHMS)} のどれかにしてください)")
        sys.exit(1)

    # 学習用, 検証用, 安全上の制約を付けた評価用の環境は別に作る. 安全上の制約も学習の前に
    # 作る. Gymnasium が足りないか安全上の制約がエラーなら, 出力先を作る前に止める
    try:
        require("rl")
        read_environment(cfg)
        train_env = make_environment(cfg)
        valid_env = make_environment(cfg)
        guard_env = make_environment(cfg)
    except MissingRequirementError as error:
        print(error)
        sys.exit(1)
    # 見本の環境の結果を課題の結論と読み違えないように, 試すと指定しない
    # 限り終了. 試す場合の結果は別の出力先に
    sample = is_sample(train_env)
    if sample and not cfg.env.get("try_sample"):
        print(SAMPLE_STOP)
        sys.exit(1)
    if sample:
        cfg.experiment.output_dir = TRIAL_DIR
    # 空間を先に確かめる (扱えない空間を安全上の制約のエラーと取り違えないように)
    try:
        args = model_args(train_env, cfg)
    except ValueError as error:
        print(f"環境の空間を扱えません ({error})")
        sys.exit(1)
    try:
        require("modelcontrol")
    except MissingRequirementError as error:
        print(error)
        sys.exit(1)
    try:
        guards = build_guards(guard_env, cfg)
    except ValueError as error:
        print(f"config の guards を直してください ({error})。範囲の要素の"
              "数を観測と行動の空間に合わせ、決めた行動 (guards.fallback_"
              "action) は選んでよい行動から選んでください。")
        sys.exit(1)
    # 方策の頭の定義 (無ければ空間と安全上の制約から既定の定義を書く)
    limits = action_range(train_env, guards)
    spec = policy_definition(cfg, args, limits, trial=sample)
    if spec is None:
        sys.exit(1)
    from ml_found.rl import EvaluationLoader, Exploration, RolloutLoader
    algorithm = algorithm_of(train_env, cfg)
    name = environment_name(cfg)
    numbered = guards_numbered(guards)
    notice = fallback_notice(guards)

    # 実験. config の requires が足りなければ, start_experiment が出力先を
    # 作る前に止まるので, 入れ方を示して終了
    try:
        experiment = start_experiment(cfg, diff, str(PROJECT_DIR))
    except MissingRequirementError as error:
        print(error)
        sys.exit(1)

    # 何の実験か. 方策は役割では効果を見積もる (effect), 出力の形は
    # 行動 (action), 正解の出どころは環境の報酬 (environment)
    write_task(experiment, {
        "role": "effect", "output": "action",
        "what": SAMPLE_NOTE if sample else PREDICT,
        "target": {"kind": "reward",
                   "origin": {"type": "environment", "name": name}},
        "method": METHOD,
    })
    experiment.logger.info(
        f"問題: {PROBLEM_NAME}. ${predict_log}環境: {name}, 行動の空間: "
        f"{space_kind(train_env)}, 学習の方法: {algorithm}, 安全上の制約: "
        f"{describe_guards(guards)}"
    )
    if sample:
        experiment.logger.warning(SAMPLE_NOTE)
    if not numbered:
        experiment.logger.warning(NO_LIMITS)
    if notice:
        experiment.logger.warning(notice)
        print(notice)

    # 学習の途中で env.py を書き換えても残るように, 学習の前に環境をコピーする.
    # 見本の環境では方策パッケージを作らないので, コピーもしない
    copied = None
    if not sample:
        copied = keep_environment(experiment, cfg)

    # 1 エポックは rollout.episodes のエピソード (batch_episodes ごとに
    # 更新), 検証は別の種のエピソードを最もスコアの高い行動 (連続の行動は
    # 平均) で
    from ml_modelcontrol import build_model
    path, base_dir = model_file(spec, experiment)
    actor = build_model(path, seed=cfg.experiment.seed, base_dir=base_dir)
    model = PolicyNet(actor, **args)

    # 行動を広げる範囲と, 学習の範囲で気を付けること
    ranges = model_ranges(model, args["action_dim"])
    widened = widened_text(limits, ranges)
    if widened:
        experiment.logger.info(widened)
        print(widened)
    for words in range_notices(cfg, guards, limits, ranges):
        tell(experiment, words)
    train_loader = RolloutLoader(
        train_env, model, episodes=cfg.rollout.episodes,
        batch_episodes=cfg.rollout.batch_episodes, gamma=cfg.rollout.gamma,
        exploration=Exploration(cfg.rollout.temperature,
                                cfg.rollout.epsilon),
        seed=cfg.experiment.seed,
        max_episode_steps=cfg.env.max_episode_steps,
        safety_key=cfg.safety_key, success_key=cfg.success_key
    )
    valid_loader = EvaluationLoader(
        valid_env, model, episodes=cfg.evaluation.episodes,
        seed=cfg.env.valid_seed,
        max_episode_steps=cfg.env.max_episode_steps,
        safety_key=cfg.safety_key, success_key=cfg.success_key
    )
    trainer = Trainer(model, experiment, make_step(algorithm, cfg))
    READ.paths.clear()
    with READ:
        trainer.fit(train_loader, valid_loader)
    if copied is not None:
        keep_late_files(experiment, cfg, copied)

    # 見本の環境の方策は課題では使えないので, 方策パッケージと評価の表を
    # 作らずに終了. 問題の設定も添えない (課題の結果として読まれないように)
    run_dir = Path(experiment.run_dir)
    if sample:
        for env in (train_env, valid_env, guard_env):
            env.close()
        print(f"保存先: {run_dir}")
        print("学習のコードは最後まで動きました。保存先にあるのは見本の環境で"
              "試した記録で、この課題の結果ではありません。方策パッケージは"
              "作っていません。")
        return

    # 実験だけで見直せるように, 問題の設定のコピー (元の問題の場所
    # origin も残る)
    shutil.copy(PROJECT_DIR / "problem.yaml", run_dir / "problem.yaml")

    # 結果の表示. 書き出す重みは, 最良のモデルに戻した場合だけ最良の
    # エポック (select_best: false などは最後)
    best = trainer.final_weights == "best"
    epoch = trainer.checkpoint.best_epoch if best else trainer.epoch
    weights = "最良のモデル" if best else "最後のエポックの重み"
    print(f"保存先: {run_dir}")
    print(f"書き出す重み: {weights} (エポック {epoch})")

    # 安全上の制約と一緒に方策パッケージ (policy/) に書き出し, 読み込み直して安全上の制約付きで
    # 動かした結果をガードレール指標の表に
    # metadata には, 安全上の制約を数にしたか (guards_set) と問題の安全上の制約の
    # 文も残す (数が無いまま書き出した方策パッケージと分かるように)
    metadata = {
        "env_id": cfg.env.id or None, "algorithm": algorithm,
        "epoch": epoch,
        "model": {"spec": POLICY_SPEC},
        "approver": APPROVER, "guards_set": numbered,
        "guards_text": {"action_limits": ACTION_LIMITS, "stop": STOP},
    }
    if not cfg.env.id:
        metadata["entry_point"] = name
    rows = evaluate_guards(trainer.model, guard_env, cfg, experiment, path,
                           guards, metadata)
    save_evaluation(
        experiment, "guarded_episodes", rows, "environment",
        description="書き出した方策を読み込み直し、安全上の制約を当てて環境で動かした"
        f"エピソード ({weights})。1 行が 1 エピソードで、歩ごとの安全上の制約の"
        "結果の数。実機での結果は別に確かめる。"
        + (STOPPED_NOTE if any(row["end"] in STOP_STATUSES for row in rows)
           else "")
        + ("" if numbered else NO_LIMITS) + (notice or ""),
        guard=True, epoch=epoch, better=GUARDED_BETTER
    )
    for env in (train_env, valid_env, guard_env):
        env.close()
    print(f"方策パッケージ: {run_dir / 'policy'} (使ってよいかと安全上の制約の範囲は "
          f"{APPROVER or '承認する人'} が決める)")


if __name__ == "__main__":
    main()
'''

# 決めた行動が番号でも値でもないときの, config の guards のコメント (行
# ごと)
UNREAD_ACTION = (
    "決めた行動が番号でも値でもないので, どの行動か決められない. 学習が",
    "回るように外れたときの動きを stop (止める) で書き出した. TODO: 決めた",
    "行動の番号 (連続の行動なら値の並び) を fallback_action に書き, fallback",
    "を action にすると答えのとおりになる",
)

# エピソードの成功を知らせる info の名前 (Gymnasium の環境で広く使われて
# いるもの. env.py と config に書く)
SUCCESS_KEY = "is_success"

# 見本の環境の速さの式 (書き出す env.py の step と train.py の見分けに使う)
SAMPLE_MOTION = ("self.velocity = 0.9 * self.velocity + "
                 "0.05 * self.push(action)")

# 自作の環境の行動の範囲の配列を, 折り返さずに書ける長さ (high= の後ろ)
MAX_ENDS = 60

# config の env の, 見本の環境のまま試す指定 (環境の登録名があれば書かない)
TRY_SAMPLE = '''
  # env.py の step に見本の速さの式が残っていると, 学習は始まらない. 学習の
  # コードが動くかだけを試すなら true にする (結果は trial_outputs に残し,
  # 方策パッケージは作らない). env.py を書き換えた後は, true でも false でも
  # 動きは同じ
  try_sample: false'''

# config の基準 (ML-Found のプロジェクトの形)
POLICY_CONFIG = Template('''# ML-Found が使う設定 (ML-Quest が問題から書き出したテンプレート)
$requires
experiment:
  name: $experiment
  seed: 0
  device: cpu

optimizer:
  name: Adam
  params:
    lr: 0.01

trainer:
  epochs: 20
  # 問題の「最良を選ぶ指標」. 強化学習の valid/reward は評価の
  # エピソードの報酬の和の平均 (大きいほど良い. max), valid/loss はその
  # 符号を反転した値 (小さいほど報酬が大きい. min)
  monitor: $monitor
  mode: $mode
  # 評価の報酬が上限で並んだ場合は, 学習のエピソードの報酬が大きい方
  monitor_tiebreak: train/reward
  monitor_tiebreak_mode: max

# プロジェクト固有の設定
env:
  # Gymnasium の環境の登録名 (問題の答え). null なら env.py の
  # ProjectEnv
  id: $env_id$try_sample
  # 検証 (評価のエピソード) の乱数の種と, 1 エピソードのステップ数の上限 (null
  # なら環境の上限)
  valid_seed: 10000
  max_episode_steps: null

# 学習の方法 (auto は番号で選ぶ行動なら reinforce, 連続の行動なら
# actor_critic)
algorithm: auto

rollout:
  # 1 エポックのエピソード数と, 1 回の更新のエピソード数
  episodes: 20
  batch_episodes: 5
  gamma: 0.99
  temperature: 1.0
  epsilon: 0.0

evaluation:
  # 学習中の検証のエピソード数
  episodes: 10
  # 書き出した方策を安全上の制約付きで動かすエピソード数と乱数の種
  guarded_episodes: 10
  guarded_seed: 20000

loss:
  entropy_coef: 0.01
  # actor_critic だけで使う係数
  value_coef: 0.5
  gae_lambda: 0.95

model:
  # 方策の頭 (観測から行動のスコアか平均) の ML-ModelControl の形のモデルの
  # 定義 (モデルの作成・選定の段階で組む). 無ければ train.py が観測と行動の
  # 空間から既定の定義を書く. 方策パッケージにコピーする
  spec: models/policy.yaml
  # spec のファイルが無いうちは train.py が既定の定義を書いて学習することの
  # 目印 (学習・評価の段階の学習の準備が読む. train.py は読まない)
  placeholder: true
  # 価値の関数と既定の定義の隠れ層の次元数 (定義を書いた後に変えても方策
  # の頭の大きさは変わらない. 価値の関数だけ)
  hidden_dim: 64

# 安全の違反を知らせる info の名前 (問題の答え. 無ければ cost)
safety_key: $safety_key

# エピソードの成功を知らせる info の名前. 環境が最後の歩の info に入れた値
# (True か False) で成功の回数を数え, 前の方策と比べる. 環境が入れなければ,
# 報酬の和の平均で比べる
success_key: $success_key

# 書き出す方策の安全上の制約 (policy/). 範囲は$approver決めて承認する. 値は
# 問題の設定で答えた数の並び (null は制限なし). 要素の数は観測と行動の空間
# に合わせる
guards:
$limits_comment
  action_low: $action_low
  action_high: $action_high
  allowed_actions: $allowed_actions
$stop_comment
  observation_low: $observation_low
  observation_high: $observation_high
  # 外れたときの動き (stop, handover, action. 問題の答え) と, action
  # の場合の行動. 行動が null なら, 連続の行動は 0 の行動, 番号で選ぶ
  # 行動は train.py が stop にして書き出す$fallback_comment
  fallback: $fallback
  fallback_action: $fallback_action
''')


def one_line(text: Any) -> Optional[str]:
    """
    文の改行と続く空白を, 1 つの空白にする関数

    Parameters
    ----------
    text: Any
        文 (None はそのまま)

    Returns
    ----------
    line: Optional[str]
        1 行の文 (空なら None)
    """
    # config のコメント, README の箇条, 推論パッケージの metadata を崩さないように
    line = " ".join(str(text).split()) if text is not None else None
    line = line or None

    return line


def fallback_value(value: Any) -> Any:
    """
    問題の設定の決めた行動を, config に書ける数か数の並びにする関数

    Parameters
    ----------
    value: Any
        決めた行動の答え (文, 数か数の並び)

    Returns
    ----------
    action: Any
        数か数の並び (読めない文と空なら None)
    """
    # 数と数の並びはそのまま, 文は数か , 区切りの数として読む
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return value if math.isfinite(value) else None
    if isinstance(value, list):
        numbers = [fallback_value(item) for item in value]
        return numbers if numbers and None not in numbers else None
    pieces = [piece.strip() for piece in str(value).split(",")]
    numbers = []
    for piece in pieces:
        try:
            number = float(piece)
        except ValueError:
            return None
        if not math.isfinite(number):
            return None
        numbers.append(int(number) if number.is_integer() else number)
    action = numbers[0] if len(numbers) == 1 else numbers

    return action


def yaml_comment(title: str, text: Optional[str]) -> str:
    """
    問題の設定の文の答えを, config の 1 行ずつのコメントにする関数

    Parameters
    ----------
    title: str
        項目の名前
    text: Optional[str]
        文の答え (無ければ「答えなし」)

    Returns
    ----------
    lines: str
        「  # 」で始まる行
    """
    # 改行は空白にし, 70 文字ほどで折り返す
    flat = " ".join(str(text).split()) if text else "答えなし"
    body = f"{title} (問題): {flat}"
    width = 70
    lines = "\n".join(f"  # {body[start:start + width]}"
                      for start in range(0, len(body), width))

    return lines


def policy_script(problem: dict, literal: Callable) -> str:
    """
    問題の設定から, 方策を学ぶスクリプトを作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)
    literal: Callable
        値を Python の式にする関数 (skeleton.literal)

    Returns
    ----------
    script: str
        train.py の中身
    """
    # 頭と学習の流れ
    head = Template(POLICY_HEAD).substitute(
        name=literal(str(problem.get("name", ""))),
        predict=literal(str(active_value(problem, f"{PART}.what") or "")),
        method=literal(active_value(problem, f"{PART}.method")),
        approver=literal(one_line(
            active_value(problem, f"{PART}.policy.approver")
        )),
        action_limits=literal(
            active_value(problem, f"{PART}.policy.action_limits")
        ),
        stop=literal(active_value(problem, f"{PART}.policy.stop")),
        fallback=literal(
            active_value(problem, f"{PART}.policy.fallback") or "stop"
        ),
        fallback_action=literal(one_line(
            active_value(problem, f"{PART}.policy.fallback_action")
        )),
        fallback_names=literal(FALLBACK_NAMES),
        sample_motion=SAMPLE_MOTION,
    )
    # train.log の初めの行の方策が出すもの (空なら省く)
    made = ("方策が出すもの: {PREDICT}. "
            if active_value(problem, f"{PART}.what") else "")
    script = head + Template(POLICY_MAIN).substitute(predict_log=made)

    return script


def policy_copy_script() -> str:
    """
    環境のファイルを実験にコピーするスクリプトを返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    script: str
        environment_copy.py の中身 (学習する Python には ML-Quest が無いので,
        同じ中身をプロジェクトに書き出す)
    """
    script = Path(environment_copy.__file__).read_text(encoding="utf-8")

    return script


def policy_env(stages: dict) -> Optional[str]:
    """
    自作の環境のテンプレートを作る関数

    Parameters
    ----------
    stages: dict
        受け渡し (policy の env_id と safety_key)

    Returns
    ----------
    script: Optional[str]
        env.py の中身 (環境の登録名を答えていれば None)
    """
    # 登録名があれば Gymnasium の環境を使う
    policy = stages["policy"]
    if policy["env_id"]:
        return None

    # 空間の大きさは安全上の制約の答えの要素の数 (config の guards と
    # 食い違って学習の前に止まらないように)
    numbers = guard_numbers_of(policy)
    observation = (numbers.get("observation_low")
                   or numbers.get("observation_high") or [None, None])
    script = POLICY_ENV.substitute(
        safety_key=json.dumps(policy["safety_key"], ensure_ascii=False),
        success_key=json.dumps(SUCCESS_KEY),
        obs_dim=len(observation), sample_motion=SAMPLE_MOTION,
        **action_space_of(numbers)
    )

    return script


def guard_numbers_of(policy: dict) -> dict[str, list]:
    """
    安全上の制約の答えを, make_guards に渡す数の並びにする関数

    Parameters
    ----------
    policy: dict
        受け渡しの policy (action_limits と stop は答えの文)

    Returns
    ----------
    numbers: dict[str, list]
        make_guards の範囲の引数の名前ごとの数か None の並び (答えに無い
        名前と読めない答えは入らない)
    """
    # 確認で読めない答えは書き出す前に止まるので, 読めた数だけを集める
    numbers: dict[str, list] = {}
    for key, names in GUARD_NAMES.items():
        text = policy[key.rsplit(".", 1)[-1]]
        if isinstance(text, str):
            numbers.update(guard_numbers(text, names)[0])

    return numbers


def action_space_of(numbers: dict[str, list]) -> dict[str, str]:
    """
    行動の範囲の答えから, 自作の環境の行動の空間を決める関数

    Parameters
    ----------
    numbers: dict[str, list]
        make_guards の範囲の引数の名前ごとの数の並び

    Returns
    ----------
    values: dict[str, str]
        action_space (空間を作る式) と action_note (TODO のコメントの続き)
    """
    # 選んでよい番号があれば番号で選ぶ行動 (番号は 0 から, 3 つ以上)
    allowed = [int(value) for value in numbers.get("allowed_actions") or []
               if value is not None]
    if allowed or not (
        numbers.get("action_low") or numbers.get("action_high")
    ):
        count = max([3, *(value + 1 for value in allowed)])
        values = {
            "action_space": f"spaces.Discrete({count})",
            "action_note": (f" 0 から {count - 1} の番号 (真ん中の番号より"
                            "小さいと左, 大きいと右に押す)"),
        }
        return values

    # 下限か上限があれば, その範囲の連続の行動 (学習で試す行動も, この範囲に
    # 収まる)
    size = len(numbers.get("action_low") or numbers["action_high"])
    low = ends_text(numbers.get("action_low") or [None] * size, "-np.inf")
    high = ends_text(numbers.get("action_high") or [None] * size, "np.inf")
    values = {
        "action_space": (
            f"spaces.Box(\n            low={low},\n            high={high},\n"
            "            dtype=np.float32\n        )"
        ),
        "action_note": (f" {size} 要素の連続の値 (範囲は問題の\n        # 設定の"
                        "答え. 見本の動きは, 平均を -1 から 1 に切って, 負なら"
                        "左, 正な\n        # ら右に押す)"),
    }

    return values


def ends_text(ends: list, blank: str) -> str:
    """
    行動の範囲の端を, 自作の環境に書く NumPy の配列の式にする関数

    Parameters
    ----------
    ends: list
        行動の要素ごとの端 (無ければ None)
    blank: str
        端の無い要素に書く式

    Returns
    ----------
    text: str
        式 (1 行に収まらなければ折り返す)
    """
    items = ", ".join(blank if end is None else json.dumps(end)
                      for end in ends)
    text = f"np.array([{items}], dtype=np.float32)"
    if len(text) > MAX_ENDS:
        indent = " " * 16
        lines = textwrap.fill(items, width=79, initial_indent=indent,
                              subsequent_indent=indent)
        text = f"np.array([\n{lines}\n            ], dtype=np.float32)"

    return text


def policy_config(
    problem: dict, experiment: str, stages: dict, requires: str
) -> str:
    """
    方策を学ぶ config の基準を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)
    experiment: str
        実験の名前
    stages: dict
        受け渡し (training の監視と, policy の守り)
    requires: str
        一番上の requires の行 (skeleton.requires_text)

    Returns
    ----------
    text: str
        configs/default/train.yaml の中身
    """
    # 守りの答え (文はコメント, 外れたときの動きと決めた行動は値)
    policy = stages["policy"]
    training = stages["training"]
    approver = policy["approver"]
    fallback = written_fallback(policy)
    action = fallback_value(policy["fallback_action"])
    fallback_comment = ""
    if fallback != (policy["fallback"] or "stop"):
        fallback_comment = "\n" + yaml_comment(
            "決めた行動", policy["fallback_action"]
        ) + "\n" + "\n".join(f"  # {line}" for line in UNREAD_ACTION)
    text = POLICY_CONFIG.substitute(
        requires=requires,
        experiment=json.dumps(experiment, ensure_ascii=False),
        monitor=training["monitor"], mode=training["mode"],
        env_id=json.dumps(policy["env_id"]) if policy["env_id"] else "null",
        try_sample="" if policy["env_id"] else TRY_SAMPLE,
        safety_key=json.dumps(policy["safety_key"], ensure_ascii=False),
        success_key=json.dumps(SUCCESS_KEY),
        approver=f" {one_line(approver)} が" if approver else "人が",
        limits_comment=yaml_comment(
            "行動の範囲", limits_text(policy["action_limits"])
        ),
        stop_comment=yaml_comment("止める条件", limits_text(policy["stop"])),
        fallback_comment=fallback_comment,
        fallback=fallback,
        fallback_action=json.dumps(action) if action is not None else "null",
        **guard_settings(policy),
    )

    return text


def written_fallback(policy: dict) -> str:
    """
    config の guards に書く外れたときの動きを決める関数

    Parameters
    ----------
    policy: dict
        受け渡しの policy (fallback と fallback_action は答え)

    Returns
    ----------
    fallback: str
        stop, handover, action (決めた行動が番号でも値でもない文なら, どの
        行動か決められないので stop)
    """
    # 答えが無ければ止める. 決めた行動の文が読めなければ止める
    fallback = policy["fallback"] or "stop"
    unread = (one_line(policy["fallback_action"]) is not None
              and fallback_value(policy["fallback_action"]) is None)
    if fallback == "action" and unread:
        fallback = "stop"

    return fallback


def guard_settings(policy: dict) -> dict[str, str]:
    """
    問題の設定の行動の範囲と止める条件を, config の guards の値にする関数

    Parameters
    ----------
    policy: dict
        受け渡しの policy (action_limits と stop は答えの文)

    Returns
    ----------
    settings: dict[str, str]
        make_guards の範囲の引数の名前ごとの YAML の値 (答えに無い名前は
        null)
    """
    # 確認で読めない答えは書き出す前に止まるので, 読めた数だけを書く
    settings = {name: "null" for names in GUARD_NAMES.values()
                for name in names}
    settings.update({name: json.dumps(values)
                     for name, values in guard_numbers_of(policy).items()})

    return settings


def fallback_note(policy: dict) -> str:
    """
    README の安全上の制約の箇条に添える, 決めた行動の扱いの文を作る関数

    Parameters
    ----------
    policy: dict
        受け渡しの policy (fallback と fallback_action は答え)

    Returns
    ----------
    note: str
        文 (外れたときの動きが決めた行動でなければ空)
    """
    # 答えが決めた行動でなければ添えない
    if policy["fallback"] != "action":
        return ""

    # 番号でも値でもない文は止める動きで書き出した. 空は空間で決まる
    text = one_line(policy["fallback_action"])
    if written_fallback(policy) != "action":
        note = (f"答えの決めた行動「{text}」は番号でも値でもなく, どの行動"
                "か決められないので, 学習が回るように `stop` (止める) で"
                "書き出した. 決めた行動の番号 (連続の行動なら値の並び) を "
                "config の `guards.fallback_action` に書き, `guards.fallback` "
                "を `action` にすると答えのとおりになる. ")
        return note
    if text is None:
        note = ("決めた行動が空なので, 連続の行動では 0 の行動にし, 番号で"
                "選ぶ行動では `train.py` が `stop` (止める) にして書き出す. ")
        return note
    note = ""

    return note


def policy_name(problem: dict) -> str:
    """
    方策の骨組みの, 実験の名前の元を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    raw: str
        環境の登録名と policy (自作の環境なら env_policy)
    """
    # 目的の列とタスクの代わり
    raw = f"{env_id_of(problem) or 'env'}_policy"

    return raw


def policy_readme(problem: dict, stages: dict) -> str:
    """
    方策を学ぶプロジェクトの README を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)
    stages: dict
        受け渡し

    Returns
    ----------
    text: str
        Markdown の文書
    """
    # 筋道の要約
    policy = stages["policy"]
    monitor = stages["training"]["monitor"]
    names = {item["value"]: item["label"] for item in FALLBACKS}
    lines = [f"# {problem.get('name', '')}", "",
             "ML-Quest で問題 (`problem.yaml`) から書き出した, "
             "ML-Found の学習のプロジェクトのテンプレート (Gymnasium の形の環境で方策を"
             "学び, 安全上の制約と一緒に書き出す).", "", "## 課題から行動まで", ""]
    lines += [f"- {one_line(sentence)}" for sentence in describe(problem)]

    # 1 から 4. 環境, 守り, 学習, 推論
    environment = (
        f"1. **環境**: Gymnasium の `{policy['env_id']}` (問題の答え. co"
        "nfig の `env.id`). 学習用, 検証用, 安全上の制約を付けた評価用に別々に作る"
        if policy["env_id"] else
        "1. **環境 (先に書き換える)**: 問題に Gymnasium の環境の登録名が無い"
        "ので, 自作の環境のテンプレート `env.py` (`ProjectEnv`. 目印 TODO) を書き"
        "出した. 今の中身は見本 (台の上の点を真ん中に寄せるだけの環境) で, "
        "この課題とは関係が無い. `step` に見本の速さの式が残っていると, "
        "`python train.py` は学習を始めずに止まる. 観測と行動の空間, 初めの"
        "状態, 動き, 報酬を, この課題の環境 (自作のシミュレータ, 実機との"
        "つなぎ) に合わせて書き換える. `succeeded` には, 成功とみなす条件"
        "を書く. 書くと, 前の方策と今の方策を成功の回数で比べられる (書か"
        "なければ報酬の和の平均で比べる). "
        "観測と行動の空間の大きさは, 問題の設定の安全上の制約の要素の数 "
        "(config の `guards`) に合わせてある. 連続の行動の空間には, 答えた行動"
        "の範囲を書いてある. 実機につなぐなら, 学習は行動を"
        "試すので外れたときの損に気を付ける. Gymnasium に登録した環境なら, "
        "config の `env.id` にその名前を書けば `env.py` は使わない. 学習の"
        "コードが動くかだけを試すなら, `python train.py env.try_sample=true` "
        "を実行する (結果は `trial_outputs/` に残り, 方策パッケージは作らない)"
    )
    approver = one_line(policy["approver"]) or "承認する人"
    fallback = written_fallback(policy)
    lines += [
        "", "## 次にすること", "",
        "学習する環境には ML-Found, Gymnasium (ML-Found の追加の依存 `rl`)"
        ", ML-ModelControl (`modelcontrol`) を入れる (config の `requires` "
        "で足りなければ入れ方を示して止まる). データの分析の段階は無い (行動の結果は環境とのやり取りで集める).",
        "",
        environment,
        "2. **安全上の制約**: config の `guards` に, 問題の設定で答えた数の並び"
        "を書いた (行動の範囲: "
        f"{limits_text(policy['action_limits']) or '答えなし'}. 止める条件: "
        f"{limits_text(policy['stop']) or '答えなし'}). 要素の数は観測と行動の"
        "空間に合わせる (違えば学習の前に止まる). 外れたときの動きは "
        f"`{fallback}` ({names[fallback]}). {fallback_note(policy)}範囲と方策を"
        f"使ってよいかは {approver} が決める. 安全の違反は環境が info の "
        f"`{policy['safety_key']}` に 0 より大きい値を入れた歩で数える",
        "3. **学習・評価** (ML-Found): `python train.py`. 方策の"
        "頭 (観測から行動のスコアか平均) は ML-ModelControl の定義 "
        "`models/policy.yaml` (config の `model.spec`) から組み立てる. 1 回"
        "目の `python train.py` で, 定義が無ければ観測と行動の空間から既定の"
        "定義 (全結合と Tanh を 2 段と, 行動の数の全結合) を書く. 行動の範囲の"
        "ために設定することは, ふつうはない. 連続の行動の範囲が -1 から 1 でな"
        "ければ, 既定の定義の最後に, 行動を元の単位の範囲に広げる部品 "
        "`op.ToRange` が自動で入り, 学習の始めに, 広げる範囲を画面と `train."
        "log` に出す (下限か上限が無い要素は広げず, そのことを伝える). 範囲は"
        "環境の行動の空間から読み, 環境に無ければ config の `guards` から読む. "
        "後で範囲を変えるときは, "
        + ("環境" if policy["env_id"] else "`env.py`") +
        " の `action_space` と config の `guards` の両方を直し, `models/polic"
        "y.yaml` を消してから学習し直す. 片方だけを直すと, 学習の始めに, どち"
        "らの範囲で広げたかと直す所を伝える (学習は止まらない. 安全のために "
        "`guards` だけを狭くするなら, そのままでよい). 定義を直すなら, "
        "モデルの作成・選定の段階で開いて同じ場所に保存し, もう一度学習する "
        "(既にある定義は書き直さない. 消すと次の学習で既定の定義を書き直す)"
        ". 定義は入力 (観測) と出力 (行動) を 1 つずつにし, (1, 観測の要素の"
        "数) の観測から (1, 行動の数) の出力を出す (違えば学習の前に止まる)"
        ". 価値の関数は `model.py` "
        "の `PolicyNet` (目印 TODO). 学習の方法は config "
        "の `algorithm` (`auto` は番号で選ぶ行動なら REINFORCE の "
        "`ReinforceStep`, 連続の行動なら `ActorCriticStep`). 検証用の "
        f"`{monitor}` ({MONITOR_NAMES[monitor]}"
        ") が最も良いモデルを選ぶ. 結果は "
        "`outputs/<実験の名前>/<日付>/<時刻>/` に残る (`task.yaml`, 学習の"
        "記録). 学習に使った環境のファイルも `environment/` にコピーする"
        " (`environment_copy.py`). 後で環境を書き換えても, 前の方策と今の"
        "方策を同じ環境で比べられる. 環境が読んだファイルと同じフォルダに"
        "ある, 同じ拡張子のファイルもコピーする (始まりのたびに選んで読む"
        "地図など). 大きいファイル, プロジェクトの外のファイル, 鍵が入って"
        "いそうなファイルはコピーせず, 名前を知らせて "
        "`environment/environment.json` に残す",
        "4. **方策パッケージと安全上の制約を付けた評価** (ML-Inference): 学習"
        "の後に, 安全上の制約と一緒に実験の中の `policy/` に方策パッケージを書き出し, "
        "読み込み直して安全上の制約を当てたまま環境で動かした結果をガードレール指標の表 "
        "`evaluations/guarded_episodes.json` に書く. 方策パッケージには方策ヘッドの重み"
        "と定義のコピー (`policy/model.yaml`. `policy.json` の "
        "`metadata.model.spec`) が入り, ML-Inference の `load_policy(<policy/"
        ">)` (推論の段階の画面) がモデルを渡さずに定義から組み立てて読み, "
        "観測から安全上の制約を当てた行動を返す. 安全上の制約を数にしていない (`metadata` の "
        "`guards_set` が false) 方策パッケージは範囲の安全上の制約が入っていない. "
        "実機での実行はツールの外で, 環境での結果は実機での結果と別に確かめる",
        "", "`train.py`, `model.py`"
        + (", `env.py`" if not policy["env_id"] else "")
        + " の目印 (TODO) の所は書き足す. 問題を変えたら, 書き出し直す"
        "か手で直す.", "",
    ]
    text = "\n".join(lines)

    return text
