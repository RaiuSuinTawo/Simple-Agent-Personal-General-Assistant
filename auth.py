"""
登录关卡模块。

进入命令行 REPL 之前，要求用户输入账号-密码：
  * 已存在的账号  -> 校验密码（加盐 PBKDF2），错误可重试若干次
  * 不存在的账号  -> 提示设定密码并注册为新账号
  * 直接回车跳过  -> 以 default_user 身份登录（匿名/共享身份）

账号凭据持久化在与本模块同目录的 .settings.users.json 中，
格式为列表：[{"user": ..., "salt": ..., "hash": ...}, ...]。
该文件被 .gitignore（.settings*）忽略，不会进入版本库。

密码仅以加盐哈希形式落盘，明文不会被存储。
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets

from prompt_toolkit import prompt
from rich import print as rprint

# 跳过登录时使用的默认身份，与记忆系统 / Agent 的默认 user 保持一致
DEFAULT_USER = "default_user"

# 账号凭据文件，与 .settings.model.json 同目录、同命名约定（被 .gitignore 忽略）
_USERS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), ".settings.users.json"
)

# PBKDF2 迭代次数；越大越安全也越慢，演示场景下取一个较稳妥的值
_PBKDF2_ITERATIONS = 200_000
# 单个账号连续输错密码的最大次数，超过则退回账号输入
_MAX_PASSWORD_ATTEMPTS = 3


# ----------------------------------------------------------------------
# 凭据存取与哈希
# ----------------------------------------------------------------------
def _hash_password(password: str, salt: str) -> str:
    """用账号自带的盐对密码做 PBKDF2-HMAC-SHA256，返回十六进制摘要。"""
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt), _PBKDF2_ITERATIONS
    ).hex()


def _load_users() -> dict[str, dict]:
    """读取账号文件，返回 {account: record} 字典；文件不存在或损坏时返回空表。"""
    if not os.path.exists(_USERS_PATH):
        return {}
    try:
        with open(_USERS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {rec["user"]: rec for rec in data}
    except (json.JSONDecodeError, KeyError, TypeError):
        # 文件被手工改坏时不至于让整个登录流程崩溃
        rprint("[yellow]账号文件无法解析，将视为空账号库。[/yellow]")
        return {}


def _save_users(users: dict[str, dict]) -> None:
    """把账号表写回文件（列表形式）。"""
    with open(_USERS_PATH, "w", encoding="utf-8") as f:
        json.dump(list(users.values()), f, ensure_ascii=False, indent=2)


def _verify(record: dict, password: str) -> bool:
    """常量时间比较密码哈希，避免计时侧信道。"""
    return hmac.compare_digest(record["hash"], _hash_password(password, record["salt"]))


def _register(users: dict[str, dict], account: str, password: str) -> None:
    """为新账号生成随机盐并落盘。"""
    salt = secrets.token_hex(16)
    users[account] = {
        "user": account,
        "salt": salt,
        "hash": _hash_password(password, salt),
    }
    _save_users(users)


# ----------------------------------------------------------------------
# 交互式登录关卡
# ----------------------------------------------------------------------
def _ask(text: str, *, password: bool = False) -> str | None:
    """读取一行输入；Ctrl+C / Ctrl+D 时返回 None 交由调用方决定如何处理。"""
    try:
        return prompt(text, is_password=password)
    except (EOFError, KeyboardInterrupt):
        return None


def login_gate() -> str:
    """
    运行登录关卡，返回最终登录的账号名。

    - 账号留空（直接回车）或在账号处按 Ctrl+C/Ctrl+D -> 返回 DEFAULT_USER
    - 已存在账号 -> 校验密码，最多重试 _MAX_PASSWORD_ATTEMPTS 次
    - 新账号 -> 设定并确认密码后注册
    """
    rprint(
        "[bold cyan]==== 登录 ====[/bold cyan]\n"
        f"输入账号登录或注册；[bold]直接回车[/bold]以 [bold]{DEFAULT_USER}[/bold] 身份进入。"
    )

    while True:
        account = _ask(f"账号（回车跳过 -> {DEFAULT_USER}）: ")
        # Ctrl+C/Ctrl+D 或空输入：按“跳过”处理
        if account is None or not account.strip():
            rprint(f"[yellow]未登录，以 {DEFAULT_USER} 身份进入。[/yellow]")
            return DEFAULT_USER

        account = account.strip()

        # default_user 作为匿名/共享身份，显式输入也无需密码
        if account == DEFAULT_USER:
            return DEFAULT_USER

        users = _load_users()

        if account in users:
            # 已有账号：校验密码，允许有限次重试
            for attempt in range(1, _MAX_PASSWORD_ATTEMPTS + 1):
                password = _ask("密码: ", password=True)
                if password is None:
                    rprint("[yellow]已取消，请重新输入账号。[/yellow]")
                    break
                if _verify(users[account], password):
                    rprint(f"[green]欢迎回来，{account}！[/green]")
                    return account
                remaining = _MAX_PASSWORD_ATTEMPTS - attempt
                if remaining > 0:
                    rprint(f"[red]密码错误，还可尝试 {remaining} 次。[/red]")
                else:
                    rprint("[red]密码错误次数过多，请重新输入账号。[/red]")
            # 重试用尽或取消：回到账号输入
            continue

        # 新账号：注册
        rprint(f"[cyan]账号 [bold]{account}[/bold] 不存在，将注册为新账号。[/cyan]")
        pw1 = _ask("设置密码: ", password=True)
        if pw1 is None:
            rprint("[yellow]已取消注册。[/yellow]")
            continue
        if not pw1:
            rprint("[red]密码不能为空。[/red]")
            continue
        pw2 = _ask("确认密码: ", password=True)
        if pw2 is None:
            rprint("[yellow]已取消注册。[/yellow]")
            continue
        if pw1 != pw2:
            rprint("[red]两次输入的密码不一致，请重试。[/red]")
            continue

        _register(users, account, pw1)
        rprint(f"[green]注册成功，已登录为 {account}！[/green]")
        return account
