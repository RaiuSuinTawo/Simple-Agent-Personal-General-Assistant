"""
启动后进入一个无限循环，反复读取用户输入、解析命令、调用对应的
处理函数并打印结果。支持：
  * 命令历史（上下方向键 / 持久化到 .repl_demo_history 文件）
  * 命令名 Tab 自动补全
  * 彩色提示符与彩色输出
  * Ctrl+C / Ctrl+D / exit / quit 优雅退出
"""
from __future__ import annotations

import shlex

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.history import FileHistory
from prompt_toolkit.styles import Style
from rich import print as rprint

from commands import COMMANDS
from auth import login_gate
from agent_settings import AgentSettings


def build_session() -> PromptSession:
    """构造一个带历史、补全、样式的 PromptSession。"""
    completer = WordCompleter(
        list(COMMANDS.keys()),
        ignore_case=True,
    )
    style = Style.from_dict({
        # class:prompt -> 提示符的样式（青色加粗）
        "prompt": "ansicyan bold",
    })
    return PromptSession(
        history=FileHistory(".repl_demo_history"),
        completer=completer,
        style=style,
    )


def dispatch(line: str) -> bool:
    """
    解析并执行一行输入。
    返回 True 表示需要退出主循环，False 表示继续。
    """
    try:
        parts = shlex.split(line)
    except ValueError as e:
        # 例如引号不闭合
        rprint(f"[red]输入解析失败: {e}[/red]")
        return False

    if not parts:
        return False

    name, args = parts[0], parts[1:]
    handler = COMMANDS.get(name)
    if handler is None:
        rprint(f"[red]未知命令: {name}[/red]（输入 [bold]help[/bold] 查看可用命令）")
        return False

    try:
        handler(args)
    except SystemExit:
        # exit / quit 通过抛 SystemExit 通知主循环退出
        return True
    except Exception as e:
        rprint(f"[red]执行出错: {e}[/red]")
    return False


def main() -> None:
    # 清空终端命令行信息
    print("\033c", end="")

    # 进入 REPL 前先过登录关卡，并把登录身份绑定到全局设置
    user = login_gate()
    AgentSettings().SetCurrentUser(user)

    session = build_session()
    rprint(
        f"[bold green]Demo Agent![/bold green]  当前用户：[bold]{user}[/bold]\n "
        "输入 [bold]help[/bold] 查看命令，[bold]exit[/bold] 退出。"
    )

    while True:
        try:
            # 用 FormattedText 让提示符应用 class:prompt 样式
            line = session.prompt([("class:prompt", f"{user} >>> ")]).strip()
        except KeyboardInterrupt:
            # Ctrl+C 只取消当前行，不退出
            continue
        except EOFError:
            # Ctrl+D 退出
            rprint("\n[yellow]再见！[/yellow]")
            break

        if not line:
            continue

        if dispatch(line):
            break


if __name__ == "__main__":
    main()
