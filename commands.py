"""
命令注册表与处理函数。

每个命令都是一个 `cmd_xxx(args: list[str]) -> None` 函数，
通过 COMMANDS 字典映射命令名到处理函数。要新增命令，
只需写一个新的 cmd_xxx 函数并在 COMMANDS 中登记。
"""
from __future__ import annotations

from rich import print as rprint
from rich.table import Table
from rich import box
from rich.console import Console

from agent_settings import AgentSettings


def cmd_list_model(args: list[str]) -> None:
    """显示当前可用的基座模型 | model"""
    SettingsInstance = AgentSettings()
    model_ids = "\n".join(SettingsInstance.ListModel())
    rprint(f"[green]{model_ids}[/green]")

def cmd_select_model(args: list[str]) -> None:
    """选择一个可用的基座模型进行工作 | select {model_id}"""
    if len(args) < 1:
        rprint("[red]发生错误：没有输入可选的大模型id[/red]")
        return
    SettingsInstance = AgentSettings()
    if SettingsInstance.SelectModel(args[0]):
        rprint(f"成功设置了模型 [bold]{args[0]}[/bold]")
    else:
        rprint(f"设置模型 [bold]{args[0]}[/bold]失败")

def cmd_show_cur_model(args: list[str]) -> None:
    """展示当前选中的基座模型 | show {model_id}"""
    SettingsInstance = AgentSettings()
    rprint(f"[green]{SettingsInstance.UseModel}[/green]")

def cmd_set_api_key(args: list[str]) -> None:
    """对指定的模型设置API-KEY | set-api-key [model_id api_key ...]"""
    SettingsInstance = AgentSettings()
    index_model = 0
    handled_model_ids = []
    while (index_model+1) < len(args):
        model_id = args[index_model]
        api_key = args[index_model+1]
        SettingsInstance.SetModelSettings(model_id, "api_key", api_key)
        handled_model_ids.append(model_id)
        index_model += 2
    
    rprint(f"成功设置了模型 [bold]{', '.join(handled_model_ids)}[/bold] 的API-KEY")

def cmd_chat(args: list[str]) -> None:
    """与基座大模型进行基本沟通 | chat {your prompts}"""
    SettingsInstance = AgentSettings()
    if SettingsInstance.UseModel is None or SettingsInstance.UseModel not in SettingsInstance.AvailableModel:
        rprint(f"[red]基座模型错误！使用 show 命令查看当前基座模型是否有问题[/red]")
        return
    
    Client = SettingsInstance.GetorAddModelClient(SettingsInstance.UseModel)
    if Client is None:
        rprint(f"[red]基座模型获取失败！使用 show 命令查看当前基座模型是否有问题[/red]")
        return
    
    Client.chat(message= args[0] if len(args) > 0 else "")

def cmd_agent(args: list[str]) -> None:
    """[beta] 调用自建的Agent完成用户输入的任务。当前功能测试中，基座模型默认为deepseek-v4-pro，无法更替。 | agent {your prompts}"""
    SettingsInstance = AgentSettings()
    Agent = SettingsInstance.GetAgent()
    Agent.run(query=args[0] if len(args) > 0 else "")

    rprint(f"[green]=========================================================================================[/green]")
    rprint(f"[green] 最终结果：\n{Agent.blackboard.final_answer} [/green]")
    rprint(f"[green]=========================================================================================[/green]")

        
def cmd_clear(args: list[str]) -> None:
    """清空上下文 | clear"""
    print("\033c", end="")

def cmd_help(args: list[str]) -> None:
    """显示所有可用命令 | help"""
    if args:
        name = args[0]
        handler = COMMANDS.get(name)
        if handler is None:
            rprint(f"[red]未知命令: {name}[/red]")
            return
        rprint(f"[bold]{name}[/bold]: {handler.__doc__ or '(无说明)'}")
        return

    # rprint("[bold]可用命令:[/bold]")
    seen: set = set()

    console = Console()
    table = Table(show_header=True, show_footer=False, show_lines=True, box=box.SQUARE, padding=(0, 2))
    first_col, second_col, third_col = "命令", "简介", "用法"
    table.add_column(f"[red]{first_col}[/red]", style="cyan", width=16)
    table.add_column(f"[red]{second_col}[/red]", style="bold", width=40)
    table.add_column(f"[red]{third_col}[/red]", style="yellow", width=20)

    for name, handler in COMMANDS.items():
        if handler in seen:
            continue  # 跳过别名（如 quit 是 exit 的别名）
        seen.add(handler)
        doc = (handler.__doc__ or "").splitlines()[0].split(" | ")
        table.add_row(name, doc[0], doc[1])
        # rprint(f"  [cyan]{name:<16}[/cyan] [bold]{doc[0]:<30}[/bold] {doc[1]:<50}")
    console.print(table)


def cmd_exit(args: list[str]) -> None:
    """退出 Session | exit 或 quit"""
    rprint("[yellow]再见！[/yellow]")
    raise SystemExit(0)


# 命令注册表：命令名 -> 处理函数
# quit 是 exit 的别名，指向同一个函数对象
COMMANDS: dict[str, callable] = {
    "model": cmd_list_model,
    "set-api-key": cmd_set_api_key,
    "select": cmd_select_model,
    "show": cmd_show_cur_model,
    "chat": cmd_chat,
    "agent": cmd_agent,

    "clear": cmd_clear,
    "help":  cmd_help,
    "exit":  cmd_exit,
    "quit":  cmd_exit,
}
