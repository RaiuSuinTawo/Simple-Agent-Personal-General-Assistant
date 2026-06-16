import requests
import os
import sys
import tempfile
import subprocess
from tavily import TavilyClient
import re
from typing import Dict, Any
from serpapi import SerpApiClient
from dotenv import load_dotenv
import inspect
from pydantic import BaseModel, Field, create_model
from typing import Literal, Union
from openai import pydantic_function_tool
import inspect
import json
from agent_data_structure import StepError
from memory import MemoryManager, MemoryItem
import typing

load_dotenv()

class Finish(ValueError):
    def __init__(self, result, *args):
        super().__init__(*args)
        self.result = result

class StepErrorStop(ValueError):
    def __init__(self, step_error:StepError, *args):
        super().__init__(*args)
        self.step_error = step_error

# Deprecated
def _format_signature(func) -> str:
    """从函数签名生成参数说明，告诉 LLM 该传什么"""
    parts = []
    for name, p in inspect.signature(func).parameters.items():
        type_name = p.annotation.__name__ if p.annotation is not inspect._empty else "any"
        optional = "" if p.default is inspect._empty else f"=可选(默认{p.default!r})"
        parts.append(f'"{name}": <{type_name}>{optional}')
    return "{" + ", ".join(parts) + "}"

# 内置工具集，在装饰器中自动记录
Builtin_Tool_Set = []

def build_tool_schema(func) -> dict:
    sig = inspect.signature(func)
    fields = {
        n: (p.annotation if not p.annotation is inspect.Parameter.empty else typing.Any, 
            ... if p.default is inspect.Parameter.empty else p.default) for n, p in sig.parameters.items()
    }

    ArgsModel: BaseModel = create_model(f"{func.__name__}_Args", **fields)
    return {
        "type": "function",
        "function": {
            "name": func.__name__,
            "description": (func.__doc__ or "").strip(),
            "parameters": ArgsModel.model_json_schema()
        }
    }

# decorator: function -> tool schema, by Pydantic
def tool(func):
    """根据函数签名+类型注解自动生成 OpenAI tool schema,挂在 func.tool_schema 上。"""
    func.tool_schema = build_tool_schema(func)
    Builtin_Tool_Set.append(func)
    return func


def _web_search_serpapi(query:str):
    api_key = os.getenv("SERPAPI_API_KEY")
    if not api_key:
        return "[ERROR] SERPAPI_API_KEY 未在环境变量中配置，无法启动..."
    
    params = {
        "engine": "google",
        "q": query,
        "api_key": api_key,
        "gl": "cn", # 国家代码
        "hl": "zh-cn" # 语言代码
    }

    client = SerpApiClient(params)
    results = client.get_dict()

    # 降级解析：寻找最直接的答案
    if "answer_box_list" in results:
        return "\n".join(results["answer_box_list"])
    elif "answer_box" in results and "answer" in results["answer_box"]:
        return results["answer_box"]["answer"]
    elif "knowledge_graph" in results and "description" in results["knowledge_graph"]:
        return results["knowledge_graph"]["description"]
    elif "organic_results" in results and results["organic_results"]:
        # 无直接答案，返回前三个**有机结果**的摘要
        snippets = [
            f"[{i+1}] {res.get('title', '')}\n{res.get('snippet', '')}" for i, res in enumerate(results["organic_results"][:3])
        ]
        return "\n\n".join(snippets)
    else:
        return f"sorry, i can't get any infomation about [{query}] by SerpApi."
    
def _web_search_tavily(query:str):
    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        return "[ERROR] TAVILY_API_KEY 未在环境变量中配置，无法启动..."
    
    client = TavilyClient(api_key=api_key)
    response = client.search(query, search_depth="basic", include_answer=True)
    if response.get("answer"):
        return response["answer"]
    
    formatted_results = []
    for result in response.get("results", []):
        formatted_results.append(f"- {result['title']}: {result['content']}")

    if not formatted_results:
        return f"sorry, i can't get any infomation about [{query}] by Tavily."
    
    return "根据搜索，找到以下信息：\n" + "\n".join(formatted_results)

# 网络搜索
@tool
def web_search(query:str, engine:str="SerpApi") -> str:
    """
    一个网页搜索工具，通过搜索引擎抓取互联网上的最新信息。可以通过指定 engine 参数来使用不同的搜索引擎进行搜索
    当前可用的搜索引擎有: 
        SerpApi
        Tavily
    当你需要回答关于时事、事实以及在你的知识库中找不到的信息时，可选择使用此工具
    """

    print(f"🔍 开始执行网页搜索：{query}")
    try:
        if engine == "SerpApi":
            return _web_search_serpapi(query)
        elif engine == "Tavily":
            return _web_search_tavily(query)
        else:
            return f"[ERROR] 不支持的搜索引擎：{engine}（当前可用：SerpApi | Tavily）"
    except Exception as e:
        return f"搜索时发生错误：{e}"

# 网页抓取
@tool
def read_url(url:str) -> str:
    """
    一个网页抓取工具，可以读取指定 url 的网页内容，当你需要读取一个网页时，应使用此工具。
    """

    print(f"🌐 开始抓取网页：{url}")
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                          "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        # 让 requests 依据内容猜测编码，避免中文乱码
        response.encoding = response.apparent_encoding or response.encoding
        html = response.text

        # 去除 script / style 等不可见内容
        html = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html, flags=re.DOTALL | re.IGNORECASE)
        # 去除所有 HTML 标签
        text = re.sub(r"<[^>]+>", " ", html)
        # 折叠多余空白
        text = re.sub(r"\s+", " ", text).strip()

        if not text:
            return f"sorry, 网页 [{url}] 没有可提取的文本内容。"
        return text
    except Exception as e:
        return f"抓取网页时发生错误：{e}"

# 计算器
@tool
def calculator(operation:str, left_operand:float, right_operand:float) -> float:
    """
    一个计算器工具，能够对给定 operation 参数，对 left_operand 和 right_operand 两个操作数进行对应的算术操作，返回计算结果
    当前可用的算术操作 operation 有：
        add : 返回 left_operand + right_operand
        sub : 返回 left_operand - right_operand
        mul : 返回 left_operand * right_operand
        div : 返回 left_operand / right_operand
        pow : 返回 left_operand ** right_operand (left_operand 的 right_operand 次方)

    当你需要精确进行算术运算，应使用此工具，调用格式如示例：
        calculator("add", 1, 2) # 返回 1 + 2 = 3
    """

    print(f"➕ 开始算术运算：{left_operand} {operation} {right_operand}")

    if operation == "add":
        return left_operand + right_operand
    elif operation == "sub":
        return left_operand - right_operand
    elif operation == "mul":
        return left_operand * right_operand
    elif operation == "div":
        if right_operand == 0:
            return "[ERROR] 除数不能为 0"
        return left_operand / right_operand
    elif operation == "pow":
        return left_operand ** right_operand
    else:
        raise ValueError(f"传入 calculator 工具的运算符 operation[{operation}] 非法")

# 读取文件
@tool
def read_file(file_path:str):
    """
    一个文件操作工具，可以读取指定路径（file_path）的文件内容，当你需要读取一个文件时，应使用此工具。
    """

    print(f"📖 开始读取文件：{file_path}")
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return f"[ERROR] 文件 [{file_path}] 不存在。"
    except Exception as e:
        return f"读取文件时发生错误：{e}"

# 写入文件
@tool
def write_file(file_path:str, content:str):
    """
    一个文件操作工具，在指定位置（file_path），使用UTF-8格式写入给定内容（content）。当你需要 新建/覆盖 一个文件时，应使用此工具。
    """

    print(f"✍️ 开始写入文件：{file_path}")
    try:
        # 若目标目录不存在则自动创建
        dir_name = os.path.dirname(file_path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"成功将内容写入文件 [{file_path}]（共 {len(content)} 个字符）。"
    except Exception as e:
        return f"写入文件时发生错误：{e}"

# Shell 命令执行器
@tool
def shell_cmd(cmd:str):
    """
    一个 Windows cmd / powershell 命令行执行工具，可以执行给定的命令行内容（cmd）。当你需要执行一行Shell命令时，应使用本工具。
    """

    print(f"💻 开始执行Shell命令：{cmd}")

    # Windows cmd 默认输出 GBK(936)，统一以 bytes 接收后再尝试多种编码解码，避免中文乱码
    def _decode(data:bytes) -> str:
        if not data:
            return ""
        for enc in ("utf-8", "gbk", "mbcs"):
            try:
                return data.decode(enc)
            except (UnicodeDecodeError, LookupError):
                continue
        return data.decode("utf-8", errors="replace")

    try:
        result = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,  # 不传 text/encoding，拿原始 bytes
            timeout=30
        )
        output = _decode(result.stdout)
        stderr = _decode(result.stderr)
        if stderr:
            output += "\n[stderr]\n" + stderr
        output = output.strip()
        if not output:
            return f"命令执行完成（退出码 {result.returncode}），无输出。"
        return output
    except subprocess.TimeoutExpired:
        return f"[ERROR] 命令执行超时（>30s）：{cmd}"
    except Exception as e:
        return f"执行Shell命令时发生错误：{e}"

# 脚本解释器
@tool
def code_exec_python(python_code:str, timeout:int=10):
    """
    一个python脚本执行工具。可以执行给定的python脚本代码（python_code）。当你需要执行一段python脚本时，应使用本工具。
    """

    print(f"🐍 开始执行Python脚本：\n{python_code}")

    # 在独立子进程中执行：超时可强制终止，崩溃(sys.exit/段错误)也不会影响主进程；
    # -I 隔离模式忽略环境变量与用户 site-packages，cwd 限定到临时目录。
    # 注意：本方案仍可访问宿主文件系统/网络，如需防越权请改用 Docker 等容器沙箱。
    script_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as f:
            f.write(python_code)
            script_path = f.name

        result = subprocess.run(
            [sys.executable, "-I", script_path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            cwd=tempfile.gettempdir(),
        )
        output = result.stdout or ""
        if result.stderr:
            output += "\n[stderr]\n" + result.stderr
        output = output.strip()
        if not output:
            return f"脚本执行完成（退出码 {result.returncode}），无标准输出。"
        return output
    except subprocess.TimeoutExpired:
        return f"[ERROR] 脚本执行超时（>{timeout}s），已终止。"
    except Exception as e:
        return f"执行Python脚本时发生错误：{type(e).__name__}: {e}"
    finally:
        if script_path and os.path.exists(script_path):
            os.remove(script_path)

@tool
def finish(response:str):
    """
    一个最终工具，当你确认已经完成了用户交付的任务后，可以调用此工具，将 最终总结、结果 回应给用户。
    """

    print("="*20 + f"\n✅ 任务完成：\n{response}\n" + "="*20)

    raise Finish(result=f"{response}")

@tool 
def ask_user(question:str):
    """
    一个提问工具，用于让大模型向用户提问，以明确用户需求、获取尚不清晰的信息。
    """
    user_response = input("\n"+"=" * 20 + f"\n{question}\n请回答：")
    print("="*20)
    print(user_response)
    return user_response

@tool
def report_step_error(reason:str, category:str, suggestion:str):
    """
    报告错误的工具，当Agent对于某个工具调用或行动步骤的尝试始终无法完成时，应调用本工具完成报告。
    参数说明：
        reason: 执行失败、无法继续的原因
        category: 选自 enum ["transient" | "logic" | "unrecoverable"]，失败的类别
        suggestion: 后续调整、优化的建议
    """
    error = StepError(category=category, reason=reason, suggestion=suggestion)
    print(f"❎ 任务出错，错误汇报：{error.format_message()}")
    
    raise StepErrorStop(step_error=error)

class MemoryTool:
    def __init__(self, memory_manager: MemoryManager = None, user: str = "default_user"):
        self.memory_manager = memory_manager
        self.user = user

    def get_all_memory_tools(self):
        return [self.add_memory, self.search_memory, self.forget_memory]

    def add_memory(self, type:Literal["short_term", "long_term"], content:str, importance:float, kind:Literal["fact","preference","style","event","skill"] = "fact"):
        """
        记忆写入工具。当对话中出现值得记住的信息时（用户的个人信息、需求与偏好、关键事实、任务的重要结论、应长期保留的知识或习惯等），调用本工具将其存入记忆，以便后续乃至跨会话使用。

        参数说明：
            type: 记忆类别，二选一。
                "short_term": 短期记忆——只服务于当前任务/当前会话的工作记忆，
                                如对话上下文、中间处理结果、工具返回等临时信息（有容量与过期清理）。
                "long_term":  长期记忆——需要跨会话长期保留的信息，
                                如用户身份与偏好、一般性知识与概念、重要经历、技能与习惯等（持久化到文件）。
            content: 要记住的记忆内容本身，应是一句自洽、可独立理解的陈述。
            importance: 该条记忆的重要程度，取值范围 0.0~1.0，由你根据信息价值评估给出。数值越大越不易被遗忘；短期记忆被反复检索命中时其重要度会增长，达到阈值后会被自动固化（consolidate）为长期记忆。
            kind: 记忆的内容类型，用于后续按类型精确检索与注入，从以下枚举中选择最贴切的一项：
                  "fact":       客观事实类——关于世界或用户的、可被验证的稳定信息，
                                如"用户就职于某公司""项目使用 Python 3.14"。无法明确归类时的默认选择。
                  "preference": 偏好/需求类——用户主观的喜好、要求、价值取向，
                                如"用户偏好开源方案""不喜欢冗长的解释"。
                  "style":      风格/表达类——仅关于"如何与用户沟通、如何呈现回答"的偏好，
                                如"用户偏好简洁中文、要点式回答""称呼用户为某某"。
                                注意：只描述语言/语气/格式等表达方式，不包含具体事实内容。
                  "event":      经历/事件类——发生过的、带时间属性的具体事件，
                                如"用户上周完成了记忆模块""昨天讨论过部署方案"。
                  "skill":      技能/习惯类——用户掌握的能力或固定的行为习惯，
                                如"用户熟悉前端开发""习惯每天早晨同步进度"。
        """
        
        return self.memory_manager.add_memory(MemoryItem(user=self.user, category=type, content=content, importancy=importance, kind=kind))

    def search_memory(self, query:str, types:list[Literal["short_term", "long_term"]] = None, limit:int=5):
        """
        记忆检索工具。当你信息不足、或需要回忆与用户/任务相关的既有信息时，调用本工具按语义相似度从记忆中检索最相关的若干条内容。

        参数说明：
            query: 检索文本。用一句话或若干关键词描述你想回忆的主题，系统会基于 TF-IDF 语义相似度返回与之最相关的记忆。
            types: 限定检索的记忆类别列表，可选值 "short_term"（短期）/"long_term"（长期）。为空（None）时默认同时检索短期与长期两类记忆。
            limit: 每一类记忆返回的最大条数，默认 5，按相关度从高到低排序。
        """
        result = self.memory_manager.retrive_memory(query, types, {"user":self.user, "limit":limit})
        text_return_to_model = "相关记忆内容：\n"
        for _, memories in result.items():
            for memory in memories:
                text_return_to_model += f"-id[{memory.id}]. {memory.content}\n"
        return text_return_to_model

    def forget_memory(self, strategy:Literal["importance_based", "time_based", "capacity_based"], threshold:float):
        """
        记忆遗忘工具。当用户明确要求忘记某类信息，或需要按策略清理冗余/过时记忆时调用本工具，模拟人类大脑的选择性遗忘。遗忘会同时作用于短期与长期记忆。

        参数说明：
            strategy: 遗忘策略，三选一。
                "importance_based": 按重要度遗忘——重要度低于 threshold 的记忆将被遗忘。
                "time_based":       按时间遗忘——存在时长超过 threshold（单位：秒）的记忆将被遗忘。
                "capacity_based":   按容量遗忘——仅保留优先级最高的 threshold 条记忆，其余被遗忘。
            threshold: 与所选策略配套的阈值，含义随 strategy 变化：
                importance_based -> 重要度下限（如 0.1，低于此值的被遗忘）；
                time_based       -> 过期秒数（如 3600，存在超过该时长的被遗忘）；
                capacity_based   -> 保留条数（如 20，超出部分按优先级裁剪）。不传时各策略使用各自的内置默认阈值。
        """
        return self.memory_manager.forget_memory(strategy, {"user" : self.user, "threshold" : threshold})


# =============================================================================================================

class ToolExecutor:
    """
    一个工具执行器，统一管理、执行工具
    """

    def __init__(self, memory_manager:MemoryManager = None, user:str = "default_user"):
        self.tools: Dict[str, Dict[str, Any]] = {}
        self.tool_history: list[list[str]] = []
        
        for tool in Builtin_Tool_Set:
            self.RegisterTool(tool.__name__, tool)
        
        if memory_manager is not None:
            self.memory_tool = MemoryTool(memory_manager, user)
            for tool in self.memory_tool.get_all_memory_tools():
                tool_schema = build_tool_schema(tool)
                self.RegisterTool(tool.__name__, tool, tool_schema)
        else:
            self.memory_tool = None


    def RegisterTool(self, name:str , func:callable, tool_schema:dict = None):
        """
        向工具集中添加一个工具
        """
        if name in self.tools:
            print(f"[Warning] 注册工具 {name} 已存在工具集中，将被覆盖")

        self.tools[name] = {
            "description": func.__doc__,
            "func": func,
            "tool_schema": tool_schema or func.tool_schema
        }
    
    def ExecTool(self, name:str, **kwargs):
        """
        根据名字和传入的key-word参数，调用一个工具并将结果返回
        """
        tool = self.tools.get(name, {}).get('func')
        if tool:
            result = tool(**kwargs)
            self.tool_history.append([name, result])
            return result
        else:
            raise ValueError(f"找不到工具{name}")

    def GetToolHistory(self):
        """
        获取执行过的工具和返回结果
        """

        return "\n".join([f"调用[{item[0]}]\n\t返回结果{item[1]}" for item in self.tool_history])

    def GetAvailableTools(self) -> str:
        """
        获取所有可用工具的格式化字符串描述
        """
        return "\n\n".join([
            f"{name}: {info['description']}" for name, info in self.tools.items()
        ])
    
    def GetToolSchema_OPENAI(self, exclude:list[str] = None):
        """
        获取所有可用工具的json schema描述，直接传入OpenAI API
        """
        
        return [tool["tool_schema"] for name, tool in self.tools.items() if not exclude or name not in exclude]
    

        
# =============================================================================================================

# 工具初始化、示例、测试
if __name__ == "__main__":
    # Windows 控制台默认 GBK 编码，重设为 UTF-8 以正常打印 emoji / 中文
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

    # 1. init ToolExecutor
    toolExecutor = ToolExecutor(MemoryManager())

    print("\n### 测试 pydantic ###")
    
    # 2. print all available tools
    print("\n" + "-" * 10 + "可用工具" + "-" * 10)
    print(toolExecutor.GetToolSchema_OPENAI())

    # 3. 逐个工具的单元测试
    print("\n" + "=" * 20 + " 开始单元测试 " + "=" * 20)

    # ---------- calculator ----------
    print("\n### 测试 calculator ###")
    assert calculator("add", 1, 2) == 3
    assert calculator("sub", 5, 3) == 2
    assert calculator("mul", 4, 2) == 8
    assert calculator("div", 9, 3) == 3
    assert calculator("pow", 2, 10) == 1024
    # 除零应返回错误提示字符串（与其他工具行为一致），而非抛出异常
    assert "[ERROR]" in str(calculator("div", 1, 0))
    try:
        calculator("mod", 1, 2)  # 非法运算符
        assert False, "非法运算符未抛出异常"
    except ValueError as e:
        print(f"非法运算符正确抛出异常：{e}")
    print("✅ calculator 测试通过")

    # ---------- write_file / read_file ----------
    print("\n### 测试 write_file / read_file ###")
    tmp_path = os.path.join(tempfile.gettempdir(), "demo_agent_tool_test.txt")
    test_content = "你好，Agent！\nHello, Tools!\n"
    print(write_file(tmp_path, test_content))
    read_back = read_file(tmp_path)
    assert read_back == test_content, "读回内容与写入内容不一致"
    print(f"读回内容：\n{read_back}")
    # 读取不存在的文件应返回错误提示而非抛出异常
    print(read_file(os.path.join(tempfile.gettempdir(), "no_such_file_xyz_123.txt")))
    os.remove(tmp_path)
    print("✅ write_file / read_file 测试通过")

    # ---------- code_exec_python ----------
    print("\n### 测试 code_exec_python ###")
    out = code_exec_python("print('sum =', sum(range(1, 101)))")
    assert "5050" in out, "code_exec_python 输出不符合预期"
    print(f"正常脚本输出：{out}")
    # 异常脚本应被捕获并返回错误信息
    err_out = code_exec_python('1 / 0')
    assert "ZeroDivisionError" in err_out, "异常脚本未返回错误信息"
    print(f"异常脚本输出：{err_out}")
    # 死循环应被超时强制终止（沙箱：子进程 + 超时），不会挂死主进程
    timeout_out = code_exec_python("while True: pass", timeout=3)
    assert "超时" in timeout_out, "死循环未被超时终止"
    print(f"超时脚本输出：{timeout_out}")
    print("✅ code_exec_python 测试通过")

    # ---------- shell_cmd ----------
    print("\n### 测试 shell_cmd ###")
    out = shell_cmd("echo hello_from_shell")
    assert "hello_from_shell" in out, "shell_cmd 输出不符合预期"
    print(f"命令输出：{out}")
    print("✅ shell_cmd 测试通过")

    # ---------- read_url ----------（依赖网络，仅打印结果不做断言）
    print("\n### 测试 read_url ###")
    url_out = read_url("https://www.runoob.com/regexp/regexp-syntax.html")
    print(f"网页内容（前 200 字）：{url_out[:200]}")

    # ---------- web_search ----------（依赖 API Key / 网络，无 Key 时返回提示）
    print("\n### 测试 web_search ###")
    print(f"SerpApi：{web_search('OpenAI 是什么', engine='SerpApi')[:200]}")
    print(f"Tavily：{web_search('OpenAI 是什么', engine='Tavily')[:200]}")
    # 未知引擎应返回错误提示而非 None
    assert "[ERROR]" in web_search("x", engine="Bing")
    print("✅ web_search 未知引擎处理正确")

    # ---------- 通过 ToolExecutor 执行（集成测试）----------
    print("\n### 通过 ToolExecutor 调用 ###")
    print(f"ask_user('你是谁') = {toolExecutor.ExecTool("ask_user", **{"question":'你是谁'})}")

    print("\n" + "=" * 20 + " 单元测试结束 " + "=" * 20)