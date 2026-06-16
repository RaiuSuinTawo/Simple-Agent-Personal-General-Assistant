import os, time, random, threading, functools
from collections import deque
from rich import print as rprint
from openai import (OpenAI, APIConnectionError, APITimeoutError,
                    RateLimitError, InternalServerError)
from dotenv import load_dotenv
import logger
from pydantic import BaseModel, Field
import instructor
from typing import Literal
import tools
from typing_extensions import Annotated

load_dotenv()

LLM_LOG_DOMAIN = "LLM_LOG_CLIENT"

RETRIABLE = (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError)

# 超时（APITimeoutError）重试
def retry(max_attemps=3, base_delay=1.0, logger:logger.Logger=None):
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            for attemp in range(1, max_attemps+1):
                try:
                    return fn(*args, **kwargs)
                except RETRIABLE as e:
                    if attemp >= max_attemps:
                        raise
                    delay = base_delay * (2 ** (attemp-1)) + random.uniform(0, 0.5) # 自定义的退避+抖动
                    if logger is not None:
                        logger.add(f"第{attemp}次失败, {delay}秒后重试。错误：")
                        logger.add(f"{e}\n")
                    time.sleep(delay)
        return wrapper
    return deco

# 限流
class RateLimiter:
    def __init__(self, max_calls:int, period:float = 60.0, logger:logger.Logger = None):
        self.max_calls, self.period = max_calls, period
        self.calls = deque()
        self.lock = threading.Lock()
        self.logger = logger

    def acquire(self):
        with self.lock:
            now = time.time()
            # 只留下最近period的时间戳记录
            while self.calls and len(self.calls) > 0 and now - self.calls[0] > self.period:
                self.calls.popleft()
            
            if len(self.calls) >= self.max_calls:
                sleep_for = self.period - (now - self.calls[0])
                # print(f"大模型调用 触发限流... 等待 {sleep_for} 秒...\n")
                if self.logger:
                    self.logger.add(f"大模型API调用触发限流... 等待 {sleep_for} 秒...\n")
                time.sleep(sleep_for)

            self.calls.append(now)

# 成本统计
class CostTracker:
    def __init__(self, logger:logger.Logger = None):
        self.total_in = self.total_out = self.cache_hit = 0
        self.logger = logger

    def add(self, model, usage): # 暂未实现分模型记录及计费；返回 输入token/输出token/缓存命中token 的数组
        if usage is None:
            return
        
        self.total_in  += usage.prompt_tokens or 0
        self.total_out += usage.completion_tokens or 0
        self.cache_hit += usage.prompt_cache_hit_tokens or 0

        # print(f"输入token：{self.total_in}（缓存命中{self.cache_hit}），输出token：{self.total_out}，\n")
        if self.logger:
            self.logger.add(f"输入token：{self.total_in}（缓存命中{self.cache_hit}），输出token：{self.total_out}，\n")

#需加 重试 - 超时 - 速率 - 成本统计
class LLMClient:
    def __init__(self, 
                 model_id:str = None, 
                 base_url:str = None, 
                 api_key:str = None, 
                 timeout:float = None, 
                 system_prompt:str = None,
                 response_model:BaseModel = None,
                 rpm=12, 
                 max_retries=3,
                 tools=None):
        
        self.model = model_id or os.getenv("LLM_DEFAULT_MODEL")
        self.base_url = base_url or os.getenv("LLM_DEFAULT_BASE_URL")
        self.api_key = api_key or os.getenv("LLM_DEFAULT_API_KEY")
        self.timeout = timeout or float(os.getenv("LLM_DEFAULT_TIMEOUT"))
        self.system_prompt = system_prompt
        self.messages = [
            {"role": "system", "content": system_prompt or "You are a general intelligent assistant with the ability to use tools to solve problems raised by users."},
        ]

        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout)
        self.response_model = response_model

        self.logger = logger.Logger(LLM_LOG_DOMAIN)
        self.rpm = rpm
        self.rate_limiter = RateLimiter(max_calls=rpm, logger=self.logger)

        self.max_retries = max_retries

        self.default_tools = tools
    
    def clear_messages(self):
        self.messages = [
            {"role": "system", "content": self.system_prompt or "You are a general intelligent assistant with the ability to use tools to solve problems raised by users."},
        ]

    def change_system_prompt(self, system_prompt:str):
        self.system_prompt = system_prompt
        self.messages[0]["content"] = system_prompt

    def chat(self, 
             message:str | dict[str, str], 
             temperature:float = None, 
             top_p:float = None, 
             top_k:int = None,
             tools = None,
             response_model:BaseModel = None,
             response_format: dict[str, str] = None) -> str: 
        # 返回:
        # 1. 流式: 全部内容(str)
        # 2. response_model不为空: response_model
        # 3. response_format不为空，返回ChatCompletionMessage
        
        """调用大语言模型进行思考，并返回其响应。"""
        if isinstance(message, str):
            self.messages.append({"role": "user", "content": message})
        elif isinstance(message, dict):
            self.messages.append(message)
        elif isinstance(message, list):
            self.messages.extend(message)
        else:
            raise ValueError("LLMClient运行传入的prompt，必须为一个字符串，或者是自定角色的message字典。")

        self.cost = CostTracker(logger=self.logger)

        temperature = temperature or 0.5
        top_p = top_p or 0.7
        top_k = top_k or 5

        response_model = response_model or self.response_model
        # 自定义格式化回复时，将无法获取原生的ChatCompletion.toolcalls，也无法messages传入role=tool的消息，实际整条链路都只能靠prompt驱动
        tools = (tools or self.default_tools) if not response_format else None

        @retry(max_attemps=self.max_retries, logger=self.logger)
        def _do_request():
            self.logger.add(f"🧠 开始调用 {self.model} 模型...\n")
            self.rate_limiter.acquire()

            client = self.client
            
            if response_model:
                client = instructor.from_openai(self.client, mode=instructor.Mode.JSON)
            
            # 未规定response_format，直接调用原生接口，返回的Response的OPENAI的ChatCompletion对象
            if isinstance(client, OpenAI):
                # 纯chat就使用流式，但通过API传输tool_call时，不可以采用流式
                stream = tools is None # 实测，response_format形式约束可以兼容流式
                response = client.chat.completions.create(
                    model=self.model,
                    messages=self.messages,
                    stream=stream,
                    temperature=temperature,
                    top_p=top_p,
                    extra_body={"thinking": {"type": "enabled"}},
                    stream_options= {"include_usage": True} if stream else None,   # 流式拿 usage
                    tools = tools,
                    response_format=response_format
                )

                usage = None
                if stream:
                    print("="*20 + f" 大模型{self.model}流式输出 " + "="*20)
                    collected_content = []
                    for chunk in response:
                        if chunk.usage: # 末尾 chunk 带 usage
                            usage = chunk.usage
                        if chunk.choices and len(chunk.choices) > 0: # usage chunk 的choices为空
                            content = chunk.choices[0].delta.content or ""
                            self.logger.add(f"{content}")
                            print(f"{content}", end="")
                            collected_content.append(content)
                    final_content = "".join(collected_content)
                    print()
                    print("="*20 + f" 大模型{self.model}输出结束 " + "="*20)
                else:
                    usage = response.usage
                    final_content = f"{response.choices[0].message}"

                self.cost.add(self.model, usage)
                self.logger.add(f"\n{final_content}\n")
                
                return response if not stream else final_content

            # 规定response_format，采用instructor+Retry保证格式，返回的是传入的BaseModel实例
            elif isinstance(client, instructor.Instructor):
                response = client.chat.completions.create(
                            model=self.model,
                            response_model=response_model,
                            messages=self.messages,
                            max_retries=self.max_retries,
                            temperature=temperature,
                            top_p=top_p,
                            tools = tools,
                        )
                
                return response
            
        try:
            return _do_request()
        except Exception as e:
            if self.logger:
                self.logger.add(f"❌ 大模型{self.model}：重试{self.max_retries}次后仍失败: {e}")
            
            return None
        finally:
            pass
        
if __name__ == "__main__":
    try:
        class Response(BaseModel):
            thought:str = Field(description="你的推理过程")
            use_tool:bool = Field(description="是否需要调用工具")
            plan:list[str] = Field(description="你准备解决问题的方法（分步骤）")
            user_style:str = Field(description="")

        import sys
        tool_executor = tools.ToolExecutor()
        client = LLMClient(tools=tool_executor.GetToolSchema_OPENAI())
        response = client.chat(sys.argv[1])
        print(response.choices[0].message)
        
        
    except BaseException as e:
        print(f"[ERROR] {e}")