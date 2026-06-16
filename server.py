# ── 标准库 ──
# asyncio   : 异步事件循环，FastAPI 的 async 端点跑在它上面
# sys       : 用来临时替换 sys.stdout（把 Agent 的 print 截流到队列）
# io        : 提供 TextIOBase，自定义一个“可写对象”冒充 stdout
# json      : 本文件目前实际未使用（保留的 import）
# queue     : 线程安全队列，作为「后台 Agent 线程」与「SSE 异步生成器」之间的桥
# threading : 把同步阻塞的 Agent.run() 丢到后台线程，避免堵死事件循环
# datetime  : 给每次请求的 Logger 起一个带时间戳的名字
import asyncio, sys, io, json, queue, threading, datetime

# FastAPI 应用主体
from fastapi import FastAPI
# StreamingResponse：分块持续向客户端推送内容（SSE 就靠它）
from fastapi.responses import StreamingResponse
# Pydantic BaseModel：声明并自动校验请求体 JSON 的结构
from pydantic import BaseModel

# 你项目里的 Agent（Plan-ReAct-Reflect-Finalize 整套）和日志器
from agent import Agent
from logger import Logger

# 创建 FastAPI 应用实例；uvicorn 启动时用的 server:app 就是这个 app
app = FastAPI()


# 请求体模型：POST /agent/chat 的 JSON 必须能映射成这个结构
class ChatIn(BaseModel):
    query:str                   # 必填，用户的问题
    user:str = "default_user"   # 选填，登录身份；不传则用 default_user（与记忆系统对齐）


# 把一段文本封装成符合 SSE 规范的一条消息（以空行结束）
# SSE 格式约定：可选的 "event: 事件名"，随后一行或多行 "data: 内容"，最后一个空行表示该条消息结束
def sse(data:str, event:str | None = None) -> str:
    # 若指定了事件名，先写 "event: xxx\n"；否则前缀为空
    out = f"event: {event}\n" if event else ""
    # data 可能含换行；SSE 要求每一行都单独加 "data:" 前缀
    # 注意：空字符串 "".splitlines() == []，这里用 or [""] 兜底，保证至少发一行 "data:"
    for line in (data.splitlines() or [""]):
        out += f"data: {line}\n"
    # 末尾再补一个 "\n"，与上面每行自带的 "\n" 合成一个空行 → 标志这条 SSE 消息结束
    return out + "\n"


# 注册路由：POST /agent/chat；async 让它运行在事件循环里，便于流式持续 yield
@app.post("/agent/chat")
async def agent_chat(body: ChatIn):
    # 线程安全队列：后台线程往里 put，前台异步生成器从里 get
    # 元素统一是 (kind, payload) 二元组，kind ∈ {"token","final","error","done"}
    q : "queue.Queue" = queue.Queue()

    # 自定义一个“假的 stdout”：任何 print 写入都被转成 ("token", 文本) 塞进队列
    # 继承 io.TextIOBase 是为了拿到一个合法的文本流对象（具备 write 等接口）
    class QueueWriter(io.TextIOBase):
        def write(self, s):
            if s:                       # 过滤掉空写入（print 常会单独 write 一个 ""）
                q.put(("token", s))     # 把这段输出作为一个 token 事件入队
            return len(s)               # write() 约定返回“写入的字符数”

    # 在后台线程里真正跑 Agent。为什么要开线程？
    # 因为 Agent.run() 是同步阻塞的长任务，直接在 async 端点里跑会把事件循环堵死，
    # 那样 SSE 一个字都发不出去。放到线程里 → 主协程能边跑边从队列取数据往外推。
    def run_agent():
        old = sys.stdout                # 先存下真正的 stdout，结束后要还原
        sys.stdout = QueueWriter()      # ⚠️ 进程级全局替换：此后所有 print 都进队列
                                        #    （也正因如此，多并发会互相串流，必须 --workers 1）
        try:
            # 用请求里的 user 构造 Agent；Logger 名带时间戳便于区分每次请求
            agent = Agent(user = body.user, logger=Logger(f"API_{datetime.datetime.now()}"))
            # 阻塞执行整套流程；期间内部各阶段的 print 会不断进入队列
            agent.run(query=body.query)
            # 跑完后，把最终答案作为 ("final", ...) 入队
            q.put(("final", agent.blackboard.final_answer or ""))
        except Exception as e:
            # 出错也通过队列告知前台（("error", 错误信息)）
            q.put(("error", str(e)))
        finally:
            sys.stdout = old            # 还原 stdout，避免污染后续/其他请求
            q.put(("done", ""))         # 无论成败，最后发一个 done 作为结束信号

    # 启动后台线程；daemon=True 表示主进程退出时它不阻止退出
    threading.Thread(target=run_agent, daemon=True).start()

    # 真正产出 SSE 流的异步生成器：从队列取数据，逐条 yield 给客户端
    async def event_gen():
        loop = asyncio.get_running_loop()
        while True:
            try:
                # queue.get 是阻塞调用，不能直接在协程里调用（会堵事件循环），
                # 所以用 run_in_executor 丢到线程池里等；超时 15s 触发心跳
                kind, payload = await loop.run_in_executor(None, lambda : q.get(timeout=15))
            except queue.Empty:
                # 15s 内队列没东西（例如 ReAct 执行阶段不打印）→ 发个 SSE 注释行保活
                yield ": keep-alive\n\n"
                continue
            
            if kind == "done":
                # 收到结束信号 → 给客户端发一条 event: done / data: [DONE]
                yield sse("[DONE]", event="done")
                break

            # 把当前取到的 (kind,payload) 作为一条 SSE 消息发出（token/final/error 都走这条）
            yield sse(payload, event=kind)

    # 用 text/event-stream 媒体类型返回，浏览器/curl 才会按 SSE 处理
    # ⚠️BUG③：这里传的是函数对象 event_gen 本身，应当调用它 event_gen()，
    #          StreamingResponse 需要的是（异步）可迭代对象，而不是函数。
    return StreamingResponse(event_gen(), media_type="text/event-stream")
