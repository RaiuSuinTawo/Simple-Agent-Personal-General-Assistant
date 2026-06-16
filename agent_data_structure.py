from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Any, Optional
import json
import time
from pydantic import BaseModel, Field
from typing import Literal
from memory import MemoryManager

# 数据结构:用类来描述"步骤、错误、预算、黑板"这些 Agent Loop 中使用的概念

class AgentState(Enum):
    """Agent状态标记枚举，用以决定当前Loop Agent调度哪个分支"""
    PLAN = auto()
    REPLAN = auto()
    EXEC = auto()
    REFLECT = auto()
    FINALIZE = auto()
    DONE = auto()

# prompt形式格式化工具调用（当需要instructor实现自动重试格式化回复时，无法兼容大模型API原生的tool_call流，需要将tool_call同样通过格式化方式固定下来）
class ToolCall(BaseModel):
    name:str = Field("需调用的工具名")
    arguments:dict[str, str] = Field("传入调用工具的参数，需符合工具参数Schema")

class BaseResponse(BaseModel):
    thought:str = Field("一步步的思考和推理")
    use_tool:bool = Field("是否需要调用工具")
    tool_call:ToolCall = Field("工具调用信息（当 use_tool 被设置为True时，该部分被使用）")

class StepResult(BaseModel):
    is_done: bool = Field(description="该步骤是否已经完成", default=False)
    result:  str  = Field(description="该步骤标记为完成时，填写该字段，输出该步骤完成的最终结果", default="")

class Step(BaseModel):
    """
    Planner产出的Plan中的一个步骤，后续传给Executor逐个处理
    """
    id: int                                                 =      Field(description="步骤编号(从 1 开始)")
    description: str                                        =      Field(description="这一个步骤要做什么(一句话描述)")                             
    success_criteria: str                                   =      Field(description="成功标准:这一步骤怎样算完成")  # 给后面的校验器判断用
    suggested_tools: list[str]                              =      Field(description="建议用到的工具名列表", default=[])   
    depends_on: list[int]                                   =      Field(description="依赖哪些前置步骤(存它们的 id)", default=[])
    status: Literal["PENDING", "WORKING", "DONE", "FAILED"] =      Field(description="当前步骤的状态：PENDING=待执行(还没开始,或被重置), WORKING=正在执行中但尚未完成, DONE=已完成且通过校验, FAILED=最终失败, 该步骤需回退，重规划",
                                                                         default="PENDING")
    result: StepResult                                      =      Field(description="该步骤的执行结果", default=StepResult())

class Plan(BaseModel):
    """
    Planner产出的计划
    """
    steps:list[Step] = Field(description="根据用户提出的问题，进行规划/重规划的结果", default=[])

    def format_message(self):
        plan_message = ""
        for step in self.steps:
            plan_message += f"step {step.id}:\n\t-description: {step.description}\n\t-suggested_tools: {step.suggested_tools}\n\t-success_criteria: {step.success_criteria}\n\t-status：{step.status}\n\t-result：{step.result.model_dump_json()}\n\n"
        return plan_message

class StepError(BaseModel):
    """
    该步骤无法继续时，模型调用report_error工具返回的结果组装而成
    """
    # 决定怎么补救
    id: int                                                  = Field(description="出错步骤的id")
    category: Literal["transient", "logic", "unrecoverable"] = Field(description="标记该步骤错误属于哪一类，transient=瞬时错误(网络抖动/超时/被限流), logic=逻辑错误(方法/参数选错了), unrecoverable=不可恢复(缺工具/没权限/信息不足)")   
    reason: str                                              = Field(description="用文字描述的失败原因")
    suggestion: str                                          = Field(description="给\"重新规划\"的建议(可不填,默认空字符串)", default="")

    def format_message(self):
        return f"-失败步骤：{self.id}\n-错误类别：{self.category}\n-错误原因：{self.reason}\n-改进建议：{self.suggestion}"

@dataclass
class Budget:
    """预算护栏：将状态机的回环(Executor->Planner(report_error), Reflector->Planner(Reflect)...)，记录、规范所有最大迭代次数、成本上限等"""
    replans_used: int = 0           # 已经用掉的重规划次数(运行中会累加)
    max_replans: int = 3            # 整个过程最多允许"重新规划"几次
    
    reflects_used: int = 0          # 已经用掉的反思轮数(运行中会累加)
    max_reflect_rounds: int = 3     # 最多"反思"几轮

    # 单步内，只读
    max_react_times: int = 12       # 单个步骤内部最多来回"思考-用工具"几轮
    max_step_retries: int = 2       # 单个步骤遇到瞬时错误最多原地重试几次

    deadline_ts: float = field(default_factory=lambda: time.time() + 300) # Agent执行一次指令响应时间容忍上限，超限需停止尝试

    max_plan_rounds: int = 3        # Planner单次Plan中工具调用的最大轮数

    def time_left(self):
        """还在Agent容忍时限内吗?返回 True(还有时间)或 False(超时了)。"""
        return time.time() < self.deadline_ts

@dataclass
class Blackboard:
    """
    "黑板":整个流程共享的一块数据板,所有阶段都往上面读写,从而把信息在步骤之间传递。
    事实上也是单次交互中，Agent生命周期内的短期记忆。
    """

    question: str                                                   # 用户最初的问题
    plan:   Plan            = None                                  # 当前的计划(一串 Step)
    original_plan: Plan     = None                                  # 最初的计划
    step_error: StepError   = None                                  # 记录Exec出错时的错误信息（当前错误结束后会被覆盖）
    budget: Budget          = field(default_factory=Budget)         # 预算(默认新建一个)
    final_answer: Optional[str] = None                              # 最终答案(最后才填上,先是 None)
    degraded: bool = False                                          # 是否"降级收尾"(预算用光时为 True,表示结果可能不完美)
    execution_trace: list[str] = field(default_factory=list)        # 全部Steps的执行情况描述，包括错误重试和重规划
    user: str = "default_user"                                      # 当前Agent的用户        
    memory_manager: MemoryManager = None                            # 共享记忆模块

    def completed_steps(self) -> list[Step]:
        """返回 已完成 的计划步骤"""
        return [step for step in self.plan.steps if step.status == "DONE"]
    
    def clear_steps_not_completed(self):
        """清理掉当前计划中未完成的部分（REPLAN）"""
        self.plan.steps = self.plan.steps[:len(self.completed_steps())]

    def append_steps(self, steps:list[Step]):
        self.plan.steps.append(steps)
    
    def history_for_step(self, step:Step) -> str:
        """返回 对于某个步骤所需要了解的历史计划步骤信息，只取其依赖的步骤（depends_on）"""
        relevant = [
            # 如果step.depends_on未定义，则将所有steps算作相关，塞进去
            s for s in self.completed_steps() if not step.depends_on or s.id in step.depends_on
        ]
        return json.dumps([{"id": s.id, "description": s.description, "result": s.result} for s in relevant],
                          ensure_ascii=True)
    
    def step_results(self) -> str:
        """把所有已完成步骤的结果转成 JSON 文本,供"反思"和"合成最终答案"使用。"""
        return json.dumps([{"id": s.id, "description": s.description, "result": s.result} for s in self.completed_steps()],
                          ensure_ascii=True)
    
