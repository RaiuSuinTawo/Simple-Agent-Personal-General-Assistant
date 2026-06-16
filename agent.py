import tools
from tools import ToolExecutor, tool
from llm_client import LLMClient
import memory
from agent_data_structure import Blackboard, AgentState, Plan, BaseResponse, Step, StepError
import prompts
import json
from pydantic import BaseModel, Field
from logger import Logger
from typing import Literal
from memory import MemoryManager, MemoryItem
import datetime
from dotenv import load_dotenv

load_dotenv()

def _get_agent_log_domain():
    return f"AGENT_RUN__{datetime.datetime.now()}"

# Planner规范了返回格式，因为Instructor的包装无法获取ChatCompletion.ToolCalls，只能在返回格式中强行定义ToolCall
class PlannerResponse(BaseModel):
    plan:Plan = Field(description="生成的计划")
    base:BaseResponse = Field(description="基本回复，包括推理思考和工具调用信息")

# 因为使用了Pydantic + Instructor retry的方式格式化大模型回复，无法获取原生ChatCompletion.tool_call
# 所以：工具定义（Schema）定义在Prompt中，然后自定义Model中的Tool_Call，不使用API中的 tools 参数
class Planner:
    def __init__(self, bb: Blackboard, logger:Logger = None, tool_executor:ToolExecutor = None, is_replan: bool = False, feedback: str = None): 
        # is_replan开关在 Exec 和 Reflect 回路都开启
        # feedback 参数只在 Reflect 回路填入
        self.refresh(bb, logger, tool_executor, is_replan, feedback)

    def run(self) -> Plan:
        if self.logger:
            if not self.blackboard.step_error:
                self.logger.add(f"Planner 运行... \n问题：{self.blackboard.question}\n")
            else:
                self.logger.add(f"Planner 重规划... \n错误步骤：{self.blackboard.step_error.format_message()}")

        plan_round_used = 0
        response: PlannerResponse = self.client.chat(message="现在开始制定执行计划：")
        while response.base.use_tool and plan_round_used < self.blackboard.budget.max_plan_rounds:
            plan_round_used += 1

            tool_name = response.base.tool_call.name
            tool_input = response.base.tool_call.arguments

            if self.logger:
                self.logger.add(f"Planner 调用工具{tool_name}... 输入={str(tool_input)}\n")

            try:
                tool_call_result = self.tool_executor.ExecTool(tool_name, **tool_input)

            except tools.Finish as e:
                tool_call_result = f"Planner 调用工具异常，异常原因：Planner 不应该调用 finish 工具。"

            except tools.StepErrorStop as e:
                tool_call_result = f"Planner 调用工具异常，异常原因：Planner 不应该调用 report_step_error 工具。"

            except BaseException as e:
                tool_call_result = f"Planner 调用工具异常，异常原因：{e}"

            if self.logger:
                self.logger.add(f"Planner 调用工具{tool_name}, 结果={tool_call_result}\n")

            # role为tool必须和API格式的tool交互，但此处我们使用了pydantic model来格式化回复，所以工具结果也用普通消息告知
            # message = {"role": "tool", "tool_call_id": tool_id, "content": tool_call_result}

            message = {"role": "user", "content": f"调用工具 {tool_name}, 运行结果为 {tool_call_result}"}
            response: PlannerResponse = self.client.chat(message=message)
        
        if plan_round_used >= self.blackboard.budget.max_plan_rounds:
            raise ValueError(f"Planner 工具调用轮数大于阈值{self.blackboard.budget.max_plan_rounds}，行为异常，提前停止")

        plan_text = response.plan.format_message()
        print(f"计划生成：\n{plan_text}")

        if self.logger:
            self.logger.add(f"Planner 计划已生成\n{plan_text}")

        return response.plan

    def refresh(self, bb: Blackboard, logger: Logger = None, tool_executor:ToolExecutor = None, is_replan: bool = False, feedback: str = None):
        self.logger = logger
        self.tool_executor = tool_executor or ToolExecutor()
        self.blackboard = bb

        if self.logger:
            self.logger.add(f"Planner 状态状态刷新...")

        system_prompt = prompts.PLANNER_PROMPT_TEMPLATE.format(
            question = bb.question,
            tools = self.tool_executor.GetToolSchema_OPENAI(),
            original_plan = bb.original_plan.model_dump_json() if is_replan else None,
            completed_steps = bb.step_results() if is_replan else None,
            failed_step = bb.step_error.id if is_replan else None,
            failure_reason = (feedback or f"step happends {bb.step_error.category} error, the reason is {bb.step_error.reason}, the suggestion for improving is {bb.step_error.suggestion}") if is_replan else None)
        
        # 加上记忆相关信息
        if bb.memory_manager and self.tool_executor.memory_tool:
            memory_prompt = bb.memory_manager.build_memory_prompt(query=bb.question, user=bb.user, reinforce=False)
            system_prompt += "\n" + memory_prompt

        self.client = LLMClient(system_prompt=system_prompt, response_model=PlannerResponse)

# ReActAgent不使用Pydantic或者模型api的response_format，用大模型API的tool_use交互
class ReActAgent:
    def __init__(self, bb:Blackboard, step:Step, logger:Logger = None, tool_executor:ToolExecutor = None):
        self.refresh(bb=bb, step=step, logger=logger, tool_executor=tool_executor)

    def _send_message(self):
        response = self.client.chat(self.messages)
        self.messages = [{"role": "user", "content": f"需要注意，你的工具调用轮数有限，当前进度[{self.react_time_used}/{self.blackboard.budget.max_react_times}]"}, 
                         response.choices[0].message]
        return response
    
    def _signature_execution_state(self):
        return f"""Step[{self.step.id}], 步骤描述[{self.step.description}], 重试次数[{self.step_retries}/{self.blackboard.budget.max_step_retries}] """

    def tick(self):        
        if self.step.status == "PENDING":
            # 只在一个步骤开头状态（PENDING）检查是否不可达
            if self.step_retries > self.blackboard.budget.max_step_retries:
                msg = self._signature_execution_state()+f"步骤整体重试次数超过了阈值{self.blackboard.budget.max_step_retries}，该步标记为不可达，标记该步错误，需要重规划"
                self.blackboard.execution_trace.append(msg)
                if self.logger:
                    self.logger.add(msg)
                
                self.step.status = "FAILED"
                self.blackboard.step_error = StepError(
                        id = self.step.id, 
                        category = "transient",
                        reason = f"单轮内ReAct的轮数超过阈值，从而触发单步骤整体重试。当前单步骤整体重试也超过了最大次数{self.blackboard.budget.max_step_retries}",
                        suggestion = "")
                return
            
            self.blackboard.execution_trace.append(self._signature_execution_state()+"步骤开始运行")
            print("="*20 + f"\n{self._signature_execution_state()} 步骤开始运行\n" + "="*20)
            self.messages = [{"role": "user", "content": "现在开始解决【当前步骤】:"}]
            self.step.status = "WORKING"

        if self.step.status == "DONE" or self.step.status == "FAILED":
            if self.logger:
                self.logger.add(f"Step[{self.step.id}] 无法在状态[{self.step.status}]下继续该步骤. ")
            return

        if self.step.status == "WORKING":
            try:
                if self.react_time_used >= self.blackboard.budget.max_react_times:
                    msg = self._signature_execution_state() + f" ReAct工具交互轮数超过阈值 {self.blackboard.budget.max_react_times}，该步超时错误，步骤重试"
                    if self.logger:
                        self.logger.add(msg)
                    self.blackboard.execution_trace.append(msg)
                    self.retry()
                    return

                response = self._send_message()
                for tool_call in response.choices[0].message.tool_calls:
                    self.react_time_used += 1

                    tool_name = tool_call.function.name
                    tool_input = json.loads(tool_call.function.arguments)
                    tool_result = self.tool_executor.ExecTool(tool_name, **tool_input)
                    msg = self._signature_execution_state() + f"\n\t调用工具: \n\t\t{tool_name} \n\t输入: \n\t\t{tool_input}，\n\t结果: \n\t\t{tool_result}"
                    if self.logger:
                        self.logger.add(msg)
                    self.blackboard.execution_trace.append(msg)

                    # 准备下一轮发回工具调用结果
                    self.messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": tool_result})

            except tools.Finish as fe:
                self.step.status = "DONE"
                self.step.result.is_done = True
                self.step.result.result = fe.result

                msg = f"{self._signature_execution_state()} 步骤完成！\n" + "=" * 20
                if self.logger:
                    self.logger.add(msg)
                self.blackboard.execution_trace.append(msg)
                print(msg)

            except tools.StepErrorStop as se:
                self.step.status = "FAILED"
                se.step_error.id = self.step.id
                self.blackboard.step_error = se.step_error

                msg = self._signature_execution_state() + f"步骤发生无法继续的错误，错误信息：\n{se.step_error.format_message()}"
                if self.logger:
                    self.logger.add(msg)
                self.blackboard.execution_trace.append(msg)

            except BaseException as e:
                msg = self._signature_execution_state() + f"发生错误：{e}"
                if self.logger:
                    self.logger.add(msg)
                self.blackboard.execution_trace.append(msg)
                self.retry()


    def refresh(self, bb:Blackboard, step:Step, logger:Logger = None, tool_executor:ToolExecutor = None):
        self.step = step
        self.step.status = "PENDING"
        self.tool_executor = tool_executor or ToolExecutor()
        self.logger = logger 
        self.blackboard = bb 

        self.react_time_used = 0
        self.step_retries = 0

        system_prompt = prompts.EXECUTOR_PROMPT_TEMPLATE.format(
            question = bb.question,
            plan = bb.plan.model_dump_json(),
            tools = self.tool_executor.GetToolSchema_OPENAI(),
            tool_history = self.tool_executor.GetToolHistory(),
            current_step = f"{self.step.id}. {self.step.description}",
            success_criteria = self.step.success_criteria
        ) 

        # 加上记忆相关信息
        if bb.memory_manager and self.tool_executor.memory_tool :
            memory_prompt = bb.memory_manager.build_memory_prompt(query=self.step.description, user=bb.user, reinforce=False)
            system_prompt += "\n" + memory_prompt

        self.client = LLMClient(system_prompt=system_prompt, tools=self.tool_executor.GetToolSchema_OPENAI())

        self.messages = []

    def retry(self):
        step_retries = self.step_retries

        self.refresh(self.blackboard, self.step, self.logger, self.tool_executor)

        self.step_retries = step_retries + 1

        self.blackboard.execution_trace.append(self._signature_execution_state() + "步骤重试")

# 统一调度，便于扩展并行
class Executor:
    def __init__(self, bb: Blackboard, logger:Logger = None, tool_executor:ToolExecutor = None):
        self.refresh(bb, logger, tool_executor)

    def tick(self):
        if self.is_exec_end():
            if self.logger:
                self.logger.add(f"Executor 已经执行完计划的全部步骤，拒绝本次执行")
            return
        
        if self.blackboard.plan.steps[self.cur_step].status == "DONE":
            self.next_step()
            return

        elif self.blackboard.plan.steps[self.cur_step].status == "FAILED":
            # 理应在上一个发生FAILED标记时，就由Agent层进行处理，这个是 dead branch，留住安全起见
            return
        
        if not self.reactor:
            self.reactor = ReActAgent(self.blackboard, self.blackboard.plan.steps[self.cur_step], self.logger, self.tool_executor)

        self.reactor.tick()

    def next_step(self):
        self.cur_step += 1

        if self.is_exec_end():
            return

        if not self.reactor:
            self.reactor = ReActAgent(self.blackboard, self.blackboard.plan.steps[self.cur_step], self.logger, self.tool_executor)
        else:
            self.reactor.refresh(self.blackboard, self.blackboard.plan.steps[self.cur_step], self.logger, self.tool_executor)

    def is_exec_end(self):
        return self.cur_step >= len(self.blackboard.plan.steps)

    def refresh(self, bb: Blackboard, logger:Logger = None, tool_executor:ToolExecutor = None):
        self.blackboard = bb
        self.logger = logger
        self.tool_executor = tool_executor

        self.cur_step = 0
        for step in self.blackboard.plan.steps:
            if step.status == "DONE":
                self.cur_step += 1
        
        self.reactor = ReActAgent(self.blackboard, self.blackboard.plan.steps[self.cur_step], self.logger, self.tool_executor)


# Reflector尝试使用大模型api的response_format来规范输出
class Reflector:
    def __init__(self, bb: Blackboard, logger: Logger = None):
        self.refresh(bb, logger)

    def run(self):
        if self.logger:
            self.logger.add(f"Reflector 启动 {self.blackboard.budget.reflects_used}/{self.blackboard.budget.max_reflect_rounds}")

        # 此处没有传入 response_model 和 tools，默认以流式方式传输，返回纯文本变量
        response = self.client.chat(message = "请开始评阅：", response_format={"type": "json_object"})
        try:
            content = json.loads(response)
            if self.logger:
                self.logger.add(f"Reflector 生成评阅意见：\n\tneed_replan = {content.get("need_replan", None)}\n\tfeedback = {content.get("feedback", None)}")
            return content
        
        except BaseException as e:
            msg = f"Reflector 生成的评阅回复为：{str(response)}，将其解码为json对象时发生错误：{e}"
            if self.logger:
                self.logger.add(msg)
            raise msg

    def refresh(self, bb: Blackboard = None, logger: Logger = None):
        self.blackboard = bb
        self.logger = logger

        class ReflectResponseModel(BaseModel):
            need_replan:bool   = Field(description="是否需要重新规划")
            feedback:str       = Field(description="针对当前执行情况的评估与反馈，用于重规划", default="")

        system_prompt = prompts.REFLECTOR_PROMPT_TEMPLATE.format(
            question = self.blackboard.question,
            plan = self.blackboard.plan.model_dump_json(),
            execution_trace = "\n".join(self.blackboard.execution_trace),
            reflect_budget = f"{self.blackboard.budget.reflects_used}/{self.blackboard.budget.max_reflect_rounds}"
        )
        
        # 加上记忆相关信息
        if bb.memory_manager:
            memory_prompt = bb.memory_manager.build_memory_prompt(query=bb.question, user=bb.user, reinforce=False, types=("long_term", ), can_use_memory_tool=False)
            system_prompt += "\n" + memory_prompt

        system_prompt += """
Expected Json Output Schema:
{Schema}
Example Json Output:
{{
"need_replan" : "True",
"feedback" : "执行的计划可以被优化的地方有：..."
}}
""".format(Schema = ReflectResponseModel.model_json_schema())
        
        self.client = LLMClient(system_prompt = system_prompt)

# Finalizer进行最后的总结，输出最终结果返回给用户
class Finalizer:
    def __init__(self, bb: Blackboard, logger: Logger = None):
        self.refresh(bb, logger)

    def run(self):
        if self.logger:
            self.logger.add("Finalizer开始总结所有执行情况，生成最终结果。")

        result = self.client.chat("现在给出最终回答:")
        if self.logger:
            self.logger.add(f"Finializer总结出最后的结果：\n{result}")
        
        return result

    def refresh(self, bb: Blackboard = None, logger: Logger = None):
        self.blackboard = bb
        self.logger = logger

        system_prompt = prompts.FINALIZER_PROMPT_TEMPLATE.format(
            question = self.blackboard.question,
            step_results = "\n".join([step.result.result for step in self.blackboard.plan.steps])
        )

        # 加上记忆相关信息
        if bb.memory_manager:
            memory_prompt = bb.memory_manager.build_memory_prompt(query=bb.question, user=bb.user, reinforce=False, types=("long_term", ), can_use_memory_tool=False)
            system_prompt += "\n" + memory_prompt

        self.client = LLMClient(system_prompt=system_prompt)


# 组装起整套架构的Agent实例
class Agent:
    def __init__(self, tool_executor:ToolExecutor = None, logger:Logger = None, memory_manager:MemoryManager = None, user:str = "default_user"):
        self.memory_manager = memory_manager or MemoryManager(user)
        self.tool_executor = tool_executor or ToolExecutor(self.memory_manager, user)
        self.logger = logger or Logger(_get_agent_log_domain())
        self.user = user

    def plan(self):
        if not self.planner:
            self.planner = Planner(self.blackboard, self.logger, self.tool_executor)

        plan = self.planner.run()
        if not plan or not isinstance(plan, Plan) or len(plan.steps) <= 0:
            raise ValueError(f"Planner 生成的计划 {str(plan)} 状态异常...")
        
        self.blackboard.original_plan = self.blackboard.plan = plan
        self.state = AgentState.EXEC

        # 暂不处理 Agent总处理时间超时
        if not self.blackboard.budget.time_left():
            pass

    def replan(self, feedback:str = None): # 从Reflector回路调用时，传入feedback
        if not self.planner:
            self.planner = Planner(bb=self.blackboard, logger=self.logger, tool_executor=self.tool_executor, is_replan=True, feedback=feedback)
        else:
            self.planner.refresh(bb=self.blackboard, logger=self.logger, tool_executor=self.tool_executor, is_replan=True, feedback=feedback)
                                
        if self.blackboard.budget.replans_used >= self.blackboard.budget.max_replans:
            if self.logger:
                self.logger.add(f"执行阶段失败导致的重规划，已经达到次数上限{self.blackboard.budget.max_replans}")
            # 执行阶段出的错误不再重规划，直接跳到Reflect（尝试通过Reflect优化来重规划）
            self.state = AgentState.REFLECT
            return
        
        plan = self.planner.run()
        if not plan or not isinstance(plan, Plan) or len(plan.steps) <= 0:
            raise ValueError(f"Planner 重规划阶段生成的计划 {str(plan)} 状态异常...")
        
        # 错误步骤在重规划后被消费，防止后续该错误被误用
        if self.blackboard.step_error:
            self.blackboard.step_error = None
        
        if feedback:
            self.blackboard.budget.reflects_used += 1
            self.blackboard.plan = plan
        else:
            self.blackboard.budget.replans_used += 1
            self.blackboard.clear_steps_not_completed()
            self.blackboard.append_steps(plan.steps)

        self.state = AgentState.EXEC

        # 暂不处理 Agent总处理时间超时
        if not self.blackboard.budget.time_left():
            pass

    def exec(self):
        if not self.executor:
            self.executor = Executor(self.blackboard, self.logger, self.tool_executor)
        
        if self.executor.is_exec_end():
            if self.blackboard.budget.reflects_used >= self.blackboard.budget.max_reflect_rounds:
                self.state = AgentState.FINALIZE
            else:
                self.state = AgentState.REFLECT
        else:
            self.executor.tick()
            if self.blackboard.step_error is not None:
                # 发生了步骤错误，在Agent层处理状态流转
                # step_error在重规划完成后被消费
                self.state = AgentState.REPLAN

        # 暂不处理 Agent总处理时间超时
        if not self.blackboard.budget.time_left():
            pass

    def reflect(self):
        if self.blackboard.budget.reflects_used >= self.blackboard.budget.max_reflect_rounds:
            # 多一道检查，如果超过最大反思上限，直接进入Finalizer总结
            if self.logger:
                self.logger.add(f"反思阶段失败导致的重规划，已经达到次数上限{self.blackboard.budget.max_reflect_rounds}")
            self.state = AgentState.FINALIZE
            return

        if not self.reflector:
            self.reflector = Reflector(self.blackboard, self.logger)
        else:
            self.reflector.refresh(self.blackboard, self.logger)

        try:
            reflection = self.reflector.run()

            # execution_trace在Reflector完成评阅后被消费
            self.blackboard.execution_trace = []
            
            if isinstance(reflection, dict) and reflection.get("need_replan", False):
                self.replan(reflection.get("feedback", ""))
            else:
                # 解析大模型输出的文本为json object失败时退行：默认不进行reflect（已加入log记录便于调试）  
                # 取得need_plan变量为False也走这条分支
                self.state = AgentState.FINALIZE
        except:
            # 获取reflection失败时，跳过这一步
            self.state = AgentState.FINALIZE

        # 暂不处理 Agent总处理时间超时
        if not self.blackboard.budget.time_left():
            pass


    def finalize(self):
        if not self.finalizer:
            self.finalizer = Finalizer(self.blackboard, self.logger)
        else:
            self.finalizer.refresh(self.blackboard, self.logger)

        self.blackboard.final_answer = self.finalizer.run()
        self.state = AgentState.DONE

    def begin(self, question:str = None):
        self.ticks = 0
        self.state = AgentState.PLAN
        self.blackboard = Blackboard(question=question, memory_manager=self.memory_manager, user=self.user)

        self.planner = None
        self.executor = None
        self.reflector = None
        self.finalizer = None

    def tick(self) -> bool: # 返回False代表任务结束
        if self.state == AgentState.DONE:
            return
        
        self.ticks += 1
        match self.state:
            case AgentState.PLAN:
                self.plan()

            case AgentState.REPLAN:
                self.replan()

            case AgentState.EXEC:
                self.exec()

            case AgentState.REFLECT:
                self.reflect()

            case AgentState.FINALIZE:
                self.finalize()

    
    def end(self):
        pass

    def report_exception(self, exception:BaseException):
        self.blackboard.final_answer = f"Agent 运行出错无法继续。错误信息：\n{exception}"

    def run(self, query:str, effort:Literal["low", "medium", "high", "xhigh"] = "medium"):

        self.begin(query)

        while True:
            try:
                if self.state == AgentState.DONE:
                    break
                self.tick()
            
            except BaseException as e:
                self.report_exception(e)
                break
        
        self.end()

if __name__ == "__main__":
    import sys
    print("\n" + "="*10 + "="*10)
    print(f"your prompt: {sys.argv[1]}")
    print("\n" + "="*10 + "="*10)
    
    agent = Agent(ToolExecutor(), Logger(f"AGENT_TEST_{datetime.datetime.now()}"))
    agent.run(query=sys.argv[1])
    print(agent.blackboard.final_answer)
