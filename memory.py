from typing import Optional, Literal
import time
from dataclasses import dataclass, field, asdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import jieba
import json, os
import uuid
import prompts


_DEFAULT_MEM_TTL = 60
_DEFAULT_MEM_CAP = 30
_DEFAULT_FORGET_IMPORTANCE_THRESHOLD = 0.1
_HIT_GROWTH_MULTIPLE = 1.1
_CONSOLIDATE_THRESHOLD = 1.5
_DEFAULT_LONGTERM_REWRITE_TIME = 30
_DEFAULT_RETRIVE_LIMIT_COUNTS = 5
_DEFAULT_TIME_BASED_FORGET_THRESHOLD = 60
_DEFAULT_CAPACITY_BASED_FORGET_THRESHOLD = 30

import logger
_local_logger = logger.Logger(__name__)

# 使用TF-IDF方法，计算query和documents中每一项的特征相似度
def TF_IDF_Similarity(query:str, documents:list[str]) -> list[float]:
    # token_pattern=None：显式声明使用自定义分词器 jieba.lcut，避免 sklearn
    # 发出 "token_pattern will not be used since 'tokenizer' is not None" 警告
    vectorizer = TfidfVectorizer(stop_words=None, lowercase=True, tokenizer=jieba.lcut, token_pattern=None)
    tf_idf_matrix = vectorizer.fit_transform([query] + documents)
    query_vector = tf_idf_matrix[0:1]
    memory_vectors = tf_idf_matrix[1:]
    return cosine_similarity(query_vector, memory_vectors).flatten()

@dataclass
class MemoryItem:
    """记忆项，包含记忆内容和相关元信息"""
    user:str
    category:Literal["short_term", "long_term"]
    content:str
    importancy:Optional[float] # 该项记忆的重要程度，由大模型给出
    kind:Literal["fact","preference","style","event","skill"] = "fact"   # 新增
    # id 全局唯一，使用 uuid4 生成，str 类型；不传时自动生成，避免跨进程/重启 id 重复
    id:str = field(default_factory=lambda : str(uuid.uuid4()))
    timestamp:float = field(default_factory=lambda : time.time())

class BaseMemory:
    def __init__(self, memory_manager:MemoryManager, user:str, memory_config:dict = None):
        self.memory_manager = memory_manager
        self.memories: list[MemoryItem] = []
        self.user = user

    def _calculate_memory_priority(self, item:MemoryItem):
        # 可能出现优先级高的记忆始终无法被清理
        if hasattr(self, "ttl"):
            ttl = self.ttl
        else:
            ttl = _DEFAULT_MEM_TTL

        return (item.importancy or 0.5) * max((1 - (time.time() - item.timestamp) / ttl), 0)

    def get(self, id:str) -> MemoryItem:
        for memory in self.memories:
            if memory.id == id:
                return memory
        return None

    def add(self, item:MemoryItem) -> str:
        self.memories.append(item)
        return f"已成功添加id为{item.id}的记忆条目"

    def retrive(self, query:str, limit:int = _DEFAULT_RETRIVE_LIMIT_COUNTS, reinforce:bool = True) -> list[MemoryItem]:
        if len(self.memories) <= 0:
            # 记忆为空，返回空
            return ""

        # 短期记忆使用简化的TF-IDF计算向量相似度
        vector_scores = []
        try:
            similarities = TF_IDF_Similarity(query, list([memory.content for memory in self.memories]))
            for i, memory in enumerate(self.memories):
                vector_scores.append((memory.id, similarities[i]))

        except Exception as e:
            _local_logger.add(f"检索语义相似度时发生异常：\nquery={query}\n{e}")
            return []

        vector_scores.sort(key=lambda x : x[1], reverse=True)
        hit_memories = list(self.get(id) for id, _ in vector_scores[:limit])
        
        return hit_memories

    def forget(self, strategy:str, threshold:float = None) -> str:
        forgotten_count = 0
        to_remove = []
        cur_time = time.time()
        if strategy == "importance_based":
            for memory in self.memories:
                if memory.importancy < (threshold or _DEFAULT_FORGET_IMPORTANCE_THRESHOLD):
                    to_remove.append(memory)

        elif strategy == "time_based":
            for memory in self.memories:
                if cur_time - memory.timestamp > (threshold or _DEFAULT_TIME_BASED_FORGET_THRESHOLD):
                    to_remove.append(memory)

        elif strategy == "capacity_based":
            if not threshold:
                threshold = _DEFAULT_CAPACITY_BASED_FORGET_THRESHOLD

            if threshold < len(self.memories):
                self.memories.sort(key=self._calculate_memory_priority, reverse=True)
                to_remove = self.memories[threshold:]

        forgotten_count = len(to_remove)
        for memory in to_remove:
            self.memories.remove(memory)

        return f"遗忘了[{forgotten_count}]条记忆记录"

    def remove(self, id:str) -> str:
        memory_to_remove = self.get(id)
        
        if memory_to_remove is None:
            return f"没找到id为{id}的记忆条目"
        else:
            self.memories.remove(memory_to_remove)
            return f"已删除id为{id}的记忆条目"

class ShortTermMemory(BaseMemory):
    """
    短期记忆，由MemoryManager管理，只存在内存中，有过期清理机制
    """
    def __init__(self, memory_manager:MemoryManager, user:str, memory_config:dict = None):
        super().__init__(memory_manager, user, memory_config)
        self.ttl = (memory_config and memory_config.get("ttl", _DEFAULT_MEM_TTL)) or _DEFAULT_MEM_TTL
        self.max_capacity = (memory_config and memory_config.get("capacity", _DEFAULT_MEM_CAP)) or _DEFAULT_MEM_CAP

    def _expire_old_memories(self, time_threshold:float = None):
        real_ttl = self.ttl
        if time_threshold and time_threshold < self.ttl:
            real_ttl = time_threshold

        available_memories: list[MemoryItem] = []
        for available_memory in filter(lambda mem : (time.time() - mem.timestamp) < real_ttl, self.memories):
            available_memories.append(available_memory)
        expired = len(self.memories) - len(available_memories)
        self.memories = available_memories
        return expired

    def _out_of_capcity(self):
        return len(self.memories) > self.max_capacity
    
    def _clear_low_priority_memories(self):
        self.memories.sort(key=self._calculate_memory_priority, reverse=True)
        cleared = max(len(self.memories) - self.max_capacity, 0)
        self.memories = self.memories[:self.max_capacity]
        return cleared
    
    def _hit_memory(self, hit_memories:list[MemoryItem]):
        to_consolidates = []
        for memory in hit_memories:
            if not memory.importancy:
                memory.importancy = 0.5
            memory.importancy *= _HIT_GROWTH_MULTIPLE
            if memory.importancy > _CONSOLIDATE_THRESHOLD:
                to_consolidates.append(memory)

        self._consolidate_to_longterm(to_consolidates)

    def _consolidate_to_longterm(self, memories:list[MemoryItem]):
        for memory in memories:
            self.memories.remove(memory)

            memory.category = "long_term"
            memory.timestamp = time.time()
            memory.importancy /= 2

            self.memory_manager.add_memory(memory)
    
    def add(self, item:MemoryItem) -> str:
        self._expire_old_memories()
        info = super().add(item)
        if self._out_of_capcity():
            self._clear_low_priority_memories()
        
        return f"短期记忆" + info

    def retrive(self, query:str, limit:int = _DEFAULT_RETRIVE_LIMIT_COUNTS, reinforce:bool = True) -> list[MemoryItem]:
        self._expire_old_memories()
        hit_memories = super().retrive(query, limit)
        if reinforce:
            self._hit_memory(hit_memories)
        return hit_memories

    def forget(self, strategy:Literal["importance_based", "time_based", "capacity_based"], threshold:float = None) -> str:
        self._expire_old_memories()
        return "短期记忆" + super().forget(strategy, threshold)

    def remove(self, id:str) -> str:
        return "短期记忆" + super().remove(id)

class LongTermMemory(BaseMemory):
    """
    长期记忆，由MemoryManager管理，存放在json文件中
    """
    def __init__(self, memory_manager:MemoryManager, user:str, memory_config:dict = None):
        super().__init__(memory_manager, user, memory_config)
        self.last_access_time = None
        self.max_rewrite_time = memory_config.get("max_rewrite_time", _DEFAULT_LONGTERM_REWRITE_TIME) if memory_config else _DEFAULT_LONGTERM_REWRITE_TIME
        self._refresh_persistent_memories()

    def _get_memory_path(self):
        memory_path = os.path.join(os.getcwd(), "memories", self.user + ".json")
        
        if not os.path.exists(memory_path):
            os.makedirs(os.path.dirname(memory_path), exist_ok=True)
            with open(memory_path, "w", encoding="utf-8") as f:
                json.dump([], f)
        return memory_path
    
    def _is_memory_on_control(self):
        return not self.last_access_time or os.path.getmtime(self._get_memory_path()) <= self.last_access_time

    def _refresh_persistent_memories(self):
        try:
            memory_path = self._get_memory_path()
            should_refresh = False
            if not self._is_memory_on_control():
                should_refresh = True
            # 控制权在时，可以认为本地memory版本领先于所有其他共享同文件Memory的内存和同文件的内容，除了初始化时之外就不需要refresh
            elif not self.last_access_time:
                should_refresh = True

            if should_refresh:
                with open(memory_path, "r", encoding="utf-8") as f:
                    self.memories = list([MemoryItem(**item) for item in json.load(f)])

                if self._is_memory_on_control() and not self.last_access_time:
                    # 初始化时写一次，申明控制权：最后一次修改文件的程序拥有控制器。
                    # 如果其他Memory同时在运行该记忆文件，则放弃控制权，开始被动同步
                    with open(memory_path, "w", encoding="utf-8") as f:
                        json.dump([asdict(memory) for memory in self.memories], f)
                    self.last_access_time = time.time() # 比实际写入文件时间晚一点点

        except Exception as e:
            msg = f"读取更新长期记忆时，出现异常:\n{e}"
            _local_logger.add(msg)
            raise e

    def _write_persistent_memories(self):
        try:
            memory_path = self._get_memory_path()
            # 当太久没有写入时却出现了控制权移交，可能会丢失本地记忆
            if not self._is_memory_on_control():
                # 当前控制权不在，直接拒绝请求
                return 
            
            if time.time() - self.last_access_time < self.max_rewrite_time:
                # 未达到最大访问时间间隔，暂不更新文件
                return 
            
            with open(memory_path, "w", encoding="utf-8") as f:
                json.dump([asdict(memory) for memory in self.memories], f)
            self.last_access_time = time.time()
            
        except Exception as e:
            msg = f"写入长期记忆时，出现异常:\n{e}"
            _local_logger.add(msg)
            raise e

    def add(self, item:MemoryItem) -> str:
        if not self._is_memory_on_control():
            self._refresh_persistent_memories()
            return f"有多个Memory实例操作同一份记忆文件，当前实例无控制权，无法进行添加"
        
        try:
            self.memories.append(item)
            self._write_persistent_memories()
            return f"成功添加一条长期记忆，id为{item.id}"
        except Exception as e:
            return f"添加id为{item.id}的长期记忆时出错：\n{e}"

    def retrive(self, query:str, limit:int = _DEFAULT_RETRIVE_LIMIT_COUNTS, reinforce:bool = True) -> list[MemoryItem]:
        self._refresh_persistent_memories()
        return super().retrive(query, limit)

    def forget(self, strategy:str, threshold:float = None) -> str:
        if not self._is_memory_on_control():
            self._refresh_persistent_memories()
            return f"有多个Memory实例操作同一份记忆文件，当前实例无控制权，无法进行遗忘"
        
        info = super().forget(strategy, threshold)
        self._write_persistent_memories()
        return "长期记忆" + info

    def remove(self, id:str) -> str:
        if not self._is_memory_on_control():
            self._refresh_persistent_memories()
            return f"有多个Memory实例操作同一份记忆文件，当前实例无控制权，无法进行删除"
        
        memory_to_remove = self.get(id)
        if memory_to_remove is None:
            return f"长期记忆中没找到id为{id}的记忆条目"
        else:
            self.memories.remove(memory_to_remove)
            self._write_persistent_memories()
            return f"长期记忆已删除id为{id}的记忆条目"


class MemoryManager:
    """
    记忆管理模块，用于 写入 / 检索（根据问题） 各类型的记忆
    """
    def __init__(self, user:str = "default_user", memory_config:dict = None):

        self.memories = {
            user : {
                "short_term" : ShortTermMemory(self, user, memory_config.get(user, None) if memory_config else None),
                "long_term"  : LongTermMemory(self, user, memory_config.get(user, None) if memory_config else None)
            }
        }
        self.memory_config = memory_config

    def add_memory(self, item:MemoryItem):
        """
        添加一条记忆，大模型决定记住某件事
        short_term - 只在这个任务、这个会话中记住的感觉记忆、工作记忆：包括会话历史、工具结果等
        long_term - 长期记住的能力、用户风格与习惯、常识知识等等
        """

        try:
            if not self.memories.get(item.user, None):
                self.memories[item.user] = {
                    "short_term" : ShortTermMemory(self, item.user, self.memory_config.get(item.user, None)),
                    "long_term"  : LongTermMemory(self, item.user, self.memory_config.get(item.user, None))
                }
            memory: BaseMemory = self.memories[item.user].get(item.category, None)
            if not memory:
                return f"记忆类别为 {item.category}，记忆系统不支持"
            return memory.add(item)
                
        except Exception as e:
            return f"添加记忆过程中发生错误：{e}"

    def retrive_memory(self, query:str, types:list[Literal["short_term", "long_term"]] = None, metadata:dict = None) -> dict[str, list[MemoryItem]]:
        """搜索记忆，返回与检索内容"query"相关的内容"""
        if not types:
            types = ["short_term", "long_term"]
        metadata = metadata or dict()
        user = metadata.get("user", "default_user")
        retrived = {}
        for type in types:
            memory:BaseMemory = self.memories[user].get(type, None)
            if memory:
                retrived[type] = memory.retrive(query, metadata.get("limit", 5), metadata.get("reinforce", True))
        
        return retrived

    def forget_memory(self, strategy:Literal["importance_based", "time_based", "capacity_based"], metadata:dict = None):
        """基于给定策略和元信息配置，模拟人类大脑的选择性遗忘过程"""
        types = ["short_term", "long_term"]
        user = metadata.get("user", "default_user")
        forget_info = []
        for type in types:
            memory:BaseMemory = self.memories[user].get(type, None)
            if memory:
                forget_info.append(memory.forget(strategy, metadata.get("threshold", None)))
        return "\n".join(forget_info)
    
    def remove_memory(self, memory_id, metadata:dict = None):
        user = metadata.get("user", "default_user")
        for _, memory in self.memories[user].items():
            if memory.get(memory_id):
                return memory.remove(memory_id)
        return f"没找到id为{memory_id}的记忆条目"
    
    def build_memory_prompt(self, query:str, user:str = "default_user", 
                            types:tuple = ("short_term", "long_term"), limit:int = _DEFAULT_RETRIVE_LIMIT_COUNTS,
                            reinforce:bool = False, # 只读检索：一般不强化，因为只是prompt默认提供给模型，并不一定模型需要
                            style_only:bool = False, # 只保留风格类的长期记忆
                            can_use_memory_tool:bool = True, # 是否具有主动调用记忆工具的能力
                            template:str = None) -> str:
        """构建注入 system prompt 的记忆相关信息"""
        template = template or (prompts.MEMORY_PROMPT_TEMPLATE if can_use_memory_tool else prompts.MEMORY_PROMPT_TEMPLATE_NO_TOOL)
        retrived = self.retrive_memory(
          query, types=list(types),
          metadata={"user": user, "limit": limit, "reinforce": reinforce}
        )
        # retrive 返回fallback
        st = retrived.get("short_term") or []
        lt = retrived.get("long_term") or []
        if style_only:
            lt = [m for m in lt if m.kind == "style"]
            st = []
        
        def _format(items:list[MemoryItem]):
            if not items or len(items) <= 0:
                return "暂无"
            return "\n".join(f"- [{memory.id}] (重要度 {memory.importancy}) {memory.content}" for memory in items)
        
        return template.format(
            short_term_memories = _format(st),
            long_term_memories = _format(lt)
        )


# ======================================================================
# 记忆模块单元测试
# ----------------------------------------------------------------------
# 通过 `python memory.py` 直接运行。
# 设计目标：实例化一个 MemoryManager，然后依次调用其对外的各个函数
#   （add_memory / retrive_memory / forget_memory / remove_memory），
#   覆盖短期记忆、长期记忆、各遗忘策略与检索功能。
#
# 每个用例彼此隔离（单独 try/except），即使某个功能抛异常也不会中断
# 后续用例，最后打印 PASS / FAIL / ERROR 汇总，便于一眼定位问题。
#
# 注意：为避免污染真实工作目录，测试会临时 chdir 到一个临时目录，
#   长期记忆的 memories/*.json 与 logs/ 都会落在该临时目录内并随之清理。
# ======================================================================
if __name__ == "__main__":
    import tempfile
    import shutil
    import traceback
    import logging

    # 静音 jieba 首次加载词典时打印的 INFO 日志
    #   （"Building prefix dict..." / "Loading model cost ... seconds" 等）
    # 这些是 jieba 的正常日志输出，不是错误，只是会污染测试结果，故在测试中关掉
    jieba.setLogLevel(logging.WARNING)

    # ------------------------------------------------------------------
    # 极简测试运行器：记录每个用例的结果并最终汇总
    # ------------------------------------------------------------------
    class _Runner:
        def __init__(self):
            self.results = []  # (name, status, detail)

        def case(self, name, fn):
            """运行单个用例。fn 内部用 assert 表达期望；
            - 通过            -> PASS
            - AssertionError  -> FAIL（期望与实际不符，通常是逻辑 bug）
            - 其他异常        -> ERROR（抛出了未预期的异常，通常是崩溃 bug）
            """
            try:
                fn()
            except AssertionError as e:
                self.results.append((name, "FAIL", str(e) or "断言失败"))
                print(f"[FAIL]  {name}\n        断言失败：{e}")
            except Exception as e:
                detail = f"{type(e).__name__}: {e}"
                self.results.append((name, "ERROR", detail))
                print(f"[ERROR] {name}\n        {detail}")
                print("        " + traceback.format_exc().replace("\n", "\n        ").rstrip())
            else:
                self.results.append((name, "PASS", ""))
                print(f"[PASS]  {name}")

        def summary(self):
            total = len(self.results)
            passed = sum(1 for _, s, _ in self.results if s == "PASS")
            failed = sum(1 for _, s, _ in self.results if s == "FAIL")
            errored = sum(1 for _, s, _ in self.results if s == "ERROR")
            print("\n" + "=" * 60)
            print(f"测试汇总：共 {total} 项  |  PASS {passed}  FAIL {failed}  ERROR {errored}")
            print("=" * 60)
            if failed or errored:
                print("未通过的用例：")
                for name, status, detail in self.results:
                    if status != "PASS":
                        print(f"  - [{status}] {name} :: {detail}")
            return failed == 0 and errored == 0

    runner = _Runner()

    # 构造一个 MemoryItem 的便捷函数（统一用关键字参数，避免字段顺序影响）。
    # id 不再手动指定，由 MemoryItem 用 uuid4 自动生成；需要断言时从返回对象上取 .id。
    def _item(content, category="short_term", user="default_user", importancy=0.5):
        return MemoryItem(
            user=user,
            category=category,
            content=content,
            importancy=importancy,
        )

    # 在临时目录中运行，隔离 memories/ 与 logs/
    _origin_cwd = os.getcwd()
    _tmp_dir = tempfile.mkdtemp(prefix="memory_test_")
    os.chdir(_tmp_dir)
    print(f"测试运行目录（临时）：{_tmp_dir}\n")

    try:
        # ==============================================================
        # 1. MemoryManager 实例化
        # ==============================================================

        # 1a. 无参实例化——agent.py:355 正是这样调用 MemoryManager()
        def t_construct_default():
            mgr = MemoryManager()
            assert mgr is not None
        runner.case("MemoryManager() 无参实例化", t_construct_default)

        # 1b. 传入配置 dict 实例化
        def t_construct_with_config():
            mgr = MemoryManager({})
            assert "default_user" in mgr.memories
            assert "short_term" in mgr.memories["default_user"]
            assert "long_term" in mgr.memories["default_user"]
        runner.case("MemoryManager({}) 带配置实例化", t_construct_with_config)

        # 1c. MemoryItem.id 默认应是自动生成、全局唯一的 uuid 字符串
        def t_item_id_is_uuid():
            a = _item("记忆A")
            b = _item("记忆B")
            assert isinstance(a.id, str), f"id 应为 str，实际：{type(a.id).__name__}"
            assert a.id != b.id, "两条记忆的自动生成 id 不应相同"
            # 标准 uuid4 字符串形如 8-4-4-4-12，共 36 字符、4 个连字符
            assert len(a.id) == 36 and a.id.count("-") == 4, f"id 应为 uuid4 形态，实际：{a.id!r}"
            # 显式传入 id 时应保留（长期记忆持久化重载依赖这一点）
            fixed = MemoryItem(user="u", category="short_term", content="x", importancy=0.5, id="my-fixed-id")
            assert fixed.id == "my-fixed-id", f"显式 id 应被保留，实际：{fixed.id!r}"
        runner.case("MemoryItem.id 默认生成 uuid 字符串", t_item_id_is_uuid)

        # 之后的用例都需要一个可用的 manager；若实例化本身失败则跳过其余用例
        manager = None
        try:
            manager = MemoryManager({})
        except Exception as e:
            print(f"\n[跳过后续用例] MemoryManager 无法实例化：{type(e).__name__}: {e}\n")

        # ------------------------------------------------------------------
        # 辅助函数：直接操作底层记忆对象
        # add_memory 目前可能因 category 路由问题写不进去，为了能独立测试
        # retrive / forget / remove，这里提供绕过 add_memory 的注入手段，
        # 让“被测函数”与“准备数据”这两件事互不干扰。
        # ------------------------------------------------------------------
        def _bucket(bucket, user="default_user"):
            return manager.memories[user][bucket]

        def _reset(user="default_user"):
            _bucket("short_term", user).memories.clear()
            _bucket("long_term", user).memories.clear()

        def _inject(items, bucket="short_term", user="default_user"):
            _bucket(bucket, user).memories.extend(items)

        # ------------------------------------------------------------------
        # 打印检索过程的具体文本：query、记忆库中的 documents、以及命中结果。
        # 方便人工核对 TF-IDF 检索到底"看到了什么、命中了什么"。
        # ------------------------------------------------------------------
        def _show_retrieval(query, result):
            print(f"        检索 query：{query!r}")
            for mem_type, hits in result.items():
                # 该类型记忆库里现有的全部内容（documents）
                bucket_key = mem_type if mem_type in ("short_term", "long_term") else None
                docs = []
                if bucket_key:
                    docs = [m.content for m in _bucket(bucket_key).memories]
                print(f"        [{mem_type}] 记忆库 documents（{len(docs)} 条）：")
                for d in docs:
                    print(f"            - {d!r}")
                # 命中结果按相似度从高到低排列
                hit_texts = [getattr(h, "content", h) for h in (hits or [])]
                print(f"        [{mem_type}] 命中结果（{len(hit_texts)} 条，按相似度降序）：")
                for t in hit_texts:
                    print(f"            * {t!r}")

        if manager is not None:
            # ==========================================================
            # 2. add_memory —— 添加记忆（黑盒，走 MemoryManager 公开接口）
            # ==========================================================

            # 2a. 添加一条短期记忆
            def t_add_short():
                _reset()
                item = _item("用户喜欢吃苹果", category="short_term")
                info = manager.add_memory(item)
                st = _bucket("short_term")
                assert len(st.memories) == 1, f"短期记忆条数应为 1，实际为 {len(st.memories)}；add_memory 返回：{info!r}"
                assert st.get(item.id) is not None, f"应能用 id={item.id} 取回刚添加的短期记忆"
            runner.case("add_memory 添加短期记忆", t_add_short)

            # 2b. 添加一条长期记忆
            def t_add_long():
                _reset()
                item = _item("用户是一名程序员", category="long_term")
                info = manager.add_memory(item)
                ids = [getattr(x, "id", None) for x in _bucket("long_term").memories]
                assert item.id in ids, f"长期记忆中应包含 id={item.id}，实际 ids={ids}；add_memory 返回：{info!r}"
            runner.case("add_memory 添加长期记忆", t_add_long)

            # 2c. 为新用户添加记忆时应自动初始化该用户的记忆空间
            def t_add_new_user():
                info = manager.add_memory(_item("Bob 喜欢喝咖啡", category="short_term", user="bob"))
                assert "bob" in manager.memories, "为新用户添加记忆后应自动创建该用户的记忆空间"
            runner.case("add_memory 自动初始化新用户", t_add_new_user)

            # 2d. 不支持的记忆类别应返回提示而非崩溃
            def t_add_bad_category():
                info = manager.add_memory(_item("无效类别", category="unknown-type"))
                assert isinstance(info, str), "返回值应为字符串提示"
                assert "不支持" in info, f"对未知类别应提示不支持，实际返回：{info!r}"
            runner.case("add_memory 处理未知类别", t_add_bad_category)

            # ==========================================================
            # 3. retrive_memory —— 检索记忆（黑盒，用 _inject 铺设数据）
            # ==========================================================

            # 3a. 基本检索：应返回与 query 相关的内容，并按类型分组
            def t_retrive_basic():
                _reset()
                _inject([
                    _item("今天天气很好，适合散步", category="short_term"),
                    _item("Python 是一门编程语言", category="short_term"),
                ], bucket="short_term")
                query = "编程语言"
                result = manager.retrive_memory(query, metadata={"user": "default_user"})
                _show_retrieval(query, result)
                assert isinstance(result, dict), f"检索结果应为 dict，实际为 {type(result).__name__}"
                assert "short_term" in result, f"已有短期记忆，结果里应包含 short_term；实际 keys={list(result.keys())}"
                assert result.get("short_term"), "短期记忆检索结果不应为空/None"
            runner.case("retrive_memory 基本检索", t_retrive_basic)

            # 3b. 仅检索长期记忆，且不应混入短期记忆
            def t_retrive_long_only():
                _reset()
                _inject([_item("用户偏好简洁的代码风格", category="long_term")], bucket="long_term")
                query = "代码风格"
                result = manager.retrive_memory(query, types=["long_term"], metadata={"user": "default_user"})
                _show_retrieval(query, result)
                assert result.get("long_term"), f"仅检索 long_term 时应返回长期记忆命中，实际：{result!r}"
                assert "short_term" not in result, "仅请求 long_term 时不应返回 short_term"
            runner.case("retrive_memory 按类型过滤", t_retrive_long_only)

            # ==========================================================
            # 4. forget_memory —— 选择性遗忘（黑盒）
            # ==========================================================

            # 4a. importance_based：重要度高于阈值的记忆应被保留
            def t_forget_importance():
                _reset()
                keep = _item("很重要的事", category="short_term", importancy=0.9)
                drop = _item("不重要的事", category="short_term", importancy=0.05)
                _inject([keep, drop], bucket="short_term")
                manager.forget_memory("importance_based", metadata={"user": "default_user", "threshold": 0.1})
                ids = [m.id for m in _bucket("short_term").memories]
                assert keep.id in ids, f"重要度 0.9 > 阈值 0.1，应被保留；实际剩余 ids={ids}"
                assert drop.id not in ids, f"重要度 0.05 < 阈值 0.1，应被遗忘；实际剩余 ids={ids}"
            runner.case("forget_memory importance_based 按重要度", t_forget_importance)

            # 4b. capacity_based：超出容量的低优先级记忆应被裁剪
            def t_forget_capacity():
                _reset()
                _inject([_item(f"记忆{i}", category="short_term") for i in range(5)], bucket="short_term")
                manager.forget_memory("capacity_based", metadata={"user": "default_user", "threshold": 2})
                n = len(_bucket("short_term").memories)
                assert n <= 2, f"容量阈值为 2，遗忘后短期记忆应 <= 2，实际 {n}"
            runner.case("forget_memory capacity_based 按容量", t_forget_capacity)

            # 4c. time_based：仅过期（早于阈值）的记忆应被遗忘
            def t_forget_time():
                _reset()
                fresh = _item("刚刚的记忆", category="short_term")
                old = _item("很久以前的记忆", category="short_term")
                old.timestamp = time.time() - 10_000  # 远早于默认 ttl
                _inject([fresh, old], bucket="short_term")
                manager.forget_memory("time_based", metadata={"user": "default_user", "threshold": 100})
                ids = [m.id for m in _bucket("short_term").memories]
                assert fresh.id in ids, f"新记忆应保留，实际剩余 ids={ids}"
                assert old.id not in ids, f"早于阈值的旧记忆应被遗忘，实际剩余 ids={ids}"
            runner.case("forget_memory time_based 按时间", t_forget_time)

            # ==========================================================
            # 5. remove_memory —— 按 id 精确删除（黑盒）
            # ==========================================================

            # 5a. 删除存在的记忆
            def t_remove_existing():
                _reset()
                item = _item("待删除的记忆", category="short_term")
                _inject([item], bucket="short_term")
                info = manager.remove_memory(item.id, metadata={"user": "default_user"})
                assert _bucket("short_term").get(item.id) is None, f"删除后应无法再用 id={item.id} 取回该记忆"
                assert "已删除" in info, f"删除成功应有相应提示，实际：{info!r}"
            runner.case("remove_memory 删除已存在记忆", t_remove_existing)

            # 5b. 删除不存在的记忆应给出未找到提示
            def t_remove_missing():
                _reset()
                info = manager.remove_memory(str(uuid.uuid4()), metadata={"user": "default_user"})
                assert isinstance(info, str) and "没找到" in info, f"删除不存在的记忆应提示未找到，实际：{info!r}"
            runner.case("remove_memory 删除不存在记忆", t_remove_missing)

            # ==========================================================
            # 6. 底层记忆对象白盒测试
            #    MemoryManager 的类别路由问题会让上面几项“静默无操作”，
            #    从而掩盖 BaseMemory / ShortTermMemory / LongTermMemory 内部
            #    的逻辑 bug。这里直接调用底层方法，把更深的问题暴露出来。
            # ==========================================================

            # 6a. ShortTermMemory.retrive 应返回命中列表（而非 None / 抛异常）
            def t_lowlevel_retrive():
                _reset()
                _inject([
                    _item("向量数据库选型讨论", category="short_term"),
                    _item("用户养了一只猫", category="short_term"),
                ], bucket="short_term")
                query = "向量数据库"
                print(f"        检索 query：{query!r}")
                docs = [m.content for m in _bucket("short_term").memories]
                print(f"        short_term 记忆库 documents（{len(docs)} 条）：")
                for d in docs:
                    print(f"            - {d!r}")
                hits = _bucket("short_term").retrive(query)
                hit_texts = [getattr(h, "content", h) for h in (hits or [])]
                print(f"        命中结果（{len(hit_texts)} 条）：")
                for t in hit_texts:
                    print(f"            * {t!r}")
                assert hits is not None, "ShortTermMemory.retrive 不应返回 None（函数缺少 return）"
                assert isinstance(hits, list), f"检索应返回列表，实际：{type(hits).__name__}"
            runner.case("[底层] ShortTermMemory.retrive 返回命中列表", t_lowlevel_retrive)

            # 6b. BaseMemory.forget importance：阈值应真正生效
            def t_lowlevel_forget_importance():
                _reset()
                keep = _item("重要", category="short_term", importancy=0.9)
                drop = _item("不重要", category="short_term", importancy=0.05)
                _inject([keep, drop], bucket="short_term")
                _bucket("short_term").forget("importance_based", threshold=0.1)
                ids = [m.id for m in _bucket("short_term").memories]
                assert ids == [keep.id], f"应仅遗忘低于阈值的记忆，期望剩余 [{keep.id}]，实际 {ids}"
            runner.case("[底层] BaseMemory.forget importance 阈值生效", t_lowlevel_forget_importance)

            # 6c. LongTermMemory.forget capacity：不应因缺少属性而崩溃
            def t_lowlevel_longterm_forget_capacity():
                _reset()
                _inject([_item("长期记忆一条", category="long_term")], bucket="long_term")
                info = _bucket("long_term").forget("capacity_based")
                assert isinstance(info, str), f"长期记忆 forget 应返回提示字符串，实际：{info!r}"
            runner.case("[底层] LongTermMemory.forget capacity 不崩溃", t_lowlevel_longterm_forget_capacity)

            # 6d. LongTermMemory.forget time：不应因缺少 ttl 属性而崩溃
            def t_lowlevel_longterm_forget_time():
                _reset()
                _inject([_item("长期记忆一条", category="long_term")], bucket="long_term")
                info = _bucket("long_term").forget("time_based", threshold=100)
                assert isinstance(info, str), f"长期记忆 forget 应返回提示字符串，实际：{info!r}"
            runner.case("[底层] LongTermMemory.forget time 不崩溃", t_lowlevel_longterm_forget_time)

            # ==========================================================
            # 7. 长期记忆持久化（跨会话：写盘 → 新实例重新从文件加载）
            #    这是前面所有“内存内注入”用例都没覆盖的路径，专门考验
            #    MemoryItem ↔ JSON 的序列化/反序列化，以及写盘时机。
            # ==========================================================

            # 7a. round-trip：写入 → 新实例重载，应完整还原（条目数 / 类型 / 字段 / id）。
            #     用 max_rewrite_time=0 关闭写盘节流，确保每次写入立即落盘。
            def t_persist_roundtrip():
                user = "persist_rt"
                cfg = {"max_rewrite_time": 0}
                writer = LongTermMemory(manager, user, cfg)
                writer.memories.clear()
                it1 = _item("用户的母语是中文", category="long_term", user=user, importancy=0.7)
                it2 = _item("用户在做一个 Agent 项目", category="long_term", user=user, importancy=0.9)
                writer.add(it1)
                writer.add(it2)

                # 模拟“新会话 / 新进程”：另起一个实例，从同一文件读取
                reader = LongTermMemory(manager, user, cfg)
                ids = set(it.id for it in reader.memories)
                print(f"        写入 2 条 → 新实例重载读到 ids={ids}")
                assert ids == {it1.id, it2.id}, f"新实例应读回写入的 2 条长期记忆，实际 ids={ids}"

                # uuid 字符串 id 应跨 JSON 持久化原样保留，并可据此索引
                first = reader.get(it1.id)
                assert isinstance(first, MemoryItem), f"重载后应还原为 MemoryItem，实际：{type(first).__name__}"
                assert isinstance(first.id, str), f"重载后 id 应为 str，实际：{type(first.id).__name__}"
                assert first.content == "用户的母语是中文", f"content 应一致，实际：{first.content!r}"
                assert first.importancy == 0.7, f"importancy 应一致，实际：{first.importancy!r}"
            runner.case("[持久化] 长期记忆 写盘→新实例重载 round-trip", t_persist_roundtrip)

            # 7b. 删除也应被持久化：新实例不应再看到被删除的条目
            def t_persist_remove():
                user = "persist_rm"
                cfg = {"max_rewrite_time": 0}
                writer = LongTermMemory(manager, user, cfg)
                writer.memories.clear()
                keep = _item("需要保留的记忆", category="long_term", user=user)
                drop = _item("需要删除的记忆", category="long_term", user=user)
                writer.add(keep)
                writer.add(drop)
                writer.remove(drop.id)

                reader = LongTermMemory(manager, user, cfg)
                ids = [it.id for it in reader.memories]
                print(f"        写入 2 条、删除 1 条 → 新实例重载读到 ids={ids}")
                assert ids == [keep.id], f"删除应被持久化，新实例应只剩 [{keep.id}]，实际 {ids}"
            runner.case("[持久化] 长期记忆 删除后落盘", t_persist_remove)

            # 7c. 默认配置（max_rewrite_time=30）下 add 应当真正落盘。
            #     本用例预期会暴露“写盘节流”问题：若失败，说明长期记忆在默认
            #     配置下名义“添加成功”却从未持久化，进程 / 会话重启即丢失。
            def t_persist_default_config():
                user = "persist_default"
                writer = LongTermMemory(manager, user, None)  # 默认 max_rewrite_time=30
                writer.memories.clear()
                item = _item("默认配置下添加的长期记忆", category="long_term", user=user)
                info = writer.add(item)

                reader = LongTermMemory(manager, user, None)
                ids = [m.id for m in reader.memories]
                print(f"        默认配置 add 返回：{info!r}；新实例重载读到 ids={ids}")
                assert item.id in ids, (
                    "add 报告成功但新实例读不到该记忆 → 数据未落盘。"
                    "根因：_write_persistent_memories 的节流条件 "
                    "`last_access_time - getmtime(file) < max_rewrite_time`，"
                    "本实例连续操作时这两个时间始终≈相等(差值≈0)，"
                    "默认 30s 内永远命中 return → 长期记忆从不写盘。"
                )
            runner.case("[持久化] 默认配置 add 应能持久化（揭示写盘节流问题）", t_persist_default_config)

        # ==============================================================
        # 汇总
        # ==============================================================
        ok = runner.summary()

    finally:
        # 恢复工作目录并清理临时文件
        os.chdir(_origin_cwd)
        shutil.rmtree(_tmp_dir, ignore_errors=True)
