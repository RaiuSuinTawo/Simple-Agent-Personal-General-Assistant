import os, shutil
from datetime import datetime

class Logger:
    def __init__(self, log_domain:str):
        if log_domain is None:
            raise ValueError("[Error] Logger初始化需传入一个LogDomain，确定Log日志作用域")
        log_domain = log_domain.replace(" ", "_")
        log_domain = log_domain.replace(":", "_")
        log_domain = log_domain.replace("-", "_")
        target_path = os.path.join(os.getcwd(), "logs", f".{log_domain}.txt")
        if os.path.exists(target_path):
             os.remove(target_path)
             shutil.rmtree(target_path, ignore_errors=True)
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        self.log_path = target_path

    def add(self, content:str, end="\n"):
        if content is None:
            raise ValueError("[Error] Logger记录日志时，传入内容不能为空")
        
        # print(f"add log {content}")
        with open(self.log_path, "a+", encoding="utf-8") as f:
            f.write(f"[{datetime.now()}] [{content}]" + end)

    def get_log_file_path(self):
        return self.log_path
        