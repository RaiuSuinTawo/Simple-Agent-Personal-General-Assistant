"""
初始化设置，和配置读取单例
"""

import json
import os
from rich import print as rprint

from llm_client import LLMClient
from agent import Agent

def singleton(cls):
    instances = {}

    def get_instance(*args, **kwargs):
        if cls not in instances:
            instances[cls] = cls(*args, **kwargs)
        return instances[cls]

    return get_instance


@singleton
class AgentSettings:
    def __init__(self):
        # 配置文件与本模块位于同一目录
        self.settings_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), ".settings.model.json"
        )
        with open(self.settings_path, "r", encoding="utf-8") as f:
            self.model_json_settings = json.load(f)

        self.AvailableModel = dict()
        
        self.UseModel = None

        for model_settings in self.model_json_settings["model"]:
            self.AvailableModel[model_settings["model_id"]] = {
                "base_url": model_settings["base_url"],
                "api_key": model_settings["api_key"]
            }
            
            if self.UseModel is None:
                self.UseModel = model_settings["model_id"]

        # 当前登录用户，由登录关卡（auth.login_gate）设置；
        # 作为记忆系统 / Agent 的 user 身份，未登录时为 default_user
        self.current_user = "default_user"
        self.current_agent = Agent(user=self.current_user)

    def SetCurrentUser(self, user: str) -> None:
        """设置当前登录用户身份。"""
        old_user = self.current_user
        self.current_user = user or "default_user"
        if old_user != self.current_user:
            self.current_agent = Agent(user=self.current_user)

    def ListModel(self) -> list[str]:
        return list(self.AvailableModel.keys())

    def SelectModel(self, model_id: str) -> bool:
        if model_id not in self.AvailableModel:
            rprint(f"[red][ERROR] Select Model Error! You input a WRONG model id. \nUse command [model] to list available models you can choose![/red]")
            return False
        self.UseModel = model_id
        return True

    def GetModelSettings(self, model_id:str = None) -> str:
        search_model_id = model_id or self.UseModel
        if search_model_id is None or search_model_id not in self.AvailableModel:
            rprint(f"[red][ERROR] Not Available Model {search_model_id}![/red]")
            return ""
        return self.AvailableModel[search_model_id]
    
    def SetModelSettings(self, model_id:str = None, setting_key:str = None, setting_val = None) -> bool:
        search_model_id = model_id or self.UseModel
        if search_model_id is None:
            rprint(f"[red][ERROR] Not Available Model {search_model_id}![/red]")
            return False
        
        if setting_key is None or search_model_id not in self.AvailableModel:
            rprint(f"[red][ERROR] Not Available Setting {setting_key}![/red]")
            return False
        
        self.AvailableModel[search_model_id][setting_key] = setting_val
        
        
        self.model_json_settings["model"][setting_key] = setting_val
        with open(self.settings_path, "w", encoding="utf-8") as f:
            json.dump(self.model_json_settings, f)
        
        return True
    
    def GetorAddModelClient(self, model_id:str) -> LLMClient:
        if model_id is None or model_id not in self.AvailableModel:
            return None
        
        if "instance" not in self.AvailableModel[model_id] or self.AvailableModel[model_id]["instance"] is None:
            self.AvailableModel[model_id]["instance"] = LLMClient(model_id=model_id, 
                                                                base_url=self.AvailableModel[model_id]["base_url"], 
                                                                api_key=self.AvailableModel[model_id]["api_key"],
                                                                system_prompt="You are a helpful assistant that Chat with human users.")
        return self.AvailableModel[model_id]["instance"]
    
    def GetAgent(self) -> Agent:
        return self.current_agent

if __name__ == "__main__":
    AgentSettings()

