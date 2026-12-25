# -*- coding: utf-8 -*-

from typing import List, Union
from pydantic import BaseModel

class RestfulModel(BaseModel):
    resultcode : int = 200 # 响应代码
    message: str = None # 响应信息
    data: Union[List, str] = [] # 数据
