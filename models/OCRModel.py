# -*- coding: utf-8 -*-

from pydantic import BaseModel


class Base64PostModel(BaseModel):
    base64_str: str  # base64字符串
    ocr_det: bool = True  
    ocr_cls: bool = True 
