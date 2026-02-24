from typing import List
from pydantic import BaseModel, Field

class Source(BaseModel):
    """ Schema for the Source used by the agent"""
    url: str = Field(description="URL of the source")

class AgentResponseModel(BaseModel):
    """ Schema for the Agent Response with answers and sources used"""
    answers: str = Field(description="Answer to the question")
    sources: List[Source] = Field(default_factory= list, description="Sources used to answer the question")

