from pydantic import BaseModel, Field
from typing import List, Optional


class UserProfile(BaseModel):
    """用户输入信息"""
    age: int = Field(..., ge=1, le=120, description="年龄")
    gender: str = Field(..., description="性别 male/female")
    job: str = Field(..., description="职业，如程序员/教师/工人")
    meal_time: str = Field(..., description="用餐时段：早餐/午餐/晚餐")
    target_calories: float = Field(..., gt=0, description="目标热量 kcal")
    goal: Optional[str] = Field("维持", description="目标：减脂/增肌/维持")
    taboos: Optional[List[str]] = Field(
        default_factory=list, description="忌口食材列表"
    )


class RecipeItem(BaseModel):
    """单道菜"""
    name: str
    calories: float
    reason: str


class RecommendResponse(BaseModel):
    """接口返回"""
    profile: UserProfile
    raw_text: str                      # 模型原始输出
    recipes: List[RecipeItem]          # 解析后的菜谱
    elapsed_ms: float                  # 耗时毫秒