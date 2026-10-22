PROMPT_TEMPLATE = """你是一位专业营养师。请根据用户信息推荐今日{meal_time}菜谱。

【用户信息】
- 年龄：{age} 岁，性别：{gender}
- 职业：{job}
- 用餐时段：{meal_time}
- 目标：{goal}，目标热量：{target_calories} kcal
- 忌口：{taboos}

【输出要求】
推荐 3 道菜，每道菜严格按下面的格式输出（不要有多余内容）：

菜名：XXX
热量：XXX kcal
理由：一句话说明

菜名：XXX
热量：XXX kcal
理由：一句话说明

菜名：XXX
热量：XXX kcal
理由：一句话说明

请开始推荐：
"""


def build_prompt(profile) -> str:
    """根据用户画像构造 prompt"""
    taboos = "、".join(profile.taboos) if profile.taboos else "无"
    return PROMPT_TEMPLATE.format(
        age=profile.age,
        gender="男" if profile.gender == "male" else "女",
        job=profile.job,
        meal_time=profile.meal_time,
        goal=profile.goal,
        target_calories=profile.target_calories,
        taboos=taboos,
    )