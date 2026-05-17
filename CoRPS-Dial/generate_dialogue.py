import random
import json
import re
import requests
from constraint import sim_FLOW

OLLAMA_URL = "http://192.168.110.88:11434/api/chat"
MODEL_NAME = "qwen3:32b"

def qwen_generate(prompt, temperature=0.2, max_tokens=1024):
    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens
        }
    }
    r = requests.post(OLLAMA_URL, json=payload, timeout=120)
    r.raise_for_status()
    data = r.json()
    message = data.get("message") or data.get("choices", [{}])[0].get("message")
    if not message or "content" not in message:
        raise RuntimeError("Unexpected response from Ollama chat API")
    # print(message["content"])
    return message["content"]

class DoctorAgent:
    def ask(self, step_name, item, known_info):
        no_symptom_patterns = [
            r"没有\s*(?:症状|不舒服|痛|不适|任何问题)",  # 包括没有症状、不舒服、痛、不适等
            r"感觉\s*很好",  # 表示没有问题或不适
            r"没有问题",  # 直接表达没有问题
            r"一切正常",  # 表示没有症状
            r"没什么症状",  # 显式表达没有症状
            r"没什么不舒服",  # 显式表达没有不舒服
        ]
        # 跳过不必要的提问，基于已知信息
        if step_name == "主诉" and any(re.search(pattern, known_info.get(item, ''), re.IGNORECASE) for pattern in no_symptom_patterns):
            # 直接跳转到现病史阶段
            next_step = "现病史"
            next_item = ["伴随症状", "是否有压痛"]
            return self.ask(next_step, next_item, known_info)  # 调用ask方法进入下一阶段

        # 如果诊疗经过中没有心电图检查，跳过“是否心肌缺血”这一问题
        if step_name == "诊疗经过":
            if "是否进行心电图检查" in item:
                # 询问是否做过心电图检查
                prompt = "请问您是否进行过心电图检查？"
                return prompt  # 询问是否做过心电图

        # 如果已经问过心电图检查，且回答为"没有做过"时，跳过心肌缺血问题
        if "心电图检查" in known_info and known_info["心电图检查"] == ("没有做过" or "没有"):
            # 跳过心肌缺血的提问，继续询问下一个问题
            if "是否心肌缺血" in item:
                return "由于您没有做过心电图检查，暂时不询问是否心肌缺血，继续下一个问题。"

        prompt = f"""你是一名门诊医生，正在进行规范问诊。【当前步骤】{step_name}【需要询问的信息】{item}【已获取信息】{known_info}要求：
- 只问当前这一个信息
- 一句话
- 不要给建议，不要诊断
- 语气保持专业且通俗易懂，根据患者情绪适当调整语气
请输出医生的自然提问。
"""
        # return glm_generate(prompt)
        return qwen_generate(prompt)


class PatientAgent:
    def answer(self, question, profile):
        role = "患者本人" if profile["expression_ability"]["mode"] == "self" else "患者家属"
        prompt = f"""你正在扮演{role}，回答医生的问题。
【患者画像】{profile}
规则：
- 回答要符合画像
- 如果风格是“简短”，尽量简洁
- 如果表达风格为“啰嗦”，可以详细描述
- 情绪波动可以影响回答的长度和细节
- 不要主动提供未被询问的信息
- 不使用医学术语
【医生提问】
{question}
请输出患者的自然回答。
"""
        # return glm_generate(prompt)
        return qwen_generate(prompt)

def simulate_one_dialogue(profile):
    doctor = DoctorAgent()
    patient = PatientAgent()

    dialog = []
    known_info = {}
    # print(profile)
    # batch一个
    # 扰动患者的情绪状态

    emotion = random.choice(profile["emotion"]["state"]["value"]) if isinstance(profile["emotion"]["state"]["value"],list) else profile["emotion"]["state"]["value"]
    profile["emotion"]["state"]["value"] = emotion

    # 扰动患者的表达能力
    expression_mode = profile["expression_ability"]["mode"]
    if expression_mode == "family":
        profile["communication_style"]["verbosity"]["value"] = random.choice(["简短", "适中"])  # 家属代答时回答较简略
        profile["communication_style"]["clarity"]["value"] = random.choice(["清楚", "一般"])
    else:
        profile["communication_style"]["verbosity"]["value"] = random.choice(["简短", "适中", "啰嗦"])  # 混合模式
        profile["communication_style"]["clarity"]["value"] = random.choice(["清楚", "一般","含糊"])

    # batch一个
    print(profile)
    for step_name, items in sim_FLOW:
        for item in items:
            q = doctor.ask(step_name, item, known_info)
            a = patient.answer(q, profile)

            dialog.append(("医生", q))
            dialog.append(("患者", a))

            known_info[item] = a

    return dialog

def save_txt(p,dialog):
    with open(p, "w", encoding="utf-8") as f:
        for role, text in dialog:
            f.write(f"{role}：{text}\n")

def generate_dialogues_from_extended_profiles(extended_profiles, num_per_profile=20):
    all_dialogs = []

    for iter, profile in enumerate(extended_profiles):
        for idx in range(num_per_profile):
            dialog = simulate_one_dialogue(profile)

            all_dialogs.append(dialog)
            save_txt("output_split_11/dialogue_"+str(iter)+"_"+ str(idx) + ".txt", dialog)
            print("一次对话完成！！！\n")


    return all_dialogs


if __name__ == "__main__":

    with open("H:/liqiyuan/experiment/mdlm-master/audio-data/model/split/profiles500_11.json", "r", encoding="utf-8") as f:
        extended_profiles = json.load(f)
    print(len(extended_profiles))
    # extended_profiles=extended_profiles[47:48]
    # print(extended_profiles)
    # extended_profiles=[{"basic_info": {"gender": "男", "age_group": 56}, "chief_complaint": {"primary_symptom": "胸痛"},
    #   "symptoms": {"positive": ["头上出冷汗", "呕吐", "睡眠不好", "起夜频繁"]},
    #   "emotion": {"state": {"value": ["平静", "担心"]}},
    #   "communication_style": {"verbosity": {"value": "简短"}, "clarity": {"value": "清楚"}},
    #   "expression_ability": {"mode": "self"}},
    #  {"basic_info": {"gender": "男", "age_group": 71}, "chief_complaint": {"primary_symptom": "无症状"},
    #   "symptoms": {"positive": ["心肌缺血", "心跳很快"]}, "emotion": {"state": {"value": ["平静", "烦躁"]}},
    #   "communication_style": {"verbosity": {"value": "适中"}, "clarity": {"value": "清楚"}},
    #   "expression_ability": {"mode": "self"}}]

    # 生成对话数据
    dialogues = generate_dialogues_from_extended_profiles(extended_profiles, num_per_profile=1)

    print(f"生成对话数：{len(dialogues)}")
    # print(dialogues)
    # print(dialogues[:5])  # 输出前5条对话数据

