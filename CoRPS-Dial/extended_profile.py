import random
import json
import re
from constraint import sim_PROFILE
from copy import deepcopy
from pathlib import Path
from typing import List


def label_to_profile(cluster_label: str) -> dict:
    """
    把字符串元组解析后填进 EMPTY_PROFILE
    例: "('男',55,'胸痛',['头上出冷汗','呕吐'],'平静','self','简短','清楚')"
    """
    inner = cluster_label.strip()[1:-1]          # 去掉首末括号
    parts = re.findall(r"'([^']*)'|(\[[^\]]*\])|([^,，\s\[\]（）()]+)", inner)
    flat = [g[i] for g in parts for i in range(3) if g[i]]
    if len(flat) != 8:
        raise ValueError("cluster_label 字段数量不对")

    gender, age, symptom, pos_list, emotion, mode, verbosity, clarity = flat

    profile = deepcopy(sim_PROFILE)
    profile["basic_info"]["gender"] = gender
    profile["basic_info"]["age_group"] = int(age) if age.isdigit() else age
    profile["chief_complaint"]["primary_symptom"] = symptom
    # 把字符串列表转成真列表
    profile["symptoms"]["positive"] = json.loads(pos_list.replace("'", '"'))
    profile["emotion"]["state"]["value"] = emotion
    profile["communication_style"]["verbosity"]["value"] = verbosity
    profile["communication_style"]["clarity"]["value"] = clarity
    profile["expression_ability"]["mode"] = mode

    return profile

def generate_extended_profiles(clustered_profiles, num_per_cluster=20, all_possible_symptoms=None):
    extended_profiles = []

    for cluster_label, profiles in clustered_profiles.items():
        # 1. 只解析一次，得到干净初始画像
        base = label_to_profile(cluster_label)   # dict
        extended_profiles.append(base)           # 把原始也保留

        for _ in range(num_per_cluster):
            # 2. 每次重新从 base 出发
            ep = deepcopy(base)

            # 3. 各种扰动（示例）
            if ep["basic_info"]["age_group"] != "":
                ep["basic_info"]["age_group"] += random.choice([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5])

            ep["basic_info"]["gender"] = random.choice(["男", "女"])

            k_max=3
            if ep["symptoms"]["positive"]:  # 必须有旧症状才能删
                action = random.choice(["del", "add"])
            else:
                action = "add"  # 空列表只能加

            # 2. 删除：随机 pop 1 个
            if action == "del":
                ep["symptoms"]["positive"].pop(random.randrange(len(ep["symptoms"]["positive"])))

            # 3. 增加：随机选 1~k_max 个未出现过的症状
            elif action == "add" and all_possible_symptoms:
                candidates = [s for s in all_possible_symptoms if s not in ep["symptoms"]["positive"]]
                if candidates:  # 还有可加的
                    k = random.randint(1, min(k_max, len(candidates)))
                    ep["symptoms"]["positive"].extend(random.sample(candidates, k))

            # 4. 立即保存，不再复用 ep
            extended_profiles.append(ep)

    return extended_profiles

def get_all_possible_symptoms(folder: str) -> List[str]:
    src = Path(folder)
    big_list = list({
        sym
        for file in src.glob('*.json')
        for sect in ('positive', 'negative')  # 同时扫两个 key
        for sym in json.loads(file.read_text(encoding='utf-8'))
        .get('symptoms', {}).get(sect, [])
    })

    return big_list

if __name__ == "__main__":
    all_possible_symptoms = get_all_possible_symptoms("H:/liqiyuan/experiment/mdlm-master/audio-data/model/profiles")
    # print(all_possible_symptoms)

    with open("H:/liqiyuan/experiment/mdlm-master/audio-data/model/clusters.json", "r", encoding="utf-8") as f:
        patient_profiles = json.load(f)
    print(len(patient_profiles))
    # 扩展患者画像
    extended_profiles = generate_extended_profiles(patient_profiles, num_per_cluster=20,all_possible_symptoms=all_possible_symptoms)
    print(len(extended_profiles))

    # print(extended_profiles[0])
    json.dump(extended_profiles, open("extended_profiles.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
