import json
import os,glob,re,ast
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import copy

from tqdm import tqdm
import requests
# import time
from constraint import sim_FLOW,ALWAYS_MANDATORY,CHEST_MANDATORY_IF_CHEST,sim_FLOW1
# from ollama import chat

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "glm4:9b"
# OLLAMA_URL = "http://192.168.110.88:11434/api/chat"
# MODEL_NAME = "glm-4.7-flash:latest"
# MODEL_NAME = "glm-4.7-flash:q4_K_M"

@dataclass
class QualityScore:
    """质量评分数据结构"""
    relevance: float  # 相关性 (0-1)
    rationality: float  # 合理性 (0-1)
    naturalness: float  # 自然度 (0-1)
    completeness: float  # 完整性 (0-1)
    overall: float  # 综合评分 (0-1)

    def to_dict(self) -> Dict[str, float]:
        return {
            "relevance": self.relevance,
            "rationality": self.rationality,
            "naturalness": self.naturalness,
            "completeness": self.completeness,
            "overall": self.overall
        }

class Qwen3DialogEvaluator:
    def __init__(self, model_name: str=MODEL_NAME, base_url: str = OLLAMA_URL):
        self.base_url= base_url
        self.model = model_name
    def glm_generate(self, system_pro, prompt, temperature=0.1, max_tokens=4096):
        payload = {
            "model": self.model,
            "messages" : [
            {"role": "system", "content": system_pro},
            {"role": "user", "content": prompt}
            ],
            "thinking":{
                "type": "disabled",
            },
            "stream":False,
            "max_tokens": max_tokens,
            "temperature": temperature
        }
        r = requests.post(OLLAMA_URL, json=payload, timeout=120)
        r.raise_for_status()
        data = r.json()
        message = data.get("message") or data.get("choices", [{}])[0].get("message")
        if not message or "content" not in message:
            raise RuntimeError("Unexpected response from Ollama chat API")
        # print(message["content"])
        return message["content"]


    def fix_role_inconsistency(self, dialog: List[Dict[str, str]], profile: Dict[str, Any]) -> Dict[str, Any]:
        """修正对话中的角色不一致问题"""
        """
            结合 profile 快速筛查，仅对非 self 的 dialog 用模型判断角色是否正确。
            返回 {"dialog": [...], "revise_role": [...]}
            """
        mode = profile.get("expression_ability", {}).get("mode")
        dialog = [turn.copy() for turn in dialog]  # 防原数据被改
        revise_role = []  # 记录修正点
        check_idx = list(range(len(dialog)))
        lines = [f"{i}|{dialog[i]['content']}" for i in check_idx]
        lines1= [f"{i}|{dialog[i]['content']}" for i in check_idx if dialog[i]['role'] in ('患者', '家属')]

        system_pro = "你是一位医学专家，擅长分析对话内容的角色类型。只返回「索引->角色」列表，禁止解释。"
        if mode == "self":
            prompt=(
                "这是一段医患对话，请根据每句「说话内容」检查其角色为医生或者患者，返回索引->角色。\n"
                "返回格式：索引->角色\n" + "\n".join(lines)
            )
        else:
            prompt = (
            "这是一段医生与患者或家属的对话。请根据每句「说话内容」检查其角色为患者或者家属。\n"
            "严格遵守以下判定标准：\n"
            "患者：第一人称自述；\n"
            "家属：第三人称转述；\n"
            "返回格式：索引->角色\n"
            + "\n".join(lines1)
        )
        result = self.glm_generate(system_pro, prompt, temperature=0.0)
        fixes = {}
        for line in result.strip().splitlines():
            if "->" in line:
                try:
                    idx_str, role = line.split("->", 1)
                    idx = int(idx_str.strip())
                    if role.strip() in {"医生", "患者", "家属"}:
                        fixes[idx] = role.strip()
                except ValueError:
                    continue
        for idx, new_role in fixes.items():
            old_role = dialog[idx]["role"]
            if old_role != new_role:
                dialog[idx]["role"] = new_role
                revise_role.append({"index": idx, "old": old_role, "new": new_role})

        return {"dialog": dialog, "revise_role": revise_role}

    def evaluate_dialog_quality(self, dialog: List[Dict[str, str]], profile: Dict[str, Any]) -> QualityScore:
        """评估对话质量"""

        # 构建评估上下文
        dialog_text = "\n".join([f"{turn['role']}: {turn['content']}" for turn in dialog['dialog']])
        profile_text = json.dumps(profile, ensure_ascii=False, indent=2)
        if profile.get("chief_complaint", {}).get("primary_symptom", "")=="无症状":
            workflow_text = "\n".join([f"{i + 1}. {step}" for i, step in enumerate(ALWAYS_MANDATORY)])
        else:
            workflow_text= "\n".join([f"{i + 1}. {step}" for i, step in enumerate(ALWAYS_MANDATORY+CHEST_MANDATORY_IF_CHEST)])
        # print(workflow_text)
        sys="你是对话质量评估专家，请严格、客观、简洁地输出评分。"
        prompt = f"""请作为对话质量评估专家，对以下对话进行全面评估。
        客户画像:{profile_text}
        标准流程:{workflow_text}（如果患者或家属表示没有做过心电图检查，那么"心电图检查是否表现为心肌缺血"从标准流程中删除。）
        对话内容:{dialog_text}
        请从以下维度进行评分（0-1分，保留3位小数）：
        1. 相关性(Relevance): 对话内容是否与用户画像和场景相关
        2. 合理性(Rationality): 对话逻辑是否合理，回应是否恰当
        3. 自然度(Naturalness): 对话是否自然流畅，符合人类交流习惯
        4. 完整性(Completeness): 对话是否完整覆盖了必要的信息和流程
        请严格按照以下JSON格式返回评分结果：
        {{
            "relevance": 0.850,
            "rationality": 0.720,
            "naturalness": 0.900,
            "completeness": 0.650,
            "overall": 0.780
        }}
        请根据实际对话重新计算，勿直接引用示例数值，评分结果:"""


        result = self.glm_generate(sys, prompt, temperature=0.1)
        # print(result)

        try:
            # 提取JSON部分
            if '```json' in result:
                json_str = result.split('```json')[1].split('```')[0]
            else:
                json_str = result

            # scores = json.loads(json_str.strip())
            scores = {k.lower(): v for k, v in json.loads(json_str.strip()).items()}

            return QualityScore(
                relevance=float(scores.get('relevance', 0)),
                rationality=float(scores.get('rationality', 0)),
                naturalness=float(scores.get('naturalness', 0)),
                completeness=float(scores.get('completeness', 0)),
                overall=float(scores.get('overall', 0))
            )
        except:
            # 如果解析失败，返回默认评分
            return QualityScore(0.5, 0.5, 0.5, 0.5, 0.5)

    def identify_missing_workflow(self, dialog: List[Dict[str, str]], profile: Dict[str, Any]) -> Dict[str, Any]:
        """识别缺失的流程步骤"""
        chief=profile.get("chief_complaint", {}).get("primary_symptom", "")
        is_asymptomatic = chief == "无症状"

        # 1. 收集所有「应该出现」的子项
        required = []
        for group, items in sim_FLOW1:
            for it in items:
                # 无症状豁免症状类
                if is_asymptomatic and it in CHEST_MANDATORY_IF_CHEST:
                    continue
                required.append(it)

        # dialog_text = " ".join([t["content"] for t in dialog['dialog']])
        ecg_ask = re.compile(r'是否(进行|做过|完成)过?心电图检查')
        neg = re.compile(r'没(有|做|做过)|未(做|检查)|并无|从未|还没')

        for i, turn in enumerate(dialog['dialog']):
            if ecg_ask.search(turn['content']):
                nxt = dialog['dialog'][i + 1]['content'] if i + 1 < len(dialog['dialog']) else ''
                if neg.search(nxt):  # 只看这一句
                    required = [it for it in required if it != "心电图检查是否表现为心肌缺血"]
                break

        # print(required)
        # print(type(required))
        # 4. 命中检测
        sys = "你是一个流程分析专家，擅长识别对话中的流程步骤。"
        # 1. 给医生每句话编号
        doc_turns = [(i, turn['content']) for i, turn in enumerate(dialog['dialog']) if turn['role'] == '医生']

        # 2. 展开标准流程
        all_items = [item for step_name, items in sim_FLOW1 for item in items]

        # 3. 构造带编号的对话文本
        doctor_text_with_idx = '\n'.join([f"{idx}|{text}" for idx, text in doc_turns])
        prompt = f"""请分析对话中是否包含了标准流程的步骤。
        标准流程:{all_items}
        对话内容：
        {doctor_text_with_idx}
        
        要求：
        - 如果某句内容命中某个标准流程步骤，请返回一个二元组：(步骤名, 该句序号)；
        - 一个步骤可以被多句话命中，一句话也可以命中多个步骤；
        - 请从对话里提取已出现的标准流程步骤，**仅**返回一个 Python 列表，不要任何解释、引号或 Markdown。
        示例返回格式：
        [("步骤1", 0), ("步骤2", 2)]
        """

        result = self.glm_generate(sys, prompt, temperature=0.0)
        # print(result)
        seen_idx = set()
        filtered = []
        for step, idx in ast.literal_eval(result) :
            if idx not in seen_idx:
                filtered.append((step, idx))
                seen_idx.add(idx)
        # 再按 idx 排序
        filtered.sort(key=lambda x: x[1])

        # print(type(result))
        set1=set(required)
        set2 = {step for step, _ in filtered}

        missing_steps = list(set1 - set2)
        over_steps = list(set2 - set1)

        new_dialog = copy.deepcopy(dialog['dialog'])

        if not missing_steps and not over_steps:
            # 既不缺也不多余，原样返回
            return {"missing_steps": [], "over_steps": [], "second_dialog": new_dialog}
        else:
            question, answer = {}, {}
            if missing_steps:  # 只有缺才生成
                role = "患者本人" if profile["expression_ability"]["mode"] == "self" else "患者家属"
                for i in missing_steps:
                    question[i] = self.glm_generate(
                        "你是一名门诊医生，正在进行规范问诊。",
                        f"【当前需要询问的信息】{i}，要求：- 只问当前这一个信息- 一句话- 不要给建议，不要诊断- 语气保持专业且通俗易懂，根据患者情绪适当调整语气请输出医生的自然提问。",
                        temperature=0.2
                    )
                    answer[i] = self.glm_generate(
                        f"你正在扮演{role}，回答医生的问题",
                        f"【患者画像】{profile}规则：- 回答要符合画像- 如果风格是“简短”，尽量简洁- 如果表达风格为“啰嗦”，可以详细描述- 情绪波动可以影响回答的长度和细节- 不要主动提供未被询问的信息- 不使用医学术语【医生提问】{question[i]}，请输出患者的自然回答。",
                        temperature=0.2
                    )
            if over_steps:
                # over_steps 里的步骤对应的整句都要删掉
                bad_doc_idx = {idx for step, idx in filtered if step in over_steps}

                del_idx = set()
                for d_idx in bad_doc_idx:
                    del_idx.add(d_idx)  # 医生句
                    if d_idx + 1 < len(dialog['dialog']):  # 紧跟的回答
                        del_idx.add(d_idx + 1)
                # -------------- 6. 先删 --------------
                new_dialog = [turn for i, turn in enumerate(new_dialog) if i not in del_idx]


            if missing_steps:
                # 7.1 建立「步骤 → 标准位置」映射，位置 = 在 required 里的下标
                step2pos = {step: i for i, step in enumerate(required)}

                # 7.2 收集当前仍存在的医生句，并记录它们对应的步骤（用关键词简单包含即可）
                remain_step_idx = []
                kw2step = {kw: step for step in required for kw in [step]}  # 这里关键词就是步骤名本身
                for i, t in enumerate(new_dialog):
                    if t['role'] == '医生':
                        for kw, st in kw2step.items():
                            if kw in t['content']:
                                remain_step_idx.append((st, i))
                                break

                # 7.3 对每一个缺失步骤，找到“上一根锚”——即标准流程里离它最近且已存在的前驱步骤
                # 7.3 最终版：把缺失步骤插在「最近前驱步骤」之后
                insert_plan = []  # [(insert_idx, step), ...]
                for miss in missing_steps:
                    miss_pos = step2pos[miss]  # 标准流程序号
                    # 找已存在且序号 < miss_pos 的最大序号
                    candidates = [(step2pos[st], st, i) for st, i in remain_step_idx if step2pos[st] < miss_pos]
                    if not candidates:
                        # 没有前驱：插到第一个医生句之前
                        insert_point = 0
                    else:
                        # 取最近前驱医生句索引
                        anchor = max(candidates, key=lambda x: x[0])[2]
                        # 关键：插到锚点医生句的“下一句之后”
                        insert_point = anchor + 1
                        # 如果锚点后面是患者句，也一起跳过（可选）
                        if insert_point < len(new_dialog) and new_dialog[insert_point]['role'] != '医生':
                            insert_point += 1

                    insert_plan.append((insert_point, miss))

                # 7.4 仍按倒序插入，避免索引漂移
                insert_plan.sort(key=lambda x: x[0], reverse=True)
                for at, step in insert_plan:
                    q = question[step]
                    a = answer[step]
                    new_dialog.insert(at, {"role": "患者", "content": a})  # 先插患者
                    new_dialog.insert(at, {"role": "医生", "content": q})  # 再插医生

            # dialog['dialog'] = new_dialog

        return {
            "missing_steps": missing_steps,
            "over_steps": over_steps,
            "second_dialog": new_dialog
        }

    def identify_optimizable_issues(self, dialog: List[Dict[str, str]],
                                    profile: Dict[str, Any]) -> Dict[str, Any]:
        """
        think 重生成（检索含 'think' 的 content，进行替换）
        """
        current_dialog = [turn.copy() for turn in dialog]  # 工作副本
        new_dialog = []
        for i, turn in enumerate(current_dialog):
            content = turn["content"]
            if turn["role"] in ("患者", "家属") and "think" in content.lower():
                # 找到上一句医生问题
                prev_question = current_dialog[i-1]["content"]
                prompt = f"""
                        上一个医生问题：{prev_question}
                        画像表达风格：{json.dumps(profile.get("communication_style", {}), ensure_ascii=False)}
    
                        请重写回答：
                        - 根据医生问题扮演{turn["role"]}角色重写回答
                        - 保留核心事实，语言自然、符合角色口吻。
                        只返回重写后的回答文本，不要加任何说明
                        """
                new_content = self.glm_generate("你是回答精简专家，只返回纯文本", prompt, temperature=0.1).strip()
                turn["content"] = new_content
                new_dialog.append(turn)
            else:
                new_dialog.append(turn)

        return {
            "third_dialog": new_dialog
        }

    def polish_dialog(self, dialog: List[Dict[str, str]], profile: Dict[str, Any]) -> List[Dict[str, str]]:
        """
        最终对话抛光函数：
        1. 先用正则进行确定性清洗（去括号、标点粗修）
        2. 再用 GLM 进行画像级自然化（语气、表达符合 profile）
        3. 兜底机制：任何步骤失败都尽量保留原意
        """
        # 拷贝一份，避免修改原始输入
        polished = [turn.copy() for turn in dialog]

        # Step 1: 正则粗清洗（去括号 + 标点规范化）
        for turn in polished:
            content = turn["content"].strip()
            if not content:
                continue

            # 去括号及其内部（支持多种括号，保留与症状相关的内容需 GLM 判断）
            content = re.sub(r'\s*[\(\[{\（【《〈][^）】》〉\)\]\}]*[\)\]\}\）】》〉]\s*', '', content)
            content = re.sub(r'[\(\[{\（【《〈〉】\}\)\]]', '', content)  # 清理残留孤立括号

            # 标点粗修
            content = re.sub(r'([。！？,:;])(\S)', r'\1 \2', content)  # 标点后加空格
            content = re.sub(r'\s+([。！？,:;])', r'\1', content)  # 标点前去空格
            content = re.sub(r'([。！？])(?!\s|$)', r'\1 ', content)  # 句末加空格
            content = re.sub(r'，+', '，', content)  # 合并连续逗号
            content = re.sub(r'、+', '、', content)
            content = content.strip()

            turn["content"] = content

        # Step 2: 准备 GLM 输入（使用已粗洗的内容）
        dialog_txt = '\n'.join([f"{i}|{t['role']}|{t['content']}" for i, t in enumerate(polished)])

        all_items = [item for step_name, items in sim_FLOW for item in items]

        sys_prompt = "你是医疗对话抛光专家，仅返回严格 JSON，不要添加任何多余文字或解释。"
        user_prompt = f"""任务（严格按顺序执行，共两步）：
        【第 1 步：整体检查】
        1. 角色正确性：每句角色只能是“医生”或“患者”或“家属”，不得出现其它角色，并检查语句内容是否符合角色,一般是医生提问，患者/家属回答。
        2. 画像符合度：患者/家属的回答（情绪{profile.get("emotion")}和沟通方式{profile.get("communication_style")}）必须与患者画像一致。
        3. 重复提问：医生不得就同一流程步骤反复询问；若发现重复，**除第一次外，其余对应位置在抛光阶段请置为空字符串""**，不要删除整行。
        4. 流程相对顺序：保持{all_items}中的大顺序，允许部分步骤缺失，但**已出现的步骤相对顺序不得颠倒**；若发现颠倒，在抛光阶段调整对话顺序，使相对顺序正确。
        5. 医学事实守恒：不得增加、删除、修改任何症状、体征、检查结果、诊断、用药等医学事实。
        
        【第 2 步：抛光表达】
        在完成第 1 步检查后，对通过检查的对话进行如下抛光：
        - 删除所有与医学无关的括号及内部内容（保留必要医学描述）。
        - 修正标点：补齐句号/问号、统一中文标点、去掉多余逗号/顿号/空格等标点符号。
        - 结合患者画像{profile}自然化表达，保持真实口语。
        - 依旧不得改动任何医学事实。
    
        输入对话（格式：索引|角色|内容）：
        {dialog_txt}
    
        输出 JSON（必须与输入相同的顺序、条数、角色）：
        {{
          "polished_texts": [
            "第0句抛光后内容",
            "第1句抛光后内容", 
            ...
          ]
        }}
        注意：
        - 若第 1 步检查发现错误，请先在心里修正（去重/调序），再用修正后的内容执行第 2 步抛光。
        - 最终返回的 JSON 必须与输入逐条对应，不得增减条数。"""

        result = self.glm_generate(sys_prompt, user_prompt, temperature=0.1, max_tokens=2000)
        try:
            if '```json' in result:
                result = result.split('```json')[1].split('```')[0]
            opt = json.loads(result.strip())
        except Exception:
            opt={"polished_texts": []}

        polished_texts = opt.get("polished_texts", [])

        # # Step 4: 应用
        for i, turn in enumerate(polished):
            if i < len(polished_texts):
                turn["content"] = polished_texts[i].strip()
            if turn["role"] == "医生" and not turn["content"]:
                if i + 1 < len(polished) and polished[i + 1]["role"] in ("患者", "家属"):
                    polished[i + 1]["content"] = ""

        polished=[t for t in polished if t['content'].strip()]

        return polished

    def process_single_dialog(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """处理单个对话数据"""

        dialog = data.get('dialog', [])
        profile = data.get('profile', {})

        if not dialog:
            return data
        # 5. 构建结果
        result = data.copy()
        final_result = {}

        print("正在修正角色不一致问题...")
        # 1. 修正角色不一致
        fixed_dialog = self.fix_role_inconsistency(dialog, profile)
        # print(fixed_dialog)
        # print(type(fixed_dialog))
        print("正在评估对话质量...")
        # 2. 评估对话质量
        quality_score = self.evaluate_dialog_quality(fixed_dialog, profile)
        print(quality_score)

        print("正在识别缺失流程-删多余补缺...")
        # 3. 识别缺失的流程
        process_result = self.identify_missing_workflow(fixed_dialog,profile)

        # 4. 识别需要优化的问题
        if any("think" in t["content"].lower() for t in process_result['second_dialog']):
            print("正在识别think问题...")
            opt_result = self.identify_optimizable_issues(process_result['second_dialog'], profile)
            final_result['third_dialog'] = opt_result['third_dialog']
            # print("正在抛光think...")
            # final_dialog = self.polish_dialog(opt_result['third_dialog'], profile)
        # else:
            # print("正在抛光...")
            # final_dialog=self.polish_dialog(process_result['second_dialog'],profile)
        # print("再次校验角色不一致问题...")
        # # 1. 修正角色不一致
        # final_fixed_dialog = self.fix_role_inconsistency(final_dialog, profile)


        # new_quality_score = self.evaluate_dialog_quality(final_dialog, profile)
        # print(new_quality_score)

        # 5. 构建结果
        # result = data.copy()
        # final_result={}
        final_result['filename']=result['filename']
        final_result['profile'] = result['profile']
        final_result['dialog'] = fixed_dialog
        final_result['old_line_count'] = result['line_count']
        final_result['old_quality_flag'] = result['quality_flag']

        # result['dialog'] = fixed_dialog
        final_result['quality_score'] = quality_score.to_dict()
        final_result['missing_mandatory'] = process_result['missing_steps']
        final_result['over_mandatory'] = process_result['over_steps']
        final_result['second_dialog']=process_result['second_dialog']
        # final_result['third_dialog']=opt_result['third_dialog']

        # final_result['final_dialog']=final_dialog
        # final_result['final_fixed_dialog'] = final_fixed_dialog
        # final_result['final_quality_score']=new_quality_score.to_dict()

        return final_result


    def process_directory(self, input_dir: str, output_dir: str):
        """批量处理目录下全部 json"""
        os.makedirs(output_dir, exist_ok=True)
        json_files = glob.glob(os.path.join(input_dir, "**", "*.json"), recursive=True)
        if not json_files:
            print("目录下未找到 json 文件"); return
        for jfile in tqdm(json_files, desc="处理文件"):
            print(f"\n>>> {jfile}")
            out_name = 'eval_' + os.path.basename(jfile)
            out_path = os.path.join(output_dir, out_name)
            if os.path.isfile(os.path.join(output_dir, out_name)):
                continue
            else:
                with open(jfile, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                result=self.process_single_dialog(data)
                # print(result)
                # out_name = 'eval_' + os.path.basename(jfile)
                # out_path = os.path.join(output_dir, out_name)
                with open(out_path, 'w', encoding='utf-8') as f:
                    json.dump(result, f, ensure_ascii=False, indent=2)
        print("✅ 全部处理完成！")

# 使用示例
def main():
    # 创建评估器
    evaluator = Qwen3DialogEvaluator(base_url=OLLAMA_URL)

    # 输入输出文件路径
    input_file = "dialogues_json_clean"
    # input_file="output_glm"
    output_file = "output_evaluated"

    # 处理文件
    evaluator.process_directory(input_file, output_file)


if __name__ == "__main__":
    main()