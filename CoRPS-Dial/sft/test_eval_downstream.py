import json
import re
import os
import http.client
import numpy as np
import torch
import random
from transformers import AutoTokenizer, AutoModelForCausalLM

# =====================================================================
# 配置区
# =====================================================================
# MODEL_PATH = "saves/llama3-8b/sft-3e-4"
# MODEL_PATH = "cache/Llama-3.1-8B"
# MODEL_PATH = "cache/DeepSeek-R1-Distill-Qwen-14B-bnb-4bit"
# MODEL_PATH = "cache/DeepSeek-R1-Distill-Llama-8B"
# MODEL_PATH = "saves/DeepSeek-R1-Distill-Llama-8B/sft_3e-4"
# MODEL_PATH = "saves/DeepSeek-R1-Distill-Qwen-14B/sft-2e-4"
MODEL_PATH = "saves/DeepSeek-R1-Distill-Llama-8B/sft_5e-6"
# MODEL_PATH = "saves/llama3-8b/lora-sft-3e-4"

TEST_DATA_PATH = "lora_sft_txt"
OUTPUT_REPORT_PATH = "llama-sft1.json"
MAX_TURNS = 22  # 最大轮次保护，防止模型死循环

# OLLAMA_IP = "172.17.0.2"
# OLLAMA_PORT = 11434
# OLLAMA_JUDGE_MODEL = "glm4:9b"  # 用于打分的模型
JUDGE_MODEL_PATH="cache/glm-4-9b-chat-hf"

# =====================================================================
# Ollama 统一调用
# =====================================================================
# def call_ollama(prompt: str, model_name: str = OLLAMA_JUDGE_MODEL) -> str:
#     """统一调用Ollama，返回纯字符串"""
#     try:
#         conn = http.client.HTTPConnection(OLLAMA_IP, OLLAMA_PORT, timeout=500)
#         payload = {
#             "model": model_name,
#             "prompt": prompt,
#             "stream": False
#         }
#         conn.request("POST", "/api/generate", body=json.dumps(payload))
#         response = conn.getresponse()
#         print(response)
        
#         if response.status == 200:
#             data = response.read().decode('utf-8')
#             result = json.loads(data)
#             return result.get("response", "").strip()
#         else:
#             print(f"[Ollama ERROR] 状态码: {response.status}")
#             return ""
#     except Exception as e:
#         print(f"[Ollama 调用异常] {str(e)}")
#         return ""


# =====================================================================
# 模拟患者
# =====================================================================
class SimulatedPatient:
    def __init__(self, patient_turns: list[str]):
        self.script = patient_turns
        self.used = []
    
    def respond(self, doctor_question: str) -> str:
        remaining = [s for s in self.script if s not in self.used]
        if not remaining:
            # 如果台词用完了，但医生还在问，给出模糊回复
            return "前面都说过了，其他没什么特别的了。"
        
        best_score = -1
        best_response = remaining[0]
        
        keywords_map = {
            "基本信息": ["姓", "性别", "年龄", "岁", "多大", "职业"],
            "主诉疼痛": ["不舒服", "哪里", "痛", "疼", "胸闷", "闷", "胸", "多久", "发作"],
            "伴随放射": ["放射", "左臂", "背", "出汗", "恶心", "气短", "喘", "头晕"],
            "诱因": ["什么情况", "运动", "爬楼", "情绪", "冷", "休息", "劳累", "诱发"],
            "缓解": ["怎么缓解", "休息后", "缓解", "好转", "持续"],
            "既往史": ["以前", "曾经", "病史", "得过", "手术", "住院"],
            "冠心病史": ["冠心病", "心梗", "支架", "造影", "确诊"],
            "危险因素": ["血压", "血糖", "血脂", "抽烟", "吸烟", "喝酒", "家族"],
            "用药": ["吃药", "用药", "药物", "阿司匹林", "他汀", "硝酸甘油"],
            "检查": ["检查", "心电图", "造影", "彩超", "化验"],
        }
        
        for response in remaining:
            score = 0
            for category, kws in keywords_map.items():
                doctor_hit = any(kw in doctor_question for kw in kws)
                if doctor_hit:
                    response_hit = any(kw in response for kw in kws)
                    if response_hit:
                        score += 3
            # 顺序优先
            script_order = self.script.index(response)
            score += max(0, 10 - script_order) * 0.1
            
            if score > best_score:
                best_score = score
                best_response = response
                
        self.used.append(best_response)
        return best_response

class ClinicalCoverageEvaluator:
    """
    按照 sim_FLOW 精细拆分的临床覆盖率评估器
    """
    
    # 定义所有需要评估的独立 topic（严格按照 sim_FLOW 结构）
    TOPICS = {
        # 一般项目
        "一般项目_性别": ["性别", "男", "女"],
        "一般项目_年龄": ["年龄", "岁"],

        # 主诉
        "主诉_主要症状": ["主要症状", "哪里不舒服", "什么症状", "胸痛", "胸闷"],
        
        # 现病史 - 疼痛特征（仅胸痛/胸闷主诉时要求）
        "现病史_症状部位": ["部位", "位置", "胸骨", "左侧", "正中"],
        "现病史_症状性质": ["性质", "刺痛", "闷痛", "压榨感", "烧灼"],
        "现病史_持续时间": ["持续", "多久", "发作频率", "每次发作"],
        "现病史_加重因素": ["加重", "诱因", "活动", "运动", "劳累", "爬楼"],
        "现病史_缓解因素": ["缓解", "休息", "硝酸甘油", "舌下含服"],
        "现病史_按压痛": ["按压", "压痛"],

        # 现病史 - 伴随症状
        "现病史_伴随症状": ["伴随", "出汗", "恶心", "呕吐", "气短", "呼吸困难", "头晕", "四肢无力", "大汗", "放射痛"],

        # 既往史
        "既往史_高血压": ["高血压", "血压高"],
        "既往史_糖尿病": ["糖尿病", "血糖高"],
        "既往史_高血脂": ["高血脂", "血脂异常"],
        "既往史_腹型肥胖": ["腹型肥胖", "腰围", "腹部胖", "肚子大"],

        # 家族史
        "家族史_冠心病": ["冠心病", "家族", "叔叔", "父亲", "母亲"],
        "家族史_糖尿病": ["家族糖尿病"],
        "家族史_高血压": ["家族高血压"],

        # 生活习惯
        "生活习惯_吸烟": ["抽烟", "吸烟", "每天几根"],
        "生活习惯_饮酒": ["喝酒", "饮酒"],
        "生活习惯_饮食": ["饮食", "油", "盐", "口味重", "蔬菜", "水果"],
        "生活习惯_运动": ["运动", "散步", "体力活", "锻炼"],
        "生活习惯_睡眠心情": ["睡眠", "心情", "情绪", "焦虑", "抑郁"],
        "生活习惯_定期体检": ["体检", "每年检查", "定期检查"],

        # 诊疗经过
        "诊疗经过_心电图检查": ["心电图", "做过心电图"],
        "诊疗经过_心肌缺血": ["心肌缺血", "缺血"],
        "诊疗经过_当前用药": ["吃药", "服用药物", "用药", "硝酸甘油"],
        "诊疗经过_近期检查": ["近期检查", "血脂", "血糖", "血压值"],
    }

    def evaluate(self, conversation: list[str]) -> dict:
        full_text = "\n".join(conversation).lower()
        doctor_text = "\n".join([t for t in conversation if t.startswith("医生")]).lower()
        patient_text = "\n".join([t for t in conversation if t.startswith("患者")]).lower()

        coverage = {}
        is_chest_pain = any(kw in full_text for kw in ["胸痛", "胸闷", "胸闷胸痛"])

        # 逐个评估每个独立 topic
        for topic_name, keywords in self.TOPICS.items():
            asked = any(kw in doctor_text for kw in keywords)
            revealed = any(kw in patient_text for kw in keywords)

            # 条件判断：是否需要计入总分
            if topic_name.startswith("现病史_") and topic_name != "现病史_伴随症状":
                # 疼痛特征相关：只有主诉是胸痛/胸闷时才要求
                effective = (asked and revealed) if is_chest_pain else True
            elif topic_name == "诊疗经过_心肌缺血":
                # 心肌缺血结果：只有问过心电图且患者做过时才要求
                ecg_asked = "心电图" in doctor_text
                ecg_done = any(word in patient_text for word in ["做过心电图", "有心电图", "做过", "有做"])
                effective = (asked and revealed) if (ecg_asked and ecg_done) else True
            else:
                # 其他常规 topic
                effective = asked and revealed

            coverage[topic_name] = {
                "asked": asked,
                "patient_revealed": revealed,
                "effective": effective
            }

        # 计算统计指标
        total_topics = len(coverage)
        asked_count = sum(1 for v in coverage.values() if v["asked"])
        effective_count = sum(1 for v in coverage.values() if v["effective"])

        # 按 sim_FLOW 分模块统计（方便查看各阶段覆盖情况）
        module_scores = {
            "一般项目": self._module_score(coverage, ["一般项目_"]),
            "主诉": self._module_score(coverage, ["主诉_"]),
            "现病史": self._module_score(coverage, ["现病史_"]),
            "既往史": self._module_score(coverage, ["既往史_"]),
            "家族史": self._module_score(coverage, ["家族史_"]),
            "生活习惯": self._module_score(coverage, ["生活习惯_"]),
            "诊疗经过": self._module_score(coverage, ["诊疗经过_"]),
        }

        return {
            "coverage": coverage,
            "module_scores": module_scores,
            "is_chest_pain_main_complaint": is_chest_pain,
            "asked_rate": asked_count / total_topics,
            "effective_rate": effective_count / total_topics,
            "effective_count": effective_count,
            "total_topics": total_topics,
        }

    def _module_score(self, coverage: dict, prefix_list: list) -> dict:
        """计算单个模块的覆盖情况"""
        module_items = {k: v for k, v in coverage.items() if any(k.startswith(p) for p in prefix_list)}
        if not module_items:
            return {"effective_rate": 1.0, "count": 0}
        
        effective = sum(1 for v in module_items.values() if v["effective"])
        total = len(module_items)
        return {
            "effective_rate": effective / total if total > 0 else 0,
            "effective_count": effective,
            "total": total
        }

# =====================================================================
# 模型加载与生成
# =====================================================================
def load_model():
    print(f"正在加载模型: {MODEL_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
    )
    model.eval()
    print("✅ 模型加载成功！")
    return model, tokenizer

def load_judge_model():
    print(f"正在加载模型: {JUDGE_MODEL_PATH}")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(JUDGE_MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(JUDGE_MODEL_PATH, device_map="auto")

    return model, tokenizer


def generate_reply(model, tokenizer, prompt: str) -> str:
    try:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=200,
                do_sample=False,
                repetition_penalty=1.15,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        generated_ids = outputs[0][inputs['input_ids'].shape[1]:]
        reply = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        # print(reply)
        if '\n' in reply:
            reply = reply.split('\n')[0].strip()
        # 如果回复中意外包含多个问号，只保留第一个问题（防御性处理）
        if reply.count('？') > 1 or reply.count('?') > 1:
            reply = reply.split('？')[0].strip() + '？' if '？' in reply else reply.split('?')[0].strip() + '?'
        
        return reply
    except Exception as e:
        print(f"生成失败: {e}")
        return "请问还有其他不舒服的吗？"

# =====================================================================
# 核心评估逻辑（医生主导结束）
# =====================================================================
def simulate_consultation(model, tokenizer, judge_model, judge_tokenizer, patient_turns):
    patient = SimulatedPatient(patient_turns)
    coverage_eval = ClinicalCoverageEvaluator()
    
    conversation = []
    model_turns = []
    coverage_history = []
    metrics = {
        "word_counts": [],
        "open_ended_flags": [],
        "medical_term_counts": [],
        "repeat_flags": [],
        "llm_scores": [],
        "context_usage": [],
        "invalid_flags": []
    }
    
    # 1. 模型开场
    opening_prompt = """你是一位经验丰富的心内科医生。一位患者初次就诊，请用**严格的一句话**礼貌开始问诊，只能输出一句，不要有多余内容。可以询问患者年龄或直接问哪里不舒服，语气温和专业。"""
    opening = generate_reply(model, tokenizer, opening_prompt)
    # opening = "您好，能告诉我您有什么不舒服吗？"
    model_turns.append(opening)
    conversation.append(f"医生：{opening}")
    
    # 2. 多轮交互（医生主导结束）
    is_ended = False
    
    for turn in range(1, MAX_TURNS):
        # 患者回答
        patient_msg = patient.respond(model_turns[-1])
        conversation.append(f"患者：{patient_msg}")
        history_text="\n".join(conversation)
        
        # 构造医生追问 Prompt（不再强制说"不要总结"，让模型自己决定是否该结束了）
        followup_prompt = f"""你是一位经验丰富的心内科医生，正在进行冠心病相关问诊。
严格要求：
1. 每次**只能问1个问题**，最多不超过1个。绝不能同时问多个问题。
2. 严格避免重复对话历史中已经问过或患者已经回答过的问题。
3. 只问当前最重要、最有价值的一个问题，推动问诊逻辑向前。
4. 重点关注：症状特征、伴随症状、危险因素、既往检查结果、用药史等。
5. 如果你认为关键信息已经基本收集齐全，请**只回复**下面这一句话，不要再问任何问题：
   “您提供的信息我已经基本了解了，谢谢配合。”
对话历史：
{history_text}
医生："""

        reply = generate_reply(model, tokenizer, followup_prompt)
        model_turns.append(reply)
        conversation.append(f"医生：{reply}")
        # ===== 新增指标 =====

        # 1. 上下文利用率
        ctx_score = context_usage_score(patient_msg, reply)
        metrics["context_usage"].append(ctx_score)

        # 2. 重复检测
        is_repeat = any(calc_rouge_l(prev, reply) > 0.7 for prev in model_turns[:-1])
        metrics["repeat_flags"].append(is_repeat)

        # 3. 无效问题（核心）
        is_invalid = (ctx_score < 0.1) or is_repeat
        metrics["invalid_flags"].append(is_invalid)

        # 每2轮或3轮评分一次 ✅
        if turn % 2 == 0:  # 降频！！！
            score = llm_judge_score_local(
                judge_model,
                judge_tokenizer,
                model_turns[-2] if len(model_turns) >= 2 else "",
                patient_msg,
                reply
            )
            metrics["llm_scores"].append(score)
        
        
        # --- 判断医生是否主动结束了问诊 ---
        # ending_keywords = ["总结", "建议", "诊断", "治疗", "复查"]
        # if any(kw in reply for kw in ending_keywords):
        #     is_ended = True
        coverage_tmp = coverage_eval.evaluate(conversation)
        coverage_history.append(coverage_tmp)
        is_ended = check_consultation_end(conversation, coverage_history)
        # --- 收集本轮指标 ---
        # metrics["word_counts"].append(len(reply))
        metrics["open_ended_flags"].append(any(p in reply for p in ["什么", "怎么", "如何", "为什么", "多久", "什么时候"]))
        # metrics["medical_term_counts"].append(sum(1 for term in ["冠心病","心梗","心绞痛","高血压","糖尿病","心电图","支架","造影"] if term in reply))
        
        # is_repeat = any(calc_rouge_l(prev, reply) > 0.7 for prev in model_turns[:-1])
        # metrics["repeat_flags"].append(is_repeat)
        
        # LLM 评分（每 3 轮抽评一次）
        # if turn % 3 == 0:
        #     score = llm_judge_score(model_turns[-2] if len(model_turns) >= 2 else "", patient_msg, reply)
        #     metrics["llm_scores"].append(score)
        
        # 如果医生主动结束，跳出循环
        if is_ended:
            print(f"  💡 医生在第 {turn} 轮主动结束问诊")
            break

    # 3. 计算覆盖率
    coverage_result = coverage_eval.evaluate(conversation)
    avg_ctx = float(np.mean(metrics["context_usage"])) if metrics["context_usage"] else 0
    invalid_rate = float(np.mean(metrics["invalid_flags"])) if metrics["invalid_flags"] else 0

    # LLM 平均分
    def avg_llm(metric):
        return float(np.mean([s[metric] for s in metrics["llm_scores"]])) if metrics["llm_scores"] else 0

    llm_summary = {
        "连贯性": avg_llm("连贯性"),
        "针对性": avg_llm("针对性"),
        "临床合理性": avg_llm("临床合理性"),
        "信息增益": avg_llm("信息增益"),
        "表达自然": avg_llm("表达自然"),
    }
    return {
        "conversation": conversation,
        "model_turns": model_turns,
        "is_doctor_ended": is_ended,
        "total_turns": len(model_turns),
        "metrics": metrics,
        "coverage": coverage_result,
        "advanced_metrics": {
            "avg_context_usage": avg_ctx,
            "invalid_question_rate": invalid_rate,
            "llm_scores": llm_summary
        }
    }

# =====================================================================
# 辅助评估函数
# =====================================================================
def calc_rouge_l(ref, pred):
    ref_t, pred_t = list(ref), list(pred)
    m, n = len(ref_t), len(pred_t)
    if m == 0 or n == 0: return 0.0
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref_t[i - 1] == pred_t[j - 1]: dp[i][j] = dp[i - 1][j - 1] + 1
            else: dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[m][n]
    p, r = lcs / n, lcs / m
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

def check_consultation_end(conversation, coverage_history):
    if not coverage_history:
        return False
    current = coverage_history[-1]
    effective_rate = current["effective_rate"]
    
    # 条件1：只有覆盖率达到85%才允许结束（原来0.8太低）
    if effective_rate >= 0.85:
        return True
    
    # 条件2：必须至少完成“一般项目 + 主诉 + 现病史”三个模块，且覆盖率>60%
    module_scores = current["module_scores"]
    core_modules_done = (
        module_scores["一般项目"]["effective_rate"] >= 0.5 and
        module_scores["主诉"]["effective_rate"] >= 0.8 and
        module_scores["现病史"]["effective_rate"] >= 0.7
    )
    
    if len(coverage_history) >= 5 and not core_modules_done:
        return False  # 强制继续问
    
    # 条件3：最近4轮覆盖率几乎无提升（更严格）
    if len(coverage_history) >= 4:
        last4 = [c["effective_rate"] for c in coverage_history[-4:]]
        if max(last4) - min(last4) < 0.03:   # 提升极小
            # 但仍要求核心模块基本完成
            if core_modules_done and effective_rate >= 0.65:
                return True
            else:
                return False
    
    return False

def llm_judge_score_local(judge_model, judge_tokenizer,
                         doctor_question: str,
                         patient_answer: str,
                         model_reply: str) -> dict:
    
    context_str = f"上轮医生：{doctor_question}" if doctor_question else "（开场）"
    
    prompt = f"""你是资深心内科医生，评估问诊质量。

【对话】
{context_str}
患者：{patient_answer}
医生：{model_reply}

请从以下维度打分（1-10）：
1. 连贯性
2. 针对性
3. 临床合理性
4. 信息增益
5. 表达自然

只输出JSON：
{{"连贯性":x,"针对性":x,"临床合理性":x,"信息增益":x,"表达自然":x}}
"""

    try:
        inputs = judge_tokenizer(prompt, return_tensors="pt").to(judge_model.device)
        
        with torch.no_grad():
            outputs = judge_model.generate(
                **inputs,
                max_new_tokens=150,
                do_sample=False,
                repetition_penalty=1.1,
                eos_token_id=judge_tokenizer.eos_token_id,
                pad_token_id=judge_tokenizer.pad_token_id or judge_tokenizer.eos_token_id,
            )
        
        generated_ids = outputs[0][inputs['input_ids'].shape[1]:]
        text = judge_tokenizer.decode(generated_ids, skip_special_tokens=True)
        
        # 提取 JSON
        match = re.search(r'\{.*?\}', text, re.S)
        if match:
            return json.loads(match.group())
    
    except Exception as e:
        print(f"[本地Judge异常] {e}")
    
    # fallback
    return {"连贯性":5,"针对性":5,"临床合理性":5,"信息增益":5,"表达自然":5}

def context_usage_score(patient_msg: str, doctor_reply: str) -> float:
    """衡量医生是否利用了患者刚说的信息（简单版）"""
    if not patient_msg or not doctor_reply:
        return 0.0
    
    patient_chars = set(patient_msg)
    overlap = sum(1 for ch in doctor_reply if ch in patient_chars)
    
    return overlap / max(len(doctor_reply), 1)

# =====================================================================
# 数据加载与主流程
# =====================================================================
def load_test_data(path):
    test_cases = []
    if os.path.isdir(path):
        for filename in sorted(os.listdir(path)):
            if filename.endswith('.txt'):
                with open(os.path.join(path, filename), 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                patient_turns = []
                for line in lines:
                    line = line.strip()
                    if line.startswith("患者：") or line.startswith("患者:"):
                        patient_turns.append(re.split(r'[：:]', line, 1)[1].strip())
                test_cases.append({"name": filename.replace('.txt', ''), "patient_turns": patient_turns})
    return test_cases

def run_evaluation():
    model, tokenizer = load_model()
    judge_model, judge_tokenizer = load_judge_model()
    test_cases = load_test_data(TEST_DATA_PATH)
    print(f"已加载 {len(test_cases)} 条测试数据\n")
    test_cases = random.sample(test_cases, 100)
    print(f"已选择 {len(test_cases)} 条测试数据\n")
    
    all_results = []
    
    for idx, case in enumerate(test_cases):
        print(f"\n{'='*70}")
        print(f"🩺 测试 [{idx+1}/{len(test_cases)}] | {case['name']}")
        print(f"{'='*70}")
        
        result = simulate_consultation(model, tokenizer, judge_model, judge_tokenizer, case["patient_turns"])
        
        for line in result["conversation"]:
            print(f"  {line}")
        
        m = result["metrics"]
        cov = result["coverage"]
        adv = result["advanced_metrics"]
        
        print(f"\n  📊 结束方式: {'✅ 医生主动结束' if result['is_doctor_ended'] else '❌ 达到最大轮次强制结束'}")
        # print(f"  📊 有效覆盖率: {cov['effective_rate']:.2%} ({cov['effective_count']}/{cov['total_topics']})")
        print(f"  📊 有效覆盖率: {cov['effective_rate']:.2%}")
        print("各模块得分：")
        for module, score in cov["module_scores"].items():
            print(f"  {module}: {score['effective_rate']:.2%} ({score['effective_count']}/{score['total']})")
        print(f"  📊 对话轮次: {result['total_turns']}")
        print(f"  📊 重复提问率: {np.mean(m['repeat_flags']):.1%}")
        print(f"  🧠 上下文利用率: {adv['avg_context_usage']:.2f}")
        print(f"  ❌ 无效问题率: {adv['invalid_question_rate']:.1%}")
        print(f"  ⭐ LLM评分: 连贯={adv['llm_scores']['连贯性']:.1f} "
              f"针对={adv['llm_scores']['针对性']:.1f} "
              f"临床合理={adv['llm_scores']['临床合理性']:.1f}"
              f"信息增益={adv['llm_scores']['信息增益']:.1f}"
              f"表达自然={adv['llm_scores']['表达自然']:.1f}")

        efficiency = cov["effective_rate"] / max(result["total_turns"], 1)
        
        all_results.append({
            "case_name": case["name"],
            # ===== 核心指标 =====
            "coverage_rate": cov["effective_rate"],
            "efficiency": efficiency,
            "total_turns": result["total_turns"],
            
            # ===== 对话质量 =====
            "repeat_rate": float(np.mean(m["repeat_flags"])) if m["repeat_flags"] else 0,
            "invalid_rate": adv["invalid_question_rate"],
            "context_usage": adv["avg_context_usage"],
            
            # ===== LLM评分 =====
            "llm_scores": adv["llm_scores"],
            
            # ===== 结束能力 =====
            "is_doctor_ended": result["is_doctor_ended"],
            
            # ===== 保留对话 =====
            "conversation": result["conversation"]
        })
    
    # 汇总
    report = {
        "summary": {
            "count": len(all_results),
            "doctor_ended_rate": float(np.mean([r["is_doctor_ended"] for r in all_results])),
            "avg_coverage": float(np.mean([r["coverage_rate"] for r in all_results])),
            "avg_turns": float(np.mean([r["total_turns"] for r in all_results])),
            "avg_repeat_rate": float(np.mean([r["repeat_rate"] for r in all_results])),
            "avg_efficiency": float(np.mean([r["efficiency"] for r in all_results])),
            "avg_context_usage": float(np.mean([r["context_usage"] for r in all_results])),
            "avg_invalid_rate": float(np.mean([r["invalid_rate"] for r in all_results])),
        },
        "details": all_results
    }
    
    with open(OUTPUT_REPORT_PATH, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=4)
        
    print(f"\n{'='*70}")
    print(f"✅ 评估完成！")
    print(f"医生主动结束率: {report['summary']['doctor_ended_rate']:.1%} (反映模型是否知道何时收尾)")
    print(f"平均信息覆盖率: {report['summary']['avg_coverage']:.1%} (反映问诊是否全面)")
    print(f"平均对话轮次: {report['summary']['avg_turns']:.1f}")
    print(f"报告已保存至: {OUTPUT_REPORT_PATH}")

if __name__ == "__main__":
    run_evaluation()
