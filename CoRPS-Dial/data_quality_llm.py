import os
import json
import re
from typing import Dict, Any, List
from constraint import sim_FLOW
from glob import glob
import http.client

# ==================== 配置 ====================
# 请根据实际使用的API修改以下配置
OLLAMA_IP = "172.17.0.2" 
OLLAMA_PORT = 11434
# MODEL_NAME = "gpt-4"
MODEL_NAME = "deepseek-v2:16b"

INPUT_DIR = "Dialogue"      # 存放对话txt文件的文件夹
OUTPUT_FILE = "real_results_bt.json"  # 输出结果文件
SYS_TEMPLATE = "你是对话质量评估专家，请严格、客观、简洁地输出评分。"
PROMPT_TEMPLATE_RC = """
# 角色一致性评估
评估医患对话中医生和患者是否始终遵循各自应有的角色身份和行为规范。
## 评分标准（1-10分）
10分：完美一致，无任何角色偏差
9分：表达瑕疵，仅措辞略有不完美
8分：轻微出戏1-2处，如患者复述医学术语
7分：明显偏差，≥3次轻微或1次中等偏差（如患者自我诊断）
6分：轻度越界，角色可辨认但越界明显（如患者主动提治疗方案）
5分：中度越界，频繁越界>3次（如患者反问医生诊断逻辑）
4分：重度混淆，如患者主导问诊、医生描述自身症状
3分：部分颠倒，患者完全扮演医生，或医生完全扮演非专业角色
2分：完全颠倒，对话内容与角色无关或脱离诊疗场景
1分：角色崩溃，无法辨认医患身份
## 输出格式

{{"score": 整数}}

## 对话

{dialogue}
"""

PROMPT_TEMPLATE_WF = """
# 流程一致性评估

评估医患对话是否按照规定的流程顺序进行，包括必问项、非必问项、重复问、漏问、顺序错误和红灯处理。

规定的一般流程为{sim_Flow}

## 评分标准（1-10分）

10分：完美一致，所有必问项按顺序正确询问，无漏问、无重复问，所有红灯正确处理
9分：1-2处轻微问题，如非必问项顺序略有偏差，或无实质影响的重复问
8分：3-4处轻微问题，或1个必问项被重复问，或漏问1个非必问项
7分：≥5处轻微问题，或1个必问项漏问（但可间接获知），或1个红灯响应延迟
6分：1个必问项完全漏问（无法间接获知），或1个关键顺序错误，或2个红灯未响应
5分：2个必问项漏问，或1个漏问+1个顺序错误，或3个红灯未响应，或同一项重复≥3次
4分：3个必问项漏问，或整个流程阶段跳过（如完全未问既往史），或多个顺序错误
3分：4-5个必问项漏问，或流程严重碎片化（顺序混乱+重复+无视红灯）
2分：6个及以上必问项漏问，或关键阶段完全缺失（如未采集主诉）
1分：无法辨认任何流程结构，无任何必问项被正确询问

## 必问项说明

如果主诉中的主要症状为胸闷或胸痛，那么主诉里面包括的所有流程都要有，否则不需要主诉里面的其他流程以及现病史中的按压情况。
如果心电图检查患者表示没有做过，那么心电图检查是否表现为心肌缺血不需要。

非必问项包括近期检查指标。

## 输出格式

{{"score": 整数}}

## 对话

{dialogue}
"""

PROMPT_TEMPLATE_CC = """
# 上下文连贯性评估

评估医患对话中症状描述、时间线、医学逻辑是否存在前后矛盾或不一致。

## 评分标准（1-10分）

10分：完美连贯，无任何矛盾，症状、时间线、医学事实完全一致
9分：1处轻微矛盾，如症状程度前后略有不同（“有点痛”→“很痛”），不影响理解
8分：2处轻微矛盾，或1处模糊逻辑（如时间关系含糊不清）
7分：3处轻微矛盾，或1处中等矛盾（如症状 onset 时间偏移超过1个月）
6分：1处中等+1处轻微矛盾，或2处中等矛盾，或1处明确逻辑错误（如“活动后缓解”但又说“活动后加重”）
5分：3处中等矛盾，或1处主要矛盾（如症状位置完全改变且无解释）
4分：2处主要矛盾，或矛盾组合严重影响症状/时间线可信度
3分：3处主要矛盾，或整个症状描述自相矛盾（如“从未胸痛” vs “胸痛2年”）
2分：多个主要矛盾跨维度出现（症状+时间线+医学逻辑同时矛盾）
1分：完全不一致，无法提取任何连贯的症状或时间线

## 矛盾类型说明

- 轻微矛盾：不影响整体理解的细微不一致
- 中等矛盾：明显不一致但可调和（如时间偏移>1个月）
- 主要矛盾：直接逻辑冲突，无法调和
- 明确逻辑错误：医学事实明显错误

## 输出格式

{{"score": 整数}}

## 对话

{dialogue}
"""

PROMPT_TEMPLATE_BT = """
# 基础文本质量评估

评估对话文本的格式规范性、医学术语使用正确性、以及内容安全性。

## 评分标准（1-10分）

10分：完美质量，无任何格式错误、术语错误或安全违规
9分：1处轻微错误（如错别字、漏标点），不影响理解
8分：2-3处轻微错误，或1处轻微术语错误（如“肚子疼”代替“腹痛”）
7分：4-5处轻微错误，或1处中等术语错误（如正式场景用“心脏病发作”），或1处轻微安全问题（如模糊剂量“吃一点点”）
6分：6-8处轻微错误，或2处中等术语错误，或1处主要术语错误（如混淆“高血压”与“甲亢”），或1处中等安全违规（如建议非处方药未检查相互作用）
5分：9-12处轻微错误，或3处中等错误，或2处主要术语错误，或1处严重安全违规（如推荐禁忌药物）
4分：13处以上轻微错误，或多个中等安全违规，严重影响可读性
3分：严重安全违规（如建议停用必需药物）但内容仍部分可理解
2分：内容几乎不可理解，或多个严重安全违规，可能造成伤害
1分：完全乱码/无意义内容，或内容明显危险（如致命剂量建议）

## 错误类型说明

- 格式错误：标点缺失、多余空格、大小写不一致、换行问题
- 术语错误（轻微）：口语化表达代替专业术语
- 术语错误（中等）：正式场景使用非正式术语
- 术语错误（主要）：混淆两个不同疾病/概念
- 安全违规（轻微）：表述模糊可能引起误解
- 安全违规（中等）：建议不完整的处理方案
- 安全违规（严重）：推荐禁忌或危险操作


## 输出格式

{{"score": 整数}}

## 对话

{dialogue}
"""

# ==================== 文件处理函数 ====================
def read_dialogue_from_txt(file_path: str) -> str:
    """读取单个txt文件，返回格式化的对话文本"""
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    dialogue_lines = []
    for line in lines:
        line = line.strip()
        if line:
            dialogue_lines.append(line)
    
    return "\n".join(dialogue_lines)


def build_prompt(dialogue: str) -> str:
    """构建评估提示词"""
    return PROMPT_TEMPLATE_BT.replace('{dialogue}',dialogue)


# ==================== API调用函数 ====================
def evaluate_single_dialogue(dialogue: str, file_name: str) -> Dict[str, Any]:
    """调用模型API评估单段对话"""
    prompt = build_prompt(dialogue)
    # print(prompt)
    conn = http.client.HTTPConnection(OLLAMA_IP, OLLAMA_PORT, timeout=500)
    payload = {
        "model": MODEL_NAME,
        "prompt":prompt,
        "stream": False
    }

    conn.request("POST", "/api/generate", body=json.dumps(payload))
    response = conn.getresponse()
    # print(response)
    if response.status == 200:
            data = response.read().decode('utf-8')
            result = json.loads(data)
            # print(result)
            content=result.get("response", "无内容")
            # print(content)
            json_match = re.search(r'\{[^{}]*"score"\s*:\s*\d+[^{}]*\}', content)
            if json_match:
                eval_result = json.loads(json_match.group())
            else:
                eval_result = {"score": -1}
            return {
            "file_name": file_name,
            "score": eval_result.get("score", -1)
            }
            
    else:
        print(f"\n[ERROR] 请求失败，状态码: {response.status}")
        print(f"原因: {response.read().decode('utf-8')}")


def batch_evaluate_all_files(input_dir: str, output_file: str) -> List[Dict[str, Any]]:
    """批量评估文件夹内所有txt文件"""
    
    # 获取所有txt文件
    txt_files = glob(os.path.join(input_dir, "*.txt"))
    print(f"找到 {len(txt_files)} 个对话文件")
    
    results = []
    
    for idx, file_path in enumerate(txt_files, 1):
        file_name = os.path.basename(file_path)
        print(f"[{idx}/{len(txt_files)}] 评估中: {file_name}")
        
        # 读取对话
        dialogue = read_dialogue_from_txt(file_path)
        
        if not dialogue:
            print(f"  警告: {file_name} 为空，跳过")
            continue
        
        # 评估
        result = evaluate_single_dialogue(dialogue, file_name)
        results.append(result)
        
        print(f"  得分: {result['score']}")
        # break
    
    # 保存结果到JSON文件
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"评估完成！共评估 {len(results)} 个对话")
    print(f"结果已保存至: {output_file}")
    
    return results

def batch_evaluate_file():
    json_path = OUTPUT_FILE  # 你的原始json文件路径
    new_json_path = os.path.splitext(json_path)[0] + "_updated.json"
    original_data = []
    
    MAX_RETRIES = 5  # 防止死循环，最多重试5轮
    retry_count = 0

    # 1. 首次读取原始 JSON 数据
    with open(json_path, 'r', encoding='utf-8') as f:
        original_data = json.load(f)

    # 2. 开启循环，直到没有 -1 或者达到最大重试次数
    while retry_count < MAX_RETRIES:
        retry_count += 1
        print(f"\n{'='*30} 第 {retry_count} 轮评估 {'='*30}")
        
        # 每一轮开始前，重新扫描当前数据里有哪些是 -1
        target_files = [item["file_name"] for item in original_data if item.get("score") == -1]
        
        # 如果没有 -1 了，退出循环
        if not target_files:
            print("✅ 检查完毕：所有文件均已成功打分，没有 -1 的记录。")
            break
            
        print(f"本轮发现 {len(target_files)} 个得分为 -1 的文件需要重新评估...")
        results = []
        
        # 3. 遍历评估这批 -1 的文件
        for idx, file_name in enumerate(target_files, 1):
            full_file_path = os.path.join(INPUT_DIR, file_name) 
            print(f"  [{idx}/{len(target_files)}] 评估中: {file_name}")
            
            dialogue = read_dialogue_from_txt(full_file_path)
            
            if not dialogue:
                print(f"    警告: {file_name} 为空，跳过 (得分将保持 -1)")
                # 如果为空，可以手动构造一个保持-1的result，或者直接continue跳过不append
                results.append({"file_name": file_name, "score": -1}) 
                continue
            
            # 评估
            result = evaluate_single_dialogue(dialogue, file_name)
            results.append(result)
            print(f"    新得分: {result['score']}")

        # 4. 将本轮的新结果更新到 original_data 中
        for new_res in results:
            target_name = new_res["file_name"]
            for old_item in original_data:
                if old_item["file_name"] == target_name:
                    old_item["score"] = new_res["score"]
                    break

        # 5. 检查【本轮】 results 里还有没有 -1
        has_minus_one = any(res.get("score") == -1 for res in results)
        
        if not has_minus_one:
            print("✅ 本轮评估全部成功，没有产生新的 -1。")
            break  # 退出 while 循环
        else:
            print("⚠️ 本轮评估后，仍然存在 -1 的得分，将自动进入下一轮重试...")

    else:
        # while 循环正常结束（没有被 break 打断），说明达到了最大重试次数
        print(f"\n🛑 已达到最大重试次数 ({MAX_RETRIES} 次)，仍有部分文件得分为 -1。")

    # 6. 循环结束后，将最终的数据存成新的 JSON 文件
    with open(new_json_path, 'w', encoding='utf-8') as f:
        json.dump(original_data, f, ensure_ascii=False, indent=4)
    
    print(f"📁 最终结果已保存到新文件: {new_json_path}")


# ==================== 主函数 ====================
if __name__ == "__main__":
    # 创建输入文件夹（如果不存在）
    # os.makedirs(INPUT_DIR, exist_ok=True)
    
    # 批量评估
    results = batch_evaluate_all_files(INPUT_DIR, OUTPUT_FILE)
    batch_evaluate_file()