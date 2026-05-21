# Decoupling Patient Personas and Clinical Workflows: A Dual-Agent Approach to Realistic Medical Dialogue Generation

> A controllable dual-agent framework for pre-consultation medical dialogue synthesis that incorporates clinical process rules and patient personas.

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## ✨ Contributions

- We introduce CoRPS-Dial, a dual-agent framework for controllable pre-consultation medical dialogue synthesis under dialogue scarcity, which explicitly decouples patient heterogeneity modeling from guideline-informed clinical process control.
- We design a structured generation and post-hoc quality control pipeline that ensures medical consistency, workflow completeness, and realistic patient heterogeneity.
- A CHD case study shows that CoRPS-Dial generates synthetic dialogues that are better aligned with real-world pre-consultation dialogues in terms of structure, adherence to clinical workflow, and coherence. Downstream fine-tuning confirms its effectiveness in improving task performance.

## 📁 Directory Structure

```bash
├── CoRPS-Dial/               # Core source code directory
│   ├── case_study            # Supplementary case studies
│   ├── profile_example       # Patient profile examples
│   ├── sft/                  # Downstream fine-tuning
│       ├── deepseek_llama3_medical_sft.sh
│       ├── deepseek_qwen_medical_sft.sh
│       ├── llama3_medical_sft.sh
│       └── test_eval_downstream.py
│   ├── data_eval.py          # Dialogue quality evaluation
│   ├── data_quality_llm.py   # LLM-based evaluation
│   ├── extended_profile.py   # Patient profile augmentation
│   ├── generate_dialogue.py  # Dialogue generation
│   └── reward_score.py       # Reward scoring mechanism
└── README.md
```

## 🚀 Quick Start

### 1. Environment Setup
Please refer to the environment configuration of [Llamafactory](https://github.com/hiyouga/LlamaFactory).

### 2. Overview
SFT is conducted based on the LlamaFactory framework. The fine-tuned checkpoints are then saved for downstream evaluation using ```test_eval_downstream.py```.
