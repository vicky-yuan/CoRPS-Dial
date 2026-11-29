# Knowledge-Guided Pre-Consultation Dialogue Synthesis for Corpus Construction

> A knowledge-guided, controllable framework for pre-consultation medical dialogue synthesis that incorporates clinical process rules and patient personas.

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## ✨ Contributions

- We propose CoRPS-Dial, a knowledge-guided framework for controllable pre-consultation dialogue synthesis that decouples patient persona modeling from guideline-aligned clinical workflow modeling and incorporates post-hoc quality control with selective refinement to improve dialogue quality. 
- We establish CoRPS-Corpus, a reusable, clinically grounded synthetic pre-consultation dialogue resource that supports scalable expansion of limited de-identified real-world clinical conversations while preserving patient heterogeneity and guideline-compliant consultation workflows. 
- We systematically evaluate the proposed framework and the resulting dialogue corpus in terms of generation performance, dialogue quality, clinical consistency, real-data alignment, and downstream training utility, demonstrating the value of controllable synthetic dialogue construction for scaling clinical dialogue resources and supporting data-centric medical AI research. 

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
