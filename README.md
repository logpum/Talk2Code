# 🗣️ Talk2Code

**A Multi-Turn Interaction Benchmark with Dual-Track Evaluation for Code Generation**

<img src="README.assets/logo.png" alt="logo" style="zoom:15%;" />



**Talk2Code** is a comprehensive benchmark and toolkit designed to evaluate the capabilities of large language models (LLMs) in realistic multi-turn coding dialogue scenarios. Unlike traditional single-turn benchmarks, Talk2Code captures the complexity of real-world programming assistance through user-stratified interaction modeling and dual-track evaluation.

---

## 🌟 Key Features

- **🎯 User-Stratified Modeling**: Separate dialogue trajectories for novice, intermediate, and expert users
- **🔄 Multi-Turn Interactions**: Captures realistic clarification and requirement refinement processes  
- **📊 Dual-Track Evaluation**: Comprehensive assessment through Direct Generation and Interactive Dialogue tracks
- **📈 Multi-Dimensional Metrics**: Code quality, interaction experience, and semantic alignment evaluation
- **🌍 Diverse Task Coverage**: Algorithmic problem-solving and backend programming scenarios

---

## 🚀 Quick Start

### Prerequisites

```bash
pip install -r requirements.txt
```

### 1. Setup LLM Services

Deploy your target LLM using popular inference frameworks:
- **Ollama**: For local model deployment
- **VLLM**: For high-performance inference
- **OpenAI API**: For commercial models

### 2. Direct Generation Track

Evaluate LLM performance with complete dialogue context:

```bash
python scripts/direct/evaluate_code.py
```

### 3. Interactive Dialogue Track

**Step 1**: Deploy a human simulator (recommended: Llama3.3-70B-Instruct)
```bash
# Using VLLM or your preferred inference engine
vllm serve meta-llama/Llama-3.3-70B-Instruct
```

**Step 2**: Run interactive simulations
```bash
python scripts/interaction/simulate_interactions.py
```

---

## 📋 Evaluation Pipeline

### Code Quality Assessment

#### Test Case Generation
```bash
python scripts/test_case/test_case_generation.py
```

#### Functional Correctness Testing
```bash
python scripts/accuracy/accuracy.py
```

### Interaction Quality Evaluation

#### Subjective Experience Scoring
Evaluates six key dimensions: Question Design, Cognitive Load, Interaction Fluency, User Adaptability, Communication Efficiency, and Learning Support.

```bash
python scripts/Interactive_experience/interactive_evaluation.py
```

#### Objective Semantic Analysis

**Entity-Level Metrics**
```bash
# Entity consistency and satisfaction
python scripts/Interactive_experience/entities_evaluation.py
python scripts/Interactive_experience/entity_consistency.py
python scripts/Interactive_experience/entity_satisfaction.py
```

**Semantic-Level Metrics**
```bash
# Semantic consistency and satisfaction
python scripts/Interactive_experience/semantics_consistency.py
python scripts/Interactive_experience/semantics_satisfaction.py
```

---

## 🏗️ Benchmark Architecture

### User Taxonomy
Talk2Code models six distinct user archetypes:

| **Proficiency** | **User Types** | **Characteristics** |
|---|---|---|
| **Novice** | Non-CS Major Student | Basic programming concepts, simple explanations needed |
|  | Product Manager | Goal-oriented, business-focused requirements |
| **Intermediate** | Hobbyist Developer | Self-taught, practical problem-solving approach |
|  | CS Major Student | Academic background, structured thinking |
| **Expert** | Software Engineer | Professional experience, efficiency-focused |
|  | Senior Developer | Advanced expertise, architectural considerations |

### Dual-Track Evaluation Framework

#### 🎯 Direct Generation Track
- **Input**: Complete dialogue context (excluding final code)
- **Goal**: Test intent inference and code synthesis capabilities
- **Metrics**: Test Pass Rate, Success Rate

#### 🤝 Interactive Dialogue Track  
- **Process**: Real-time multi-turn interaction with human simulator
- **Goal**: Evaluate clarification, adaptation, and collaborative coding
- **Metrics**: Code quality + interaction experience + semantic alignment

---

## 📊 Evaluation Metrics

### Code Quality Indicators
- **Test Pass Rate (TP)**: Functional correctness through automated testing
- **Success Rate (SR)**: Human evaluation of code acceptability

### Interaction Experience Metrics
- **Question Design (QD)**: Quality of clarification questions
- **Cognitive Load (CL)**: Mental effort required from users  
- **Interaction Fluency (IF)**: Smoothness of dialogue flow
- **User Adaptability (UA)**: Adaptation to user expertise level
- **Communication Efficiency (CE)**: Conciseness and relevance
- **Learning Support (LS)**: Educational value for users

### Semantic Alignment Metrics
- **Entity Consistency (EC)**: Tracking of key programming entities
- **Entity Satisfaction (ES)**: Progressive entity understanding
- **Semantic Consistency (SC)**: Overall semantic alignment
- **Semantic Satisfaction (SS)**: Incremental semantic improvement

---

## 📁 Project Structure

```
Talk2Code/
├── benchmark/                          # Benchmark datasets for different user types
│   ├── CS Major Student.jsonl
│   ├── Hobbyist Developer.jsonl
│   ├── Non-CS Major Student.jsonl
│   ├── Product Manager.jsonl
│   ├── Senior Developer.jsonl
│   └── Software Engineer.jsonl
├── environments/                       # Interaction environment implementations
│   ├── __init__.py
│   ├── human_interaction_env.py        # Core interaction environment
│   └── human_interaction_env_api.py    # API wrapper for interactions
├── evaluation_data/                    # Evaluation results storage
│   ├── direct/                         # Direct generation track results
│   └── interaction/                    # Interactive dialogue track results
├── models/                            # Model implementations
│   └── vllm_agent.py                  # VLLM-based agent wrapper
├── prompts/                           # Prompt templates for different components
│   ├── evaluate_code_nojson.txt       # Code evaluation prompt
│   ├── human_simulator_prompt_*.txt   # User simulator prompts (6 user types)
│   ├── interactive_evaluation_*.txt   # Interaction evaluation prompts
│   └── test_case_generation.txt       # Test case generation prompt
├── scripts/                           # Evaluation and analysis scripts
│   ├── direct/
│   │   └── evaluate_code.py           # Direct generation evaluation
│   ├── interaction/
│   │   └── simulate_interactions.py   # Interactive dialogue simulation
│   ├── test_case/
│   │   └── test_case_generation.py    # Automated test case generation
│   ├── accuracy/
│   │   ├── accuracy.py                # Code correctness testing
│   │   └── accuracy_results/          # Test results storage
│   └── Interactive_experience/        # Interaction quality assessment
│       ├── interactive_evaluation.py  # Subjective experience scoring
│       ├── entities_evaluation.py     # Entity-level analysis
│       ├── entity_consistency.py      # Entity consistency metrics
│       ├── eneity_satisfaction.py     # Entity satisfaction metrics
│       ├── semantics_consistency.py   # Semantic consistency metrics
│       └── semantics_satisfaction.py  # Semantic satisfaction metrics
└── requirements.txt                   # Project dependencies
```

