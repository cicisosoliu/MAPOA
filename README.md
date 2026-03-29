# MAPOA: A Multi-Agentic Framework for Autonomous Online Public Opinion Analysis

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Paper:** *MAPOA: A Multi-Agentic Framework for Autonomous Online Public Opinion Analysis*  
> **Supported by:** Sichuan Department of Science and Technology (2024YFFK0122)

---

## Overview

MAPOA consolidates **data acquisition, entity resolution, anomaly detection, risk scoring, and analyst-facing alerting** into one governance-aware multi-agent pipeline.

```
Raw Posts ──► Data Collector ──► Preprocessor ──► Entity Resolution ──► Semantic Analysis
                                                                              │
                                                                    Anomaly Detection
                                                                              │
                                                                    Risk Scoring Agent
                                                                              │
                                                                    Verifier Agent ──► Analyst
                                                                              │
                                                                    Audit & Governance
```

### Key Results (Paper)

| Metric                | MAPOA  | Graph Baseline | Linear NLP |
|-----------------------|--------|----------------|------------|
| Entity-linkage F1     | 98.2%  | 97.6%          | 91.5%      |
| Alert F1              | 96.3%  | 93.5%          | —          |
| False-Alert Rate      | 0.008  | 0.012          | 0.101      |
| Brier Score           | 0.052  | 0.074          | 0.085      |

---

## Repository Structure

```
mapoa/
├── mapoa/                    # Core framework
│   ├── agents/               # All specialized agents
│   │   ├── orchestrator.py   # Orchestrator Agent (OA)
│   │   ├── data_collector.py # Data Collector Agent (DCA)
│   │   ├── preprocessor.py   # Preprocessor & Feature Agent (PFA)
│   │   ├── entity_resolution.py  # Entity Resolution Agent (ERA)
│   │   ├── semantic_analysis.py  # Semantic Analysis Agent (SAA)
│   │   ├── anomaly_detection.py  # Spatiotemporal Anomaly Detection Agent (SADA)
│   │   ├── risk_scoring.py   # Risk Scoring Agent (RSA)
│   │   ├── verifier.py       # Verifier Agent (VA)
│   │   └── audit.py          # Audit & Explainability Agent (AEA)
│   ├── pipeline.py           # End-to-end pipeline
│   ├── config.py             # Configuration
│   └── utils.py              # Utilities
├── baselines/                # Comparison methods
│   ├── keyword_monitor.py    # Rule-based keyword baseline
│   ├── linear_nlp.py         # TF-IDF + Logistic Regression baseline
│   ├── graph_baseline.py     # Graph-only baseline (no supervision)
│   └── risk_only.py          # RSA without uncertainty/verification
├── evaluation/               # Metrics & evaluation
│   ├── metrics.py            # F1, AP, nDCG, Brier, ECE, FAR
│   └── evaluate.py           # Evaluation runner
├── experiments/              # Experiment scripts
│   ├── run_mapoa.py          # Full MAPOA experiment
│   ├── run_baselines.py      # All baselines
│   └── ablation_study.py     # Ablation experiments
├── tests/                    # Unit tests
│   ├── test_agents.py
│   ├── test_pipeline.py
│   └── test_baselines.py
├── data/                     # Dataset
│   └── FinalDataSet.csv
├── results/                  # Output (auto-generated)
├── notebooks/                # Jupyter notebooks
│   └── MAPOA_Analysis.ipynb
├── requirements.txt
└── setup.py
```

---

## Installation

```bash
git clone https://github.com/your-org/mapoa.git
cd mapoa
pip install -r requirements.txt
```

---

## Quick Start

```python
from mapoa.pipeline import MAPOAPipeline
import pandas as pd

# Load data
df = pd.read_csv("data/FinalDataSet.csv", encoding="latin1")

# Run MAPOA
pipeline = MAPOAPipeline()
results = pipeline.run(df)

print(f"Alert F1:       {results['alert_f1']:.4f}")
print(f"Entity F1:      {results['entity_f1']:.4f}")
print(f"False-Alert Rate: {results['false_alert_rate']:.4f}")
```

---

## Running Experiments

```bash
# Full MAPOA evaluation
python experiments/run_mapoa.py

# All baselines
python experiments/run_baselines.py

# Ablation study
python experiments/ablation_study.py
```

---

## Running Tests

```bash
python -m pytest tests/ -v
```

---

## Citation

```bibtex
@article{liu2025mapoa,
  title     = {MAPOA: A Multi-Agentic Framework for Autonomous Online Public Opinion Analysis},
  author    = {Liu, Hao and Kumar, Rajesh and Xiao, Yao and Li, Fan and Liu, Qiang and Tang, Yong},
  year      = {2025},
  note      = {Supported by Sichuan Department of Science and Technology (2024YFFK0122)}
}
```

---

## License

MIT License. See [LICENSE](LICENSE).
