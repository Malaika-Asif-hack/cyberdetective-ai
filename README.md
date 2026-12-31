# CyberDetective AI

### Explainable hybrid AI for digital forensic investigation · V2

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-5.50-FF7C00?logo=gradio&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikitlearn&logoColor=white)
![NetworkX](https://img.shields.io/badge/Knowledge%20Graph-NetworkX-7055BE)

CyberDetective AI combines machine learning, symbolic reasoning, graph search, constraint satisfaction and evolutionary optimisation in one interactive digital-forensics workspace. It helps an investigator explore **what happened, why the evidence supports a hypothesis, what remains uncertain, and what to investigate next**.

Rather than treating a model prediction as a forensic conclusion, the system keeps statistical predictions and evidence-based rules separate and highlights disagreements for human review.

![CyberDetective AI workspace](assets/landing.jpg)

## What it does

| Capability | Implementation |
| --- | --- |
| Incident classification | SVC, Random Forest and Logistic Regression compared with group-aware cross-validation |
| Duration estimation | Linear Regression, Random Forest and Gradient Boosting; simulated duration and empirical residual range |
| Knowledge representation | NetworkX multi-relational evidence graph; optional Neo4j persistence and Cypher queries |
| Explainable reasoning | Forward/backward chaining, traceable facts, hypotheses and conflicting evidence |
| Timeline reconstruction | Constraint satisfaction using time domains, backtracking, MRV and forward checking |
| Investigation planning | Genetic algorithm assigns and orders defensive tasks under resource/dependency constraints; greedy and random baselines |
| Case workspace | Five fictional scenarios, CSV intake, evidence editing/exclusion, revision history and undo |
| Reporting | Downloadable HTML, Markdown, PDF, CSV and JSON investigation summaries |

## How the system works

![System architecture](assets/architecture.png)

Evidence intake → validation and feature extraction → parallel ML and rule-based analysis → evidence graph and timeline → prioritised investigation plan and report.

The simulation separates scenario families between training and test sets, and uses an additional independently generated unseen dataset. Only intake features are used for prediction.

## Results

Recorded V2 evaluation on synthetic data (see [metrics.json](outputs/metrics.json)). Model selection uses grouped cross-validation rather than choosing on the test set.

| Dataset | Cases |
| --- | ---: |
| Training | 1,491 |
| Held-out test | 509 |
| Independent unseen | 200 |

The training/test pool contains **27,823 evidence records** across five incident categories.

| Selected model | Held-out test | Independent unseen |
| --- | ---: | ---: |
| Random Forest — accuracy | 89.98% | 93.00% |
| Random Forest — macro F1 | 0.902 | 0.930 |
| Gradient Boosting — MAE (simulated minutes) | 55.61 | 54.18 |
| Gradient Boosting — R² | 0.553 | 0.553 |

[Classification confusion matrix](outputs/figures/confusion_matrix_unseen.png) · [Regression evaluation](outputs/figures/regression_actual_vs_predicted.png)

These are simulation results, not validated real-world forensic accuracy. Classification confidence is uncalibrated; the duration model predicts virtual minutes.

## Run locally

Python 3.12 recommended. Clone the repository and create a virtual environment:

```bash
git clone https://github.com/Malaika-Asif-hack/cyberdetective-ai.git
cd cyberdetective-ai
python -m venv .venv
```

Activate the environment:

- Windows PowerShell: ` .\.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

Install dependencies, generate the synthetic data and train the models:

```bash
python -m pip install -r requirements.txt
python -m src.data_generator
python -m src.train
python app.py
```

Open **http://127.0.0.1:7860**. The first training run takes several minutes; subsequent launches only require `python app.py`. The dataset and model weights are reproducibly generated locally rather than committed as bulky binary artifacts.

### Google Colab

[Open the self-contained notebook](https://colab.research.google.com/github/Malaika-Asif-hack/cyberdetective-ai/blob/main/CyberDetective_AI.ipynb). Run all cells in order to reconstruct the modules, generate data, train/evaluate, run tests and launch the Gradio dashboard. Use only fictional data when sharing a public Gradio link.

### Explore an investigation

1. Start with CASE-01 to compare an ML prediction with the rule-engine conclusion.
2. Follow the evidence relationships in the knowledge graph and review timestamp constraints.
3. Add or edit demo evidence and observe the change in findings; use Undo to restore the previous revision.
4. Try the [custom evidence CSV](examples/Custom_Evidence_Demo.csv) and optional [session boundaries](examples/Custom_Sessions_Demo.csv).
5. Generate a report and review the recommended investigation plan.

| Evidence graph | Timeline reconstruction |
| --- | --- |
| ![Graph](assets/knowledge-graph.jpg) | ![Timeline](assets/timeline.jpg) |
| **Reasoning and findings** | **Investigation optimisation** |
| ![Reasoning](assets/reasoning.jpg) | ![Optimisation](assets/optimisation.jpg) |

[View the case dashboard](assets/dashboard.jpg)

## Project structure

```text
app.py                     Interactive Gradio workspace
CyberDetective_AI.ipynb     Self-contained training and walkthrough
src/                       AI methods, data generation, pipeline and reporting
tests/                     Automated tests
neo4j/                     Graph schema and parameterised queries
examples/                  Synthetic custom-case CSV templates
outputs/                   Recorded evaluation metrics and figures
assets/                    Architecture and original workflow screenshots
requirements.txt           Python dependencies
```

The V2 automated suite passed all 41 tests in a Python 3.12 verification run. Run it after training:

```bash
python -m pytest -q tests
```

Neo4j is optional; the application works with the local NetworkX graph. For an authorised Neo4j instance, configure `NEO4J_URI`, `NEO4J_USERNAME` and `NEO4J_PASSWORD` as environment variables. Do not commit credentials.

## Contributors

Malaika Asif · Fiza Kafeel · Aiman Arjmand

Developed as a collaborative AI and cybersecurity learning project at COMSATS University Islamabad.

## Scope and limitations

All included evidence, users, devices and incidents are fictional. CyberDetective AI is an educational research prototype, not an autonomous forensic decision-maker or a production evidence-management system. A qualified human must verify hypotheses and evidence before making real-world conclusions.
