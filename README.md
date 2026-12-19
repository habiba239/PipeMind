# PipeMind

### Intelligent Multi-Agent AutoML Platform

PipeMind is a Python-based platform that manages machine-learning experiments through a coordinated multi-agent workflow. It combines dataset profiling, task assessment, experiment planning, model execution, result validation, optional optimization, and final model artifact export.

The project uses LangGraph to orchestrate the workflow and its human approval checkpoints, with model training executed in an isolated E2B environment. A Streamlit interface provides an interactive workspace for running and monitoring experiments.

## Key Features

- **Dataset Profiling:** Load, validate, clean, and inspect tabular datasets.
- **Task Assessment:** Identify the machine-learning task, target column, and relevant features.
- **Experiment Planning:** Define candidate models, preprocessing configurations, data splitting, and evaluation metrics.
- **Isolated Model Execution:** Generate and execute training workflows in an E2B sandbox.
- **Critic Review:** Validate experiment plans and execution results using rule-based checks and LLM-assisted assessment.
- **Bounded Revisions:** Request controlled experiment revisions when validation identifies issues.
- **Optional Optimization:** Generate and evaluate a limited number of optimization candidates against the baseline.
- **Final Evaluation:** Evaluate the selected model on held-out test data.
- **Reporting and Export:** Generate experiment reports and export the selected fitted model and related artifacts.
- **Observability:** Integrate Prometheus metrics and optional Langfuse tracing.

## Workflow

1. Load and clean the uploaded dataset.
2. Profile the dataset and assess the requested ML task.
3. Ask the user to confirm the task configuration and target.
4. Generate and validate an experiment plan.
5. Execute candidate training workflows in the E2B sandbox.
6. Validate results and review them through the Critic Agent.
7. Perform bounded revisions or optional optimization when required.
8. Evaluate the selected model on held-out test data.
9. Request final approval, generate reports, and export artifacts.

## System Architecture

PipeMind is organized as a Python application with the following main components:

| Component               | Responsibility                                                                  |
| ----------------------- | ------------------------------------------------------------------------------- |
| Streamlit UI            | Dataset upload, experiment interaction, workflow status, and artifact access    |
| LangGraph Orchestrator  | Workflow state, node transitions, conditional routing, and approval checkpoints |
| AI Agents               | Assessment, planning, execution, criticism, optimization, and reporting         |
| Execution Services      | E2B sandbox integration, code validation, and model execution support           |
| Data and ML Services    | Dataset profiling, preprocessing, validation, and model pipeline construction   |
| Tracking and Monitoring | Experiment tracing, metrics, and observability                                  |
| Registry and Reporting  | Final model export, metadata, and Markdown/PDF reports                          |

## Multi-Agent Components

| Agent / Component     | Responsibility                                                        |
| --------------------- | --------------------------------------------------------------------- |
| Orchestrator          | Coordinates workflow state, routing, approvals, and bounded revisions |
| Assessment Agent      | Assesses the ML task and target configuration                         |
| Planning Agent        | Creates experiment plans and configuration choices                    |
| Execution Agent       | Prepares and runs model-training workflows                            |
| Critic Agent          | Reviews experiment plans and execution results                        |
| Optimization Planner  | Proposes bounded optimization configurations                          |
| Optimization Assessor | Evaluates optimization candidates against the baseline                |
| Reporting Agent       | Produces the final experiment report                                  |

## Technology Stack

| Area                        | Technologies                                               |
| --------------------------- | ---------------------------------------------------------- |
| User Interface              | Streamlit                                                  |
| AI Workflow                 | LangGraph, LangChain                                       |
| LLM Integration             | LangChain OpenAI-compatible integrations, Groq integration |
| Data Processing             | Pandas, NumPy                                              |
| Machine Learning            | Scikit-learn, SciPy                                        |
| Isolated Execution          | E2B Code Interpreter                                       |
| Workflow Checkpoints        | SQLite, LangGraph Checkpoint SQLite                        |
| Configuration and Contracts | Pydantic, python-dotenv                                    |
| Monitoring                  | Prometheus                                                 |
| LLM Observability           | Langfuse (optional)                                        |
| Reporting                   | Markdown, ReportLab                                        |

## Repository Structure

```text
PipeMind/
├── agents/
│   ├── assessment/
│   ├── critic/
│   ├── execution/
│   ├── optimization/
│   ├── planning/
│   └── reporting/
├── application/
│   └── streamlit_runtime.py
├── catalogs/
│   ├── metrics.json
│   ├── models.json
│   ├── optimization.json
│   ├── preprocessing.json
│   └── splits.json
├── config/
├── core/
│   ├── contracts/
│   └── graph/
├── examples/
├── monitoring/
├── outputs/                 # Generated locally; not committed
├── sandbox/
├── services/
│   ├── execution/
│   ├── llm/
│   ├── monitoring/
│   ├── optimization/
│   ├── pipeline_builder/
│   ├── plan_builder/
│   ├── profiling/
│   ├── registry/
│   ├── tracking/
│   └── validation/
├── tracking/                # Local tracking records; not committed
├── ui_assets/
├── app.py                   # Streamlit application entry point
├── run_graph.py             # CLI workflow entry point
├── check_sandbox.py
├── requirements.txt
└── .env.example
```

## Getting Started

### Requirements

- Python version compatible with the installed dependencies.
- An LLM provider API key (for example, OpenRouter or Groq).
- E2B API credentials and a compatible sandbox template.
- Docker is optional for running the monitoring services.

### Installation

Clone the repository and move into its directory:

```bash
git clone https://github.com/habiba239/PipeMind.git
cd PipeMind
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Environment Configuration

Create a local `.env` file based on `.env.example`:

```bash
cp .env.example .env
```

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Configure the required LLM provider settings and E2B credentials. Configure the optional reporting, monitoring, and tracing integrations when needed.

Never commit real API keys, passwords, or credentials.

### Run the Streamlit Application

From the repository root:

```bash
streamlit run app.py
```

Open the local URL displayed by Streamlit in your browser.

### Run the Command-Line Workflow

The Python workflow can also be started directly:

```bash
python run_graph.py examples/sample_churn.csv "Predict customer churn"
```

The workflow may request user input for clarification, assessment approval, optional optimization, and final approval.

### Check the E2B Sandbox

```bash
python check_sandbox.py
```

This checks the sandbox configuration and availability according to the script's implemented checks.

## Model Artifacts and Reports

After final evaluation and user approval, PipeMind exports the selected fitted model and related experiment outputs. Depending on the run configuration, these may include:

- Fitted model pipeline (`model.pkl`).
- Model manifest and metadata.
- Model and preprocessing configurations.
- Experiment results and evaluation metrics.
- Final Markdown and PDF reports.

Generated files are stored under the configured output directory, commonly within `outputs/`.

Exporting a trained model is not the same as deploying it as a live prediction API. PipeMind exports artifacts for external use or deployment.

## Monitoring and Observability

The project includes Prometheus metrics and Grafana configuration for monitoring. Langfuse can be configured for LLM and application tracing.

These integrations are optional and depend on the environment configuration and services being run.

## Project Scope

PipeMind focuses on managing machine-learning experiments through an orchestrated AI workflow, from dataset preparation to final model evaluation and artifact export.

The current repository version provides a Python engine and Streamlit demonstration interface.&#x20;

---

**PipeMind — From raw data to evaluated machine-learning experiments.**
