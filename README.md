# EvidenceMatch — LLM-Powered Resume Matching & Qualification Assessment

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red)
![RAG](https://img.shields.io/badge/Architecture-RAG-orange)
![Ollama](https://img.shields.io/badge/Local_LLM-Ollama-black)
![Groq](https://img.shields.io/badge/Cloud_Inference-Groq-orange)
![Accuracy](https://img.shields.io/badge/Benchmark_Accuracy-86.67%25-brightgreen)
![Precision](https://img.shields.io/badge/Supported_Precision-98.41%25-brightgreen)
![Runtime](https://img.shields.io/badge/Demo_Runtime-16.06s-brightgreen)
![Version](https://img.shields.io/badge/Version-1.2.0-blue)

## Overview

EvidenceMatch is an AI-powered resume matching and qualification assessment system that combines Retrieval-Augmented Generation (RAG), Large Language Models (LLMs), information retrieval, semantic analysis, and deterministic logical reasoning.

Unlike traditional resume matching systems that rely primarily on keyword overlap or similarity scores, EvidenceMatch evaluates individual job qualifications against documented resume evidence and provides transparent, traceable assessments.

The application supports both local and cloud-based LLM inference, allowing users to choose between offline privacy and faster cloud-assisted semantic analysis.

## Project Highlights

| Metric | Result |
|---|---:|
| Classification Accuracy | 86.67% |
| Supported Classification Precision | 98.41% |
| Supported Classification Recall | 87.32% |
| Supported Classification F1 Score | 92.54% |
| Observed Full Resume Processing Time | 16.06 seconds |
| Accuracy Improvement | 30 percentage points |
| Observed Demo Runtime Reduction | 75% |
| Benchmark Qualification Cases | 120 |
| Synthetic Candidate Profiles | 24 |
| Professional Domains Evaluated | 6 |
| Assessment Availability | 100% |

These results were obtained from a synthetic development benchmark and a separate full-length resume demonstration.

## Problem Statement

Traditional Applicant Tracking Systems and resume matching tools frequently rely on keyword extraction, keyword frequency, and similarity-based scoring.

These approaches have several limitations:

- Difficulty understanding semantic relationships.
- Inability to reliably recognize equivalent professional experience.
- Incorrect interpretation of compound job requirements.
- Limited understanding of contextual qualifications.
- Incorrect matching of negatively stated experience.
- Insufficient transparency in generated scores.
- Limited explanation of missing qualifications.
- Difficulty distinguishing related experience from direct supporting evidence.

EvidenceMatch addresses these problems through an evidence-grounded qualification assessment architecture.

## Project Objectives

- Dynamically extract qualifications from job descriptions.
- Distinguish required and preferred qualifications.
- Decompose complex qualifications into atomic conditions.
- Retrieve relevant evidence from candidate resumes.
- Evaluate qualifications using semantic reasoning.
- Preserve original resume evidence and citations.
- Identify fully supported, partially supported, and unestablished qualifications.
- Support multiple professional industries.
- Reduce processing time while maintaining classification quality.
- Provide an accessible application using free local tools and free-tier cloud inference.

## Key Features

### Dynamic Qualification Extraction

Automatically identifies qualification statements from job descriptions without requiring a predefined industry-specific skill dictionary.

### Atomic Qualification Decomposition

Decomposes supported compound qualification structures into individual conditions using AND and OR operators.

For example:

    Experience deploying applications using Docker and either AWS or Azure.

Logical representation:

    Docker AND (AWS OR Azure)

This enables condition-level evaluation rather than treating the entire qualification as a single keyword query.

Complex linguistic structures may still require manual review.

### Evidence-Based Retrieval

Uses information retrieval techniques to identify relevant passages across the resume.

Supported retrieval methods include:

- BM25 ranking
- TF-IDF similarity
- Reciprocal Rank Fusion
- Rare-term retrieval prioritization
- Optional embedding-based retrieval

### Semantic Qualification Assessment

Uses Large Language Models to evaluate the relationship between job qualifications and retrieved resume evidence.

The system produces three qualification classifications:

| Classification | Definition |
|---|---|
| Supported | Available resume evidence sufficiently establishes the qualification. |
| Partial | Relevant evidence exists, but one or more required conditions are not established. |
| Not Established | Sufficient supporting evidence was not identified. |

Not Established does not necessarily mean that a candidate lacks a skill. It indicates that sufficient evidence was not identified in the submitted document.

### Evidence Traceability

Every supported assessment is associated with traceable resume evidence.

Evidence records include:

- Evidence identifier
- Resume section
- Original supporting passage
- Qualification classification
- Assessment explanation
- Missing conditions, where identified
- Manual review flags

Citation validation checks whether cited evidence originates from the resume. It does not independently guarantee semantic correctness.

### Adaptive Evidence Recovery

The system can selectively reassess incomplete or uncertain qualifications using additional retrieved evidence.

This reduces reliance on the initial assessment and provides a mechanism for recovering some missing responses.

### Multiple Resume Analysis

Supports uploading and evaluating multiple resumes against a common job description.

Supported document formats:

- PDF
- DOCX
- TXT

PDF files must contain extractable text.

### Dual Inference Architecture

EvidenceMatch supports two inference providers.

| Feature | Local Mode | Cloud Mode |
|---|---|---|
| Inference Provider | Ollama | Groq |
| Model | Qwen 2.5 3B | GPT-OSS 120B |
| Internet Required for Inference | No | Yes |
| Resume Processing | Local | Selected evidence transmitted to Groq |
| API Cost | No API charges | Free-tier limits apply |
| Primary Advantage | Privacy and offline operation | Semantic performance and speed |

### Analysis Modes

**Fast Mode**

Designed for efficient qualification assessment using batched model inference.

**Deep Mode**

Designed to allow additional targeted reassessment of uncertain qualifications where applicable.

### Interactive User Interface

The Streamlit application provides:

- Resume upload interface
- Job description input
- Inference provider selection
- Model configuration
- Analysis mode selection
- Retrieval configuration
- Analysis progress reporting
- Qualification-level results
- Evidence inspection
- PDF report export
- JSON report export

## System Architecture

```mermaid
flowchart TD
    A[Resume Upload] --> C[Document Parsing]
    B[Job Description] --> D[Qualification Extraction]
    D --> E[Atomic Qualification Decomposition]
    C --> F[Resume Chunking and Evidence Indexing]
    E --> G[Evidence Retrieval]
    F --> G
    G --> H{Inference Provider}
    H --> I[Local Ollama Qwen 2.5 3B]
    H --> J[Groq GPT-OSS 120B]
    I --> K[Semantic Qualification Assessment]
    J --> K
    K --> L[Citation Validation]
    L --> M[Adaptive Evidence Recovery]
    M --> N[Deterministic Logical Aggregation]
    N --> O[Qualification Assessment Report]
    O --> P[Streamlit Dashboard]
    O --> Q[PDF and JSON Export]
```

## System Workflow

### Stage 1: Document Ingestion

Extracts text from uploaded resumes and organizes it into relevant evidence passages.

### Stage 2: Qualification Extraction

Identifies job requirements and distinguishes required qualifications from preferred qualifications.

### Stage 3: Logical Decomposition

Breaks supported compound requirements into atomic qualification conditions.

### Stage 4: Evidence Indexing and Retrieval

Indexes resume passages and retrieves the most relevant evidence for each atomic qualification.

### Stage 5: Semantic Assessment

Evaluates retrieved evidence using the selected local or cloud language model.

### Stage 6: Citation Validation

Validates evidence identifiers and preserves original resume passages.

### Stage 7: Adaptive Recovery

Selectively reassesses uncertain or incomplete assessments where applicable.

### Stage 8: Logical Aggregation

Combines atomic qualification classifications using AND and OR relationships.

### Stage 9: Report Generation

Generates structured qualification assessment reports, evidence citations, review indicators, and performance diagnostics.

## Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python |
| Development Environment | Visual Studio Code |
| Frontend | Streamlit |
| Local Model Runtime | Ollama |
| Local LLM | Qwen 2.5 3B |
| Cloud Inference Provider | Groq |
| Cloud LLM | GPT-OSS 120B |
| Information Retrieval | BM25 and TF-IDF |
| Rank Fusion | Reciprocal Rank Fusion |
| Optional Semantic Retrieval | Sentence Transformers |
| Document Processing | PyPDF and python-docx |
| Data Processing | NumPy and scikit-learn |
| Report Formats | PDF and JSON |
| Testing Framework | Pytest |
| Version Control | Git and GitHub |

## Repository Structure

    resume-matching-rag-system/
    |
    |-- app.py
    |-- README.md
    |-- LICENSE
    |-- requirements.txt
    |-- requirements-dense.txt
    |-- pytest.ini
    |-- run_mac.command
    |
    |-- resume_evidence/
    |   |-- __init__.py
    |   |-- cli.py
    |   |-- config.py
    |   |-- documents.py
    |   |-- engine.py
    |   |-- groq_client.py
    |   |-- ollama.py
    |   |-- reports.py
    |   |-- requirements_engine.py
    |   |-- retrieval.py
    |   |-- semantic.py
    |
    |-- evaluation/
    |   |-- build_dataset.py
    |   |-- cases.json
    |   |-- run.py
    |
    |-- scripts/
    |
    |-- tests/
    |   |-- test_documents.py
    |   |-- test_engine.py
    |   |-- test_indexed_extraction.py
    |   |-- test_integrity.py
    |   |-- test_logic.py
    |   |-- test_recovery.py
    |   |-- test_retrieval.py
    |   |-- test_strict_evidence.py

Legacy implementation files are retained in the repository to preserve the project's development history. The current application entry point is app.py.

## Experimental Evaluation

To evaluate classification performance across different professional domains, a structured synthetic benchmark was developed.

The benchmark contains:

- 120 qualification assessment cases
- 24 synthetic candidate profiles
- 6 professional domains
- 3 expected classification categories

The dataset includes:

- Direct qualification matches
- Semantic paraphrases
- Partial qualification matches
- Negative evidence
- Explicit negation
- Alternative technologies
- Compound AND/OR qualifications
- Misleading keyword matches
- Cross-domain contextual ambiguity

### Benchmark Distribution

| Professional Domain | Candidate Profiles | Qualification Cases |
|---|---:|---:|
| AI/ML Engineering | 4 | 20 |
| Data Engineering | 4 | 20 |
| Product Management | 4 | 20 |
| Finance and Accounting | 4 | 20 |
| Healthcare Administration | 4 | 20 |
| Operations Management | 4 | 20 |
| Total | 24 | 120 |

### Expected Classification Distribution

| Classification | Cases |
|---|---:|
| Supported | 71 |
| Partial | 12 |
| Not Established | 37 |
| Total | 120 |

## Benchmark Results

### Local vs Cloud-Assisted Architecture

| Evaluation Metric | V1.1.3 Local | V1.2.0 Cloud |
|---|---:|---:|
| Classification Accuracy | 56.67% | 86.67% |
| Correct Classifications | 68/120 | 104/120 |
| Supported Precision | 97.30% | 98.41% |
| Supported Recall | 50.70% | 87.32% |
| Supported F1 Score | 66.67% | 92.54% |
| Assessment Availability | 97.50% | 100% |
| Incorrect or Unavailable Results | 52 | 16 |
| Full Resume Demo Runtime | 64.21s | 16.06s |

### Key Improvements

- Classification accuracy improved by 30 percentage points.
- Relative classification accuracy improved by approximately 52.94%.
- Supported classification recall improved by 36.62 percentage points.
- Supported F1 score improved by 25.87 percentage points.
- Incorrect or unavailable results decreased by 69.23%.
- Observed full-resume processing time decreased by approximately 75%.
- All 120 cloud benchmark assessments completed successfully.

The comparison reflects changes in both the inference model and semantic validation approach. The full-resume demonstrations also used different analysis modes.

## Cross-Industry Performance

| Professional Domain | Local Accuracy | Cloud Accuracy | Improvement |
|---|---:|---:|---:|
| AI/ML Engineering | 80% | 85% | +5 pp |
| Data Engineering | 60% | 95% | +35 pp |
| Product Management | 50% | 80% | +30 pp |
| Finance and Accounting | 35% | 85% | +50 pp |
| Healthcare Administration | 55% | 85% | +30 pp |
| Operations Management | 60% | 90% | +30 pp |
| Overall | 56.67% | 86.67% | +30 pp |

The cloud-assisted implementation improved classification accuracy across all six evaluated professional domains.

## Cloud Model Confusion Matrix

Rows represent expected classifications. Columns represent predicted classifications.

| Expected / Predicted | Supported | Partial | Not Established |
|---|---:|---:|---:|
| Supported | 62 | 9 | 0 |
| Partial | 0 | 6 | 6 |
| Not Established | 1 | 0 | 36 |

### Classification-Level Metrics

| Classification | Precision | Recall | F1 Score |
|---|---:|---:|---:|
| Supported | 98.41% | 87.32% | 92.54% |
| Partial | 40.00% | 50.00% | 44.44% |
| Not Established | 85.71% | 97.30% | 91.14% |
| Macro Average | 74.71% | 78.21% | 76.04% |

## Performance Optimization

The project underwent multiple development iterations to improve computational efficiency and evidence quality.

| Version | Observed Demo Runtime |
|---|---:|
| EvidenceMatch V1.0 | 73.27 seconds |
| EvidenceMatch V1.1 | 87.19 seconds |
| EvidenceMatch V1.1.1 | 39.64 seconds |
| EvidenceMatch V1.1.2 | 65.79 seconds |
| EvidenceMatch V1.1.3 | 64.21 seconds |
| EvidenceMatch V1.2.0 Cloud | 16.06 seconds |

These observations represent development runs rather than statistically controlled latency experiments.

Optimization techniques include:

- Batched LLM inference
- Compact structured model responses
- Evidence identifier-based citations
- Deterministic requirement decomposition
- Global resume evidence retrieval
- Selective evidence recovery
- Reduced redundant inference calls
- Cloud-accelerated inference

## Installation

### Prerequisites

- Python 3.10 or compatible newer version
- Git
- Visual Studio Code or another code editor
- Ollama for local inference
- Internet connection and Groq API key for cloud inference

### Step 1: Clone the Repository

```bash
git clone https://github.com/nayanpreet/resume-matching-rag-system.git
cd resume-matching-rag-system
```

### Step 2: Create a Virtual Environment

```bash
python3 -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Optional embedding-based retrieval dependencies:

```bash
python -m pip install -r requirements-dense.txt
```

## Running the Application

### Option 1: Local Inference

Install Ollama:

https://ollama.com

Download the local model:

```bash
ollama pull qwen2.5:3b
```

Ensure the Ollama service is running.

Launch the application:

```bash
streamlit run app.py
```

Select the following settings:

- Inference Provider: Local Ollama
- Model: qwen2.5:3b
- Analysis Mode: Fast
- Retrieval Method: Lexical BM25 + TF-IDF

### Option 2: Cloud Inference

Create a Groq API key:

https://console.groq.com/keys

Configure the API key securely on macOS using zsh:

```bash
read -s "GROQ_API_KEY?Enter Groq API key: "
export GROQ_API_KEY
echo
```

Alternatively, configure it using an environment variable in your operating system.

Never publish or commit an actual API key to GitHub.

Launch the application:

```bash
streamlit run app.py
```

Select:

- Inference Provider: Groq Cloud
- Model: openai/gpt-oss-120b
- Analysis Mode: Fast
- Retrieval Method: Lexical BM25 + TF-IDF

Enable cloud-processing consent before analyzing documents.

Cloud inference is subject to provider availability, model availability, and free-tier usage limits.

## How to Use EvidenceMatch

1. Launch the Streamlit application.
2. Upload one or more resumes.
3. Paste the complete job description.
4. Select an inference provider.
5. Configure the language model.
6. Select the analysis mode.
7. Choose the retrieval method.
8. Provide cloud-processing consent if required.
9. Click Analyze Resumes.
10. Review individual qualification assessments.
11. Inspect supporting evidence and missing conditions.
12. Export the assessment report as PDF or JSON.

## Running Automated Tests

```bash
python -m pytest tests/ -q
```

The development version passed 44 automated regression tests before the final cloud benchmark.

The test suite covers:

- Document ingestion
- Requirement extraction
- Logical decomposition
- Evidence retrieval
- Citation validation
- Qualification aggregation
- Adaptive evidence recovery
- Evidence integrity

## Running the Evaluation Benchmark

The evaluation directory contains a synthetic benchmark dataset and an automated evaluation script.

Run the local benchmark:

```bash
python evaluation/run.py
```

Run the cloud benchmark:

```bash
python evaluation/run.py --cloud --output evaluation/cloud_baseline.json
```

Run a smaller preliminary cloud benchmark:

```bash
python evaluation/run.py --cloud --limit 4 --output evaluation/cloud_preliminary.json
```

The evaluation framework generates structured results containing:

- Classification accuracy
- Precision and recall
- Confusion matrix
- Domain-specific performance
- Individual qualification predictions
- Supporting evidence
- Processing times
- Assessment availability
- Execution errors

## Evaluation Methodology

Classification accuracy measures the proportion of qualification assessments matching the expected benchmark labels.

    Accuracy = Correct Classifications / Total Classifications

Supported classification precision measures how frequently qualifications predicted as Supported match the expected Supported label.

    Precision = True Positives / (True Positives + False Positives)

Supported classification recall measures how frequently genuinely supported benchmark qualifications are correctly identified.

    Recall = True Positives / (True Positives + False Negatives)

The F1 score represents the harmonic mean of precision and recall.

    F1 = 2 * (Precision * Recall) / (Precision + Recall)

The same synthetic qualification dataset was used for the local and cloud-assisted evaluation to maintain comparability.

## Research Findings

### Semantic Understanding

The cloud-assisted system improved recognition of equivalent professional experience expressed through different terminology.

Examples include:

| Job Qualification | Equivalent Resume Evidence |
|---|---|
| Data quality checks | Implemented schema and null checks |
| Financial forecasting | Projected future cash flows and expenses |
| Inventory management | Managed stock levels and replenishment |
| Bank reconciliation | Matched bank transactions to ledger records |
| Patient appointment scheduling | Booked clinic visits |
| Supplier negotiations | Negotiated vendor agreement terms |

### Negation Handling

The cloud-assisted system successfully resolved a benchmark case involving explicitly negated Spark experience.

For the qualification requiring both Python and Spark, a resume stating that Python scripts were written without Spark was classified as Partial rather than Supported.

### Evidence Transparency

The system preserves original resume passages, allowing users to inspect the evidence underlying qualification classifications.

### Remaining Classification Errors

The final cloud benchmark contained 16 incorrect classifications:

- Nine supported qualifications classified as Partial.
- Six partial qualifications classified as Not Established.
- One not-established qualification classified as Supported.

The primary remaining challenges involve compound qualification decomposition, partial-match recognition, and contextual ambiguity.

## Privacy and Responsible AI

EvidenceMatch is designed as a transparent resume self-assessment application.

### Local Mode

- Processes resume documents locally.
- Supports offline inference after downloading the required model.
- Does not require a paid API service.

### Cloud Mode

- Transmits selected resume evidence and job descriptions to Groq.
- Requires explicit user consent.
- Requires a secure API key.
- Is subject to external provider data-handling policies.

Users should remove unnecessary personal information before using cloud inference.

Private resumes, credentials, and generated personal assessment reports should not be committed to the public repository.

## Current Limitations

- Evaluation is based on synthetic, assistant-labelled qualification cases.
- Benchmark labels have not been independently validated by domain experts.
- Some expected benchmark classifications are contextually ambiguous.
- Real-world accuracy has not been established.
- The benchmark is a development dataset rather than an independent held-out evaluation.
- Complex qualification decomposition remains imperfect.
- Partial qualification recognition requires improvement.
- Employment duration is not independently calculated or verified.
- Expected degree completion may require manual confirmation.
- Citation validation establishes source provenance rather than semantic truth.
- Independent Natural Language Inference verification is not integrated.
- Cloud inference depends on internet access and provider availability.
- Runtime varies according to hardware, model, document length, and API conditions.

## Future Enhancements

- Independent Natural Language Inference verification
- Improved compound qualification decomposition
- Advanced hybrid semantic retrieval
- Employment duration verification
- Degree completion validation
- Context-aware qualification assessment
- Human-labelled evaluation datasets
- Independent held-out benchmarking
- Larger real-world evaluation studies
- Improved qualification gap explanations
- Career development recommendations
- Resume improvement suggestions
- Interactive resume question-answering
- Enhanced assessment history and comparison

## Conclusion

EvidenceMatch demonstrates the application of Large Language Models and Retrieval-Augmented Generation to evidence-grounded resume matching.

The cloud-assisted implementation achieved 86.67% classification accuracy and 98.41% supported classification precision across 120 synthetic qualification cases spanning six professional domains.

Compared with the previous local implementation, the cloud-assisted version improved classification accuracy by 30 percentage points and reduced observed full-resume processing time from 64.21 seconds to 16.06 seconds.

The project demonstrates how semantic assessment, evidence retrieval, and logical qualification decomposition can improve transparency and reduce reliance on conventional keyword matching.

Further independent evaluation is required before drawing conclusions about real-world recruitment performance.

## Disclaimer

EvidenceMatch is intended for educational purposes and evidence-based resume self-assessment.

It is not an automated hiring decision system, a replacement for professional recruiters, or a predictor of employment probability.

Qualification assessments reflect available document evidence and model judgments. They should be reviewed by users before making consequential decisions.

## License

This project is distributed under the license included in the repository.

## Author

**Nayanpreet Chhabra**

Master of Science in Information Systems  
Binghamton University, State University of New York

GitHub: https://github.com/nayanpreet

Portfolio: https://nayanpreet.github.io/

---

**EvidenceMatch V1.2.0 — Cloud Preview**

Evidence-Grounded Intelligence for Transparent Resume Assessment.