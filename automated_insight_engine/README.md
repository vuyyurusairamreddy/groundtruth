# Automated Insight Engine

**H-001 | The Automated Insight Engine**

Transform raw data into executive-ready reports with AI-powered CrewAI agents.

An automated data pipeline using CrewAI agent architecture that ingests data from multiple sources (CSV, SQL, JSON, Images, Logs, Unstructured Text), performs intelligent analysis, generates AI-powered insights using LLM (GPT-4o or Gemini), and outputs beautiful PDF/PowerPoint reports - all orchestrated by specialized AI agents.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![CrewAI](https://img.shields.io/badge/CrewAI-Agent%20Framework-purple.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## Table of Contents

- [Features](#features)
- [CrewAI Agent Architecture](#crewai-agent-architecture)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Streamlit Web Interface](#streamlit-web-interface)
- [Configuration](#configuration)
- [Usage Examples](#usage-examples)
- [Supported File Types](#supported-file-types)
- [API Reference](#api-reference)
- [Project Structure](#project-structure)

---

## Features

### CrewAI Agent Architecture
- **Modular Design**: Four specialized agents working together
- **Data Ingestion Agent**: Expert in loading multi-format data
- **Data Analysis Agent**: Specializes in metrics and anomaly detection
- **Insight Generation Agent**: Creates AI-powered insights
- **Report Generation Agent**: Produces professional reports

### Data Ingestion (Multi-Format Support)

**Structured Data:**
- CSV files with automatic schema detection
- JSON files (records and nested structures)
- Excel files (.xlsx, .xls) with sheet selection
- SQL databases (SQLite, PostgreSQL, MySQL via SQLAlchemy)

**Images:**
- PNG, JPG, JPEG, GIF, BMP, WebP formats
- Automatic dimension detection
- Base64 encoding for report embedding

**Logs:**
- Standard log format parsing (timestamp, level, message)
- Apache/Nginx log format support
- Custom log pattern recognition

**Unstructured Data:**
- Plain text files (.txt)
- Markdown files (.md)
- HTML files
- Raw binary files

### Data Analysis
- **Pre-built AdTech metrics**: CTR, ROAS, CPA, Conversion Rate
- **Time-series aggregation**: Daily, weekly, monthly rollups
- **Anomaly detection**: Statistical outlier identification
- **Period comparison**: Week-over-week, month-over-month analysis

### Chart Generation (NEW)
- **Automated charts**: Line charts, bar charts, pie charts from your data
- **Correlation heatmaps**: Visualize relationships between metrics
- **Embedded in reports**: Charts automatically included in PDF/PPTX
- **Publication-quality**: Clean, professional matplotlib visualizations

### AI-Powered Insights
- **LLM Integration**: OpenAI GPT-4o or Google Gemini
- **Executive summaries**: High-level business narratives
- **Key insights**: Top 5 data-driven insights
- **Anomaly detection**: AI-identified unusual patterns
- **Actionable recommendations**: Data-driven strategy suggestions
- **Mock mode**: Demo without API keys for testing

### Report Generation
- **PDF Reports**: Professional documents with charts, tables, KPI dashboards, and embedded images
- **PowerPoint Decks**: Executive-ready slide presentations with KPI boxes
- **Chart embedding**: Auto-generated charts included in reports
- **Image embedding**: Include uploaded images directly in reports
- **Log summaries**: Include parsed log data and unstructured content
- **Weekly summaries**: Aggregated performance tables

### Streamlit Web Interface
- **Drag-and-drop upload**: Upload multiple files at once
- **Agent status tracking**: Watch each agent process your data
- **Real-time preview**: View data, images, and logs before processing
- **One-click generation**: Generate PDF and PPTX with a single click
- **Direct download**: Download reports directly from browser

---

## CrewAI Agent Architecture

```
+====================================================================+
|                    AUTOMATED INSIGHT ENGINE                         |
|                      (CrewAI Agent Architecture)                    |
+====================================================================+
|                                                                     |
|  INPUT DATA                                                         |
|  +----------+ +----------+ +----------+ +----------+ +----------+   |
|  | CSV/JSON | | Excel/   | |  Images  | |   Logs   | |  Text/   |   |
|  |          | |   SQL    | | PNG/JPG  | |   .log   | |  .txt    |   |
|  +----+-----+ +----+-----+ +----+-----+ +----+-----+ +----+-----+   |
|       |            |            |            |            |         |
|       +------------+------------+------------+------------+         |
|                              |                                      |
|  +--------------------------v---------------------------+          |
|  |              DATA INGESTION AGENT                     |          |
|  |  Role: Data Ingestion Specialist                      |          |
|  |  Tools: load_csv, load_json, load_excel, load_image,  |          |
|  |         load_log_file, load_text_file, auto_detect    |          |
|  +---------------------------+---------------------------+          |
|                              |                                      |
|                              v                                      |
|  +---------------------------+---------------------------+          |
|  |              DATA ANALYSIS AGENT                      |          |
|  |  Role: Senior Data Analyst                            |          |
|  |  Tools: analyze_dataframe, calculate_adtech_metrics,  |          |
|  |         detect_anomalies, compare_periods,            |          |
|  |         generate_summary_statistics                   |          |
|  +---------------------------+---------------------------+          |
|                              |                                      |
|                              v                                      |
|  +---------------------------+---------------------------+          |
|  |              CHART GENERATOR (Matplotlib)             |          |
|  |  Functions: line_chart, bar_chart, pie_chart,         |          |
|  |             correlation_heatmap, generate_all_charts  |          |
|  +---------------------------+---------------------------+          |
|                              |                                      |
|                              v                                      |
|  +---------------------------+---------------------------+          |
|  |           INSIGHT GENERATION AGENT                    |          |
|  |  Role: AI Insight Analyst                             |          |
|  |  Tools: executive_summary, campaign_insights,         |          |
|  |         trend_analysis, generate_recommendations,     |          |
|  |         custom_query                                  |          |
|  |  LLM: OpenAI GPT-4o / Google Gemini / Mock            |          |
|  +---------------------------+---------------------------+          |
|                              |                                      |
|                              v                                      |
|  +---------------------------+---------------------------+          |
|  |           REPORT GENERATION AGENT                     |          |
|  |  Role: Report Generation Specialist                   |          |
|  |  Tools: generate_pdf, generate_powerpoint,            |          |
|  |         list_generated_files                          |          |
|  +---------------------------+---------------------------+          |
|                              |                                      |
|              +---------------+---------------+                      |
|              v                               v                      |
|       +------+------+                 +------+------+               |
|       |  PDF Report |                 | PowerPoint  |               |
|       |    (.pdf)   |                 |   (.pptx)   |               |
|       +-------------+                 +-------------+               |
|                                                                     |
+=====================================================================+
```

---

## Installation

### Prerequisites
- Python 3.9 or higher
- pip package manager

### Step 1: Clone/Setup the Project

```bash
cd automated_insight_engine
```

### Step 2: Create Virtual Environment (Recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure API Keys (Optional)

For AI-powered insights, set up your API key:

```bash
# For OpenAI
set OPENAI_API_KEY=your-api-key-here      # Windows
export OPENAI_API_KEY=your-api-key-here   # macOS/Linux

# For Google Gemini
set GOOGLE_API_KEY=your-api-key-here      # Windows
export GOOGLE_API_KEY=your-api-key-here   # macOS/Linux
```

Note: You can run the demo mode without API keys using the mock AI provider.

---

## Quick Start

### Option 1: Streamlit Interface (Recommended)

```bash
streamlit run app.py
```

This opens a web browser with the CrewAI-powered interface where you can:
1. Upload multiple files (CSV, images, logs, etc.) at once
2. Preview your data before processing
3. Watch the 4 specialized agents process your data
4. Generate and download PDF/PPTX reports

### Option 2: Command Line Demo

```bash
python main.py --demo
```

This will:
1. Initialize all 4 CrewAI agents
2. Generate sample AdTech data
3. Run the complete agent pipeline
4. Create PDF and PowerPoint reports in the output/ folder

### Option 3: Run with Your Own Data

```bash
python main.py --files data/sales.csv data/logs.txt --use-mock-ai
```

### Option 4: Run with Real AI (Requires API Key)

```bash
python main.py --files data/your_data.csv
```

---

## Streamlit Web Interface

The Streamlit frontend provides a user-friendly way to interact with the CrewAI agents.

### Running the Web Interface

```bash
streamlit run app.py
```

The interface will open at http://localhost:8501

### Features

**Step 1: Upload Your Data**
- Drag and drop multiple files at once
- Supported formats: CSV, JSON, Excel, PNG, JPG, GIF, LOG, TXT, MD
- Or load demo data with one click

**Step 2: Data Preview**
- View structured data in tables
- Preview images directly in browser
- Inspect log file entries
- Read unstructured text content

**Step 3: Agent Pipeline**
- Watch Data Ingestion Agent load your files
- See Data Analysis Agent calculate metrics
- View Insight Generation Agent create summaries
- Monitor Report Generation Agent build outputs

**Step 4: Download Reports**
- Download generated PDF report
- Download generated PowerPoint presentation
- Preview AI-generated insights

---

## Configuration

### Using YAML Configuration

Create or edit config.yaml:

```yaml
# Report Settings
report_title: "Weekly Performance Report"
report_period: "December 2024"

# Output
output_dir: "output"
output_formats:
  - pdf
  - pptx

# Data Sources
data_sources:
  - name: ads
    source_type: csv
    path: "data/ad_performance.csv"
  
  - name: traffic
    source_type: csv
    path: "data/foot_traffic.csv"
  
  - name: dashboard
    source_type: image
    path: "data/dashboard.png"
  
  - name: server_log
    source_type: log
    path: "data/app.log"

# AI Configuration
ai:
  provider: "openai"  # or "gemini"
  model: "gpt-4o"
  use_mock: false
```

### Command Line Options

```bash
python main.py [OPTIONS]

Options:
  --demo                 Run with sample data
  --files PATH [PATH...] Input files to process
  --config, -c PATH      Path to config file (YAML/JSON)
  --output-dir, -o PATH  Output directory (default: output)
  --use-mock-ai          Use mock AI provider (no API key needed)
  --verbose              Enable verbose agent output
```

---

## Usage Examples

### Example 1: Using Streamlit (Web Interface)

```bash
streamlit run app.py
```

Then in the browser:
1. Upload your CSV files, images, and log files
2. Click "Load Demo Data" for quick testing
3. Configure report settings in sidebar
4. Click "Generate Report"
5. Download your PDF and PowerPoint files

### Example 2: Using InsightEngineCrew (Python)

```python
from src.agents import InsightEngineCrew

# Initialize the crew orchestrator
crew = InsightEngineCrew(
    output_dir="output",
    verbose=True,
    use_mock_ai=True  # Set False for real AI
)

# Run the complete pipeline
result = crew.kickoff(
    data_sources=["data/sales.csv", "data/server.log", "data/chart.png"],
    generate_pdf=True,
    generate_pptx=True,
    report_title="Q4 Performance Report"
)

# Access results
print(f"Analysis: {result.analysis_results}")
print(f"Insights: {result.generated_insights}")
print(f"Reports: {result.report_paths}")
```

### Example 3: Using Individual Agents

```python
from src.agents import (
    DataIngestionAgent,
    DataAnalysisAgent,
    InsightGenerationAgent,
    ReportGenerationAgent
)

# Step 1: Data Ingestion Agent
ingestion_agent = DataIngestionAgent()
data = ingestion_agent.load_csv("data/campaigns.csv")
images = ingestion_agent.load_image("data/dashboard.png")
logs = ingestion_agent.load_log_file("data/server.log")

# Step 2: Data Analysis Agent
analysis_agent = DataAnalysisAgent()
metrics = analysis_agent.calculate_adtech_metrics(data)
anomalies = analysis_agent.detect_anomalies(data, columns=["clicks", "revenue"])
summary = analysis_agent.generate_summary_statistics(data)

# Step 3: Insight Generation Agent
insight_agent = InsightGenerationAgent(use_mock=True)
executive_summary = insight_agent.executive_summary(summary)
recommendations = insight_agent.generate_recommendations(metrics)

# Step 4: Report Generation Agent
report_agent = ReportGenerationAgent(output_dir="output")
pdf_path = report_agent.generate_pdf(
    analyses={"summary": summary, "metrics": metrics},
    insights={"executive_summary": executive_summary},
    title="Campaign Analysis Report"
)
```

### Example 4: From Uploaded Bytes (Web Apps)

```python
from src.agents import DataIngestionAgent

agent = DataIngestionAgent()

# Add data from file upload bytes
file_bytes = uploaded_file.read()
filename = uploaded_file.name

df = agent.load_from_bytes(file_bytes, filename)
```

---

## Supported File Types

| Category | Extensions | Description |
|----------|------------|-------------|
| Structured | .csv | Comma-separated values |
| Structured | .json | JSON data files |
| Structured | .xlsx, .xls | Excel spreadsheets |
| Images | .png, .jpg, .jpeg | Standard image formats |
| Images | .gif, .bmp, .webp | Additional image formats |
| Logs | .log | Log files (auto-parsed) |
| Text | .txt | Plain text files |
| Text | .md | Markdown files |
| Text | .html, .htm | HTML files |
| Raw | any | Binary files (base64 encoded) |

---

## API Reference

### InsightEngineCrew (Orchestrator)

```python
from src.agents import InsightEngineCrew

# Initialize the crew
crew = InsightEngineCrew(
    output_dir="output",
    verbose=True,
    use_mock_ai=False  # Set True for testing without API
)

# Run with configuration
result = crew.kickoff(
    data_sources=["data/sales.csv", "data/logs.txt"],
    generate_pdf=True,
    generate_pptx=True,
    report_title="Q4 Analysis Report"
)

# Access results
print(result.analysis_results)  # Analysis data
print(result.generated_insights)  # AI insights
print(result.report_paths)  # Generated file paths
```

### DataIngestionAgent

```python
from src.agents import DataIngestionAgent

agent = DataIngestionAgent()

# Tools
df = agent.load_csv("data/file.csv")
df = agent.load_json("data/file.json")
df = agent.load_excel("data/file.xlsx", sheet_name="Sheet1")
image_data = agent.load_image("data/image.png")
log_df = agent.load_log_file("data/app.log")
content = agent.load_text_file("data/notes.txt")
all_data = agent.load_from_directory("data/", pattern="*.csv")
```

### DataAnalysisAgent

```python
from src.agents import DataAnalysisAgent

agent = DataAnalysisAgent()

# Tools
stats = agent.analyze_dataframe(df, analysis_type="comprehensive")
metrics = agent.calculate_adtech_metrics(df)
anomalies = agent.detect_anomalies(df, columns=["revenue", "clicks"])
comparison = agent.compare_periods(df, date_column="date")
summary = agent.generate_summary_statistics(df)
```

### InsightGenerationAgent

```python
from src.agents import InsightGenerationAgent

agent = InsightGenerationAgent(use_mock=False)

# Tools
summary = agent.executive_summary(analysis_data)
campaign_insights = agent.campaign_insights(data, metrics)
trends = agent.trend_analysis(data, time_column="date")
recommendations = agent.generate_recommendations(analysis_data)
custom = agent.custom_query(data, "What drove revenue growth?")
```

### ReportGenerationAgent

```python
from src.agents import ReportGenerationAgent

agent = ReportGenerationAgent(output_dir="output")

# Tools
pdf_path = agent.generate_pdf(
    analyses=analysis_results,
    insights=insights_dict,
    title="Executive Report",
    images=image_dict
)

pptx_path = agent.generate_powerpoint(
    analyses=analysis_results,
    insights=insights_dict,
    title="Board Presentation"
)

files = agent.list_generated_files()
```

---

## Project Structure

```
automated_insight_engine/
|-- app.py                     # Streamlit web interface
|-- main.py                    # CLI pipeline orchestrator
|-- config.yaml                # YAML configuration template
|-- config.json                # JSON configuration template
|-- requirements.txt           # Python dependencies
|-- README.md                  # This file
|
|-- src/                       # Source code modules
|   |-- __init__.py
|   |
|   +-- agents/                # CrewAI Agent Architecture
|       |-- __init__.py        # Agent exports
|       |-- data_ingestion_agent.py    # Data Ingestion Specialist
|       |-- data_analysis_agent.py     # Senior Data Analyst
|       |-- insight_generation_agent.py # AI Insight Analyst
|       |-- report_generation_agent.py  # Report Generation Specialist
|       +-- crew_orchestrator.py        # Agent Orchestration
|
|-- data/                      # Input data directory
|   |-- ad_performance.csv     # Sample ad data (generated)
|   |-- foot_traffic.csv       # Sample traffic data (generated)
|   |-- weather.csv            # Sample weather data (generated)
|   +-- (your uploaded files)
|
+-- output/                    # Generated reports
    |-- report_YYYYMMDD.pdf
    +-- presentation_YYYYMMDD.pptx
```

---

## Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| OPENAI_API_KEY | OpenAI API key for GPT-4o | For AI insights |
| GOOGLE_API_KEY | Google API key for Gemini | Alternative AI |

---

## Supported Metrics (AdTech)

| Metric | Description | Formula |
|--------|-------------|---------|
| CTR | Click-Through Rate | Clicks / Impressions x 100 |
| CVR | Conversion Rate | Conversions / Clicks x 100 |
| ROAS | Return on Ad Spend | Revenue / Spend |
| CPA | Cost Per Acquisition | Spend / Conversions |
| CPC | Cost Per Click | Spend / Clicks |

---

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

---

## License

MIT License - feel free to use this project for your hackathon.

---

## Built for Hackathon

**Track**: Data Engineering and Analytics  
**Challenge**: H-001 - The Automated Insight Engine

This solution addresses the challenge of automating weekly performance reports for AdTech clients by:
- Using CrewAI agent architecture for modular, intelligent processing
- Ingesting data from multiple sources simultaneously (CSV, SQL, images, logs, raw data)
- Four specialized agents: Ingestion, Analysis, Insight, Report
- Using AI (GPT-4o/Gemini) for natural language insights
- Generating downloadable PDF/PowerPoint reports
- Providing an easy-to-use Streamlit web interface

---

Built with CrewAI for intelligent data-driven decision making
