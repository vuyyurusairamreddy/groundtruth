"""
Automated Insight Engine - Streamlit Web Interface (CrewAI Version)

A web-based interface for the Automated Insight Engine using CrewAI agents.

Run with:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
from pathlib import Path
import sys
import io
import base64
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

# Page configuration
st.set_page_config(
    page_title="Automated Insight Engine",
    page_icon="chart_with_upwards_trend",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1a73e8;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #5f6368;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 1rem;
        border-left: 4px solid #1a73e8;
    }
    .success-box {
        background-color: #e6f4ea;
        border-left: 4px solid #34a853;
        padding: 1rem;
        border-radius: 4px;
    }
    .agent-card {
        background-color: #e8f0fe;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize session state variables."""
    if 'uploaded_files_data' not in st.session_state:
        st.session_state.uploaded_files_data = []
    if 'pipeline_result' not in st.session_state:
        st.session_state.pipeline_result = None
    if 'generated_files' not in st.session_state:
        st.session_state.generated_files = {}


def render_header():
    """Render the page header."""
    st.markdown('<p class="main-header">Automated Insight Engine</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Transform raw data into executive-ready reports with CrewAI agents</p>', unsafe_allow_html=True)
    
    # Agent overview
    with st.expander("About CrewAI Agent Architecture", expanded=False):
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown("""
            <div class="agent-card">
            <strong>Data Ingestion Agent</strong><br>
            Loads CSV, JSON, Excel, images, logs, and text files
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="agent-card">
            <strong>Data Analysis Agent</strong><br>
            Cleans data, calculates metrics, generates charts
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="agent-card">
            <strong>Insight Generation Agent</strong><br>
            Creates AI-powered summaries and recommendations
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown("""
            <div class="agent-card">
            <strong>Report Generation Agent</strong><br>
            Produces PDF and PowerPoint reports
            </div>
            """, unsafe_allow_html=True)


def render_sidebar():
    """Render the sidebar configuration."""
    st.sidebar.header("Configuration")
    
    # Report settings
    st.sidebar.subheader("Report Settings")
    report_title = st.sidebar.text_input("Report Title", "Performance Report")
    report_subtitle = st.sidebar.text_input("Subtitle", "")
    
    # AI Provider
    st.sidebar.subheader("AI Provider")
    ai_provider = st.sidebar.selectbox(
        "Select Provider",
        ["mock", "openai", "gemini"],
        help="Mock: No API key needed. OpenAI/Gemini: Requires API key."
    )
    
    if ai_provider == "openai":
        openai_key = st.sidebar.text_input("OpenAI API Key", type="password")
        if openai_key:
            import os
            os.environ["OPENAI_API_KEY"] = openai_key
    elif ai_provider == "gemini":
        gemini_key = st.sidebar.text_input("Google API Key", type="password")
        if gemini_key:
            import os
            os.environ["GOOGLE_API_KEY"] = gemini_key
    
    # Output formats
    st.sidebar.subheader("Output Formats")
    generate_pdf = st.sidebar.checkbox("PDF Report", value=True)
    generate_pptx = st.sidebar.checkbox("PowerPoint Presentation", value=True)
    
    output_formats = []
    if generate_pdf:
        output_formats.append("pdf")
    if generate_pptx:
        output_formats.append("pptx")
    
    return {
        "title": report_title,
        "subtitle": report_subtitle,
        "ai_provider": ai_provider,
        "output_formats": output_formats
    }


def render_upload_section():
    """Render the file upload section."""
    st.header("Step 1: Upload Your Data")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded_files = st.file_uploader(
            "Drop files here or click to browse",
            accept_multiple_files=True,
            type=['csv', 'json', 'xlsx', 'xls', 'png', 'jpg', 'jpeg', 'gif', 'log', 'txt', 'md'],
            help="Supports: CSV, JSON, Excel, Images, Logs, Text files"
        )
        
        if uploaded_files:
            st.session_state.uploaded_files_data = []
            for file in uploaded_files:
                file_data = {
                    'name': Path(file.name).stem,
                    'filename': file.name,
                    'data': file.read(),
                    'type': Path(file.name).suffix.lower()
                }
                st.session_state.uploaded_files_data.append(file_data)
                # Reset file pointer
                file.seek(0)
            
            st.success(f"Uploaded {len(uploaded_files)} file(s)")
    
    with col2:
        st.markdown("**Or use demo data:**")
        if st.button("Load Demo Data"):
            st.session_state.uploaded_files_data = generate_demo_data()
            st.success("Demo data loaded!")
            st.rerun()


def generate_demo_data():
    """Generate demo data files."""
    import numpy as np
    
    np.random.seed(42)
    dates = pd.date_range(start='2024-11-01', end='2024-11-30', freq='D')
    campaigns = ['Campaign_A', 'Campaign_B', 'Campaign_C', 'Campaign_D', 'Campaign_E']
    
    data = []
    for date in dates:
        for campaign in campaigns:
            base_impressions = np.random.randint(5000, 20000)
            ctr = np.random.uniform(0.01, 0.05)
            cvr = np.random.uniform(0.02, 0.08)
            
            clicks = int(base_impressions * ctr)
            conversions = int(clicks * cvr)
            spend = np.random.uniform(100, 500)
            revenue = conversions * np.random.uniform(20, 50)
            
            data.append({
                'date': date.strftime('%Y-%m-%d'),
                'campaign_name': campaign,
                'impressions': base_impressions,
                'clicks': clicks,
                'conversions': conversions,
                'spend': round(spend, 2),
                'revenue': round(revenue, 2)
            })
    
    df = pd.DataFrame(data)
    csv_buffer = io.StringIO()
    df.to_csv(csv_buffer, index=False)
    
    return [{
        'name': 'demo_ad_performance',
        'filename': 'demo_ad_performance.csv',
        'data': csv_buffer.getvalue().encode('utf-8'),
        'type': '.csv'
    }]


def render_data_preview():
    """Render the data preview section."""
    if not st.session_state.uploaded_files_data:
        return
    
    st.header("Step 2: Data Preview")
    
    tabs = st.tabs([f.get('filename', f.get('name', 'File')) for f in st.session_state.uploaded_files_data])
    
    for i, (tab, file_data) in enumerate(zip(tabs, st.session_state.uploaded_files_data)):
        with tab:
            file_type = file_data.get('type', '').lower()
            data = file_data.get('data', b'')
            
            if file_type in ['.csv']:
                try:
                    if isinstance(data, bytes):
                        df = pd.read_csv(io.BytesIO(data))
                    else:
                        df = pd.read_csv(io.StringIO(data.decode('utf-8') if isinstance(data, bytes) else data))
                    
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Rows", df.shape[0])
                    col2.metric("Columns", df.shape[1])
                    col3.metric("Size", f"{len(data) / 1024:.1f} KB")
                    
                    st.dataframe(df.head(10))
                except Exception as e:
                    st.error(f"Error reading CSV: {e}")
            
            elif file_type in ['.json']:
                try:
                    import json
                    json_data = json.loads(data.decode('utf-8') if isinstance(data, bytes) else data)
                    st.json(json_data)
                except Exception as e:
                    st.error(f"Error reading JSON: {e}")
            
            elif file_type in ['.png', '.jpg', '.jpeg', '.gif']:
                st.image(data, caption=file_data.get('filename', 'Image'))
            
            elif file_type in ['.log', '.txt', '.md']:
                content = data.decode('utf-8', errors='ignore') if isinstance(data, bytes) else data
                st.text_area("Content", content[:5000], height=200)
            
            else:
                st.info(f"Preview not available for {file_type} files")


def run_pipeline(config: dict):
    """Run the CrewAI pipeline."""
    from src.agents.crew_orchestrator import InsightEngineCrew, PipelineConfig
    
    # Create pipeline config
    pipeline_config = PipelineConfig(
        output_dir="output",
        report_title=config.get("title", "Performance Report"),
        report_subtitle=config.get("subtitle", ""),
        output_formats=config.get("output_formats", ["pdf", "pptx"]),
        ai_provider=config.get("ai_provider", "mock"),
        verbose=False
    )
    
    # Create crew
    crew = InsightEngineCrew(pipeline_config)
    
    # Run with bytes data
    result = crew.run_with_bytes(st.session_state.uploaded_files_data)
    
    return result


def render_generate_section(config: dict):
    """Render the report generation section."""
    if not st.session_state.uploaded_files_data:
        return
    
    st.header("Step 3: Generate Report")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        if st.button("Generate Report", type="primary"):
            with st.spinner("Running CrewAI Pipeline..."):
                try:
                    # Progress indicators
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    status_text.text("Initializing agents...")
                    progress_bar.progress(10)
                    
                    status_text.text("Running Data Ingestion Agent...")
                    progress_bar.progress(20)
                    
                    # Run pipeline
                    result = run_pipeline(config)
                    
                    status_text.text("Running Data Analysis Agent...")
                    progress_bar.progress(40)
                    
                    status_text.text("Generating Charts...")
                    progress_bar.progress(55)
                    
                    status_text.text("Running Insight Generation Agent...")
                    progress_bar.progress(70)
                    
                    status_text.text("Running Report Generation Agent...")
                    progress_bar.progress(90)
                    
                    # Store result
                    st.session_state.pipeline_result = result
                    st.session_state.generated_files = result.generated_files
                    
                    progress_bar.progress(100)
                    status_text.text("Pipeline complete!")
                    
                    st.success("Reports generated successfully!")
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"Error running pipeline: {str(e)}")
                    import traceback
                    st.code(traceback.format_exc())
    
    with col2:
        st.info(f"""
        **Pipeline Configuration:**
        - Title: {config.get('title', 'Performance Report')}
        - AI Provider: {config.get('ai_provider', 'mock')}
        - Formats: {', '.join(config.get('output_formats', ['pdf', 'pptx']))}
        - Files: {len(st.session_state.uploaded_files_data)}
        """)


def render_results_section():
    """Render the results and download section."""
    if not st.session_state.pipeline_result:
        return
    
    st.header("Step 4: Results")
    
    result = st.session_state.pipeline_result
    
    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    
    summary = result.ingestion_result.get_summary()
    col1.metric("Data Sources", summary['total_dataframes'])
    col2.metric("Images", summary['total_images'])
    col3.metric("Analyses", len(result.analysis_results))
    col4.metric("Reports", len(result.generated_files))
    
    # Insights preview
    if result.insight_report and result.insight_report.executive_summary:
        with st.expander("Executive Summary", expanded=True):
            st.markdown(result.insight_report.executive_summary)
    
    if result.insight_report and result.insight_report.recommendations:
        with st.expander("Recommendations"):
            for rec in result.insight_report.recommendations:
                if rec.strip():
                    st.markdown(f"- {rec.strip()}")
    
    # Download section
    st.subheader("Download Reports")
    
    col1, col2 = st.columns(2)
    
    if 'pdf' in result.generated_files:
        with col1:
            pdf_path = Path(result.generated_files['pdf'])
            if pdf_path.exists():
                with open(pdf_path, 'rb') as f:
                    st.download_button(
                        label="Download PDF Report",
                        data=f.read(),
                        file_name=pdf_path.name,
                        mime="application/pdf"
                    )
    
    if 'pptx' in result.generated_files:
        with col2:
            pptx_path = Path(result.generated_files['pptx'])
            if pptx_path.exists():
                with open(pptx_path, 'rb') as f:
                    st.download_button(
                        label="Download PowerPoint",
                        data=f.read(),
                        file_name=pptx_path.name,
                        mime="application/vnd.openxmlformats-officedocument.presentationml.presentation"
                    )
    
    # Errors/warnings
    if result.errors:
        with st.expander("Warnings/Errors"):
            for error in result.errors:
                st.warning(error)


def main():
    """Main Streamlit app."""
    init_session_state()
    render_header()
    
    config = render_sidebar()
    
    st.divider()
    
    render_upload_section()
    
    st.divider()
    
    render_data_preview()
    
    st.divider()
    
    render_generate_section(config)
    
    render_results_section()
    
    # Footer
    st.divider()
    st.markdown("""
    ---
    **Automated Insight Engine** | Built with CrewAI, Streamlit, and Python  
    Transform raw data into executive-ready reports with AI-powered insights.
    """)


if __name__ == "__main__":
    main()
