"""
Crew Orchestrator - Orchestrates all agents using CrewAI.

This module brings together all specialized agents:
- Data Ingestion Agent
- Data Analysis Agent
- Insight Generation Agent
- Report Generation Agent

And orchestrates them as a CrewAI Crew for end-to-end pipeline execution.
"""

from crewai import Crew, Process
from typing import Dict, List, Any, Optional, Union
from pathlib import Path
import json
from dataclasses import dataclass, field

from .data_ingestion_agent import DataIngestionAgent, IngestionResult
from .data_analysis_agent import DataAnalysisAgent, AnalysisResult
from .insight_generation_agent import InsightGenerationAgent, InsightReport
from .report_generation_agent import ReportGenerationAgent
from .chart_generator import ChartGenerator, ChartData


@dataclass
class PipelineConfig:
    """Configuration for the insight engine pipeline."""
    output_dir: str = "output"
    report_title: str = "Performance Report"
    report_subtitle: str = ""
    output_formats: List[str] = field(default_factory=lambda: ['pdf', 'pptx'])
    ai_provider: str = "mock"  # 'openai', 'gemini', 'mock'
    verbose: bool = True
    use_crew_execution: bool = False  # Whether to use CrewAI task execution


@dataclass
class PipelineResult:
    """Result of pipeline execution."""
    ingestion_result: IngestionResult
    analysis_results: Dict[str, AnalysisResult]
    insight_report: InsightReport
    generated_files: Dict[str, str]
    errors: List[str] = field(default_factory=list)
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary of pipeline execution."""
        return {
            'data_sources': self.ingestion_result.get_summary(),
            'analyses_count': len(self.analysis_results),
            'has_insights': bool(self.insight_report.executive_summary),
            'generated_files': self.generated_files,
            'errors_count': len(self.errors)
        }


class InsightEngineCrew:
    """
    CrewAI-based orchestrator for the Automated Insight Engine.
    
    This class brings together all specialized agents and orchestrates
    them to execute the complete data-to-insight pipeline.
    
    Pipeline Flow:
    1. Data Ingestion Agent: Load and parse multi-format data
    2. Data Analysis Agent: Transform, clean, and analyze data
    3. Insight Generation Agent: Generate AI-powered insights
    4. Report Generation Agent: Create PDF/PowerPoint reports
    """
    
    def __init__(self, config: Optional[Union[PipelineConfig, Dict[str, Any]]] = None):
        """
        Initialize the Insight Engine Crew.
        
        Args:
            config: Pipeline configuration (PipelineConfig or dict)
        """
        # Handle config
        if config is None:
            self.config = PipelineConfig()
        elif isinstance(config, dict):
            self.config = PipelineConfig(**config)
        else:
            self.config = config
        
        # Initialize agents
        self.ingestion_agent = DataIngestionAgent(verbose=self.config.verbose)
        self.analysis_agent = DataAnalysisAgent(verbose=self.config.verbose)
        self.insight_agent = InsightGenerationAgent(
            llm_provider=self.config.ai_provider,
            use_mock=(self.config.ai_provider == 'mock'),
            verbose=self.config.verbose
        )
        self.report_agent = ReportGenerationAgent(
            output_dir=self.config.output_dir,
            verbose=self.config.verbose
        )
        
        # Initialize chart generator
        self.chart_generator = ChartGenerator(output_dir=f"{self.config.output_dir}/charts")
        
        # Create output directory
        Path(self.config.output_dir).mkdir(parents=True, exist_ok=True)
    
    def create_crew(self, file_paths: List[str]) -> Crew:
        """
        Create a CrewAI Crew with all agents and tasks.
        
        Args:
            file_paths: List of file paths to process
            
        Returns:
            Configured CrewAI Crew
        """
        # Create tasks
        ingestion_task = self.ingestion_agent.create_ingestion_task(file_paths)
        analysis_task = self.analysis_agent.create_analysis_task(['data'])
        insight_task = self.insight_agent.create_insight_task(['data_summary'])
        report_task = self.report_agent.create_report_task(
            self.config.output_formats,
            self.config.report_title,
            self.config.report_subtitle
        )
        
        # Create crew
        crew = Crew(
            agents=[
                self.ingestion_agent.get_agent(),
                self.analysis_agent.get_agent(),
                self.insight_agent.get_agent(),
                self.report_agent.get_agent()
            ],
            tasks=[
                ingestion_task,
                analysis_task,
                insight_task,
                report_task
            ],
            process=Process.sequential,
            verbose=self.config.verbose
        )
        
        return crew
    
    def run(self, file_paths: List[str]) -> PipelineResult:
        """
        Run the complete pipeline.
        
        Args:
            file_paths: List of file paths to process
            
        Returns:
            PipelineResult with all outputs
        """
        errors = []
        
        if self.config.verbose:
            print("\n" + "="*60)
            print("AUTOMATED INSIGHT ENGINE - CrewAI Pipeline")
            print("="*60)
        
        # Step 1: Data Ingestion
        if self.config.verbose:
            print("\n[1/4] DATA INGESTION")
            print("-"*40)
        
        try:
            ingestion_result = self.ingestion_agent.ingest_files(file_paths)
            if self.config.verbose:
                summary = ingestion_result.get_summary()
                print(f"  Loaded {summary['total_dataframes']} dataframes")
                print(f"  Loaded {summary['total_images']} images")
                print(f"  Loaded {summary['total_logs']} log files")
                print(f"  Loaded {summary['total_unstructured']} text files")
        except Exception as e:
            errors.append(f"Ingestion error: {str(e)}")
            ingestion_result = IngestionResult()
        
        # Step 2: Data Analysis
        if self.config.verbose:
            print("\n[2/4] DATA ANALYSIS")
            print("-"*40)
        
        try:
            analysis_results = self.analysis_agent.analyze(ingestion_result.dataframes)
            if self.config.verbose:
                print(f"  Generated {len(analysis_results)} analysis results")
        except Exception as e:
            errors.append(f"Analysis error: {str(e)}")
            analysis_results = {}
        
        # Step 2.5: Generate Charts
        charts = {}
        if self.config.verbose:
            print("\n[2.5/4] CHART GENERATION")
            print("-"*40)
        
        try:
            for name, df in ingestion_result.dataframes.items():
                if len(df) > 0:
                    df_charts = self.chart_generator.generate_all_charts(df)
                    charts.update(df_charts)
                    if self.config.verbose:
                        print(f"  Generated {len(df_charts)} charts from '{name}'")
        except Exception as e:
            errors.append(f"Chart generation error: {str(e)}")
        
        # Convert charts to image format for reports
        chart_images = {}
        for chart_name, chart_data in charts.items():
            from .data_ingestion_agent import ImageData
            chart_images[chart_data.title] = ImageData(
                name=chart_data.title,
                path=f"{chart_name}.png",
                format='png',
                data_base64=chart_data.image_base64
            )
        
        # Merge with uploaded images
        all_images = {**ingestion_result.images, **chart_images}
        
        # Step 3: Insight Generation
        if self.config.verbose:
            print("\n[3/4] INSIGHT GENERATION")
            print("-"*40)
        
        try:
            insight_report = self.insight_agent.generate_insights(analysis_results)
            if self.config.verbose:
                print(f"  Executive summary: {len(insight_report.executive_summary)} chars")
                print(f"  Recommendations: {len(insight_report.recommendations)}")
        except Exception as e:
            errors.append(f"Insight generation error: {str(e)}")
            insight_report = InsightReport()
        
        # Step 4: Report Generation
        if self.config.verbose:
            print("\n[4/4] REPORT GENERATION")
            print("-"*40)
        
        try:
            generated_files = self.report_agent.generate_reports(
                analyses=analysis_results,
                insights=insight_report,
                title=self.config.report_title,
                subtitle=self.config.report_subtitle,
                formats=self.config.output_formats,
                images=all_images,
                unstructured=ingestion_result.unstructured
            )
            if self.config.verbose:
                for fmt, path in generated_files.items():
                    print(f"  Generated {fmt.upper()}: {path}")
        except Exception as e:
            errors.append(f"Report generation error: {str(e)}")
            generated_files = {}
        
        # Summary
        if self.config.verbose:
            print("\n" + "="*60)
            print("PIPELINE COMPLETE")
            print("="*60)
            if errors:
                print(f"\nWarnings/Errors: {len(errors)}")
                for err in errors:
                    print(f"  - {err}")
        
        return PipelineResult(
            ingestion_result=ingestion_result,
            analysis_results=analysis_results,
            insight_report=insight_report,
            generated_files=generated_files,
            errors=errors
        )
    
    def run_with_bytes(self, files: List[Dict[str, Any]]) -> PipelineResult:
        """
        Run the pipeline with file data from bytes (for web uploads).
        
        Args:
            files: List of dicts with 'name', 'filename', and 'data' keys
            
        Returns:
            PipelineResult with all outputs
        """
        errors = []
        
        if self.config.verbose:
            print("\n" + "="*60)
            print("AUTOMATED INSIGHT ENGINE - CrewAI Pipeline (Bytes Mode)")
            print("="*60)
        
        # Step 1: Data Ingestion from bytes
        if self.config.verbose:
            print("\n[1/4] DATA INGESTION (from bytes)")
            print("-"*40)
        
        try:
            ingestion_result = self.ingestion_agent.ingest_bytes(files)
            if self.config.verbose:
                summary = ingestion_result.get_summary()
                print(f"  Loaded {summary['total_dataframes']} dataframes")
                print(f"  Loaded {summary['total_images']} images")
                print(f"  Loaded {summary['total_logs']} log files")
        except Exception as e:
            errors.append(f"Ingestion error: {str(e)}")
            ingestion_result = IngestionResult()
        
        # Step 2: Data Analysis
        if self.config.verbose:
            print("\n[2/4] DATA ANALYSIS")
            print("-"*40)
        
        try:
            analysis_results = self.analysis_agent.analyze(ingestion_result.dataframes)
            if self.config.verbose:
                print(f"  Generated {len(analysis_results)} analysis results")
        except Exception as e:
            errors.append(f"Analysis error: {str(e)}")
            analysis_results = {}
        
        # Step 2.5: Generate Charts
        charts = {}
        if self.config.verbose:
            print("\n[2.5/4] CHART GENERATION")
            print("-"*40)
        
        try:
            for name, df in ingestion_result.dataframes.items():
                if len(df) > 0:
                    df_charts = self.chart_generator.generate_all_charts(df)
                    charts.update(df_charts)
                    if self.config.verbose:
                        print(f"  Generated {len(df_charts)} charts from '{name}'")
        except Exception as e:
            errors.append(f"Chart generation error: {str(e)}")
        
        # Convert charts to image format for reports
        chart_images = {}
        for chart_name, chart_data in charts.items():
            from .data_ingestion_agent import ImageData
            chart_images[chart_data.title] = ImageData(
                name=chart_data.title,
                path=f"{chart_name}.png",
                format='png',
                data_base64=chart_data.image_base64
            )
        
        # Merge with uploaded images
        all_images = {**ingestion_result.images, **chart_images}
        
        # Step 3: Insight Generation
        if self.config.verbose:
            print("\n[3/4] INSIGHT GENERATION")
            print("-"*40)
        
        try:
            insight_report = self.insight_agent.generate_insights(analysis_results)
            if self.config.verbose:
                print(f"  Executive summary: {len(insight_report.executive_summary)} chars")
        except Exception as e:
            errors.append(f"Insight generation error: {str(e)}")
            insight_report = InsightReport()
        
        # Step 4: Report Generation
        if self.config.verbose:
            print("\n[4/4] REPORT GENERATION")
            print("-"*40)
        
        try:
            generated_files = self.report_agent.generate_reports(
                analyses=analysis_results,
                insights=insight_report,
                title=self.config.report_title,
                subtitle=self.config.report_subtitle,
                formats=self.config.output_formats,
                images=all_images,
                unstructured=ingestion_result.unstructured
            )
            if self.config.verbose:
                for fmt, path in generated_files.items():
                    print(f"  Generated {fmt.upper()}: {path}")
        except Exception as e:
            errors.append(f"Report generation error: {str(e)}")
            generated_files = {}
        
        if self.config.verbose:
            print("\n" + "="*60)
            print("PIPELINE COMPLETE")
            print("="*60)
        
        return PipelineResult(
            ingestion_result=ingestion_result,
            analysis_results=analysis_results,
            insight_report=insight_report,
            generated_files=generated_files,
            errors=errors
        )
    
    def run_demo(self) -> PipelineResult:
        """
        Run the pipeline with demo data.
        
        Returns:
            PipelineResult with all outputs
        """
        import pandas as pd
        import numpy as np
        from datetime import datetime, timedelta
        
        if self.config.verbose:
            print("\n" + "="*60)
            print("AUTOMATED INSIGHT ENGINE - Demo Mode")
            print("="*60)
            print("\nGenerating sample AdTech data...")
        
        # Generate sample data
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
                    'date': date,
                    'campaign_name': campaign,
                    'impressions': base_impressions,
                    'clicks': clicks,
                    'conversions': conversions,
                    'spend': round(spend, 2),
                    'revenue': round(revenue, 2)
                })
        
        df = pd.DataFrame(data)
        
        # Save demo data
        data_dir = Path(self.config.output_dir).parent / 'data'
        data_dir.mkdir(parents=True, exist_ok=True)
        demo_file = data_dir / 'demo_ad_performance.csv'
        df.to_csv(demo_file, index=False)
        
        if self.config.verbose:
            print(f"  Created demo data: {demo_file}")
            print(f"  {len(df)} rows, {len(df.columns)} columns")
        
        # Run pipeline with demo file
        return self.run([str(demo_file)])


def create_crew(
    file_paths: List[str],
    config: Optional[Dict[str, Any]] = None
) -> InsightEngineCrew:
    """
    Factory function to create an InsightEngineCrew.
    
    Args:
        file_paths: List of file paths to process
        config: Optional configuration dict
        
    Returns:
        Configured InsightEngineCrew
    """
    return InsightEngineCrew(config)


def run_pipeline(
    file_paths: List[str],
    output_dir: str = "output",
    title: str = "Performance Report",
    subtitle: str = "",
    formats: List[str] = ['pdf', 'pptx'],
    ai_provider: str = "mock",
    verbose: bool = True
) -> PipelineResult:
    """
    Convenience function to run the complete pipeline.
    
    Args:
        file_paths: List of file paths to process
        output_dir: Output directory
        title: Report title
        subtitle: Report subtitle
        formats: Output formats
        ai_provider: AI provider ('openai', 'gemini', 'mock')
        verbose: Whether to print detailed output
        
    Returns:
        PipelineResult with all outputs
    """
    config = PipelineConfig(
        output_dir=output_dir,
        report_title=title,
        report_subtitle=subtitle,
        output_formats=formats,
        ai_provider=ai_provider,
        verbose=verbose
    )
    
    crew = InsightEngineCrew(config)
    return crew.run(file_paths)
