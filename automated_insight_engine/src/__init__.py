# Automated Insight Engine
# A data pipeline for generating executive-ready reports with AI-powered insights
# Using CrewAI Agent Architecture

from .agents import (
    DataIngestionAgent,
    DataAnalysisAgent,
    InsightGenerationAgent,
    ReportGenerationAgent,
    InsightEngineCrew
)

__all__ = [
    'DataIngestionAgent',
    'DataAnalysisAgent', 
    'InsightGenerationAgent',
    'ReportGenerationAgent',
    'InsightEngineCrew'
]
