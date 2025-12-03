"""
Data Analysis Agent - Specialized agent for data transformation and analysis.

This agent handles:
- Data cleaning and validation
- Statistical analysis
- AdTech metric calculations
- Anomaly detection
- Period comparisons
"""

from crewai import Agent, Task
from crewai.tools import BaseTool
from typing import Dict, List, Any, Optional, Type, Union
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class MetricResult:
    """Container for a calculated metric."""
    name: str
    value: float
    unit: str
    description: str
    trend: Optional[str] = None
    change_pct: Optional[float] = None


@dataclass
class AnalysisResult:
    """Container for analysis results."""
    name: str
    description: str
    metrics: List[MetricResult] = field(default_factory=list)
    summary_stats: Optional[Dict[str, Any]] = None
    anomalies: Optional[pd.DataFrame] = None
    top_performers: Optional[pd.DataFrame] = None
    period_comparison: Optional[Dict[str, Any]] = None
    raw_data: Optional[pd.DataFrame] = None


# Tool Input Schemas
class CleanDataInput(BaseModel):
    """Input for data cleaning tool."""
    dataset_name: str = Field(description="Name of the dataset to clean")
    drop_duplicates: bool = Field(default=True, description="Whether to drop duplicate rows")
    fill_strategy: str = Field(default="mean", description="Strategy for filling missing values: mean, median, mode, zero, drop")


class SummaryStatsInput(BaseModel):
    """Input for summary statistics tool."""
    dataset_name: str = Field(description="Name of the dataset to analyze")
    columns: Optional[List[str]] = Field(default=None, description="Specific columns to analyze")


class AdTechMetricsInput(BaseModel):
    """Input for AdTech metrics calculation."""
    dataset_name: str = Field(description="Name of the dataset containing ad data")
    impressions_col: str = Field(default="impressions", description="Column name for impressions")
    clicks_col: str = Field(default="clicks", description="Column name for clicks")
    conversions_col: str = Field(default="conversions", description="Column name for conversions")
    spend_col: str = Field(default="spend", description="Column name for ad spend")
    revenue_col: str = Field(default="revenue", description="Column name for revenue")


class AnomalyDetectionInput(BaseModel):
    """Input for anomaly detection tool."""
    dataset_name: str = Field(description="Name of the dataset")
    column: str = Field(description="Column to check for anomalies")
    threshold: float = Field(default=2.0, description="Z-score threshold for anomaly detection")


class PeriodComparisonInput(BaseModel):
    """Input for period comparison tool."""
    dataset_name: str = Field(description="Name of the dataset")
    date_column: str = Field(description="Name of the date column")
    metric_column: str = Field(description="Column to compare across periods")
    period: str = Field(default="week", description="Comparison period: day, week, month")


class TopPerformersInput(BaseModel):
    """Input for top performers analysis."""
    dataset_name: str = Field(description="Name of the dataset")
    metric_column: str = Field(description="Column to rank by")
    group_column: str = Field(description="Column to group by (e.g., campaign_name)")
    top_n: int = Field(default=5, description="Number of top performers to return")


class AggregateDataInput(BaseModel):
    """Input for data aggregation tool."""
    dataset_name: str = Field(description="Name of the dataset")
    group_by: List[str] = Field(description="Columns to group by")
    agg_columns: Dict[str, str] = Field(description="Dict mapping column names to aggregation functions")


# CrewAI Tools
class CleanDataTool(BaseTool):
    """Tool for cleaning and preparing data."""
    name: str = "clean_data"
    description: str = "Clean a dataset by handling missing values, removing duplicates, and standardizing column names."
    args_schema: Type[BaseModel] = CleanDataInput
    
    def _run(self, dataset_name: str, drop_duplicates: bool = True, fill_strategy: str = "mean") -> str:
        try:
            if dataset_name not in DataAnalysisAgent._datasets:
                return f"Dataset '{dataset_name}' not found. Available: {list(DataAnalysisAgent._datasets.keys())}"
            
            df = DataAnalysisAgent._datasets[dataset_name].copy()
            original_shape = df.shape
            
            # Clean column names
            df.columns = df.columns.str.lower().str.replace(' ', '_').str.replace('-', '_')
            
            # Drop duplicates
            if drop_duplicates:
                df = df.drop_duplicates()
            
            # Handle missing values
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            
            if fill_strategy == 'mean':
                df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
            elif fill_strategy == 'median':
                df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
            elif fill_strategy == 'zero':
                df[numeric_cols] = df[numeric_cols].fillna(0)
            elif fill_strategy == 'drop':
                df = df.dropna()
            
            # Fill non-numeric with mode or 'Unknown'
            for col in df.select_dtypes(exclude=[np.number]).columns:
                if df[col].isna().any():
                    mode_val = df[col].mode()
                    df[col] = df[col].fillna(mode_val[0] if len(mode_val) > 0 else 'Unknown')
            
            DataAnalysisAgent._datasets[dataset_name] = df
            
            return f"Cleaned '{dataset_name}': {original_shape} -> {df.shape}. Columns: {list(df.columns)}"
        except Exception as e:
            return f"Error cleaning data: {str(e)}"


class SummaryStatsTool(BaseTool):
    """Tool for generating summary statistics."""
    name: str = "summary_stats"
    description: str = "Generate comprehensive summary statistics for a dataset including mean, median, std, min, max."
    args_schema: Type[BaseModel] = SummaryStatsInput
    
    def _run(self, dataset_name: str, columns: Optional[List[str]] = None) -> str:
        try:
            if dataset_name not in DataAnalysisAgent._datasets:
                return f"Dataset '{dataset_name}' not found."
            
            df = DataAnalysisAgent._datasets[dataset_name]
            
            if columns:
                df = df[columns]
            
            # Get numeric summary
            numeric_df = df.select_dtypes(include=[np.number])
            
            if numeric_df.empty:
                return f"No numeric columns found in '{dataset_name}'."
            
            stats = numeric_df.describe().to_dict()
            
            # Store in results
            result = AnalysisResult(
                name=f"{dataset_name}_summary",
                description=f"Summary statistics for {dataset_name}",
                summary_stats=stats,
                raw_data=df
            )
            DataAnalysisAgent._results[f"{dataset_name}_summary"] = result
            
            # Format output
            output_lines = [f"Summary Statistics for '{dataset_name}':"]
            for col in numeric_df.columns[:5]:  # Limit to first 5 columns
                output_lines.append(f"  {col}: mean={stats[col]['mean']:.2f}, std={stats[col]['std']:.2f}, min={stats[col]['min']:.2f}, max={stats[col]['max']:.2f}")
            
            return "\n".join(output_lines)
        except Exception as e:
            return f"Error generating stats: {str(e)}"


class AdTechMetricsTool(BaseTool):
    """Tool for calculating AdTech-specific metrics."""
    name: str = "adtech_metrics"
    description: str = "Calculate AdTech metrics: CTR (Click-Through Rate), CVR (Conversion Rate), ROAS (Return on Ad Spend), CPA (Cost Per Acquisition), CPC (Cost Per Click)."
    args_schema: Type[BaseModel] = AdTechMetricsInput
    
    def _run(
        self,
        dataset_name: str,
        impressions_col: str = "impressions",
        clicks_col: str = "clicks",
        conversions_col: str = "conversions",
        spend_col: str = "spend",
        revenue_col: str = "revenue"
    ) -> str:
        try:
            if dataset_name not in DataAnalysisAgent._datasets:
                return f"Dataset '{dataset_name}' not found."
            
            df = DataAnalysisAgent._datasets[dataset_name]
            
            # Standardize column names
            df_cols = {c.lower().replace(' ', '_'): c for c in df.columns}
            
            metrics = []
            
            # Calculate CTR
            imp_col = df_cols.get(impressions_col.lower(), impressions_col)
            clk_col = df_cols.get(clicks_col.lower(), clicks_col)
            
            if imp_col in df.columns and clk_col in df.columns:
                total_impressions = df[imp_col].sum()
                total_clicks = df[clk_col].sum()
                ctr = (total_clicks / total_impressions * 100) if total_impressions > 0 else 0
                metrics.append(MetricResult(
                    name="CTR",
                    value=round(ctr, 2),
                    unit="%",
                    description="Click-Through Rate"
                ))
            
            # Calculate CVR
            conv_col = df_cols.get(conversions_col.lower(), conversions_col)
            if clk_col in df.columns and conv_col in df.columns:
                total_conversions = df[conv_col].sum()
                cvr = (total_conversions / total_clicks * 100) if total_clicks > 0 else 0
                metrics.append(MetricResult(
                    name="CVR",
                    value=round(cvr, 2),
                    unit="%",
                    description="Conversion Rate"
                ))
            
            # Calculate ROAS
            spd_col = df_cols.get(spend_col.lower(), spend_col)
            rev_col = df_cols.get(revenue_col.lower(), revenue_col)
            
            if spd_col in df.columns and rev_col in df.columns:
                total_spend = df[spd_col].sum()
                total_revenue = df[rev_col].sum()
                roas = (total_revenue / total_spend) if total_spend > 0 else 0
                metrics.append(MetricResult(
                    name="ROAS",
                    value=round(roas, 2),
                    unit="x",
                    description="Return on Ad Spend"
                ))
            
            # Calculate CPA
            if spd_col in df.columns and conv_col in df.columns:
                cpa = (total_spend / total_conversions) if total_conversions > 0 else 0
                metrics.append(MetricResult(
                    name="CPA",
                    value=round(cpa, 2),
                    unit="$",
                    description="Cost Per Acquisition"
                ))
            
            # Calculate CPC
            if spd_col in df.columns and clk_col in df.columns:
                cpc = (total_spend / total_clicks) if total_clicks > 0 else 0
                metrics.append(MetricResult(
                    name="CPC",
                    value=round(cpc, 2),
                    unit="$",
                    description="Cost Per Click"
                ))
            
            # Store results
            result = AnalysisResult(
                name=f"{dataset_name}_adtech_metrics",
                description="AdTech Performance Metrics",
                metrics=metrics,
                raw_data=df
            )
            DataAnalysisAgent._results[f"{dataset_name}_adtech_metrics"] = result
            
            # Format output
            output_lines = [f"AdTech Metrics for '{dataset_name}':"]
            for m in metrics:
                output_lines.append(f"  {m.name} ({m.description}): {m.value}{m.unit}")
            
            return "\n".join(output_lines)
        except Exception as e:
            return f"Error calculating metrics: {str(e)}"


class AnomalyDetectionTool(BaseTool):
    """Tool for detecting anomalies in data."""
    name: str = "detect_anomalies"
    description: str = "Detect anomalies in a dataset column using z-score method."
    args_schema: Type[BaseModel] = AnomalyDetectionInput
    
    def _run(self, dataset_name: str, column: str, threshold: float = 2.0) -> str:
        try:
            if dataset_name not in DataAnalysisAgent._datasets:
                return f"Dataset '{dataset_name}' not found."
            
            df = DataAnalysisAgent._datasets[dataset_name]
            
            if column not in df.columns:
                return f"Column '{column}' not found in dataset."
            
            # Calculate z-scores
            mean = df[column].mean()
            std = df[column].std()
            
            if std == 0:
                return f"No variance in column '{column}', cannot detect anomalies."
            
            df['_z_score'] = (df[column] - mean) / std
            anomalies = df[abs(df['_z_score']) > threshold].copy()
            df.drop('_z_score', axis=1, inplace=True)
            
            # Store results
            result_name = f"{dataset_name}_{column}_anomalies"
            if result_name not in DataAnalysisAgent._results:
                DataAnalysisAgent._results[result_name] = AnalysisResult(
                    name=result_name,
                    description=f"Anomalies in {column}"
                )
            DataAnalysisAgent._results[result_name].anomalies = anomalies
            
            return f"Found {len(anomalies)} anomalies in '{column}' (threshold: {threshold} std). Values range: {anomalies[column].min():.2f} to {anomalies[column].max():.2f}"
        except Exception as e:
            return f"Error detecting anomalies: {str(e)}"


class PeriodComparisonTool(BaseTool):
    """Tool for comparing metrics across time periods."""
    name: str = "period_comparison"
    description: str = "Compare a metric across different time periods (day, week, month) to identify trends."
    args_schema: Type[BaseModel] = PeriodComparisonInput
    
    def _run(self, dataset_name: str, date_column: str, metric_column: str, period: str = "week") -> str:
        try:
            if dataset_name not in DataAnalysisAgent._datasets:
                return f"Dataset '{dataset_name}' not found."
            
            df = DataAnalysisAgent._datasets[dataset_name].copy()
            
            if date_column not in df.columns:
                return f"Date column '{date_column}' not found."
            
            # Convert to datetime
            df[date_column] = pd.to_datetime(df[date_column])
            
            # Group by period
            if period == 'day':
                df['_period'] = df[date_column].dt.date
            elif period == 'week':
                df['_period'] = df[date_column].dt.isocalendar().week
            elif period == 'month':
                df['_period'] = df[date_column].dt.month
            else:
                return f"Unknown period: {period}. Use day, week, or month."
            
            # Aggregate
            grouped = df.groupby('_period')[metric_column].sum().reset_index()
            
            # Calculate period-over-period change
            grouped['_change'] = grouped[metric_column].pct_change() * 100
            
            # Get comparison stats
            current = grouped[metric_column].iloc[-1] if len(grouped) > 0 else 0
            previous = grouped[metric_column].iloc[-2] if len(grouped) > 1 else 0
            change_pct = ((current - previous) / previous * 100) if previous > 0 else 0
            
            comparison = {
                'period': period,
                'current_value': current,
                'previous_value': previous,
                'change_percent': round(change_pct, 2),
                'trend': 'up' if change_pct > 0 else 'down' if change_pct < 0 else 'flat',
                'periods_analyzed': len(grouped)
            }
            
            # Store results
            result_name = f"{dataset_name}_{metric_column}_comparison"
            if result_name not in DataAnalysisAgent._results:
                DataAnalysisAgent._results[result_name] = AnalysisResult(
                    name=result_name,
                    description=f"Period comparison for {metric_column}"
                )
            DataAnalysisAgent._results[result_name].period_comparison = comparison
            
            trend_emoji = "increasing" if change_pct > 0 else "decreasing" if change_pct < 0 else "stable"
            return f"Period Comparison ({period}): {metric_column} is {trend_emoji} ({change_pct:+.1f}%). Current: {current:.2f}, Previous: {previous:.2f}"
        except Exception as e:
            return f"Error comparing periods: {str(e)}"


class TopPerformersTool(BaseTool):
    """Tool for identifying top performers."""
    name: str = "top_performers"
    description: str = "Identify the top N performers based on a metric, grouped by a category."
    args_schema: Type[BaseModel] = TopPerformersInput
    
    def _run(self, dataset_name: str, metric_column: str, group_column: str, top_n: int = 5) -> str:
        try:
            if dataset_name not in DataAnalysisAgent._datasets:
                return f"Dataset '{dataset_name}' not found."
            
            df = DataAnalysisAgent._datasets[dataset_name]
            
            if group_column not in df.columns:
                return f"Group column '{group_column}' not found."
            if metric_column not in df.columns:
                return f"Metric column '{metric_column}' not found."
            
            # Group and sum
            grouped = df.groupby(group_column)[metric_column].sum().reset_index()
            top = grouped.nlargest(top_n, metric_column)
            
            # Store results
            result_name = f"{dataset_name}_top_{group_column}"
            if result_name not in DataAnalysisAgent._results:
                DataAnalysisAgent._results[result_name] = AnalysisResult(
                    name=result_name,
                    description=f"Top {top_n} {group_column} by {metric_column}"
                )
            DataAnalysisAgent._results[result_name].top_performers = top
            
            # Format output
            output_lines = [f"Top {top_n} {group_column} by {metric_column}:"]
            for i, row in enumerate(top.itertuples(), 1):
                output_lines.append(f"  {i}. {getattr(row, group_column)}: {getattr(row, metric_column):.2f}")
            
            return "\n".join(output_lines)
        except Exception as e:
            return f"Error finding top performers: {str(e)}"


class AggregateDataTool(BaseTool):
    """Tool for aggregating data."""
    name: str = "aggregate_data"
    description: str = "Aggregate data by specified columns using various functions (sum, mean, count, etc.)."
    args_schema: Type[BaseModel] = AggregateDataInput
    
    def _run(self, dataset_name: str, group_by: List[str], agg_columns: Dict[str, str]) -> str:
        try:
            if dataset_name not in DataAnalysisAgent._datasets:
                return f"Dataset '{dataset_name}' not found."
            
            df = DataAnalysisAgent._datasets[dataset_name]
            
            # Validate columns
            for col in group_by:
                if col not in df.columns:
                    return f"Group column '{col}' not found."
            
            # Perform aggregation
            aggregated = df.groupby(group_by).agg(agg_columns).reset_index()
            
            # Flatten column names if multi-level
            if isinstance(aggregated.columns, pd.MultiIndex):
                aggregated.columns = ['_'.join(col).strip('_') for col in aggregated.columns.values]
            
            # Store as new dataset
            new_name = f"{dataset_name}_aggregated"
            DataAnalysisAgent._datasets[new_name] = aggregated
            
            return f"Aggregated '{dataset_name}' -> '{new_name}': {aggregated.shape[0]} rows, {aggregated.shape[1]} columns. Columns: {list(aggregated.columns)}"
        except Exception as e:
            return f"Error aggregating data: {str(e)}"


class DataAnalysisAgent:
    """
    CrewAI Agent specialized in data transformation and analysis.
    
    This agent can:
    - Clean and prepare data
    - Generate summary statistics
    - Calculate AdTech metrics
    - Detect anomalies
    - Compare periods
    - Identify top performers
    """
    
    # Class-level storage
    _datasets: Dict[str, pd.DataFrame] = {}
    _results: Dict[str, AnalysisResult] = {}
    
    def __init__(self, llm: Optional[Any] = None, verbose: bool = True):
        """
        Initialize the Data Analysis Agent.
        
        Args:
            llm: Language model to use for the agent
            verbose: Whether to print detailed output
        """
        self.verbose = verbose
        self.llm = llm
        
        # Initialize tools
        self.tools = [
            CleanDataTool(),
            SummaryStatsTool(),
            AdTechMetricsTool(),
            AnomalyDetectionTool(),
            PeriodComparisonTool(),
            TopPerformersTool(),
            AggregateDataTool(),
        ]
        
        # Create the CrewAI agent
        self.agent = Agent(
            role="Data Analysis Specialist",
            goal="Transform, clean, and analyze data to extract meaningful metrics and insights",
            backstory="""You are a senior data analyst with expertise in AdTech and marketing analytics.
            You excel at cleaning messy data, calculating business metrics like CTR, ROAS, and CPA,
            detecting anomalies, and identifying trends. You always provide clear explanations of your
            findings and highlight actionable insights.""",
            tools=self.tools,
            llm=llm,
            verbose=verbose,
            allow_delegation=False
        )
    
    @classmethod
    def reset(cls):
        """Reset all stored data and results."""
        cls._datasets = {}
        cls._results = {}
    
    @classmethod
    def load_datasets(cls, dataframes: Dict[str, pd.DataFrame]):
        """Load datasets for analysis."""
        cls._datasets.update(dataframes)
    
    @classmethod
    def get_results(cls) -> Dict[str, AnalysisResult]:
        """Get all analysis results."""
        return cls._results
    
    def create_analysis_task(self, dataset_names: List[str], analysis_types: Optional[List[str]] = None) -> Task:
        """
        Create a task for analyzing datasets.
        
        Args:
            dataset_names: Names of datasets to analyze
            analysis_types: Types of analysis to perform
            
        Returns:
            CrewAI Task for data analysis
        """
        analysis_types = analysis_types or ['clean', 'summary', 'adtech_metrics', 'anomalies']
        
        return Task(
            description=f"""Analyze the following datasets: {', '.join(dataset_names)}

Perform the following analyses:
1. Clean the data (handle missing values, remove duplicates)
2. Generate summary statistics
3. Calculate AdTech metrics (CTR, CVR, ROAS, CPA, CPC) if applicable
4. Detect anomalies in key metrics
5. Identify top performers

Provide actionable insights based on your analysis.""",
            expected_output="""Comprehensive analysis report including:
- Data quality assessment
- Key metrics with their values
- Anomalies detected
- Top performers identified
- Trends and patterns observed""",
            agent=self.agent
        )
    
    def analyze(self, dataframes: Dict[str, pd.DataFrame]) -> Dict[str, AnalysisResult]:
        """
        Directly analyze dataframes without using CrewAI task execution.
        
        Args:
            dataframes: Dict of DataFrames to analyze
            
        Returns:
            Dict of AnalysisResult objects
        """
        # Reset and load data
        self.reset()
        self.load_datasets(dataframes)
        
        results = {}
        
        for name, df in dataframes.items():
            if self.verbose:
                print(f"\nAnalyzing: {name}")
            
            # Clean data
            clean_tool = CleanDataTool()
            clean_result = clean_tool._run(dataset_name=name)
            if self.verbose:
                print(f"  Clean: {clean_result}")
            
            # Summary stats
            stats_tool = SummaryStatsTool()
            stats_result = stats_tool._run(dataset_name=name)
            if self.verbose:
                print(f"  Stats: {stats_result}")
            
            # Try AdTech metrics
            metrics_tool = AdTechMetricsTool()
            metrics_result = metrics_tool._run(dataset_name=name)
            if self.verbose and "not found" not in metrics_result.lower():
                print(f"  Metrics: {metrics_result}")
        
        return self._results
    
    def get_agent(self) -> Agent:
        """Get the underlying CrewAI agent."""
        return self.agent
    
    def get_tools(self) -> List[BaseTool]:
        """Get the list of tools available to this agent."""
        return self.tools
