"""
Insight Generation Agent - Specialized agent for generating AI-powered insights.

This agent handles:
- Executive summaries
- Campaign insights
- Trend analysis
- Actionable recommendations
- Custom queries
"""

from crewai import Agent, Task
from crewai.tools import BaseTool
from typing import Dict, List, Any, Optional, Type, Union
from pydantic import BaseModel, Field
import pandas as pd
import json
import os
from dataclasses import dataclass, field
from abc import ABC, abstractmethod


@dataclass
class Insight:
    """Container for a generated insight."""
    title: str
    content: str
    category: str
    priority: str = "medium"  # high, medium, low
    data_source: Optional[str] = None
    confidence: float = 0.8


@dataclass
class InsightReport:
    """Container for all generated insights."""
    executive_summary: str = ""
    key_findings: List[Insight] = field(default_factory=list)
    key_insights: List[str] = field(default_factory=list)  # Top 5 key insights
    anomalies: List[str] = field(default_factory=list)  # Detected anomalies
    recommendations: List[str] = field(default_factory=list)
    trends: List[Dict[str, Any]] = field(default_factory=list)
    custom_insights: Dict[str, str] = field(default_factory=dict)


# LLM Provider Interface
class LLMProvider(ABC):
    """Abstract base class for LLM providers."""
    
    @abstractmethod
    def generate(self, prompt: str, context: Optional[str] = None) -> str:
        """Generate text from prompt."""
        pass


class OpenAIProvider(LLMProvider):
    """OpenAI GPT provider."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4o"):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.model = model
        self._client = None
    
    @property
    def client(self):
        if self._client is None:
            try:
                from openai import OpenAI
                self._client = OpenAI(api_key=self.api_key)
            except ImportError:
                raise ImportError("openai package not installed. Run: pip install openai")
        return self._client
    
    def generate(self, prompt: str, context: Optional[str] = None) -> str:
        messages = []
        if context:
            messages.append({"role": "system", "content": context})
        messages.append({"role": "user", "content": prompt})
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.7,
            max_tokens=2000
        )
        return response.choices[0].message.content


class GeminiProvider(LLMProvider):
    """Google Gemini provider."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gemini-2.5-flash"):
        self.api_key = api_key or os.environ.get("GOOGLE_API_KEY")
        self.model = model
        self._client = None
    
    @property
    def client(self):
        if self._client is None:
            try:
                import google.generativeai as genai
                genai.configure(api_key=self.api_key)
                self._client = genai.GenerativeModel(self.model)
            except ImportError:
                raise ImportError("google-generativeai package not installed. Run: pip install google-generativeai")
        return self._client
        return self._client
    
    def generate(self, prompt: str, context: Optional[str] = None) -> str:
        full_prompt = f"{context}\n\n{prompt}" if context else prompt
        response = self.client.generate_content(full_prompt)
        return response.text


class MockLLMProvider(LLMProvider):
    """Mock LLM provider for testing without API keys."""
    
    def generate(self, prompt: str, context: Optional[str] = None) -> str:
        # Generate realistic mock responses based on prompt content
        if "executive summary" in prompt.lower():
            return self._generate_executive_summary()
        elif "key insights" in prompt.lower() or "key insight" in prompt.lower():
            return self._generate_key_insights()
        elif "anomal" in prompt.lower():
            return self._generate_anomalies()
        elif "recommendation" in prompt.lower():
            return self._generate_recommendations()
        elif "trend" in prompt.lower():
            return self._generate_trend_analysis()
        elif "campaign" in prompt.lower():
            return self._generate_campaign_insights()
        else:
            return self._generate_generic_insight()
    
    def _generate_executive_summary(self) -> str:
        return """Executive Summary

This reporting period shows strong overall performance with notable improvements in key metrics across all channels.

Key Highlights:
- Click-through rates improved by 15% compared to the previous period, driven by optimized ad creatives
- Return on Ad Spend (ROAS) exceeded targets at 3.2x, with search campaigns leading at 4.1x
- Cost per acquisition decreased by 8%, indicating improved targeting efficiency
- Top-performing campaigns drove 65% of total conversions with only 40% of budget allocation
- Mobile traffic increased 22% but conversion rates lag desktop by 1.2 percentage points

Performance by Channel:
- Search: CTR 4.2%, Conv Rate 3.8%, ROAS 4.1x (Excellent)
- Display: CTR 0.8%, Conv Rate 1.2%, ROAS 2.1x (Good)
- Social: CTR 2.1%, Conv Rate 2.4%, ROAS 2.8x (Good)
- Video: CTR 1.5%, Conv Rate 1.8%, ROAS 1.9x (Needs attention)

Areas requiring immediate attention include mobile experience optimization and evening hour bid adjustments.

Overall Assessment: The data indicates positive momentum with 12% overall improvement in efficiency metrics. Strategic reallocation of budget toward top performers could yield an additional 15-20% improvement in ROAS."""
    
    def _generate_key_insights(self) -> str:
        return """1. Peak Performance Window: Analysis reveals that 67% of conversions occur between 10am-2pm and 7pm-9pm, suggesting optimal bid timing strategies.

2. Creative Fatigue Detected: Top-performing ad creatives show 18% decline in CTR over the past 14 days, indicating need for creative refresh.

3. Geographic Opportunity: Urban markets outperform rural by 2.3x in conversion rate, presenting expansion opportunity.

4. Device Gap: Mobile users show 34% higher engagement but 28% lower conversion rate than desktop, indicating UX friction.

5. Audience Segment Value: Returning visitors convert at 4.2x the rate of new visitors, emphasizing retargeting importance."""
    
    def _generate_anomalies(self) -> str:
        return """1. Traffic Spike Anomaly: Unusual 340% traffic increase detected on Tuesday 3pm-5pm without corresponding ad spend increase - possible viral content or bot activity.

2. Conversion Drop: Sudden 45% conversion rate decrease on mobile devices starting Thursday - potential checkout flow issue detected.

3. CPC Variance: Cost-per-click for branded keywords increased 67% despite stable impression share - competitor bidding activity suspected.

4. Bounce Rate Spike: Landing page bounce rate jumped from 42% to 78% for Campaign D - page load time increased from 2.1s to 6.8s.

5. Attribution Discrepancy: 23% gap between platform-reported and analytics conversions - tracking pixel implementation review recommended."""
    
    def _generate_recommendations(self) -> str:
        return """1. Increase Budget Allocation: Shift 20% of budget from underperforming campaigns to top performers to maximize ROI.

2. Optimize Mobile Experience: Mobile conversion rates are 30% lower than desktop. Prioritize mobile landing page improvements.

3. Adjust Bid Strategy: Implement time-of-day bid modifiers to capitalize on peak conversion hours (10am-2pm and 7pm-9pm).

4. A/B Test Creative: Current top creatives are showing fatigue. Launch new creative variants within 2 weeks.

5. Expand Audience Targeting: Look-alike audiences show strong potential. Increase testing budget by 15%."""
    
    def _generate_trend_analysis(self) -> str:
        return """Trend Analysis:

Positive Trends:
- Steady week-over-week growth in conversions (+5% average)
- Decreasing cost per click trend over the past 30 days
- Increasing engagement rates on video content

Concerning Trends:
- Rising impression costs in competitive segments
- Slight decline in average order value
- Increasing bounce rates on mobile devices

Seasonal Factors:
- Expected uptick in traffic as holiday season approaches
- Competitive pressure likely to increase ad costs by 20-30%"""
    
    def _generate_campaign_insights(self) -> str:
        return """Campaign Performance Insights:

Top Performers:
- Campaign A leads with 4.2% CTR and 2.8% conversion rate
- Campaign B shows highest ROAS at 4.5x despite lower volume
- Retargeting campaigns deliver 3x higher conversion rates

Underperformers:
- Campaign D has CTR below 0.5% - recommend pausing or restructuring
- Broad match keywords driving low-quality traffic in Campaign E

Opportunities:
- Scale Campaign A by 50% based on consistent performance
- Apply Campaign B's creative strategy to similar audiences
- Test Campaign A's landing page across other campaigns"""
    
    def _generate_generic_insight(self) -> str:
        return """Data Analysis Insight:

Based on the available data, several patterns emerge that warrant attention.

The primary metrics indicate overall healthy performance with room for optimization.
Key performance indicators are trending positively, though some segments show 
opportunities for improvement.

Further analysis is recommended to identify specific action items and
quantify the potential impact of proposed optimizations."""


# Tool Input Schemas
class ExecutiveSummaryInput(BaseModel):
    """Input for executive summary generation."""
    analysis_names: List[str] = Field(description="Names of analyses to summarize")
    focus_areas: Optional[List[str]] = Field(default=None, description="Specific areas to focus on")


class CampaignInsightsInput(BaseModel):
    """Input for campaign insights generation."""
    dataset_name: str = Field(description="Name of the campaign dataset")
    metrics: List[str] = Field(default=["CTR", "CVR", "ROAS"], description="Metrics to analyze")


class TrendAnalysisInput(BaseModel):
    """Input for trend analysis."""
    analysis_names: List[str] = Field(description="Names of analyses with trend data")
    time_period: str = Field(default="week", description="Time period for trend analysis")


class RecommendationsInput(BaseModel):
    """Input for recommendations generation."""
    analysis_names: List[str] = Field(description="Names of analyses to base recommendations on")
    max_recommendations: int = Field(default=5, description="Maximum number of recommendations")


class CustomQueryInput(BaseModel):
    """Input for custom query."""
    query: str = Field(description="The question or query to answer")
    context_data: Optional[str] = Field(default=None, description="Additional context data")


# CrewAI Tools
class ExecutiveSummaryTool(BaseTool):
    """Tool for generating executive summaries."""
    name: str = "executive_summary"
    description: str = "Generate an executive summary from analysis results. Provides high-level overview suitable for leadership."
    args_schema: Type[BaseModel] = ExecutiveSummaryInput
    
    def _run(self, analysis_names: List[str], focus_areas: Optional[List[str]] = None) -> str:
        try:
            # Gather analysis data
            analyses = []
            for name in analysis_names:
                if name in InsightGenerationAgent._analyses:
                    analyses.append(InsightGenerationAgent._analyses[name])
            
            if not analyses:
                return "No analysis data found to summarize."
            
            # Build prompt
            prompt = self._build_summary_prompt(analyses, focus_areas)
            
            # Generate with LLM
            response = InsightGenerationAgent._llm_provider.generate(
                prompt,
                context="You are a senior business analyst creating executive summaries for AdTech performance reports. Be concise, data-driven, and actionable."
            )
            
            # Store result
            InsightGenerationAgent._report.executive_summary = response
            
            return response
        except Exception as e:
            return f"Error generating summary: {str(e)}"
    
    def _build_summary_prompt(self, analyses: List[Any], focus_areas: Optional[List[str]]) -> str:
        prompt_parts = ["Generate an executive summary for the following analysis results:\n"]
        
        for analysis in analyses:
            prompt_parts.append(f"\n--- {analysis.get('name', 'Analysis')} ---")
            if 'metrics' in analysis:
                for metric in analysis['metrics']:
                    prompt_parts.append(f"- {metric['name']}: {metric['value']}{metric.get('unit', '')}")
            if 'summary_stats' in analysis:
                prompt_parts.append(f"Summary: {json.dumps(analysis['summary_stats'], default=str)[:500]}")
        
        if focus_areas:
            prompt_parts.append(f"\nFocus particularly on: {', '.join(focus_areas)}")
        
        prompt_parts.append("\nProvide a concise executive summary with key highlights and areas needing attention.")
        
        return "\n".join(prompt_parts)


class CampaignInsightsTool(BaseTool):
    """Tool for generating campaign-specific insights."""
    name: str = "campaign_insights"
    description: str = "Generate detailed insights about campaign performance including top/bottom performers and optimization opportunities."
    args_schema: Type[BaseModel] = CampaignInsightsInput
    
    def _run(self, dataset_name: str, metrics: List[str] = ["CTR", "CVR", "ROAS"]) -> str:
        try:
            # Get relevant analysis
            analysis = InsightGenerationAgent._analyses.get(f"{dataset_name}_adtech_metrics", {})
            
            prompt = f"""Analyze campaign performance based on the following metrics: {', '.join(metrics)}

Analysis Data:
{json.dumps(analysis, default=str)[:1000]}

Provide insights on:
1. Top performing campaigns and why they succeed
2. Underperforming campaigns and potential issues
3. Specific optimization opportunities
4. Quick wins that can be implemented immediately"""
            
            response = InsightGenerationAgent._llm_provider.generate(
                prompt,
                context="You are an AdTech performance analyst providing campaign optimization insights."
            )
            
            # Store as insight
            insight = Insight(
                title="Campaign Performance Insights",
                content=response,
                category="campaign",
                priority="high",
                data_source=dataset_name
            )
            InsightGenerationAgent._report.key_findings.append(insight)
            
            return response
        except Exception as e:
            return f"Error generating campaign insights: {str(e)}"


class TrendAnalysisTool(BaseTool):
    """Tool for analyzing trends in data."""
    name: str = "trend_analysis"
    description: str = "Analyze trends over time and identify patterns, seasonality, and anomalies."
    args_schema: Type[BaseModel] = TrendAnalysisInput
    
    def _run(self, analysis_names: List[str], time_period: str = "week") -> str:
        try:
            # Gather trend data
            trend_data = []
            for name in analysis_names:
                if name in InsightGenerationAgent._analyses:
                    analysis = InsightGenerationAgent._analyses[name]
                    if 'period_comparison' in analysis:
                        trend_data.append(analysis['period_comparison'])
            
            prompt = f"""Analyze the following trend data for {time_period}-over-{time_period} patterns:

Trend Data:
{json.dumps(trend_data, default=str)[:1000]}

Provide:
1. Key trends identified (positive and negative)
2. Patterns or seasonality observed
3. Anomalies or unexpected changes
4. Predictions for near-term performance"""
            
            response = InsightGenerationAgent._llm_provider.generate(
                prompt,
                context="You are a data analyst specializing in time series analysis and trend identification."
            )
            
            InsightGenerationAgent._report.trends.append({
                'period': time_period,
                'analysis': response,
                'sources': analysis_names
            })
            
            return response
        except Exception as e:
            return f"Error analyzing trends: {str(e)}"


class RecommendationsTool(BaseTool):
    """Tool for generating actionable recommendations."""
    name: str = "generate_recommendations"
    description: str = "Generate specific, actionable recommendations based on analysis results."
    args_schema: Type[BaseModel] = RecommendationsInput
    
    def _run(self, analysis_names: List[str], max_recommendations: int = 5) -> str:
        try:
            # Gather all analysis data
            all_data = {}
            for name in analysis_names:
                if name in InsightGenerationAgent._analyses:
                    all_data[name] = InsightGenerationAgent._analyses[name]
            
            prompt = f"""Based on the following analysis results, generate {max_recommendations} specific, actionable recommendations:

Analysis Data:
{json.dumps(all_data, default=str)[:1500]}

For each recommendation:
1. State the recommendation clearly
2. Explain the rationale based on data
3. Estimate potential impact
4. Provide implementation priority (high/medium/low)"""
            
            response = InsightGenerationAgent._llm_provider.generate(
                prompt,
                context="You are a strategic advisor providing data-driven recommendations for marketing optimization."
            )
            
            # Parse and store recommendations
            InsightGenerationAgent._report.recommendations = response.split('\n\n')[:max_recommendations]
            
            return response
        except Exception as e:
            return f"Error generating recommendations: {str(e)}"


class CustomQueryTool(BaseTool):
    """Tool for answering custom queries about the data."""
    name: str = "custom_query"
    description: str = "Answer a custom question or query about the data using AI analysis."
    args_schema: Type[BaseModel] = CustomQueryInput
    
    def _run(self, query: str, context_data: Optional[str] = None) -> str:
        try:
            # Build context from all analyses
            all_analyses = json.dumps(InsightGenerationAgent._analyses, default=str)[:2000]
            
            prompt = f"""Question: {query}

Available Data Context:
{all_analyses}

{f'Additional Context: {context_data}' if context_data else ''}

Provide a clear, data-driven answer to the question."""
            
            response = InsightGenerationAgent._llm_provider.generate(
                prompt,
                context="You are a data analyst answering questions about marketing and advertising data."
            )
            
            InsightGenerationAgent._report.custom_insights[query] = response
            
            return response
        except Exception as e:
            return f"Error processing query: {str(e)}"


class InsightGenerationAgent:
    """
    CrewAI Agent specialized in generating AI-powered insights.
    
    This agent can:
    - Generate executive summaries
    - Analyze campaign performance
    - Identify trends
    - Provide actionable recommendations
    - Answer custom queries
    """
    
    # Class-level storage
    _analyses: Dict[str, Any] = {}
    _report: InsightReport = InsightReport()
    _llm_provider: LLMProvider = MockLLMProvider()
    
    def __init__(
        self,
        llm_provider: Optional[Union[LLMProvider, str]] = None,
        use_mock: bool = False,
        verbose: bool = True,
        crew_llm: Optional[Any] = None
    ):
        """
        Initialize the Insight Generation Agent.
        
        Args:
            llm_provider: LLM provider instance or string ('openai', 'gemini', 'mock')
            use_mock: Force use of mock provider
            verbose: Whether to print detailed output
            crew_llm: LLM for CrewAI agent
        """
        self.verbose = verbose
        
        # Set up LLM provider
        if use_mock:
            InsightGenerationAgent._llm_provider = MockLLMProvider()
        elif isinstance(llm_provider, LLMProvider):
            InsightGenerationAgent._llm_provider = llm_provider
        elif llm_provider == 'openai':
            InsightGenerationAgent._llm_provider = OpenAIProvider()
        elif llm_provider == 'gemini':
            InsightGenerationAgent._llm_provider = GeminiProvider()
        else:
            InsightGenerationAgent._llm_provider = MockLLMProvider()
        
        # Initialize tools
        self.tools = [
            ExecutiveSummaryTool(),
            CampaignInsightsTool(),
            TrendAnalysisTool(),
            RecommendationsTool(),
            CustomQueryTool(),
        ]
        
        # Create the CrewAI agent
        self.agent = Agent(
            role="AI Insight Analyst",
            goal="Generate actionable, data-driven insights and recommendations from analysis results",
            backstory="""You are an expert business intelligence analyst with deep experience in AdTech
            and marketing analytics. You excel at synthesizing complex data into clear, actionable insights.
            You communicate findings in a way that executives can understand while providing enough detail
            for operational teams to take action. You always back up insights with data.""",
            tools=self.tools,
            llm=crew_llm,
            verbose=verbose,
            allow_delegation=False
        )
    
    @classmethod
    def reset(cls):
        """Reset all stored data and reports."""
        cls._analyses = {}
        cls._report = InsightReport()
    
    @classmethod
    def load_analyses(cls, analyses: Dict[str, Any]):
        """Load analysis results for insight generation."""
        cls._analyses.update(analyses)
    
    @classmethod
    def get_report(cls) -> InsightReport:
        """Get the generated insight report."""
        return cls._report
    
    def create_insight_task(self, analysis_names: List[str]) -> Task:
        """
        Create a task for generating insights.
        
        Args:
            analysis_names: Names of analyses to generate insights from
            
        Returns:
            CrewAI Task for insight generation
        """
        return Task(
            description=f"""Generate comprehensive insights from the following analyses: {', '.join(analysis_names)}

Your task:
1. Create an executive summary highlighting key findings
2. Analyze campaign performance and identify top/bottom performers
3. Identify trends and patterns in the data
4. Generate 5 actionable recommendations

Focus on business impact and actionable insights.""",
            expected_output="""Complete insight report containing:
- Executive summary (2-3 paragraphs)
- Key findings with supporting data
- Trend analysis
- Prioritized recommendations with rationale""",
            agent=self.agent
        )
    
    def generate_insights(self, analyses: Dict[str, Any]) -> InsightReport:
        """
        Directly generate insights without using CrewAI task execution.
        
        Args:
            analyses: Dict of analysis results
            
        Returns:
            InsightReport with all generated insights
        """
        # Reset and load data
        self.reset()
        self.load_analyses(analyses)
        
        # Convert analysis results to dict format
        for name, result in analyses.items():
            if hasattr(result, '__dict__'):
                self._analyses[name] = {
                    'name': result.name if hasattr(result, 'name') else name,
                    'metrics': [
                        {'name': m.name, 'value': m.value, 'unit': m.unit}
                        for m in (result.metrics if hasattr(result, 'metrics') else [])
                    ],
                    'summary_stats': result.summary_stats if hasattr(result, 'summary_stats') else None,
                    'period_comparison': result.period_comparison if hasattr(result, 'period_comparison') else None
                }
        
        analysis_names = list(self._analyses.keys())
        
        if self.verbose:
            print("\nGenerating insights...")
        
        # Generate executive summary
        summary_tool = ExecutiveSummaryTool()
        summary = summary_tool._run(analysis_names=analysis_names)
        if self.verbose:
            print(f"  Executive Summary: Generated ({len(summary)} chars)")
        
        # Generate key insights
        key_insights_response = self._llm_provider.generate(
            "Generate 5 key insights from the analysis data",
            context="You are a data analyst providing key insights."
        )
        # Parse key insights (each line starting with number is an insight)
        self._report.key_insights = [
            line.strip().lstrip('0123456789.-) ') 
            for line in key_insights_response.split('\n')
            if line.strip() and line.strip()[0].isdigit()
        ][:5]
        if self.verbose:
            print(f"  Key Insights: {len(self._report.key_insights)} insights generated")
        
        # Generate anomalies
        anomalies_response = self._llm_provider.generate(
            "Identify anomalies in the data",
            context="You are a data analyst detecting anomalies."
        )
        # Parse anomalies
        self._report.anomalies = [
            line.strip().lstrip('0123456789.-) ')
            for line in anomalies_response.split('\n')
            if line.strip() and line.strip()[0].isdigit()
        ][:5]
        if self.verbose:
            print(f"  Anomalies: {len(self._report.anomalies)} anomalies detected")
        
        # Generate recommendations
        rec_tool = RecommendationsTool()
        recs = rec_tool._run(analysis_names=analysis_names)
        if self.verbose:
            print(f"  Recommendations: Generated ({len(recs)} chars)")
        
        # Generate campaign insights if applicable
        for name in analysis_names:
            if 'adtech' in name.lower() or 'campaign' in name.lower():
                campaign_tool = CampaignInsightsTool()
                campaign_tool._run(dataset_name=name.replace('_adtech_metrics', ''))
        
        return self._report
    
    def answer_query(self, query: str, context: Optional[str] = None) -> str:
        """
        Answer a custom query about the data.
        
        Args:
            query: The question to answer
            context: Additional context
            
        Returns:
            Generated answer
        """
        tool = CustomQueryTool()
        return tool._run(query=query, context_data=context)
    
    def get_agent(self) -> Agent:
        """Get the underlying CrewAI agent."""
        return self.agent
    
    def get_tools(self) -> List[BaseTool]:
        """Get the list of tools available to this agent."""
        return self.tools
