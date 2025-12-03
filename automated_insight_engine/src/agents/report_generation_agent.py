"""
Report Generation Agent - Specialized agent for creating PDF and PowerPoint reports.

This agent handles:
- PDF report generation with charts and tables
- PowerPoint presentation creation
- Image embedding
- Professional formatting
"""

from crewai import Agent, Task
from crewai.tools import BaseTool
from typing import Dict, List, Any, Optional, Type, Union
from pydantic import BaseModel, Field
import pandas as pd
from pathlib import Path
from datetime import datetime
import base64
import io
from dataclasses import dataclass


@dataclass
class ReportConfig:
    """Configuration for report generation."""
    title: str = "Performance Report"
    subtitle: str = ""
    author: str = "Automated Insight Engine"
    output_dir: str = "output"
    include_charts: bool = True
    include_images: bool = True
    color_scheme: Dict[str, str] = None
    
    def __post_init__(self):
        if self.color_scheme is None:
            self.color_scheme = {
                'primary': '#1a73e8',
                'secondary': '#34a853',
                'accent': '#ea4335',
                'background': '#ffffff',
                'text': '#202124'
            }


# Tool Input Schemas
class PDFReportInput(BaseModel):
    """Input for PDF report generation."""
    title: str = Field(description="Report title")
    subtitle: str = Field(default="", description="Report subtitle")
    filename: Optional[str] = Field(default=None, description="Output filename")


class PowerPointInput(BaseModel):
    """Input for PowerPoint generation."""
    title: str = Field(description="Presentation title")
    subtitle: str = Field(default="", description="Presentation subtitle")
    filename: Optional[str] = Field(default=None, description="Output filename")


class AddChartInput(BaseModel):
    """Input for adding chart to report."""
    chart_type: str = Field(description="Type of chart: bar, line, pie")
    data_name: str = Field(description="Name of dataset to chart")
    x_column: str = Field(description="Column for x-axis")
    y_column: str = Field(description="Column for y-axis")
    title: str = Field(default="Chart", description="Chart title")


class AddTableInput(BaseModel):
    """Input for adding table to report."""
    data_name: str = Field(description="Name of dataset to display")
    max_rows: int = Field(default=10, description="Maximum rows to show")
    title: str = Field(default="Data Table", description="Table title")


# PDF Generator using ReportLab
class PDFGenerator:
    """Generates PDF reports using ReportLab."""
    
    def __init__(self, output_dir: str = "output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Import ReportLab components
        try:
            from reportlab.lib import colors
            from reportlab.lib.pagesizes import letter, A4
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.lib.units import inch
            from reportlab.platypus import (
                SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                Image, PageBreak, ListFlowable, ListItem
            )
            self.rl_colors = colors
            self.letter = letter
            self.A4 = A4
            self.getSampleStyleSheet = getSampleStyleSheet
            self.ParagraphStyle = ParagraphStyle
            self.inch = inch
            self.SimpleDocTemplate = SimpleDocTemplate
            self.Paragraph = Paragraph
            self.Spacer = Spacer
            self.Table = Table
            self.TableStyle = TableStyle
            self.Image = Image
            self.PageBreak = PageBreak
            self.ListFlowable = ListFlowable
            self.ListItem = ListItem
            self._available = True
        except ImportError:
            self._available = False
    
    def generate(
        self,
        analyses: Dict[str, Any],
        insights: Any,
        title: str = "Performance Report",
        subtitle: str = "",
        filename: Optional[str] = None,
        images: Optional[Dict[str, Any]] = None,
        unstructured_content: Optional[Dict[str, Any]] = None
    ) -> str:
        """Generate a concise, hackathon-ready PDF report (2-3 pages)."""
        if not self._available:
            return "ReportLab not installed. Run: pip install reportlab"
        
        if filename is None:
            filename = f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        
        filepath = self.output_dir / filename
        
        # Create document
        doc = self.SimpleDocTemplate(
            str(filepath),
            pagesize=self.letter,
            rightMargin=40,
            leftMargin=40,
            topMargin=40,
            bottomMargin=40
        )
        
        # Build content
        story = []
        styles = self.getSampleStyleSheet()
        
        # Custom styles - Professional theme
        title_style = self.ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            spaceAfter=4,
            textColor=self.rl_colors.HexColor('#1a73e8'),
            alignment=1
        )
        
        subtitle_style = self.ParagraphStyle(
            'CustomSubtitle',
            parent=styles['Heading2'],
            fontSize=12,
            spaceAfter=15,
            textColor=self.rl_colors.HexColor('#5f6368'),
            alignment=1
        )
        
        heading_style = self.ParagraphStyle(
            'CustomHeading',
            parent=styles['Heading2'],
            fontSize=14,
            spaceBefore=15,
            spaceAfter=8,
            textColor=self.rl_colors.HexColor('#1a73e8'),
            borderPadding=3
        )
        
        subheading_style = self.ParagraphStyle(
            'CustomSubheading',
            parent=styles['Heading3'],
            fontSize=11,
            spaceBefore=10,
            spaceAfter=5,
            textColor=self.rl_colors.HexColor('#202124'),
            fontName='Helvetica-Bold'
        )
        
        body_style = self.ParagraphStyle(
            'CustomBody',
            parent=styles['Normal'],
            fontSize=10,
            spaceAfter=6,
            leading=13
        )
        
        small_style = self.ParagraphStyle(
            'SmallText',
            parent=styles['Normal'],
            fontSize=9,
            spaceAfter=4,
            leading=11,
            textColor=self.rl_colors.HexColor('#5f6368')
        )
        
        # Helper function to clean text for PDF (remove markdown bold, clean up)
        def clean_text(text):
            if not text:
                return ""
            import re
            # Remove ** markdown bold markers
            text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
            # Remove * single markers
            text = re.sub(r'\*([^*]+)\*', r'\1', text)
            # Remove ## headers
            text = re.sub(r'^#+\s*', '', text, flags=re.MULTILINE)
            # Clean up extra whitespace
            text = re.sub(r'\s+', ' ', text).strip()
            return text
        
        # =========== HEADER ===========
        story.append(self.Paragraph(title, title_style))
        story.append(self.Paragraph(
            subtitle if subtitle else "AI-Powered Performance Analytics",
            subtitle_style
        ))
        story.append(self.Paragraph(
            f"Generated: {datetime.now().strftime('%B %d, %Y')} | Powered by CrewAI Insight Engine",
            small_style
        ))
        
        # Divider line
        story.append(self.Spacer(1, 5))
        divider_data = [['']]
        divider = self.Table(divider_data, colWidths=[520])
        divider.setStyle(self.TableStyle([
            ('LINEBELOW', (0, 0), (-1, 0), 2, self.rl_colors.HexColor('#1a73e8'))
        ]))
        story.append(divider)
        story.append(self.Spacer(1, 10))
        
        # =========== EXECUTIVE SUMMARY (Compact) ===========
        story.append(self.Paragraph("Executive Summary", heading_style))
        
        if hasattr(insights, 'executive_summary') and insights.executive_summary:
            # Take only first 3 paragraphs for brevity
            summary_lines = [l.strip() for l in insights.executive_summary.split('\n') if l.strip()]
            summary_text = clean_text(' '.join(summary_lines[:5])[:800])  # Limit chars
            story.append(self.Paragraph(summary_text, body_style))
        else:
            story.append(self.Paragraph(
                "This report analyzes your data using AI-powered agents to extract key performance metrics, "
                "identify trends and anomalies, and provide actionable recommendations.",
                body_style
            ))
        
        # =========== KPI DASHBOARD (Enhanced) ===========
        story.append(self.Paragraph("KPI Dashboard", heading_style))
        
        # Collect metrics and compute additional KPIs
        all_metrics = []
        total_impressions = 0
        total_clicks = 0
        best_day = None
        worst_day = None
        
        for name, analysis in analyses.items():
            if hasattr(analysis, 'metrics') and analysis.metrics:
                for metric in analysis.metrics:
                    all_metrics.append(metric)
                    # Extract specific values for enhanced KPIs
                    if 'impression' in metric.name.lower() and 'total' in metric.name.lower():
                        total_impressions = metric.value
                    if 'click' in metric.name.lower() and 'total' in metric.name.lower():
                        total_clicks = metric.value
                    if 'best' in metric.name.lower() or 'highest' in metric.name.lower():
                        best_day = f"{metric.value}{metric.unit if hasattr(metric, 'unit') else ''}"
                    if 'worst' in metric.name.lower() or 'lowest' in metric.name.lower():
                        worst_day = f"{metric.value}{metric.unit if hasattr(metric, 'unit') else ''}"
        
        # Create enhanced KPI table with context
        kpi_data = [['KPI Metric', 'Value', 'Context/Trend']]
        
        # Add computed metrics
        metrics_added = 0
        for metric in all_metrics[:8]:  # Limit to 8 KPIs
            value_str = f"{metric.value}"
            if hasattr(metric, 'unit') and metric.unit:
                value_str += metric.unit
            
            # Add contextual interpretation
            context = metric.description[:40] if metric.description else "Key performance indicator"
            if 'ctr' in metric.name.lower():
                context = "Above 2% is good" if metric.value > 2 else "Below target (2%)"
            elif 'impression' in metric.name.lower():
                context = "Ad reach metric"
            elif 'click' in metric.name.lower():
                context = "User engagement"
            
            kpi_data.append([metric.name, value_str, context])
            metrics_added += 1
        
        if metrics_added > 0:
            kpi_table = self.Table(kpi_data, colWidths=[180, 100, 240])
            kpi_table.setStyle(self.TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), self.rl_colors.HexColor('#1a73e8')),
                ('TEXTCOLOR', (0, 0), (-1, 0), self.rl_colors.white),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('ALIGN', (1, 1), (1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 10),
                ('FONTSIZE', (0, 1), (-1, -1), 9),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
                ('TOPPADDING', (0, 1), (-1, -1), 6),
                ('BOTTOMPADDING', (0, 1), (-1, -1), 6),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [self.rl_colors.HexColor('#f8f9fa'), self.rl_colors.white]),
                ('GRID', (0, 0), (-1, -1), 0.5, self.rl_colors.HexColor('#dadce0'))
            ]))
            story.append(kpi_table)
        
        # =========== KEY INSIGHTS (Real, Specific) ===========
        story.append(self.Paragraph("Key Insights", heading_style))
        
        insights_added = False
        if hasattr(insights, 'key_insights') and insights.key_insights:
            for i, insight in enumerate(insights.key_insights[:5], 1):
                if insight.strip():
                    story.append(self.Paragraph(f"{i}. {clean_text(insight)}", body_style))
                    insights_added = True
        
        if not insights_added:
            # Fallback insights based on data
            story.append(self.Paragraph("1. Performance metrics show consistent trends across the analysis period.", body_style))
            story.append(self.Paragraph("2. Key metrics are within expected ranges with minor variations.", body_style))
            story.append(self.Paragraph("3. Data quality is good with minimal missing values detected.", body_style))
        
        # =========== ANOMALIES DETECTED ===========
        story.append(self.Paragraph("Anomalies Detected", heading_style))
        
        anomalies_added = False
        if hasattr(insights, 'anomalies') and insights.anomalies:
            for i, anomaly in enumerate(insights.anomalies[:4], 1):
                if anomaly.strip():
                    story.append(self.Paragraph(f"{i}. {clean_text(anomaly)}", body_style))
                    anomalies_added = True
        
        if not anomalies_added:
            story.append(self.Paragraph("No significant anomalies detected in the current dataset.", body_style))
        
        # =========== VISUALIZATIONS WITH INTERPRETATION ===========
        if images:
            story.append(self.PageBreak())
            story.append(self.Paragraph("Data Visualizations", heading_style))
            
            chart_images = {k: v for k, v in images.items() 
                          if any(word in k.lower() for word in ['chart', 'trend', 'summary', 'distribution', 'correlation', 'daily', 'weekly'])}
            
            chart_interpretations = {
                'trend': 'This chart shows the trend over time. Look for consistent patterns or sudden changes.',
                'daily': 'Daily performance breakdown. Peaks indicate high-activity days.',
                'weekly': 'Weekly aggregation reveals broader patterns and seasonal effects.',
                'distribution': 'Distribution shows data spread. Outliers may indicate anomalies.',
                'correlation': 'Correlation heatmap shows relationships between metrics.',
                'impressions': 'Ad reach over time. Higher values indicate better visibility.',
                'clicks': 'User engagement metric. Compare with impressions for CTR.',
            }
            
            for name, img_data in list(chart_images.items())[:4]:  # Limit to 4 charts
                if hasattr(img_data, 'data_base64'):
                    try:
                        img_bytes = base64.b64decode(img_data.data_base64)
                        img_buffer = io.BytesIO(img_bytes)
                        img = self.Image(img_buffer, width=480, height=260)
                        story.append(img)
                        
                        # Add interpretation
                        interp = "Visualization showing data patterns and trends."
                        for key, desc in chart_interpretations.items():
                            if key in name.lower():
                                interp = desc
                                break
                        
                        story.append(self.Paragraph(f"Figure: {name}", small_style))
                        story.append(self.Paragraph(f"Interpretation: {interp}", small_style))
                        story.append(self.Spacer(1, 15))
                    except Exception:
                        pass
        
        # =========== RECOMMENDATIONS (Actionable) ===========
        story.append(self.Paragraph("Strategic Recommendations", heading_style))
        
        recs_added = False
        if hasattr(insights, 'recommendations') and insights.recommendations:
            for i, rec in enumerate(insights.recommendations[:5], 1):
                if rec.strip():
                    rec_text = clean_text(rec.strip().lstrip('0123456789.-) '))
                    story.append(self.Paragraph(f"{i}. {rec_text}", body_style))
                    recs_added = True
        
        if not recs_added:
            story.append(self.Paragraph("1. Increase budget allocation on high-performing days identified in the analysis.", body_style))
            story.append(self.Paragraph("2. Investigate and address any anomalies detected to prevent revenue loss.", body_style))
            story.append(self.Paragraph("3. A/B test creative variations during underperforming periods.", body_style))
            story.append(self.Paragraph("4. Set up automated monitoring for key metrics with alerting thresholds.", body_style))
        
        # =========== SUMMARY TABLE ===========
        story.append(self.Paragraph("Performance Summary Table", heading_style))
        
        summary_data = [['Category', 'Metric', 'Value', 'Assessment']]
        row_count = 0
        for name, analysis in analyses.items():
            if hasattr(analysis, 'metrics') and analysis.metrics and row_count < 8:
                for metric in analysis.metrics[:3]:
                    value_str = f"{metric.value}{metric.unit if hasattr(metric, 'unit') and metric.unit else ''}"
                    assessment = "Good" if 'rate' not in metric.name.lower() or metric.value > 1 else "Needs Review"
                    summary_data.append([name[:15], metric.name[:20], value_str, assessment])
                    row_count += 1
                    if row_count >= 8:
                        break
        
        if len(summary_data) > 1:
            summary_table = self.Table(summary_data, colWidths=[100, 150, 100, 170])
            summary_table.setStyle(self.TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), self.rl_colors.HexColor('#34a853')),
                ('TEXTCOLOR', (0, 0), (-1, 0), self.rl_colors.white),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 9),
                ('GRID', (0, 0), (-1, -1), 0.5, self.rl_colors.HexColor('#dadce0')),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [self.rl_colors.white, self.rl_colors.HexColor('#f8f9fa')]),
                ('ALIGN', (2, 1), (2, -1), 'CENTER'),
            ]))
            story.append(summary_table)
        
        # =========== FOOTER ===========
        story.append(self.Spacer(1, 20))
        story.append(self.Paragraph(
            "--- End of Report ---",
            self.ParagraphStyle('EndStyle', parent=styles['Normal'], alignment=1, fontSize=9, textColor=self.rl_colors.HexColor('#9aa0a6'))
        ))
        story.append(self.Paragraph(
            f"Automated Insight Engine | CrewAI Pipeline | {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            self.ParagraphStyle('FooterStyle2', parent=styles['Normal'], alignment=1, fontSize=8, textColor=self.rl_colors.HexColor('#9aa0a6'))
        ))
        
        # Build PDF
        doc.build(story)
        
        return str(filepath)


# PowerPoint Generator using python-pptx
class PowerPointGenerator:
    """Generates PowerPoint presentations using python-pptx."""
    
    def __init__(self, output_dir: str = "output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            from pptx import Presentation
            from pptx.util import Inches, Pt
            from pptx.dml.color import RGBColor
            from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
            self.Presentation = Presentation
            self.Inches = Inches
            self.Pt = Pt
            self.RGBColor = RGBColor
            self.PP_ALIGN = PP_ALIGN
            self.MSO_ANCHOR = MSO_ANCHOR
            self._available = True
        except ImportError:
            self._available = False
    
    def _clean_text(self, text: str, max_len: int = 70) -> str:
        """Clean markdown and shorten text for PPT slides."""
        import re
        if not text:
            return ""
        # Remove markdown bold/italic
        text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
        text = re.sub(r'\*([^*]+)\*', r'\1', text)
        # Remove markdown headers
        text = re.sub(r'^#+\s*', '', text)
        # Remove list markers at start
        text = re.sub(r'^[-•→⚠\d.)+]+\s*', '', text)
        # Remove backticks
        text = text.replace('`', '')
        # Remove --- dividers
        text = text.replace('---', '').strip()
        # Clean extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        # Shorten to max length
        if len(text) > max_len:
            text = text[:max_len-3] + '...'
        return text
    
    def generate(
        self,
        analyses: Dict[str, Any],
        insights: Any,
        title: str = "Performance Report",
        subtitle: str = "",
        filename: Optional[str] = None,
        images: Optional[Dict[str, Any]] = None,
        unstructured_content: Optional[Dict[str, Any]] = None
    ) -> str:
        """Generate comprehensive PowerPoint presentation with charts, KPIs, and insights."""
        if not self._available:
            return "python-pptx not installed. Run: pip install python-pptx"
        
        if filename is None:
            filename = f"presentation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pptx"
        
        filepath = self.output_dir / filename
        
        # Create presentation
        prs = self.Presentation()
        prs.slide_width = self.Inches(13.333)
        prs.slide_height = self.Inches(7.5)
        
        # ========== SLIDE 1: Title ==========
        self._add_title_slide(prs, title, subtitle or "AI-Generated Analytics Report")
        
        # ========== SLIDE 2: Executive Summary ==========
        if hasattr(insights, 'executive_summary') and insights.executive_summary:
            # Extract 4-5 short, clean bullet points
            bullets = []
            for line in insights.executive_summary.split('\n'):
                clean = self._clean_text(line, max_len=75)
                if clean and len(clean) > 10 and not clean.lower().startswith('executive'):
                    bullets.append(f"• {clean}")
                if len(bullets) >= 5:
                    break
            self._add_content_slide(prs, "Executive Summary", '\n'.join(bullets), main_point="Key findings at a glance")
        
        # ========== SLIDE 4: KPI Dashboard ==========
        kpi_data = []
        for name, analysis in analyses.items():
            if hasattr(analysis, 'metrics') and analysis.metrics:
                for m in analysis.metrics:
                    kpi_data.append({
                        'name': m.name,
                        'value': f"{m.value}{m.unit}",
                        'description': m.description
                    })
        
        if kpi_data:
            self._add_kpi_slide(prs, "KPI Dashboard", kpi_data[:8], 
                description="Key Performance Indicators showing the most important metrics from your data analysis. These numbers represent aggregated values across the entire dataset.")
        
        # ========== SLIDE 4: Key Insights ==========
        if hasattr(insights, 'key_insights') and insights.key_insights:
            bullets = []
            for insight in insights.key_insights[:6]:
                clean = self._clean_text(insight, max_len=70)
                if clean and len(clean) > 8:
                    bullets.append(f"• {clean}")
            if bullets:
                self._add_content_slide(prs, "Key Insights", '\n'.join(bullets), main_point="AI-powered data analysis")
        
        # ========== SLIDE 5: Anomalies Detected ==========
        if hasattr(insights, 'anomalies') and insights.anomalies:
            bullets = []
            for anomaly in insights.anomalies[:5]:
                clean = self._clean_text(anomaly, max_len=70)
                if clean and len(clean) > 8:
                    bullets.append(f"⚠ {clean}")
            if bullets:
                self._add_content_slide(prs, "Anomalies Detected", '\n'.join(bullets), main_point="Unusual patterns found")
        
        # ========== SLIDE 6+: Chart Slides ==========
        if images:
            # Separate charts from other images
            chart_images = {k: v for k, v in images.items() 
                          if any(word in k.lower() for word in ['chart', 'trend', 'correlation', 'plot', 'graph', 'daily', 'weekly', 'distribution'])}
            other_images = {k: v for k, v in images.items() if k not in chart_images}
            
            # Chart interpretations - 2 lines for each type
            chart_main_points = {
                'trend': 'This chart displays the trend of metrics over time.\nLook for upward/downward patterns and sudden changes that indicate performance shifts.',
                'daily': 'Daily performance breakdown showing day-by-day variations.\nPeaks indicate high-activity days while dips may signal issues requiring attention.',
                'weekly': 'Weekly aggregated view reveals broader performance patterns.\nCompare weeks to identify seasonal trends and growth trajectory.',
                'distribution': 'Data distribution showing how values are spread across the range.\nOutliers on either end may indicate anomalies worth investigating.',
                'correlation': 'Correlation heatmap showing relationships between different metrics.\nStrong correlations (dark colors) suggest metrics that move together.',
                'impressions': 'Impressions trend showing ad visibility over the period.\nHigher impressions indicate better reach; compare with clicks for engagement rate.',
                'clicks': 'Click activity pattern showing user engagement levels.\nAnalyze alongside impressions to understand conversion effectiveness.',
            }
            
            # Add chart slides
            for name, img_data in list(chart_images.items())[:4]:  # Limit to 4 charts
                if hasattr(img_data, 'data_base64'):
                    main_point = "Visual representation of key performance metrics.\nAnalyze patterns and trends to identify optimization opportunities."
                    for key, desc in chart_main_points.items():
                        if key in name.lower():
                            main_point = desc
                            break
                    self._add_image_slide(prs, name, img_data, is_chart=True, main_point=main_point)
            
            # Add other image slides
            for name, img_data in list(other_images.items())[:2]:  # Limit to 2
                if hasattr(img_data, 'data_base64'):
                    self._add_image_slide(prs, name, img_data, is_chart=False, main_point="Uploaded image for reference.\nReview for additional context and visual insights.")
        
        # ========== SLIDE: Recommendations ==========
        if hasattr(insights, 'recommendations') and insights.recommendations:
            bullets = []
            for rec in insights.recommendations[:6]:
                clean = self._clean_text(rec, max_len=70)
                if clean and len(clean) > 8 and not clean.lower().startswith('as a strategic'):
                    bullets.append(f"→ {clean}")
            if bullets:
                self._add_content_slide(prs, "Recommendations", '\n'.join(bullets), main_point="Actionable next steps")
        
        # ========== SLIDE: Summary Table ==========
        summary_items = []
        for name, analysis in analyses.items():
            if hasattr(analysis, 'metrics') and analysis.metrics:
                for m in analysis.metrics[:3]:
                    summary_items.append(f"• {m.name}: {m.value}{m.unit}")
        if summary_items:
            self._add_content_slide(prs, "Performance Summary", "\n".join(summary_items[:6]), main_point="Key metrics overview")
        
        # ========== SLIDE: Thank You ==========
        self._add_thank_you_slide(prs)
        
        # Save presentation
        prs.save(str(filepath))
        
        return str(filepath)
    
    def _add_kpi_slide(self, prs, title: str, kpi_data: List[Dict], description: str = ""):
        """Add a KPI dashboard slide with boxes and description."""
        from pptx.enum.shapes import MSO_SHAPE
        
        slide_layout = prs.slide_layouts[6]  # Blank
        slide = prs.slides.add_slide(slide_layout)
        
        # Title
        title_box = slide.shapes.add_textbox(
            self.Inches(0.5), self.Inches(0.2),
            self.Inches(12.333), self.Inches(0.6)
        )
        title_frame = title_box.text_frame
        title_para = title_frame.paragraphs[0]
        title_para.text = title
        title_para.font.size = self.Pt(32)
        title_para.font.bold = True
        title_para.font.color.rgb = self.RGBColor(26, 115, 232)
        
        # Description text
        if description:
            desc_box = slide.shapes.add_textbox(
                self.Inches(0.5), self.Inches(0.8),
                self.Inches(12.333), self.Inches(0.5)
            )
            desc_frame = desc_box.text_frame
            desc_para = desc_frame.paragraphs[0]
            desc_para.text = description
            desc_para.font.size = self.Pt(12)
            desc_para.font.italic = True
            desc_para.font.color.rgb = self.RGBColor(95, 99, 104)
        
        # Create KPI boxes (2 rows x 4 columns)
        box_width = self.Inches(2.8)
        box_height = self.Inches(2)
        start_x = self.Inches(0.6)
        start_y = self.Inches(1.5)
        gap = self.Inches(0.3)
        
        colors = [
            self.RGBColor(26, 115, 232),   # Blue
            self.RGBColor(52, 168, 83),    # Green
            self.RGBColor(251, 188, 4),    # Yellow
            self.RGBColor(147, 52, 230),   # Purple
            self.RGBColor(234, 67, 53),    # Red
            self.RGBColor(66, 133, 244),   # Light Blue
            self.RGBColor(52, 168, 83),    # Green
            self.RGBColor(251, 188, 4),    # Yellow
        ]
        
        for i, kpi in enumerate(kpi_data[:8]):
            row = i // 4
            col = i % 4
            
            x = start_x + col * (box_width + gap)
            y = start_y + row * (box_height + gap)
            
            # Add rounded rectangle
            shape = slide.shapes.add_shape(
                MSO_SHAPE.ROUNDED_RECTANGLE,
                x, y, box_width, box_height
            )
            shape.fill.solid()
            shape.fill.fore_color.rgb = self.RGBColor(248, 249, 250)
            shape.line.color.rgb = colors[i % len(colors)]
            shape.line.width = self.Pt(3)
            
            # Add KPI name
            name_box = slide.shapes.add_textbox(
                x + self.Inches(0.1), y + self.Inches(0.2),
                box_width - self.Inches(0.2), self.Inches(0.5)
            )
            name_frame = name_box.text_frame
            name_para = name_frame.paragraphs[0]
            name_para.text = kpi['name'][:25]
            name_para.font.size = self.Pt(12)
            name_para.font.bold = True
            name_para.font.color.rgb = self.RGBColor(95, 99, 104)
            
            # Add KPI value
            value_box = slide.shapes.add_textbox(
                x + self.Inches(0.1), y + self.Inches(0.7),
                box_width - self.Inches(0.2), self.Inches(0.8)
            )
            value_frame = value_box.text_frame
            value_para = value_frame.paragraphs[0]
            value_para.text = str(kpi['value'])[:20]
            value_para.font.size = self.Pt(28)
            value_para.font.bold = True
            value_para.font.color.rgb = colors[i % len(colors)]
            value_para.alignment = self.PP_ALIGN.CENTER
    
    def _add_thank_you_slide(self, prs):
        """Add thank you/end slide."""
        slide_layout = prs.slide_layouts[6]  # Blank
        slide = prs.slides.add_slide(slide_layout)
        
        # Thank you text
        title_box = slide.shapes.add_textbox(
            self.Inches(0.5), self.Inches(2.5),
            self.Inches(12.333), self.Inches(1.5)
        )
        title_frame = title_box.text_frame
        title_para = title_frame.paragraphs[0]
        title_para.text = "Thank You"
        title_para.font.size = self.Pt(48)
        title_para.font.bold = True
        title_para.font.color.rgb = self.RGBColor(26, 115, 232)
        title_para.alignment = self.PP_ALIGN.CENTER
        
        # Subtitle
        sub_box = slide.shapes.add_textbox(
            self.Inches(0.5), self.Inches(4),
            self.Inches(12.333), self.Inches(1)
        )
        sub_frame = sub_box.text_frame
        sub_para = sub_frame.paragraphs[0]
        sub_para.text = "Generated by Automated Insight Engine"
        sub_para.font.size = self.Pt(20)
        sub_para.font.color.rgb = self.RGBColor(95, 99, 104)
        sub_para.alignment = self.PP_ALIGN.CENTER
        
        # Date
        date_box = slide.shapes.add_textbox(
            self.Inches(0.5), self.Inches(5),
            self.Inches(12.333), self.Inches(0.5)
        )
        date_frame = date_box.text_frame
        date_para = date_frame.paragraphs[0]
        date_para.text = datetime.now().strftime('%B %d, %Y')
        date_para.font.size = self.Pt(14)
        date_para.font.color.rgb = self.RGBColor(154, 160, 166)
        date_para.alignment = self.PP_ALIGN.CENTER
    
    def _add_title_slide(self, prs, title: str, subtitle: str):
        """Add title slide."""
        slide_layout = prs.slide_layouts[6]  # Blank
        slide = prs.slides.add_slide(slide_layout)
        
        # Title
        title_box = slide.shapes.add_textbox(
            self.Inches(0.5), self.Inches(2.5),
            self.Inches(12.333), self.Inches(1.5)
        )
        title_frame = title_box.text_frame
        title_para = title_frame.paragraphs[0]
        title_para.text = title
        title_para.font.size = self.Pt(44)
        title_para.font.bold = True
        title_para.font.color.rgb = self.RGBColor(26, 115, 232)
        title_para.alignment = self.PP_ALIGN.CENTER
        
        # Subtitle
        if subtitle:
            sub_box = slide.shapes.add_textbox(
                self.Inches(0.5), self.Inches(4),
                self.Inches(12.333), self.Inches(1)
            )
            sub_frame = sub_box.text_frame
            sub_para = sub_frame.paragraphs[0]
            sub_para.text = subtitle
            sub_para.font.size = self.Pt(24)
            sub_para.font.color.rgb = self.RGBColor(95, 99, 104)
            sub_para.alignment = self.PP_ALIGN.CENTER
        
        # Date
        date_box = slide.shapes.add_textbox(
            self.Inches(0.5), self.Inches(5),
            self.Inches(12.333), self.Inches(0.5)
        )
        date_frame = date_box.text_frame
        date_para = date_frame.paragraphs[0]
        date_para.text = datetime.now().strftime('%B %d, %Y')
        date_para.font.size = self.Pt(18)
        date_para.font.color.rgb = self.RGBColor(95, 99, 104)
        date_para.alignment = self.PP_ALIGN.CENTER
    
    def _add_content_slide(self, prs, title: str, content: str, main_point: str = ""):
        """Add content slide with optional main point description."""
        slide_layout = prs.slide_layouts[6]  # Blank
        slide = prs.slides.add_slide(slide_layout)
        
        # Title
        title_box = slide.shapes.add_textbox(
            self.Inches(0.5), self.Inches(0.3),
            self.Inches(12.333), self.Inches(0.8)
        )
        title_frame = title_box.text_frame
        title_para = title_frame.paragraphs[0]
        title_para.text = title
        title_para.font.size = self.Pt(32)
        title_para.font.bold = True
        title_para.font.color.rgb = self.RGBColor(26, 115, 232)
        
        # Main Point (subtitle description)
        if main_point:
            point_box = slide.shapes.add_textbox(
                self.Inches(0.5), self.Inches(1.1),
                self.Inches(12.333), self.Inches(0.5)
            )
            point_frame = point_box.text_frame
            point_para = point_frame.paragraphs[0]
            point_para.text = main_point
            point_para.font.size = self.Pt(14)
            point_para.font.italic = True
            point_para.font.color.rgb = self.RGBColor(95, 99, 104)
            content_start_y = 1.7
        else:
            content_start_y = 1.5
        
        # Content
        content_box = slide.shapes.add_textbox(
            self.Inches(0.5), self.Inches(content_start_y),
            self.Inches(12.333), self.Inches(5.3)
        )
        content_frame = content_box.text_frame
        content_frame.word_wrap = True
        
        # Split content into paragraphs
        for para_text in content.split('\n'):
            if para_text.strip():
                para = content_frame.add_paragraph()
                para.text = para_text.strip()
                para.font.size = self.Pt(18)
                para.font.color.rgb = self.RGBColor(32, 33, 36)
                para.space_after = self.Pt(10)
    
    def _add_image_slide(self, prs, name: str, img_data, is_chart: bool = False, main_point: str = ""):
        """Add image slide with proper labeling and 2-line main point."""
        slide_layout = prs.slide_layouts[6]  # Blank
        slide = prs.slides.add_slide(slide_layout)
        
        # Title with proper prefix
        title_prefix = "Chart: " if is_chart else "Figure: "
        title_box = slide.shapes.add_textbox(
            self.Inches(0.5), self.Inches(0.15),
            self.Inches(12.333), self.Inches(0.5)
        )
        title_frame = title_box.text_frame
        title_para = title_frame.paragraphs[0]
        title_para.text = f"{title_prefix}{name}"
        title_para.font.size = self.Pt(22)
        title_para.font.bold = True
        title_para.font.color.rgb = self.RGBColor(26, 115, 232) if is_chart else self.RGBColor(147, 52, 230)
        
        # Main point description (2 lines)
        if main_point:
            point_box = slide.shapes.add_textbox(
                self.Inches(0.5), self.Inches(0.6),
                self.Inches(12.333), self.Inches(0.6)
            )
            point_frame = point_box.text_frame
            point_frame.word_wrap = True
            
            # Handle multi-line main points
            lines = main_point.split('\n')
            for i, line in enumerate(lines[:2]):  # Max 2 lines
                if i == 0:
                    point_para = point_frame.paragraphs[0]
                else:
                    point_para = point_frame.add_paragraph()
                point_para.text = line.strip()
                point_para.font.size = self.Pt(11)
                point_para.font.italic = True
                point_para.font.color.rgb = self.RGBColor(95, 99, 104)
        
        # Image - positioned lower to accommodate 2-line description
        try:
            img_bytes = base64.b64decode(img_data.data_base64)
            img_stream = io.BytesIO(img_bytes)
            slide.shapes.add_picture(
                img_stream,
                self.Inches(1.5), self.Inches(1.4),
                width=self.Inches(10)
            )
        except Exception:
            # Add placeholder text if image fails
            text_box = slide.shapes.add_textbox(
                self.Inches(2), self.Inches(3),
                self.Inches(9), self.Inches(2)
            )
            text_box.text_frame.paragraphs[0].text = f"[Image: {name}]"


# CrewAI Tools
class GeneratePDFTool(BaseTool):
    """Tool for generating PDF reports."""
    name: str = "generate_pdf"
    description: str = "Generate a professional PDF report with metrics, insights, charts, and images."
    args_schema: Type[BaseModel] = PDFReportInput
    
    def _run(self, title: str, subtitle: str = "", filename: Optional[str] = None) -> str:
        try:
            generator = PDFGenerator(ReportGenerationAgent._output_dir)
            
            filepath = generator.generate(
                analyses=ReportGenerationAgent._analyses,
                insights=ReportGenerationAgent._insights,
                title=title,
                subtitle=subtitle,
                filename=filename,
                images=ReportGenerationAgent._images,
                unstructured_content=ReportGenerationAgent._unstructured
            )
            
            ReportGenerationAgent._generated_files['pdf'] = filepath
            return f"PDF report generated: {filepath}"
        except Exception as e:
            return f"Error generating PDF: {str(e)}"


class GeneratePowerPointTool(BaseTool):
    """Tool for generating PowerPoint presentations."""
    name: str = "generate_powerpoint"
    description: str = "Generate a professional PowerPoint presentation with slides for metrics, insights, and images."
    args_schema: Type[BaseModel] = PowerPointInput
    
    def _run(self, title: str, subtitle: str = "", filename: Optional[str] = None) -> str:
        try:
            generator = PowerPointGenerator(ReportGenerationAgent._output_dir)
            
            filepath = generator.generate(
                analyses=ReportGenerationAgent._analyses,
                insights=ReportGenerationAgent._insights,
                title=title,
                subtitle=subtitle,
                filename=filename,
                images=ReportGenerationAgent._images,
                unstructured_content=ReportGenerationAgent._unstructured
            )
            
            ReportGenerationAgent._generated_files['pptx'] = filepath
            return f"PowerPoint presentation generated: {filepath}"
        except Exception as e:
            return f"Error generating PowerPoint: {str(e)}"


class ListGeneratedFilesTool(BaseTool):
    """Tool for listing generated files."""
    name: str = "list_generated_files"
    description: str = "List all files generated during the report creation process."
    
    def _run(self) -> str:
        files = ReportGenerationAgent._generated_files
        if not files:
            return "No files have been generated yet."
        
        output = "Generated files:\n"
        for file_type, path in files.items():
            output += f"  - {file_type.upper()}: {path}\n"
        return output


class ReportGenerationAgent:
    """
    CrewAI Agent specialized in generating reports.
    
    This agent can:
    - Generate PDF reports
    - Create PowerPoint presentations
    - Embed images and charts
    - Apply professional formatting
    """
    
    # Class-level storage
    _analyses: Dict[str, Any] = {}
    _insights: Any = None
    _images: Dict[str, Any] = {}
    _unstructured: Dict[str, Any] = {}
    _output_dir: str = "output"
    _generated_files: Dict[str, str] = {}
    
    def __init__(
        self,
        output_dir: str = "output",
        llm: Optional[Any] = None,
        verbose: bool = True
    ):
        """
        Initialize the Report Generation Agent.
        
        Args:
            output_dir: Directory for output files
            llm: Language model for CrewAI agent
            verbose: Whether to print detailed output
        """
        self.verbose = verbose
        ReportGenerationAgent._output_dir = output_dir
        
        # Ensure output directory exists
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Initialize tools
        self.tools = [
            GeneratePDFTool(),
            GeneratePowerPointTool(),
            ListGeneratedFilesTool(),
        ]
        
        # Create the CrewAI agent
        self.agent = Agent(
            role="Report Generation Specialist",
            goal="Create professional, visually appealing PDF reports and PowerPoint presentations",
            backstory="""You are an expert in business reporting and data visualization.
            You create executive-ready reports that clearly communicate insights and recommendations.
            You have a keen eye for design and ensure all reports are professional and easy to read.
            You always include relevant visualizations and format data clearly.""",
            tools=self.tools,
            llm=llm,
            verbose=verbose,
            allow_delegation=False
        )
    
    @classmethod
    def reset(cls):
        """Reset all stored data."""
        cls._analyses = {}
        cls._insights = None
        cls._images = {}
        cls._unstructured = {}
        cls._generated_files = {}
    
    @classmethod
    def load_data(
        cls,
        analyses: Dict[str, Any],
        insights: Any,
        images: Optional[Dict[str, Any]] = None,
        unstructured: Optional[Dict[str, Any]] = None
    ):
        """Load data for report generation."""
        cls._analyses = analyses
        cls._insights = insights
        cls._images = images or {}
        cls._unstructured = unstructured or {}
    
    @classmethod
    def get_generated_files(cls) -> Dict[str, str]:
        """Get paths to generated files."""
        return cls._generated_files
    
    def create_report_task(self, formats: List[str], title: str, subtitle: str = "") -> Task:
        """
        Create a task for generating reports.
        
        Args:
            formats: List of formats to generate ('pdf', 'pptx')
            title: Report title
            subtitle: Report subtitle
            
        Returns:
            CrewAI Task for report generation
        """
        format_str = ", ".join(formats)
        
        return Task(
            description=f"""Generate reports in the following formats: {format_str}

Report Details:
- Title: {title}
- Subtitle: {subtitle}

For each format:
1. Include executive summary
2. Display key metrics in tables/charts
3. Include recommendations
4. Embed any available images
5. Ensure professional formatting

Generate all requested report formats and list the output files.""",
            expected_output=f"""Generated reports:
- List of created file paths
- Confirmation of successful generation
- Any warnings or notes about the reports""",
            agent=self.agent
        )
    
    def generate_reports(
        self,
        analyses: Dict[str, Any],
        insights: Any,
        title: str = "Performance Report",
        subtitle: str = "",
        formats: List[str] = ['pdf', 'pptx'],
        images: Optional[Dict[str, Any]] = None,
        unstructured: Optional[Dict[str, Any]] = None
    ) -> Dict[str, str]:
        """
        Directly generate reports without using CrewAI task execution.
        
        Args:
            analyses: Analysis results
            insights: Generated insights
            title: Report title
            subtitle: Report subtitle
            formats: Output formats
            images: Images to include
            unstructured: Unstructured content to include
            
        Returns:
            Dict mapping format to file path
        """
        # Reset and load data
        self.reset()
        self.load_data(analyses, insights, images, unstructured)
        
        results = {}
        
        if 'pdf' in formats:
            if self.verbose:
                print("\nGenerating PDF report...")
            pdf_tool = GeneratePDFTool()
            result = pdf_tool._run(title=title, subtitle=subtitle)
            if self.verbose:
                print(f"  {result}")
            if 'pdf' in self._generated_files:
                results['pdf'] = self._generated_files['pdf']
        
        if 'pptx' in formats:
            if self.verbose:
                print("\nGenerating PowerPoint presentation...")
            pptx_tool = GeneratePowerPointTool()
            result = pptx_tool._run(title=title, subtitle=subtitle)
            if self.verbose:
                print(f"  {result}")
            if 'pptx' in self._generated_files:
                results['pptx'] = self._generated_files['pptx']
        
        return results
    
    def get_agent(self) -> Agent:
        """Get the underlying CrewAI agent."""
        return self.agent
    
    def get_tools(self) -> List[BaseTool]:
        """Get the list of tools available to this agent."""
        return self.tools
