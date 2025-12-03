"""
Chart Generator - Creates matplotlib charts for reports.

This module handles:
- Line charts (trends over time)
- Bar charts (comparisons)
- Pie charts (distributions)
- Combined multi-chart dashboards
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import base64
import io
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass


@dataclass
class ChartData:
    """Container for chart image data."""
    name: str
    title: str
    chart_type: str
    image_base64: str
    description: str
    width: int = 800
    height: int = 500


class ChartGenerator:
    """Generates charts using matplotlib."""
    
    def __init__(self, output_dir: str = "output/charts"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Import matplotlib
        try:
            import matplotlib
            matplotlib.use('Agg')  # Non-interactive backend
            import matplotlib.pyplot as plt
            import matplotlib.dates as mdates
            self.plt = plt
            self.mdates = mdates
            self._available = True
        except ImportError:
            self._available = False
        
        # Color scheme
        self.colors = {
            'primary': '#1a73e8',
            'secondary': '#34a853',
            'accent': '#ea4335',
            'warning': '#fbbc04',
            'purple': '#9334e6',
            'cyan': '#00bcd4',
            'background': '#ffffff',
            'grid': '#e0e0e0'
        }
        
        # Style settings
        if self._available:
            self.plt.style.use('seaborn-v0_8-whitegrid')
    
    def _fig_to_base64(self, fig) -> str:
        """Convert matplotlib figure to base64 string."""
        buffer = io.BytesIO()
        fig.savefig(buffer, format='png', dpi=150, bbox_inches='tight', 
                   facecolor='white', edgecolor='none')
        buffer.seek(0)
        img_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        buffer.close()
        self.plt.close(fig)
        return img_base64
    
    def generate_line_chart(
        self,
        df: pd.DataFrame,
        x_col: str,
        y_cols: List[str],
        title: str,
        x_label: str = "",
        y_label: str = "",
        name: str = "line_chart"
    ) -> ChartData:
        """Generate a line chart for trend visualization."""
        if not self._available:
            return None
        
        fig, ax = self.plt.subplots(figsize=(10, 6))
        
        colors_list = [self.colors['primary'], self.colors['secondary'], 
                       self.colors['accent'], self.colors['warning'], self.colors['purple']]
        
        for i, y_col in enumerate(y_cols):
            color = colors_list[i % len(colors_list)]
            ax.plot(df[x_col], df[y_col], marker='o', markersize=4, 
                   linewidth=2, label=y_col.replace('_', ' ').title(), color=color)
        
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        ax.set_xlabel(x_label or x_col.replace('_', ' ').title(), fontsize=11)
        ax.set_ylabel(y_label, fontsize=11)
        ax.legend(loc='upper left', frameon=True)
        ax.grid(True, alpha=0.3)
        
        # Format x-axis for dates
        if pd.api.types.is_datetime64_any_dtype(df[x_col]):
            ax.xaxis.set_major_formatter(self.mdates.DateFormatter('%m/%d'))
            self.plt.xticks(rotation=45)
        
        fig.tight_layout()
        img_base64 = self._fig_to_base64(fig)
        
        return ChartData(
            name=name,
            title=title,
            chart_type='line',
            image_base64=img_base64,
            description=f"Line chart showing {', '.join(y_cols)} over {x_col}"
        )
    
    def generate_bar_chart(
        self,
        df: pd.DataFrame,
        x_col: str,
        y_col: str,
        title: str,
        x_label: str = "",
        y_label: str = "",
        name: str = "bar_chart",
        horizontal: bool = False,
        color: str = None
    ) -> ChartData:
        """Generate a bar chart for comparisons."""
        if not self._available:
            return None
        
        fig, ax = self.plt.subplots(figsize=(10, 6))
        
        bar_color = color or self.colors['primary']
        
        if horizontal:
            bars = ax.barh(df[x_col], df[y_col], color=bar_color, edgecolor='white')
        else:
            bars = ax.bar(df[x_col], df[y_col], color=bar_color, edgecolor='white')
        
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        ax.set_xlabel(x_label or (y_col if horizontal else x_col).replace('_', ' ').title(), fontsize=11)
        ax.set_ylabel(y_label or (x_col if horizontal else y_col).replace('_', ' ').title(), fontsize=11)
        
        # Add value labels on bars
        for bar in bars:
            if horizontal:
                width = bar.get_width()
                ax.text(width, bar.get_y() + bar.get_height()/2, f'{width:,.0f}',
                       ha='left', va='center', fontsize=9, fontweight='bold')
            else:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, height, f'{height:,.0f}',
                       ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        if not horizontal:
            self.plt.xticks(rotation=45, ha='right')
        
        fig.tight_layout()
        img_base64 = self._fig_to_base64(fig)
        
        return ChartData(
            name=name,
            title=title,
            chart_type='bar',
            image_base64=img_base64,
            description=f"Bar chart comparing {y_col} by {x_col}"
        )
    
    def generate_pie_chart(
        self,
        df: pd.DataFrame,
        labels_col: str,
        values_col: str,
        title: str,
        name: str = "pie_chart"
    ) -> ChartData:
        """Generate a pie chart for distribution visualization."""
        if not self._available:
            return None
        
        fig, ax = self.plt.subplots(figsize=(10, 8))
        
        colors_list = [self.colors['primary'], self.colors['secondary'], 
                       self.colors['accent'], self.colors['warning'], 
                       self.colors['purple'], self.colors['cyan']]
        
        wedges, texts, autotexts = ax.pie(
            df[values_col], 
            labels=df[labels_col],
            autopct='%1.1f%%',
            colors=colors_list[:len(df)],
            explode=[0.02] * len(df),
            shadow=False,
            startangle=90
        )
        
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        
        # Style the text
        for autotext in autotexts:
            autotext.set_fontsize(10)
            autotext.set_fontweight('bold')
        
        fig.tight_layout()
        img_base64 = self._fig_to_base64(fig)
        
        return ChartData(
            name=name,
            title=title,
            chart_type='pie',
            image_base64=img_base64,
            description=f"Pie chart showing distribution of {values_col} by {labels_col}"
        )
    
    def generate_dual_axis_chart(
        self,
        df: pd.DataFrame,
        x_col: str,
        y1_col: str,
        y2_col: str,
        title: str,
        y1_label: str = "",
        y2_label: str = "",
        name: str = "dual_axis_chart"
    ) -> ChartData:
        """Generate a dual-axis chart for comparing different scales."""
        if not self._available:
            return None
        
        fig, ax1 = self.plt.subplots(figsize=(12, 6))
        
        # Primary axis
        color1 = self.colors['primary']
        ax1.set_xlabel(x_col.replace('_', ' ').title(), fontsize=11)
        ax1.set_ylabel(y1_label or y1_col.replace('_', ' ').title(), color=color1, fontsize=11)
        line1 = ax1.plot(df[x_col], df[y1_col], color=color1, linewidth=2, 
                        marker='o', markersize=4, label=y1_col.replace('_', ' ').title())
        ax1.tick_params(axis='y', labelcolor=color1)
        ax1.fill_between(df[x_col], df[y1_col], alpha=0.1, color=color1)
        
        # Secondary axis
        ax2 = ax1.twinx()
        color2 = self.colors['accent']
        ax2.set_ylabel(y2_label or y2_col.replace('_', ' ').title(), color=color2, fontsize=11)
        line2 = ax2.plot(df[x_col], df[y2_col], color=color2, linewidth=2,
                        marker='s', markersize=4, label=y2_col.replace('_', ' ').title())
        ax2.tick_params(axis='y', labelcolor=color2)
        
        # Title and legend
        ax1.set_title(title, fontsize=14, fontweight='bold', pad=20)
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax1.legend(lines, labels, loc='upper left')
        
        # Format x-axis for dates
        if pd.api.types.is_datetime64_any_dtype(df[x_col]):
            ax1.xaxis.set_major_formatter(self.mdates.DateFormatter('%m/%d'))
            self.plt.xticks(rotation=45)
        
        fig.tight_layout()
        img_base64 = self._fig_to_base64(fig)
        
        return ChartData(
            name=name,
            title=title,
            chart_type='dual_axis',
            image_base64=img_base64,
            description=f"Dual-axis chart comparing {y1_col} and {y2_col} over {x_col}"
        )
    
    def generate_kpi_dashboard(
        self,
        kpis: Dict[str, Dict[str, Any]],
        title: str = "KPI Dashboard",
        name: str = "kpi_dashboard"
    ) -> ChartData:
        """Generate a KPI dashboard with metric cards."""
        if not self._available:
            return None
        
        n_kpis = len(kpis)
        cols = min(3, n_kpis)
        rows = (n_kpis + cols - 1) // cols
        
        fig, axes = self.plt.subplots(rows, cols, figsize=(4*cols, 3*rows))
        if rows == 1 and cols == 1:
            axes = [[axes]]
        elif rows == 1:
            axes = [axes]
        elif cols == 1:
            axes = [[ax] for ax in axes]
        
        fig.suptitle(title, fontsize=16, fontweight='bold', y=1.02)
        
        kpi_list = list(kpis.items())
        for idx, (kpi_name, kpi_data) in enumerate(kpi_list):
            row = idx // cols
            col = idx % cols
            ax = axes[row][col]
            
            # Remove axis
            ax.axis('off')
            
            # KPI card background
            ax.add_patch(self.plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes,
                                            facecolor='#f8f9fa', edgecolor='#e0e0e0',
                                            linewidth=2))
            
            # Value
            value = kpi_data.get('value', 0)
            if isinstance(value, float):
                if value >= 1000000:
                    value_str = f"{value/1000000:.1f}M"
                elif value >= 1000:
                    value_str = f"{value/1000:.1f}K"
                elif value < 1:
                    value_str = f"{value*100:.2f}%"
                else:
                    value_str = f"{value:.2f}"
            else:
                value_str = str(value)
            
            # Color based on trend
            trend = kpi_data.get('trend', 'neutral')
            if trend == 'up':
                color = self.colors['secondary']
                arrow = ' ↑'
            elif trend == 'down':
                color = self.colors['accent']
                arrow = ' ↓'
            else:
                color = self.colors['primary']
                arrow = ''
            
            ax.text(0.5, 0.65, value_str + arrow, transform=ax.transAxes,
                   fontsize=24, fontweight='bold', ha='center', va='center', color=color)
            ax.text(0.5, 0.25, kpi_name, transform=ax.transAxes,
                   fontsize=11, ha='center', va='center', color='#5f6368')
        
        # Hide empty subplots
        for idx in range(len(kpi_list), rows * cols):
            row = idx // cols
            col = idx % cols
            axes[row][col].axis('off')
        
        self.plt.tight_layout()
        img_base64 = self._fig_to_base64(fig)
        
        return ChartData(
            name=name,
            title=title,
            chart_type='dashboard',
            image_base64=img_base64,
            description=f"KPI dashboard showing {n_kpis} key metrics"
        )
    
    def generate_weekly_summary_chart(
        self,
        df: pd.DataFrame,
        date_col: str,
        metrics: List[str],
        title: str = "Weekly Performance Summary",
        name: str = "weekly_summary"
    ) -> Tuple[ChartData, pd.DataFrame]:
        """Generate weekly summary chart and table."""
        if not self._available:
            return None, None
        
        # Ensure date column is datetime
        df = df.copy()
        df[date_col] = pd.to_datetime(df[date_col])
        
        # Add week number
        df['week'] = df[date_col].dt.isocalendar().week
        df['week_label'] = 'Week ' + df['week'].astype(str)
        
        # Aggregate by week
        agg_dict = {col: 'sum' for col in metrics if col in df.columns}
        weekly_df = df.groupby('week_label').agg(agg_dict).reset_index()
        
        # Generate stacked bar chart
        fig, ax = self.plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(weekly_df))
        width = 0.25
        
        colors_list = [self.colors['primary'], self.colors['secondary'], 
                       self.colors['accent'], self.colors['warning']]
        
        for i, metric in enumerate(metrics):
            if metric in weekly_df.columns:
                offset = (i - len(metrics)/2 + 0.5) * width
                bars = ax.bar(x + offset, weekly_df[metric], width, 
                            label=metric.replace('_', ' ').title(),
                            color=colors_list[i % len(colors_list)])
        
        ax.set_xlabel('Week', fontsize=11)
        ax.set_ylabel('Value', fontsize=11)
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(weekly_df['week_label'])
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        fig.tight_layout()
        img_base64 = self._fig_to_base64(fig)
        
        chart_data = ChartData(
            name=name,
            title=title,
            chart_type='weekly_summary',
            image_base64=img_base64,
            description=f"Weekly summary showing {', '.join(metrics)}"
        )
        
        return chart_data, weekly_df
    
    def generate_correlation_heatmap(
        self,
        df: pd.DataFrame,
        columns: List[str],
        title: str = "Correlation Matrix",
        name: str = "correlation_heatmap"
    ) -> ChartData:
        """Generate a correlation heatmap."""
        if not self._available:
            return None
        
        # Calculate correlation matrix
        corr_df = df[columns].corr()
        
        fig, ax = self.plt.subplots(figsize=(10, 8))
        
        # Create heatmap
        im = ax.imshow(corr_df, cmap='RdYlBu_r', aspect='auto', vmin=-1, vmax=1)
        
        # Add colorbar
        cbar = self.plt.colorbar(im, ax=ax)
        cbar.set_label('Correlation', fontsize=11)
        
        # Set ticks
        ax.set_xticks(np.arange(len(columns)))
        ax.set_yticks(np.arange(len(columns)))
        ax.set_xticklabels([c.replace('_', ' ').title() for c in columns], rotation=45, ha='right')
        ax.set_yticklabels([c.replace('_', ' ').title() for c in columns])
        
        # Add correlation values
        for i in range(len(columns)):
            for j in range(len(columns)):
                text = ax.text(j, i, f'{corr_df.iloc[i, j]:.2f}',
                              ha='center', va='center', fontsize=9,
                              color='white' if abs(corr_df.iloc[i, j]) > 0.5 else 'black')
        
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        
        fig.tight_layout()
        img_base64 = self._fig_to_base64(fig)
        
        return ChartData(
            name=name,
            title=title,
            chart_type='heatmap',
            image_base64=img_base64,
            description=f"Correlation heatmap for {', '.join(columns)}"
        )
    
    def generate_all_charts(
        self,
        df: pd.DataFrame,
        date_col: str = 'date',
        metrics: List[str] = None
    ) -> Dict[str, ChartData]:
        """Generate all relevant charts for a dataset."""
        charts = {}
        
        if metrics is None:
            # Auto-detect numeric columns
            metrics = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Ensure date column is datetime
        if date_col in df.columns:
            df = df.copy()
            df[date_col] = pd.to_datetime(df[date_col])
        
        # 1. Impressions/Clicks trend line chart
        trend_cols = [c for c in ['impressions', 'clicks'] if c in df.columns]
        if trend_cols and date_col in df.columns:
            daily_df = df.groupby(date_col)[trend_cols].sum().reset_index()
            chart = self.generate_line_chart(
                daily_df, date_col, trend_cols,
                title="Daily Impressions and Clicks Trend",
                y_label="Count",
                name="impressions_clicks_trend"
            )
            if chart:
                charts['impressions_clicks_trend'] = chart
        
        # 2. Revenue trend
        if 'revenue' in df.columns and date_col in df.columns:
            daily_revenue = df.groupby(date_col)['revenue'].sum().reset_index()
            chart = self.generate_line_chart(
                daily_revenue, date_col, ['revenue'],
                title="Daily Revenue Trend",
                y_label="Revenue ($)",
                name="revenue_trend"
            )
            if chart:
                charts['revenue_trend'] = chart
        
        # 3. Campaign performance bar chart
        if 'campaign_name' in df.columns and 'revenue' in df.columns:
            campaign_perf = df.groupby('campaign_name')['revenue'].sum().reset_index()
            campaign_perf = campaign_perf.sort_values('revenue', ascending=True)
            chart = self.generate_bar_chart(
                campaign_perf, 'campaign_name', 'revenue',
                title="Revenue by Campaign",
                y_label="Total Revenue ($)",
                name="campaign_revenue",
                horizontal=True
            )
            if chart:
                charts['campaign_revenue'] = chart
        
        # 4. Spend vs Revenue dual axis
        if 'spend' in df.columns and 'revenue' in df.columns and date_col in df.columns:
            daily_fin = df.groupby(date_col)[['spend', 'revenue']].sum().reset_index()
            chart = self.generate_dual_axis_chart(
                daily_fin, date_col, 'spend', 'revenue',
                title="Daily Spend vs Revenue",
                y1_label="Spend ($)",
                y2_label="Revenue ($)",
                name="spend_vs_revenue"
            )
            if chart:
                charts['spend_vs_revenue'] = chart
        
        # 5. Weekly summary
        summary_metrics = [c for c in ['impressions', 'clicks', 'conversions', 'revenue'] if c in df.columns]
        if summary_metrics and date_col in df.columns:
            chart, weekly_df = self.generate_weekly_summary_chart(
                df, date_col, summary_metrics,
                title="Weekly Performance Summary",
                name="weekly_summary"
            )
            if chart:
                charts['weekly_summary'] = chart
        
        # 6. Revenue distribution pie chart (by campaign)
        if 'campaign_name' in df.columns and 'revenue' in df.columns:
            pie_df = df.groupby('campaign_name')['revenue'].sum().reset_index()
            chart = self.generate_pie_chart(
                pie_df, 'campaign_name', 'revenue',
                title="Revenue Distribution by Campaign",
                name="revenue_distribution"
            )
            if chart:
                charts['revenue_distribution'] = chart
        
        # 7. Correlation heatmap
        numeric_cols = [c for c in ['impressions', 'clicks', 'conversions', 'spend', 'revenue'] 
                       if c in df.columns]
        if len(numeric_cols) >= 3:
            chart = self.generate_correlation_heatmap(
                df, numeric_cols,
                title="Metric Correlations",
                name="correlation_heatmap"
            )
            if chart:
                charts['correlation_heatmap'] = chart
        
        return charts
