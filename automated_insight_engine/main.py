"""
Automated Insight Engine - Main Entry Point (CrewAI Agent Architecture)

This is the main entry point for the Automated Insight Engine.
It uses CrewAI agents for a more modular and effective pipeline.

Usage:
    python main.py --demo                    # Run with demo data
    python main.py --files data/*.csv        # Process specific files
    python main.py --config config.yaml      # Use configuration file
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Dict, Any
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.agents import (
    InsightEngineCrew,
    DataIngestionAgent,
    DataAnalysisAgent,
    InsightGenerationAgent,
    ReportGenerationAgent
)
from src.agents.crew_orchestrator import PipelineConfig, PipelineResult


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML or JSON file."""
    path = Path(config_path)
    
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    if path.suffix in ['.yaml', '.yml']:
        try:
            import yaml
            with open(path, 'r') as f:
                return yaml.safe_load(f)
        except ImportError:
            raise ImportError("PyYAML not installed. Run: pip install pyyaml")
    elif path.suffix == '.json':
        with open(path, 'r') as f:
            return json.load(f)
    else:
        raise ValueError(f"Unsupported config format: {path.suffix}")


def find_data_files(data_dir: str = "data") -> List[str]:
    """Find all data files in the data directory."""
    data_path = Path(data_dir)
    
    if not data_path.exists():
        return []
    
    extensions = ['.csv', '.json', '.xlsx', '.xls', '.png', '.jpg', '.jpeg', '.gif', '.log', '.txt', '.md']
    files = []
    
    for ext in extensions:
        files.extend([str(f) for f in data_path.glob(f'*{ext}')])
    
    return sorted(files)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Automated Insight Engine - Transform data into insights using CrewAI agents',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --demo                    Run with sample AdTech data
  python main.py --files data/sales.csv    Process specific files
  python main.py --config config.yaml      Use configuration file
  python main.py --use-mock-ai             Use mock AI (no API key needed)
        """
    )
    
    parser.add_argument(
        '--demo',
        action='store_true',
        help='Run with demo data (generates sample AdTech data)'
    )
    
    parser.add_argument(
        '--files', '-f',
        nargs='+',
        help='Files to process (supports CSV, JSON, Excel, images, logs, text)'
    )
    
    parser.add_argument(
        '--config', '-c',
        help='Path to configuration file (YAML or JSON)'
    )
    
    parser.add_argument(
        '--output-dir', '-o',
        default='output',
        help='Output directory for generated reports (default: output)'
    )
    
    parser.add_argument(
        '--title', '-t',
        default='Performance Report',
        help='Report title'
    )
    
    parser.add_argument(
        '--subtitle', '-s',
        default='',
        help='Report subtitle'
    )
    
    parser.add_argument(
        '--format',
        nargs='+',
        choices=['pdf', 'pptx'],
        default=['pdf', 'pptx'],
        help='Output formats (default: pdf pptx)'
    )
    
    parser.add_argument(
        '--ai-provider',
        choices=['openai', 'gemini', 'mock'],
        default='mock',
        help='AI provider for insights (default: mock)'
    )
    
    parser.add_argument(
        '--use-mock-ai',
        action='store_true',
        help='Use mock AI provider (no API key needed)'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        default=True,
        help='Enable verbose output'
    )
    
    parser.add_argument(
        '--quiet', '-q',
        action='store_true',
        help='Suppress output'
    )
    
    args = parser.parse_args()
    
    # Handle quiet mode
    verbose = not args.quiet
    
    # Build configuration
    config = PipelineConfig(
        output_dir=args.output_dir,
        report_title=args.title,
        report_subtitle=args.subtitle,
        output_formats=args.format,
        ai_provider='mock' if args.use_mock_ai else args.ai_provider,
        verbose=verbose
    )
    
    # Load config file if provided
    if args.config:
        try:
            file_config = load_config(args.config)
            
            # Merge with command line args (command line takes precedence)
            if 'output_dir' in file_config and args.output_dir == 'output':
                config.output_dir = file_config['output_dir']
            if 'report_title' in file_config and args.title == 'Performance Report':
                config.report_title = file_config.get('report_title', config.report_title)
            if 'report_subtitle' in file_config:
                config.report_subtitle = file_config.get('report_subtitle', config.report_subtitle)
            if 'output_formats' in file_config:
                config.output_formats = file_config.get('output_formats', config.output_formats)
            if 'ai' in file_config:
                ai_config = file_config['ai']
                if not args.use_mock_ai:
                    config.ai_provider = ai_config.get('provider', config.ai_provider)
                    if ai_config.get('use_mock', False):
                        config.ai_provider = 'mock'
            
            if verbose:
                print(f"Loaded configuration from: {args.config}")
        except Exception as e:
            print(f"Error loading config: {e}")
            return 1
    
    # Create the crew
    crew = InsightEngineCrew(config)
    
    # Determine files to process
    if args.demo:
        # Run demo mode
        result = crew.run_demo()
    elif args.files:
        # Process specified files
        result = crew.run(args.files)
    else:
        # Auto-discover files in data directory
        files = find_data_files()
        
        if not files:
            print("\nNo data files found.")
            print("Options:")
            print("  1. Run with --demo to use sample data")
            print("  2. Specify files with --files <file1> <file2> ...")
            print("  3. Place files in the 'data/' directory")
            return 1
        
        if verbose:
            print(f"\nAuto-discovered {len(files)} files in data/")
        
        result = crew.run(files)
    
    # Print results summary
    if verbose and result:
        print("\n" + "="*60)
        print("RESULTS SUMMARY")
        print("="*60)
        
        summary = result.get_summary()
        
        print(f"\nData Sources:")
        data_summary = summary['data_sources']
        print(f"  - Dataframes: {data_summary['total_dataframes']}")
        print(f"  - Images: {data_summary['total_images']}")
        print(f"  - Logs: {data_summary['total_logs']}")
        print(f"  - Text files: {data_summary['total_unstructured']}")
        
        print(f"\nAnalyses: {summary['analyses_count']}")
        print(f"Insights generated: {'Yes' if summary['has_insights'] else 'No'}")
        
        print(f"\nGenerated Files:")
        for fmt, path in summary['generated_files'].items():
            print(f"  - {fmt.upper()}: {path}")
        
        if summary['errors_count'] > 0:
            print(f"\nWarnings/Errors: {summary['errors_count']}")
            for error in result.errors:
                print(f"  - {error}")
    
    return 0


class AutomatedInsightEngine:
    """
    Legacy wrapper class for backward compatibility.
    
    This class wraps the new CrewAI-based InsightEngineCrew
    to maintain compatibility with existing code.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize the engine with optional config."""
        self.config = config or {}
        self.files: List[str] = []
        self.data_sources: Dict[str, Dict[str, Any]] = {}
        
        # Create crew with config
        pipeline_config = PipelineConfig(
            output_dir=self.config.get('output_dir', 'output'),
            report_title=self.config.get('report_title', 'Performance Report'),
            report_subtitle=self.config.get('report_subtitle', ''),
            ai_provider='mock' if self.config.get('ai', {}).get('use_mock', True) else 'openai',
            verbose=self.config.get('verbose', True)
        )
        self.crew = InsightEngineCrew(pipeline_config)
    
    def add_data_source(
        self,
        name: str,
        source_type: str,
        path: Optional[str] = None,
        **kwargs
    ):
        """Add a data source to be processed."""
        self.data_sources[name] = {
            'type': source_type,
            'path': path,
            **kwargs
        }
        if path:
            self.files.append(path)
    
    def run_pipeline(
        self,
        output_formats: List[str] = ['pdf', 'pptx'],
        report_title: str = 'Performance Report',
        report_subtitle: str = ''
    ) -> Dict[str, str]:
        """Run the complete pipeline."""
        # Update config
        self.crew.config.output_formats = output_formats
        self.crew.config.report_title = report_title
        self.crew.config.report_subtitle = report_subtitle
        
        # Run pipeline
        if self.files:
            result = self.crew.run(self.files)
        else:
            result = self.crew.run_demo()
        
        return result.generated_files


if __name__ == '__main__':
    sys.exit(main())
