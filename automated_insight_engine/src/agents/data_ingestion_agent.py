"""
Data Ingestion Agent - Specialized agent for loading and parsing multi-format data.

This agent handles ingestion of:
- Structured data: CSV, JSON, Excel, SQL
- Images: PNG, JPG, GIF, BMP, WebP
- Logs: Server logs, application logs
- Unstructured: Text, Markdown, HTML, Raw files
"""

from crewai import Agent, Task
from crewai.tools import BaseTool
from typing import Dict, List, Any, Optional, Type
from pydantic import BaseModel, Field
import pandas as pd
import json
import base64
from pathlib import Path
from dataclasses import dataclass, field
import io


# Data classes for different content types
@dataclass
class ImageData:
    """Container for image data."""
    name: str
    path: str
    format: str
    data_base64: str
    width: Optional[int] = None
    height: Optional[int] = None


@dataclass
class LogEntry:
    """Container for parsed log entry."""
    timestamp: Optional[str]
    level: Optional[str]
    message: str
    raw: str


@dataclass
class UnstructuredContent:
    """Container for unstructured text content."""
    name: str
    content_type: str
    content: str
    source_path: str


@dataclass
class IngestionResult:
    """Result of data ingestion process."""
    dataframes: Dict[str, pd.DataFrame] = field(default_factory=dict)
    images: Dict[str, ImageData] = field(default_factory=dict)
    logs: Dict[str, pd.DataFrame] = field(default_factory=dict)
    unstructured: Dict[str, UnstructuredContent] = field(default_factory=dict)
    raw_files: Dict[str, bytes] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary of ingested data."""
        return {
            'total_dataframes': len(self.dataframes),
            'total_images': len(self.images),
            'total_logs': len(self.logs),
            'total_unstructured': len(self.unstructured),
            'total_raw': len(self.raw_files),
            'total_errors': len(self.errors),
            'dataframe_names': list(self.dataframes.keys()),
            'image_names': list(self.images.keys()),
            'log_names': list(self.logs.keys()),
            'unstructured_names': list(self.unstructured.keys())
        }


# Tool Input Schemas
class CSVIngestionInput(BaseModel):
    """Input for CSV ingestion tool."""
    file_path: str = Field(description="Path to the CSV file")
    name: str = Field(description="Name identifier for the dataset")


class JSONIngestionInput(BaseModel):
    """Input for JSON ingestion tool."""
    file_path: str = Field(description="Path to the JSON file")
    name: str = Field(description="Name identifier for the dataset")


class ImageIngestionInput(BaseModel):
    """Input for image ingestion tool."""
    file_path: str = Field(description="Path to the image file")
    name: str = Field(description="Name identifier for the image")


class LogIngestionInput(BaseModel):
    """Input for log file ingestion tool."""
    file_path: str = Field(description="Path to the log file")
    name: str = Field(description="Name identifier for the log data")


class TextIngestionInput(BaseModel):
    """Input for text file ingestion tool."""
    file_path: str = Field(description="Path to the text file")
    name: str = Field(description="Name identifier for the content")


class AutoDetectInput(BaseModel):
    """Input for auto-detection tool."""
    file_path: str = Field(description="Path to the file to auto-detect and ingest")
    name: Optional[str] = Field(default=None, description="Optional name identifier")


class BytesIngestionInput(BaseModel):
    """Input for bytes ingestion tool."""
    data_base64: str = Field(description="Base64 encoded file data")
    filename: str = Field(description="Original filename with extension")
    name: str = Field(description="Name identifier for the data")


# CrewAI Tools
class CSVIngestionTool(BaseTool):
    """Tool for ingesting CSV files."""
    name: str = "csv_ingestion"
    description: str = "Load a CSV file into a pandas DataFrame. Returns the data shape and columns."
    args_schema: Type[BaseModel] = CSVIngestionInput
    
    def _run(self, file_path: str, name: str) -> str:
        try:
            df = pd.read_csv(file_path)
            # Store in global result
            DataIngestionAgent._current_result.dataframes[name] = df
            return f"Successfully loaded CSV '{name}': {df.shape[0]} rows, {df.shape[1]} columns. Columns: {list(df.columns)}"
        except Exception as e:
            error_msg = f"Error loading CSV '{name}': {str(e)}"
            DataIngestionAgent._current_result.errors.append(error_msg)
            return error_msg


class JSONIngestionTool(BaseTool):
    """Tool for ingesting JSON files."""
    name: str = "json_ingestion"
    description: str = "Load a JSON file into a pandas DataFrame. Handles both array and object formats."
    args_schema: Type[BaseModel] = JSONIngestionInput
    
    def _run(self, file_path: str, name: str) -> str:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if isinstance(data, list):
                df = pd.DataFrame(data)
            elif isinstance(data, dict):
                if any(isinstance(v, list) for v in data.values()):
                    df = pd.DataFrame(data)
                else:
                    df = pd.DataFrame([data])
            else:
                df = pd.DataFrame({'value': [data]})
            
            DataIngestionAgent._current_result.dataframes[name] = df
            return f"Successfully loaded JSON '{name}': {df.shape[0]} rows, {df.shape[1]} columns."
        except Exception as e:
            error_msg = f"Error loading JSON '{name}': {str(e)}"
            DataIngestionAgent._current_result.errors.append(error_msg)
            return error_msg


class ExcelIngestionTool(BaseTool):
    """Tool for ingesting Excel files."""
    name: str = "excel_ingestion"
    description: str = "Load an Excel file into a pandas DataFrame."
    args_schema: Type[BaseModel] = CSVIngestionInput  # Same schema
    
    def _run(self, file_path: str, name: str) -> str:
        try:
            df = pd.read_excel(file_path)
            DataIngestionAgent._current_result.dataframes[name] = df
            return f"Successfully loaded Excel '{name}': {df.shape[0]} rows, {df.shape[1]} columns."
        except Exception as e:
            error_msg = f"Error loading Excel '{name}': {str(e)}"
            DataIngestionAgent._current_result.errors.append(error_msg)
            return error_msg


class ImageIngestionTool(BaseTool):
    """Tool for ingesting image files."""
    name: str = "image_ingestion"
    description: str = "Load an image file and encode it as base64 for report embedding."
    args_schema: Type[BaseModel] = ImageIngestionInput
    
    def _run(self, file_path: str, name: str) -> str:
        try:
            path = Path(file_path)
            with open(path, 'rb') as f:
                data = f.read()
            
            data_base64 = base64.b64encode(data).decode('utf-8')
            
            # Try to get dimensions
            width, height = None, None
            try:
                from PIL import Image
                img = Image.open(io.BytesIO(data))
                width, height = img.size
            except ImportError:
                pass
            
            image_data = ImageData(
                name=name,
                path=str(path),
                format=path.suffix.lower().lstrip('.'),
                data_base64=data_base64,
                width=width,
                height=height
            )
            
            DataIngestionAgent._current_result.images[name] = image_data
            dim_str = f" ({width}x{height})" if width else ""
            return f"Successfully loaded image '{name}'{dim_str}: {len(data)} bytes, format: {image_data.format}"
        except Exception as e:
            error_msg = f"Error loading image '{name}': {str(e)}"
            DataIngestionAgent._current_result.errors.append(error_msg)
            return error_msg


class LogIngestionTool(BaseTool):
    """Tool for ingesting and parsing log files."""
    name: str = "log_ingestion"
    description: str = "Load and parse a log file. Attempts to extract timestamp, level, and message."
    args_schema: Type[BaseModel] = LogIngestionInput
    
    def _run(self, file_path: str, name: str) -> str:
        try:
            import re
            
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                lines = f.readlines()
            
            # Common log patterns
            patterns = [
                r'^(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}[.,]?\d*)\s*[-:]?\s*(\w+)\s*[-:]?\s*(.*)$',
                r'^\[(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2})\]\s*\[(\w+)\]\s*(.*)$',
                r'^(\w{3}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})\s+\S+\s+(\w+):\s*(.*)$',
            ]
            
            entries = []
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                
                parsed = False
                for pattern in patterns:
                    match = re.match(pattern, line)
                    if match:
                        entries.append({
                            'timestamp': match.group(1),
                            'level': match.group(2).upper(),
                            'message': match.group(3),
                            'raw': line
                        })
                        parsed = True
                        break
                
                if not parsed:
                    entries.append({
                        'timestamp': None,
                        'level': None,
                        'message': line,
                        'raw': line
                    })
            
            df = pd.DataFrame(entries)
            DataIngestionAgent._current_result.logs[name] = df
            
            level_counts = df['level'].value_counts().to_dict() if 'level' in df.columns else {}
            return f"Successfully parsed log '{name}': {len(entries)} entries. Levels: {level_counts}"
        except Exception as e:
            error_msg = f"Error loading log '{name}': {str(e)}"
            DataIngestionAgent._current_result.errors.append(error_msg)
            return error_msg


class TextIngestionTool(BaseTool):
    """Tool for ingesting text files."""
    name: str = "text_ingestion"
    description: str = "Load a text file (txt, md, html) as unstructured content."
    args_schema: Type[BaseModel] = TextIngestionInput
    
    def _run(self, file_path: str, name: str) -> str:
        try:
            path = Path(file_path)
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            
            ext = path.suffix.lower()
            content_type_map = {
                '.txt': 'text/plain',
                '.md': 'text/markdown',
                '.html': 'text/html',
                '.htm': 'text/html',
            }
            content_type = content_type_map.get(ext, 'text/plain')
            
            unstructured = UnstructuredContent(
                name=name,
                content_type=content_type,
                content=content,
                source_path=str(path)
            )
            
            DataIngestionAgent._current_result.unstructured[name] = unstructured
            return f"Successfully loaded text '{name}': {len(content)} characters, type: {content_type}"
        except Exception as e:
            error_msg = f"Error loading text '{name}': {str(e)}"
            DataIngestionAgent._current_result.errors.append(error_msg)
            return error_msg


class AutoDetectIngestionTool(BaseTool):
    """Tool for auto-detecting file type and ingesting appropriately."""
    name: str = "auto_detect_ingestion"
    description: str = "Automatically detect file type based on extension and ingest using the appropriate method."
    args_schema: Type[BaseModel] = AutoDetectInput
    
    def _run(self, file_path: str, name: Optional[str] = None) -> str:
        path = Path(file_path)
        if name is None:
            name = path.stem
        
        ext = path.suffix.lower()
        
        extension_map = {
            '.csv': ('csv', CSVIngestionTool()),
            '.json': ('json', JSONIngestionTool()),
            '.xlsx': ('excel', ExcelIngestionTool()),
            '.xls': ('excel', ExcelIngestionTool()),
            '.png': ('image', ImageIngestionTool()),
            '.jpg': ('image', ImageIngestionTool()),
            '.jpeg': ('image', ImageIngestionTool()),
            '.gif': ('image', ImageIngestionTool()),
            '.bmp': ('image', ImageIngestionTool()),
            '.webp': ('image', ImageIngestionTool()),
            '.log': ('log', LogIngestionTool()),
            '.txt': ('text', TextIngestionTool()),
            '.md': ('text', TextIngestionTool()),
            '.html': ('text', TextIngestionTool()),
            '.htm': ('text', TextIngestionTool()),
        }
        
        if ext in extension_map:
            file_type, tool = extension_map[ext]
            return tool._run(file_path=file_path, name=name)
        else:
            # Load as raw binary
            try:
                with open(path, 'rb') as f:
                    data = f.read()
                DataIngestionAgent._current_result.raw_files[name] = data
                return f"Loaded unknown file type '{name}' as raw binary: {len(data)} bytes"
            except Exception as e:
                error_msg = f"Error loading file '{name}': {str(e)}"
                DataIngestionAgent._current_result.errors.append(error_msg)
                return error_msg


class BytesIngestionTool(BaseTool):
    """Tool for ingesting data from bytes (for web uploads)."""
    name: str = "bytes_ingestion"
    description: str = "Ingest file data from base64-encoded bytes. Used for web uploads."
    args_schema: Type[BaseModel] = BytesIngestionInput
    
    def _run(self, data_base64: str, filename: str, name: str) -> str:
        try:
            data = base64.b64decode(data_base64)
            ext = Path(filename).suffix.lower()
            
            # Create temporary handling based on type
            if ext == '.csv':
                df = pd.read_csv(io.BytesIO(data))
                DataIngestionAgent._current_result.dataframes[name] = df
                return f"Successfully loaded CSV from bytes '{name}': {df.shape[0]} rows"
            elif ext == '.json':
                json_data = json.loads(data.decode('utf-8'))
                df = pd.DataFrame(json_data if isinstance(json_data, list) else [json_data])
                DataIngestionAgent._current_result.dataframes[name] = df
                return f"Successfully loaded JSON from bytes '{name}': {df.shape[0]} rows"
            elif ext in ['.xlsx', '.xls']:
                df = pd.read_excel(io.BytesIO(data))
                DataIngestionAgent._current_result.dataframes[name] = df
                return f"Successfully loaded Excel from bytes '{name}': {df.shape[0]} rows"
            elif ext in ['.png', '.jpg', '.jpeg', '.gif', '.bmp', '.webp']:
                image_data = ImageData(
                    name=name,
                    path=filename,
                    format=ext.lstrip('.'),
                    data_base64=data_base64
                )
                DataIngestionAgent._current_result.images[name] = image_data
                return f"Successfully loaded image from bytes '{name}'"
            elif ext == '.log':
                # Parse log file into DataFrame
                content = data.decode('utf-8', errors='ignore')
                lines = content.strip().split('\n')
                log_entries = []
                for line in lines:
                    log_entries.append({'raw': line, 'message': line})
                df = pd.DataFrame(log_entries)
                DataIngestionAgent._current_result.dataframes[name] = df
                DataIngestionAgent._current_result.logs[name] = df
                return f"Successfully loaded log from bytes '{name}': {len(lines)} lines"
            elif ext in ['.txt', '.md', '.html', '.htm']:
                content = data.decode('utf-8', errors='ignore')
                unstructured = UnstructuredContent(
                    name=name,
                    content_type='text/plain',
                    content=content,
                    source_path=filename
                )
                DataIngestionAgent._current_result.unstructured[name] = unstructured
                return f"Successfully loaded text from bytes '{name}': {len(content)} chars"
            else:
                DataIngestionAgent._current_result.raw_files[name] = data
                return f"Loaded unknown type from bytes '{name}': {len(data)} bytes"
        except Exception as e:
            error_msg = f"Error loading from bytes '{name}': {str(e)}"
            DataIngestionAgent._current_result.errors.append(error_msg)
            return error_msg


class DataIngestionAgent:
    """
    CrewAI Agent specialized in data ingestion from multiple sources.
    
    This agent can handle:
    - Structured data (CSV, JSON, Excel, SQL)
    - Images (PNG, JPG, GIF, etc.)
    - Log files (various formats)
    - Unstructured text (TXT, MD, HTML)
    - Raw binary files
    """
    
    # Class-level result storage for tools
    _current_result: IngestionResult = IngestionResult()
    
    def __init__(self, llm: Optional[Any] = None, verbose: bool = True):
        """
        Initialize the Data Ingestion Agent.
        
        Args:
            llm: Language model to use for the agent
            verbose: Whether to print detailed output
        """
        self.verbose = verbose
        self.llm = llm
        
        # Initialize tools
        self.tools = [
            CSVIngestionTool(),
            JSONIngestionTool(),
            ExcelIngestionTool(),
            ImageIngestionTool(),
            LogIngestionTool(),
            TextIngestionTool(),
            AutoDetectIngestionTool(),
            BytesIngestionTool(),
        ]
        
        # Create the CrewAI agent
        self.agent = Agent(
            role="Data Ingestion Specialist",
            goal="Efficiently load and parse data from multiple sources including CSV, JSON, Excel, images, logs, and unstructured text files",
            backstory="""You are an expert data engineer specializing in data ingestion pipelines.
            You have deep knowledge of various file formats and can handle structured data (CSV, JSON, Excel),
            images, log files, and unstructured text. You always validate data after loading and provide
            clear summaries of what was ingested. You handle errors gracefully and report any issues.""",
            tools=self.tools,
            llm=llm,
            verbose=verbose,
            allow_delegation=False
        )
    
    @classmethod
    def reset_result(cls):
        """Reset the current result storage."""
        cls._current_result = IngestionResult()
    
    def create_ingestion_task(self, file_paths: List[str], descriptions: Optional[Dict[str, str]] = None) -> Task:
        """
        Create a task for ingesting multiple files.
        
        Args:
            file_paths: List of file paths to ingest
            descriptions: Optional dict mapping file paths to descriptions
            
        Returns:
            CrewAI Task for data ingestion
        """
        descriptions = descriptions or {}
        
        file_list = "\n".join([
            f"- {fp} ({descriptions.get(fp, 'auto-detect type')})"
            for fp in file_paths
        ])
        
        return Task(
            description=f"""Load and parse the following data files:

{file_list}

For each file:
1. Detect the file type based on extension
2. Use the appropriate ingestion tool
3. Validate the data was loaded correctly
4. Report any errors or issues

Provide a summary of all ingested data including:
- Number of rows/items for each dataset
- Column names for structured data
- Image dimensions for images
- Log levels distribution for log files
- Character counts for text files""",
            expected_output="""A comprehensive summary of all ingested data including:
- List of successfully loaded datasets with their sizes
- Any errors encountered during ingestion
- Data quality observations""",
            agent=self.agent
        )
    
    def ingest_files(self, file_paths: List[str]) -> IngestionResult:
        """
        Directly ingest files without using CrewAI task execution.
        
        This is a synchronous method for direct file ingestion.
        
        Args:
            file_paths: List of file paths to ingest
            
        Returns:
            IngestionResult containing all ingested data
        """
        # Reset result storage
        self.reset_result()
        
        auto_tool = AutoDetectIngestionTool()
        
        for file_path in file_paths:
            if self.verbose:
                print(f"Ingesting: {file_path}")
            
            result = auto_tool._run(file_path=file_path, name=None)
            
            if self.verbose:
                print(f"  -> {result}")
        
        return self._current_result
    
    def ingest_bytes(self, files: List[Dict[str, Any]]) -> IngestionResult:
        """
        Ingest files from bytes (for web uploads).
        
        Args:
            files: List of dicts with 'name', 'filename', and 'data' (bytes) keys
            
        Returns:
            IngestionResult containing all ingested data
        """
        # Reset result storage
        self.reset_result()
        
        bytes_tool = BytesIngestionTool()
        
        for file_info in files:
            name = file_info.get('name', Path(file_info['filename']).stem)
            filename = file_info['filename']
            data = file_info['data']
            
            # Encode to base64 if bytes
            if isinstance(data, bytes):
                data_base64 = base64.b64encode(data).decode('utf-8')
            else:
                data_base64 = data
            
            if self.verbose:
                print(f"Ingesting from bytes: {filename}")
            
            result = bytes_tool._run(
                data_base64=data_base64,
                filename=filename,
                name=name
            )
            
            if self.verbose:
                print(f"  -> {result}")
        
        return self._current_result
    
    def get_agent(self) -> Agent:
        """Get the underlying CrewAI agent."""
        return self.agent
    
    def get_tools(self) -> List[BaseTool]:
        """Get the list of tools available to this agent."""
        return self.tools
