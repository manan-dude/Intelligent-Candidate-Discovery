"""
Data loading module for India Runs Hackathon.
Handles loading candidates, job description, and redrob signals.
"""

import json
import gzip
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any, Optional
from tqdm import tqdm


def load_candidates(path: str) -> List[Dict[str, Any]]:
    """
    Load candidates from JSONL or JSONL.GZ file.
    
    Args:
        path: Path to candidates file (.jsonl or .jsonl.gz)
        
    Returns:
        List of candidate dictionaries
    """
    print(f"Loading candidates from: {path}")
    
    # Check if file exists
    if not Path(path).exists():
        raise FileNotFoundError(f"Candidates file not found: {path}")
    
    candidates = []
    
    try:
        # Try gzip first (most likely for 100k candidates)
        if path.endswith('.gz'):
            with gzip.open(path, 'rt', encoding='utf-8') as f:
                for line in tqdm(f, desc="Loading candidates", unit=" candidate"):
                    if line.strip():  # Skip empty lines
                        candidates.append(json.loads(line))
        else:
            # Plain JSONL
            with open(path, 'r', encoding='utf-8') as f:
                for line in tqdm(f, desc="Loading candidates", unit=" candidate"):
                    if line.strip():
                        candidates.append(json.loads(line))
        
        print(f"Loaded {len(candidates)} candidates")
        return candidates
        
    except Exception as e:
        print(f"Error loading candidates: {e}")
        raise


def load_job_description(path: str) -> str:
    """
    Load job description from markdown, text, or docx file.
    
    Args:
        path: Path to job description file
        
    Returns:
        Job description as string
    """
    import zipfile
    import xml.etree.ElementTree as ET
    
    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Job description file not found: {path}")
    
    if path_obj.suffix.lower() == '.docx':
        try:
            with zipfile.ZipFile(path) as docx:
                tree = ET.parse(docx.open('word/document.xml'))
                root = tree.getroot()
                paragraphs = []
                for para in root.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p'):
                    text = ''.join(node.text for node in para.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t') if node.text)
                    if text:
                        paragraphs.append(text)
                content = '\n'.join(paragraphs)
                print(f"Loaded job description from DOCX ({len(content)} characters)")
                return content
        except Exception as e:
            print(f"Error loading docx with zipfile: {e}. Falling back to text loading.")
    
    with open(path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    print(f"Loaded job description ({len(content)} characters)")
    return content


def load_redrob_signals(path: str) -> Dict[str, Any]:
    """
    Load redrob signals configuration/mapping.
    
    Args:
        path: Path to redrob signals file
        
    Returns:
        Redrob signals configuration
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"Redrob signals file not found: {path}")
    
    try:
        with open(path, 'r', encoding='utf-8') as f:
            signals = json.load(f)
    except json.JSONDecodeError:
        # If not JSON, try loading as text
        with open(path, 'r', encoding='utf-8') as f:
            signals = {"description": f.read()}
    
    print(f"Loaded redrob signals configuration")
    return signals


def save_submission(candidates: List[Dict[str, Any]], output_path: str) -> None:
    """
    Save ranked candidates to submission CSV format.
    
    Format expected:
    - candidate_id: unique identifier
    - rank: position in ranked list
    - score: relevance score
    - reasoning: brief explanation for the ranking
    
    Args:
        candidates: List of candidate dicts with rank, score, reasoning
        output_path: Output CSV path
    """
    print(f"Saving submission to: {output_path}")
    
    # Create DataFrame with required columns
    rows = []
    for i, candidate in enumerate(candidates, 1):
        row = {
            'candidate_id': candidate.get('candidate_id', candidate.get('id', '')),
            'rank': i,
            'score': round(candidate.get('score', 0), 4),
            'reasoning': candidate.get('reasoning', 'N/A')
        }
        rows.append(row)
    
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} candidates to submission file")


def validate_candidate_format(candidate: Dict[str, Any]) -> bool:
    """
    Validate that a candidate has the expected structure.
    
    Args:
        candidate: Candidate dictionary
        
    Returns:
        True if valid, False otherwise
    """
    required_fields = ['candidate_id', 'profile', 'career_history', 'skills']
    return all(field in candidate for field in required_fields)
