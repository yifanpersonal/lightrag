from typing import List, Dict, Any, Optional
from lightrag.operate import chunking_by_token_size
from lightrag.utils import Tokenizer


def fixed_size_chunking(
    tokenizer: Tokenizer,
    content: str,
    split_by_character: Optional[str],
    split_by_character_only: bool,
    chunk_overlap_token_size: int,
    chunk_token_size: int,
) -> List[Dict[str, Any]]:
    """
    Baseline: LightRAG native fixed-size chunking.
    This function is a thin wrapper to ensure fair comparison.
    """
    return chunking_by_token_size(
        tokenizer=tokenizer,
        content=content,
        split_by_character=split_by_character,
        split_by_character_only=split_by_character_only,
        chunk_overlap_token_size=chunk_overlap_token_size,
        chunk_token_size=chunk_token_size,
    )
