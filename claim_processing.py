#!/usr/bin/env python3
"""
Claim Processing Module for ProoFVer

This module implements the first stage of the proof generation pipeline:
1. Claim chunking using Flair's sequence tagger
2. Word alignment between claim chunks and evidence sentences
3. Span aggregation and filtering
"""

import re
import logging
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

try:
    from flair.data import Sentence
    from flair.models import SequenceTagger
    FLAIR_AVAILABLE = True
except ImportError:
    FLAIR_AVAILABLE = False
    logging.warning("Flair not available. Using fallback chunking method.")

try:
    from simalign import SentenceAligner
    SIMALIGN_AVAILABLE = True
except ImportError:
    SIMALIGN_AVAILABLE = False
    logging.warning("SimAlign not available. Using fallback alignment method.")

logger = logging.getLogger(__name__)

@dataclass
class ClaimChunk:
    """Represents a chunk of the claim text."""
    text: str
    start_pos: int
    end_pos: int
    chunk_type: str  # e.g., 'NP', 'VP', 'ADJP'
    content_words: List[str]

@dataclass
class EvidenceSpan:
    """Represents an evidence span aligned with a claim chunk."""
    text: str
    start_pos: int
    end_pos: int
    similarity_score: float
    source_sentence: str

class ClaimChunker:
    """Handles claim chunking using Flair's sequence tagger."""
    
    def __init__(self):
        self.tagger = None
        if FLAIR_AVAILABLE:
            try:
                self.tagger = SequenceTagger.load('flair/chunk-english')
                logger.info("Loaded Flair chunking model")
            except Exception as e:
                logger.warning(f"Failed to load Flair model: {e}")
                self.tagger = None
    
    def chunk_claim(self, claim_text: str) -> List[ClaimChunk]:
        """
        Chunk the claim into meaningful phrases using Flair's sequence tagger.
        
        Args:
            claim_text: The claim text to chunk
            
        Returns:
            List of ClaimChunk objects
        """
        if self.tagger and FLAIR_AVAILABLE:
            return self._chunk_with_flair(claim_text)
        else:
            return self._chunk_with_fallback(claim_text)
    
    def _chunk_with_flair(self, claim_text: str) -> List[ClaimChunk]:
        """Chunk using Flair's sequence tagger."""
        try:
            sentence = Sentence(claim_text)
            self.tagger.predict(sentence)
            
            chunks = []
            for span in sentence.get_spans('chunk'):
                chunk_text = span.text
                chunk_type = span.tag
                
                # Extract content words (nouns, verbs, adjectives, adverbs)
                content_words = self._extract_content_words(span)
                
                chunk = ClaimChunk(
                    text=chunk_text,
                    start_pos=span.start_pos,
                    end_pos=span.end_pos,
                    chunk_type=chunk_type,
                    content_words=content_words
                )
                chunks.append(chunk)
            
            # Post-processing: merge chunks without content words
            chunks = self._merge_empty_chunks(chunks)
            
            return chunks
            
        except Exception as e:
            logger.warning(f"Flair chunking failed: {e}")
            return self._chunk_with_fallback(claim_text)
    
    def _chunk_with_fallback(self, claim_text: str) -> List[ClaimChunk]:
        """Fallback chunking using simple heuristics."""
        # Simple sentence-based chunking
        sentences = re.split(r'[.!?]+', claim_text.strip())
        chunks = []
        
        for i, sent in enumerate(sentences):
            if sent.strip():
                # Simple NP/VP detection
                words = sent.strip().split()
                if words:
                    chunk_type = 'NP' if words[0].lower() in ['the', 'a', 'an'] else 'VP'
                    content_words = [w for w in words if len(w) > 2]  # Simple heuristic
                    
                    chunk = ClaimChunk(
                        text=sent.strip(),
                        start_pos=i,
                        end_pos=i + 1,
                        chunk_type=chunk_type,
                        content_words=content_words
                    )
                    chunks.append(chunk)
        
        return chunks
    
    def _extract_content_words(self, span) -> List[str]:
        """Extract content words from a span."""
        content_words = []
        for token in span:
            pos = token.get_tag('pos').value
            # Keep nouns, verbs, adjectives, adverbs
            if pos.startswith(('NN', 'VB', 'JJ', 'RB')):
                content_words.append(token.text)
        return content_words
    
    def _merge_empty_chunks(self, chunks: List[ClaimChunk]) -> List[ClaimChunk]:
        """Merge chunks that don't contain content words with subsequent chunks."""
        if not chunks:
            return chunks
        
        merged = []
        i = 0
        
        while i < len(chunks):
            current_chunk = chunks[i]
            
            # If current chunk has no content words and there's a next chunk
            if not current_chunk.content_words and i + 1 < len(chunks):
                next_chunk = chunks[i + 1]
                
                # Merge chunks
                merged_text = f"{current_chunk.text} {next_chunk.text}"
                merged_chunk = ClaimChunk(
                    text=merged_text,
                    start_pos=current_chunk.start_pos,
                    end_pos=next_chunk.end_pos,
                    chunk_type=f"{current_chunk.chunk_type}+{next_chunk.chunk_type}",
                    content_words=next_chunk.content_words
                )
                merged.append(merged_chunk)
                i += 2  # Skip both chunks
            else:
                merged.append(current_chunk)
                i += 1
        
        return merged

class WordAligner:
    """Handles word alignment between claim chunks and evidence sentences."""
    
    def __init__(self):
        self.aligner = None
        if SIMALIGN_AVAILABLE:
            try:
                self.aligner = SentenceAligner(model="xlmr", token_type="bpe", matching_methods="a")
                logger.info("Loaded SimAlign model")
            except Exception as e:
                logger.warning(f"Failed to load SimAlign model: {e}")
                self.aligner = None
    
    def align(self, claim_text: str, evidence_sentence: str) -> Dict:
        """
        Align words between claim and evidence sentence.
        
        Args:
            claim_text: The claim text
            evidence_sentence: The evidence sentence
            
        Returns:
            Dictionary with alignment information
        """
        if self.aligner and SIMALIGN_AVAILABLE:
            return self._align_with_simalign(claim_text, evidence_sentence)
        else:
            return self._align_with_fallback(claim_text, evidence_sentence)
    
    def _align_with_simalign(self, claim_text: str, evidence_sentence: str) -> Dict:
        """Align using SimAlign library."""
        try:
            result = self.aligner.get_word_aligns(claim_text, evidence_sentence)
            
            # Convert to our format
            alignments = []
            for src_idx, tgt_idx in result['itermax']:
                alignments.append({
                    'claim_word_idx': src_idx,
                    'evidence_word_idx': tgt_idx,
                    'confidence': 1.0  # SimAlign doesn't provide confidence scores
                })
            
            return {
                'alignments': alignments,
                'method': 'simalign',
                'success': True
            }
            
        except Exception as e:
            logger.warning(f"SimAlign alignment failed: {e}")
            return self._align_with_fallback(claim_text, evidence_sentence)
    
    def _align_with_fallback(self, claim_text: str, evidence_sentence: str) -> Dict:
        """Fallback alignment using simple heuristics."""
        claim_words = claim_text.lower().split()
        evidence_words = evidence_sentence.lower().split()
        
        alignments = []
        
        # Simple exact match alignment
        for i, claim_word in enumerate(claim_words):
            for j, evidence_word in enumerate(evidence_words):
                if claim_word == evidence_word:
                    alignments.append({
                        'claim_word_idx': i,
                        'evidence_word_idx': j,
                        'confidence': 1.0
                    })
        
        return {
            'alignments': alignments,
            'method': 'fallback',
            'success': len(alignments) > 0
        }

class EvidenceSpanAggregator:
    """Aggregates aligned words into evidence spans."""
    
    def __init__(self, similarity_threshold: float = 0.3):
        self.similarity_threshold = similarity_threshold
    
    def get_aligned_evidence_spans(
        self, 
        claim_chunks: List[ClaimChunk], 
        evidence_sentences: List[str], 
        aligner: WordAligner
    ) -> List[List[EvidenceSpan]]:
        """
        Get evidence spans aligned with each claim chunk.
        
        Args:
            claim_chunks: List of claim chunks
            evidence_sentences: List of evidence sentences
            aligner: WordAligner instance
            
        Returns:
            List of lists, where result[i] contains evidence spans for claim_chunks[i]
        """
        result = []
        
        for chunk in claim_chunks:
            chunk_spans = []
            
            for sentence in evidence_sentences:
                # Get word alignments
                alignment_result = aligner.align(chunk.text, sentence)
                
                if alignment_result['success']:
                    # Aggregate aligned words into spans
                    span = self._create_evidence_span(
                        chunk, sentence, alignment_result['alignments']
                    )
                    
                    if span:
                        chunk_spans.append(span)
            
            # Sort by similarity score and filter by threshold
            chunk_spans = [span for span in chunk_spans if span.similarity_score >= self.similarity_threshold]
            
            # If no spans meet threshold, add DEL token
            if not chunk_spans:
                del_span = EvidenceSpan(
                    text="DEL",
                    start_pos=-1,
                    end_pos=-1,
                    similarity_score=0.0,
                    source_sentence=""
                )
                chunk_spans.append(del_span)
            
            result.append(chunk_spans)
        
        return result
    
    def _create_evidence_span(
        self, 
        chunk: ClaimChunk, 
        sentence: str, 
        alignments: List[Dict]
    ) -> Optional[EvidenceSpan]:
        """Create an evidence span from alignments."""
        if not alignments:
            return None
        
        # Get aligned word indices
        evidence_indices = [a['evidence_word_idx'] for a in alignments]
        
        if not evidence_indices:
            return None
        
        # Create contiguous span
        start_idx = min(evidence_indices)
        end_idx = max(evidence_indices)
        
        # Include words in between
        sentence_words = sentence.split()
        span_words = sentence_words[start_idx:end_idx + 1]
        span_text = ' '.join(span_words)
        
        # Calculate similarity score (simple overlap-based)
        chunk_words = set(chunk.text.lower().split())
        span_words_set = set(span_text.lower().split())
        
        if chunk_words and span_words_set:
            overlap = len(chunk_words.intersection(span_words_set))
            similarity = overlap / max(len(chunk_words), len(span_words_set))
        else:
            similarity = 0.0
        
        return EvidenceSpan(
            text=span_text,
            start_pos=start_idx,
            end_pos=end_idx,
            similarity_score=similarity,
            source_sentence=sentence
        )

def main():
    """Test the claim processing pipeline."""
    # Example usage
    chunker = ClaimChunker()
    aligner = WordAligner()
    aggregator = EvidenceSpanAggregator()
    
    # Test claim
    claim = "The Earth is round and orbits the Sun."
    evidence_sentences = [
        "The Earth is a spherical planet.",
        "Earth revolves around the Sun in an elliptical orbit."
    ]
    
    print(f"Claim: {claim}")
    
    # Chunk the claim
    chunks = chunker.chunk_claim(claim)
    print(f"\nClaim chunks ({len(chunks)}):")
    for i, chunk in enumerate(chunks):
        print(f"  {i+1}. '{chunk.text}' (type: {chunk.chunk_type})")
    
    # Get evidence spans
    evidence_spans = aggregator.get_aligned_evidence_spans(chunks, evidence_sentences, aligner)
    
    print(f"\nEvidence spans:")
    for i, chunk_spans in enumerate(evidence_spans):
        print(f"  Chunk {i+1} ('{chunks[i].text}'):")
        for span in chunk_spans:
            print(f"    - '{span.text}' (similarity: {span.similarity_score:.3f})")

if __name__ == "__main__":
    main()