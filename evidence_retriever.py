#!/usr/bin/env python3
"""
Evidence Retriever for ProoFVer

This module implements a TF-IDF based evidence retriever that can be used
as a placeholder for more sophisticated retrieval systems mentioned in the paper.
"""

import json
import pickle
import numpy as np
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import logging
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

logger = logging.getLogger(__name__)


class EvidenceRetriever:
    """
    TF-IDF based evidence retriever for fact verification.
    
    This is a simple placeholder implementation that can be replaced with
    more sophisticated systems like Stammbach (2021) or Liu et al. (2020)
    for reproducing the paper's results.
    """
    
    def __init__(self, corpus_path: Optional[str] = None, preprocessed: bool = True):
        """
        Initialize the evidence retriever.
        
        Args:
            corpus_path: Path to the Wikipedia corpus file
            preprocessed: Whether the corpus is already preprocessed into sentences
        """
        self.vectorizer = TfidfVectorizer(
            max_features=10000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=1,
            max_df=1.0
        )
        self.corpus_sentences = []
        self.corpus_vectors = None
        self.is_fitted = False
        
        if corpus_path:
            self.load_corpus(corpus_path, preprocessed)
    
    def load_corpus(self, corpus_path: str, preprocessed: bool = True):
        """
        Load Wikipedia corpus from file.
        
        Args:
            corpus_path: Path to corpus file
            preprocessed: Whether corpus is preprocessed
        """
        logger.info(f"Loading corpus from: {corpus_path}")
        
        if corpus_path.endswith('.json'):
            with open(corpus_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            if preprocessed:
                # Assume data is already a list of sentences
                if isinstance(data, list):
                    self.corpus_sentences = data
                else:
                    # Try to extract sentences from structured data
                    self.corpus_sentences = self._extract_sentences_from_data(data)
            else:
                # Extract sentences from raw text
                self.corpus_sentences = self._extract_sentences_from_data(data)
                
        elif corpus_path.endswith('.txt'):
            with open(corpus_path, 'r', encoding='utf-8') as f:
                text = f.read()
            
            if preprocessed:
                # Assume one sentence per line
                self.corpus_sentences = [line.strip() for line in text.split('\n') if line.strip()]
            else:
                # Extract sentences from raw text
                self.corpus_sentences = self._extract_sentences_from_text(text)
        
        elif corpus_path.endswith('.pkl'):
            with open(corpus_path, 'rb') as f:
                data = pickle.load(f)
            
            if isinstance(data, list):
                self.corpus_sentences = data
            else:
                self.corpus_sentences = self._extract_sentences_from_data(data)
        
        else:
            raise ValueError(f"Unsupported file format: {corpus_path}")
        
        logger.info(f"Loaded {len(self.corpus_sentences)} sentences from corpus")
        
        # Filter out very short or very long sentences
        self.corpus_sentences = [
            sent for sent in self.corpus_sentences 
            if 10 <= len(sent.split()) <= 100
        ]
        
        logger.info(f"Filtered to {len(self.corpus_sentences)} valid sentences")
        
        # Fit the vectorizer
        self._fit_vectorizer()
    
    def _extract_sentences_from_data(self, data) -> List[str]:
        """Extract sentences from structured data."""
        sentences = []
        
        if isinstance(data, dict):
            # Try to find text fields
            for key, value in data.items():
                if isinstance(value, str):
                    sentences.extend(self._extract_sentences_from_text(value))
                elif isinstance(value, list):
                    for item in value:
                        if isinstance(item, str):
                            sentences.extend(self._extract_sentences_from_text(item))
                        elif isinstance(item, dict):
                            sentences.extend(self._extract_sentences_from_data(item))
        
        elif isinstance(data, list):
            for item in data:
                if isinstance(item, str):
                    sentences.extend(self._extract_sentences_from_text(item))
                elif isinstance(item, dict):
                    sentences.extend(self._extract_sentences_from_data(item))
        
        return sentences
    
    def _extract_sentences_from_text(self, text: str) -> List[str]:
        """Extract sentences from raw text."""
        # Simple sentence splitting - can be improved with NLTK or spaCy
        sentences = re.split(r'[.!?]+', text)
        sentences = [sent.strip() for sent in sentences if sent.strip()]
        
        # Filter out very short sentences
        sentences = [sent for sent in sentences if len(sent.split()) >= 5]
        
        return sentences
    
    def _fit_vectorizer(self):
        """Fit the TF-IDF vectorizer on the corpus."""
        if not self.corpus_sentences:
            raise ValueError("No corpus sentences loaded")
        
        logger.info("Fitting TF-IDF vectorizer...")
        self.corpus_vectors = self.vectorizer.fit_transform(self.corpus_sentences)
        self.is_fitted = True
        logger.info("TF-IDF vectorizer fitted successfully")
    
    def retrieve(self, claim: str, k: int = 5) -> List[str]:
        """
        Retrieve top-k most relevant evidence sentences for a claim.
        
        Args:
            claim: The claim to find evidence for
            k: Number of evidence sentences to retrieve
            
        Returns:
            List of top-k evidence sentences
        """
        if not self.is_fitted:
            raise ValueError("Vectorizer not fitted. Load a corpus first.")
        
        if k <= 0:
            raise ValueError("k must be positive")
        
        # Vectorize the claim
        claim_vector = self.vectorizer.transform([claim])
        
        # Calculate cosine similarity
        similarities = cosine_similarity(claim_vector, self.corpus_vectors).flatten()
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[::-1][:k]
        
        # Return top-k sentences, preserving page/line metadata if present
        evidence_sentences = []
        for idx in top_indices:
            sent = self.corpus_sentences[idx]
            # Ensure evidence id prefix exists; if missing, leave as-is
            # Expected: "title ||| line ||| sentence"
            evidence_sentences.append(sent)
        
        logger.debug(f"Retrieved {len(evidence_sentences)} evidence sentences for claim: {claim[:100]}...")
        
        return evidence_sentences
    
    def retrieve_with_scores(self, claim: str, k: int = 5) -> List[Tuple[str, float]]:
        """
        Retrieve top-k evidence sentences with similarity scores.
        
        Args:
            claim: The claim to find evidence for
            k: Number of evidence sentences to retrieve
            
        Returns:
            List of tuples (sentence, similarity_score)
        """
        if not self.is_fitted:
            raise ValueError("Vectorizer not fitted. Load a corpus first.")
        
        if k <= 0:
            raise ValueError("k must be positive")
        
        # Vectorize the claim
        claim_vector = self.vectorizer.transform([claim])
        
        # Calculate cosine similarity
        similarities = cosine_similarity(claim_vector, self.corpus_vectors).flatten()
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[::-1][:k]
        
        # Return top-k sentences with their scores
        evidence_with_scores = []
        for idx in top_indices:
            evidence_with_scores.append((self.corpus_sentences[idx], similarities[idx]))
        
        return evidence_with_scores
    
    def add_sentences(self, sentences: List[str]):
        """Add new sentences to the corpus and refit the vectorizer."""
        if not sentences:
            return
        
        self.corpus_sentences.extend(sentences)
        logger.info(f"Added {len(sentences)} new sentences to corpus")
        
        # Refit the vectorizer
        self._fit_vectorizer()
    
    def save_model(self, path: str):
        """Save the fitted vectorizer and corpus."""
        model_data = {
            'vectorizer': self.vectorizer,
            'corpus_sentences': self.corpus_sentences,
            'is_fitted': self.is_fitted
        }
        
        with open(path, 'wb') as f:
            pickle.dump(model_data, f)
        
        logger.info(f"Model saved to: {path}")
    
    def load_model(self, path: str):
        """Load a fitted vectorizer and corpus."""
        with open(path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.vectorizer = model_data['vectorizer']
        self.corpus_sentences = model_data['corpus_sentences']
        self.is_fitted = model_data['is_fitted']
        
        # Reconstruct corpus vectors
        if self.is_fitted:
            self.corpus_vectors = self.vectorizer.transform(self.corpus_sentences)
        
        logger.info(f"Model loaded from: {path}")
        logger.info(f"Corpus contains {len(self.corpus_sentences)} sentences")


def create_sample_corpus():
    """Create a sample corpus for testing."""
    sample_sentences = [
        "The Earth is the third planet from the Sun in the Solar System.",
        "Satellite images show that the Earth appears spherical from space.",
        "Gravity measurements confirm that the Earth has a roughly spherical shape.",
        "Water boils at 100 degrees Celsius at sea level under standard atmospheric pressure.",
        "The boiling point of water varies with altitude and atmospheric pressure.",
        "The sun is a star located at the center of our solar system.",
        "The sun is primarily composed of hydrogen and helium gases.",
        "Nuclear fusion reactions in the sun's core produce energy and light.",
        "Mount Everest is the highest mountain above sea level on Earth.",
        "Mount Everest stands at 8,848 meters above sea level.",
        "No other mountain on Earth exceeds the height of Mount Everest.",
        "Dinosaurs went extinct approximately 65 million years ago.",
        "The mass extinction of dinosaurs was likely caused by an asteroid impact.",
        "Fossil records show no evidence of dinosaurs after the Cretaceous period.",
        "The human body typically has 206 bones in adults.",
        "Medical textbooks document the standard bone count in human anatomy.",
        "X-ray imaging confirms the presence of 206 bones in adult humans.",
        "Light travels at approximately 300,000 kilometers per second in a vacuum.",
        "Sound travels at about 343 meters per second in air at room temperature.",
        "This explains why lightning is seen before thunder is heard.",
        "Plants require sunlight for photosynthesis to produce energy.",
        "Plants grown in darkness show stunted growth and yellowing leaves.",
        "The moon orbits around the Earth in an elliptical path.",
        "Astronomical observations confirm the moon's orbital motion.",
        "Tidal patterns on Earth are caused by the moon's gravitational pull.",
        "Oxygen is essential for cellular respiration in most living organisms.",
        "Without oxygen, cells cannot produce energy through aerobic metabolism.",
        "The human brain consumes approximately 20% of the body's total energy.",
        "Brain imaging studies show high glucose consumption in neural tissue.",
        "Volcanoes can form mountains through the accumulation of lava and ash.",
        "Tectonic activity creates volcanic mountains over geological time scales.",
        "The Internet was developed in the 1960s as ARPANET by DARPA.",
        "Packet switching technology was pioneered during the early Internet development.",
        "The Amazon River is the largest river by volume in the world.",
        "The Nile River is actually longer than the Amazon at 6,650 kilometers.",
        "Bacteria are single-celled microorganisms that lack membrane-bound organelles.",
        "Microscopic examination reveals the simple cellular structure of bacteria.",
        "DNA contains the genetic information that codes for all living organisms.",
        "DNA sequencing reveals the complete genetic code of an organism.",
        "The Great Wall of China is not visible from space with the naked eye.",
        "Atmospheric conditions and distance limit visibility from low Earth orbit.",
        "Sharks are fish that have gills and swim using fins.",
        "Sharks are cartilaginous fish, not mammals like whales or dolphins."
    ]
    
    return sample_sentences


def main():
    """Test the evidence retriever."""
    # Create sample corpus
    sample_sentences = create_sample_corpus()
    
    # Initialize retriever
    retriever = EvidenceRetriever()
    retriever.add_sentences(sample_sentences)
    
    # Test retrieval
    test_claims = [
        "The Earth is round",
        "Water boils at 100 degrees Celsius",
        "The sun is made of hydrogen and helium",
        "Mount Everest is the tallest mountain",
        "Dinosaurs went extinct 65 million years ago"
    ]
    
    print("Testing Evidence Retriever:")
    print("=" * 50)
    
    for claim in test_claims:
        print(f"\nClaim: {claim}")
        evidence = retriever.retrieve(claim)
        print("Top evidence:")
        for i, sent in enumerate(evidence, 1):
            print(f"  {i}. {sent}")
    
    # Test with scores
    print(f"\n{'='*50}")
    print("Retrieval with scores:")
    claim = "The Earth is round"
    evidence_with_scores = retriever.retrieve_with_scores(claim)
    
    print(f"\nClaim: {claim}")
    for i, (sent, score) in enumerate(evidence_with_scores, 1):
        print(f"  {i}. Score: {score:.4f} | {sent}")


if __name__ == "__main__":
    main()