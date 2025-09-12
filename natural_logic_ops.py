from enum import Enum
from typing import List, Tuple, Optional, Dict
import re
from nltk.corpus import wordnet
import nltk
try:
    from .range_utils import parse_range_from_text, Range
except ImportError:  # When importing as top-level module
    from range_utils import parse_range_from_text, Range
try:
    from .ppdb_lookup import get_ppdb_lookup
except ImportError:
    from ppdb_lookup import get_ppdb_lookup


class NatOp(Enum):
    """Natural Logic Operators enumeration."""
    EQUIVALENT = "="       # Equivalence
    EQUIVALENCE = "="      # Equivalence (alias)
    FORWARD_ENTAILMENT = "F"  # Forward Entailment
    FORWARD = "F"          # Forward Entailment (alias)
    REVERSE_ENTAILMENT = "R"  # Reverse Entailment
    REVERSE = "R"          # Reverse Entailment (alias)
    CONTRADICTION = "N"    # Contradiction/Negation
    NEGATION = "N"         # Negation (alias)
    ALTERNATION = "A"      # Alternation
    COVER = "C"            # Cover (not used but defined for completeness)
    INDEPENDENT = "I"      # Independence
    INDEPENDENCE = "I"     # Independence (alias)
    UNASSIGNED = "U"       # Unassigned placeholder


class NaturalLogicAssigner:
    """Rule-based Natural Logic Operator assigner for mutations."""
    
    def __init__(self):
        """Initialize the Natural Logic Assigner."""
        # Download required NLTK data
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')
        
        try:
            nltk.data.find('corpora/wordnet')
        except LookupError:
            nltk.download('wordnet')
        
        # Common negation words
        self.negation_words = {
            'not', 'no', 'never', 'none', 'nobody', 'nothing', 'nowhere',
            'neither', 'nor', 'without', 'lacks', 'lacking', 'absent',
            'missing', 'denies', 'denied', 'rejects', 'rejected',
            'disagrees', 'disagreed', 'contradicts', 'contradicted',
            'opposes', 'opposed', 'against', 'anti', 'un', 'dis', 'in',
            'im', 'ir', 'non', 'counter', 'anti'
        }
        
        # Common negation prefixes
        self.negation_prefixes = {
            'un', 'dis', 'in', 'im', 'ir', 'non', 'counter', 'anti'
        }
        
        # PPDB-like simple entailment patterns (simplified version)
        self.ppdb_patterns = {
            # Synonym patterns
            ('car', 'automobile'): NatOp.EQUIVALENCE,
            ('big', 'large'): NatOp.EQUIVALENCE,
            ('happy', 'joyful'): NatOp.EQUIVALENCE,
            
            # Hyponym patterns (specific -> general)
            ('dog', 'animal'): NatOp.FORWARD,
            ('car', 'vehicle'): NatOp.FORWARD,
            ('apple', 'fruit'): NatOp.FORWARD,
            
            # Hypernym patterns (general -> specific)
            ('animal', 'dog'): NatOp.REVERSE,
            ('vehicle', 'car'): NatOp.REVERSE,
            ('fruit', 'apple'): NatOp.REVERSE,
        }

        # Lazy PPDB loader
        self._ppdb = None
    
    def assign_initial_natops(self, mutations: List[Tuple[str, str]]) -> List[str]:
        """
        Assign initial Natural Logic Operators to mutations using rule-based approach.
        
        Args:
            mutations: List of (claim_span, evidence_span) tuples
            
        Returns:
            List of assigned NatOps as strings
        """
        assigned_natops = []
        
        for claim_span, evidence_span in mutations:
            natop = self._assign_single_natop(claim_span, evidence_span)
            assigned_natops.append(natop.value)
        
        return assigned_natops
    
    def _assign_single_natop(self, claim_span: str, evidence_span: str) -> NatOp:
        """
        Assign a single NatOp to a mutation pair.
        
        Args:
            claim_span: The claim span text
            evidence_span: The evidence span text
            
        Returns:
            Assigned NatOp
        """
        # Rule 0: Explicit INS/DEL handling by tokens
        # If the mutation is an explicit insertion/deletion signal from upstream pipeline
        # we prioritize these deterministic mappings.
        if claim_span == "INS" and evidence_span:
            return NatOp.FORWARD
        if evidence_span == "DEL":
            return NatOp.REVERSE

        # Rule 1: Range-aware comparison (numeric and date ranges)
        try:
            claim_range = parse_range_from_text(claim_span)
            evidence_range = parse_range_from_text(evidence_span)
        except Exception:
            claim_range = None
            evidence_range = None
        if claim_range and evidence_range and claim_range.kind == evidence_range.kind:
            if claim_range.is_identical_to(evidence_range):
                return NatOp.EQUIVALENCE
            if evidence_range.contains(claim_range):
                return NatOp.FORWARD
            if claim_range.contains(evidence_range):
                return NatOp.REVERSE
            if claim_range.disjoint_with(evidence_range):
                return NatOp.ALTERNATION
            return NatOp.INDEPENDENCE

        # Rule 2: Equivalence - exact lexical match (case-insensitive)
        if self._is_exact_match(claim_span, evidence_span):
            return NatOp.EQUIVALENCE
        
        # Rule 3: Negation - check for negation words
        if self._has_negation_relation(claim_span, evidence_span):
            return NatOp.NEGATION
        
        # Rule 4: Forward/Reverse Entailment for inferred INS/DEL mutations
        if self._is_ins_mutation(claim_span, evidence_span):
            return NatOp.FORWARD
        elif self._is_del_mutation(claim_span, evidence_span):
            return NatOp.REVERSE
        
        # Rule 5: PPDB lookup
        ppdb_natop = self._ppdb_lookup(claim_span, evidence_span)
        if ppdb_natop:
            return ppdb_natop
        
        # Rule 6: WordNet lookup
        wordnet_natop = self._wordnet_lookup(claim_span, evidence_span)
        if wordnet_natop:
            return wordnet_natop
        
        # If no rule applies, return UNASSIGNED
        return NatOp.UNASSIGNED
    
    def _is_exact_match(self, claim_span: str, evidence_span: str) -> bool:
        """Check if spans are exact lexical matches (case-insensitive)."""
        return claim_span.lower().strip() == evidence_span.lower().strip()
    
    def _has_negation_relation(self, claim_span: str, evidence_span: str) -> bool:
        """Check if one span contains negation that the other lacks."""
        claim_words = set(self._simple_tokenize(claim_span.lower()))
        evidence_words = set(self._simple_tokenize(evidence_span.lower()))
        
        # Check for negation words in either span
        claim_negation = self._contains_negation(claim_words)
        evidence_negation = self._contains_negation(evidence_words)
        
        # Return True if one has negation and the other doesn't
        return claim_negation != evidence_negation
    
    def _contains_negation(self, words: set) -> bool:
        """Check if a set of words contains negation."""
        for word in words:
            # Check for exact negation words
            if word in self.negation_words:
                return True
            
            # Check for negation prefixes
            for prefix in self.negation_prefixes:
                if word.startswith(prefix) and len(word) > len(prefix):
                    return True
        
        return False
    
    def _is_ins_mutation(self, claim_span: str, evidence_span: str) -> bool:
        """Check if this is an insertion mutation (evidence contains more than claim)."""
        claim_words = set(self._simple_tokenize(claim_span.lower()))
        evidence_words = set(self._simple_tokenize(evidence_span.lower()))
        # Check if evidence contains significantly more content than claim
        if len(evidence_words) > len(claim_words):
            # Check if claim is a subset of evidence
            claim_content = claim_words - {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
            evidence_content = evidence_words - {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
            if claim_content.issubset(evidence_content):
                return True
        return False
    
    def _is_del_mutation(self, claim_span: str, evidence_span: str) -> bool:
        """Check if this is a deletion mutation (claim contains more than evidence)."""
        claim_words = set(self._simple_tokenize(claim_span.lower()))
        evidence_words = set(self._simple_tokenize(evidence_span.lower()))
        # Check if claim contains significantly more content than evidence
        if len(claim_words) > len(evidence_words):
            # Check if evidence is a subset of claim
            claim_content = claim_words - {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
            evidence_content = evidence_words - {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
            if evidence_content.issubset(claim_content):
                return True
        return False
    
    def _ppdb_lookup(self, claim_span: str, evidence_span: str) -> Optional[NatOp]:
        """Look up entailment relation in PPDB patterns, then in PPDB 2.0 index if available."""
        # Normalize spans for lookup
        claim_norm = self._normalize_span(claim_span)
        evidence_norm = self._normalize_span(evidence_span)
        # Check built-in patterns
        if (claim_norm, evidence_norm) in self.ppdb_patterns:
            return self.ppdb_patterns[(claim_norm, evidence_norm)]
        if (evidence_norm, claim_norm) in self.ppdb_patterns:
            reverse_op = self.ppdb_patterns[(evidence_norm, claim_norm)]
            if reverse_op == NatOp.FORWARD:
                return NatOp.REVERSE
            elif reverse_op == NatOp.REVERSE:
                return NatOp.FORWARD
            else:
                return reverse_op

        # Try PPDB 2.0 index
        try:
            if self._ppdb is None:
                self._ppdb = get_ppdb_lookup()
            rel = self._ppdb.lookup(claim_norm, evidence_norm)
            if rel == '=':
                return NatOp.EQUIVALENCE
            if rel == 'F':
                return NatOp.FORWARD
            if rel == 'R':
                return NatOp.REVERSE
            if rel == 'A':
                return NatOp.ALTERNATION
            if rel == 'I':
                return NatOp.INDEPENDENCE
        except Exception:
            pass

        return None
    
    def _wordnet_lookup(self, claim_span: str, evidence_span: str) -> Optional[NatOp]:
        """Look up WordNet relationships between primary content words."""
        try:
            # Extract primary content words (nouns, verbs, adjectives)
            claim_words = self._extract_content_words(claim_span)
            evidence_words = self._extract_content_words(evidence_span)
            
            if not claim_words or not evidence_words:
                return None
            
            # Check relationships between primary words
            for claim_word in claim_words[:3]:  # Check first 3 content words
                for evidence_word in evidence_words[:3]:
                    relationship = self._get_wordnet_relationship(claim_word, evidence_word)
                    if relationship:
                        return relationship
            
            return None
            
        except Exception:
            return None
    
    def _extract_content_words(self, text: str) -> List[str]:
        """Extract primary content words from text."""
        words = self._simple_tokenize(text.lower())
        content_words = []
        
        for word in words:
            # Remove punctuation and check if it's a content word
            clean_word = re.sub(r'[^\w]', '', word)
            if len(clean_word) > 2:  # Filter out very short words
                # Get synsets to check if it's a meaningful word
                synsets = wordnet.synsets(clean_word)
                if synsets:
                    content_words.append(clean_word)
        
        return content_words
    
    def _get_wordnet_relationship(self, word1: str, word2: str) -> Optional[NatOp]:
        """Get WordNet relationship between two words."""
        try:
            synsets1 = wordnet.synsets(word1)
            synsets2 = wordnet.synsets(word2)
            
            if not synsets1 or not synsets2:
                return None
            
            # Check for exact synonymy
            if synsets1[0] == synsets2[0]:
                return NatOp.EQUIVALENCE
            
            # Check for synonymy (same synset)
            for syn1 in synsets1:
                for syn2 in synsets2:
                    if syn1 == syn2:
                        return NatOp.EQUIVALENCE
            
            # Check for hyponymy (word1 is more specific than word2)
            for syn1 in synsets1:
                for syn2 in synsets2:
                    if syn1 in syn2.hyponyms():
                        return NatOp.FORWARD
            
            # Check for hypernymy (word1 is more general than word2)
            for syn1 in synsets1:
                for syn2 in synsets2:
                    if syn1 in syn2.hypernyms():
                        return NatOp.REVERSE
            
            return None
            
        except Exception:
            return None
    
    def _simple_tokenize(self, text: str) -> List[str]:
        """Simple tokenization without NLTK dependencies."""
        # Split on whitespace and remove punctuation
        words = re.findall(r'\b\w+\b', text.lower())
        return words
    
    def _normalize_span(self, span: str) -> str:
        """Normalize span text for consistent lookup."""
        # Convert to lowercase and remove extra whitespace
        normalized = span.lower().strip()
        # Remove punctuation
        normalized = re.sub(r'[^\w\s]', '', normalized)
        # Normalize whitespace
        normalized = re.sub(r'\s+', ' ', normalized)
        return normalized
    
    def get_natop_description(self, natop: NatOp) -> str:
        """Get human-readable description of a NatOp."""
        descriptions = {
            NatOp.EQUIVALENCE: "Equivalence (=)",
            NatOp.FORWARD: "Forward Entailment (F)",
            NatOp.REVERSE: "Reverse Entailment (R)",
            NatOp.NEGATION: "Negation (N)",
            NatOp.ALTERNATION: "Alternation (A)",
            NatOp.COVER: "Cover (C)",
            NatOp.INDEPENDENCE: "Independence (I)",
            NatOp.UNASSIGNED: "Unassigned (U)"
        }
        return descriptions.get(natop, "Unknown")


def assign_initial_natops(mutations: List[Tuple[str, str]]) -> List[str]:
    """
    Convenience function to assign initial NatOps to mutations.
    
    Args:
        mutations: List of (claim_span, evidence_span) tuples
        
    Returns:
        List of assigned NatOps as strings
    """
    assigner = NaturalLogicAssigner()
    return assigner.assign_initial_natops(mutations)


def get_natop_symbols() -> Dict[str, str]:
    """Get mapping of NatOp names to symbols."""
    return {
        "equivalence": "=",
        "forward": "F", 
        "reverse": "R",
        "negation": "N",
        "alternation": "A",
        "cover": "C",
        "independence": "I",
        "unassigned": "U"
    }
