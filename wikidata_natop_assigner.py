#!/usr/bin/env python3
"""
Wikidata NatOp Assigner for ProoFVer

Assign NatOps based on Wikidata relationships between named entities.
"""

from typing import List, Dict, Optional
from .wikidata_querier import WikidataQuerier
from .natural_logic_ops import NatOp
import logging

logger = logging.getLogger(__name__)


class WikidataNatOpAssigner:
    """Wikidata-based NatOp assigner."""

    def __init__(self, querier: Optional[WikidataQuerier] = None):
        self.wikidata = querier or WikidataQuerier()

        # Minimal hard-coded relation mapping (can be expanded)
        self.relation_natop_mapping = {
            "P131": NatOp.REVERSE_ENTAILMENT,  # located in administrative territorial entity
            "P17": NatOp.REVERSE_ENTAILMENT,   # country
            "P106": NatOp.INDEPENDENCE,       # occupation (treat as I by default)
        }
    
    def _contains_named_entities(self, text: str) -> bool:
        """Check if text likely contains named entities."""
        words = text.split()
        capitalized_count = sum(1 for word in words if word and word[0].isupper())
        return capitalized_count >= len(words) * 0.3
    
    def _find_wikidata_entities(self, text: str) -> List[Dict]:
        """Find Wikidata entities for a given text span."""
        return self.wikidata.search_entity(text, limit=3)
    
    def _check_alias_mapping(self, claim_entities: List[Dict], 
                            evidence_entities: List[Dict]) -> bool:
        """Check if any claim entity is an alias of any evidence entity."""
        for c in claim_entities:
            aliases = set(self.wikidata.get_aliases(c['id']))
            for e in evidence_entities:
                if e['label'] in aliases or c['label'] in set(self.wikidata.get_aliases(e['id'])):
                    return True
        return False
    
    def _check_hierarchical_relations(self, claim_entities: List[Dict], 
                                    evidence_entities: List[Dict]) -> Optional[NatOp]:
        """Check for hierarchical relationships between entities."""
        for c in claim_entities:
            for e in evidence_entities:
                if self.wikidata.check_hierarchical_relation(c['id'], e['id']):
                    return NatOp.FORWARD
                if self.wikidata.check_hierarchical_relation(e['id'], c['id']):
                    return NatOp.REVERSE
        return None
    
    def _check_sibling_relations(self, claim_entities: List[Dict], 
                                evidence_entities: List[Dict]) -> bool:
        """Check if entities are siblings (share a parent within 1 hop)."""
        for c in claim_entities:
            for e in evidence_entities:
                if self.wikidata.check_sibling_relation(c['id'], e['id']):
                    return True
        return False
    
    def _check_relation_based_assignment(self, claim_entities: List[Dict], 
                                       evidence_entities: List[Dict]) -> Optional[NatOp]:
        """Check for relation-based NatOp assignments using direct properties."""
        for c in claim_entities:
            for e in evidence_entities:
                props = self.wikidata.get_relations(c['id'], e['id'])
                for p in props:
                    if p in self.relation_natop_mapping:
                        return self.relation_natop_mapping[p]
        return None
    
    def _entities_are_related(self, claim_entities: List[Dict], 
                             evidence_entities: List[Dict]) -> bool:
        """Check if entities have any relationship (direct property)."""
        for c in claim_entities:
            for e in evidence_entities:
                if self.wikidata.get_relations(c['id'], e['id']):
                    return True
        return False
    
    def _assign_single_wikidata_natop(self, claim_span: str, evidence_span: str) -> Optional[NatOp]:
        """Assign a single NatOp using Wikidata information."""
        if not (self._contains_named_entities(claim_span) and self._contains_named_entities(evidence_span)):
            return None

        claim_entities = self._find_wikidata_entities(claim_span)
        evidence_entities = self._find_wikidata_entities(evidence_span)
        if not claim_entities or not evidence_entities:
            return None

        # Alias mapping → Equivalence
        if self._check_alias_mapping(claim_entities, evidence_entities):
            return NatOp.EQUIVALENCE

        # Relation-based mapping
        rel_based = self._check_relation_based_assignment(claim_entities, evidence_entities)
        if rel_based:
            return rel_based

        # Hierarchy (child→parent F, parent→child R)
        hier = self._check_hierarchical_relations(claim_entities, evidence_entities)
        if hier:
            return hier

        # Siblings → Alternation
        if self._check_sibling_relations(claim_entities, evidence_entities):
            return NatOp.ALTERNATION

        # Any other relation → Independence
        if self._entities_are_related(claim_entities, evidence_entities):
            return NatOp.INDEPENDENCE

        return None
    
    def assign_wikidata_natops(self, mutations: List[tuple], 
                              existing_assignments: List[str]) -> List[str]:
        """Assign Wikidata-based NatOps to mutations."""
        updated_assignments = existing_assignments.copy()
        
        for i, (claim_span, evidence_span) in enumerate(mutations):
            if existing_assignments[i] in {'U', 'UNASSIGNED', None, ''}:
                natop = self._assign_single_wikidata_natop(claim_span, evidence_span)
                if natop:
                    updated_assignments[i] = natop.value
        
        return updated_assignments
    
    def batch_assign_natops(self, claims_data: List[Dict]) -> List[Dict]:
        """Assign NatOps to a batch of claims using Wikidata."""
        results = []
        
        for claim_data in claims_data:
            if 'natop' not in claim_data or claim_data['natop'] is None:
                # Try to assign using Wikidata
                natop = self._assign_single_wikidata_natop(
                    claim_data.get('claim_span', ''),
                    claim_data.get('evidence_span', '')
                )
                
                if natop:
                    claim_data['natop'] = natop
                    claim_data['natop_source'] = 'wikidata'
            
            results.append(claim_data)
        
        return results


def assign_wikidata_natops(claims_data: List[Dict], 
                          wikidata_querier: WikidataQuerier = None) -> List[Dict]:
    """Convenience function to assign NatOps using Wikidata."""
    assigner = WikidataNatOpAssigner()
    return assigner.batch_assign_natops(claims_data)
