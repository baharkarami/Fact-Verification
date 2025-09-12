#!/usr/bin/env python3
"""
Wikidata Querier for ProoFVer (real SPARQL integration)

Provides utilities to query the public Wikidata SPARQL endpoint via SPARQLWrapper.
Includes helpers for aliases, relations, hierarchy traversal, and sibling detection.
"""

import logging
from typing import List, Dict, Optional
from SPARQLWrapper import SPARQLWrapper, JSON

logger = logging.getLogger(__name__)


class WikidataQuerier:
    """Real Wikidata querier using SPARQL endpoint."""

    def __init__(self, endpoint_url: str = "https://query.wikidata.org/sparql", user_agent: Optional[str] = None):
        self.endpoint_url = endpoint_url
        self.sparql = SPARQLWrapper(endpoint_url)
        if user_agent:
            self.sparql.addCustomHttpHeader("User-Agent", user_agent)
        logger.info("Initialized WikidataQuerier with SPARQL endpoint")

    def _run_query(self, query: str) -> List[Dict]:
        try:
            self.sparql.setQuery(query)
            self.sparql.setReturnFormat(JSON)
            results = self.sparql.query().convert()
            return results.get('results', {}).get('bindings', [])
        except Exception as e:
            logger.warning(f"Wikidata SPARQL query failed: {e}")
            return []

    def search_entity(self, name: str, limit: int = 5) -> List[Dict]:
        """Search entity by label using mwapi via SPARQL (fallback to label matching)."""
        name_esc = name.replace('"', '\\"')
        q = f'''
        SELECT ?item ?itemLabel WHERE {{
          ?item rdfs:label "{name_esc}"@en .
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
        }} LIMIT {int(limit)}
        '''
        rows = self._run_query(q)
        out: List[Dict] = []
        for r in rows:
            uri = r.get('item', {}).get('value', '')
            qid = uri.rsplit('/', 1)[-1]
            label = r.get('itemLabel', {}).get('value', name)
            out.append({'id': qid, 'label': label})
        return out

    def get_aliases(self, entity_id: str) -> List[str]:
        q = f'''
        SELECT ?alias WHERE {{ wd:{entity_id} skos:altLabel ?alias FILTER(LANG(?alias) = "en") }}
        '''
        rows = self._run_query(q)
        return [r['alias']['value'] for r in rows if 'alias' in r]

    def get_relations(self, entity1_id: str, entity2_id: str) -> List[str]:
        q = f'''
        SELECT ?p WHERE {{ wd:{entity1_id} ?p wd:{entity2_id} . }}
        '''
        rows = self._run_query(q)
        props: List[str] = []
        for r in rows:
            p_uri = r.get('p', {}).get('value', '')
            if '/prop/direct/' in p_uri:
                props.append(p_uri.rsplit('/', 1)[-1])
        return props

    def check_hierarchical_relation(self, child_id: str, parent_id: str, max_hops: int = 3) -> bool:
        # P31 instance of, P279 subclass of, P361 part of
        q = f'''
        ASK WHERE {{
          wd:{child_id} (wdt:P31|wdt:P279|wdt:P361){{1,{int(max_hops)}}} wd:{parent_id} .
        }}
        '''
        try:
            self.sparql.setQuery(q)
            self.sparql.setReturnFormat(JSON)
            res = self.sparql.query().convert()
            return bool(res.get('boolean', False))
        except Exception as e:
            logger.warning(f"Wikidata hierarchy check failed: {e}")
            return False

    def check_sibling_relation(self, entity1_id: str, entity2_id: str) -> bool:
        q = f'''
        ASK WHERE {{
          wd:{entity1_id} (wdt:P31|wdt:P279) ?parent .
          wd:{entity2_id} (wdt:P31|wdt:P279) ?parent .
        }}
        '''
        try:
            self.sparql.setQuery(q)
            self.sparql.setReturnFormat(JSON)
            res = self.sparql.query().convert()
            return bool(res.get('boolean', False))
        except Exception as e:
            logger.warning(f"Wikidata sibling check failed: {e}")
            return False

    def get_entity_properties(self, entity_id: str) -> List[Dict]:
        q = f'''
        SELECT ?p ?o WHERE {{ wd:{entity_id} ?p ?o . }} LIMIT 2000
        '''
        return self._run_query(q)

    def get_entity_relationships(self, entity1_id: str, entity2_id: str) -> List[Dict]:
        q = f'''
        SELECT ?p WHERE {{ wd:{entity1_id} ?p wd:{entity2_id} . }}
        '''
        return self._run_query(q)
