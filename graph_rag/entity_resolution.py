"""
Entity resolution for aliases, abbreviations, and duplicate names.
Retains confidence scores and review flags for uncertain matches.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Dict, Iterable, List, Optional, Set, Tuple


def make_id(value: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9]+", "_", value.lower())
    return value.strip("_")


def normalize_name(name: str) -> str:
    """Normalize an entity name for comparison (case, punctuation, whitespace, common suffixes)."""
    text = name.strip().lower()
    text = re.sub(r"['\"`]", "", text)
    text = re.sub(r"[-_/]+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    # Remove common corporate/legal suffixes only at the end
    text = re.sub(r"\b(ltd|limited|pvt|private|inc|corp|corporation|llc)\b\.?$", "", text).strip()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_acronym(name: str) -> str:
    """Build an acronym from multi-word entity names (ignoring stop words)."""
    stop_words = {"of", "and", "the", "for", "in", "on", "to", "a", "an"}
    words = [w for w in re.split(r"[\s\-]+", name.strip()) if w and w.lower() not in stop_words]
    if len(words) < 2:
        return ""
    return "".join(w[0].upper() for w in words if w[0].isalnum())


def extract_parenthetical_aliases(text: str) -> Dict[str, str]:
    """
    Extract inline 'Full Name (ABBR)' patterns from text.
    Returns mapping: normalized_abbr -> full_name.
    """
    aliases: Dict[str, str] = {}
    pattern = re.compile(
        r"\b([A-Z][A-Za-z0-9&\-]*(?:\s+(?:of|and|for|the|[A-Z][A-Za-z0-9&\-]*)){1,7})\s*\(([A-Z][A-Za-z0-9\-]{1,12})\)"
    )
    for match in pattern.finditer(text or ""):
        full_name = re.sub(r"\s+", " ", match.group(1)).strip()
        full_name = re.sub(r"^(?:The|An|A)\s+", "", full_name).strip()
        abbr = match.group(2).strip()
        if len(abbr) >= 2 and len(full_name) > len(abbr):
            aliases[normalize_name(abbr)] = full_name
    return aliases


# Curated domain alias dictionary for Indian Electric Mobility & Policy corpus
DEFAULT_ALIAS_MAP: Dict[str, Tuple[str, str]] = {
    # normalized alias -> (Canonical Name, Default Type)
    "up": ("Uttar Pradesh", "State"),
    "u p": ("Uttar Pradesh", "State"),
    "uttar pradesh": ("Uttar Pradesh", "State"),
    "mh": ("Maharashtra", "State"),
    "dl": ("Delhi", "State"),
    "nct of delhi": ("Delhi", "State"),
    "ka": ("Karnataka", "State"),
    "tn": ("Tamil Nadu", "State"),
    "gj": ("Gujarat", "State"),
    "rj": ("Rajasthan", "State"),
    "kl": ("Kerala", "State"),
    "wb": ("West Bengal", "State"),
    "ap": ("Andhra Pradesh", "State"),
    "ts": ("Telangana", "State"),
    "hr": ("Haryana", "State"),
    "mp": ("Madhya Pradesh", "State"),
    "mhi": ("Ministry of Heavy Industries", "Ministry"),
    "ministry of heavy industries": ("Ministry of Heavy Industries", "Ministry"),
    "morth": ("Ministry of Road Transport and Highways", "Ministry"),
    "ministry of road transport and highways": ("Ministry of Road Transport and Highways", "Ministry"),
    "mop": ("Ministry of Power", "Ministry"),
    "ministry of power": ("Ministry of Power", "Ministry"),
    "niti": ("NITI Aayog", "Organization"),
    "niti aayog": ("NITI Aayog", "Organization"),
    "bee": ("Bureau of Energy Efficiency", "Organization"),
    "cea": ("Central Electricity Authority", "Organization"),
    "arai": ("Automotive Research Association of India", "Organization"),
    "eesl": ("Energy Efficiency Services Limited", "Organization"),
    "cesl": ("Convergence Energy Services Limited", "Organization"),
    "upneda": ("Uttar Pradesh New and Renewable Energy Development Agency", "Organization"),
    "fame": ("FAME India", "Scheme"),
    "fame i": ("FAME-I", "Scheme"),
    "fame 1": ("FAME-I", "Scheme"),
    "fame ii": ("FAME-II", "Scheme"),
    "fame 2": ("FAME-II", "Scheme"),
    "pm e drive": ("PM E-DRIVE", "Scheme"),
    "pm edrive": ("PM E-DRIVE", "Scheme"),
    "pme drive": ("PM E-DRIVE", "Scheme"),
    "pm ebus sewa": ("PM-eBus Sewa", "Scheme"),
    "ev": ("Electric Vehicle", "Concept"),
    "evs": ("Electric Vehicle", "Concept"),
    "electric vehicles": ("Electric Vehicle", "Concept"),
    "omc": ("Oil Marketing Company", "Organization"),
    "omcs": ("Oil Marketing Company", "Organization"),
    "oil marketing companies": ("Oil Marketing Company", "Organization"),
    "iocl": ("Indian Oil Corporation Limited", "Organization"),
    "indian oil": ("Indian Oil Corporation Limited", "Organization"),
    "bpcl": ("Bharat Petroleum Corporation Limited", "Organization"),
    "bharat petroleum": ("Bharat Petroleum Corporation Limited", "Organization"),
    "hpcl": ("Hindustan Petroleum Corporation Limited", "Organization"),
    "hindustan petroleum": ("Hindustan Petroleum Corporation Limited", "Organization"),
    "ntpc": ("NTPC Limited", "Organization"),
    "bhel": ("Bharat Heavy Electricals Limited", "Organization"),
    "cpo": ("Charge Point Operator", "Role"),
    "cpos": ("Charge Point Operator", "Role"),
    "charging operator": ("Charge Point Operator", "Role"),
    "charging operators": ("Charge Point Operator", "Role"),
    "pcs": ("Public Charging Station", "Infrastructure"),
    "oem": ("Original Equipment Manufacturer", "Role"),
    "oems": ("Original Equipment Manufacturer", "Role"),
    "discom": ("Distribution Company", "Organization"),
    "discoms": ("Distribution Company", "Organization"),
    "rto": ("Regional Transport Office", "Organization"),
    "rtos": ("Regional Transport Office", "Organization"),
    "vahan": ("VAHAN", "Platform"),
}


@dataclass
class CanonicalEntity:
    canonical_id: str
    name: str
    entity_type: str
    aliases: Set[str] = field(default_factory=set)


@dataclass
class ResolutionResult:
    original_name: str
    canonical_name: str
    canonical_id: str
    entity_type: str
    confidence: float
    match_method: str
    needs_review: bool = False
    review_reason: Optional[str] = None
    aliases: List[str] = field(default_factory=list)
    candidate_matches: List[Dict[str, object]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "original_name": self.original_name,
            "canonical_name": self.canonical_name,
            "canonical_id": self.canonical_id,
            "entity_type": self.entity_type,
            "confidence": round(self.confidence, 4),
            "match_method": self.match_method,
            "needs_review": self.needs_review,
            "review_reason": self.review_reason,
            "aliases": list(self.aliases),
            "candidate_matches": self.candidate_matches,
        }


class EntityResolver:
    """
    Resolves entity mentions (aliases, abbreviations, duplicates, near-duplicates)
    into canonical entities while retaining confidence and review flags for uncertain matches.
    """

    def __init__(
        self,
        alias_map: Optional[Dict[str, Tuple[str, str]]] = None,
        auto_merge_threshold: float = 0.88,
        review_threshold: float = 0.68,
    ):
        self.alias_map: Dict[str, Tuple[str, str]] = dict(DEFAULT_ALIAS_MAP)
        if alias_map:
            for k, v in alias_map.items():
                self.alias_map[normalize_name(k)] = v

        self.auto_merge_threshold = auto_merge_threshold
        self.review_threshold = review_threshold

        # canonical_id -> CanonicalEntity
        self._entities: Dict[str, CanonicalEntity] = {}
        # normalized_name -> list of canonical_ids
        self._norm_index: Dict[str, Set[str]] = {}
        # acronym_lower -> list of canonical_ids
        self._acronym_index: Dict[str, Set[str]] = {}

    def register_entity(
        self,
        name: str,
        entity_type: str = "Unknown",
        aliases: Optional[Iterable[str]] = None,
        canonical_id: Optional[str] = None,
    ) -> CanonicalEntity:
        clean_name = re.sub(r"\s+", " ", name.strip())
        clean_type = (entity_type or "Unknown").strip() or "Unknown"
        cid = canonical_id or make_id(f"{clean_type}_{clean_name}")

        if cid in self._entities:
            entity = self._entities[cid]
        else:
            entity = CanonicalEntity(canonical_id=cid, name=clean_name, entity_type=clean_type)
            self._entities[cid] = entity

        all_names = {clean_name}
        if aliases:
            all_names.update(a.strip() for a in aliases if a and a.strip())

        for alias in all_names:
            entity.aliases.add(alias)
            norm = normalize_name(alias)
            if norm:
                self._norm_index.setdefault(norm, set()).add(cid)

        acr = build_acronym(clean_name)
        if acr:
            self._acronym_index.setdefault(acr.lower(), set()).add(cid)

        return entity

    def register_context_aliases(self, text: str) -> Dict[str, str]:
        """Learn 'Full Name (ABBR)' pairs from a passage and register them."""
        discovered = extract_parenthetical_aliases(text)
        for abbr_norm, full_name in discovered.items():
            if abbr_norm not in self.alias_map:
                self.alias_map[abbr_norm] = (full_name, "Unknown")
        return discovered

    @staticmethod
    def _similarity(a: str, b: str) -> float:
        if not a or not b:
            return 0.0
        seq_ratio = SequenceMatcher(None, a, b).ratio()
        tokens_a = set(a.split())
        tokens_b = set(b.split())
        jaccard = (
            len(tokens_a & tokens_b) / len(tokens_a | tokens_b)
            if (tokens_a and tokens_b)
            else 0.0
        )
        return 0.65 * seq_ratio + 0.35 * jaccard

    def resolve(
        self,
        name: str,
        entity_type: str = "Unknown",
        context_aliases: Optional[Dict[str, str]] = None,
    ) -> ResolutionResult:
        raw_name = re.sub(r"\s+", " ", (name or "").strip())
        if not raw_name:
            raise ValueError("Entity name cannot be empty.")

        clean_type = (entity_type or "Unknown").strip() or "Unknown"
        norm = normalize_name(raw_name)

        # 1. Context-discovered parenthetical alias (e.g. MHI -> Ministry of Heavy Industries)
        if context_aliases and norm in context_aliases:
            mapped_name = context_aliases[norm]
            entity = self.register_entity(mapped_name, clean_type, aliases=[raw_name, mapped_name])
            return ResolutionResult(
                original_name=raw_name,
                canonical_name=entity.name,
                canonical_id=entity.canonical_id,
                entity_type=entity.entity_type,
                confidence=0.93,
                match_method="abbreviation_context",
                needs_review=False,
                aliases=sorted(entity.aliases),
            )

        # 2. Curated alias / abbreviation dictionary
        if norm in self.alias_map:
            canon_name, default_type = self.alias_map[norm]
            resolved_type = clean_type if clean_type != "Unknown" else default_type
            entity = self.register_entity(canon_name, resolved_type, aliases=[raw_name, canon_name])
            return ResolutionResult(
                original_name=raw_name,
                canonical_name=entity.name,
                canonical_id=entity.canonical_id,
                entity_type=entity.entity_type,
                confidence=0.95,
                match_method="alias_dict",
                needs_review=False,
                aliases=sorted(entity.aliases),
            )

        # 3. Exact normalized match against already-registered entities
        if norm in self._norm_index:
            cids = list(self._norm_index[norm])
            # Prefer matching entity_type if multiple exist
            same_type = [
                cid for cid in cids
                if self._entities[cid].entity_type.lower() == clean_type.lower()
                or clean_type == "Unknown"
                or self._entities[cid].entity_type == "Unknown"
            ]
            chosen_cid = same_type[0] if same_type else cids[0]
            entity = self._entities[chosen_cid]
            entity.aliases.add(raw_name)
            ambiguous = len(cids) > 1 and not same_type
            return ResolutionResult(
                original_name=raw_name,
                canonical_name=entity.name,
                canonical_id=entity.canonical_id,
                entity_type=entity.entity_type,
                confidence=0.82 if ambiguous else 1.0,
                match_method="exact",
                needs_review=ambiguous,
                review_reason=(
                    f"Exact name '{raw_name}' matched entity with different type "
                    f"({entity.entity_type} vs {clean_type})"
                    if ambiguous
                    else None
                ),
                aliases=sorted(entity.aliases),
            )

        # 4. Acronym match against registered multi-word entities (always flag if ambiguous)
        if len(raw_name) <= 10 and raw_name.replace("-", "").isalnum():
            acr_key = raw_name.lower()
            if acr_key in self._acronym_index:
                cids = list(self._acronym_index[acr_key])
                chosen = self._entities[cids[0]]
                candidates = [
                    {
                        "canonical_id": cid,
                        "name": self._entities[cid].name,
                        "entity_type": self._entities[cid].entity_type,
                        "score": 0.85 if len(cids) == 1 else 0.72,
                    }
                    for cid in cids
                ]
                ambiguous = len(cids) > 1
                if not ambiguous:
                    chosen.aliases.add(raw_name)
                    self._norm_index.setdefault(norm, set()).add(chosen.canonical_id)
                return ResolutionResult(
                    original_name=raw_name,
                    canonical_name=chosen.name,
                    canonical_id=chosen.canonical_id,
                    entity_type=chosen.entity_type,
                    confidence=0.72 if ambiguous else 0.85,
                    match_method="acronym",
                    needs_review=True,
                    review_reason=(
                        f"Ambiguous acronym '{raw_name}' has {len(cids)} candidate(s)"
                        if ambiguous
                        else f"Auto-linked acronym '{raw_name}' to '{chosen.name}'; verify match"
                    ),
                    aliases=sorted(chosen.aliases),
                    candidate_matches=candidates,
                )

        # 5. Fuzzy / duplicate name matching against existing entities
        scored_candidates: List[Tuple[float, CanonicalEntity]] = []
        for entity in self._entities.values():
            type_compatible = (
                clean_type == "Unknown"
                or entity.entity_type == "Unknown"
                or clean_type.lower() == entity.entity_type.lower()
            )
            best_alias_score = max(
                self._similarity(norm, normalize_name(alias))
                for alias in (entity.aliases | {entity.name})
            )
            # Small penalty if types differ
            score = best_alias_score if type_compatible else best_alias_score * 0.85
            if score >= self.review_threshold:
                scored_candidates.append((score, entity))

        scored_candidates.sort(key=lambda item: item[0], reverse=True)

        if scored_candidates:
            top_score, top_entity = scored_candidates[0]
            candidates = [
                {
                    "canonical_id": ent.canonical_id,
                    "name": ent.name,
                    "entity_type": ent.entity_type,
                    "score": round(sc, 4),
                }
                for sc, ent in scored_candidates[:3]
            ]

            if top_score >= self.auto_merge_threshold:
                top_entity.aliases.add(raw_name)
                self._norm_index.setdefault(norm, set()).add(top_entity.canonical_id)
                return ResolutionResult(
                    original_name=raw_name,
                    canonical_name=top_entity.name,
                    canonical_id=top_entity.canonical_id,
                    entity_type=top_entity.entity_type,
                    confidence=top_score,
                    match_method="fuzzy_high",
                    needs_review=False,
                    aliases=sorted(top_entity.aliases),
                    candidate_matches=candidates,
                )

            # Uncertain match (between review_threshold and auto_merge_threshold):
            # Keep as a new canonical entity OR link with review flag so nothing is silently mis-merged.
            new_entity = self.register_entity(raw_name, clean_type)
            return ResolutionResult(
                original_name=raw_name,
                canonical_name=new_entity.name,
                canonical_id=new_entity.canonical_id,
                entity_type=new_entity.entity_type,
                confidence=top_score,
                match_method="fuzzy_uncertain",
                needs_review=True,
                review_reason=(
                    f"Uncertain match: '{raw_name}' is similar to '{top_entity.name}' "
                    f"(confidence={top_score:.2f}); flagged for review"
                ),
                aliases=sorted(new_entity.aliases),
                candidate_matches=candidates,
            )

        # 6. New canonical entity
        new_entity = self.register_entity(raw_name, clean_type)
        return ResolutionResult(
            original_name=raw_name,
            canonical_name=new_entity.name,
            canonical_id=new_entity.canonical_id,
            entity_type=new_entity.entity_type,
            confidence=1.0,
            match_method="new_canonical",
            needs_review=False,
            aliases=sorted(new_entity.aliases),
        )

    def resolve_query_terms(self, query: str) -> List[ResolutionResult]:
        """
        Scan a natural-language query for known aliases/abbreviations/entities
        so retrieval does not rely solely on LLM entity extraction.
        """
        norm_query = f" {normalize_name(query)} "
        matches: List[ResolutionResult] = []
        seen_cids: Set[str] = set()

        for alias_norm, (canon_name, default_type) in self.alias_map.items():
            if len(alias_norm) < 2:
                continue
            if f" {alias_norm} " in norm_query:
                res = self.resolve(canon_name, default_type)
                if res.canonical_id not in seen_cids:
                    seen_cids.add(res.canonical_id)
                    matches.append(res)

        for norm_name, cids in self._norm_index.items():
            if len(norm_name) < 3:
                continue
            if f" {norm_name} " in norm_query:
                for cid in cids:
                    if cid not in seen_cids:
                        ent = self._entities[cid]
                        seen_cids.add(cid)
                        matches.append(
                            ResolutionResult(
                                original_name=ent.name,
                                canonical_name=ent.name,
                                canonical_id=ent.canonical_id,
                                entity_type=ent.entity_type,
                                confidence=1.0,
                                match_method="exact",
                                aliases=sorted(ent.aliases),
                            )
                        )
        return matches
