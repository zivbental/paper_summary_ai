#!/usr/bin/env python3
"""
Word Count Tracker

Tracks word count consumption across the entire script and allocates word counts
per section based on total script target, detail level multiplier, and hierarchy depth.
"""

from typing import Dict, Optional
from document_structure import DocumentStructure, DocumentNode, NodeType


class WordCountTracker:
    """
    Tracks word count consumption and allocates word budgets to document nodes.
    """
    
    def __init__(self, total_script_target: int, detail_level: float = 1.0):
        """
        Initialize word count tracker.
        
        Args:
            total_script_target: Total word count target for entire script
            detail_level: Multiplier for detail (0.5x = concise, 1.0x = balanced, 2.0x = comprehensive)
        """
        self.total_target = total_script_target
        self.detail_level = detail_level
        self.consumed_words = 0
        self.allocations: Dict[str, int] = {}  # Track allocations by node ID
    
    def get_remaining_words(self) -> int:
        """Calculate remaining word budget."""
        return max(0, self.total_target - self.consumed_words)
    
    def consume_words(self, word_count: int):
        """Record word count consumption."""
        self.consumed_words += word_count
    
    def allocate_to_structure(self, structure: DocumentStructure, config: Optional[dict] = None):
        """
        Allocate word counts to all nodes in the document structure.
        
        Args:
            structure: DocumentStructure to allocate words to
            config: Optional configuration with word allocation settings
        """
        allocation_cfg = {}
        if config:
            allocation_cfg = config.get('word_allocation', {})
        
        # Get allocation percentages
        exec_narrative_pct = allocation_cfg.get('executive_narrative_percent', 2)
        intro_pct = allocation_cfg.get('introduction_percent', 15)
        conclusion_pct = allocation_cfg.get('conclusion_percent', 10)
        body_split_mode = allocation_cfg.get('body_sections_split', 'equal')
        
        # Reserve words for executive narrative
        exec_words = int(self.total_target * exec_narrative_pct / 100)
        remaining_for_sections = self.total_target - exec_words
        
        # Allocate to root nodes (H1 sections)
        h1_nodes = structure.root_nodes
        if not h1_nodes:
            return
        
        # Identify introduction and conclusion sections
        intro_node = None
        conclusion_node = None
        body_nodes = []
        
        for node in h1_nodes:
            title_lower = node.title.lower()
            if any(keyword in title_lower for keyword in ['introduction', 'intro', 'background']):
                intro_node = node
            elif any(keyword in title_lower for keyword in ['conclusion', 'summary', 'concluding']):
                conclusion_node = node
            else:
                body_nodes.append(node)
        
        # Allocate to introduction
        if intro_node:
            intro_words = int(remaining_for_sections * intro_pct / 100)
            self._allocate_to_node_tree(intro_node, intro_words, self.detail_level, config)
            remaining_for_sections -= intro_words
        
        # Allocate to conclusion
        if conclusion_node:
            concl_words = int(remaining_for_sections * conclusion_pct / 100)
            self._allocate_to_node_tree(conclusion_node, concl_words, self.detail_level, config)
            remaining_for_sections -= concl_words
        
        # Allocate remaining to body sections
        if body_nodes:
            if body_split_mode == 'equal':
                words_per_body_section = remaining_for_sections // len(body_nodes)
                for node in body_nodes:
                    self._allocate_to_node_tree(node, words_per_body_section, self.detail_level, config)
            else:  # weighted by content size
                total_content_words = sum(node.get_allocated_words() or node.count_words() for node in body_nodes)
                if total_content_words > 0:
                    for node in body_nodes:
                        node_weight = node.count_words() / total_content_words
                        node_words = int(remaining_for_sections * node_weight)
                        self._allocate_to_node_tree(node, node_words, self.detail_level, config)
                else:
                    # Fallback to equal split
                    words_per_body_section = remaining_for_sections // len(body_nodes)
                    for node in body_nodes:
                        self._allocate_to_node_tree(node, words_per_body_section, self.detail_level, config)
    
    def _allocate_to_node_tree(self, node: DocumentNode, total_words: int, detail_level: float, config: Optional[dict] = None):
        """
        Recursively allocate words to a node and its children.
        
        Args:
            node: Document node to allocate to
            total_words: Total words to allocate to this node tree
            detail_level: Detail level multiplier
            config: Optional configuration
        """
        # Apply detail level multiplier
        adjusted_words = int(total_words * detail_level)
        
        if not node.children:
            # Leaf node - allocate all words to it
            node.word_count_allocation = adjusted_words
            return
        
        # Non-leaf node - split between node content and children
        # Use allocation strategy based on hierarchy depth
        hierarchy_cfg = {}
        if config:
            hierarchy_cfg = config.get('hierarchy', {})
        
        # Strategy: allocate percentage to node itself, rest to children
        # Deeper levels get more words for their own content
        depth_factor = min(1.0, 0.3 + (node.level * 0.1))  # More depth = more words for content
        node_content_words = int(adjusted_words * (1 - depth_factor))
        children_words = adjusted_words - node_content_words
        
        node.word_count_allocation = node_content_words
        
        # Distribute children words equally (or weighted if configured)
        if children_words > 0 and node.children:
            words_per_child = children_words // len(node.children)
            remainder = children_words % len(node.children)
            
            for i, child in enumerate(node.children):
                child_words = words_per_child
                if i < remainder:
                    child_words += 1
                self._allocate_to_node_tree(child, child_words, detail_level, config)
    
    def get_node_allocation(self, node: DocumentNode) -> int:
        """Get allocated word count for a specific node."""
        return node.word_count_allocation
    
    def get_status(self) -> Dict[str, int]:
        """Get current tracking status."""
        return {
            "total_target": self.total_target,
            "consumed_words": self.consumed_words,
            "remaining_words": self.get_remaining_words(),
            "completion_percent": (self.consumed_words / self.total_target * 100) if self.total_target > 0 else 0
        }

