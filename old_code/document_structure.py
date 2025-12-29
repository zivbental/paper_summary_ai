#!/usr/bin/env python3
"""
Document Structure Classes

Data classes for representing hierarchical document structure extracted from PDFs.
"""

from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
from enum import Enum


class NodeType(Enum):
    """Type of document node."""
    H1 = "h1"  # Section (e.g., Introduction, Methods)
    H2 = "h2"  # Subsection
    H3 = "h3"  # Sub-subsection
    BODY = "body"  # Body text (paragraph)
    TITLE = "title"  # Document title
    ABSTRACT = "abstract"  # Abstract section


@dataclass
class DocumentNode:
    """
    Represents a node in the hierarchical document structure.
    
    Attributes:
        node_type: Type of node (H1, H2, H3, BODY, etc.)
        title: Title/heading text for this node
        content: Text content of this node
        children: List of child nodes
        word_count_allocation: Allocated word count for this node in output
        level: Depth level in hierarchy (0 for root/title, 1 for H1, etc.)
    """
    node_type: NodeType
    title: str
    content: str
    children: List['DocumentNode'] = field(default_factory=list)
    word_count_allocation: int = 0
    level: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def add_child(self, child: 'DocumentNode'):
        """Add a child node and update its level."""
        child.level = self.level + 1
        self.children.append(child)
    
    def get_all_descendants(self) -> List['DocumentNode']:
        """Get all descendant nodes (children, grandchildren, etc.)."""
        descendants = []
        for child in self.children:
            descendants.append(child)
            descendants.extend(child.get_all_descendants())
        return descendants
    
    def count_words(self) -> int:
        """Count total words in this node's content."""
        return len(self.content.split())
    
    def get_allocated_words(self) -> int:
        """Get total allocated words including children."""
        total = self.word_count_allocation
        for child in self.children:
            total += child.get_allocated_words()
        return total


@dataclass
class DocumentStructure:
    """
    Represents the complete hierarchical structure of a document.
    
    Attributes:
        title: Document title
        root_nodes: Top-level nodes (typically H1 sections)
        total_content_words: Total word count in source document
    """
    title: str = ""
    root_nodes: List[DocumentNode] = field(default_factory=list)
    total_content_words: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def add_root_node(self, node: DocumentNode):
        """Add a root-level node."""
        node.level = 1  # Root nodes are at level 1
        self.root_nodes.append(node)
    
    def get_all_nodes(self) -> List[DocumentNode]:
        """Get all nodes in the document structure."""
        all_nodes = []
        for root in self.root_nodes:
            all_nodes.append(root)
            all_nodes.extend(root.get_all_descendants())
        return all_nodes
    
    def find_nodes_by_type(self, node_type: NodeType) -> List[DocumentNode]:
        """Find all nodes of a specific type."""
        return [node for node in self.get_all_nodes() if node.node_type == node_type]
    
    def get_total_content_words(self) -> int:
        """Calculate total word count from all nodes."""
        total = 0
        for node in self.get_all_nodes():
            total += node.count_words()
        return total
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert structure to dictionary for serialization."""
        def node_to_dict(node: DocumentNode) -> Dict[str, Any]:
            return {
                "type": node.node_type.value,
                "title": node.title,
                "content": node.content[:200] + "..." if len(node.content) > 200 else node.content,  # Truncate for display
                "word_count": node.count_words(),
                "word_count_allocation": node.word_count_allocation,
                "level": node.level,
                "children": [node_to_dict(child) for child in node.children]
            }
        
        return {
            "title": self.title,
            "total_content_words": self.get_total_content_words(),
            "root_nodes": [node_to_dict(node) for node in self.root_nodes]
        }

