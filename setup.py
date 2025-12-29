"""Setup script for Paper Summary AI (optional)."""

from setuptools import setup, find_packages

setup(
    name="paper-summary-ai",
    version="0.1.0",
    description="AI-powered tool for generating comprehensive audio-friendly summaries of research papers",
    author="Your Name",
    packages=find_packages(),
    install_requires=[
        "PyMuPDF>=1.23.0",
        "pyyaml>=6.0",
        "openai>=1.12.0",
        "python-dotenv>=1.0.0",
        "tiktoken>=0.5.0",
        "click>=8.1.0",
        "rich>=13.0.0",
    ],
    entry_points={
        "console_scripts": [
            "paper-summary=cli.main:main",
        ],
    },
)

