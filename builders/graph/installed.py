"""Entry point for the unpacked graph builder."""
from pathlib import Path
from graph.cli import main

main(Path(__file__).with_name("worker"))
