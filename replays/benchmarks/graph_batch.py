"""Source checkout entry point for the installed graph width benchmark."""
from builders.graph.widths import (
    binding_widths, coverage, diagnostic, jobs, main, matched_packages,
    node_widths, outputs, paired, warm, weakest_burst,
)

__all__ = ["binding_widths", "coverage", "diagnostic", "jobs", "main", "matched_packages",
           "node_widths", "outputs", "paired", "warm", "weakest_burst"]


if __name__ == "__main__":
    main()
