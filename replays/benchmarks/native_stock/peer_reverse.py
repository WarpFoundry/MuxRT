"""Swap the two input rows in the private model worker, preserving scheduler order."""
from argparse import ArgumentParser
from pathlib import Path

from readout_margin import build
from rms_trees import replace


def reverse(src):
    entry = "    std::vector<std::vector<float>> forward(const std::vector<llm::Row>& rows, double budget) override {"
    return replace(src, entry, entry+"""
        if (rows.size()==2 && (rows[0].cache.pending==1) != (rows[1].cache.pending==1)) {
            auto output=ordered({rows[1],rows[0]},budget);
            std::swap(output[0],output[1]);
            return output;
        }
        return ordered(rows,budget);
    }

    std::vector<std::vector<float>> ordered(const std::vector<llm::Row>& rows, double budget) {""")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir()
    build(args.folder, args.binary, transform=reverse)
