"""Source checkout adapter for the installed graph measurement protocol."""
from functools import partial

from builders.graph.measure import compare as _compare, main
from .native_stock.gpu_monitor import Monitor

compare = partial(_compare, monitor_factory=Monitor)


if __name__ == "__main__":
    main(Monitor)
