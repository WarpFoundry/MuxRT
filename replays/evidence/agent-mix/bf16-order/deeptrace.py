from pathlib import Path
from reduction_worker import Observe


class Trace(Observe):
    def capture(self, folder, rows):
        from torch._inductor.select_algorithm import extern_kernels
        original = extern_kernels.mm
        self.records = []

        def record(x, w, *args, **kwargs):
            result = original(x, w, *args, **kwargs)
            if len(self.records) < 144:
                self.records.append((x.clone(), result.clone()))
            return result

        extern_kernels.mm = record
        self.folder = Path(folder)

    def save(self):
        for i, pair in enumerate(self.records):
            for name, item in zip("xy", pair):
                item.float().cpu().numpy().tofile(self.folder / f"{i}-{name}")
        return [(tuple(x.shape), tuple(y.shape)) for x, y in self.records]
