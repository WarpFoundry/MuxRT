"""Intel integrated NPU discovery. Shared buffers use the host memory budget."""
from .inventory import inventory

PLUGIN_ID = "intel-npu"
DEVICE_ABI = 1


def probe():
    compute = {}
    for row in inventory():
        if row["driver"] != "intel_vpu":
            continue
        name = "npu:" + row["pci"]
        error = (row["node"] + ": " + row["open"] if row["open"] != "ok"
                 else "NPU graph execution backend has not been verified")
        compute[name] = dict(ready=False, memory_domains=["cpu:0"], features=["npu","intel_vpu"],
                             reason=error, pci_id=row["vendor"] + ":" + row["device"])
    return dict(domains={}, compute=compute)
