from array import array


def load_model(context):
    provider = context["provider"]
    graphs = provider["graphs"]

    def predict(task, data):
        buf = array(data["format"], data["values"])
        if data.get("readonly"):
            buf = memoryview(buf).toreadonly()
        for name in data["graphs"]:
            buf = graphs[name]({"x": buf})["y"]
        return {"values": list(buf), "format": buf.typecode}

    predict.load_report = {"npu_graph_storage": provider["storage"]}
    return predict
