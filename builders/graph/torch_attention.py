"""Validate contiguous ATen split-half rotation and causal grouped attention."""
import operator


def lower(start, graph, refs, pending):
    import torch
    aten = torch.ops.aten
    cursor = start
    matched = set()

    def take(op, *args, **kwargs):
        nonlocal cursor
        node = cursor
        if node.op != "call_function" or node.target != op or node.args != args or node.kwargs != kwargs:
            raise ValueError(f"{start.name}: expected {op} at {node.name}")
        matched.add(node)
        cursor = node.next
        return node

    def operand():
        if not cursor.args or cursor.args[0] not in refs:
            raise ValueError(f"{start.name}: missing attention operand")
        return cursor.args[0]

    def shape(x):
        return graph.shapes[refs[x]]

    x = operand()
    rows, columns = shape(x)
    if len(start.args) != 2 or not isinstance(start.args[1], (list, tuple)) or len(start.args[1]) != 3:
        raise ValueError(f"{start.name}: expected rank-three head view")
    width = start.args[1][2]
    if type(width) is not int or width <= 0 or columns % width:
        raise ValueError(f"{start.name}: invalid head width")
    layout = [rows, -1, width]
    heads = take(aten.view.default, x, layout)
    if cursor.target == aten.chunk.default:
        halves = take(aten.chunk.default, heads, 2, -1)
        a = take(operator.getitem, halves, 0)
        b = take(operator.getitem, halves, 1)
        cos = operand()
        direct = take(aten.mul.Tensor, heads, take(aten.unsqueeze.default, cos, 1))
        neg = take(aten.neg.default, b)
        rotated = take(aten.cat.default, [neg, a], -1)
        sin = operand()
        cross = take(aten.mul.Tensor, rotated, take(aten.unsqueeze.default, sin, 1))
        result = take(aten.reshape_as.default, take(aten.add.Tensor, direct, cross), x)
        if shape(cos) != [rows, width] or refs[cos] in graph.vectors or refs[sin] in graph.vectors:
            raise ValueError(f"{start.name}: invalid rotary width or table rank")
        op, inputs, attrs = "rotary", (x, cos, sin), {}
    else:
        keys = take(aten.transpose.int, heads, 0, 1)
        repeat = cursor.args[1] if len(cursor.args) == 3 else None
        if type(repeat) is not int or repeat <= 0:
            raise ValueError(f"{start.name}: invalid KV repetition")
        keys = take(aten.repeat_interleave.self_int, keys, repeat, 0)
        v = operand()
        values = take(aten.transpose.int, take(aten.view.default, v, layout), 0, 1)
        values = take(aten.repeat_interleave.self_int, values, repeat, 0)
        q = operand()
        if shape(q) != [rows, columns * repeat]:
            raise ValueError(f"{start.name}: inconsistent query head count")
        query = take(aten.transpose.int, take(aten.view.default, q, layout), 0, 1)
        dot = take(aten.matmul.default, query, take(aten.transpose.int, keys, 1, 2))
        scores = take(aten.mul.Tensor, dot, width**-0.5)
        mask = take(aten.triu.default, take(aten.full_like.default, scores, -torch.inf), 1)
        masked = take(aten.add.Tensor, scores, mask)
        logits = take(aten._to_copy.default, masked, dtype=torch.float32)
        probs = take(aten.softmax.int, logits, -1)
        bf16 = take(aten._to_copy.default, probs, dtype=torch.bfloat16)
        output = take(aten.transpose.int, take(aten.matmul.default, bf16, values), 0, 1)
        result = take(aten.reshape_as.default, output, q)
        op, inputs, attrs = "causal_gqa", (q, x, v), {"width": width}

    if any(user not in matched for n in matched if n is not result for user in n.users):
        raise ValueError(f"{start.name}: shared attention intermediate")
    refs[result] = graph.emit(result.name, op, [refs[n] for n in inputs], **attrs)
    pending.update(dict.fromkeys(matched - {start}))
