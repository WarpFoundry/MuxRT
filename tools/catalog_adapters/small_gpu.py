"""Deployment plans for the supported BGE and Whisper GPU architecture adapters."""
import json


def describe(d, args, capacity, features, root):
    config = d / "config.json"
    if not config.exists():
        return None
    c = json.loads(config.read_text())
    plugins, plans = {}, []
    pooling = d / "1_Pooling/config.json"
    embedding = (c.get("model_type") == "bert" and c.get("hidden_size") == 512
                 and c.get("num_hidden_layers") == 4 and c.get("hidden_act") == "gelu"
                 and pooling.exists() and json.loads(pooling.read_text()).get("pooling_mode_cls_token"))
    whisper = (c.get("model_type") == "whisper" and c.get("d_model") == 384
               and c.get("vocab_size") == 51865 and c.get("num_mel_bins") == 80)
    if embedding or whisper:
        task = "embedding" if embedding else "asr"
        plugins[task] = dict(program=args.python, args=[str(root / "src/plugins/models/small_gpu/worker.py")],
                        profile_identity_args=[str(root / "src/runtime/python_identity.py")])
        cuda_devices = [device for device in capacity if device.startswith("cuda:") and device in features]
        # Both forwards acquire at most two weights at once (linear or normalization).
        # Reserve 8 MiB with each dispatch, so tensors larger than 4 MiB stay resident.
        stream_mib = 8
        for device in cuda_devices:
            plans.append(dict(id=f"{d.name}@{device}", model=d.name, tasks=[task],
                              plugin=task, requires={device: features.get(device, [])},
                              compute=[device], context=c["max_position_embeddings"] if embedding else c["max_target_positions"], chunk=1,
                              resident_mib={device: 640, "cpu:0": 1024},
                              session_mib={device: 32, "cpu:0": 16}, work_mib={device: 256 + stream_mib},
                              options=dict(weights=str(d), weight_stream_mib=stream_mib, architecture_module=str(root / "src/plugins/models/small_gpu" /
                                  ("bge.py" if embedding else "whisper.py")))))
            if embedding:
                # Bound a full terminal batch before a more specific shape has been measured.
                single = plans[-1]["work_mib"][device]
                plans[-1].update(batch={task: 4}, work_mib={device: 4 * single},
                                 batch_work_mib=[{device: n * single} for n in range(1, 5)])
            if whisper:
                plans[-1]["tasks"].append("asr-stream")
                plans[-1]["lazy_session_domains"] = [device, "cpu:0"]
                plans[-1]["phase_work_mib"] = {"asr_decode": {device: 64 + stream_mib}}
        return plugins, plans
    return None
