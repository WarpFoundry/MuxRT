from .target import load as load_target

def load(context):
    target = load_target(context)
    factory = target.open_lookup_verifier
    def unbound():
        raise RuntimeError("decoder captured the verifier before stage binding")
    target.open_lookup_verifier = unbound
    def bind(selected):
        assert selected == {"decode": {"verify": "captured"}}
        assert target.open_lookup_verifier is unbound
        target.open_lookup_verifier = factory
        return selected
    target.bind_stages = bind
    return target
