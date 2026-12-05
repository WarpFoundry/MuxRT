"""Prepare BERT row inputs on the host using the release's tokenizer configuration."""

from tokenizers import Tokenizer


def bind(tokenizer, torch):
    # Each bound instance owns its padding policy. Warmup and other tasks can still
    # use the original tokenizer with different padding or truncation settings.
    encoder = Tokenizer.from_str(tokenizer.backend_tokenizer.to_str())
    encoder.no_truncation()
    encoder.enable_padding(direction=tokenizer.padding_side, pad_id=tokenizer.pad_token_id,
                          pad_type_id=tokenizer.pad_token_type_id, pad_token=tokenizer.pad_token)

    def prepare(texts):
        rows = encoder.encode_batch_fast(texts, add_special_tokens=True)
        return tuple(torch.tensor([getattr(row, field) for row in rows], dtype=torch.long)
                     for field in ("ids", "type_ids", "attention_mask"))

    return prepare
