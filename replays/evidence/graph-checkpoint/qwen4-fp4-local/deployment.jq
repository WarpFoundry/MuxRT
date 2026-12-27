if .core.signatures_verified!=true or .core.publisher.namespace!="nvidia"
   or .core.publisher.development!=false
   or .core.publisher.fingerprint!="52e4c188fa5bb630f1b78711d416b7ea2ad91fdbc8f6f10abf873682e2e58fa6"
   or .core.core_id!="aaf7fd03b0ad91e2924ac143bc11fe2c59316dddb8343b805b13e78932070968"
   or .core.tensor_parallel!=1 or (.core.companions|length)!=22
   or .preparation.checkpoint_repository!="nvidia/Qwen4-35B-A3B-FP4-Local"
   or (.core.companions|map(.name)|any(startswith("deployments/gb202-tp1-pool/"))|not)
then error("unexpected Flare deployment or signature")
else {core:(.core|del(.path,.companions)),companion_files:(.core.companions|length),
      bytes:(.core.bytes+(.core.companions|map(.bytes)|add)),
      preparation:(.preparation|{recipe,checkpoint_repository,checkpoint_revision,reproduction_args}),
      contract:(.contract|{max_active,prefill_chunk_size,max_sequence_tokens,
                 speculative_proposal_source,speculative_token_capacity})} end
