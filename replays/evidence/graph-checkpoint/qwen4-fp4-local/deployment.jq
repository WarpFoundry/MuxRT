def kv_layout:
  .contract.model_contract.cache as $cache |
  [.ranks[0].memory_map.buffers[] | select(.name|startswith("cache."))] as $buffers |
  if ($buffers|length)!=30 or $cache.page_tokens!=64 or (.ranks|length)!=1
  then error("unexpected cache geometry") else
    [range(3;40;4) as $layer | ["main_k","main_v","compressed_k"][] as $type |
      ("cache.\($layer).\($type)_cache") as $name |
      [$buffers[] | select(.name==$name)] as $buf |
      [$cache.regions[]|select(.storage.buffer==$name)] as $regs |
      ($type=="compressed_k") as $selector |
      (if $selector then 4096 else 32768 end) as $bytes |
      if ($buf|length)!=1 or ($regs|length)!=1 or
         $buf[0].dtype!=(if $selector then "bfloat16" else "float8_e4m3fn" end) or
         $buf[0].shape[1:]!=(if $selector then [16,128] else [64,2,256] end) or
         $buf[0].shape[0]<=0 or $buf[0].nbytes!=($bytes*$buf[0].shape[0]) or
         $regs[0].storage.stride!=$bytes or $regs[0].storage.nbytes!=$bytes or
         $regs[0].tokens_per_record!=(if $selector then 4 else 1 end)
      then error("unexpected KV contract for \($name)") else
        {role:$type,layer:$layer,dtype:$buf[0].dtype,page_shape:$buf[0].shape[1:],page_bytes:$bytes}
      end] | group_by(.role) |
    map(.[0] + {layers:map(.layer)} | del(.layer))
  end;

def outputs:
  [.ranks[0].memory_map.buffers[] | select(.name=="completion_records" or .name=="completion_logprobs") |
   {name,dtype,shape,nbytes,strides,reference}] | sort_by(.name);

if .core.signatures_verified!=true or .core.publisher.namespace!="nvidia"
   or .ranks[0].max_active!=4 or .contract.speculative_token_capacity!=8
   or (outputs | map([.name,.dtype,.shape,.nbytes,.strides,.reference.allocation])) != [
     ["completion_logprobs","int32",[2,4,8,258],66048,[8256,2064,258,1],"device-33"],
     ["completion_records","int64",[2,4,24],1536,[96,24,1],"device-33"]]
   or .core.publisher.development!=false
   or .core.publisher.fingerprint!="52e4c188fa5bb630f1b78711d416b7ea2ad91fdbc8f6f10abf873682e2e58fa6"
   or .core.core_id!="aaf7fd03b0ad91e2924ac143bc11fe2c59316dddb8343b805b13e78932070968"
   or .core.tensor_parallel!=1 or (.core.companions|length)!=22
   or .preparation.checkpoint_repository!="nvidia/Qwen4-35B-A3B-FP4-Local"
   or (.core.companions|map(.name)|any(startswith("deployments/gb202-tp1-pool/"))|not)
then error("unexpected Flare deployment or signature")
else {output_buffers:outputs,kv_layout:kv_layout,core:(.core|del(.path,.companions)),companion_files:(.core.companions|length),
      bytes:(.core.bytes+(.core.companions|map(.bytes)|add)),
      preparation:(.preparation|{recipe,checkpoint_repository,checkpoint_revision,reproduction_args}),
      contract:({max_active:.ranks[0].max_active}+(.contract|{prefill_chunk_size,max_sequence_tokens,
                 speculative_proposal_source,speculative_token_capacity}))} end
