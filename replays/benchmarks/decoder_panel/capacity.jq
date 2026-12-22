# Read NUL-separated process arguments with jq -Rs. Keep only public limits.
split("\u0000") as $args |
def option($key):
    [range($args|length) as $i | $args[$i] |
     if .==$key then $args[$i+1]
     elif startswith($key+"=") then ltrimstr($key+"=")
     else empty end] |
    if length==1 then .[0] else error("missing or duplicate "+$key) end;
if option("--max-concurrency")!="1" or option("--kv-cache-limit")!="1024" or
   option("--kv-cache-extend")!="off" or option("--mtp-draft-tokens")!="0" or
   option("--prefix-cache-memory")!="0" or option("--prefix-cache-disk-limit")!="0"
then error("peer settings differ from single-session replay") else
    {max_concurrency:1,kv_limit:1024,kv_extend:false,draft_tokens:0,prefix_memory:0,prefix_disk:0}
end
