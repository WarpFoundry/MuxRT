// Audit a trusted graph checkpoint against the unquantized, single-rank
// reference payload layout. This program has no runtime or GPU dependencies.
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
)

type tensor struct {
	Dtype   string
	Shape   []int64
	Offsets []int64 `json:"data_offsets"`
}

func check(err error) {
	if err != nil {
		panic(err)
	}
}
func require(ok bool, label string) {
	if !ok {
		panic(label)
	}
}

func header(f *os.File) (map[string]tensor, int64, int64) {
	var n uint64
	check(binary.Read(f, binary.LittleEndian, &n))
	st, err := f.Stat()
	check(err)
	start := int64(n) + 8
	require(n > 0 && n <= 100_000_000 && st.Size() > start, f.Name())
	raw := make([]byte, n)
	_, err = io.ReadFull(f, raw)
	check(err)
	var fields map[string]json.RawMessage
	check(json.Unmarshal(raw, &fields))
	delete(fields, "__metadata__")
	tensors := map[string]tensor{}
	for k, data := range fields {
		var t tensor
		check(json.Unmarshal(data, &t))
		require(len(t.Offsets) == 2 && t.Offsets[0] >= 0 && t.Offsets[1] <= st.Size()-start && t.Offsets[1] > t.Offsets[0], k)
		size := t.Offsets[1] - t.Offsets[0]
		require(t.Shape != nil, k)
		for _, d := range t.Shape {
			require(d > 0 && size%d == 0, k)
			size /= d
		}
		require(size == map[string]int64{"BF16": 2, "F32": 4, "U8": 1}[t.Dtype], k)
		tensors[k] = t
	}
	return tensors, start, st.Size() - start
}

func digest(f *os.File) string {
	_, err := f.Seek(0, 0)
	check(err)
	h := sha256.New()
	_, err = io.Copy(h, f)
	check(err)
	return fmt.Sprintf("%x", h.Sum(nil))
}

var layer = regexp.MustCompile(`^p_body_layers_([0-9]+)_`)

func audit(local, dir string) map[string]any {
	f, err := os.Open(local)
	check(err)
	defer f.Close()
	ts, start, total := header(f)
	groups := map[string][]string{}
	var order []string
	for name, t := range ts {
		require(t.Dtype == "BF16" || t.Dtype == "F32", name)
		shard := "misc.safetensors"
		if match := layer.FindStringSubmatch(name); match != nil {
			id, err := strconv.Atoi(match[1])
			check(err)
			shard = fmt.Sprintf("layer-%03d.safetensors", id)
		}
		groups[shard] = append(groups[shard], name)
		order = append(order, name)
	}
	sort.Slice(order, func(i, j int) bool { return ts[order[i]].Offsets[0] < ts[order[j]].Offsets[0] })
	var end int64
	for _, name := range order {
		t := ts[name]
		require(t.Offsets[0] == end, name)
		end = t.Offsets[1]
	}
	require(end == total, "incomplete graph payload")
	paths, err := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	check(err)
	require(len(paths) == len(groups), "unexpected shard count")
	shards := map[string]string{}
	a, b := make([]byte, 1<<20), make([]byte, 1<<20)
	for _, path := range paths {
		key := filepath.Base(path)
		names := groups[key]
		require(len(names) > 0, key)
		sort.Strings(names)
		peer, err := os.Open(path)
		check(err)
		fields, _, size := header(peer)
		payload := fields["flare.payload"]
		require(len(fields) == 1 && payload.Dtype == "U8" && len(payload.Shape) == 1 && payload.Shape[0] == size, key)
		var used int64
		for _, name := range names {
			t := ts[name]
			_, err = f.Seek(start+t.Offsets[0], 0)
			check(err)
			for left := t.Offsets[1] - t.Offsets[0]; left > 0; {
				n := min(left, int64(len(a)))
				_, err = io.ReadFull(f, a[:n])
				check(err)
				_, err = io.ReadFull(peer, b[:n])
				check(err)
				require(bytes.Equal(a[:n], b[:n]), "weight mismatch: "+name)
				used += n
				left -= n
			}
		}
		require(used == size, "unused payload in "+key)
		shards[key] = digest(peer)
		check(peer.Close())
	}
	return map[string]any{"graph_sha256": digest(f), "shard_sha256": shards, "tensors": len(ts), "matched_bytes": total}
}

func main() {
	require(len(os.Args) == 3, "expected model.safetensors and reference weights directory")
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	check(enc.Encode(audit(os.Args[1], os.Args[2])))
}
