package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func fixture(path string, m map[string]tensor, data string) {
	raw, err := json.Marshal(m)
	check(err)
	var buf bytes.Buffer
	check(binary.Write(&buf, binary.LittleEndian, uint64(len(raw))))
	buf.Write(raw)
	buf.WriteString(data)
	check(os.WriteFile(path, buf.Bytes(), 0600))
}
func TestCoverage(t *testing.T) {
	d := t.TempDir()
	file := filepath.Join(d, "graph")
	weights := filepath.Join(d, "weights")
	check(os.Mkdir(weights, 0700))
	fields := map[string]tensor{"p_body_layers_2_b": {"BF16", []int64{1}, []int64{0, 2}}, "p_body_layers_2_a": {"F32", []int64{1}, []int64{2, 6}}}
	fixture(file, fields, "efabcd")
	shard := func(s string) {
		n := int64(len(s))
		fixture(filepath.Join(weights, "layer-002.safetensors"), map[string]tensor{"flare.payload": {"U8", []int64{n}, []int64{0, n}}}, s)
	}
	shard("abcdef")
	if audit(file, weights)["matched_bytes"] != int64(6) {
		t.Fatal("wrong size")
	}
	reject := func(name string) {
		t.Helper()
		defer func() {
			if recover() == nil {
				t.Errorf("accepted %s", name)
			}
		}()
		audit(file, weights)
	}
	for _, v := range []string{"abcdeF", "efabcd", "abcdefg", "abcde"} {
		shard(v)
		reject(v)
	}
	shard("abcdef")
	fields["p_body_layers_2_a"] = tensor{"F32", []int64{1}, []int64{1, 5}}
	fixture(file, fields, "efabcd")
	reject("overlap")
}
