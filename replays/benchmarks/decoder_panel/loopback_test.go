package main

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
)

func TestSSE(t *testing.T) {
	const id = "data: {\"choices\":[{\"logprobs\":{\"top_logprobs\":[{\"token_id:0\":-1.25}],\"token_logprobs\":[-1.25],\"tokens\":[\"token_id:0\"]}}]}\n\n"
	const usage = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":2,\"completion_tokens\":1}}\n\n"
	const done = "data: [DONE]\n\n"
	for name, body := range map[string]string{
		"tie":            strings.Replace(id, "token_id:0", "token_id:1", 1) + usage + done,
		"non greedy":     strings.Replace(id, "-1.25", "-0.25", 1) + usage + done,
		"missing top":    strings.Replace(id, "top_logprobs", "other", 1) + usage + done,
		"null score":     strings.Replace(id, "-1.25", "null", 1) + usage + done,
		"positive score": strings.Replace(id, "-1.25", "1.25", 1) + usage + done,
		"missing score":  strings.Replace(id, "token_logprobs", "other", 1) + usage + done,
		"valid":          id + usage + done, "truncated": id + usage, "no usage": id + done,
		"extra": id + id + usage + done, "wrong order": usage + id + done,
		"coalesced": "data: {\"choices\":[{\"logprobs\":{\"tokens\":[\"token_id:0\",\"token_id:1\"]}}]}\n\n" + usage + done,
	} {
		t.Run(name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { fmt.Fprint(w, body) }))
			defer server.Close()
			defer func() {
				if caught := recover(); (caught == nil) != (name == "valid" || name == "tie") {
					t.Fatalf("unexpected response outcome %v", caught)
				}
			}()
			got := run(server.URL, []uint32{2, 3}, 1)
			if (len(got.Ties) == 1) != (name == "tie") {
				t.Error("wrong tie marker")
			}
			if len(got.IDs) != 1 || got.IDs[0] != 0 || len(got.Times) != 1 || len(got.Scores) != 1 || got.Scores[0] != -1.25 {
				t.Error("wrong response")
			}
		})
	}
}

func TestClamps(t *testing.T) {
	for _, mode := range []string{"ok", "missing", "duplicate", "invalid"} {
		t.Run(mode, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				for i, field := range []string{"temperature", "top_k", "top_p"} {
					if mode == "missing" && i == 1 {
						continue
					}
					line := fmt.Sprintf("flare_sampling_parameter_clamped_total{parameter=%q} %d\n", field, i)
					if mode == "invalid" {
						line = strings.Replace(line, "} ", "} -", 1)
					}
					fmt.Fprint(w, line)
					if mode == "duplicate" {
						fmt.Fprint(w, line)
					}
				}
			}))
			defer server.Close()
			defer func() {
				if (recover() == nil) != (mode == "ok") {
					t.Error("unexpected metrics outcome")
				}
			}()
			if samplingClamps(server.URL) != [3]uint64{0, 1, 2} {
				t.Error("wrong counter order")
			}
		})
	}
}

func TestByteDecoder(t *testing.T) {
	path := t.TempDir() + "/tokenizer.json"
	check(os.WriteFile(path, []byte(`{"decoder":{"type":"ByteLevel"},"model":{"type":"BPE","vocab":{"ĠAĊ":1,"ä½":2,"ł":3}}}`), 0600))
	v, hash := loadVocab(path)
	var pending string
	if len(hash) != 64 || v.push(&pending, 1, false) != " A\n" || v.push(&pending, 2, false) != "" || v.push(&pending, 3, true) != "你" || pending != "" {
		t.Fatal("incorrect byte alphabet or cross-token decoding")
	}
	defer func() {
		if recover() == nil {
			t.Fatal("accepted unknown token")
		}
	}()
	v.push(&pending, 4, true)
}

func TestAddedTokens(t *testing.T) {
	path := t.TempDir() + "/tokenizer.json"
	write := func(added string) {
		check(os.WriteFile(path, []byte(`{"decoder":{"type":"ByteLevel"},"model":{"type":"BPE","vocab":{"A":1}},"added_tokens":[`+added+`]}`), 0600))
	}
	write(`{"id":2,"content":"<|endoftext|>","special":true},{"id":3,"content":"测试"},{"id":4,"content":"<|im_start|>","special":true}`)
	v, _ := loadVocab(path)
	var pending string
	if v.push(&pending, 2, false) != "" || v.push(&pending, 3, false) != "测试" ||
		v.push(&pending, 4, true) != "<|im_start|>" {
		t.Fatal("incorrect added token rendering")
	}
	for _, invalid := range []string{`{"id":1,"content":"B"}`, `{"content":"A"}`, `{"id":4,"content":""}`} {
		t.Run(invalid, func(t *testing.T) {
			write(invalid)
			defer func() {
				if recover() == nil {
					t.Fatal("accepted invalid added token")
				}
			}()
			loadVocab(path)
		})
	}
}

func TestVerifiedText(t *testing.T) {
	const stream = `data: {"choices":[{"text":"","logprobs":{"top_logprobs":[{"token_id:0":-1}],"token_logprobs":[-1],"tokens":["token_id:0"]}}]}

data: {"choices":[{"text":"x"}]}

data: {"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1,"prompt_tokens_details":{"cached_tokens":0}}}

data: [DONE]

`
	for name, body := range map[string]string{
		"valid":   stream,
		"changed": strings.Replace(stream, `"x"`, `"y"`, 1),
		"missing": strings.Replace(stream, `"x"`, `""`, 1),
		"cached":  strings.Replace(stream, `"cached_tokens":0`, `"cached_tokens":1`, 1),
		"unknown": strings.Replace(stream, "cached_tokens", "other", 1),
	} {
		t.Run(name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { fmt.Fprint(w, body) }))
			defer server.Close()
			defer func() {
				if (recover() == nil) != (name == "valid") {
					t.Fatal("unexpected text verification result")
				}
			}()
			request(server.URL, []uint32{1}, 1, byteVocab{0: "x"})
		})
	}
}

func TestCrossOrder(t *testing.T) {
	for _, count := range []int{1, 2, 3, 384} {
		calls := 0
		previous := -1
		crossOrder(count, func(i, arm int, reverse, first bool) {
			pos := calls / 2
			expected := pos
			if pos >= count {
				expected = 2*count - 1 - pos
			}
			if i != expected || reverse != (pos >= count) || first != (calls%2 == 0) || arm < 0 || arm > 1 {
				t.Fatalf("bad visit %d of %d", calls, 4*count)
			}
			if !first && arm == previous {
				t.Fatal("visited the same deployment twice")
			}
			if first && (arm == i%2) == reverse {
				t.Fatal("starting deployment did not alternate")
			}
			previous = arm
			calls++
		})
		if calls != count*4 {
			t.Fatalf("got %d calls for %d questions", calls, count)
		}
	}
}
