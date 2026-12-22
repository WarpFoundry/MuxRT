package main

import (
	"fmt"
	"net/http"
	"net/http/httptest"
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
