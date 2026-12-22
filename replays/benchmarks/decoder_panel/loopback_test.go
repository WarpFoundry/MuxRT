package main

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestSSE(t *testing.T) {
	const id = "data: {\"choices\":[{\"logprobs\":{\"tokens\":[\"token_id:0\"]}}]}\n\n"
	const usage = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":2,\"completion_tokens\":1}}\n\n"
	const done = "data: [DONE]\n\n"
	for name, body := range map[string]string{
		"valid": id + usage + done, "truncated": id + usage, "no usage": id + done,
		"extra": id + id + usage + done, "wrong order": usage + id + done,
		"coalesced": "data: {\"choices\":[{\"logprobs\":{\"tokens\":[\"token_id:0\",\"token_id:1\"]}}]}\n\n" + usage + done,
	} {
		t.Run(name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { fmt.Fprint(w, body) }))
			defer server.Close()
			defer func() {
				if caught := recover(); (caught == nil) != (name == "valid") {
					t.Fatalf("unexpected response outcome %v", caught)
				}
			}()
			got := run(server.URL, []uint32{2, 3}, 1)
			if len(got.IDs) != 1 || got.IDs[0] != 0 || len(got.Times) != 1 {
				t.Error("wrong response")
			}
		})
	}
}
