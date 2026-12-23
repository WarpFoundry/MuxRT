// Serial BF16 reference capture. Bind only to the local OpenAI-compatible peer.
// Do not use HTTP vs JSONL numbers as a service-level speedup.
package main

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"slices"
	"strings"
	"time"
)

func must(err error) {
	if err != nil {
		panic(err)
	}
}
func read(path string, v any) string {
	b, e := os.ReadFile(path)
	must(e)
	must(json.Unmarshal(b, v))
	return fmt.Sprintf("%x", sha256.Sum256(b))
}

var client = http.Client{Timeout: 120 * time.Second, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }, Transport: &http.Transport{MaxConnsPerHost: 1}}

type record struct {
	Length int     `json:"length"`
	IDs    []int   `json:"ids"`
	Times  []int64 `json:"arrival_ns"`
}

func generate(prompt []int, n int) record {
	b, e := json.Marshal(map[string]any{"model": "reference", "prompt": prompt, "max_tokens": n, "stream": true, "temperature": 0, "top_k": 1, "ignore_eos": true, "return_token_ids": true, "add_special_tokens": false})
	must(e)
	now := time.Now()
	r, e := client.Post("http://127.0.0.1:18879/v1/completions", "application/json", bytes.NewReader(b))
	must(e)
	defer r.Body.Close()
	s := bufio.NewScanner(r.Body)
	out := record{Length: len(prompt)}
	done, verified := false, false
	for s.Scan() {
		t := time.Since(now).Nanoseconds()
		line := s.Text()
		if r.StatusCode != 200 {
			panic(line)
		}
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		data := line[6:]
		if data == "[DONE]" {
			done = true
			break
		}
		var msg struct {
			Choices []struct {
				IDs    []int `json:"token_ids"`
				Prompt []int `json:"prompt_token_ids"`
			}
		}
		must(json.Unmarshal([]byte(data), &msg))
		if len(msg.Choices) != 1 {
			panic(line)
		}
		c := msg.Choices[0]
		if len(c.Prompt) > 0 {
			if !slices.Equal(c.Prompt, prompt) {
				panic("prompt changed")
			}
			verified = true
		}
		if len(c.IDs) > 1 {
			panic("coalesced tokens")
		}
		for _, id := range c.IDs {
			out.IDs = append(out.IDs, id)
			out.Times = append(out.Times, t)
		}
	}
	must(s.Err())
	if !done || !verified || len(out.IDs) != n {
		panic(fmt.Sprintf("missing SSE data or prompt verification %v %v %v", done, verified, len(out.IDs)))
	}
	return out
}
func main() {
	var panel struct {
		Rows []struct {
			ID     int
			Tokens []int
			Answer string
		}
		Letters map[string]int
	}
	var inputs struct {
		Samples []struct {
			Prompt []int
			Warmup bool
		}
	}
	sha := read(os.Args[1], &panel)
	timing := read(os.Args[2], &inputs)
	if len(panel.Rows) != 384 || len(inputs.Samples) != 30 {
		panic("panel size")
	}
	var runs [][]record
	answers := make([]int, len(panel.Rows))
	correct := 0
	for pass := 0; pass < 2; pass++ {
		var run []record
		for i, s := range inputs.Samples {
			if s.Warmup != (i < 6) || len(s.Prompt) != []int{16, 128, 512}[i%3] {
				panic("timing order")
			}
			x := generate(s.Prompt, 16)
			if pass == 1 && !slices.Equal(runs[0][i].IDs, x.IDs) {
				panic("timing choices changed")
			}
			run = append(run, x)
		}
		runs = append(runs, run)
		for i := range panel.Rows {
			j := i
			if pass == 1 {
				j = len(panel.Rows) - 1 - i
			}
			row := panel.Rows[j]
			id := generate(row.Tokens, 1).IDs[0]
			if pass == 0 {
				answers[j] = id
				gold, ok := panel.Letters[row.Answer]
				if !ok {
					panic("bad answer")
				}
				if id == gold {
					correct++
				}
			} else if id != answers[j] {
				panic("quality changed")
			}
		}
	}
	must(json.NewEncoder(os.Stdout).Encode(map[string]any{"panel_sha256": sha, "timing_sha256": timing, "runs": runs, "answers": answers, "correct": correct}))
}
