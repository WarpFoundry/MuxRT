// A serial loopback probe. Local HTTP framing measures an adapter, not a public API.
package main

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

type object = map[string]any

func check(err error) {
	if err != nil {
		panic(err)
	}
}

func require(ok bool, msg string) {
	if !ok {
		panic(msg)
	}
}

func pack(v any) []byte {
	p, e := json.Marshal(v)
	check(e)
	return p
}

func read(path string, v any) string {
	p, e := os.ReadFile(path)
	check(e)
	check(json.Unmarshal(p, v))
	return fmt.Sprintf("%x", sha256.Sum256(p))
}

func local(host, deploy, name string) (string, func()) {
	child := exec.Command(host, "run", deploy)
	child.Stderr = os.Stderr
	in, e := child.StdinPipe()
	check(e)
	out, e := child.StdoutPipe()
	check(e)
	check(child.Start())
	decoder := json.NewDecoder(out)
	var mu sync.Mutex
	serial := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		var q struct {
			Prompt []uint32
			N      int `json:"max_tokens"`
		}
		check(json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&q))
		require(q.N == 1 || q.N == 16, "unexpected length")
		serial++
		id := strconv.Itoa(serial)
		check(json.NewEncoder(in).Encode(object{"id": id, "model": name, "task": "generate", "input": object{"input_ids": q.Prompt, "max_new_tokens": q.N, "stream": true, "return_logprobs": true, "top_k": 1, "temperature": 0}}))
		w.Header().Set("Content-Type", "text/event-stream")
		send := func(data any) {
			_, err := fmt.Fprintf(w, "data: %s\n\n", pack(data))
			check(err)
			w.(http.Flusher).Flush()
		}
		ids := []uint32{}
		scores := []float64{}
		for i := 0; i < q.N; i++ {
			var msg struct {
				ID    string
				Delta *struct {
					Index *int
					Token *uint32  `json:"token_id"`
					Score *float64 `json:"token_logprob"`
				}
				Ok *struct {
					IDs    []uint32   `json:"token_ids"`
					Scores []*float64 `json:"token_logprobs"`
				}
				Error any
			}
			check(decoder.Decode(&msg))
			require(msg.ID == id && msg.Error == nil, fmt.Sprint("decoder error ", msg.Error))
			if i+1 == q.N {
				require(msg.Ok != nil && len(msg.Ok.IDs) == q.N && slices.Equal(ids, msg.Ok.IDs[:i]), "inconsistent final reply")
				ids = msg.Ok.IDs
				require(len(msg.Ok.Scores) == q.N, "missing final scores")
				for j, v := range msg.Ok.Scores {
					require(v != nil && *v <= 0 && (j == i || *v == scores[j]), "inconsistent token score")
				}
				scores = append(scores, *msg.Ok.Scores[i])
			} else {
				require(msg.Delta != nil && msg.Delta.Index != nil && *msg.Delta.Index == i && msg.Delta.Token != nil, "missing delta")
				ids = append(ids, *msg.Delta.Token)
				require(msg.Delta.Score != nil && *msg.Delta.Score <= 0, "missing or positive token score")
				scores = append(scores, *msg.Delta.Score)
			}
			send(object{"choices": []object{{"index": 0, "logprobs": object{"tokens": []string{fmt.Sprintf("token_id:%d", ids[i])}, "token_logprobs": []float64{scores[i]}, "top_logprobs": []object{{fmt.Sprintf("token_id:%d", ids[i]): scores[i]}}}}}})
		}
		send(object{"choices": []object{}, "usage": object{"prompt_tokens": len(q.Prompt), "completion_tokens": q.N}})
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	return server.URL, func() { server.Close(); in.Close(); check(child.Wait()) }
}

type sample struct {
	IDs    []uint32  `json:"ids"`
	Times  []int64   `json:"arrival_ns"`
	Scores []float64 `json:"token_logprobs"`
	Ties   []int     `json:"tied_positions,omitempty"`
}

var client = http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }, Timeout: 90 * time.Second, Transport: &http.Transport{MaxConnsPerHost: 1}}

func run(url string, p []uint32, n int) sample {
	data := pack(object{"model": "reference", "prompt": p, "temperature": 1, "top_k": 1, "top_p": 1, "max_tokens": n, "ignore_eos": true, "stream": true, "logprobs": 1, "return_tokens_as_token_ids": true, "stream_options": object{"include_usage": true}})
	start := time.Now()
	res, e := client.Post(url+"/v1/completions", "application/json", bytes.NewReader(data))
	check(e)
	defer res.Body.Close()
	if res.StatusCode != 200 {
		err, _ := io.ReadAll(io.LimitReader(res.Body, 4096))
		panic(string(err))
	}
	s := bufio.NewScanner(res.Body)
	var result sample
	done, usage := false, false
	for s.Scan() {
		t := time.Since(start).Nanoseconds()
		line := s.Text()
		if line == "" || strings.HasPrefix(line, ":") {
			continue
		}
		payload, ok := strings.CutPrefix(line, "data:")
		require(ok && !done, "invalid SSE framing")
		payload = strings.TrimSpace(payload)
		if payload == "[DONE]" {
			done = true
			continue
		}
		var event struct {
			Choices []struct {
				Logprobs *struct {
					Tokens []string
					Top    []map[string]*float64 `json:"top_logprobs"`
					Scores []*float64            `json:"token_logprobs"`
				}
			}
			Usage *struct {
				Prompt int `json:"prompt_tokens"`
				Count  int `json:"completion_tokens"`
			}
			Error any
		}
		check(json.Unmarshal([]byte(payload), &event))
		require(event.Error == nil && len(event.Choices) <= 1, "bad completion")
		if len(event.Choices) == 1 && event.Choices[0].Logprobs != nil {
			tokens := event.Choices[0].Logprobs.Tokens
			scores := event.Choices[0].Logprobs.Scores
			require(len(scores) == 1 && scores[0] != nil && *scores[0] <= 0, "missing or invalid token log probability")
			result.Scores = append(result.Scores, *scores[0])
			require(!usage && len(tokens) == 1, "expected one ID per event")
			top := event.Choices[0].Logprobs.Top
			require(len(top) == 1 && len(top[0]) > 0, "missing top score")
			for _, v := range top[0] {
				require(v != nil && *v <= *scores[0], "non-greedy token selected")
			}
			maximum := -1.0e300
			for _, v := range top[0] {
				if *v > maximum {
					maximum = *v
				}
			}
			require(maximum == *scores[0], "selected score differs from top score")
			if v, ok := top[0][tokens[0]]; ok {
				require(*v == maximum, "inconsistent winner score")
			} else {
				result.Ties = append(result.Ties, len(result.IDs))
			}
			raw, ok := strings.CutPrefix(tokens[0], "token_id:")
			require(ok, "missing ID prefix")
			id, e := strconv.ParseUint(raw, 10, 32)
			check(e)
			result.IDs = append(result.IDs, uint32(id))
			result.Times = append(result.Times, t)
		}
		if u := event.Usage; u != nil {
			require(!usage && len(result.IDs) == n && u.Prompt == len(p) && u.Count == n, "invalid usage")
			usage = true
		}
	}
	check(s.Err())
	require(done && usage && len(result.IDs) == n, "incomplete response")
	return result
}

// A recipe can silently clamp the requested top-k or temperature to its
// minimum. Check the independent server before and after each full panel.
func samplingClamps(url string) [3]uint64 {
	res, err := client.Get(url + "/metrics")
	check(err)
	defer res.Body.Close()
	require(res.StatusCode == 200, "peer metrics unavailable")
	scanner := bufio.NewScanner(res.Body)
	var count [3]uint64
	found := [3]bool{}
	for scanner.Scan() {
		for i, field := range []string{"temperature", "top_k", "top_p"} {
			if raw, ok := strings.CutPrefix(scanner.Text(), `flare_sampling_parameter_clamped_total{parameter="`+field+`"} `); ok {
				require(!found[i], "duplicate sampling metric")
				count[i], err = strconv.ParseUint(raw, 10, 64)
				check(err)
				found[i] = true
			}
		}
	}
	check(scanner.Err())
	require(found == [3]bool{true, true, true}, "missing sampling metric")
	return count
}

func main() {
	a := os.Args
	require(len(a) == 7, "HOST DEPLOY MODEL PORT_OR_self PANEL timing|quality")
	first, closeFirst := local(a[1], a[2], a[3])
	defer closeFirst()
	var second string
	var before, after [3]uint64
	if a[4] == "self" {
		var closeSecond func()
		second, closeSecond = local(a[1], a[2], a[3])
		defer closeSecond()
	} else {
		port, e := strconv.ParseUint(a[4], 10, 16)
		check(e)
		second = fmt.Sprintf("http://127.0.0.1:%d", port)
		before = samplingClamps(second)
	}
	var panel struct {
		Samples []struct {
			Prompt []uint32
			Warmup bool
		}
		Rows []struct {
			Tokens  []uint32
			ID      int
			Answer  string
			Choices int
		}
		Letters map[string]uint32
	}
	sha := read(a[5], &panel)
	rows := []object{}
	pair := func(i int, p []uint32, n int) (sample, sample) {
		if i%2 == 0 {
			return run(first, p, n), run(second, p, n)
		}
		b := run(second, p, n)
		return run(first, p, n), b
	}
	switch a[6] {
	case "timing":
		require(len(panel.Samples) == 30, "incomplete panel")
		for i, q := range panel.Samples {
			require(q.Warmup == (i < 6) && len(q.Prompt) == []int{16, 128, 512}[i%3], "wrong sample order")
			x, y := pair(i, q.Prompt, 16)
			rows = append(rows, object{"case": i, "length": len(q.Prompt), "warmup": q.Warmup, "local_first": i%2 == 0, "local": x, "peer": y})
		}
	case "quality":
		require(len(panel.Rows) == 384, "incomplete questions")
		for i, q := range panel.Rows {
			answer, ok := panel.Letters[q.Answer]
			require(ok && len(q.Tokens) > 0 && len(q.Answer) == 1 && q.Answer[0] >= 65 && int(q.Answer[0])-65 < q.Choices, "bad question")
			x, y := pair(i, q.Tokens, 1)
			rows = append(rows, object{"id": q.ID, "local": x.IDs[0], "peer": y.IDs[0], "local_logprob": x.Scores[0], "peer_logprob": y.Scores[0], "peer_tie": len(y.Ties) > 0, "answer": answer})
		}
		changes := 0
		for i := len(rows) - 1; i >= 0; i-- {
			x, y := pair(i+1, panel.Rows[i].Tokens, 1)
			if rows[i]["local"] != x.IDs[0] || rows[i]["peer"] != y.IDs[0] {
				fmt.Fprintf(os.Stderr, "question %v local %v -> %v peer %v -> %v\n", rows[i]["id"], rows[i]["local"], x.IDs[0], rows[i]["peer"], y.IDs[0])
				changes++
			}
		}
		require(changes == 0, fmt.Sprintf("unstable answers on %d questions", changes))
	default:
		panic("unknown mode")
	}
	if a[4] != "self" {
		after = samplingClamps(second)
		require(after == before, "sampling parameters clamped or peer restarted")
	}
	check(json.NewEncoder(os.Stdout).Encode(object{"greedy_verified": true, "clamps_before": before, "clamps_after": after, "panel_sha256": sha, "peer": a[4], "mode": a[6], "samples": rows}))
}
