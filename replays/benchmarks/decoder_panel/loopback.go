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
	"unicode/utf8"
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

// The paired client can verify both streamed texts against a ByteLevel
// vocabulary. Added pieces are literal UTF-8, outside the ByteLevel alphabet.
type byteVocab map[uint32]string

func loadVocab(path string) (byteVocab, string) {
	var t struct {
		Decoder struct{ Type string }
		Added   []struct {
			ID      *uint32
			Content string
			Special bool
		} `json:"added_tokens"`
		Model struct {
			Type  string
			Vocab map[string]uint32
		}
	}
	digest := read(path, &t)
	require(t.Model.Type == "BPE" && t.Decoder.Type == "ByteLevel" && len(t.Model.Vocab) > 0, "expected ByteLevel BPE")
	// Invert the reversible byte-to-unicode alphabet used by ByteLevel BPE.
	alphabet := map[rune]byte{}
	next := rune(256)
	for i := 0; i < 256; i++ {
		r := rune(i)
		if i < 33 || (i > 126 && i < 161) || i == 173 {
			r = next
			next++
		}
		alphabet[r] = byte(i)
	}
	vocab := byteVocab{}
	for piece, id := range t.Model.Vocab {
		var raw []byte
		for _, r := range piece {
			b, ok := alphabet[r]
			require(ok, "invalid ByteLevel symbol")
			raw = append(raw, b)
		}
		_, exists := vocab[id]
		require(len(raw) > 0 && !exists, "empty or duplicate vocabulary entry")
		vocab[id] = string(raw)
	}
	for _, item := range t.Added {
		require(item.ID != nil && item.Content != "", "invalid added token")
		piece := item.Content
		// The reference omits the end marker from text even with ignore_eos.
		// Keep the ID, score and timestamp in the measured stream.
		if item.Special && piece == "<|endoftext|>" {
			piece = ""
		}
		prev, exists := vocab[*item.ID]
		require(!exists || prev == piece, "conflicting token ID")
		vocab[*item.ID] = piece
	}
	return vocab, digest
}

// Hold an incomplete UTF-8 sequence across token boundaries.
func (v byteVocab) push(pending *string, id uint32, last bool) string {
	piece, ok := v[id]
	require(ok, "unknown token")
	s := *pending + piece
	var text strings.Builder
	for len(s) > 0 && (last || utf8.FullRuneInString(s)) {
		r, n := utf8.DecodeRuneInString(s)
		text.WriteRune(r)
		s = s[n:]
	}
	*pending = s
	return text.String()
}

func local(host, deploy, name string, vocab byteVocab, chunk int) (string, func()) {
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
		input := object{"input_ids": q.Prompt, "max_new_tokens": q.N, "stream": true, "return_logprobs": true, "top_k": 1, "temperature": 0}
		if chunk > 0 {
			input["prefill_chunk"] = chunk
		}
		check(json.NewEncoder(in).Encode(object{"id": id, "model": name, "task": "generate", "input": input}))
		w.Header().Set("Content-Type", "text/event-stream")
		send := func(data any) {
			_, err := fmt.Fprintf(w, "data: %s\n\n", pack(data))
			check(err)
			w.(http.Flusher).Flush()
		}
		var pending string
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
			choice := object{"index": 0, "logprobs": object{"tokens": []string{fmt.Sprintf("token_id:%d", ids[i])}, "token_logprobs": []float64{scores[i]}, "top_logprobs": []object{{fmt.Sprintf("token_id:%d", ids[i]): scores[i]}}}}
			if vocab != nil {
				choice["text"] = ""
			}
			send(object{"choices": []object{choice}})
			if vocab != nil {
				if piece := vocab.push(&pending, ids[i], i+1 == q.N); piece != "" {
					send(object{"choices": []object{{"index": 0, "text": piece, "logprobs": nil}}})
				}
			}
		}
		if vocab != nil {
			send(object{"choices": []object{{"index": 0, "text": "", "logprobs": nil, "finish_reason": "length"}}})
		}
		send(object{"choices": []object{}, "usage": object{"prompt_tokens": len(q.Prompt), "completion_tokens": q.N, "prompt_tokens_details": object{"cached_tokens": 0}}})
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

func run(url string, p []uint32, n int) sample { return request(url, p, n, nil) }
func request(url string, p []uint32, n int, vocab byteVocab) sample {
	var text strings.Builder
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
				Text     *string
				Logprobs *struct {
					Tokens []string
					Top    []map[string]*float64 `json:"top_logprobs"`
					Scores []*float64            `json:"token_logprobs"`
				}
			}
			Usage *struct {
				Prompt  int `json:"prompt_tokens"`
				Count   int `json:"completion_tokens"`
				Details *struct {
					Cached *int `json:"cached_tokens"`
				} `json:"prompt_tokens_details"`
			}
			Error any
		}
		check(json.Unmarshal([]byte(payload), &event))
		require(event.Error == nil && len(event.Choices) <= 1, "bad completion")
		if vocab != nil && len(event.Choices) == 1 {
			c := event.Choices[0]
			require(c.Text != nil || c.Logprobs == nil, "missing streamed text")
			if c.Text != nil {
				text.WriteString(*c.Text)
			}
		}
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
			if vocab != nil {
				require(u.Details != nil && u.Details.Cached != nil && *u.Details.Cached == 0, "missing or nonzero cached token count")
			}
			require(!usage && len(result.IDs) == n && u.Prompt == len(p) && u.Count == n, "invalid usage")
			usage = true
		}
	}
	check(s.Err())
	require(done && usage && len(result.IDs) == n, "incomplete response")
	if vocab != nil {
		var expected strings.Builder
		var pending string
		for i, id := range result.IDs {
			expected.WriteString(vocab.push(&pending, id, i+1 == n))
		}
		require(expected.String() == text.String(), fmt.Sprintf("text mismatch for %v: %q vs %q", result.IDs, text.String(), expected.String()))
	}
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

// Visit every question in both directions, switching which deployment
// goes first. Each arm gets an independent peer request. Keep this serial
// so the peer still sees a single request and no speculative work.
func crossOrder(count int, visit func(index, arm int, reverse, localFirst bool)) {
	for pass := 0; pass < 2; pass++ {
		for pos := 0; pos < count; pos++ {
			index := pos
			if pass == 1 {
				index = count - 1 - pos
			}
			for turn := 0; turn < 2; turn++ {
				arm := (index + turn + pass) % 2
				visit(index, arm, pass == 1, turn == 0)
			}
		}
	}
}

func main() {
	a := os.Args
	if len(a) >= 7 && a[6] == "cross" {
		require(len(a) == 10 && a[4] != "self" && a[2] != a[8], "HOST DEPLOY MODEL PORT PANEL cross TOKENIZER SECOND_DEPLOY SECOND_MODEL")
	} else {
		require(len(a) == 7 || len(a) == 8 || len(a) == 9 && a[4] == "self" && a[6] == "timing", "HOST DEPLOY MODEL PORT_OR_self PANEL timing|quality [tokenizer.json [SELF_TIMING_CHUNK]]")
	}
	var vocab byteVocab
	var digest string
	if len(a) >= 8 {
		vocab, digest = loadVocab(a[7])
	}
	var chunk int
	if len(a) == 9 {
		n, err := strconv.ParseUint(a[8], 10, 31)
		check(err)
		require(n > 0, "invalid prefill chunk")
		chunk = int(n)
	}
	first, closeFirst := local(a[1], a[2], a[3], vocab, 0)
	defer closeFirst()
	var second string
	var before, after [3]uint64
	if a[4] == "self" {
		var closeSecond func()
		second, closeSecond = local(a[1], a[2], a[3], vocab, chunk)
		defer closeSecond()
	} else {
		port, e := strconv.ParseUint(a[4], 10, 16)
		check(e)
		second = fmt.Sprintf("http://127.0.0.1:%d", port)
		before = samplingClamps(second)
	}
	var panel struct {
		Tokenizer string
		Source    map[string]string `json:"local_source_sha256"`
		Samples   []struct {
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
	if vocab != nil {
		expected := panel.Tokenizer
		if a[6] == "timing" {
			expected = panel.Source["tokenizer.json"]
		}
		require(expected == digest, "tokenizer digest mismatch")
	}
	rows := []object{}
	pair := func(i int, p []uint32, n int) (sample, sample) {
		if i%2 == 0 {
			return request(first, p, n, vocab), request(second, p, n, vocab)
		}
		b := request(second, p, n, vocab)
		return request(first, p, n, vocab), b
	}
	switch a[6] {
	case "timing":
		require(len(panel.Samples) == 30, "incomplete panel")
		for i, q := range panel.Samples {
			require(q.Warmup == (i < 6) && len(q.Prompt) == []int{16, 128, 512}[i%3], "wrong sample order")
			x, y := pair(i, q.Prompt, 16)
			rows = append(rows, object{"case": i, "length": len(q.Prompt), "warmup": q.Warmup, "local_first": i%2 == 0, "local": x, "peer": y})
		}
	case "cross":
		require(len(panel.Rows) == 384, "incomplete questions")
		other, closeOther := local(a[1], a[8], a[9], vocab, 0)
		defer closeOther()
		endpoints := [2]string{first, other}
		crossOrder(len(panel.Rows), func(i, arm int, reverse, localFirst bool) {
			q := panel.Rows[i]
			answer, ok := panel.Letters[q.Answer]
			require(ok && len(q.Tokens) > 0 && len(q.Answer) == 1 && q.Answer[0] >= 65 && int(q.Answer[0])-65 < q.Choices, "bad question")
			var x, y sample
			if localFirst {
				x = request(endpoints[arm], q.Tokens, 1, vocab)
				y = request(second, q.Tokens, 1, vocab)
			} else {
				y = request(second, q.Tokens, 1, vocab)
				x = request(endpoints[arm], q.Tokens, 1, vocab)
			}
			rows = append(rows, object{"id": q.ID, "arm": arm, "reverse": reverse, "local_first": localFirst,
				"local": x.IDs[0], "peer": y.IDs[0], "local_logprob": x.Scores[0], "peer_logprob": y.Scores[0],
				"peer_tie": len(y.Ties) > 0, "answer": answer})
		})
	case "quality", "order", "order-warm":
		require(len(panel.Rows) == 384, "incomplete questions")
		// Diagnostic modes keep the same panel and request order. Never
		// label these captures as release quality results.
		if a[6] == "order-warm" {
			for i, length := range warmLengths() {
				p := make([]uint32, length)
				for j := range p {
					p[j] = uint32(16 + (j+i)%97)
				}
				pair(i, p, 1)
			}
		}
		for i, q := range panel.Rows {
			answer, ok := panel.Letters[q.Answer]
			require(ok && len(q.Tokens) > 0 && len(q.Answer) == 1 && q.Answer[0] >= 65 && int(q.Answer[0])-65 < q.Choices, "bad question")
			x, y := pair(i, q.Tokens, 1)
			rows = append(rows, object{"id": q.ID, "local": x.IDs[0], "peer": y.IDs[0], "local_logprob": x.Scores[0], "peer_logprob": y.Scores[0], "peer_tie": len(y.Ties) > 0, "answer": answer})
		}
		changes := 0
		for i := len(rows) - 1; i >= 0; i-- {
			x, y := pair(i+1, panel.Rows[i].Tokens, 1)
			if a[6] != "quality" {
				rows[i]["reverse"] = object{"local": x.IDs[0], "peer": y.IDs[0],
					"local_logprob": x.Scores[0], "peer_logprob": y.Scores[0], "peer_tie": len(y.Ties) > 0}
			}
			if rows[i]["local"] != x.IDs[0] || rows[i]["peer"] != y.IDs[0] {
				fmt.Fprintf(os.Stderr, "question %v local %v -> %v peer %v -> %v\n", rows[i]["id"], rows[i]["local"], x.IDs[0], rows[i]["peer"], y.IDs[0])
				changes++
			}
		}
		if a[6] == "quality" {
			require(changes == 0, fmt.Sprintf("unstable answers on %d questions", changes))
		}
	default:
		panic("unknown mode")
	}
	if a[4] != "self" {
		after = samplingClamps(second)
		require(after == before, "sampling parameters clamped or peer restarted")
	}
	report := object{"text_tokenizer_sha256": digest, "greedy_verified": true, "clamps_before": before, "clamps_after": after, "panel_sha256": sha, "peer": a[4], "mode": a[6], "samples": rows}
	if chunk > 0 {
		report["self_prefill_chunk"] = chunk
		report["mode"] = "windows"
	}
	check(json.NewEncoder(os.Stdout).Encode(report))
}

func warmLengths() []int {
	var lengths []int
	for i := 0; i < 4; i++ {
		lengths = append(lengths, 513, 768, 1023)
	}
	return lengths
}
