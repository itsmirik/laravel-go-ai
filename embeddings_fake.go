package ai

import (
	"context"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"sync"
	"testing"
)

// fakeDimensions is the size of fake vectors when nothing sets one.
const fakeDimensions = 1536

// EmbeddingsPrompt is an embeddings request a fake received.
type EmbeddingsPrompt struct {
	Inputs     []string
	Dimensions int
	Provider   string
	Model      string
}

// Contains reports whether any input contains text.
func (p EmbeddingsPrompt) Contains(text string) bool {
	return slices.ContainsFunc(p.Inputs, func(input string) bool { return strings.Contains(input, text) })
}

// EmbeddingsFake answers [Embed] in tests and records its requests. Create
// one with [FakeEmbeddings].
type EmbeddingsFake struct {
	mu        sync.Mutex
	responses [][][]float64
	prompts   []EmbeddingsPrompt
}

// FakeEmbeddings makes every [Embed] in ctx's application return the next
// of responses, one vector per input, instead of calling a provider, like
// laravel/ai's Embeddings::fake(). Once they run out, each request gets
// random unit vectors of the requested size.
//
//	embeddings := ai.FakeEmbeddings(app.Context())
//	// ...
//	embeddings.AssertGenerated(t, func(p ai.EmbeddingsPrompt) bool { return p.Contains("Laravel") })
func FakeEmbeddings(ctx context.Context, responses ...[][]float64) *EmbeddingsFake {
	s, err := stateOf(ctx)
	if err != nil {
		panic(err)
	}
	fake := &EmbeddingsFake{responses: responses}
	s.fakes.mu.Lock()
	defer s.fakes.mu.Unlock()
	s.fakes.embeddings = fake

	return fake
}

func (f *fakes) embeddingsFake() *EmbeddingsFake {
	f.mu.Lock()
	defer f.mu.Unlock()

	return f.embeddings
}

func (f *EmbeddingsFake) next(p EmbeddingsPrompt) *EmbeddingsResponse {
	f.mu.Lock()
	index := len(f.prompts)
	f.prompts = append(f.prompts, p)
	var embeddings [][]float64
	if index < len(f.responses) {
		embeddings = f.responses[index]
	}
	f.mu.Unlock()

	if embeddings == nil {
		embeddings = make([][]float64, 0, len(p.Inputs))
		for range p.Inputs {
			embeddings = append(embeddings, FakeEmbedding(p.Dimensions))
		}
	}

	return &EmbeddingsResponse{Embeddings: embeddings, Provider: p.Provider, Model: p.Model}
}

// FakeEmbedding returns a random unit vector of dimensions values, or of
// 1536 when dimensions is 0.
func FakeEmbedding(dimensions int) []float64 {
	if dimensions <= 0 {
		dimensions = fakeDimensions
	}
	vector := make([]float64, dimensions)
	var length float64
	for i := range vector {
		vector[i] = rand.Float64()*2 - 1
		length += vector[i] * vector[i]
	}
	length = math.Sqrt(length)
	for i := range vector {
		vector[i] /= length
	}

	return vector
}

// Prompts returns the requests the fake received.
func (f *EmbeddingsFake) Prompts() []EmbeddingsPrompt {
	f.mu.Lock()
	defer f.mu.Unlock()

	return slices.Clone(f.prompts)
}

// AssertGenerated fails t unless a request matches.
func (f *EmbeddingsFake) AssertGenerated(t testing.TB, matches func(EmbeddingsPrompt) bool) {
	t.Helper()
	if !slices.ContainsFunc(f.Prompts(), matches) {
		t.Errorf("ai: no embeddings request matched, got %d requests", len(f.Prompts()))
	}
}

// AssertNotGenerated fails t if a request matches.
func (f *EmbeddingsFake) AssertNotGenerated(t testing.TB, matches func(EmbeddingsPrompt) bool) {
	t.Helper()
	if slices.ContainsFunc(f.Prompts(), matches) {
		t.Errorf("ai: an embeddings request matched, want none")
	}
}

// AssertNothingGenerated fails t if any embeddings were requested.
func (f *EmbeddingsFake) AssertNothingGenerated(t testing.TB) {
	t.Helper()
	if prompts := f.Prompts(); len(prompts) > 0 {
		t.Errorf("ai: want no embeddings requests, got %d", len(prompts))
	}
}
