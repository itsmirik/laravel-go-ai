package ai_test

import (
	"math"
	"strings"
	"testing"

	"go.laravel.com/httpclienttest"

	ai "github.com/itsmirik/laravel-go-ai"
)

func TestEmbedWithOpenAI(t *testing.T) {
	app, fake := fakeProviders(t, "anthropic")
	fake.Respond("api.openai.com/v1/embeddings", jsonReply(obj{
		"data": []obj{
			{"index": 1, "embedding": []float64{0.3, 0.4}},
			{"index": 0, "embedding": []float64{0.1, 0.2}},
		},
		"usage": obj{"prompt_tokens": 6},
	}))

	response, err := ai.Embed(app.Context(), []string{"Napa Valley has great wine.", "Laravel is a framework."})
	if err != nil {
		t.Fatal(err)
	}

	if len(response.Embeddings) != 2 || response.Embeddings[0][0] != 0.1 || response.Embeddings[1][1] != 0.4 {
		t.Fatalf("embeddings = %v", response.Embeddings)
	}
	if response.Usage.InputTokens != 6 || response.Provider != "openai" || response.Model != "text-embedding-3-small" {
		t.Fatalf("response = %+v", response)
	}
	body := requestBody(t, fake, 0)
	if body["dimensions"] != float64(1536) || len(body["input"].([]any)) != 2 {
		t.Fatalf("body = %v", body)
	}
}

func TestEmbedWithGemini(t *testing.T) {
	app, fake := fakeProviders(t, "openai")
	fake.Respond("generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2:batchEmbedContents", jsonReply(obj{
		"embeddings":    []obj{{"values": []float64{0.5, 0.6}}},
		"usageMetadata": obj{"promptTokenCount": 3},
	}))

	response, err := ai.Embed(app.Context(), []string{"Hi"}, ai.WithProvider("gemini"), ai.WithDimensions(768))
	if err != nil {
		t.Fatal(err)
	}

	if response.Embeddings[0][1] != 0.6 || response.Usage.InputTokens != 3 {
		t.Fatalf("response = %+v", response)
	}
	request := requestBody(t, fake, 0)["requests"].([]any)[0].(map[string]any)
	if request["model"] != "models/gemini-embedding-2" || request["outputDimensionality"] != float64(768) {
		t.Fatalf("request = %v", request)
	}
}

func TestEmbedWithCompatibleProvidersSendsDimensionsOnlyWhenSet(t *testing.T) {
	app, fake := fakeProviders(t, "openai")
	fake.Respond("api.mistral.ai/*", jsonReply(obj{"data": []obj{{"index": 0, "embedding": []float64{1}}}}))

	if _, err := ai.Embed(app.Context(), []string{"Hi"}, ai.WithProvider("mistral")); err != nil {
		t.Fatal(err)
	}
	if _, err := ai.Embed(app.Context(), []string{"Hi"}, ai.WithProvider("mistral"), ai.WithDimensions(256)); err != nil {
		t.Fatal(err)
	}

	if _, ok := requestBody(t, fake, 0)["dimensions"]; ok {
		t.Fatal("sent dimensions the provider has no default for")
	}
	if requestBody(t, fake, 1)["dimensions"] != float64(256) {
		t.Fatal("didn't send the dimensions asked for")
	}
}

func TestEmbedFailsOver(t *testing.T) {
	app, fake := fakeProviders(t, "openai")
	fake.Respond("api.openai.com/*", httpclienttest.Status(503))
	fake.Respond("generativelanguage.googleapis.com/*", jsonReply(obj{"embeddings": []obj{{"values": []float64{1}}}}))

	response, err := ai.Embed(app.Context(), []string{"Hi"}, ai.WithFailover(ai.Target{Provider: "gemini"}))
	if err != nil {
		t.Fatal(err)
	}

	if response.Provider != "gemini" {
		t.Fatalf("provider = %s", response.Provider)
	}
}

func TestEmbedRejectsProvidersWithoutEmbeddings(t *testing.T) {
	app, _ := fakeProviders(t, "openai")

	_, err := ai.Embed(app.Context(), []string{"Hi"}, ai.WithProvider("anthropic"))

	if err == nil || !strings.Contains(err.Error(), "embeddings") {
		t.Fatalf("err = %v", err)
	}
}

func TestFakeEmbeddings(t *testing.T) {
	app := newApp(t)
	embeddings := ai.FakeEmbeddings(app.Context(), [][]float64{{1, 2}})

	first, err := ai.Embed(app.Context(), []string{"Laravel"})
	if err != nil || first.Embeddings[0][1] != 2 {
		t.Fatalf("first = %+v, %v", first, err)
	}
	second, _ := ai.Embed(app.Context(), []string{"Go", "Rust"}, ai.WithDimensions(8))

	if len(second.Embeddings) != 2 || len(second.Embeddings[0]) != 8 {
		t.Fatalf("second = %v", second.Embeddings)
	}
	var length float64
	for _, v := range second.Embeddings[0] {
		length += v * v
	}
	if math.Abs(math.Sqrt(length)-1) > 1e-9 {
		t.Fatalf("fake embedding isn't unit length: %v", length)
	}
	embeddings.AssertGenerated(t, func(p ai.EmbeddingsPrompt) bool { return p.Contains("Laravel") && p.Dimensions == 1536 })
	embeddings.AssertNotGenerated(t, func(p ai.EmbeddingsPrompt) bool { return p.Contains("PHP") })

	rec := &recorder{TB: t}
	embeddings.AssertNothingGenerated(rec)
	if !rec.failed {
		t.Fatal("AssertNothingGenerated passed after two generations")
	}
}
